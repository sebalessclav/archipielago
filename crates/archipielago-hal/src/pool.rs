//! Lock-free persistent worker pool. The main thread publishes a job by storing one packed `claim`
//! word (generation | rows | next row); every thread, the main one included, claims 4-row-aligned
//! row chunks with a CAS on that word. The main thread waits only until all *rows* are done, never
//! for workers to check in, so a worker that is asleep, parked or on a slow E-core can't stall a
//! dispatch: it wakes, finds nothing left to claim, and goes back to waiting. Besides projections the pool
//! runs generic task lists (`run_tasks`), claimed one index at a time.
use crate::cpu::{compute_gemm_rows, compute_gemv_rows};
use crate::QuantMode;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// One quantized projection, passed to workers as raw addresses.
pub(crate) struct JobDesc {
    pub(crate) mode: QuantMode,
    pub(crate) use_avx2: bool,
    pub(crate) q_ptr: usize,
    pub(crate) s_ptr: usize,
    pub(crate) bias_ptr: usize, // 0 if None
    pub(crate) x_ptr: usize,
    pub(crate) xq_ptr: usize, // 0 = FP32 activations, else Q8_0 activations (*const i8)
    pub(crate) xs_ptr: usize, // Q8_0 per-block scales (*const f32)
    pub(crate) y_ptr: usize,
    pub(crate) m: usize,
    pub(crate) k: usize,
    pub(crate) n_tok: usize, // 1 for GEMV, >1 for GEMM
    pub(crate) task: usize,  // 0, or the address of a `&(dyn Fn(usize) + Sync)` run for each index
}

// claim word layout: [gen:16][kind:2][m:22][next_row:24], kind = GEMV | GEMM | TASKS
const ROW_BITS: u32 = 24;
const M_BITS: u32 = 22;
const GEMV: u64 = 0;
const GEMM: u64 = 1;
const TASKS: u64 = 2;
const MAX_M: usize = (1 << M_BITS) - 1;

#[inline(always)]
fn pack(gen: u64, kind: u64, m: usize, row: usize) -> u64 {
    (gen << (ROW_BITS + M_BITS + 2)) | (kind << (ROW_BITS + M_BITS)) | ((m as u64) << ROW_BITS) | row as u64
}

#[inline(always)]
fn unpack(v: u64) -> (u64, u64, usize, usize) {
    let row = (v & ((1 << ROW_BITS) - 1)) as usize;
    let m = ((v >> ROW_BITS) & ((1 << M_BITS) - 1)) as usize;
    (v >> (ROW_BITS + M_BITS + 2), (v >> (ROW_BITS + M_BITS)) & 3, m, row)
}

/// Rows per claim, always a multiple of 4 so the 4-/2-row kernels see the same row groups (and give
/// bit-identical results) however the chunks are spread over threads. Tasks go one at a time.
#[inline(always)]
fn chunk_rows(m: usize, kind: u64, total_th: usize) -> usize {
    let gemm = kind == GEMM;
    if kind == TASKS {
        1
    } else if m < 512 {
        ((m + total_th - 1) / total_th + 3) & !3
    } else if gemm && m < 4096 {
        16 // finer GEMM chunks so mid-sized projections (e.g. m=896) balance across all P-cores
    } else if m >= 16384 {
        256
    } else {
        64
    }
}

#[repr(align(64))]
struct CachePadded<T>(T);

struct PoolShared {
    claim: CachePadded<AtomicU64>,
    rows_done: CachePadded<AtomicUsize>,
    parked: CachePadded<AtomicUsize>,
    sleep_mu: Mutex<()>,
    wake_cv: Condvar,
    shutdown: AtomicBool,
    total_th: usize,
    // Safety: written by the main thread only while no rows of the previous job are outstanding,
    // before publishing `claim` (Release); read by a thread only after it claims a chunk (Acquire).
    job: std::cell::UnsafeCell<JobDesc>,
}
unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

impl PoolShared {
    /// Claims and executes chunks of generation `gen` until none are left.
    fn run_claims(&self, gen: u64) {
        let mut cur = self.claim.0.load(Ordering::Acquire);
        loop {
            let (g, kind, m, row) = unpack(cur);
            if g != gen || row >= m {
                return;
            }
            let chunk = chunk_rows(m, kind, self.total_th);
            match self.claim.0.compare_exchange_weak(cur, cur + chunk as u64, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    let end = (row + chunk).min(m);
                    execute_range(unsafe { &*self.job.get() }, row, end);
                    self.rows_done.0.fetch_add(end - row, Ordering::Release);
                    cur = self.claim.0.load(Ordering::Acquire);
                }
                Err(v) => cur = v,
            }
        }
    }
}

pub(crate) struct PersistentPool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl PersistentPool {
    pub(crate) fn new(total_threads: usize) -> Self {
        let n_workers = total_threads.saturating_sub(1);
        let shared = Arc::new(PoolShared {
            claim: CachePadded(AtomicU64::new(0)),
            rows_done: CachePadded(AtomicUsize::new(0)),
            parked: CachePadded(AtomicUsize::new(0)),
            sleep_mu: Mutex::new(()),
            wake_cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            total_th: n_workers + 1,
            job: std::cell::UnsafeCell::new(JobDesc::tasks(0, 0)),
        });
        let handles = (0..n_workers)
            .map(|_| {
                let sh = Arc::clone(&shared);
                thread::spawn(move || {
                    let mut last_gen = 0u64;
                    loop {
                        // Fast spin for active token-by-token generation, then yield briefly,
                        // and finally park on the Condvar so idle servers use ~0% CPU.
                        let mut spins = 0u32;
                        let mut yields = 0u32;
                        let gen = loop {
                            let g = unpack(sh.claim.0.load(Ordering::Acquire)).0;
                            if g != last_gen {
                                break g;
                            }
                            if sh.shutdown.load(Ordering::Relaxed) {
                                return;
                            }
                            if spins < 2048 {
                                std::hint::spin_loop();
                                spins += 1;
                            } else if yields < 64 {
                                thread::yield_now();
                                yields += 1;
                            } else {
                                let guard = sh.sleep_mu.lock().unwrap_or_else(|e| e.into_inner());
                                sh.parked.0.fetch_add(1, Ordering::SeqCst);
                                // Re-check after marking parked so we never miss a wakeup.
                                let g2 = unpack(sh.claim.0.load(Ordering::SeqCst)).0;
                                if g2 != last_gen {
                                    sh.parked.0.fetch_sub(1, Ordering::Relaxed);
                                    drop(guard);
                                    break g2;
                                }
                                if sh.shutdown.load(Ordering::SeqCst) {
                                    sh.parked.0.fetch_sub(1, Ordering::Relaxed);
                                    return;
                                }
                                let _guard = sh.wake_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                                sh.parked.0.fetch_sub(1, Ordering::Relaxed);
                                spins = 0;
                                yields = 0;
                            }
                        };
                        last_gen = gen;
                        sh.run_claims(gen);
                    }
                })
            })
            .collect();
        Self { shared, handles }
    }

    #[inline(always)]
    pub(crate) fn dispatch(&self, jd: JobDesc) {
        let sh = &self.shared;
        let m = jd.m;
        if sh.total_th == 1 || m > MAX_M {
            execute_range(&jd, 0, m);
            return;
        }
        let kind = if jd.task != 0 { TASKS } else if jd.n_tok >= 4 { GEMM } else { GEMV };
        // No rows of the previous job are outstanding here, so nobody is reading `job`.
        unsafe { *sh.job.get() = jd };
        sh.rows_done.0.store(0, Ordering::Relaxed);
        let gen = (unpack(sh.claim.0.load(Ordering::Relaxed)).0 + 1) & 0xFFFF;
        sh.claim.0.store(pack(gen, kind, m, 0), Ordering::SeqCst);
        if sh.parked.0.load(Ordering::SeqCst) > 0 {
            let _guard = sh.sleep_mu.lock().unwrap_or_else(|e| e.into_inner());
            sh.wake_cv.notify_all();
        }
        sh.run_claims(gen);
        while sh.rows_done.0.load(Ordering::Acquire) < m {
            std::hint::spin_loop();
        }
    }
}

impl PersistentPool {
    /// Runs `f(i)` for every `i < n` on the pool (the calling thread included) and waits for all of them.
    pub(crate) fn run_tasks(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        let f_ref = f;
        self.dispatch(JobDesc::tasks(n, &f_ref as *const &(dyn Fn(usize) + Sync) as usize));
    }
}

impl JobDesc {
    fn tasks(n: usize, task: usize) -> Self {
        JobDesc { mode: QuantMode::Int8, use_avx2: false, q_ptr: 0, s_ptr: 0, bias_ptr: 0, x_ptr: 0, xq_ptr: 0, xs_ptr: 0, y_ptr: 0, m: n, k: 0, n_tok: 0, task }
    }
}

impl Drop for PersistentPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _guard = self.shared.sleep_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline(always)]
fn execute_range(jd: &JobDesc, r_start: usize, r_end: usize) {
    if jd.task != 0 {
        // Safety: `run_tasks` keeps the closure reference alive until every index has run.
        let f = unsafe { *(jd.task as *const &(dyn Fn(usize) + Sync)) };
        (r_start..r_end).for_each(f);
        return;
    }
    let (q, s, x, y) = (jd.q_ptr as *const u8, jd.s_ptr as *const f32, jd.x_ptr as *const f32, jd.y_ptr as *mut f32);
    let bias = (jd.bias_ptr != 0).then_some(jd.bias_ptr as *const f32);
    unsafe {
        if jd.n_tok == 1 {
            let xq = (jd.xq_ptr != 0).then_some((jd.xq_ptr as *const i8, jd.xs_ptr as *const f32));
            compute_gemv_rows(jd.mode, jd.use_avx2, q, s, bias, x, xq, y, r_start, r_end, jd.k);
        } else {
            compute_gemm_rows(jd.mode, jd.use_avx2, q, s, bias, x, y, jd.n_tok, r_start, r_end, jd.m, jd.k);
        }
    }
}
