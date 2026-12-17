pub mod opencl;
pub use opencl::{discover_gpus, AnyBackend, GpuDeviceInfo, OpenClGpuBackend};

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Int8,
    Q4_0,
}

/// Hardware Abstraction Layer ("Flutter for AI" ComputeBackend).
/// Supports x86_64 AVX2+FMA (4-row unrolled), ARM64 NEON, and Portable Scalar.
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn threads(&self) -> usize;
    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]);
    fn gemv_f32(&self, w: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize);
    fn gemv_quant(
        &self,
        mode: QuantMode,
        q: &[u8],
        s: &[f32],
        bias: Option<&[f32]>,
        x: &[f32],
        y: &mut [f32],
        m: usize,
        k: usize,
    );
    /// Batched linear projection for fast Prefill: processes `n_tok` input vectors [n_tok, k]
    /// loading each quantized weight row ONCE into L1 cache for all `n_tok` tokens.
    fn gemm_quant(
        &self,
        mode: QuantMode,
        q: &[u8],
        s: &[f32],
        bias: Option<&[f32]>,
        x_batch: &[f32], // [n_tok * k]
        y_batch: &mut [f32], // [n_tok * m]
        n_tok: usize,
        m: usize,
        k: usize,
    );
    fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32;
    /// Fused AVX2+FMA DeltaNet rank-1 state update + query readout for one head (hd x hd).
    fn deltanet_step(
        &self,
        s: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        at: f32,
        bt: f32,
        hd: usize,
        y_out: &mut [f32],
    );
    /// Vectorized dst[i] += alpha * src[i].
    fn axpy_f32(&self, dst: &mut [f32], src: &[f32], alpha: f32);
}

impl<B: ComputeBackend + ?Sized> ComputeBackend for &B {
    fn name(&self) -> &'static str { (**self).name() }
    fn threads(&self) -> usize { (**self).threads() }
    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]) { (**self).rmsnorm(x, w, out) }
    fn gemv_f32(&self, w: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        (**self).gemv_f32(w, bias, x, y, m, k)
    }
    fn gemv_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        (**self).gemv_quant(mode, q, s, bias, x, y, m, k)
    }
    fn gemm_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x_batch: &[f32], y_batch: &mut [f32], n_tok: usize, m: usize, k: usize) {
        (**self).gemm_quant(mode, q, s, bias, x_batch, y_batch, n_tok, m, k)
    }
    fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 { (**self).dot_f32(a, b) }
    fn deltanet_step(&self, s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], at: f32, bt: f32, hd: usize, y_out: &mut [f32]) {
        (**self).deltanet_step(s, q, k, v, at, bt, hd, y_out)
    }
    fn axpy_f32(&self, dst: &mut [f32], src: &[f32], alpha: f32) {
        (**self).axpy_f32(dst, src, alpha)
    }
}

// ==================== LOCK-FREE PERSISTENT WORKER POOL (llama.cpp-style) ====================
struct JobDesc {
    mode: QuantMode,
    use_avx2: bool,
    q_ptr: usize,
    s_ptr: usize,
    bias_ptr: usize, // 0 if None
    x_ptr: usize,
    xq_ptr: usize,   // 0 if f32 path, else *const i8
    xs_ptr: usize,   // *const f32 (d_x per block)
    xb_ptr: usize,   // *const f32 (-8.0 * d_x * sum_x per block)
    y_ptr: usize,
    m: usize,
    k: usize,
    n_tok: usize, // 1 for GEMV, >1 for GEMM
}

#[repr(align(64))]
struct CachePadded<T>(T);

struct PoolShared {
    job_gen: CachePadded<AtomicUsize>,
    done_cnt: CachePadded<AtomicUsize>,
    next_row: CachePadded<AtomicUsize>,
    shutdown: AtomicBool,
    n_workers: usize,
    // Safety: written only by main thread BEFORE incrementing job_gen (Release),
    // read by workers AFTER observing job_gen (Acquire).
    job: std::cell::UnsafeCell<JobDesc>,
}
unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

struct PersistentPool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl PersistentPool {
    fn new(total_threads: usize) -> Self {
        let n_workers = total_threads.saturating_sub(1);
        let shared = Arc::new(PoolShared {
            job_gen: CachePadded(AtomicUsize::new(0)),
            done_cnt: CachePadded(AtomicUsize::new(0)),
            next_row: CachePadded(AtomicUsize::new(0)),
            shutdown: AtomicBool::new(false),
            n_workers,
            job: std::cell::UnsafeCell::new(JobDesc {
                mode: QuantMode::Int8,
                use_avx2: false,
                q_ptr: 0,
                s_ptr: 0,
                bias_ptr: 0,
                x_ptr: 0,
                xq_ptr: 0,
                xs_ptr: 0,
                xb_ptr: 0,
                y_ptr: 0,
                m: 0,
                k: 0,
                n_tok: 1,
            }),
        });
        let mut handles = Vec::with_capacity(n_workers);
        for w_id in 0..n_workers {
            let sh = Arc::clone(&shared);
            let total_th = n_workers + 1;
            let tid = w_id + 1; // main thread is tid 0
            handles.push(thread::spawn(move || {
                let mut last_gen = 0usize;
                loop {
                    // Brief spin-wait (ultra-low latency <2us) then yield
                    let mut spins = 0u32;
                    let cur_gen = loop {
                        let g = sh.job_gen.0.load(Ordering::Acquire);
                        if g != last_gen {
                            break g;
                        }
                        if sh.shutdown.load(Ordering::Relaxed) {
                            return;
                        }
                        if spins < 2048 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            thread::yield_now();
                        }
                    };
                    last_gen = cur_gen;
                    let jd = unsafe { &*sh.job.get() };
                    execute_dynamic(jd, &sh.next_row.0, tid, total_th);
                    sh.done_cnt.0.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, handles }
    }

    #[inline(always)]
    fn dispatch(&self, jd: JobDesc) {
        let total_th = self.shared.n_workers + 1;
        if self.shared.n_workers == 0 {
            execute_slice(&jd, 0, 1);
            return;
        }
        unsafe {
            *self.shared.job.get() = jd;
        }
        self.shared.done_cnt.0.store(0, Ordering::Relaxed);
        self.shared.next_row.0.store(0, Ordering::Relaxed);
        self.shared.job_gen.0.fetch_add(1, Ordering::Release);

        // Main thread participates in dynamic work-stealing
        let jd_ref = unsafe { &*self.shared.job.get() };
        execute_dynamic(jd_ref, &self.shared.next_row.0, 0, total_th);

        // Wait for all workers
        while self.shared.done_cnt.0.load(Ordering::Acquire) < self.shared.n_workers {
            std::hint::spin_loop();
        }
    }
}

impl Drop for PersistentPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline(always)]
fn execute_dynamic(jd: &JobDesc, next_row: &AtomicUsize, tid: usize, total_th: usize) {
    if jd.m < 512 || total_th <= 1 {
        execute_slice(jd, tid, total_th);
        return;
    }
    // Dynamic work-stealing in 4-row-aligned chunks to prevent E-core straggler tails.
    // Use finer chunks (16 rows) for GEMM so mid-sized projections (e.g. m=896) balance across all P-cores.
    let chunk: usize = if jd.n_tok >= 4 && jd.m < 4096 {
        16
    } else if jd.m >= 16384 {
        256
    } else {
        64
    };
    loop {
        let r_start = next_row.fetch_add(chunk, Ordering::Relaxed);
        if r_start >= jd.m {
            break;
        }
        let r_end = (r_start + chunk).min(jd.m);
        execute_range(jd, r_start, r_end);
    }
}

#[inline(always)]
fn execute_slice(jd: &JobDesc, tid: usize, total_th: usize) {
    // Align row chunks to multiples of 4 for 4-row unrolled AVX2 kernels
    let rows_per_th = ((jd.m + total_th - 1) / total_th + 3) & !3;
    let r_start = (tid * rows_per_th).min(jd.m);
    let r_end = (r_start + rows_per_th).min(jd.m);
    if r_start >= r_end {
        return;
    }
    execute_range(jd, r_start, r_end);
}

#[inline(always)]
fn execute_range(jd: &JobDesc, r_start: usize, r_end: usize) {

    let q_ptr = jd.q_ptr as *const u8;
    let s_ptr = jd.s_ptr as *const f32;
    let b_ptr = if jd.bias_ptr != 0 {
        Some(jd.bias_ptr as *const f32)
    } else {
        None
    };
    let x_ptr = jd.x_ptr as *const f32;
    let y_ptr = jd.y_ptr as *mut f32;
    let k = jd.k;
    let m = jd.m;

    if jd.n_tok == 1 {
        unsafe {
            let xq = if jd.xq_ptr != 0 { Some((jd.xq_ptr as *const i8, jd.xs_ptr as *const f32, jd.xb_ptr as *const f32)) } else { None };
            compute_gemv_rows(jd.mode, jd.use_avx2, q_ptr, s_ptr, b_ptr, x_ptr, xq, y_ptr, r_start, r_end, k);
        }
    } else {
        unsafe {
            let x_packed = if jd.xq_ptr != 0 { Some(jd.xq_ptr as *const f32) } else { None };
            compute_gemm_rows(jd.mode, jd.use_avx2, q_ptr, s_ptr, b_ptr, x_ptr, x_packed, y_ptr, jd.n_tok, r_start, r_end, m, k);
        }
    }
}

// ==================== x86_64 AVX2 + FMA 4-ROW UNROLLED KERNELS ====================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_hadd_ps(s4, s4);
    let s1 = _mm_hadd_ps(s2, s2);
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

/// 4-row unrolled INT8 GEMV: loads each x vector ONCE for 4 output rows simultaneously!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot4_i8_avx2(
    q0: *const i8,
    q1: *const i8,
    q2: *const i8,
    q3: *const i8,
    x: *const f32,
    k: usize,
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= k {
        _mm_prefetch(q0.add(i + 128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(q1.add(i + 128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(q2.add(i + 128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(q3.add(i + 128) as *const i8, _MM_HINT_T0);

        let xv0 = _mm256_loadu_ps(x.add(i));
        let xv1 = _mm256_loadu_ps(x.add(i + 8));

        let r0_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q0.add(i) as *const __m128i)));
        let r0_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q0.add(i + 8) as *const __m128i)));
        a0 = _mm256_fmadd_ps(r0_0, xv0, a0);
        a0 = _mm256_fmadd_ps(r0_1, xv1, a0);

        let r1_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q1.add(i) as *const __m128i)));
        let r1_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q1.add(i + 8) as *const __m128i)));
        a1 = _mm256_fmadd_ps(r1_0, xv0, a1);
        a1 = _mm256_fmadd_ps(r1_1, xv1, a1);

        let r2_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q2.add(i) as *const __m128i)));
        let r2_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q2.add(i + 8) as *const __m128i)));
        a2 = _mm256_fmadd_ps(r2_0, xv0, a2);
        a2 = _mm256_fmadd_ps(r2_1, xv1, a2);

        let r3_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q3.add(i) as *const __m128i)));
        let r3_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q3.add(i + 8) as *const __m128i)));
        a3 = _mm256_fmadd_ps(r3_0, xv0, a3);
        a3 = _mm256_fmadd_ps(r3_1, xv1, a3);

        i += 16;
    }
    let (mut s0, mut s1, mut s2, mut s3) = (hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3));
    while i < k {
        let xv = *x.add(i);
        s0 += (*q0.add(i) as f32) * xv;
        s1 += (*q1.add(i) as f32) * xv;
        s2 += (*q2.add(i) as f32) * xv;
        s3 += (*q3.add(i) as f32) * xv;
        i += 1;
    }
    (s0, s1, s2, s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_i8_avx2(q: *const i8, x: *const f32, k: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= k {
        let qf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q.add(i) as *const __m128i)));
        let qf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q.add(i + 8) as *const __m128i)));
        acc0 = _mm256_fmadd_ps(qf0, _mm256_loadu_ps(x.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(qf1, _mm256_loadu_ps(x.add(i + 8)), acc1);
        i += 16;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < k {
        sum += (*q.add(i) as f32) * *x.add(i);
        i += 1;
    }
    sum
}

/// 2-row x 4-token AVX2+FMA INT8 GEMM microkernel (14 YMM live, zero spills):
/// Dequantizes each INT8 weight row ONCE for 4 tokens simultaneously (4x fewer i8->f32 conversions).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemm_2x4_i8_avx2(
    q0: *const i8,
    q1: *const i8,
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    x3: *const f32,
    k: usize,
) -> ([f32; 4], [f32; 4]) {
    use std::arch::x86_64::*;
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 8 <= k {
        let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q0.add(i) as *const __m128i)));
        let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q1.add(i) as *const __m128i)));

        let vx0 = _mm256_loadu_ps(x0.add(i));
        c00 = _mm256_fmadd_ps(w0, vx0, c00);
        c10 = _mm256_fmadd_ps(w1, vx0, c10);

        let vx1 = _mm256_loadu_ps(x1.add(i));
        c01 = _mm256_fmadd_ps(w0, vx1, c01);
        c11 = _mm256_fmadd_ps(w1, vx1, c11);

        let vx2 = _mm256_loadu_ps(x2.add(i));
        c02 = _mm256_fmadd_ps(w0, vx2, c02);
        c12 = _mm256_fmadd_ps(w1, vx2, c12);

        let vx3 = _mm256_loadu_ps(x3.add(i));
        c03 = _mm256_fmadd_ps(w0, vx3, c03);
        c13 = _mm256_fmadd_ps(w1, vx3, c13);

        i += 8;
    }

    let mut r0 = [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)];
    let mut r1 = [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)];
    while i < k {
        let fw0 = *q0.add(i) as f32;
        let fw1 = *q1.add(i) as f32;
        let fx0 = *x0.add(i);
        let fx1 = *x1.add(i);
        let fx2 = *x2.add(i);
        let fx3 = *x3.add(i);
        r0[0] += fw0 * fx0; r0[1] += fw0 * fx1; r0[2] += fw0 * fx2; r0[3] += fw0 * fx3;
        r1[0] += fw1 * fx0; r1[1] += fw1 * fx1; r1[2] += fw1 * fx2; r1[3] += fw1 * fx3;
        i += 1;
    }
    (r0, r1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn rmsnorm_avx2(x: *const f32, w: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut ss_v = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(x.add(i));
        ss_v = _mm256_fmadd_ps(xv, xv, ss_v);
        i += 8;
    }
    let mut ss = hsum256_ps(ss_v);
    while i < n {
        let v = *x.add(i);
        ss += v * v;
        i += 1;
    }
    let inv = 1.0f32 / (ss / (n as f32) + 1e-6f32).sqrt();
    let inv_v = _mm256_set1_ps(inv);
    let mut j = 0usize;
    while j + 8 <= n {
        let xv = _mm256_loadu_ps(x.add(j));
        let wv = _mm256_loadu_ps(w.add(j));
        let yv = _mm256_mul_ps(_mm256_mul_ps(xv, inv_v), wv);
        _mm256_storeu_ps(out.add(j), yv);
        j += 8;
    }
    while j < n {
        *out.add(j) = *x.add(j) * inv * *w.add(j);
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn deltanet_step_avx2(
    s: *mut f32,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    at: f32,
    bt: f32,
    hd: usize,
    y_out: *mut f32,
) {
    use std::arch::x86_64::*;
    let vat = _mm256_set1_ps(at);
    for r in 0..hd {
        let row = s.add(r * hd);
        let mut dk_v = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 8 <= hd {
            let rv = _mm256_mul_ps(_mm256_loadu_ps(row.add(c)), vat);
            _mm256_storeu_ps(row.add(c), rv);
            dk_v = _mm256_fmadd_ps(rv, _mm256_loadu_ps(k.add(c)), dk_v);
            c += 8;
        }
        let mut dk = hsum256_ps(dk_v);
        while c < hd {
            let rv = *row.add(c) * at;
            *row.add(c) = rv;
            dk += rv * *k.add(c);
            c += 1;
        }
        let err = bt * (*v.add(r) - dk);
        let verr = _mm256_set1_ps(err);
        let mut dq_v = _mm256_setzero_ps();
        let mut c2 = 0usize;
        while c2 + 8 <= hd {
            let rv = _mm256_fmadd_ps(verr, _mm256_loadu_ps(k.add(c2)), _mm256_loadu_ps(row.add(c2)));
            _mm256_storeu_ps(row.add(c2), rv);
            dq_v = _mm256_fmadd_ps(rv, _mm256_loadu_ps(q.add(c2)), dq_v);
            c2 += 8;
        }
        let mut dq = hsum256_ps(dq_v);
        while c2 < hd {
            let rv = *row.add(c2) + err * *k.add(c2);
            *row.add(c2) = rv;
            dq += rv * *q.add(c2);
            c2 += 1;
        }
        *y_out.add(r) = dq;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy_f32_avx2(dst: *mut f32, src: *const f32, alpha: f32, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= n {
        let dv = _mm256_loadu_ps(dst.add(i));
        let sv = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(va, sv, dv));
        i += 8;
    }
    while i < n {
        *dst.add(i) += alpha * *src.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_0_avx2(q: *const u8, s: *const f32, x: *const f32, k: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = k >> 5;
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(8);
    let mut total = _mm256_setzero_ps();
    for b in 0..nb {
        let qb = q.add(b * 16);
        let xb = x.add(b * 32);
        let packed = _mm_loadu_si128(qb as *const __m128i);
        let lo_b = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), bias8);
        let hi_b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), bias8);

        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_b));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_b, 8)));
        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_b));
        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_b, 8)));

        let mut acc = _mm256_mul_ps(f0, _mm256_loadu_ps(xb));
        acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb.add(8)), acc);
        acc = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb.add(16)), acc);
        acc = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb.add(24)), acc);

        total = _mm256_fmadd_ps(acc, _mm256_set1_ps(*s.add(b)), total);
    }
    hsum256_ps(total)
}

/// 1x4 AVX2+FMA Q4_0 GEMM: unpacks each weight block ONCE for 4 tokens (10 YMM regs, zero spilling).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemm_1x4_q4_0_avx2(
    q: *const u8,
    s: *const f32,
    x0_ptr: *const f32,
    x1_ptr: *const f32,
    x2_ptr: *const f32,
    x3_ptr: *const f32,
    k: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let nb = k >> 5;
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(8);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for b in 0..nb {
        let sc = _mm256_set1_ps(*s.add(b));
        let packed = _mm_loadu_si128(q.add(b * 16) as *const __m128i);
        let lo_b = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), bias8);
        let hi_b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), bias8);
        let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_b)), sc);
        let f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_b, 8))), sc);
        let f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_b)), sc);
        let f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_b, 8))), sc);
        let off = b * 32;

        let p0 = x0_ptr.add(off);
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(p0), a0);
        a0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(p0.add(8)), a0);
        a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(p0.add(16)), a0);
        a0 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(p0.add(24)), a0);

        let p1 = x1_ptr.add(off);
        a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(p1), a1);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(p1.add(8)), a1);
        a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(p1.add(16)), a1);
        a1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(p1.add(24)), a1);

        let p2 = x2_ptr.add(off);
        a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(p2), a2);
        a2 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(p2.add(8)), a2);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(p2.add(16)), a2);
        a2 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(p2.add(24)), a2);

        let p3 = x3_ptr.add(off);
        a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(p3), a3);
        a3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(p3.add(8)), a3);
        a3 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(p3.add(16)), a3);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(p3.add(24)), a3);
    }
    [hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3)]
}

/// Dequantize a slice of `kc` (multiple of 32) Q4_0 weights starting at block `b0` into L1-resident FP32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dequant_q4_0_slice_avx2(q: *const u8, s: *const f32, dst: *mut f32, b0: usize, nb_slice: usize) {
    use std::arch::x86_64::*;
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(8);
    for b in 0..nb_slice {
        let bi = b0 + b;
        let sc = _mm256_set1_ps(*s.add(bi));
        let pk = _mm_loadu_si128(q.add(bi * 16) as *const __m128i);
        let lo = _mm_sub_epi8(_mm_and_si128(pk, mask_lo), bias8);
        let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(pk, 4), mask_lo), bias8);
        let out = dst.add(b * 32);
        _mm256_storeu_ps(out, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), sc));
        _mm256_storeu_ps(out.add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), sc));
        _mm256_storeu_ps(out.add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), sc));
        _mm256_storeu_ps(out.add(24), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), sc));
    }
}

/// Pure AVX2+FMA 3x4 SGEMM microkernel (16 YMM regs, 12 FMAs per 7 loads = 1.71 FMAs/load).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sgemm_3x4_avx2(
    w0: *const f32,
    w1: *const f32,
    w2: *const f32,
    xp: [*const f32; 4],
    k: usize,
) -> ([f32; 4], [f32; 4], [f32; 4]) {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut b2 = _mm256_setzero_ps();
    let mut b3 = _mm256_setzero_ps();
    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    let mut c2 = _mm256_setzero_ps();
    let mut c3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= k {
        let vw0 = _mm256_loadu_ps(w0.add(i));
        let vw1 = _mm256_loadu_ps(w1.add(i));
        let vw2 = _mm256_loadu_ps(w2.add(i));
        let x0 = _mm256_loadu_ps(xp[0].add(i));
        a0 = _mm256_fmadd_ps(vw0, x0, a0);
        b0 = _mm256_fmadd_ps(vw1, x0, b0);
        c0 = _mm256_fmadd_ps(vw2, x0, c0);
        let x1 = _mm256_loadu_ps(xp[1].add(i));
        a1 = _mm256_fmadd_ps(vw0, x1, a1);
        b1 = _mm256_fmadd_ps(vw1, x1, b1);
        c1 = _mm256_fmadd_ps(vw2, x1, c1);
        let x2 = _mm256_loadu_ps(xp[2].add(i));
        a2 = _mm256_fmadd_ps(vw0, x2, a2);
        b2 = _mm256_fmadd_ps(vw1, x2, b2);
        c2 = _mm256_fmadd_ps(vw2, x2, c2);
        let x3 = _mm256_loadu_ps(xp[3].add(i));
        a3 = _mm256_fmadd_ps(vw0, x3, a3);
        b3 = _mm256_fmadd_ps(vw1, x3, b3);
        c3 = _mm256_fmadd_ps(vw2, x3, c3);
        i += 8;
    }
    (
        [hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3)],
        [hsum256_ps(b0), hsum256_ps(b1), hsum256_ps(b2), hsum256_ps(b3)],
        [hsum256_ps(c0), hsum256_ps(c1), hsum256_ps(c2), hsum256_ps(c3)],
    )
}

/// 1x8 AVX2+FMA Q4_0 GEMM on GotoBLAS-packed B-panel `[nb, 4_subchunks, 8_tokens, 8_floats]`.
/// Streams `x_panel` linearly through L1/L2 cache with zero strided pointer chasing.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemm_1x8_q4_0_packed_avx2(
    q: *const u8,
    s: *const f32,
    x_panel: *const f32,
    k: usize,
) -> [f32; 8] {
    use std::arch::x86_64::*;
    let nb = k >> 5;
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(8);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut a5 = _mm256_setzero_ps();
    let mut a6 = _mm256_setzero_ps();
    let mut a7 = _mm256_setzero_ps();
    let mut xp = x_panel;
    for b in 0..nb {
        let sc = _mm256_set1_ps(*s.add(b));
        let packed = _mm_loadu_si128(q.add(b * 16) as *const __m128i);
        let lo_b = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), bias8);
        let hi_b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), bias8);

        macro_rules! mac_chunk_packed {
            ($vec:expr) => {{
                let f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32($vec)), sc);
                a0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(xp), a0);
                a1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(xp.add(8)), a1);
                a2 = _mm256_fmadd_ps(f, _mm256_loadu_ps(xp.add(16)), a2);
                a3 = _mm256_fmadd_ps(f, _mm256_loadu_ps(xp.add(24)), a3);
                a4 = _mm256_fmadd_ps(f, _mm256_loadu_ps(xp.add(32)), a4);
                a5 = _mm256_fmadd_ps(f, _mm256_loadu_ps(xp.add(40)), a5);
                a6 = _mm256_fmadd_ps(f, _mm256_loadu_ps(xp.add(48)), a6);
                a7 = _mm256_fmadd_ps(f, _mm256_loadu_ps(xp.add(56)), a7);
                xp = xp.add(64);
            }};
        }
        mac_chunk_packed!(lo_b);
        mac_chunk_packed!(_mm_srli_si128(lo_b, 8));
        mac_chunk_packed!(hi_b);
        mac_chunk_packed!(_mm_srli_si128(hi_b, 8));
    }
    [
        hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3),
        hsum256_ps(a4), hsum256_ps(a5), hsum256_ps(a6), hsum256_ps(a7),
    ]
}

/// 1x8 AVX2+FMA Q4_0 GEMM: unpacks each weight block ONCE for 8 tokens (11 YMM regs, zero spilling).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemm_1x8_q4_0_avx2(
    q: *const u8,
    s: *const f32,
    x_ptrs: [*const f32; 8],
    k: usize,
) -> [f32; 8] {
    use std::arch::x86_64::*;
    let nb = k >> 5;
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(8);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut a5 = _mm256_setzero_ps();
    let mut a6 = _mm256_setzero_ps();
    let mut a7 = _mm256_setzero_ps();
    for b in 0..nb {
        let sc = _mm256_set1_ps(*s.add(b));
        let packed = _mm_loadu_si128(q.add(b * 16) as *const __m128i);
        let lo_b = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), bias8);
        let hi_b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), bias8);
        let off = b * 32;

        macro_rules! mac_chunk {
            ($vec:expr, $sub_off:expr) => {{
                let f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32($vec)), sc);
                let o = off + $sub_off;
                a0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x_ptrs[0].add(o)), a0);
                a1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x_ptrs[1].add(o)), a1);
                a2 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x_ptrs[2].add(o)), a2);
                a3 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x_ptrs[3].add(o)), a3);
                a4 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x_ptrs[4].add(o)), a4);
                a5 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x_ptrs[5].add(o)), a5);
                a6 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x_ptrs[6].add(o)), a6);
                a7 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x_ptrs[7].add(o)), a7);
            }};
        }
        mac_chunk!(lo_b, 0);
        mac_chunk!(_mm_srli_si128(lo_b, 8), 8);
        mac_chunk!(hi_b, 16);
        mac_chunk!(_mm_srli_si128(hi_b, 8), 24);
    }
    [
        hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3),
        hsum256_ps(a4), hsum256_ps(a5), hsum256_ps(a6), hsum256_ps(a7),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_x_q8_0_avx2(
    x: *const f32,
    xq: *mut i8,
    xs: *mut f32,
    xb: *mut f32,
    k: usize,
) {
    use std::arch::x86_64::*;
    let nb = k >> 5;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let ones16 = _mm256_set1_epi16(1);
    let ones8 = _mm256_set1_epi8(1);
    for b in 0..nb {
        let xp = x.add(b * 32);
        let v0 = _mm256_loadu_ps(xp);
        let v1 = _mm256_loadu_ps(xp.add(8));
        let v2 = _mm256_loadu_ps(xp.add(16));
        let v3 = _mm256_loadu_ps(xp.add(24));

        let m0 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        let m1 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        let m = _mm256_max_ps(m0, m1);
        let hi128 = _mm256_extractf128_ps(m, 1);
        let lo128 = _mm256_castps256_ps128(m);
        let m128 = _mm_max_ps(lo128, hi128);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        let amax = _mm_cvtss_f32(m32);

        let d = amax / 127.0f32;
        let inv_d = if d > 0.0 { 127.0f32 / amax } else { 0.0f32 };
        let inv_v = _mm256_set1_ps(inv_d);

        let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv_v));
        let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv_v));
        let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv_v));
        let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv_v));

        let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        let q8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);

        _mm256_storeu_si256(xq.add(b * 32) as *mut __m256i, q8);

        let s16 = _mm256_maddubs_epi16(ones8, q8);
        let s32 = _mm256_madd_epi16(s16, ones16);
        let s_lo = _mm256_castsi256_si128(s32);
        let s_hi = _mm256_extracti128_si256(s32, 1);
        let s128 = _mm_add_epi32(s_lo, s_hi);
        let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        let s32_1 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        let sum_i = _mm_cvtsi128_si32(s32_1);

        *xs.add(b) = d;
        *xb.add(b) = -8.0f32 * d * (sum_i as f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_0_q8_0_avx2(
    q: *const u8,
    s: *const f32,
    xq: *const i8,
    xs: *const f32,
    _xb: *const f32,
    k: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let nb = k >> 5;
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm256_set1_epi8(8);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let packed = _mm_loadu_si128(q.add(b * 16) as *const __m128i);
        let lo = _mm_and_si128(packed, mask_lo);
        let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
        let w_i8 = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), bias8);
        let abs_w = _mm256_sign_epi8(w_i8, w_i8);
        let x_i8 = _mm256_loadu_si256(xq.add(b * 32) as *const __m256i);
        let sx = _mm256_sign_epi8(x_i8, w_i8);
        let p16 = _mm256_maddubs_epi16(abs_w, sx);
        let pf = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones16));
        acc = _mm256_fmadd_ps(pf, _mm256_set1_ps(*s.add(b) * *xs.add(b)), acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot2_q4_0_q8_0_avx2(
    q0: *const u8,
    s0: *const f32,
    q1: *const u8,
    s1: *const f32,
    xq: *const i8,
    xs: *const f32,
    _xb: *const f32,
    k: usize,
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let nb = k >> 5;
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm256_set1_epi8(8);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc0a = _mm256_setzero_ps();
    let mut acc0b = _mm256_setzero_ps();
    let mut acc1a = _mm256_setzero_ps();
    let mut acc1b = _mm256_setzero_ps();
    let mut b = 0usize;
    while b + 2 <= nb {
        let xa = _mm256_loadu_si256(xq.add(b * 32) as *const __m256i);
        let dxa = *xs.add(b);

        let pk0a = _mm_loadu_si128(q0.add(b * 16) as *const __m128i);
        let w0a = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk0a, 4), mask_lo), _mm_and_si128(pk0a, mask_lo)), bias8);
        let pf0a = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0a, w0a), _mm256_sign_epi8(xa, w0a)), ones16));
        acc0a = _mm256_fmadd_ps(pf0a, _mm256_set1_ps(*s0.add(b) * dxa), acc0a);

        let pk1a = _mm_loadu_si128(q1.add(b * 16) as *const __m128i);
        let w1a = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk1a, 4), mask_lo), _mm_and_si128(pk1a, mask_lo)), bias8);
        let pf1a = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1a, w1a), _mm256_sign_epi8(xa, w1a)), ones16));
        acc1a = _mm256_fmadd_ps(pf1a, _mm256_set1_ps(*s1.add(b) * dxa), acc1a);

        let b1_idx = b + 1;
        let xbb = _mm256_loadu_si256(xq.add(b1_idx * 32) as *const __m256i);
        let dxb = *xs.add(b1_idx);

        let pk0b = _mm_loadu_si128(q0.add(b1_idx * 16) as *const __m128i);
        let w0b = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk0b, 4), mask_lo), _mm_and_si128(pk0b, mask_lo)), bias8);
        let pf0b = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0b, w0b), _mm256_sign_epi8(xbb, w0b)), ones16));
        acc0b = _mm256_fmadd_ps(pf0b, _mm256_set1_ps(*s0.add(b1_idx) * dxb), acc0b);

        let pk1b = _mm_loadu_si128(q1.add(b1_idx * 16) as *const __m128i);
        let w1b = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk1b, 4), mask_lo), _mm_and_si128(pk1b, mask_lo)), bias8);
        let pf1b = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1b, w1b), _mm256_sign_epi8(xbb, w1b)), ones16));
        acc1b = _mm256_fmadd_ps(pf1b, _mm256_set1_ps(*s1.add(b1_idx) * dxb), acc1b);

        b += 2;
    }
    if b < nb {
        let xa = _mm256_loadu_si256(xq.add(b * 32) as *const __m256i);
        let dxa = *xs.add(b);

        let pk0a = _mm_loadu_si128(q0.add(b * 16) as *const __m128i);
        let w0a = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk0a, 4), mask_lo), _mm_and_si128(pk0a, mask_lo)), bias8);
        let pf0a = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0a, w0a), _mm256_sign_epi8(xa, w0a)), ones16));
        acc0a = _mm256_fmadd_ps(pf0a, _mm256_set1_ps(*s0.add(b) * dxa), acc0a);

        let pk1a = _mm_loadu_si128(q1.add(b * 16) as *const __m128i);
        let w1a = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk1a, 4), mask_lo), _mm_and_si128(pk1a, mask_lo)), bias8);
        let pf1a = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1a, w1a), _mm256_sign_epi8(xa, w1a)), ones16));
        acc1a = _mm256_fmadd_ps(pf1a, _mm256_set1_ps(*s1.add(b) * dxa), acc1a);
    }
    (
        hsum256_ps(_mm256_add_ps(acc0a, acc0b)),
        hsum256_ps(_mm256_add_ps(acc1a, acc1b)),
    )
}

// ==================== ARM64 NEON KERNELS (Apple Silicon / iOS / Android / RPi) ====================
#[cfg(target_arch = "aarch64")]
unsafe fn dot_f32_neon(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        acc = vfmaq_f32(acc, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(acc);
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

#[inline(always)]
unsafe fn dot_q4_0_scalar(q: *const u8, s: *const f32, x: *const f32, k: usize) -> f32 {
    let nb = k >> 5;
    let mut total = 0.0f32;
    for b in 0..nb {
        let qb = q.add(b * 16);
        let xb = x.add(b * 32);
        let mut acc = 0.0f32;
        for j in 0..16 {
            let byte = *qb.add(j);
            let lo = ((byte & 0x0F) as i32 - 8) as f32;
            let hi = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
            acc += lo * *xb.add(j) + hi * *xb.add(j + 16);
        }
        total += acc * *s.add(b);
    }
    total
}

#[inline(always)]
unsafe fn dot_i8_scalar(q: *const i8, x: *const f32, k: usize) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..k {
        acc += (*q.add(i) as f32) * *x.add(i);
    }
    acc
}

#[inline(always)]
unsafe fn compute_gemv_rows(
    mode: QuantMode,
    use_avx2: bool,
    q: *const u8,
    s: *const f32,
    bias: Option<*const f32>,
    x: *const f32,
    xq: Option<(*const i8, *const f32, *const f32)>,
    y: *mut f32,
    r_start: usize,
    r_end: usize,
    k: usize,
) {
    match mode {
        QuantMode::Int8 => {
            let qi = q as *const i8;
            let mut o = r_start;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                while o + 4 <= r_end {
                    let (d0, d1, d2, d3) = dot4_i8_avx2(
                        qi.add(o * k),
                        qi.add((o + 1) * k),
                        qi.add((o + 2) * k),
                        qi.add((o + 3) * k),
                        x,
                        k,
                    );
                    let mut v0 = d0 * *s.add(o);
                    let mut v1 = d1 * *s.add(o + 1);
                    let mut v2 = d2 * *s.add(o + 2);
                    let mut v3 = d3 * *s.add(o + 3);
                    if let Some(b) = bias {
                        v0 += *b.add(o);
                        v1 += *b.add(o + 1);
                        v2 += *b.add(o + 2);
                        v3 += *b.add(o + 3);
                    }
                    *y.add(o) = v0;
                    *y.add(o + 1) = v1;
                    *y.add(o + 2) = v2;
                    *y.add(o + 3) = v3;
                    o += 4;
                }
                while o < r_end {
                    let mut v = dot_i8_avx2(qi.add(o * k), x, k) * *s.add(o);
                    if let Some(b) = bias { v += *b.add(o); }
                    *y.add(o) = v;
                    o += 1;
                }
                return;
            }
            while o < r_end {
                let mut v = dot_i8_scalar(qi.add(o * k), x, k) * *s.add(o);
                if let Some(b) = bias { v += *b.add(o); }
                *y.add(o) = v;
                o += 1;
            }
        }
        QuantMode::Q4_0 => {
            let nb = k >> 5;
            let q_stride = nb * 16;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                if let Some((xqp, xsp, xbp)) = xq {
                    let mut o = r_start;
                    while o + 2 <= r_end {
                        if o + 3 < r_end {
                            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                            _mm_prefetch(q.add((o + 2) * q_stride) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(q.add((o + 3) * q_stride) as *const i8, _MM_HINT_T0);
                        }
                        let (mut v0, mut v1) = dot2_q4_0_q8_0_avx2(
                            q.add(o * q_stride),
                            s.add(o * nb),
                            q.add((o + 1) * q_stride),
                            s.add((o + 1) * nb),
                            xqp,
                            xsp,
                            xbp,
                            k,
                        );
                        if let Some(b) = bias {
                            v0 += *b.add(o);
                            v1 += *b.add(o + 1);
                        }
                        *y.add(o) = v0;
                        *y.add(o + 1) = v1;
                        o += 2;
                    }
                    while o < r_end {
                        let mut v = dot_q4_0_q8_0_avx2(q.add(o * q_stride), s.add(o * nb), xqp, xsp, xbp, k);
                        if let Some(b) = bias { v += *b.add(o); }
                        *y.add(o) = v;
                        o += 1;
                    }
                    return;
                }
            }
            for o in r_start..r_end {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 && o + 1 < r_end {
                    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                    let next_q = q.add((o + 1) * q_stride) as *const i8;
                    _mm_prefetch(next_q, _MM_HINT_T0);
                    if q_stride > 64 {
                        _mm_prefetch(next_q.add(64), _MM_HINT_T0);
                    }
                    _mm_prefetch(s.add((o + 1) * nb) as *const i8, _MM_HINT_T0);
                }
                #[cfg(target_arch = "x86_64")]
                let mut v = if use_avx2 {
                    dot_q4_0_avx2(q.add(o * q_stride), s.add(o * nb), x, k)
                } else {
                    dot_q4_0_scalar(q.add(o * q_stride), s.add(o * nb), x, k)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let mut v = dot_q4_0_scalar(q.add(o * q_stride), s.add(o * nb), x, k);
                if let Some(b) = bias { v += *b.add(o); }
                *y.add(o) = v;
            }
        }
    }
}

/// Cache-blocked GEMM: iterates rows in the outer loop so each quantized weight row
/// stays hot in L1 cache across all `n_tok` tokens!
#[inline(always)]
unsafe fn compute_gemm_rows(
    mode: QuantMode,
    use_avx2: bool,
    q: *const u8,
    s: *const f32,
    bias: Option<*const f32>,
    x_batch: *const f32,
    x_packed: Option<*const f32>,
    y_batch: *mut f32,
    n_tok: usize,
    r_start: usize,
    r_end: usize,
    m: usize,
    k: usize,
) {
    match mode {
        QuantMode::Int8 => {
            let qi = q as *const i8;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && n_tok >= 4 {
                let mut o = r_start;
                while o + 2 <= r_end {
                    let row_q0 = qi.add(o * k);
                    let row_q1 = qi.add((o + 1) * k);
                    let sc0 = *s.add(o);
                    let sc1 = *s.add(o + 1);
                    let b0 = bias.map_or(0.0, |b| *b.add(o));
                    let b1 = bias.map_or(0.0, |b| *b.add(o + 1));
                    let mut t = 0usize;
                    while t + 4 <= n_tok {
                        let (r0, r1) = gemm_2x4_i8_avx2(
                            row_q0,
                            row_q1,
                            x_batch.add(t * k),
                            x_batch.add((t + 1) * k),
                            x_batch.add((t + 2) * k),
                            x_batch.add((t + 3) * k),
                            k,
                        );
                        *y_batch.add(t * m + o) = r0[0] * sc0 + b0;
                        *y_batch.add((t + 1) * m + o) = r0[1] * sc0 + b0;
                        *y_batch.add((t + 2) * m + o) = r0[2] * sc0 + b0;
                        *y_batch.add((t + 3) * m + o) = r0[3] * sc0 + b0;
                        *y_batch.add(t * m + o + 1) = r1[0] * sc1 + b1;
                        *y_batch.add((t + 1) * m + o + 1) = r1[1] * sc1 + b1;
                        *y_batch.add((t + 2) * m + o + 1) = r1[2] * sc1 + b1;
                        *y_batch.add((t + 3) * m + o + 1) = r1[3] * sc1 + b1;
                        t += 4;
                    }
                    while t < n_tok {
                        let xt = x_batch.add(t * k);
                        *y_batch.add(t * m + o) = dot_i8_avx2(row_q0, xt, k) * sc0 + b0;
                        *y_batch.add(t * m + o + 1) = dot_i8_avx2(row_q1, xt, k) * sc1 + b1;
                        t += 1;
                    }
                    o += 2;
                }
                while o < r_end {
                    let row_q = qi.add(o * k);
                    let sc = *s.add(o);
                    let b_val = bias.map_or(0.0, |b| *b.add(o));
                    for t in 0..n_tok {
                        let xt = x_batch.add(t * k);
                        *y_batch.add(t * m + o) = dot_i8_avx2(row_q, xt, k) * sc + b_val;
                    }
                    o += 1;
                }
                return;
            }
            for o in r_start..r_end {
                let row_q = qi.add(o * k);
                let sc = *s.add(o);
                let b_val = bias.map_or(0.0, |b| *b.add(o));
                for t in 0..n_tok {
                    let xt = x_batch.add(t * k);
                    #[cfg(target_arch = "x86_64")]
                    let d = if use_avx2 { dot_i8_avx2(row_q, xt, k) } else { dot_i8_scalar(row_q, xt, k) };
                    #[cfg(not(target_arch = "x86_64"))]
                    let d = dot_i8_scalar(row_q, xt, k);
                    *y_batch.add(t * m + o) = d * sc + b_val;
                }
            }
        }
        QuantMode::Q4_0 => {
            let nb = k >> 5;
            let q_stride = nb * 16;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                if let Some(xp_base) = x_packed {
                    let n_tiles = n_tok / 8;
                    let panel_stride = nb * 256;
                    for o in r_start..r_end {
                        let row_q = q.add(o * q_stride);
                        let row_s = s.add(o * nb);
                        let b_val = bias.map_or(0.0, |b| *b.add(o));
                        for tile in 0..n_tiles {
                            let t = tile * 8;
                            let panel = xp_base.add(tile * panel_stride);
                            let r = gemm_1x8_q4_0_packed_avx2(row_q, row_s, panel, k);
                            for u in 0..8 {
                                *y_batch.add((t + u) * m + o) = r[u] + b_val;
                            }
                        }
                    }
                    let t_rem = n_tiles * 8;
                    if t_rem < n_tok {
                        for o in r_start..r_end {
                            let row_q = q.add(o * q_stride);
                            let row_s = s.add(o * nb);
                            let b_val = bias.map_or(0.0, |b| *b.add(o));
                            let mut t = t_rem;
                            while t + 4 <= n_tok {
                                let r = gemm_1x4_q4_0_avx2(
                                    row_q, row_s,
                                    x_batch.add(t * k),
                                    x_batch.add((t + 1) * k),
                                    x_batch.add((t + 2) * k),
                                    x_batch.add((t + 3) * k),
                                    k,
                                );
                                *y_batch.add(t * m + o) = r[0] + b_val;
                                *y_batch.add((t + 1) * m + o) = r[1] + b_val;
                                *y_batch.add((t + 2) * m + o) = r[2] + b_val;
                                *y_batch.add((t + 3) * m + o) = r[3] + b_val;
                                t += 4;
                            }
                            while t < n_tok {
                                *y_batch.add(t * m + o) = dot_q4_0_avx2(row_q, row_s, x_batch.add(t * k), k) + b_val;
                                t += 1;
                            }
                        }
                    }
                    return;
                }
            }
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && n_tok >= 12 {
                // L1-resident 16x256x6 tiled SGEMM:
                // w_tile (16*256*4 = 16 KB) + x_tile (6*256*4 = 6 KB) + c_tile (16*128*4 = 8 KB) = 30 KB < 48 KB L1D!
                // Reuses each 6-token X slice 8x across 16 rows and each W tile across all n_tok tokens!
                use std::cell::RefCell;
                const MR: usize = 18;
                const KC: usize = 256;
                struct L1TileScratch {
                    w: Vec<f32>,
                    c: Vec<f32>,
                }
                thread_local! {
                    static W_TILE: RefCell<L1TileScratch> = const { RefCell::new(L1TileScratch { w: Vec::new(), c: Vec::new() }) };
                }
                W_TILE.with(|cell| {
                    let mut st = cell.borrow_mut();
                    if st.w.len() < MR * KC {
                        st.w.resize(MR * KC, 0.0);
                    }
                    if st.c.len() < MR * n_tok {
                        st.c.resize(MR * n_tok, 0.0);
                    }
                    let w_ptr = st.w.as_mut_ptr();
                    let c_ptr = st.c.as_mut_ptr();
                    let mut o_blk = r_start;
                    while o_blk < r_end {
                        let mr = (r_end - o_blk).min(MR);
                        std::ptr::write_bytes(c_ptr, 0, mr * n_tok);

                        let mut k0 = 0usize;
                        while k0 < k {
                            let kc = (k - k0).min(KC);
                            let b0 = k0 >> 5;
                            let nb_s = kc >> 5;
                            for r in 0..mr {
                                let row = o_blk + r;
                                dequant_q4_0_slice_avx2(
                                    q.add(row * q_stride),
                                    s.add(row * nb),
                                    w_ptr.add(r * kc),
                                    b0,
                                    nb_s,
                                );
                            }
                            let mut t = 0usize;
                            while t + 4 <= n_tok {
                                let xp = [
                                    x_batch.add(t * k + k0),
                                    x_batch.add((t + 1) * k + k0),
                                    x_batch.add((t + 2) * k + k0),
                                    x_batch.add((t + 3) * k + k0),
                                ];
                                let mut r = 0usize;
                                while r + 3 <= mr {
                                    let (r0, r1, r2) = sgemm_3x4_avx2(
                                        w_ptr.add(r * kc),
                                        w_ptr.add((r + 1) * kc),
                                        w_ptr.add((r + 2) * kc),
                                        xp,
                                        kc,
                                    );
                                    let c0 = c_ptr.add(r * n_tok + t);
                                    let c1 = c_ptr.add((r + 1) * n_tok + t);
                                    let c2 = c_ptr.add((r + 2) * n_tok + t);
                                    for u in 0..4 {
                                        *c0.add(u) += r0[u];
                                        *c1.add(u) += r1[u];
                                        *c2.add(u) += r2[u];
                                    }
                                    r += 3;
                                }
                                while r < mr {
                                    let cr = c_ptr.add(r * n_tok + t);
                                    let wr = w_ptr.add(r * kc);
                                    for u in 0..4 {
                                        *cr.add(u) += dot_f32_avx2(wr, xp[u], kc);
                                    }
                                    r += 1;
                                }
                                t += 4;
                            }
                            while t < n_tok {
                                let xt = x_batch.add(t * k + k0);
                                for r in 0..mr {
                                    *c_ptr.add(r * n_tok + t) += dot_f32_avx2(w_ptr.add(r * kc), xt, kc);
                                }
                                t += 1;
                            }
                            k0 += kc;
                        }

                        for r in 0..mr {
                            let row = o_blk + r;
                            let b_val = bias.map_or(0.0, |b| *b.add(row));
                            let cr = c_ptr.add(r * n_tok);
                            for t in 0..n_tok {
                                *y_batch.add(t * m + row) = *cr.add(t) + b_val;
                            }
                        }
                        o_blk += mr;
                    }
                });
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && n_tok >= 4 {
                for o in r_start..r_end {
                    let row_q = q.add(o * q_stride);
                    let row_s = s.add(o * nb);
                    let b_val = bias.map_or(0.0, |b| *b.add(o));
                    let mut t = 0usize;
                    while t + 8 <= n_tok {
                        let r = gemm_1x8_q4_0_avx2(
                            row_q, row_s,
                            [
                                x_batch.add(t * k),
                                x_batch.add((t + 1) * k),
                                x_batch.add((t + 2) * k),
                                x_batch.add((t + 3) * k),
                                x_batch.add((t + 4) * k),
                                x_batch.add((t + 5) * k),
                                x_batch.add((t + 6) * k),
                                x_batch.add((t + 7) * k),
                            ],
                            k,
                        );
                        for u in 0..8 {
                            *y_batch.add((t + u) * m + o) = r[u] + b_val;
                        }
                        t += 8;
                    }
                    while t + 4 <= n_tok {
                        let r = gemm_1x4_q4_0_avx2(
                            row_q, row_s,
                            x_batch.add(t * k),
                            x_batch.add((t + 1) * k),
                            x_batch.add((t + 2) * k),
                            x_batch.add((t + 3) * k),
                            k,
                        );
                        *y_batch.add(t * m + o) = r[0] + b_val;
                        *y_batch.add((t + 1) * m + o) = r[1] + b_val;
                        *y_batch.add((t + 2) * m + o) = r[2] + b_val;
                        *y_batch.add((t + 3) * m + o) = r[3] + b_val;
                        t += 4;
                    }
                    while t < n_tok {
                        let xt = x_batch.add(t * k);
                        *y_batch.add(t * m + o) = dot_q4_0_avx2(row_q, row_s, xt, k) + b_val;
                        t += 1;
                    }
                }
                return;
            }
            for o in r_start..r_end {
                let row_q = q.add(o * q_stride);
                let row_s = s.add(o * nb);
                let b_val = bias.map_or(0.0, |b| *b.add(o));
                for t in 0..n_tok {
                    let xt = x_batch.add(t * k);
                    #[cfg(target_arch = "x86_64")]
                    let d = if use_avx2 { dot_q4_0_avx2(row_q, row_s, xt, k) } else { dot_q4_0_scalar(row_q, row_s, xt, k) };
                    #[cfg(not(target_arch = "x86_64"))]
                    let d = dot_q4_0_scalar(row_q, row_s, xt, k);
                    *y_batch.add(t * m + o) = d + b_val;
                }
            }
        }
    }
}

pub struct CpuSimdBackend {
    use_avx2: bool,
    n_threads: usize,
    pool: PersistentPool,
}

impl CpuSimdBackend {
    pub fn new(threads: usize) -> Self {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let n_threads = threads.max(1);
        let pool = PersistentPool::new(n_threads);
        Self { use_avx2, n_threads, pool }
    }
}

impl ComputeBackend for CpuSimdBackend {
    fn name(&self) -> &'static str {
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            return "CPU x86_64 AVX2+FMA (2x4 GEMM + 4-row GEMV + SpinPool)";
        }
        #[cfg(target_arch = "aarch64")]
        return "CPU ARM64 NEON (SpinPool)";
        #[allow(unreachable_code)]
        "CPU Portable Scalar (SpinPool)"
    }

    fn threads(&self) -> usize {
        self.n_threads
    }

    fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            return unsafe { dot_f32_avx2(a.as_ptr(), b.as_ptr(), a.len()) };
        }
        #[cfg(target_arch = "aarch64")]
        return unsafe { dot_f32_neon(a.as_ptr(), b.as_ptr(), a.len()) };
        #[allow(unreachable_code)]
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    fn deltanet_step(
        &self,
        s: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        at: f32,
        bt: f32,
        hd: usize,
        y_out: &mut [f32],
    ) {
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            unsafe {
                deltanet_step_avx2(
                    s.as_mut_ptr(),
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    at,
                    bt,
                    hd,
                    y_out.as_mut_ptr(),
                );
            }
            return;
        }
        for r in 0..hd {
            let row = &mut s[r * hd..(r + 1) * hd];
            let mut dk = 0.0f32;
            for c_idx in 0..hd {
                row[c_idx] *= at;
                dk += row[c_idx] * k[c_idx];
            }
            let err = bt * (v[r] - dk);
            let mut dq = 0.0f32;
            for c_idx in 0..hd {
                row[c_idx] += err * k[c_idx];
                dq += row[c_idx] * q[c_idx];
            }
            y_out[r] = dq;
        }
    }

    fn axpy_f32(&self, dst: &mut [f32], src: &[f32], alpha: f32) {
        let n = dst.len();
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            unsafe { axpy_f32_avx2(dst.as_mut_ptr(), src.as_ptr(), alpha, n); }
            return;
        }
        for i in 0..n {
            dst[i] += alpha * src[i];
        }
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]) {
        let n = x.len();
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            unsafe { rmsnorm_avx2(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), n); }
            return;
        }
        let ss = self.dot_f32(x, x);
        let inv = 1.0f32 / (ss / (n as f32) + 1e-6f32).sqrt();
        for i in 0..n {
            out[i] = x[i] * inv * w[i];
        }
    }

    fn gemv_f32(&self, w: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        for o in 0..m {
            let row = &w[o * k..(o + 1) * k];
            let mut v = self.dot_f32(row, x);
            if let Some(b) = bias {
                v += b[o];
            }
            y[o] = v;
        }
    }

    fn gemv_quant(
        &self,
        mode: QuantMode,
        q: &[u8],
        s: &[f32],
        bias: Option<&[f32]>,
        x: &[f32],
        y: &mut [f32],
        m: usize,
        k: usize,
    ) {
        // With zero-spawn persistent pool, parallelizing M >= 384 is profitable!
        if m >= 384 && self.n_threads > 1 {
            #[cfg(target_arch = "x86_64")]
            if mode == QuantMode::Q4_0 && self.use_avx2 && (k & 31) == 0 {
                use std::cell::RefCell;
                struct Q8Scratch {
                    q: Vec<i8>,
                    s: Vec<f32>,
                    b: Vec<f32>,
                }
                thread_local! {
                    static SCRATCH: RefCell<Q8Scratch> = RefCell::new(Q8Scratch {
                        q: Vec::new(),
                        s: Vec::new(),
                        b: Vec::new(),
                    });
                }
                let nb = k >> 5;
                SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    if sc.q.len() < k { sc.q.resize(k, 0); }
                    if sc.s.len() < nb { sc.s.resize(nb, 0.0); }
                    if sc.b.len() < nb { sc.b.resize(nb, 0.0); }
                    unsafe {
                        quantize_x_q8_0_avx2(x.as_ptr(), sc.q.as_mut_ptr(), sc.s.as_mut_ptr(), sc.b.as_mut_ptr(), k);
                    }
                    self.pool.dispatch(JobDesc {
                        mode,
                        use_avx2: self.use_avx2,
                        q_ptr: q.as_ptr() as usize,
                        s_ptr: s.as_ptr() as usize,
                        bias_ptr: bias.map_or(0, |b| b.as_ptr() as usize),
                        x_ptr: x.as_ptr() as usize,
                        xq_ptr: sc.q.as_ptr() as usize,
                        xs_ptr: sc.s.as_ptr() as usize,
                        xb_ptr: sc.b.as_ptr() as usize,
                        y_ptr: y.as_mut_ptr() as usize,
                        m,
                        k,
                        n_tok: 1,
                    });
                });
                return;
            }
            self.pool.dispatch(JobDesc {
                mode,
                use_avx2: self.use_avx2,
                q_ptr: q.as_ptr() as usize,
                s_ptr: s.as_ptr() as usize,
                bias_ptr: bias.map_or(0, |b| b.as_ptr() as usize),
                x_ptr: x.as_ptr() as usize,
                xq_ptr: 0,
                xs_ptr: 0,
                xb_ptr: 0,
                y_ptr: y.as_mut_ptr() as usize,
                m,
                k,
                n_tok: 1,
            });
        } else {
            unsafe {
                compute_gemv_rows(
                    mode,
                    self.use_avx2,
                    q.as_ptr(),
                    s.as_ptr(),
                    bias.map(|b| b.as_ptr()),
                    x.as_ptr(),
                    None,
                    y.as_mut_ptr(),
                    0,
                    m,
                    k,
                );
            }
        }
    }

    fn gemm_quant(
        &self,
        mode: QuantMode,
        q: &[u8],
        s: &[f32],
        bias: Option<&[f32]>,
        x_batch: &[f32],
        y_batch: &mut [f32],
        n_tok: usize,
        m: usize,
        k: usize,
    ) {
        if n_tok == 1 {
            return self.gemv_quant(mode, q, s, bias, x_batch, y_batch, m, k);
        }
        if m >= 64 && self.n_threads > 1 {
            self.pool.dispatch(JobDesc {
                mode,
                use_avx2: self.use_avx2,
                q_ptr: q.as_ptr() as usize,
                s_ptr: s.as_ptr() as usize,
                bias_ptr: bias.map_or(0, |b| b.as_ptr() as usize),
                x_ptr: x_batch.as_ptr() as usize,
                xq_ptr: 0,
                xs_ptr: 0,
                xb_ptr: 0,
                y_ptr: y_batch.as_mut_ptr() as usize,
                m,
                k,
                n_tok,
            });
        } else {
            unsafe {
                compute_gemm_rows(
                    mode,
                    self.use_avx2,
                    q.as_ptr(),
                    s.as_ptr(),
                    bias.map(|b| b.as_ptr()),
                    x_batch.as_ptr(),
                    None,
                    y_batch.as_mut_ptr(),
                    n_tok,
                    0,
                    m,
                    m,
                    k,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "mismatch at idx {i}: got {x}, expected {y} (diff={})",
                (x - y).abs()
            );
        }
    }

    #[test]
    fn test_rmsnorm_and_dot_parity() {
        let backend = CpuSimdBackend::new(2);
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.1).collect();
        let w: Vec<f32> = (0..64).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let mut out = vec![0.0f32; 64];
        backend.rmsnorm(&x, &w, &mut out);

        let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
        let inv = 1.0f32 / (ss + 1e-6).sqrt();
        let expected: Vec<f32> = x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect();
        approx_eq(&out, &expected, 1e-5);

        let dot_simd = backend.dot_f32(&x, &w);
        let dot_ref: f32 = x.iter().zip(w.iter()).map(|(&a, &b)| a * b).sum();
        assert!((dot_simd - dot_ref).abs() < 1e-4);
    }

    #[test]
    fn test_gemv_and_gemm_int8_parity() {
        let m = 400; // >= 384 to exercise persistent worker pool
        let k = 64;
        let n_tok = 4;
        let q: Vec<u8> = (0..(m * k)).map(|i| (((i * 37 + 11) % 251) as i32 - 125) as i8 as u8).collect();
        let s: Vec<f32> = (0..m).map(|i| 0.01 + ((i % 13) as f32) * 0.002).collect();
        let bias: Vec<f32> = (0..m).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let x_batch: Vec<f32> = (0..(n_tok * k)).map(|i| ((i % 29) as f32 - 14.0) * 0.07).collect();

        let mut expected = vec![0.0f32; n_tok * m];
        for t in 0..n_tok {
            let xt = &x_batch[t * k..(t + 1) * k];
            for row in 0..m {
                let mut acc = 0.0f32;
                for c in 0..k {
                    let qv = q[row * k + c] as i8 as f32;
                    acc += qv * xt[c];
                }
                expected[t * m + row] = acc * s[row] + bias[row];
            }
        }

        let backend = CpuSimdBackend::new(4);
        let mut y_gemv = vec![0.0f32; m];
        backend.gemv_quant(QuantMode::Int8, &q, &s, Some(&bias), &x_batch[0..k], &mut y_gemv, m, k);
        approx_eq(&y_gemv, &expected[0..m], 1e-3);

        let mut y_gemm = vec![0.0f32; n_tok * m];
        backend.gemm_quant(QuantMode::Int8, &q, &s, Some(&bias), &x_batch, &mut y_gemm, n_tok, m, k);
        approx_eq(&y_gemm, &expected, 1e-3);
    }

    #[test]
    fn test_gemv_and_gemm_q4_0_parity() {
        let m = 96;
        let k = 64; // 2 blocks of 32
        let n_tok = 3;
        let q: Vec<u8> = (0..(m * (k / 2))).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
        let s: Vec<f32> = (0..(m * (k / 32))).map(|i| 0.02 + ((i % 9) as f32) * 0.003).collect();
        let x_batch: Vec<f32> = (0..(n_tok * k)).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();

        let mut expected = vec![0.0f32; n_tok * m];
        let n_blocks = k / 32;
        for t in 0..n_tok {
            let xt = &x_batch[t * k..(t + 1) * k];
            for row in 0..m {
                let mut acc = 0.0f32;
                for b in 0..n_blocks {
                    let scale = s[row * n_blocks + b];
                    let q_base = row * (k / 2) + b * 16;
                    let x_base = b * 32;
                    let mut bacc = 0.0f32;
                    for j in 0..16 {
                        let byte = q[q_base + j];
                        let lo = ((byte & 0x0F) as i32 - 8) as f32;
                        let hi = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                        bacc += lo * xt[x_base + j] + hi * xt[x_base + 16 + j];
                    }
                    acc += bacc * scale;
                }
                expected[t * m + row] = acc;
            }
        }

        // Exact FP32 activation reference (dot2_q4_0_avx2 & gemm_1x4_q4_0_avx2 operate in full FP32).
        let q8 = false;
        let reference = |x: &[f32]| -> Vec<f32> {
            let n = x.len() / k;
            let mut out = vec![0.0f32; n * m];
            for t in 0..n {
                let mut xt = x[t * k..(t + 1) * k].to_vec();
                if q8 {
                    for block in xt.chunks_mut(32) {
                        let sc = block.iter().fold(1e-8f32, |a, v| a.max(v.abs())) / 127.0;
                        for v in block {
                            *v = (*v / sc).round().clamp(-127.0, 127.0) * sc;
                        }
                    }
                }
                for row in 0..m {
                    let mut acc = 0.0f32;
                    for b in 0..n_blocks {
                        let mut bacc = 0.0f32;
                        for j in 0..16 {
                            let byte = q[row * (k / 2) + b * 16 + j];
                            let lo = ((byte & 0x0F) as i32 - 8) as f32;
                            let hi = ((byte >> 4) as i32 - 8) as f32;
                            bacc += lo * xt[b * 32 + j] + hi * xt[b * 32 + 16 + j];
                        }
                        acc += bacc * s[row * n_blocks + b];
                    }
                    out[t * m + row] = acc;
                }
            }
            out
        };

        let backend = CpuSimdBackend::new(4);
        let mut y_gemv = vec![0.0f32; m];
        backend.gemv_quant(QuantMode::Q4_0, &q, &s, None, &x_batch[0..k], &mut y_gemv, m, k);
        approx_eq(&y_gemv, &reference(&x_batch[0..k]), 1e-4);

        // Fewer than 4 tokens take the exact f32 path.
        let mut y_gemm = vec![0.0f32; n_tok * m];
        backend.gemm_quant(QuantMode::Q4_0, &q, &s, None, &x_batch, &mut y_gemm, n_tok, m, k);
        approx_eq(&y_gemm, &expected, 1e-3);

        // 5 tokens cover the 1x4 kernel and its tail.
        let x5: Vec<f32> = (0..(5 * k)).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let mut y5 = vec![0.0f32; 5 * m];
        backend.gemm_quant(QuantMode::Q4_0, &q, &s, None, &x5, &mut y5, 5, m, k);
        approx_eq(&y5, &reference(&x5), 1e-4);
    }

    #[test]
    fn test_deltanet_step_and_axpy_parity() {
        let hd = 32;
        let mut s_simd: Vec<f32> = (0..(hd * hd)).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
        let mut s_ref = s_simd.clone();
        let q: Vec<f32> = (0..hd).map(|i| ((i as f32) - 15.0) * 0.05).collect();
        let k: Vec<f32> = (0..hd).map(|i| ((i as f32) - 10.0) * 0.04).collect();
        let v: Vec<f32> = (0..hd).map(|i| ((i % 11) as f32 - 5.0) * 0.08).collect();
        let (at, bt) = (0.92f32, 0.35f32);

        let mut y_simd = vec![0.0f32; hd];
        let mut y_ref = vec![0.0f32; hd];
        for r in 0..hd {
            let row = &mut s_ref[r * hd..(r + 1) * hd];
            let mut dk = 0.0f32;
            for c in 0..hd {
                row[c] *= at;
                dk += row[c] * k[c];
            }
            let err = bt * (v[r] - dk);
            let mut dq = 0.0f32;
            for c in 0..hd {
                row[c] += err * k[c];
                dq += row[c] * q[c];
            }
            y_ref[r] = dq;
        }

        let backend = CpuSimdBackend::new(2);
        backend.deltanet_step(&mut s_simd, &q, &k, &v, at, bt, hd, &mut y_simd);
        approx_eq(&y_simd, &y_ref, 1e-5);
        approx_eq(&s_simd, &s_ref, 1e-5);

        let mut dst = vec![1.0f32; 40];
        let src: Vec<f32> = (0..40).map(|i| i as f32 * 0.5).collect();
        backend.axpy_f32(&mut dst, &src, 0.25);
        let exp_axpy: Vec<f32> = src.iter().map(|&v| 1.0 + 0.25 * v).collect();
        approx_eq(&dst, &exp_axpy, 1e-6);
    }

    #[test]
    fn test_opencl_gpu_discovery_and_parity() {
        let gpus = discover_gpus();
        if gpus.is_empty() {
            return;
        }
        if let Ok(gpu) = OpenClGpuBackend::new(0, 4) {
            let cpu = CpuSimdBackend::new(4);
            let (n_tok, m, k) = (8, 512, 64);
            let q: Vec<u8> = (0..(m * k)).map(|i| (((i * 31 + 7) % 251) as i32 - 125) as i8 as u8).collect();
            let s: Vec<f32> = (0..m).map(|i| 0.01 + ((i % 11) as f32) * 0.002).collect();
            let bias: Vec<f32> = (0..m).map(|i| ((i % 5) as f32 - 2.0) * 0.05).collect();
            let x: Vec<f32> = (0..(n_tok * k)).map(|i| ((i % 23) as f32 - 11.0) * 0.06).collect();
            let mut y_cpu = vec![0.0f32; n_tok * m];
            let mut y_gpu = vec![0.0f32; n_tok * m];
            cpu.gemm_quant(QuantMode::Int8, &q, &s, Some(&bias), &x, &mut y_cpu, n_tok, m, k);
            gpu.gemm_quant(QuantMode::Int8, &q, &s, Some(&bias), &x, &mut y_gpu, n_tok, m, k);
            approx_eq(&y_gpu, &y_cpu, 1e-2);
        }
    }
}
