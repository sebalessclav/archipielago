//! Multi-threaded SIMD CPU backend: x86_64 AVX2+FMA (`x86`), ARM64 NEON and portable scalar
//! kernels, with row-parallel GEMV/GEMM dispatched over the persistent worker pool.
use crate::pool::{JobDesc, PersistentPool};
#[cfg(target_arch = "x86_64")]
use crate::x86;
use crate::{ComputeBackend, QuantMode};

/// Picks the AVX2 expression when available (x86_64 + runtime-detected), else the scalar one.
macro_rules! pick {
    ($avx2:expr, $simd:expr, $scalar:expr) => {{
        #[cfg(target_arch = "x86_64")]
        let v = if $avx2 { $simd } else { $scalar };
        #[cfg(not(target_arch = "x86_64"))]
        let v = {
            let _ = $avx2;
            $scalar
        };
        v
    }};
}

// ==================== PORTABLE KERNELS ====================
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
    let mut total = 0.0f32;
    for b in 0..(k >> 5) {
        let (qb, xb) = (q.add(b * 16), x.add(b * 32));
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
unsafe fn add_bias(v: f32, bias: Option<*const f32>, o: usize) -> f32 {
    match bias {
        Some(b) => v + *b.add(o),
        None => v,
    }
}

// ==================== ROW-RANGE GEMV / GEMM (called per worker) ====================
/// `y[r_start..r_end] = W[r_start..r_end] @ x (+ bias)`. `xq` = Q8_0-quantized `x` (Q4_0 + AVX2 only).
#[inline(always)]
#[allow(clippy::too_many_arguments, unused_mut)]
pub(crate) unsafe fn compute_gemv_rows(mode: QuantMode, use_avx2: bool, q: *const u8, s: *const f32, bias: Option<*const f32>, x: *const f32, xq: Option<(*const i8, *const f32)>, y: *mut f32, r_start: usize, r_end: usize, k: usize) {
    let mut o = r_start;
    match mode {
        QuantMode::Int8 => {
            let qi = q as *const i8;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                while o + 4 <= r_end {
                    let d = x86::dot4_i8([qi.add(o * k), qi.add((o + 1) * k), qi.add((o + 2) * k), qi.add((o + 3) * k)], x, k);
                    for r in 0..4 {
                        *y.add(o + r) = add_bias(d[r] * *s.add(o + r), bias, o + r);
                    }
                    o += 4;
                }
            }
            for o in o..r_end {
                let d = pick!(use_avx2, x86::dot_i8(qi.add(o * k), x, k), dot_i8_scalar(qi.add(o * k), x, k));
                *y.add(o) = add_bias(d * *s.add(o), bias, o);
            }
        }
        QuantMode::Q4_0 => {
            let nb = k >> 5;
            let q_stride = nb * 16;
            #[cfg(target_arch = "x86_64")]
            if let (true, Some((xqp, xsp))) = (use_avx2, xq) {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                while o + 2 <= r_end {
                    if o + 3 < r_end {
                        _mm_prefetch(q.add((o + 2) * q_stride) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(q.add((o + 3) * q_stride) as *const i8, _MM_HINT_T0);
                    }
                    let (v0, v1) = x86::dot2_q4_0_q8_0([q.add(o * q_stride), q.add((o + 1) * q_stride)], [s.add(o * nb), s.add((o + 1) * nb)], xqp, xsp, k);
                    *y.add(o) = add_bias(v0, bias, o);
                    *y.add(o + 1) = add_bias(v1, bias, o + 1);
                    o += 2;
                }
                for o in o..r_end {
                    *y.add(o) = add_bias(x86::dot_q4_0_q8_0(q.add(o * q_stride), s.add(o * nb), xqp, xsp, k), bias, o);
                }
                return;
            }
            let _ = xq;
            for o in o..r_end {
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
                let v = pick!(use_avx2, x86::dot_q4_0(q.add(o * q_stride), s.add(o * nb), x, k), dot_q4_0_scalar(q.add(o * q_stride), s.add(o * nb), x, k));
                *y.add(o) = add_bias(v, bias, o);
            }
        }
    }
}

/// Cache-blocked GEMM over rows `r_start..r_end`: each quantized weight row stays hot in L1 across all
/// `n_tok` tokens. `x` is `[n_tok, k]`, `y` is `[n_tok, m]`.
#[inline(always)]
#[allow(clippy::too_many_arguments, unused_mut)]
pub(crate) unsafe fn compute_gemm_rows(mode: QuantMode, use_avx2: bool, q: *const u8, s: *const f32, bias: Option<*const f32>, x: *const f32, y: *mut f32, n_tok: usize, r_start: usize, r_end: usize, m: usize, k: usize) {
    let b_at = |o: usize| bias.map_or(0.0, |b| *b.add(o));
    let xt = |t: usize| x.add(t * k);
    match mode {
        QuantMode::Int8 => {
            let qi = q as *const i8;
            let mut o = r_start;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && n_tok >= 4 {
                while o + 2 <= r_end {
                    let (row0, row1) = (qi.add(o * k), qi.add((o + 1) * k));
                    let (sc0, sc1, b0, b1) = (*s.add(o), *s.add(o + 1), b_at(o), b_at(o + 1));
                    let mut t = 0usize;
                    while t + 4 <= n_tok {
                        let (r0, r1) = x86::gemm_2x4_i8(row0, row1, [xt(t), xt(t + 1), xt(t + 2), xt(t + 3)], k);
                        for u in 0..4 {
                            *y.add((t + u) * m + o) = r0[u] * sc0 + b0;
                        }
                        for u in 0..4 {
                            *y.add((t + u) * m + o + 1) = r1[u] * sc1 + b1;
                        }
                        t += 4;
                    }
                    for t in t..n_tok {
                        *y.add(t * m + o) = x86::dot_i8(row0, xt(t), k) * sc0 + b0;
                        *y.add(t * m + o + 1) = x86::dot_i8(row1, xt(t), k) * sc1 + b1;
                    }
                    o += 2;
                }
            }
            for o in o..r_end {
                let (row_q, sc, b_val) = (qi.add(o * k), *s.add(o), b_at(o));
                for t in 0..n_tok {
                    let d = pick!(use_avx2, x86::dot_i8(row_q, xt(t), k), dot_i8_scalar(row_q, xt(t), k));
                    *y.add(t * m + o) = d * sc + b_val;
                }
            }
        }
        QuantMode::Q4_0 => {
            let nb = k >> 5;
            let q_stride = nb * 16;
            let row = |o: usize| (q.add(o * q_stride), s.add(o * nb));
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && n_tok >= 12 {
                // L1-resident tiled SGEMM: an MR x KC FP32 weight tile is dequantized once and reused
                // across all tokens through the 3x4 microkernel; partial sums accumulate in `c`.
                use std::cell::RefCell;
                const MR: usize = 18;
                const KC: usize = 256;
                thread_local! {
                    static TILE: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
                }
                TILE.with(|cell| {
                    let (w, c) = &mut *cell.borrow_mut();
                    if w.len() < MR * KC {
                        w.resize(MR * KC, 0.0);
                    }
                    if c.len() < MR * n_tok {
                        c.resize(MR * n_tok, 0.0);
                    }
                    let (w_ptr, c_ptr) = (w.as_mut_ptr(), c.as_mut_ptr());
                    let mut o_blk = r_start;
                    while o_blk < r_end {
                        let mr = (r_end - o_blk).min(MR);
                        std::ptr::write_bytes(c_ptr, 0, mr * n_tok);
                        let mut k0 = 0usize;
                        while k0 < k {
                            let kc = (k - k0).min(KC);
                            for r in 0..mr {
                                let (rq, rs) = row(o_blk + r);
                                x86::dequant_q4_0_slice(rq, rs, w_ptr.add(r * kc), k0 >> 5, kc >> 5);
                            }
                            let mut t = 0usize;
                            while t + 4 <= n_tok {
                                let xp = [xt(t).add(k0), xt(t + 1).add(k0), xt(t + 2).add(k0), xt(t + 3).add(k0)];
                                let mut r = 0usize;
                                while r + 3 <= mr {
                                    let acc = x86::sgemm_3x4([w_ptr.add(r * kc), w_ptr.add((r + 1) * kc), w_ptr.add((r + 2) * kc)], xp, kc);
                                    for (i, row_acc) in acc.iter().enumerate() {
                                        let cr = c_ptr.add((r + i) * n_tok + t);
                                        for u in 0..4 {
                                            *cr.add(u) += row_acc[u];
                                        }
                                    }
                                    r += 3;
                                }
                                for r in r..mr {
                                    let cr = c_ptr.add(r * n_tok + t);
                                    for u in 0..4 {
                                        *cr.add(u) += x86::dot_f32(w_ptr.add(r * kc), xp[u], kc);
                                    }
                                }
                                t += 4;
                            }
                            for t in t..n_tok {
                                for r in 0..mr {
                                    *c_ptr.add(r * n_tok + t) += x86::dot_f32(w_ptr.add(r * kc), xt(t).add(k0), kc);
                                }
                            }
                            k0 += kc;
                        }
                        for r in 0..mr {
                            let b_val = b_at(o_blk + r);
                            for t in 0..n_tok {
                                *y.add(t * m + o_blk + r) = *c_ptr.add(r * n_tok + t) + b_val;
                            }
                        }
                        o_blk += mr;
                    }
                });
                return;
            }
            for o in r_start..r_end {
                let ((row_q, row_s), b_val) = (row(o), b_at(o));
                let mut t = 0usize;
                // 1x8 then 1x4 token tiles: each weight block is unpacked once per tile.
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    while t + 8 <= n_tok {
                        let r = x86::gemm_1xn_q4_0::<8>(row_q, row_s, [xt(t), xt(t + 1), xt(t + 2), xt(t + 3), xt(t + 4), xt(t + 5), xt(t + 6), xt(t + 7)], k);
                        for u in 0..8 {
                            *y.add((t + u) * m + o) = r[u] + b_val;
                        }
                        t += 8;
                    }
                    while t + 4 <= n_tok {
                        let r = x86::gemm_1xn_q4_0::<4>(row_q, row_s, [xt(t), xt(t + 1), xt(t + 2), xt(t + 3)], k);
                        for u in 0..4 {
                            *y.add((t + u) * m + o) = r[u] + b_val;
                        }
                        t += 4;
                    }
                }
                for t in t..n_tok {
                    let d = pick!(use_avx2, x86::dot_q4_0(row_q, row_s, xt(t), k), dot_q4_0_scalar(row_q, row_s, xt(t), k));
                    *y.add(t * m + o) = d + b_val;
                }
            }
        }
    }
}

// ==================== BACKEND ====================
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
        Self { use_avx2, n_threads, pool: PersistentPool::new(n_threads) }
    }

    #[allow(clippy::too_many_arguments)]
    fn job(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize, n_tok: usize) -> JobDesc {
        JobDesc {
            mode,
            use_avx2: self.use_avx2,
            q_ptr: q.as_ptr() as usize,
            s_ptr: s.as_ptr() as usize,
            bias_ptr: bias.map_or(0, |b| b.as_ptr() as usize),
            x_ptr: x.as_ptr() as usize,
            xq_ptr: 0,
            xs_ptr: 0,
            y_ptr: y.as_mut_ptr() as usize,
            m,
            k,
            n_tok,
            task: 0,
        }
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

    fn parallel_for(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n <= 1 || self.n_threads <= 1 {
            (0..n).for_each(f);
        } else {
            self.pool.run_tasks(n, f);
        }
    }

    fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            return unsafe { x86::dot_f32(a.as_ptr(), b.as_ptr(), a.len()) };
        }
        #[cfg(target_arch = "aarch64")]
        return unsafe { dot_f32_neon(a.as_ptr(), b.as_ptr(), a.len()) };
        #[allow(unreachable_code)]
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    fn deltanet_step(&self, s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], at: f32, bt: f32, hd: usize, y_out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            unsafe { x86::deltanet_step(s.as_mut_ptr(), q.as_ptr(), k.as_ptr(), v.as_ptr(), at, bt, hd, y_out.as_mut_ptr()) };
            return;
        }
        for r in 0..hd {
            let row = &mut s[r * hd..(r + 1) * hd];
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
            y_out[r] = dq;
        }
    }

    fn axpy_f32(&self, dst: &mut [f32], src: &[f32], alpha: f32) {
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            unsafe { x86::axpy_f32(dst.as_mut_ptr(), src.as_ptr(), alpha, dst.len()) };
            return;
        }
        for i in 0..dst.len() {
            dst[i] += alpha * src[i];
        }
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]) {
        let n = x.len();
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            unsafe { x86::rmsnorm(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), n) };
            return;
        }
        let inv = 1.0f32 / (self.dot_f32(x, x) / (n as f32) + 1e-6f32).sqrt();
        for i in 0..n {
            out[i] = x[i] * inv * w[i];
        }
    }

    fn gemv_f32(&self, w: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        for o in 0..m {
            let v = self.dot_f32(&w[o * k..(o + 1) * k], x);
            y[o] = match bias {
                Some(b) => v + b[o],
                None => v,
            };
        }
    }

    fn gemv_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        // With zero-spawn persistent pool, parallelizing M >= 384 is profitable!
        if m < 384 || self.n_threads <= 1 {
            unsafe { compute_gemv_rows(mode, self.use_avx2, q.as_ptr(), s.as_ptr(), bias.map(|b| b.as_ptr()), x.as_ptr(), None, y.as_mut_ptr(), 0, m, k) };
            return;
        }
        let mut jd = self.job(mode, q, s, bias, x, y, m, k, 1);
        // Q4_0: quantize the activations to Q8_0 once, then every worker uses integer dot products.
        #[cfg(target_arch = "x86_64")]
        if mode == QuantMode::Q4_0 && self.use_avx2 && (k & 31) == 0 {
            use std::cell::RefCell;
            thread_local! {
                static Q8: RefCell<(Vec<i8>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
            }
            Q8.with(|cell| {
                let (xq, xs) = &mut *cell.borrow_mut();
                if xq.len() < k {
                    xq.resize(k, 0);
                }
                if xs.len() < (k >> 5) {
                    xs.resize(k >> 5, 0.0);
                }
                unsafe { x86::quantize_x_q8_0(x.as_ptr(), xq.as_mut_ptr(), xs.as_mut_ptr(), k) };
                jd.xq_ptr = xq.as_ptr() as usize;
                jd.xs_ptr = xs.as_ptr() as usize;
                self.pool.dispatch(jd);
            });
            return;
        }
        self.pool.dispatch(jd);
    }

    fn gemm_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x_batch: &[f32], y_batch: &mut [f32], n_tok: usize, m: usize, k: usize) {
        if n_tok == 1 {
            return self.gemv_quant(mode, q, s, bias, x_batch, y_batch, m, k);
        }
        if m >= 64 && self.n_threads > 1 {
            self.pool.dispatch(self.job(mode, q, s, bias, x_batch, y_batch, m, k, n_tok));
        } else {
            unsafe { compute_gemm_rows(mode, self.use_avx2, q.as_ptr(), s.as_ptr(), bias.map(|b| b.as_ptr()), x_batch.as_ptr(), y_batch.as_mut_ptr(), n_tok, 0, m, m, k) };
        }
    }
}
