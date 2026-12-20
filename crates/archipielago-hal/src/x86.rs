//! x86_64 AVX2+FMA kernels. `CpuSimdBackend::new` detects the features once; every function here
//! must only be called when `use_avx2` is true.
use std::arch::x86_64::*;

// ==================== SHARED BUILDING BLOCKS ====================
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn hsum(v: __m256) -> f32 {
    let s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s2 = _mm_hadd_ps(s4, s4);
    _mm_cvtss_f32(_mm_hadd_ps(s2, s2))
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum4(v: [__m256; 4]) -> [f32; 4] {
    [hsum(v[0]), hsum(v[1]), hsum(v[2]), hsum(v[3])]
}

/// 8 x i8 -> 8 x f32.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn cvt_i8x8(p: *const i8) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)))
}

/// One Q4_0 block (16 bytes) -> (low nibbles - 8, high nibbles - 8) as 16 x i8 each.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn unpack_q4(q: *const u8) -> (__m128i, __m128i) {
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(8);
    let packed = _mm_loadu_si128(q as *const __m128i);
    (_mm_sub_epi8(_mm_and_si128(packed, mask_lo), bias8), _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), bias8))
}

/// One Q4_0 block -> its 32 weights as 4 x f32x8, in element order.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn q4_block_f32(q: *const u8) -> [__m256; 4] {
    let (lo, hi) = unpack_q4(q);
    macro_rules! cvt {
        ($v:expr) => {
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32($v))
        };
    }
    [cvt!(lo), cvt!(_mm_srli_si128(lo, 8)), cvt!(hi), cvt!(_mm_srli_si128(hi, 8))]
}

/// `q4_block_f32` multiplied by the block scale.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn q4_block_scaled(q: *const u8, scale: f32) -> [__m256; 4] {
    let sc = _mm256_set1_ps(scale);
    let f = q4_block_f32(q);
    [_mm256_mul_ps(f[0], sc), _mm256_mul_ps(f[1], sc), _mm256_mul_ps(f[2], sc), _mm256_mul_ps(f[3], sc)]
}

/// Integer dot of one Q4_0 weight block with one Q8_0 activation block, as 8 partial f32 sums.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn q4q8_block(q: *const u8, x_i8: __m256i) -> __m256 {
    let (lo, hi) = unpack_q4(q);
    let w = _mm256_set_m128i(hi, lo);
    let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x_i8, w));
    _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)))
}

// ==================== FP32 ====================
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_f32(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc);
        i += 8;
    }
    let mut sum = hsum(acc);
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn axpy_f32(dst: *mut f32, src: *const f32, alpha: f32, n: usize) {
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= n {
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(va, _mm256_loadu_ps(src.add(i)), _mm256_loadu_ps(dst.add(i))));
        i += 8;
    }
    while i < n {
        *dst.add(i) += alpha * *src.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rmsnorm(x: *const f32, w: *const f32, out: *mut f32, n: usize) {
    let mut ss_v = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(x.add(i));
        ss_v = _mm256_fmadd_ps(xv, xv, ss_v);
        i += 8;
    }
    let mut ss = hsum(ss_v);
    while i < n {
        ss += *x.add(i) * *x.add(i);
        i += 1;
    }
    let inv = 1.0f32 / (ss / (n as f32) + 1e-6f32).sqrt();
    let inv_v = _mm256_set1_ps(inv);
    let mut j = 0usize;
    while j + 8 <= n {
        _mm256_storeu_ps(out.add(j), _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x.add(j)), inv_v), _mm256_loadu_ps(w.add(j))));
        j += 8;
    }
    while j < n {
        *out.add(j) = *x.add(j) * inv * *w.add(j);
        j += 1;
    }
}

/// Fused DeltaNet rank-1 state update + query readout for one `hd x hd` head.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn deltanet_step(s: *mut f32, q: *const f32, k: *const f32, v: *const f32, at: f32, bt: f32, hd: usize, y_out: *mut f32) {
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
        let mut dk = hsum(dk_v);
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
        let mut dq = hsum(dq_v);
        while c2 < hd {
            let rv = *row.add(c2) + err * *k.add(c2);
            *row.add(c2) = rv;
            dq += rv * *q.add(c2);
            c2 += 1;
        }
        *y_out.add(r) = dq;
    }
}

/// Pure 3x4 SGEMM microkernel (16 YMM regs, 12 FMAs per 7 loads = 1.71 FMAs/load).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn sgemm_3x4(w: [*const f32; 3], xp: [*const f32; 4], k: usize) -> [[f32; 4]; 3] {
    let mut acc = [[_mm256_setzero_ps(); 4]; 3];
    let mut i = 0usize;
    while i + 8 <= k {
        let vw = [_mm256_loadu_ps(w[0].add(i)), _mm256_loadu_ps(w[1].add(i)), _mm256_loadu_ps(w[2].add(i))];
        for t in 0..4 {
            let x = _mm256_loadu_ps(xp[t].add(i));
            for r in 0..3 {
                acc[r][t] = _mm256_fmadd_ps(vw[r], x, acc[r][t]);
            }
        }
        i += 8;
    }
    [hsum4(acc[0]), hsum4(acc[1]), hsum4(acc[2])]
}

// ==================== INT8 ====================
/// 4-row unrolled INT8 GEMV: loads each x vector ONCE for 4 output rows.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot4_i8(q: [*const i8; 4], x: *const f32, k: usize) -> [f32; 4] {
    let mut a = [_mm256_setzero_ps(); 4];
    let mut i = 0usize;
    while i + 16 <= k {
        for r in 0..4 {
            _mm_prefetch(q[r].add(i + 128), _MM_HINT_T0);
        }
        let (xv0, xv1) = (_mm256_loadu_ps(x.add(i)), _mm256_loadu_ps(x.add(i + 8)));
        for r in 0..4 {
            a[r] = _mm256_fmadd_ps(cvt_i8x8(q[r].add(i)), xv0, a[r]);
            a[r] = _mm256_fmadd_ps(cvt_i8x8(q[r].add(i + 8)), xv1, a[r]);
        }
        i += 16;
    }
    let mut s = hsum4(a);
    while i < k {
        let xv = *x.add(i);
        for r in 0..4 {
            s[r] += (*q[r].add(i) as f32) * xv;
        }
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_i8(q: *const i8, x: *const f32, k: usize) -> f32 {
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0usize;
    while i + 16 <= k {
        acc0 = _mm256_fmadd_ps(cvt_i8x8(q.add(i)), _mm256_loadu_ps(x.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(cvt_i8x8(q.add(i + 8)), _mm256_loadu_ps(x.add(i + 8)), acc1);
        i += 16;
    }
    let mut sum = hsum(_mm256_add_ps(acc0, acc1));
    while i < k {
        sum += (*q.add(i) as f32) * *x.add(i);
        i += 1;
    }
    sum
}

/// 2-row x 4-token INT8 GEMM microkernel (14 YMM live, zero spills): dequantizes each weight row
/// ONCE for 4 tokens.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn gemm_2x4_i8(q0: *const i8, q1: *const i8, x: [*const f32; 4], k: usize) -> ([f32; 4], [f32; 4]) {
    let (mut c0, mut c1) = ([_mm256_setzero_ps(); 4], [_mm256_setzero_ps(); 4]);
    let mut i = 0usize;
    while i + 8 <= k {
        let (w0, w1) = (cvt_i8x8(q0.add(i)), cvt_i8x8(q1.add(i)));
        for t in 0..4 {
            let vx = _mm256_loadu_ps(x[t].add(i));
            c0[t] = _mm256_fmadd_ps(w0, vx, c0[t]);
            c1[t] = _mm256_fmadd_ps(w1, vx, c1[t]);
        }
        i += 8;
    }
    let (mut r0, mut r1) = (hsum4(c0), hsum4(c1));
    while i < k {
        let (fw0, fw1) = (*q0.add(i) as f32, *q1.add(i) as f32);
        for t in 0..4 {
            r0[t] += fw0 * *x[t].add(i);
        }
        for t in 0..4 {
            r1[t] += fw1 * *x[t].add(i);
        }
        i += 1;
    }
    (r0, r1)
}

// ==================== Q4_0 ====================
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_q4_0(q: *const u8, s: *const f32, x: *const f32, k: usize) -> f32 {
    let mut total = _mm256_setzero_ps();
    for b in 0..(k >> 5) {
        let f = q4_block_f32(q.add(b * 16));
        let xb = x.add(b * 32);
        let mut acc = _mm256_mul_ps(f[0], _mm256_loadu_ps(xb));
        acc = _mm256_fmadd_ps(f[1], _mm256_loadu_ps(xb.add(8)), acc);
        acc = _mm256_fmadd_ps(f[2], _mm256_loadu_ps(xb.add(16)), acc);
        acc = _mm256_fmadd_ps(f[3], _mm256_loadu_ps(xb.add(24)), acc);
        total = _mm256_fmadd_ps(acc, _mm256_set1_ps(*s.add(b)), total);
    }
    hsum(total)
}

/// Q4_0 GEMM for `N` tokens (4 or 8): unpacks each weight block ONCE for all tokens.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn gemm_1xn_q4_0<const N: usize>(q: *const u8, s: *const f32, x: [*const f32; N], k: usize) -> [f32; N] {
    let mut a = [_mm256_setzero_ps(); N];
    for b in 0..(k >> 5) {
        let f = q4_block_scaled(q.add(b * 16), *s.add(b));
        let off = b * 32;
        for t in 0..N {
            let p = x[t].add(off);
            for j in 0..4 {
                a[t] = _mm256_fmadd_ps(f[j], _mm256_loadu_ps(p.add(8 * j)), a[t]);
            }
        }
    }
    let mut out = [0.0f32; N];
    for t in 0..N {
        out[t] = hsum(a[t]);
    }
    out
}

/// Dequantizes `nb_slice` Q4_0 blocks starting at block `b0` into L1-resident FP32.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dequant_q4_0_slice(q: *const u8, s: *const f32, dst: *mut f32, b0: usize, nb_slice: usize) {
    for b in 0..nb_slice {
        let bi = b0 + b;
        let f = q4_block_scaled(q.add(bi * 16), *s.add(bi));
        for j in 0..4 {
            _mm256_storeu_ps(dst.add(b * 32 + 8 * j), f[j]);
        }
    }
}

/// Quantizes activations `x[k]` into Q8_0 blocks (`xq`, per-block scale `xs`).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn quantize_x_q8_0(x: *const f32, xq: *mut i8, xs: *mut f32, k: usize) {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    for b in 0..(k >> 5) {
        let xp = x.add(b * 32);
        let v = [_mm256_loadu_ps(xp), _mm256_loadu_ps(xp.add(8)), _mm256_loadu_ps(xp.add(16)), _mm256_loadu_ps(xp.add(24))];
        let m0 = _mm256_max_ps(_mm256_and_ps(v[0], abs_mask), _mm256_and_ps(v[1], abs_mask));
        let m1 = _mm256_max_ps(_mm256_and_ps(v[2], abs_mask), _mm256_and_ps(v[3], abs_mask));
        let m = _mm256_max_ps(m0, m1);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));

        let d = amax / 127.0f32;
        let inv_v = _mm256_set1_ps(if d > 0.0 { 127.0f32 / amax } else { 0.0f32 });
        macro_rules! q {
            ($j:expr) => {
                _mm256_cvtps_epi32(_mm256_mul_ps(v[$j], inv_v))
            };
        }
        let i = [q!(0), q!(1), q!(2), q!(3)];
        let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i[0], i[1]), 0xD8);
        let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i[2], i[3]), 0xD8);
        _mm256_storeu_si256(xq.add(b * 32) as *mut __m256i, _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8));
        *xs.add(b) = d;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_q4_0_q8_0(q: *const u8, s: *const f32, xq: *const i8, xs: *const f32, k: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for b in 0..(k >> 5) {
        let pf = q4q8_block(q.add(b * 16), _mm256_loadu_si256(xq.add(b * 32) as *const __m256i));
        acc = _mm256_fmadd_ps(pf, _mm256_set1_ps(*s.add(b) * *xs.add(b)), acc);
    }
    hsum(acc)
}

/// Two Q4_0 rows against one Q8_0 activation vector, with even/odd-block accumulators per row.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot2_q4_0_q8_0(q: [*const u8; 2], s: [*const f32; 2], xq: *const i8, xs: *const f32, k: usize) -> (f32, f32) {
    let nb = k >> 5;
    let (mut acc0a, mut acc0b, mut acc1a, mut acc1b) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
    macro_rules! block {
        ($b:expr, $a0:ident, $a1:ident) => {{
            let xv = _mm256_loadu_si256(xq.add($b * 32) as *const __m256i);
            let dx = *xs.add($b);
            $a0 = _mm256_fmadd_ps(q4q8_block(q[0].add($b * 16), xv), _mm256_set1_ps(*s[0].add($b) * dx), $a0);
            $a1 = _mm256_fmadd_ps(q4q8_block(q[1].add($b * 16), xv), _mm256_set1_ps(*s[1].add($b) * dx), $a1);
        }};
    }
    let mut b = 0usize;
    while b + 2 <= nb {
        block!(b, acc0a, acc1a);
        block!(b + 1, acc0b, acc1b);
        b += 2;
    }
    if b < nb {
        block!(b, acc0a, acc1a);
    }
    (hsum(_mm256_add_ps(acc0a, acc0b)), hsum(_mm256_add_ps(acc1a, acc1b)))
}
