//! Scalar activations, FP16 conversion, the AVX2 kernels the engine uses outside the backend trait
//! (FP16 KV-cache dot/axpy, softmax, SwiGLU) and the small per-element blocks shared by decode,
//! batched prefill and the trainer.
use archipielago_format::ModelConfig;

/// Taylor coefficients 1/12! .. 1/0! of the `expf` polynomial (IEEE-exact compile-time divisions).
const EXP_POLY: [f64; 13] = {
    let f = [479_001_600.0, 39_916_800.0, 3_628_800.0, 362_880.0, 40_320.0, 5_040.0, 720.0, 120.0, 24.0, 6.0, 2.0, 1.0, 1.0];
    let mut c = [0.0f64; 13];
    let mut i = 0;
    while i < 13 {
        c[i] = 1.0 / f[i];
        i += 1;
    }
    c
};

/// Correctly rounded `e^x`: a degree-12 f64 polynomial (relative error ~1e-16) rounded once to f32.
/// It gives the same bits as a correctly rounded libm `expf` (checked against the Windows UCRT on 2e7
/// inputs), but the UCRT `expf` costs ~300 ns a call, which made every scalar SiLU/sigmoid/softplus
/// and the vocab-wide training softmax the slowest part of the CPU path. `k` is rounded half away from
/// zero by truncation plus a fix-up, because `f64::round` is a libm call on baseline x86_64 (same bits
/// as the `round()` version on every f32 input, checked exhaustively).
#[inline(always)]
pub(crate) fn expf(x: f32) -> f32 {
    if !(x <= 89.0) {
        return if x.is_nan() { x } else { f32::INFINITY };
    }
    if x < -104.0 {
        return 0.0;
    }
    let x = x as f64;
    let t = x * std::f64::consts::LOG2_E;
    let (ti, fr) = (t as i64, t - (t as i64) as f64);
    let k = (ti + (fr >= 0.5) as i64 - (fr <= -0.5) as i64) as f64;
    let r = (x - k * 6.931_471_803_691_238_164_9e-1) - k * 1.908_214_929_270_587_700_02e-10;
    let p = EXP_POLY[1..].iter().fold(EXP_POLY[0], |p, &c| p * r + c);
    // Split 2^k in two factors so subnormal results (k down to -151) stay exact before rounding.
    let k = k as i64;
    (p * f64::from_bits(((k / 2 + 1023) as u64) << 52) * f64::from_bits(((k - k / 2 + 1023) as u64) << 52)) as f32
}

#[inline(always)]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0f32 + expf(-x))
}

#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + expf(-x))
}

/// Odd atanh-series coefficients 1/23 .. 1/3 of `ln1pf` (IEEE-exact compile-time divisions).
const LN1P_POLY: [f64; 11] = {
    let mut c = [0.0f64; 11];
    let mut i = 0;
    while i < 11 {
        c[i] = 1.0 / (23 - 2 * i) as f64;
        i += 1;
    }
    c
};

/// `ln(1 + x)` through an f64 atanh series (same bits as the UCRT `ln_1p` on 3e7 inputs, ~3x faster).
/// Arguments below 1e-5 (where the UCRT rounds differently in rare cases), negative or non-finite
/// ones go to libm.
#[inline(always)]
pub(crate) fn ln1pf(x: f32) -> f32 {
    if !(x >= 1e-5) || x.is_infinite() {
        return x.ln_1p();
    }
    let u = 1.0 + x as f64; // exact: x has 24 significant bits and x >= 1e-5
    let bits = u.to_bits();
    let mut e = ((bits >> 52) & 0x7FF) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let p = LN1P_POLY[1..].iter().fold(LN1P_POLY[0], |p, &c| p * s2 + c);
    let e = e as f64;
    ((e * 6.931_471_803_691_238_164_9e-1 + (2.0 * s + 2.0 * s * s2 * p)) + e * 1.908_214_929_270_587_700_02e-10) as f32
}

#[inline(always)]
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { ln1pf(expf(x)) }
}

#[inline(always)]
pub(crate) fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7BFF
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

#[inline(always)]
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    match exp {
        0 => f32::from_bits(sign),
        31 => f32::from_bits(sign | 0x7F80_0000 | (mant << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13)),
    }
}

/// Relative-distance RoPE tables `[max_w, head_dim/2]` (theta 1e6 for Qwen-style `pos_mode == 2`).
pub(crate) fn rope_tables(cfg: &ModelConfig) -> (Vec<f32>, Vec<f32>, usize) {
    let max_w = cfg.local_windows.iter().copied().max().unwrap_or(512).max(16);
    let ahd = cfg.d_model / cfg.attn_heads;
    let half = ahd / 2;
    let rope_theta = if cfg.pos_mode == 2 { 1_000_000.0f32 } else { 10_000.0f32 };
    let mut cos_tab = vec![0.0f32; max_w * half];
    let mut sin_tab = vec![0.0f32; max_w * half];
    for dist in 0..max_w {
        for j in 0..half {
            let freq = rope_theta.powf(-(2.0 * (j as f32)) / (ahd as f32));
            let ang = (dist as f32) * freq;
            cos_tab[dist * half + j] = ang.cos();
            sin_tab[dist * half + j] = ang.sin();
        }
    }
    (cos_tab, sin_tab, max_w)
}

/// One step of the width-4 causal depthwise conv (RG-LRU / DeltaNet): returns `silu(conv)` and
/// shifts the 3-tap history `cs`.
#[inline(always)]
pub(crate) fn conv4_silu(cw: &[f32], cb: f32, cs: &mut [f32], u: f32) -> f32 {
    let y = conv4_tap(cw, cb, [cs[0], cs[1], cs[2]], u);
    cs[0] = cs[1];
    cs[1] = cs[2];
    cs[2] = u;
    y
}

/// `silu(conv)` of input `u` given the three previous inputs `prev` (oldest first).
#[inline(always)]
pub(crate) fn conv4_tap(cw: &[f32], cb: f32, prev: [f32; 3], u: f32) -> f32 {
    silu(prev[0] * cw[0] + prev[1] * cw[1] + prev[2] * cw[2] + u * cw[3] + cb)
}

/// Applies `conv4_silu` channel-wise: `out[j] = conv(input[j])` with per-channel history in `c`.
#[inline(always)]
pub(crate) fn conv4_silu_vec(conv_w: &[f32], conv_b: &[f32], c: &mut [f32], input: &[f32], out: &mut [f32]) {
    for j in 0..out.len() {
        out[j] = conv4_silu(&conv_w[j * 4..(j + 1) * 4], conv_b[j], &mut c[j * 3..(j + 1) * 3], input[j]);
    }
}

/// One RG-LRU channel step: returns the new state and `y = h * silu(gate)`; `rate = softplus(log_rate)`.
#[inline(always)]
pub(crate) fn rglru_cell(h: f32, dt2: f32, rate: f32, vc: f32, gate: f32) -> (f32, f32) {
    let dt = softplus(dt2);
    let a = expf(-dt * rate).clamp(1e-4, 0.99995);
    let om = (1.0 - a * a).max(1e-6);
    let h = a * h + om.sqrt() * vc;
    (h, h * silu(gate))
}

/// RG-LRU gated recurrence over all channels: updates `h` in place and writes `y`.
#[inline(always)]
pub(crate) fn rglru_update(h: &mut [f32], dt2: &[f32], log_rate: &[f32], vc: &[f32], gate: &[f32], y: &mut [f32]) {
    for j in 0..h.len() {
        (h[j], y[j]) = rglru_cell(h[j], dt2[j], softplus(log_rate[j]), vc[j], gate[j]);
    }
}

/// DeltaNet q/k normalization: `qh = l2norm(silu(q))`, `kh` (the conv output) l2-normalized in place.
#[inline(always)]
pub(crate) fn deltanet_qk_norm(q: &[f32], qh: &mut [f32], kh: &mut [f32]) {
    let (mut qn, mut kn) = (0.0f32, 0.0f32);
    for j in 0..qh.len() {
        qh[j] = silu(q[j]);
        qn += qh[j] * qh[j];
        kn += kh[j] * kh[j];
    }
    let iq = 1.0f32 / qn.sqrt().max(1e-6);
    let ik = 1.0f32 / kn.sqrt().max(1e-6);
    for j in 0..qh.len() {
        qh[j] *= iq;
        kh[j] *= ik;
    }
}

/// DeltaNet head inputs: `q = l2norm(silu(q))`, `k = l2norm(k_conv)`, `v` straight from the projection.
#[inline(always)]
pub(crate) fn deltanet_head_inputs(qkv: &[f32], k_conv: &[f32], inner: usize, hd: usize, h: usize, qh: &mut [f32], kh: &mut [f32], vh: &mut [f32]) {
    kh[..hd].copy_from_slice(&k_conv[h * hd..(h + 1) * hd]);
    vh[..hd].copy_from_slice(&qkv[2 * inner + h * hd..2 * inner + (h + 1) * hd]);
    deltanet_qk_norm(&qkv[h * hd..(h + 1) * hd], &mut qh[..hd], &mut kh[..hd]);
}

/// Top-2 expert routing with bias: returns `(e0, p0, e1, p1)` with softmax-renormalized weights.
#[inline(always)]
pub(crate) fn top2_route(r_log: &[f32], exp_bias: &[f32]) -> (usize, f32, usize, f32) {
    let (mut e0, mut e1) = (0usize, 1usize);
    let (mut s0, mut s1) = (-1e30f32, -1e30f32);
    for e in 0..r_log.len() {
        let v = r_log[e] + exp_bias[e];
        if v > s0 {
            s1 = s0;
            e1 = e0;
            s0 = v;
            e0 = e;
        } else if v > s1 {
            s1 = v;
            e1 = e;
        }
    }
    let mx = s0.max(s1);
    let p0_raw = expf(s0 - mx);
    let p1_raw = expf(s1 - mx);
    let inv_p = 1.0f32 / (p0_raw + p1_raw + 1e-9);
    (e0, p0_raw * inv_p, e1, p1_raw * inv_p)
}

#[inline(always)]
pub(crate) fn add_into(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += *s;
    }
}

// ==================== AVX2 KERNELS (runtime-detected, scalar fallback) ====================
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma_f16c() -> bool {
    has_avx2_fma() && std::arch::is_x86_feature_detected!("f16c")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    _mm_cvtss_f32(_mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_f32_f16_avx2(q: *const f32, k: *const u16, n: usize) -> f32 {
    use std::arch::x86_64::*;
    macro_rules! fma8 {
        ($acc:expr, $i:expr) => {
            _mm256_fmadd_ps(_mm256_loadu_ps(q.add($i)), _mm256_cvtph_ps(_mm_loadu_si128(k.add($i) as *const __m128i)), $acc)
        };
    }
    let (mut a0, mut a1, mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0usize;
    while i + 32 <= n {
        a0 = fma8!(a0, i);
        a1 = fma8!(a1, i + 8);
        a2 = fma8!(a2, i + 16);
        a3 = fma8!(a3, i + 24);
        i += 32;
    }
    let mut acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    while i + 8 <= n {
        acc = fma8!(acc, i);
        i += 8;
    }
    let mut sum = hsum256(acc);
    while i < n {
        sum += *q.add(i) * f16_to_f32(*k.add(i));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn axpy_f32_f16_avx2(y: *mut f32, v: *const u16, alpha: f32, n: usize) {
    use std::arch::x86_64::*;
    let av = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= n {
        let vv = _mm256_cvtph_ps(_mm_loadu_si128(v.add(i) as *const __m128i));
        _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(av, vv, _mm256_loadu_ps(y.add(i))));
        i += 8;
    }
    while i < n {
        *y.add(i) += alpha * f16_to_f32(*v.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn fast_exp_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.3762626647949)), _mm256_set1_ps(-88.3762626647949));
    let n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4), r);
    // Degree-6 Taylor/minimax polynomial for exp(r) on [-0.3466, 0.3466] (< 1 ULP)
    let mut y = _mm256_set1_ps(1.3888889e-3);
    for c in [8.333334e-3, 4.1666668e-2, 1.6666667e-1, 0.5, 1.0, 1.0] {
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(c));
    }
    let ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn silu_mul_avx2(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gate.add(i));
        let e = fast_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), g));
        let sig = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(sig, _mm256_loadu_ps(up.add(i))));
        i += 8;
    }
    while i < n {
        let g = *gate.add(i);
        *out.add(i) = (g / (1.0 + expf(-g))) * *up.add(i);
        i += 1;
    }
}

/// `out = silu(gate) * up` (SwiGLU).
#[inline(always)]
pub(crate) fn silu_mul_slice(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = out.len();
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { silu_mul_avx2(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n) };
        return;
    }
    for j in 0..n {
        out[j] = silu(gate[j]) * up[j];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn softmax_inplace_avx2(scores: *mut f32, n: usize, max_s: f32) {
    use std::arch::x86_64::*;
    let vmax = _mm256_set1_ps(max_s);
    let mut vsum = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let e = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores.add(i)), vmax));
        _mm256_storeu_ps(scores.add(i), e);
        vsum = _mm256_add_ps(vsum, e);
        i += 8;
    }
    let mut sum_e = hsum256(vsum);
    while i < n {
        let e = expf(*scores.add(i) - max_s);
        *scores.add(i) = e;
        sum_e += e;
        i += 1;
    }
    let inv_e = 1.0f32 / (sum_e + 1e-9);
    let vinv = _mm256_set1_ps(inv_e);
    let mut j = 0usize;
    while j + 8 <= n {
        _mm256_storeu_ps(scores.add(j), _mm256_mul_ps(_mm256_loadu_ps(scores.add(j)), vinv));
        j += 8;
    }
    while j < n {
        *scores.add(j) *= inv_e;
        j += 1;
    }
}

/// In-place softmax given the precomputed maximum.
#[inline(always)]
pub(crate) fn softmax_inplace_slice(scores: &mut [f32], max_s: f32) {
    #[cfg(target_arch = "x86_64")]
    if scores.len() >= 8 && has_avx2_fma() {
        unsafe { softmax_inplace_avx2(scores.as_mut_ptr(), scores.len(), max_s) };
        return;
    }
    softmax_scalar(scores, max_s);
}

/// Scalar in-place softmax with libm `exp` (used by the trainer for exact gradients).
#[inline(always)]
pub(crate) fn softmax_scalar(scores: &mut [f32], max_s: f32) {
    let mut sum_e = 0.0f32;
    for s in scores.iter_mut() {
        let e = expf(*s - max_s);
        *s = e;
        sum_e += e;
    }
    let inv_e = 1.0f32 / (sum_e + 1e-9);
    for s in scores.iter_mut() {
        *s *= inv_e;
    }
}

/// `q · k` with `k` stored as FP16.
#[inline(always)]
pub(crate) fn dot_f32_f16(q: &[f32], k: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { dot_f32_f16_avx2(q.as_ptr(), k.as_ptr(), q.len()) };
    }
    q.iter().zip(k).fold(0.0f32, |s, (a, b)| s + a * f16_to_f32(*b))
}

/// `y += alpha * v` with `v` stored as FP16.
#[inline(always)]
pub(crate) fn axpy_f32_f16(y: &mut [f32], v: &[u16], alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        unsafe { axpy_f32_f16_avx2(y.as_mut_ptr(), v.as_ptr(), alpha, y.len()) };
        return;
    }
    for j in 0..y.len() {
        y[j] += alpha * f16_to_f32(v[j]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_preserves_common_values() {
        for &x in &[0.0f32, 1.0, -1.0, 0.5, -2.5, 12.25, 1024.0, -65504.0] {
            let h = f32_to_f16(x);
            let y = f16_to_f32(h);
            assert!((x - y).abs() <= 1e-2, "f16 roundtrip mismatch for {x}: got {y}");
        }
    }

    #[test]
    fn softmax_scalar_sums_to_one_and_is_shift_invariant() {
        let mut a = [1.0f32, 2.0, 3.0, -1.0];
        let mut b = [101.0f32, 102.0, 103.0, 99.0];
        softmax_scalar(&mut a, 3.0);
        softmax_scalar(&mut b, 103.0);
        let sum_a: f32 = a.iter().sum();
        assert!((sum_a - 1.0).abs() < 1e-5, "sum={sum_a}");
        for i in 0..a.len() {
            assert!((a[i] - b[i]).abs() < 1e-5, "shift mismatch at {i}: {} vs {}", a[i], b[i]);
        }
    }

    #[test]
    fn dot_and_axpy_f16_match_f32_reference() {
        let q: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.125).collect();
        let k_f32: Vec<f32> = (0..32).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let k_f16: Vec<u16> = k_f32.iter().map(|&v| f32_to_f16(v)).collect();

        let expected_dot: f32 = q.iter().zip(&k_f32).map(|(a, b)| a * b).sum();
        let got_dot = dot_f32_f16(&q, &k_f16);
        assert!((expected_dot - got_dot).abs() < 1e-3, "dot {expected_dot} vs {got_dot}");

        let mut y = vec![1.0f32; 32];
        axpy_f32_f16(&mut y, &k_f16, 0.5);
        for i in 0..32 {
            let exp = 1.0 + 0.5 * k_f32[i];
            assert!((y[i] - exp).abs() < 1e-3, "axpy[{i}] {} vs {exp}", y[i]);
        }
    }

    #[test]
    fn rope_tables_unit_norm_and_theta_modes() {
        let mut cfg = ModelConfig {
            vocab_size: 256,
            d_model: 64,
            n_layers: 1,
            attn_heads: 4,
            delta_heads: 4,
            delta_head_dim: 16,
            num_experts: 0,
            top_k: 0,
            h_shared: 128,
            h_expert: 0,
            pos_mode: 0,
            rglru_m: 1,
            rglru_r: 1,
            layer_types: vec![3],
            local_windows: vec![32],
        };
        let (cos0, sin0, w0) = rope_tables(&cfg);
        assert_eq!(w0, 32);
        let half = 8;
        // dist == 0 -> cos == 1, sin == 0
        for j in 0..half {
            assert!((cos0[j] - 1.0).abs() < 1e-6);
            assert!(sin0[j].abs() < 1e-6);
        }
        // Unit norm everywhere
        for idx in 0..(w0 * half) {
            let norm = cos0[idx] * cos0[idx] + sin0[idx] * sin0[idx];
            assert!((norm - 1.0).abs() < 1e-5, "non-unit norm at {idx}: {norm}");
        }
        // pos_mode == 2 uses 1e6 theta -> slower rotation at higher frequencies
        cfg.pos_mode = 2;
        let (cos2, _sin2, _) = rope_tables(&cfg);
        assert_ne!(cos0[5 * half + 3].to_bits(), cos2[5 * half + 3].to_bits());
    }
}
