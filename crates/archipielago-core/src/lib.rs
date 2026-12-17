#[cfg(any(windows, unix))]
pub mod gpu_engine;
#[cfg(any(windows, unix))]
pub use gpu_engine::GpuResidentEngine;

pub mod trainer;
pub use trainer::{NativeTrainer, TrainConfig, TrainStepStats};

use archipielago_format::{DwcCartridge, ModelConfig};
use archipielago_hal::{ComputeBackend, QuantMode};

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

#[inline(always)]
fn f32_to_f16(val: f32) -> u16 {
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
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_f32_f16_avx2(q: *const f32, k: *const u16, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i)), _mm256_cvtph_ps(_mm_loadu_si128(k.add(i) as *const __m128i)), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i + 8)), _mm256_cvtph_ps(_mm_loadu_si128(k.add(i + 8) as *const __m128i)), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i + 16)), _mm256_cvtph_ps(_mm_loadu_si128(k.add(i + 16) as *const __m128i)), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i + 24)), _mm256_cvtph_ps(_mm_loadu_si128(k.add(i + 24) as *const __m128i)), a3);
        i += 32;
    }
    let mut acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    while i + 8 <= n {
        let qv = _mm256_loadu_ps(q.add(i));
        let kh = _mm_loadu_si128(k.add(i) as *const __m128i);
        let kv = _mm256_cvtph_ps(kh);
        acc = _mm256_fmadd_ps(qv, kv, acc);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s128 = _mm_add_ps(lo, hi);
    let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
    let mut sum = _mm_cvtss_f32(s32);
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
    while i + 32 <= n {
        let y0 = _mm256_loadu_ps(y.add(i));
        let y1 = _mm256_loadu_ps(y.add(i + 8));
        let y2 = _mm256_loadu_ps(y.add(i + 16));
        let y3 = _mm256_loadu_ps(y.add(i + 24));
        _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(av, _mm256_cvtph_ps(_mm_loadu_si128(v.add(i) as *const __m128i)), y0));
        _mm256_storeu_ps(y.add(i + 8), _mm256_fmadd_ps(av, _mm256_cvtph_ps(_mm_loadu_si128(v.add(i + 8) as *const __m128i)), y1));
        _mm256_storeu_ps(y.add(i + 16), _mm256_fmadd_ps(av, _mm256_cvtph_ps(_mm_loadu_si128(v.add(i + 16) as *const __m128i)), y2));
        _mm256_storeu_ps(y.add(i + 24), _mm256_fmadd_ps(av, _mm256_cvtph_ps(_mm_loadu_si128(v.add(i + 24) as *const __m128i)), y3));
        i += 32;
    }
    while i + 8 <= n {
        let yv = _mm256_loadu_ps(y.add(i));
        let vh = _mm_loadu_si128(v.add(i) as *const __m128i);
        let vv = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(av, vv, yv));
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
    let n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4), r);
    // Degree-6 Taylor/minimax polynomial for exp(r) on [-0.3466, 0.3466] (< 1 ULP)
    let mut y = _mm256_set1_ps(1.3888889e-3);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.333334e-3));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1666668e-2));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666667e-1));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(0.5));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0));
    let ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23));
    _mm256_mul_ps(y, pow2n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn silu_mul_avx2(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gate.add(i));
        let u = _mm256_loadu_ps(up.add(i));
        let neg_g = _mm256_sub_ps(zero, g);
        let e = fast_exp_avx2(neg_g);
        let sig = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(sig, u));
        i += 8;
    }
    while i < n {
        let g = *gate.add(i);
        *out.add(i) = (g / (1.0 + (-g).exp())) * *up.add(i);
        i += 1;
    }
}

#[inline(always)]
fn silu_mul_slice(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = out.len();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { silu_mul_avx2(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n); }
            return;
        }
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
        let s = _mm256_loadu_ps(scores.add(i));
        let e = fast_exp_avx2(_mm256_sub_ps(s, vmax));
        _mm256_storeu_ps(scores.add(i), e);
        vsum = _mm256_add_ps(vsum, e);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(vsum, 1);
    let lo = _mm256_castps256_ps128(vsum);
    let s128 = _mm_add_ps(lo, hi);
    let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
    let mut sum_e = _mm_cvtss_f32(s32);
    while i < n {
        let e = (*scores.add(i) - max_s).exp();
        *scores.add(i) = e;
        sum_e += e;
        i += 1;
    }
    let inv_e = 1.0f32 / (sum_e + 1e-9);
    let vinv = _mm256_set1_ps(inv_e);
    let mut j = 0usize;
    while j + 8 <= n {
        let s = _mm256_loadu_ps(scores.add(j));
        _mm256_storeu_ps(scores.add(j), _mm256_mul_ps(s, vinv));
        j += 8;
    }
    while j < n {
        *scores.add(j) *= inv_e;
        j += 1;
    }
}

#[inline(always)]
fn softmax_inplace_slice(scores: &mut [f32], max_s: f32) {
    let n = scores.len();
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 8 && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { softmax_inplace_avx2(scores.as_mut_ptr(), n, max_s); }
            return;
        }
    }
    let mut sum_e = 0.0f32;
    for s in scores.iter_mut() {
        let e = (*s - max_s).exp();
        *s = e;
        sum_e += e;
    }
    let inv_e = 1.0f32 / (sum_e + 1e-9);
    for s in scores.iter_mut() {
        *s *= inv_e;
    }
}

#[inline(always)]
fn dot_f32_f16(q: &[f32], k: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { dot_f32_f16_avx2(q.as_ptr(), k.as_ptr(), q.len()) };
        }
    }
    let mut sum = 0.0f32;
    for j in 0..q.len() {
        sum += q[j] * f16_to_f32(k[j]);
    }
    sum
}

#[inline(always)]
fn axpy_f32_f16(y: &mut [f32], v: &[u16], alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            unsafe { axpy_f32_f16_avx2(y.as_mut_ptr(), v.as_ptr(), alpha, y.len()); }
            return;
        }
    }
    for j in 0..y.len() {
        y[j] += alpha * f16_to_f32(v[j]);
    }
}

#[derive(Clone)]
pub enum LayerState {
    RgLru {
        h: Vec<f32>,
        c: Vec<f32>,
    },
    DeltaNet {
        s: Vec<f32>,
        c: Vec<f32>,
    },
    LocalAttn {
        k_cache: Vec<f32>,
        v_cache: Vec<f32>,
        cache_len: usize,
        ring_head: usize,
        w: usize,
    },
    GqaAttn {
        k_cache: Vec<u16>,
        v_cache: Vec<u16>,
        pos: usize,
        max_ctx: usize,
    },
}

#[derive(Clone)]
pub struct EngineState {
    pub layers: Vec<LayerState>,
}

impl EngineState {
    pub fn new(cfg: &ModelConfig) -> Self {
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let inner = cfg.delta_heads * cfg.delta_head_dim;
        let ahd = cfg.d_model / cfg.attn_heads;
        for i in 0..cfg.n_layers {
            match cfg.layer_types[i] {
                0 => layers.push(LayerState::RgLru {
                    h: vec![0.0; cfg.rglru_m],
                    c: vec![0.0; cfg.rglru_m * 3],
                }),
                1 => layers.push(LayerState::DeltaNet {
                    s: vec![0.0; cfg.delta_heads * cfg.delta_head_dim * cfg.delta_head_dim],
                    c: vec![0.0; inner * 3],
                }),
                2 => {
                    let w = cfg.local_windows[i];
                    layers.push(LayerState::LocalAttn {
                        k_cache: vec![0.0; cfg.attn_heads * w * ahd],
                        v_cache: vec![0.0; cfg.attn_heads * w * ahd],
                        cache_len: 0,
                        ring_head: 0,
                        w,
                    });
                }
                3 => {
                    let max_ctx = cfg.local_windows[i].max(256);
                    let kv_heads = cfg.delta_heads.max(1);
                    let hd = cfg.delta_head_dim.max(ahd);
                    layers.push(LayerState::GqaAttn {
                        k_cache: vec![0u16; kv_heads * max_ctx * hd],
                        v_cache: vec![0u16; kv_heads * max_ctx * hd],
                        pos: 0,
                        max_ctx,
                    });
                }
                other => panic!("Unknown layer type: {other}"),
            }
        }
        Self { layers }
    }

    pub fn state_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|st| match st {
                LayerState::RgLru { h, c } => (h.len() + c.len()) * 4,
                LayerState::DeltaNet { s, c } => (s.len() + c.len()) * 4,
                LayerState::LocalAttn {
                    k_cache, v_cache, ..
                } => (k_cache.len() + v_cache.len()) * 4,
                LayerState::GqaAttn {
                    k_cache, v_cache, ..
                } => (k_cache.len() + v_cache.len()) * 2,
            })
            .sum()
    }

    /// Zeroes all recurrent and local-attention state in-place for instant session reset.
    pub fn reset(&mut self) {
        for st in &mut self.layers {
            match st {
                LayerState::RgLru { h, c } => {
                    h.fill(0.0);
                    c.fill(0.0);
                }
                LayerState::DeltaNet { s, c } => {
                    s.fill(0.0);
                    c.fill(0.0);
                }
                LayerState::LocalAttn {
                    k_cache,
                    v_cache,
                    cache_len,
                    ring_head,
                    ..
                } => {
                    k_cache.fill(0.0);
                    v_cache.fill(0.0);
                    *cache_len = 0;
                    *ring_head = 0;
                }
                LayerState::GqaAttn {
                    k_cache,
                    v_cache,
                    pos,
                    ..
                } => {
                    k_cache.fill(0);
                    v_cache.fill(0);
                    *pos = 0;
                }
            }
        }
    }
}

// ==================== SAMPLING & STREAMING GENERATION ====================
#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub rep_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0, // 0.0 = deterministic greedy argmax
            top_k: 40,
            top_p: 0.95,
            rep_penalty: 1.0,
            seed: 42,
        }
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng_state: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self { cfg, rng_state: seed }
    }

    #[inline(always)]
    fn next_f32(&mut self) -> f32 {
        // xorshift64* (zero-dependency deterministic PRNG)
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &mut [f32], history: &[usize]) -> usize {
        if self.cfg.rep_penalty > 1.0 && !history.is_empty() {
            let rp = self.cfg.rep_penalty;
            let start = history.len().saturating_sub(64);
            for &tid in &history[start..] {
                if tid < logits.len() {
                    if logits[tid] > 0.0 {
                        logits[tid] /= rp;
                    } else {
                        logits[tid] *= rp;
                    }
                }
            }
        }

        if self.cfg.temperature <= 1e-5 {
            return logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
        }

        let inv_t = 1.0f32 / self.cfg.temperature;
        let k = self.cfg.top_k.max(1).min(logits.len());
        let mut top: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * inv_t))
            .collect();
        top.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        top.truncate(k);
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_l = top[0].1;
        let mut probs: Vec<(usize, f32)> = Vec::with_capacity(k);
        let mut sum = 0.0f32;
        for (idx, val) in top {
            let p = (val - max_l).exp();
            sum += p;
            probs.push((idx, p));
        }
        let inv_sum = 1.0f32 / sum.max(1e-12);
        let mut cum = 0.0f32;
        let mut cutoff = probs.len();
        for (i, (_, p)) in probs.iter_mut().enumerate() {
            *p *= inv_sum;
            cum += *p;
            if cum >= self.cfg.top_p {
                cutoff = i + 1;
                break;
            }
        }
        probs.truncate(cutoff);
        let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
        let r = self.next_f32() * renorm;
        let mut acc = 0.0f32;
        for &(idx, p) in &probs {
            acc += p;
            if acc >= r {
                return idx;
            }
        }
        probs[0].0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

#[inline(never)]
fn volatile_zero(buf: &mut [f32]) {
    for x in buf.iter_mut() {
        unsafe {
            std::ptr::write_volatile(x as *mut f32, 0.0);
        }
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

impl Drop for EngineState {
    fn drop(&mut self) {
        for st in &mut self.layers {
            match st {
                LayerState::RgLru { h, c } => {
                    volatile_zero(h);
                    volatile_zero(c);
                }
                LayerState::DeltaNet { s, c } => {
                    volatile_zero(s);
                    volatile_zero(c);
                }
                LayerState::LocalAttn {
                    k_cache, v_cache, ..
                } => {
                    volatile_zero(k_cache);
                    volatile_zero(v_cache);
                }
                LayerState::GqaAttn {
                    k_cache, v_cache, ..
                } => {
                    for x in k_cache.iter_mut() {
                        unsafe { std::ptr::write_volatile(x, 0u16); }
                    }
                    for x in v_cache.iter_mut() {
                        unsafe { std::ptr::write_volatile(x, 0u16); }
                    }
                    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
                }
            }
        }
    }
}

/// Pre-allocated scratch buffers -> ZERO heap allocations during token decode.
pub struct Scratch {
    x: Vec<f32>,
    z: Vec<f32>,
    proj: Vec<f32>,
    vg: Vec<f32>,
    vc: Vec<f32>,
    dt1: Vec<f32>,
    dt2: Vec<f32>,
    y_rg: Vec<f32>,
    qkv: Vec<f32>,
    k_conv: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    gate: Vec<f32>,
    y_in: Vec<f32>,
    sh_u: Vec<f32>,
    sh_mid: Vec<f32>,
    sh_out: Vec<f32>,
    ex_u0: Vec<f32>,
    ex_m0: Vec<f32>,
    ex_o0: Vec<f32>,
    ex_u1: Vec<f32>,
    ex_m1: Vec<f32>,
    ex_o1: Vec<f32>,
    r_log: Vec<f32>,
    scores: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Scratch {
    pub fn new(cfg: &ModelConfig) -> Self {
        let d = cfg.d_model;
        let inner = cfg.delta_heads * cfg.delta_head_dim;
        let max_qkv = (3 * inner).max(3 * d);
        let max_w = cfg.local_windows.iter().copied().max().unwrap_or(512).max(16);
        Self {
            x: vec![0.0; d],
            z: vec![0.0; d],
            proj: vec![0.0; d],
            vg: vec![0.0; 2 * cfg.rglru_m],
            vc: vec![0.0; cfg.rglru_m],
            dt1: vec![0.0; cfg.rglru_r],
            dt2: vec![0.0; cfg.rglru_m],
            y_rg: vec![0.0; cfg.rglru_m],
            qkv: vec![0.0; max_qkv],
            k_conv: vec![0.0; inner],
            alpha: vec![0.0; cfg.delta_heads],
            beta: vec![0.0; cfg.delta_heads],
            gate: vec![0.0; inner],
            y_in: vec![0.0; inner.max(d)],
            sh_u: vec![0.0; 2 * cfg.h_shared],
            sh_mid: vec![0.0; cfg.h_shared],
            sh_out: vec![0.0; d],
            ex_u0: vec![0.0; 2 * cfg.h_expert],
            ex_m0: vec![0.0; cfg.h_expert],
            ex_o0: vec![0.0; d],
            ex_u1: vec![0.0; 2 * cfg.h_expert],
            ex_m1: vec![0.0; cfg.h_expert],
            ex_o1: vec![0.0; d],
            r_log: vec![0.0; cfg.num_experts],
            scores: vec![0.0; max_w],
            logits: vec![0.0; cfg.vocab_size],
        }
    }
}

// ==================== PRE-RESOLVED ZERO-LOOKUP WEIGHT VIEWS ====================
enum MixerWeights<'a> {
    RgLru {
        in_q: &'a [u8],
        in_s: &'a [f32],
        conv_w: &'a [f32],
        conv_b: &'a [f32],
        dt1_q: &'a [u8],
        dt1_s: &'a [f32],
        dt1_b: &'a [f32],
        dt2_q: &'a [u8],
        dt2_s: &'a [f32],
        dt2_b: &'a [f32],
        log_rate: &'a [f32],
        out_q: &'a [u8],
        out_s: &'a [f32],
    },
    DeltaNet {
        qkv_q: &'a [u8],
        qkv_s: &'a [f32],
        conv_w: &'a [f32],
        conv_b: &'a [f32],
        alpha_w: &'a [f32],
        alpha_b: &'a [f32],
        beta_w: &'a [f32],
        beta_b: &'a [f32],
        gate_q: &'a [u8],
        gate_s: &'a [f32],
        out_norm_w: &'a [f32],
        out_q: &'a [u8],
        out_s: &'a [f32],
    },
    LocalAttn {
        qkv_q: &'a [u8],
        qkv_s: &'a [f32],
        qn_w: &'a [f32],
        kn_w: &'a [f32],
        out_q: &'a [u8],
        out_s: &'a [f32],
    },
    GqaAttn {
        q_q: &'a [u8],
        q_s: &'a [f32],
        q_b: Option<&'a [f32]>,
        k_q: &'a [u8],
        k_s: &'a [f32],
        k_b: Option<&'a [f32]>,
        v_q: &'a [u8],
        v_s: &'a [f32],
        v_b: Option<&'a [f32]>,
        out_q: &'a [u8],
        out_s: &'a [f32],
    },
}

struct LayerWeights<'a> {
    m_norm: &'a [f32],
    mixer: MixerWeights<'a>,
    f_norm: &'a [f32],
    router_w: &'a [f32],
    exp_bias: &'a [f32],
    sh_up_q: &'a [u8],
    sh_up_s: &'a [f32],
    sh_dn_q: &'a [u8],
    sh_dn_s: &'a [f32],
    w_up_q: &'a [u8],
    w_up_s: &'a [f32],
    w_dn_q: &'a [u8],
    w_dn_s: &'a [f32],
}

pub struct ArchipielagoEngine<'a, B: ComputeBackend> {
    pub cart: &'a DwcCartridge,
    pub backend: B,
    pub qmode: QuantMode,
    emb_q: &'a [u8],
    emb_s: &'a [f32],
    norm_w: &'a [f32],
    head_q: &'a [u8],
    head_s: &'a [f32],
    layers: Vec<LayerWeights<'a>>,
    up_q_stride: usize,
    up_s_stride: usize,
    dn_q_stride: usize,
    dn_s_stride: usize,
    cos_tab: Vec<f32>,
    sin_tab: Vec<f32>,
    max_w: usize,
}

impl<'a, B: ComputeBackend> ArchipielagoEngine<'a, B> {
    pub fn new(cart: &'a DwcCartridge, backend: B) -> Result<Self, String> {
        let qmode = match cart.header.quant_mode {
            0 => QuantMode::Int8,
            1 => QuantMode::Q4_0,
            other => return Err(format!("Unsupported quant_mode: {other}")),
        };
        let cfg = &cart.header.config;
        let d = cfg.d_model;
        let h_ex = cfg.h_expert;
        let max_w = cfg.local_windows.iter().copied().max().unwrap_or(512).max(16);
        let ahd = d / cfg.attn_heads;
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

        // Pre-resolve every tensor slice once at init -> zero HashMap lookups & zero heap allocs per token
        let emb_q = cart.tensor_u8("emb.q")?;
        let emb_s = cart.tensor_f32("emb.s")?;
        let norm_w = cart.tensor_f32("norm.w")?;
        let head_q = cart.tensor_u8("head.q")?;
        let head_s = cart.tensor_f32("head.s")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let m_norm = cart.tensor_f32(&format!("L{i}.m_norm"))?;
            let mixer = match cfg.layer_types[i] {
                0 => MixerWeights::RgLru {
                    in_q: cart.tensor_u8(&format!("L{i}.in.q"))?,
                    in_s: cart.tensor_f32(&format!("L{i}.in.s"))?,
                    conv_w: cart.tensor_f32(&format!("L{i}.conv_w"))?,
                    conv_b: cart.tensor_f32(&format!("L{i}.conv_b"))?,
                    dt1_q: cart.tensor_u8(&format!("L{i}.dt1.q"))?,
                    dt1_s: cart.tensor_f32(&format!("L{i}.dt1.s"))?,
                    dt1_b: cart.tensor_f32(&format!("L{i}.dt1_b"))?,
                    dt2_q: cart.tensor_u8(&format!("L{i}.dt2.q"))?,
                    dt2_s: cart.tensor_f32(&format!("L{i}.dt2.s"))?,
                    dt2_b: cart.tensor_f32(&format!("L{i}.dt2_b"))?,
                    log_rate: cart.tensor_f32(&format!("L{i}.log_rate"))?,
                    out_q: cart.tensor_u8(&format!("L{i}.out.q"))?,
                    out_s: cart.tensor_f32(&format!("L{i}.out.s"))?,
                },
                1 => MixerWeights::DeltaNet {
                    qkv_q: cart.tensor_u8(&format!("L{i}.qkv.q"))?,
                    qkv_s: cart.tensor_f32(&format!("L{i}.qkv.s"))?,
                    conv_w: cart.tensor_f32(&format!("L{i}.conv_w"))?,
                    conv_b: cart.tensor_f32(&format!("L{i}.conv_b"))?,
                    alpha_w: cart.tensor_f32(&format!("L{i}.alpha_w"))?,
                    alpha_b: cart.tensor_f32(&format!("L{i}.alpha_b"))?,
                    beta_w: cart.tensor_f32(&format!("L{i}.beta_w"))?,
                    beta_b: cart.tensor_f32(&format!("L{i}.beta_b"))?,
                    gate_q: cart.tensor_u8(&format!("L{i}.gate.q"))?,
                    gate_s: cart.tensor_f32(&format!("L{i}.gate.s"))?,
                    out_norm_w: cart.tensor_f32(&format!("L{i}.out_norm_w"))?,
                    out_q: cart.tensor_u8(&format!("L{i}.out.q"))?,
                    out_s: cart.tensor_f32(&format!("L{i}.out.s"))?,
                },
                2 => MixerWeights::LocalAttn {
                    qkv_q: cart.tensor_u8(&format!("L{i}.qkv.q"))?,
                    qkv_s: cart.tensor_f32(&format!("L{i}.qkv.s"))?,
                    qn_w: cart.tensor_f32(&format!("L{i}.qn_w"))?,
                    kn_w: cart.tensor_f32(&format!("L{i}.kn_w"))?,
                    out_q: cart.tensor_u8(&format!("L{i}.out.q"))?,
                    out_s: cart.tensor_f32(&format!("L{i}.out.s"))?,
                },
                3 => MixerWeights::GqaAttn {
                    q_q: cart.tensor_u8(&format!("L{i}.q.q"))?,
                    q_s: cart.tensor_f32(&format!("L{i}.q.s"))?,
                    q_b: cart.tensor_f32(&format!("L{i}.q.b")).ok(),
                    k_q: cart.tensor_u8(&format!("L{i}.k.q"))?,
                    k_s: cart.tensor_f32(&format!("L{i}.k.s"))?,
                    k_b: cart.tensor_f32(&format!("L{i}.k.b")).ok(),
                    v_q: cart.tensor_u8(&format!("L{i}.v.q"))?,
                    v_s: cart.tensor_f32(&format!("L{i}.v.s"))?,
                    v_b: cart.tensor_f32(&format!("L{i}.v.b")).ok(),
                    out_q: cart.tensor_u8(&format!("L{i}.out.q"))?,
                    out_s: cart.tensor_f32(&format!("L{i}.out.s"))?,
                },
                other => return Err(format!("Unknown layer type {other} at L{i}")),
            };
            let has_moe = cfg.num_experts > 0;
            layers.push(LayerWeights {
                m_norm,
                mixer,
                f_norm: cart.tensor_f32(&format!("L{i}.f_norm"))?,
                router_w: if has_moe { cart.tensor_f32(&format!("L{i}.router_w"))? } else { &[] },
                exp_bias: if has_moe { cart.tensor_f32(&format!("L{i}.exp_bias"))? } else { &[] },
                sh_up_q: cart.tensor_u8(&format!("L{i}.sh_up.q"))?,
                sh_up_s: cart.tensor_f32(&format!("L{i}.sh_up.s"))?,
                sh_dn_q: cart.tensor_u8(&format!("L{i}.sh_dn.q"))?,
                sh_dn_s: cart.tensor_f32(&format!("L{i}.sh_dn.s"))?,
                w_up_q: if has_moe { cart.tensor_u8(&format!("L{i}.w_up.q"))? } else { &[] },
                w_up_s: if has_moe { cart.tensor_f32(&format!("L{i}.w_up.s"))? } else { &[] },
                w_dn_q: if has_moe { cart.tensor_u8(&format!("L{i}.w_dn.q"))? } else { &[] },
                w_dn_s: if has_moe { cart.tensor_f32(&format!("L{i}.w_dn.s"))? } else { &[] },
            });
        }

        let (up_q_stride, up_s_stride, dn_q_stride, dn_s_stride) = match qmode {
            QuantMode::Int8 => (2 * h_ex * d, 2 * h_ex, d * h_ex, d),
            QuantMode::Q4_0 => (
                2 * h_ex * (d >> 1),
                2 * h_ex * (d >> 5),
                d * (h_ex >> 1),
                d * (h_ex >> 5),
            ),
        };

        Ok(Self {
            cart,
            backend,
            qmode,
            emb_q,
            emb_s,
            norm_w,
            head_q,
            head_s,
            layers,
            up_q_stride,
            up_s_stride,
            dn_q_stride,
            dn_s_stride,
            cos_tab,
            sin_tab,
            max_w,
        })
    }

    /// Single-token decode step (zero heap allocations, zero HashMap lookups).
    pub fn step_token(
        &self,
        tok_id: usize,
        state: &mut EngineState,
        sc: &mut Scratch,
        compute_logits: bool,
    ) -> Result<(), String> {
        let cfg = &self.cart.header.config;
        let d = cfg.d_model;
        let row_s = self.emb_s[tok_id];
        let row_q = unsafe {
            std::slice::from_raw_parts(self.emb_q.as_ptr().add(tok_id * d) as *const i8, d)
        };
        for j in 0..d {
            sc.x[j] = (row_q[j] as f32) * row_s;
        }

        for i in 0..cfg.n_layers {
            let lw = &self.layers[i];
            self.backend.rmsnorm(&sc.x, lw.m_norm, &mut sc.z);

            match (&mut state.layers[i], &lw.mixer) {
                (
                    LayerState::RgLru { h, c },
                    MixerWeights::RgLru {
                        in_q,
                        in_s,
                        conv_w,
                        conv_b,
                        dt1_q,
                        dt1_s,
                        dt1_b,
                        dt2_q,
                        dt2_s,
                        dt2_b,
                        log_rate,
                        out_q,
                        out_s,
                    },
                ) => {
                    let m = cfg.rglru_m;
                    let r = cfg.rglru_r;
                    self.backend
                        .gemv_quant(self.qmode, in_q, in_s, None, &sc.z, &mut sc.vg, 2 * m, d);

                    for j in 0..m {
                        let cw = &conv_w[j * 4..(j + 1) * 4];
                        let cs = &mut c[j * 3..(j + 1) * 3];
                        let u = sc.vg[j];
                        let val =
                            cs[0] * cw[0] + cs[1] * cw[1] + cs[2] * cw[2] + u * cw[3] + conv_b[j];
                        sc.vc[j] = silu(val);
                        cs[0] = cs[1];
                        cs[1] = cs[2];
                        cs[2] = u;
                    }

                    self.backend.gemv_quant(
                        self.qmode,
                        dt1_q,
                        dt1_s,
                        Some(dt1_b),
                        &sc.vc,
                        &mut sc.dt1,
                        r,
                        m,
                    );
                    for j in 0..r {
                        sc.dt1[j] = silu(sc.dt1[j]);
                    }
                    self.backend.gemv_quant(
                        self.qmode,
                        dt2_q,
                        dt2_s,
                        Some(dt2_b),
                        &sc.dt1,
                        &mut sc.dt2,
                        m,
                        r,
                    );

                    for j in 0..m {
                        let dt = softplus(sc.dt2[j]);
                        let rate = softplus(log_rate[j]);
                        let a = (-dt * rate).exp().clamp(1e-4, 0.99995);
                        let om = (1.0 - a * a).max(1e-6);
                        h[j] = a * h[j] + om.sqrt() * sc.vc[j];
                        sc.y_rg[j] = h[j] * silu(sc.vg[m + j]);
                    }

                    self.backend
                        .gemv_quant(self.qmode, out_q, out_s, None, &sc.y_rg, &mut sc.proj, d, m);
                    for j in 0..d {
                        sc.x[j] += sc.proj[j];
                    }
                }
                (
                    LayerState::DeltaNet { s, c },
                    MixerWeights::DeltaNet {
                        qkv_q,
                        qkv_s,
                        conv_w,
                        conv_b,
                        alpha_w,
                        alpha_b,
                        beta_w,
                        beta_b,
                        gate_q,
                        gate_s,
                        out_norm_w,
                        out_q,
                        out_s,
                    },
                ) => {
                    let h_cnt = cfg.delta_heads;
                    let hd = cfg.delta_head_dim;
                    let inner = h_cnt * hd;
                    self.backend.gemv_quant(
                        self.qmode,
                        qkv_q,
                        qkv_s,
                        None,
                        &sc.z,
                        &mut sc.qkv[..3 * inner],
                        3 * inner,
                        d,
                    );

                    for j in 0..inner {
                        let cw = &conv_w[j * 4..(j + 1) * 4];
                        let cs = &mut c[j * 3..(j + 1) * 3];
                        let kv = sc.qkv[inner + j];
                        let val =
                            cs[0] * cw[0] + cs[1] * cw[1] + cs[2] * cw[2] + kv * cw[3] + conv_b[j];
                        sc.k_conv[j] = silu(val);
                        cs[0] = cs[1];
                        cs[1] = cs[2];
                        cs[2] = kv;
                    }

                    self.backend
                        .gemv_f32(alpha_w, Some(alpha_b), &sc.z, &mut sc.alpha, h_cnt, d);
                    self.backend
                        .gemv_f32(beta_w, Some(beta_b), &sc.z, &mut sc.beta, h_cnt, d);
                    self.backend.gemv_quant(
                        self.qmode,
                        gate_q,
                        gate_s,
                        None,
                        &sc.z,
                        &mut sc.gate,
                        inner,
                        d,
                    );

                    let mut qh = [0.0f32; 64];
                    let mut kh = [0.0f32; 64];
                    let mut vh = [0.0f32; 64];
                    let mut yh = [0.0f32; 64];
                    for h in 0..h_cnt {
                        let at = sigmoid(sc.alpha[h]);
                        let bt = sigmoid(sc.beta[h]);
                        let mut qn = 0.0f32;
                        let mut kn = 0.0f32;
                        for j in 0..hd {
                            qh[j] = silu(sc.qkv[h * hd + j]);
                            qn += qh[j] * qh[j];
                            kh[j] = sc.k_conv[h * hd + j];
                            kn += kh[j] * kh[j];
                            vh[j] = sc.qkv[2 * inner + h * hd + j];
                        }
                        let iq = 1.0f32 / qn.sqrt().max(1e-6);
                        let ik = 1.0f32 / kn.sqrt().max(1e-6);
                        for j in 0..hd {
                            qh[j] *= iq;
                            kh[j] *= ik;
                        }
                        let sh_base = h * hd * hd;
                        self.backend.deltanet_step(
                            &mut s[sh_base..sh_base + hd * hd],
                            &qh[..hd],
                            &kh[..hd],
                            &vh[..hd],
                            at,
                            bt,
                            hd,
                            &mut yh[..hd],
                        );
                        self.backend.rmsnorm(
                            &yh[..hd],
                            out_norm_w,
                            &mut sc.y_in[h * hd..(h + 1) * hd],
                        );
                        for j in 0..hd {
                            sc.y_in[h * hd + j] *= silu(sc.gate[h * hd + j]);
                        }
                    }

                    self.backend.gemv_quant(
                        self.qmode,
                        out_q,
                        out_s,
                        None,
                        &sc.y_in[..inner],
                        &mut sc.proj,
                        d,
                        inner,
                    );
                    for j in 0..d {
                        sc.x[j] += sc.proj[j];
                    }
                }
                (
                    LayerState::LocalAttn {
                        k_cache,
                        v_cache,
                        cache_len,
                        ring_head,
                        w,
                    },
                    MixerWeights::LocalAttn {
                        qkv_q,
                        qkv_s,
                        qn_w,
                        kn_w,
                        out_q,
                        out_s,
                    },
                ) => {
                    let h_cnt = cfg.attn_heads;
                    let hd = d / h_cnt;
                    let half = hd / 2;
                    let w_win = *w;
                    let is_rel_rope = cfg.pos_mode == 0;

                    self.backend.gemv_quant(
                        self.qmode,
                        qkv_q,
                        qkv_s,
                        None,
                        &sc.z,
                        &mut sc.qkv[..3 * d],
                        3 * d,
                        d,
                    );

                    let write_slot = if *cache_len < w_win {
                        let ws = *cache_len;
                        *cache_len += 1;
                        ws
                    } else {
                        let ws = *ring_head;
                        *ring_head = (*ring_head + 1) % w_win;
                        ws
                    };
                    let cur_len = *cache_len;
                    let oldest = if cur_len < w_win { 0 } else { *ring_head };
                    let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

                    let mut qh = [0.0f32; 64];
                    let mut kh = [0.0f32; 64];
                    for h in 0..h_cnt {
                        self.backend
                            .rmsnorm(&sc.qkv[h * hd..(h + 1) * hd], qn_w, &mut qh[..hd]);
                        self.backend.rmsnorm(
                            &sc.qkv[d + h * hd..d + (h + 1) * hd],
                            kn_w,
                            &mut kh[..hd],
                        );
                        let kc_base = h * w_win * hd;
                        let vc_base = h * w_win * hd;
                        k_cache[kc_base + write_slot * hd..kc_base + (write_slot + 1) * hd]
                            .copy_from_slice(&kh[..hd]);
                        v_cache[vc_base + write_slot * hd..vc_base + (write_slot + 1) * hd]
                            .copy_from_slice(&sc.qkv[2 * d + h * hd..2 * d + (h + 1) * hd]);

                        let mut max_s = -1e30f32;
                        for t in 0..cur_len {
                            let mut slot = oldest + t;
                            if slot >= w_win {
                                slot -= w_win;
                            }
                            let kt = &k_cache[kc_base + slot * hd..kc_base + (slot + 1) * hd];
                            let dot = if is_rel_rope {
                                let dist = (cur_len - 1) - t;
                                let ct = &self.cos_tab[dist * half..(dist + 1) * half];
                                let st = &self.sin_tab[dist * half..(dist + 1) * half];
                                let mut acc = 0.0f32;
                                for j in 0..half {
                                    let q0 = qh[2 * j];
                                    let q1 = qh[2 * j + 1];
                                    let qr0 = q0 * ct[j] - q1 * st[j];
                                    let qr1 = q0 * st[j] + q1 * ct[j];
                                    acc += qr0 * kt[2 * j] + qr1 * kt[2 * j + 1];
                                }
                                acc
                            } else {
                                self.backend.dot_f32(&qh[..hd], kt)
                            };
                            let s_val = dot * inv_sqrt_d;
                            sc.scores[t] = s_val;
                            if s_val > max_s {
                                max_s = s_val;
                            }
                        }

                        softmax_inplace_slice(&mut sc.scores[..cur_len], max_s);
                        let yh = &mut sc.y_in[h * hd..(h + 1) * hd];
                        yh.fill(0.0);
                        for t in 0..cur_len {
                            let mut slot = oldest + t;
                            if slot >= w_win {
                                slot -= w_win;
                            }
                            let w_att = sc.scores[t];
                            let vt = &v_cache[vc_base + slot * hd..vc_base + (slot + 1) * hd];
                            self.backend.axpy_f32(yh, vt, w_att);
                        }
                    }

                    self.backend.gemv_quant(
                        self.qmode,
                        out_q,
                        out_s,
                        None,
                        &sc.y_in[..d],
                        &mut sc.proj,
                        d,
                        d,
                    );
                    for j in 0..d {
                        sc.x[j] += sc.proj[j];
                    }
                }
                (
                    LayerState::GqaAttn {
                        k_cache,
                        v_cache,
                        pos,
                        max_ctx,
                    },
                    MixerWeights::GqaAttn {
                        q_q,
                        q_s,
                        q_b,
                        k_q,
                        k_s,
                        k_b,
                        v_q,
                        v_s,
                        v_b,
                        out_q,
                        out_s,
                    },
                ) => {
                    let n_q = cfg.attn_heads;
                    let n_kv = cfg.delta_heads.max(1);
                    let hd = d / n_q;
                    let half = hd / 2;
                    let kv_dim = n_kv * hd;
                    let group = (n_q / n_kv).max(1);
                    let cur_pos = (*pos).min(*max_ctx - 1);
                    let seq_len_now = cur_pos + 1;
                    *pos = (*pos + 1).min(*max_ctx - 1);

                    // Q, K, V projections
                    self.backend.gemv_quant(self.qmode, q_q, q_s, *q_b, &sc.z, &mut sc.qkv[..d], d, d);
                    self.backend.gemv_quant(self.qmode, k_q, k_s, *k_b, &sc.z, &mut sc.qkv[d..d + kv_dim], kv_dim, d);
                    self.backend.gemv_quant(self.qmode, v_q, v_s, *v_b, &sc.z, &mut sc.qkv[d + kv_dim..d + 2 * kv_dim], kv_dim, d);

                    // Split-half RoPE (Qwen2.5 / Llama / Mistral)
                    let ct = &self.cos_tab[cur_pos * half..(cur_pos + 1) * half];
                    let st = &self.sin_tab[cur_pos * half..(cur_pos + 1) * half];
                    for h in 0..n_q {
                        let base = h * hd;
                        for j in 0..half {
                            let x0 = sc.qkv[base + j];
                            let x1 = sc.qkv[base + half + j];
                            sc.qkv[base + j] = x0 * ct[j] - x1 * st[j];
                            sc.qkv[base + half + j] = x0 * st[j] + x1 * ct[j];
                        }
                    }
                    for kh in 0..n_kv {
                        let kbase = d + kh * hd;
                        for j in 0..half {
                            let x0 = sc.qkv[kbase + j];
                            let x1 = sc.qkv[kbase + half + j];
                            sc.qkv[kbase + j] = x0 * ct[j] - x1 * st[j];
                            sc.qkv[kbase + half + j] = x0 * st[j] + x1 * ct[j];
                        }
                        let c_off = (kh * (*max_ctx) + cur_pos) * hd;
                        for j in 0..hd {
                            k_cache[c_off + j] = f32_to_f16(sc.qkv[kbase + j]);
                        }
                        let vbase = d + kv_dim + kh * hd;
                        for j in 0..hd {
                            v_cache[c_off + j] = f32_to_f16(sc.qkv[vbase + j]);
                        }
                    }

                    // GQA Scaled Dot-Product Attention (FP16 KV cache -> 50% RAM & bandwidth)
                    let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
                    for h in 0..n_q {
                        let kh = h / group;
                        let qh = &sc.qkv[h * hd..(h + 1) * hd];
                        let kc_base = kh * (*max_ctx) * hd;
                        let mut max_s = -1e30f32;
                        for t in 0..seq_len_now {
                            let kt = &k_cache[kc_base + t * hd..kc_base + (t + 1) * hd];
                            let s_val = dot_f32_f16(qh, kt) * inv_sqrt_d;
                            sc.scores[t] = s_val;
                            if s_val > max_s { max_s = s_val; }
                        }
                        softmax_inplace_slice(&mut sc.scores[..seq_len_now], max_s);
                        let yh = &mut sc.y_in[h * hd..(h + 1) * hd];
                        yh.fill(0.0);
                        for t in 0..seq_len_now {
                            let w_att = sc.scores[t];
                            let vt = &v_cache[kc_base + t * hd..kc_base + (t + 1) * hd];
                            axpy_f32_f16(yh, vt, w_att);
                        }
                    }

                    self.backend.gemv_quant(self.qmode, out_q, out_s, None, &sc.y_in[..d], &mut sc.proj, d, d);
                    for j in 0..d {
                        sc.x[j] += sc.proj[j];
                    }
                }
                _ => return Err(format!("LayerState / MixerWeights mismatch at L{i}")),
            }

            // 2. Dense SwiGLU (num_experts == 0) or Sparse MoE Top-2 + Shared SwiGLU
            self.backend.rmsnorm(&sc.x, lw.f_norm, &mut sc.z);
            let h_sh = cfg.h_shared;
            self.backend.gemv_quant(
                self.qmode,
                lw.sh_up_q,
                lw.sh_up_s,
                None,
                &sc.z,
                &mut sc.sh_u,
                2 * h_sh,
                d,
            );
            silu_mul_slice(&sc.sh_u[..h_sh], &sc.sh_u[h_sh..2 * h_sh], &mut sc.sh_mid[..h_sh]);
            self.backend.gemv_quant(
                self.qmode,
                lw.sh_dn_q,
                lw.sh_dn_s,
                None,
                &sc.sh_mid,
                &mut sc.sh_out,
                d,
                h_sh,
            );

            if cfg.num_experts == 0 {
                for j in 0..d {
                    sc.x[j] += sc.sh_out[j];
                }
                continue;
            }

            self.backend
                .gemv_f32(lw.router_w, None, &sc.z, &mut sc.r_log, cfg.num_experts, d);

            let (mut e0, mut e1) = (0usize, 1usize);
            let (mut s0, mut s1) = (-1e30f32, -1e30f32);
            for e in 0..cfg.num_experts {
                let sc_v = sc.r_log[e] + lw.exp_bias[e];
                if sc_v > s0 {
                    s1 = s0;
                    e1 = e0;
                    s0 = sc_v;
                    e0 = e;
                } else if sc_v > s1 {
                    s1 = sc_v;
                    e1 = e;
                }
            }
            let mx = s0.max(s1);
            let p0_raw = (s0 - mx).exp();
            let p1_raw = (s1 - mx).exp();
            let inv_p = 1.0f32 / (p0_raw + p1_raw + 1e-9);
            let p0 = p0_raw * inv_p;
            let p1 = p1_raw * inv_p;

            let h_ex = cfg.h_expert;
            self.backend.gemv_quant(
                self.qmode,
                &lw.w_up_q[e0 * self.up_q_stride..(e0 + 1) * self.up_q_stride],
                &lw.w_up_s[e0 * self.up_s_stride..(e0 + 1) * self.up_s_stride],
                None,
                &sc.z,
                &mut sc.ex_u0,
                2 * h_ex,
                d,
            );
            silu_mul_slice(&sc.ex_u0[..h_ex], &sc.ex_u0[h_ex..2 * h_ex], &mut sc.ex_m0[..h_ex]);
            self.backend.gemv_quant(
                self.qmode,
                &lw.w_dn_q[e0 * self.dn_q_stride..(e0 + 1) * self.dn_q_stride],
                &lw.w_dn_s[e0 * self.dn_s_stride..(e0 + 1) * self.dn_s_stride],
                None,
                &sc.ex_m0,
                &mut sc.ex_o0,
                d,
                h_ex,
            );

            self.backend.gemv_quant(
                self.qmode,
                &lw.w_up_q[e1 * self.up_q_stride..(e1 + 1) * self.up_q_stride],
                &lw.w_up_s[e1 * self.up_s_stride..(e1 + 1) * self.up_s_stride],
                None,
                &sc.z,
                &mut sc.ex_u1,
                2 * h_ex,
                d,
            );
            silu_mul_slice(&sc.ex_u1[..h_ex], &sc.ex_u1[h_ex..2 * h_ex], &mut sc.ex_m1[..h_ex]);
            self.backend.gemv_quant(
                self.qmode,
                &lw.w_dn_q[e1 * self.dn_q_stride..(e1 + 1) * self.dn_q_stride],
                &lw.w_dn_s[e1 * self.dn_s_stride..(e1 + 1) * self.dn_s_stride],
                None,
                &sc.ex_m1,
                &mut sc.ex_o1,
                d,
                h_ex,
            );

            for j in 0..d {
                sc.x[j] += sc.sh_out[j] + p0 * sc.ex_o0[j] + p1 * sc.ex_o1[j];
            }
        }

        if compute_logits {
            self.backend.rmsnorm(&sc.x, self.norm_w, &mut sc.z);
            self.backend.gemv_quant(
                self.qmode,
                self.head_q,
                self.head_s,
                None,
                &sc.z,
                &mut sc.logits,
                cfg.vocab_size,
                d,
            );
        }
        Ok(())
    }

    /// Batched GEMM Prefill: processes prompts in L1/L2 weight-reuse chunks (up to 16 tokens),
    /// loading quantized mixer, shared FFN, and expert weights once per chunk instead of per token.
    pub fn prefill_tokens(
        &self,
        tok_ids: &[usize],
        state: &mut EngineState,
        sc: &mut Scratch,
        compute_last_logits: bool,
    ) -> Result<(), String> {
        if tok_ids.is_empty() {
            return Ok(());
        }
        if tok_ids.len() == 1 {
            self.step_token(tok_ids[0], state, sc, compute_last_logits)?;
            return Ok(());
        }

        const MAX_CHUNK: usize = 128;
        let chunk_cap = tok_ids.len().min(MAX_CHUNK);
        let cfg = &self.cart.header.config;
        let d = cfg.d_model;
        let m_rg = cfg.rglru_m;
        let r_rg = cfg.rglru_r;
        let inner = cfg.delta_heads * cfg.delta_head_dim;
        let max_qkv = (3 * inner).max(3 * d);
        let h_sh = cfg.h_shared;
        let h_ex = cfg.h_expert;
        let n_exp = cfg.num_experts;

        let has_rg = cfg.layer_types.contains(&0);
        let has_dn = cfg.layer_types.contains(&1);
        let has_gqa = cfg.layer_types.contains(&3);
        let mut x_b = vec![0.0f32; chunk_cap * d];
        let mut z_b = vec![0.0f32; chunk_cap * d];
        let mut proj_b = vec![0.0f32; chunk_cap * d];
        let mut vg_b = vec![0.0f32; if has_rg { chunk_cap * 2 * m_rg } else { 0 }];
        let mut vc_b = vec![0.0f32; if has_rg { chunk_cap * m_rg } else { 0 }];
        let mut dt1_b_buf = vec![0.0f32; if has_rg { chunk_cap * r_rg } else { 0 }];
        let mut dt2_b_buf = vec![0.0f32; if has_rg { chunk_cap * m_rg } else { 0 }];
        let mut y_rg_b = vec![0.0f32; if has_rg { chunk_cap * m_rg } else { 0 }];
        let mut qkv_b = vec![0.0f32; if has_dn || cfg.layer_types.contains(&2) { chunk_cap * max_qkv } else { 0 }];
        let mut gate_b = vec![0.0f32; if has_dn { chunk_cap * inner } else { 0 }];
        let mut y_in_b = vec![0.0f32; chunk_cap * inner.max(d).max(cfg.attn_heads * cfg.delta_head_dim)];
        let gqa_q_dim = cfg.attn_heads * cfg.delta_head_dim;
        let gqa_kv_dim = cfg.delta_heads * cfg.delta_head_dim;
        let mut gqa_q_b = vec![0.0f32; if has_gqa { chunk_cap * gqa_q_dim } else { 0 }];
        let mut gqa_k_b = vec![0.0f32; if has_gqa { chunk_cap * gqa_kv_dim } else { 0 }];
        let mut gqa_v_b = vec![0.0f32; if has_gqa { chunk_cap * gqa_kv_dim } else { 0 }];
        let mut sh_u_b = vec![0.0f32; chunk_cap * 2 * h_sh];
        let mut sh_m_b = vec![0.0f32; chunk_cap * h_sh];
        let mut sh_o_b = vec![0.0f32; chunk_cap * d];

        // Expert-grouped scratch for batched MoE GEMM
        let mut exp_x = vec![0.0f32; if n_exp > 0 { chunk_cap * d } else { 0 }];
        let mut exp_u = vec![0.0f32; if n_exp > 0 { chunk_cap * 2 * h_ex } else { 0 }];
        let mut exp_m = vec![0.0f32; if n_exp > 0 { chunk_cap * h_ex } else { 0 }];
        let mut exp_o = vec![0.0f32; if n_exp > 0 { chunk_cap * d } else { 0 }];
        let mut exp_buckets: Vec<Vec<(usize, f32)>> = (0..n_exp).map(|_| Vec::with_capacity(chunk_cap)).collect();

        let prof = std::env::var_os("ARCHIPIELAGO_PROFILE").is_some();
        let (mut t_qkv, mut t_attn, mut t_out, mut t_up, mut t_silu, mut t_dn, mut t_head) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let total_chunks = (tok_ids.len() + chunk_cap - 1) / chunk_cap;
        for (c_idx_chunk, chunk) in tok_ids.chunks(chunk_cap).enumerate() {
            let b_len = chunk.len();
            let is_last_chunk = c_idx_chunk + 1 == total_chunks;

            // Embedding lookup for chunk
            for (t, &tid) in chunk.iter().enumerate() {
                let row_s = self.emb_s[tid];
                let row_q = unsafe {
                    std::slice::from_raw_parts(self.emb_q.as_ptr().add(tid * d) as *const i8, d)
                };
                let dst = &mut x_b[t * d..(t + 1) * d];
                for j in 0..d {
                    dst[j] = (row_q[j] as f32) * row_s;
                }
            }

            for i in 0..cfg.n_layers {
                let lw = &self.layers[i];
                for t in 0..b_len {
                    self.backend.rmsnorm(
                        &x_b[t * d..(t + 1) * d],
                        lw.m_norm,
                        &mut z_b[t * d..(t + 1) * d],
                    );
                }

                match (&mut state.layers[i], &lw.mixer) {
                    (
                        LayerState::RgLru { h, c },
                        MixerWeights::RgLru {
                            in_q,
                            in_s,
                            conv_w,
                            conv_b,
                            dt1_q,
                            dt1_s,
                            dt1_b,
                            dt2_q,
                            dt2_s,
                            dt2_b,
                            log_rate,
                            out_q,
                            out_s,
                        },
                    ) => {
                        self.backend.gemm_quant(
                            self.qmode,
                            in_q,
                            in_s,
                            None,
                            &z_b[..b_len * d],
                            &mut vg_b[..b_len * 2 * m_rg],
                            b_len,
                            2 * m_rg,
                            d,
                        );
                        for t in 0..b_len {
                            let vg = &vg_b[t * 2 * m_rg..(t + 1) * 2 * m_rg];
                            let vc = &mut vc_b[t * m_rg..(t + 1) * m_rg];
                            for j in 0..m_rg {
                                let cw = &conv_w[j * 4..(j + 1) * 4];
                                let cs = &mut c[j * 3..(j + 1) * 3];
                                let u = vg[j];
                                let val = cs[0] * cw[0]
                                    + cs[1] * cw[1]
                                    + cs[2] * cw[2]
                                    + u * cw[3]
                                    + conv_b[j];
                                vc[j] = silu(val);
                                cs[0] = cs[1];
                                cs[1] = cs[2];
                                cs[2] = u;
                            }
                        }
                        self.backend.gemm_quant(
                            self.qmode,
                            dt1_q,
                            dt1_s,
                            Some(dt1_b),
                            &vc_b[..b_len * m_rg],
                            &mut dt1_b_buf[..b_len * r_rg],
                            b_len,
                            r_rg,
                            m_rg,
                        );
                        for v in &mut dt1_b_buf[..b_len * r_rg] {
                            *v = silu(*v);
                        }
                        self.backend.gemm_quant(
                            self.qmode,
                            dt2_q,
                            dt2_s,
                            Some(dt2_b),
                            &dt1_b_buf[..b_len * r_rg],
                            &mut dt2_b_buf[..b_len * m_rg],
                            b_len,
                            m_rg,
                            r_rg,
                        );
                        for t in 0..b_len {
                            let vg = &vg_b[t * 2 * m_rg..(t + 1) * 2 * m_rg];
                            let vc = &vc_b[t * m_rg..(t + 1) * m_rg];
                            let dt2 = &dt2_b_buf[t * m_rg..(t + 1) * m_rg];
                            let y_rg = &mut y_rg_b[t * m_rg..(t + 1) * m_rg];
                            for j in 0..m_rg {
                                let dt = softplus(dt2[j]);
                                let rate = softplus(log_rate[j]);
                                let a = (-dt * rate).exp().clamp(1e-4, 0.99995);
                                let om = (1.0 - a * a).max(1e-6);
                                h[j] = a * h[j] + om.sqrt() * vc[j];
                                y_rg[j] = h[j] * silu(vg[m_rg + j]);
                            }
                        }
                        self.backend.gemm_quant(
                            self.qmode,
                            out_q,
                            out_s,
                            None,
                            &y_rg_b[..b_len * m_rg],
                            &mut proj_b[..b_len * d],
                            b_len,
                            d,
                            m_rg,
                        );
                        for idx in 0..(b_len * d) {
                            x_b[idx] += proj_b[idx];
                        }
                    }
                    (
                        LayerState::DeltaNet { s, c },
                        MixerWeights::DeltaNet {
                            qkv_q,
                            qkv_s,
                            conv_w,
                            conv_b,
                            alpha_w,
                            alpha_b,
                            beta_w,
                            beta_b,
                            gate_q,
                            gate_s,
                            out_norm_w,
                            out_q,
                            out_s,
                        },
                    ) => {
                        let h_cnt = cfg.delta_heads;
                        let hd = cfg.delta_head_dim;
                        self.backend.gemm_quant(
                            self.qmode,
                            qkv_q,
                            qkv_s,
                            None,
                            &z_b[..b_len * d],
                            &mut qkv_b[..b_len * 3 * inner],
                            b_len,
                            3 * inner,
                            d,
                        );
                        self.backend.gemm_quant(
                            self.qmode,
                            gate_q,
                            gate_s,
                            None,
                            &z_b[..b_len * d],
                            &mut gate_b[..b_len * inner],
                            b_len,
                            inner,
                            d,
                        );

                        let mut qh = [0.0f32; 64];
                        let mut kh = [0.0f32; 64];
                        let mut vh = [0.0f32; 64];
                        let mut yh = [0.0f32; 64];

                        for t in 0..b_len {
                            let zt = &z_b[t * d..(t + 1) * d];
                            let qkv = &qkv_b[t * 3 * inner..(t + 1) * 3 * inner];
                            let gate = &gate_b[t * inner..(t + 1) * inner];
                            let y_in = &mut y_in_b[t * inner..(t + 1) * inner];

                            for j in 0..inner {
                                let cw = &conv_w[j * 4..(j + 1) * 4];
                                let cs = &mut c[j * 3..(j + 1) * 3];
                                let kv = qkv[inner + j];
                                let val = cs[0] * cw[0]
                                    + cs[1] * cw[1]
                                    + cs[2] * cw[2]
                                    + kv * cw[3]
                                    + conv_b[j];
                                sc.k_conv[j] = silu(val);
                                cs[0] = cs[1];
                                cs[1] = cs[2];
                                cs[2] = kv;
                            }
                            self.backend
                                .gemv_f32(alpha_w, Some(alpha_b), zt, &mut sc.alpha, h_cnt, d);
                            self.backend
                                .gemv_f32(beta_w, Some(beta_b), zt, &mut sc.beta, h_cnt, d);

                            for h in 0..h_cnt {
                                let at = sigmoid(sc.alpha[h]);
                                let bt = sigmoid(sc.beta[h]);
                                let mut qn = 0.0f32;
                                let mut kn = 0.0f32;
                                for j in 0..hd {
                                    qh[j] = silu(qkv[h * hd + j]);
                                    qn += qh[j] * qh[j];
                                    kh[j] = sc.k_conv[h * hd + j];
                                    kn += kh[j] * kh[j];
                                    vh[j] = qkv[2 * inner + h * hd + j];
                                }
                                let iq = 1.0f32 / qn.sqrt().max(1e-6);
                                let ik = 1.0f32 / kn.sqrt().max(1e-6);
                                for j in 0..hd {
                                    qh[j] *= iq;
                                    kh[j] *= ik;
                                }
                                let sh_base = h * hd * hd;
                                for r in 0..hd {
                                    let row = &mut s[sh_base + r * hd..sh_base + (r + 1) * hd];
                                    let mut dk = 0.0f32;
                                    for c_idx in 0..hd {
                                        row[c_idx] *= at;
                                        dk += row[c_idx] * kh[c_idx];
                                    }
                                    let err = bt * (vh[r] - dk);
                                    let mut dq = 0.0f32;
                                    for c_idx in 0..hd {
                                        row[c_idx] += err * kh[c_idx];
                                        dq += row[c_idx] * qh[c_idx];
                                    }
                                    yh[r] = dq;
                                }
                                self.backend.rmsnorm(
                                    &yh[..hd],
                                    out_norm_w,
                                    &mut y_in[h * hd..(h + 1) * hd],
                                );
                                for j in 0..hd {
                                    y_in[h * hd + j] *= silu(gate[h * hd + j]);
                                }
                            }
                        }

                        self.backend.gemm_quant(
                            self.qmode,
                            out_q,
                            out_s,
                            None,
                            &y_in_b[..b_len * inner],
                            &mut proj_b[..b_len * d],
                            b_len,
                            d,
                            inner,
                        );
                        for idx in 0..(b_len * d) {
                            x_b[idx] += proj_b[idx];
                        }
                    }
                    (
                        LayerState::LocalAttn {
                            k_cache,
                            v_cache,
                            cache_len,
                            ring_head,
                            w,
                        },
                        MixerWeights::LocalAttn {
                            qkv_q,
                            qkv_s,
                            qn_w,
                            kn_w,
                            out_q,
                            out_s,
                        },
                    ) => {
                        let h_cnt = cfg.attn_heads;
                        let hd = d / h_cnt;
                        let half = hd / 2;
                        let w_win = *w;
                        let is_rel_rope = cfg.pos_mode == 0;
                        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

                        self.backend.gemm_quant(
                            self.qmode,
                            qkv_q,
                            qkv_s,
                            None,
                            &z_b[..b_len * d],
                            &mut qkv_b[..b_len * 3 * d],
                            b_len,
                            3 * d,
                            d,
                        );

                        let mut qh = [0.0f32; 64];
                        let mut kh = [0.0f32; 64];
                        for t_tok in 0..b_len {
                            let qkv = &qkv_b[t_tok * 3 * d..(t_tok + 1) * 3 * d];
                            let y_in = &mut y_in_b[t_tok * d..(t_tok + 1) * d];

                            let write_slot = if *cache_len < w_win {
                                let ws = *cache_len;
                                *cache_len += 1;
                                ws
                            } else {
                                let ws = *ring_head;
                                *ring_head = (*ring_head + 1) % w_win;
                                ws
                            };
                            let cur_len = *cache_len;
                            let oldest = if cur_len < w_win { 0 } else { *ring_head };

                            for h in 0..h_cnt {
                                self.backend
                                    .rmsnorm(&qkv[h * hd..(h + 1) * hd], qn_w, &mut qh[..hd]);
                                self.backend.rmsnorm(
                                    &qkv[d + h * hd..d + (h + 1) * hd],
                                    kn_w,
                                    &mut kh[..hd],
                                );
                                let kc_base = h * w_win * hd;
                                let vc_base = h * w_win * hd;
                                k_cache[kc_base + write_slot * hd..kc_base + (write_slot + 1) * hd]
                                    .copy_from_slice(&kh[..hd]);
                                v_cache[vc_base + write_slot * hd..vc_base + (write_slot + 1) * hd]
                                    .copy_from_slice(&qkv[2 * d + h * hd..2 * d + (h + 1) * hd]);

                                let mut max_s = -1e30f32;
                                for t in 0..cur_len {
                                    let mut slot = oldest + t;
                                    if slot >= w_win {
                                        slot -= w_win;
                                    }
                                    let kt = &k_cache[kc_base + slot * hd..kc_base + (slot + 1) * hd];
                                    let dot = if is_rel_rope {
                                        let dist = (cur_len - 1) - t;
                                        let ct = &self.cos_tab[dist * half..(dist + 1) * half];
                                        let st = &self.sin_tab[dist * half..(dist + 1) * half];
                                        let mut acc = 0.0f32;
                                        for j in 0..half {
                                            let q0 = qh[2 * j];
                                            let q1 = qh[2 * j + 1];
                                            let qr0 = q0 * ct[j] - q1 * st[j];
                                            let qr1 = q0 * st[j] + q1 * ct[j];
                                            acc += qr0 * kt[2 * j] + qr1 * kt[2 * j + 1];
                                        }
                                        acc
                                    } else {
                                        self.backend.dot_f32(&qh[..hd], kt)
                                    };
                                    let s_val = dot * inv_sqrt_d;
                                    sc.scores[t] = s_val;
                                    if s_val > max_s {
                                        max_s = s_val;
                                    }
                                }

                                softmax_inplace_slice(&mut sc.scores[..cur_len], max_s);
                                let yh = &mut y_in[h * hd..(h + 1) * hd];
                                yh.fill(0.0);
                                for t in 0..cur_len {
                                    let mut slot = oldest + t;
                                    if slot >= w_win {
                                        slot -= w_win;
                                    }
                                    let w_att = sc.scores[t];
                                    let vt = &v_cache[vc_base + slot * hd..vc_base + (slot + 1) * hd];
                                    for j in 0..hd {
                                        yh[j] += w_att * vt[j];
                                    }
                                }
                            }
                        }

                        self.backend.gemm_quant(
                            self.qmode,
                            out_q,
                            out_s,
                            None,
                            &y_in_b[..b_len * d],
                            &mut proj_b[..b_len * d],
                            b_len,
                            d,
                            d,
                        );
                        for idx in 0..(b_len * d) {
                            x_b[idx] += proj_b[idx];
                        }
                    }
                    (
                        LayerState::GqaAttn {
                            k_cache,
                            v_cache,
                            pos,
                            max_ctx,
                        },
                        MixerWeights::GqaAttn {
                            q_q,
                            q_s,
                            q_b,
                            k_q,
                            k_s,
                            k_b,
                            v_q,
                            v_s,
                            v_b,
                            out_q,
                            out_s,
                        },
                    ) => {
                        let n_heads = cfg.attn_heads;
                        let n_kv = cfg.delta_heads;
                        let hd = cfg.delta_head_dim;
                        let half = hd / 2;
                        let q_dim = n_heads * hd;
                        let kv_dim = n_kv * hd;
                        let groups = n_heads / n_kv;
                        let mc = *max_ctx;
                        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

                        let _t0 = if prof { Some(std::time::Instant::now()) } else { None };
                        self.backend.gemm_quant(
                            self.qmode,
                            q_q,
                            q_s,
                            *q_b,
                            &z_b[..b_len * d],
                            &mut gqa_q_b[..b_len * q_dim],
                            b_len,
                            q_dim,
                            d,
                        );
                        self.backend.gemm_quant(
                            self.qmode,
                            k_q,
                            k_s,
                            *k_b,
                            &z_b[..b_len * d],
                            &mut gqa_k_b[..b_len * kv_dim],
                            b_len,
                            kv_dim,
                            d,
                        );
                        self.backend.gemm_quant(
                            self.qmode,
                            v_q,
                            v_s,
                            *v_b,
                            &z_b[..b_len * d],
                            &mut gqa_v_b[..b_len * kv_dim],
                            b_len,
                            kv_dim,
                            d,
                        );
                        if let Some(t) = _t0 { t_qkv += t.elapsed().as_secs_f64() * 1000.0; }
                        let _t1 = if prof { Some(std::time::Instant::now()) } else { None };

                        for t_tok in 0..b_len {
                            let p = *pos;
                            let p_slot = p.min(mc - 1);
                            let seq_len = (p + 1).min(mc);
                            let ct = &self.cos_tab[p_slot * half..(p_slot + 1) * half];
                            let st_tab = &self.sin_tab[p_slot * half..(p_slot + 1) * half];

                            let qt = &mut gqa_q_b[t_tok * q_dim..(t_tok + 1) * q_dim];
                            let kt = &mut gqa_k_b[t_tok * kv_dim..(t_tok + 1) * kv_dim];
                            let vt = &gqa_v_b[t_tok * kv_dim..(t_tok + 1) * kv_dim];
                            let y_in = &mut y_in_b[t_tok * q_dim..(t_tok + 1) * q_dim];

                            // Split-half RoPE on Q
                            for h in 0..n_heads {
                                let base = h * hd;
                                for j in 0..half {
                                    let x0 = qt[base + j];
                                    let x1 = qt[base + j + half];
                                    qt[base + j] = x0 * ct[j] - x1 * st_tab[j];
                                    qt[base + j + half] = x1 * ct[j] + x0 * st_tab[j];
                                }
                            }
                            // Split-half RoPE on K + store K, V into FP16 cache
                            for kh in 0..n_kv {
                                let base = kh * hd;
                                let kc_off = kh * mc * hd + p_slot * hd;
                                for j in 0..half {
                                    let x0 = kt[base + j];
                                    let x1 = kt[base + j + half];
                                    k_cache[kc_off + j] = f32_to_f16(x0 * ct[j] - x1 * st_tab[j]);
                                    k_cache[kc_off + j + half] = f32_to_f16(x1 * ct[j] + x0 * st_tab[j]);
                                }
                                for j in 0..hd {
                                    v_cache[kc_off + j] = f32_to_f16(vt[base + j]);
                                }
                            }

                            // Causal GQA attention (FP16 KV cache)
                            for h in 0..n_heads {
                                let kh = h / groups;
                                let qh = &qt[h * hd..(h + 1) * hd];
                                let kc_base = kh * mc * hd;
                                let mut max_s = -1e30f32;
                                for t in 0..seq_len {
                                    let k_row = &k_cache[kc_base + t * hd..kc_base + (t + 1) * hd];
                                    let sv = dot_f32_f16(qh, k_row) * inv_sqrt_d;
                                    sc.scores[t] = sv;
                                    if sv > max_s {
                                        max_s = sv;
                                    }
                                }
                                softmax_inplace_slice(&mut sc.scores[..seq_len], max_s);
                                let yh = &mut y_in[h * hd..(h + 1) * hd];
                                yh.fill(0.0);
                                for t in 0..seq_len {
                                    let w_att = sc.scores[t];
                                    let v_row = &v_cache[kc_base + t * hd..kc_base + (t + 1) * hd];
                                    axpy_f32_f16(yh, v_row, w_att);
                                }
                            }
                            *pos = (p + 1).min(mc - 1);
                        }
                        if let Some(t) = _t1 { t_attn += t.elapsed().as_secs_f64() * 1000.0; }
                        let _t2 = if prof { Some(std::time::Instant::now()) } else { None };

                        self.backend.gemm_quant(
                            self.qmode,
                            out_q,
                            out_s,
                            None,
                            &y_in_b[..b_len * q_dim],
                            &mut proj_b[..b_len * d],
                            b_len,
                            d,
                            q_dim,
                        );
                        if let Some(t) = _t2 { t_out += t.elapsed().as_secs_f64() * 1000.0; }
                        for idx in 0..(b_len * d) {
                            x_b[idx] += proj_b[idx];
                        }
                    }
                    _ => return Err(format!("LayerState / MixerWeights mismatch at L{i}")),
                }

                // 2. Batched Shared SwiGLU + Expert-Grouped MoE GEMM
                for b in &mut exp_buckets {
                    b.clear();
                }
                for t in 0..b_len {
                    self.backend.rmsnorm(
                        &x_b[t * d..(t + 1) * d],
                        lw.f_norm,
                        &mut z_b[t * d..(t + 1) * d],
                    );
                    if n_exp > 0 {
                        self.backend.gemv_f32(
                            lw.router_w,
                            None,
                            &z_b[t * d..(t + 1) * d],
                            &mut sc.r_log,
                            n_exp,
                            d,
                        );
                        let (mut e0, mut e1) = (0usize, 1usize);
                        let (mut s0, mut s1) = (-1e30f32, -1e30f32);
                        for e in 0..n_exp {
                            let sc_v = sc.r_log[e] + lw.exp_bias[e];
                            if sc_v > s0 {
                                s1 = s0;
                                e1 = e0;
                                s0 = sc_v;
                                e0 = e;
                            } else if sc_v > s1 {
                                s1 = sc_v;
                                e1 = e;
                            }
                        }
                        let mx = s0.max(s1);
                        let p0_raw = (s0 - mx).exp();
                        let p1_raw = (s1 - mx).exp();
                        let inv_p = 1.0f32 / (p0_raw + p1_raw + 1e-9);
                        exp_buckets[e0].push((t, p0_raw * inv_p));
                        exp_buckets[e1].push((t, p1_raw * inv_p));
                    }
                }

                // Batched Shared SwiGLU
                let _t3 = if prof { Some(std::time::Instant::now()) } else { None };
                self.backend.gemm_quant(
                    self.qmode,
                    lw.sh_up_q,
                    lw.sh_up_s,
                    None,
                    &z_b[..b_len * d],
                    &mut sh_u_b[..b_len * 2 * h_sh],
                    b_len,
                    2 * h_sh,
                    d,
                );
                if let Some(t) = _t3 { t_up += t.elapsed().as_secs_f64() * 1000.0; }
                let _t4 = if prof { Some(std::time::Instant::now()) } else { None };
                for t in 0..b_len {
                    let su = &sh_u_b[t * 2 * h_sh..(t + 1) * 2 * h_sh];
                    let sm = &mut sh_m_b[t * h_sh..(t + 1) * h_sh];
                    silu_mul_slice(&su[..h_sh], &su[h_sh..2 * h_sh], sm);
                }
                if let Some(t) = _t4 { t_silu += t.elapsed().as_secs_f64() * 1000.0; }
                let _t5 = if prof { Some(std::time::Instant::now()) } else { None };
                self.backend.gemm_quant(
                    self.qmode,
                    lw.sh_dn_q,
                    lw.sh_dn_s,
                    None,
                    &sh_m_b[..b_len * h_sh],
                    &mut sh_o_b[..b_len * d],
                    b_len,
                    d,
                    h_sh,
                );
                if let Some(t) = _t5 { t_dn += t.elapsed().as_secs_f64() * 1000.0; }
                for idx in 0..(b_len * d) {
                    x_b[idx] += sh_o_b[idx];
                }

                // Expert-grouped GEMM: load each active expert ONCE for all tokens routed to it
                for (e, bucket) in exp_buckets.iter().enumerate() {
                    let cnt = bucket.len();
                    if cnt == 0 {
                        continue;
                    }
                    for (k_i, &(t, _)) in bucket.iter().enumerate() {
                        exp_x[k_i * d..(k_i + 1) * d].copy_from_slice(&z_b[t * d..(t + 1) * d]);
                    }
                    self.backend.gemm_quant(
                        self.qmode,
                        &lw.w_up_q[e * self.up_q_stride..(e + 1) * self.up_q_stride],
                        &lw.w_up_s[e * self.up_s_stride..(e + 1) * self.up_s_stride],
                        None,
                        &exp_x[..cnt * d],
                        &mut exp_u[..cnt * 2 * h_ex],
                        cnt,
                        2 * h_ex,
                        d,
                    );
                    for k_i in 0..cnt {
                        let eu = &exp_u[k_i * 2 * h_ex..(k_i + 1) * 2 * h_ex];
                        let em = &mut exp_m[k_i * h_ex..(k_i + 1) * h_ex];
                        silu_mul_slice(&eu[..h_ex], &eu[h_ex..2 * h_ex], em);
                    }
                    self.backend.gemm_quant(
                        self.qmode,
                        &lw.w_dn_q[e * self.dn_q_stride..(e + 1) * self.dn_q_stride],
                        &lw.w_dn_s[e * self.dn_s_stride..(e + 1) * self.dn_s_stride],
                        None,
                        &exp_m[..cnt * h_ex],
                        &mut exp_o[..cnt * d],
                        cnt,
                        d,
                        h_ex,
                    );
                    for (k_i, &(t, p)) in bucket.iter().enumerate() {
                        let dst = &mut x_b[t * d..(t + 1) * d];
                        let src = &exp_o[k_i * d..(k_i + 1) * d];
                        for j in 0..d {
                            dst[j] += p * src[j];
                        }
                    }
                }
            }

            if is_last_chunk && compute_last_logits {
                let _t6 = if prof { Some(std::time::Instant::now()) } else { None };
                let last_x = &x_b[(b_len - 1) * d..b_len * d];
                self.backend.rmsnorm(last_x, self.norm_w, &mut sc.z);
                self.backend.gemv_quant(
                    self.qmode,
                    self.head_q,
                    self.head_s,
                    None,
                    &sc.z,
                    &mut sc.logits,
                    cfg.vocab_size,
                    d,
                );
                if let Some(t) = _t6 { t_head += t.elapsed().as_secs_f64() * 1000.0; }
            }
        }
        if prof {
            eprintln!(
                "[PROFILE PREFILL n={}] qkv={:.1}ms attn={:.1}ms out={:.1}ms ffn_up={:.1}ms silu={:.1}ms ffn_dn={:.1}ms head={:.1}ms",
                tok_ids.len(), t_qkv, t_attn, t_out, t_up, t_silu, t_dn, t_head
            );
        }
        Ok(())
    }

    pub fn max_window(&self) -> usize {
        self.max_w
    }

    /// Streams generated tokens in real time using batched GEMM prefill + zero-alloc decode.
    /// Return `false` from `on_token` to stop generation early.
    pub fn generate_stream<F>(
        &self,
        prompt_ids: &[usize],
        state: &mut EngineState,
        sc: &mut Scratch,
        max_new: usize,
        eos_id: usize,
        sampler_cfg: SamplerConfig,
        mut on_token: F,
    ) -> Result<(Vec<usize>, GenerateStats), String>
    where
        F: FnMut(usize) -> bool,
    {
        if prompt_ids.is_empty() || max_new == 0 {
            return Ok((
                Vec::new(),
                GenerateStats {
                    prompt_tokens: prompt_ids.len(),
                    generated_tokens: 0,
                    prefill_ms: 0.0,
                    decode_ms: 0.0,
                },
            ));
        }

        let t_pre = std::time::Instant::now();
        self.prefill_tokens(prompt_ids, state, sc, true)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let t_dec = std::time::Instant::now();
        let mut sampler = Sampler::new(sampler_cfg);
        let mut history: Vec<usize> = Vec::with_capacity(prompt_ids.len() + max_new);
        history.extend_from_slice(prompt_ids);
        let mut out_ids = Vec::with_capacity(max_new);

        let mut cur = sampler.sample(&mut sc.logits, &history);
        if cur != eos_id {
            out_ids.push(cur);
            history.push(cur);
            if on_token(cur) {
                for _ in 1..max_new {
                    self.step_token(cur, state, sc, true)?;
                    cur = sampler.sample(&mut sc.logits, &history);
                    if cur == eos_id {
                        break;
                    }
                    out_ids.push(cur);
                    history.push(cur);
                    if !on_token(cur) {
                        break;
                    }
                }
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        Ok((
            out_ids,
            GenerateStats {
                prompt_tokens: prompt_ids.len(),
                generated_tokens: history.len() - prompt_ids.len(),
                prefill_ms,
                decode_ms,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 256,
            d_model: 64,
            n_layers: 3,
            rglru_m: 64,
            rglru_r: 16,
            delta_heads: 2,
            delta_head_dim: 16,
            attn_heads: 2,
            num_experts: 4,
            top_k: 2,
            h_shared: 32,
            h_expert: 32,
            pos_mode: 0,
            layer_types: vec![0, 1, 2],
            local_windows: vec![0, 0, 16],
        }
    }

    #[test]
    fn test_state_constant_size_and_scratch() {
        let cfg = sample_config();
        let st = EngineState::new(&cfg);
        let expected_bytes = (64 + 64 * 3 + 2 * 16 * 16 + 32 * 3 + 2 * 2 * 16 * 32) * 4;
        assert_eq!(st.state_bytes(), expected_bytes);

        let sc = Scratch::new(&cfg);
        assert_eq!(sc.logits.len(), cfg.vocab_size);
    }

    #[test]
    fn test_volatile_zero_clears_buffer() {
        let mut buf = vec![42.0f32; 128];
        volatile_zero(&mut buf);
        assert!(buf.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_sampler_greedy_and_rep_penalty() {
        let mut logits = vec![0.1, 2.5, 5.0, 4.0];
        let mut s = Sampler::new(SamplerConfig::default());
        assert_eq!(s.sample(&mut logits, &[]), 2);

        // With rep_penalty=2.0 on token 2, logit[2]=5.0/2.0=2.5 < logit[3]=4.0 -> picks 3
        let mut s_rep = Sampler::new(SamplerConfig {
            temperature: 0.0,
            rep_penalty: 2.0,
            ..Default::default()
        });
        assert_eq!(s_rep.sample(&mut logits, &[2]), 3);
    }

    #[test]
    fn test_state_clone_and_reset() {
        let cfg = sample_config();
        let mut st = EngineState::new(&cfg);
        if let LayerState::RgLru { h, .. } = &mut st.layers[0] {
            h[0] = 3.14;
        }
        let snap = st.clone();
        st.reset();
        if let LayerState::RgLru { h, .. } = &st.layers[0] {
            assert_eq!(h[0], 0.0);
        }
        if let LayerState::RgLru { h, .. } = &snap.layers[0] {
            assert_eq!(h[0], 3.14);
        }
    }
}
