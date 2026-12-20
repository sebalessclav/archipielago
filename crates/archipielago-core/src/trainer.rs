//! Pure-Rust on-device LoRA + RMSNorm trainer (CPU). Forward reuses the engine's per-token mixer
//! blocks; backward is exact through the LM head, final norm and every layer's shared SwiGLU,
//! f_norm and mixer output projection. Adapters merge back into a standalone DWC1 cartridge.
use crate::engine::{AttnPath, MixerWeights};
use crate::math::{add_into, conv4_silu_vec, rglru_update, sigmoid, silu, top2_route};
use crate::{ArchipielagoEngine, EngineState, LayerState, Scratch};
use archipielago_format::{dequant_matrix, f32_to_le_bytes, quantize_matrix, ModelConfig};
use archipielago_hal::{ComputeBackend, QuantMode};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub rank: usize,
    pub alpha: f32,
    pub lr_max: f32,
    pub lr_min: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self { rank: 16, alpha: 32.0, lr_max: 3.0e-4, lr_min: 1.0e-5, weight_decay: 0.01, grad_clip: 1.0, warmup_steps: 20, total_steps: 200, seed: 42 }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TrainStepStats {
    pub step: usize,
    pub loss: f32,
    pub ppl: f32,
    pub lr: f32,
    pub grad_norm: f32,
    pub tokens: usize,
    pub step_ms: f64,
    pub tok_s: f64,
}

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed } }
    }

    #[inline(always)]
    fn next_f32_signed(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let u = ((v >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

/// Input width of layer `lt`'s mixer output projection.
fn mixer_out_in(mcfg: &ModelConfig, lt: u8) -> usize {
    match lt {
        0 => mcfg.rglru_m,
        1 => mcfg.delta_heads * mcfg.delta_head_dim,
        _ => mcfg.d_model,
    }
}

/// Low-Rank Adapter `delta_y = scale * B @ (A @ x)` with embedded AdamW moments.
struct LoraMatrix {
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    scale: f32,
    a: Vec<f32>,  // [rank, in_dim]
    b: Vec<f32>,  // [out_dim, rank]
    ga: Vec<f32>, // [rank, in_dim]
    gb: Vec<f32>, // [out_dim, rank]
    ma: Vec<f32>,
    va: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

impl LoraMatrix {
    fn new(in_dim: usize, out_dim: usize, rank: usize, alpha: f32, rng: &mut Rng) -> Self {
        let bound = (1.0f32 / (in_dim.max(1) as f32)).sqrt();
        let a: Vec<f32> = (0..rank * in_dim).map(|_| rng.next_f32_signed() * bound).collect();
        let (a_len, b_len) = (a.len(), out_dim * rank);
        Self {
            in_dim,
            out_dim,
            rank,
            scale: alpha / (rank.max(1) as f32),
            a,
            b: vec![0.0; b_len],
            ga: vec![0.0; a_len],
            gb: vec![0.0; b_len],
            ma: vec![0.0; a_len],
            va: vec![0.0; a_len],
            mb: vec![0.0; b_len],
            vb: vec![0.0; b_len],
        }
    }

    fn param_count(&self) -> usize {
        self.a.len() + self.b.len()
    }

    fn zero_grad(&mut self) {
        self.ga.fill(0.0);
        self.gb.fill(0.0);
    }

    /// Adds `scale * B @ (A @ x)` into `y`.
    fn add_forward(&self, x: &[f32], y: &mut [f32]) {
        let r = self.rank;
        debug_assert!(r <= 64);
        let mut u = [0.0f32; 64];
        for k in 0..r {
            u[k] = dot_f32_fast(&self.a[k * self.in_dim..(k + 1) * self.in_dim], x) * self.scale;
        }
        for o in 0..self.out_dim {
            let brow = &self.b[o * r..(o + 1) * r];
            let mut acc = 0.0f32;
            for k in 0..r {
                acc += brow[k] * u[k];
            }
            y[o] += acc;
        }
    }

    /// Exact backward: accumulates `dA`, `dB` into caller buffers and adds `d_x_lora` into `dx`.
    fn backward_into(&self, x: &[f32], dy: &[f32], ga: &mut [f32], gb: &mut [f32], dx: Option<&mut [f32]>) {
        let r = self.rank;
        let (mut u, mut du) = ([0.0f32; 64], [0.0f32; 64]);
        // u = A @ x
        for k in 0..r {
            u[k] = dot_f32_fast(&self.a[k * self.in_dim..(k + 1) * self.in_dim], x);
        }
        // dB += scale * outer(dy, u), du = scale * B^T @ dy
        for o in 0..self.out_dim {
            if dy[o].abs() < 1e-12 {
                continue;
            }
            let s_dyo = dy[o] * self.scale;
            let brow = &self.b[o * r..(o + 1) * r];
            let gb_row = &mut gb[o * r..(o + 1) * r];
            for k in 0..r {
                gb_row[k] += s_dyo * u[k];
                du[k] += s_dyo * brow[k];
            }
        }
        // dA += outer(du, x)
        for k in 0..r {
            if du[k].abs() >= 1e-12 {
                axpy_f32_fast(&mut ga[k * self.in_dim..(k + 1) * self.in_dim], x, du[k]);
            }
        }
        // dx += A^T @ du
        if let Some(dx_buf) = dx {
            for k in 0..r {
                if du[k].abs() >= 1e-12 {
                    axpy_f32_fast(dx_buf, &self.a[k * self.in_dim..(k + 1) * self.in_dim], du[k]);
                }
            }
        }
    }

    #[cfg(test)]
    fn backward_accum(&mut self, x: &[f32], dy: &[f32], dx: Option<&mut [f32]>) {
        let mut ga = vec![0.0f32; self.ga.len()];
        let mut gb = vec![0.0f32; self.gb.len()];
        self.backward_into(x, dy, &mut ga, &mut gb, dx);
        add_into(&mut self.ga, &ga);
        add_into(&mut self.gb, &gb);
    }

    fn grad_norm_sq(&self) -> f64 {
        self.ga.iter().chain(&self.gb).map(|&g| (g as f64) * (g as f64)).sum()
    }

    fn adamw_step(&mut self, lr: f32, wd: f32, clip_scale: f32, bc1: f32, bc2: f32) {
        adamw_update(&mut self.a, &self.ga, &mut self.ma, &mut self.va, lr, wd, clip_scale, bc1, bc2);
        adamw_update(&mut self.b, &self.gb, &mut self.mb, &mut self.vb, lr, wd, clip_scale, bc1, bc2);
    }

    /// Merges `scale * B @ A` into a row-major FP32 base matrix `[out_dim, in_dim]`.
    fn merge_into(&self, base_w: &mut [f32]) {
        let r = self.rank;
        for o in 0..self.out_dim {
            let brow = &self.b[o * r..(o + 1) * r];
            let wrow = &mut base_w[o * self.in_dim..(o + 1) * self.in_dim];
            for k in 0..r {
                let sb = self.scale * brow[k];
                if sb.abs() >= 1e-12 {
                    axpy_f32_fast(wrow, &self.a[k * self.in_dim..(k + 1) * self.in_dim], sb);
                }
            }
        }
    }
}

struct NormParam {
    w: Vec<f32>,
    g: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl NormParam {
    fn from_slice(src: &[f32]) -> Self {
        let n = src.len();
        Self { w: src.to_vec(), g: vec![0.0; n], m: vec![0.0; n], v: vec![0.0; n] }
    }

    fn zero_grad(&mut self) {
        self.g.fill(0.0);
    }

    fn grad_norm_sq(&self) -> f64 {
        self.g.iter().map(|&x| (x as f64) * (x as f64)).sum()
    }

    fn adamw_step(&mut self, lr: f32, clip_scale: f32, bc1: f32, bc2: f32) {
        // no weight decay on 1D norm weights
        adamw_update(&mut self.w, &self.g, &mut self.m, &mut self.v, lr, 0.0, clip_scale, bc1, bc2);
    }
}

#[allow(clippy::too_many_arguments)]
fn adamw_update(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, wd: f32, clip_scale: f32, bc1: f32, bc2: f32) {
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPS: f32 = 1e-8;
    let wd_factor = 1.0 - lr * wd;
    for i in 0..p.len() {
        let gi = g[i] * clip_scale;
        m[i] = BETA1 * m[i] + (1.0 - BETA1) * gi;
        v[i] = BETA2 * v[i] + (1.0 - BETA2) * gi * gi;
        let (m_hat, v_hat) = (m[i] / bc1, v[i] / bc2);
        p[i] = p[i] * wd_factor - lr * m_hat / (v_hat.sqrt() + EPS);
    }
}

/// RMSNorm forward returning `inv_rms`.
fn rmsnorm_forward(x: &[f32], w: &[f32], out: &mut [f32]) -> f32 {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv_rms = 1.0f32 / (ss / (x.len() as f32) + 1e-6).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * w[i];
    }
    inv_rms
}

/// Exact RMSNorm backward: accumulates `dw` and adds `dx` into `dx_out`.
fn rmsnorm_backward(x: &[f32], w: &[f32], inv_rms: f32, dz: &[f32], dw: &mut [f32], dx_out: &mut [f32]) {
    let mut dot = 0.0f32;
    for i in 0..x.len() {
        dw[i] += dz[i] * x[i] * inv_rms;
        dot += dz[i] * w[i] * x[i];
    }
    let coeff = dot * (inv_rms * inv_rms * inv_rms) / (x.len() as f32);
    for i in 0..x.len() {
        dx_out[i] += dz[i] * w[i] * inv_rms - x[i] * coeff;
    }
}

/// Exact SwiGLU backward: `mid[j] = silu(g[j]) * u[j]`, where `up_out = [g, u]`.
fn swiglu_backward(up_out: &[f32], d_mid: &[f32], d_up_out: &mut [f32]) {
    let h = d_mid.len();
    for j in 0..h {
        let (g, u, dm) = (up_out[j], up_out[h + j], d_mid[j]);
        let sig = sigmoid(g);
        let d_silu = sig * (1.0 + g * (1.0 - sig));
        d_up_out[j] = dm * u * d_silu;
        d_up_out[h + j] = dm * (g * sig);
    }
}

/// Exact Cross-Entropy loss + softmax gradient for a single token.
/// Writes `d_logits = (softmax(logits) - one_hot(target)) * inv_scale`.
fn cross_entropy_backward(logits: &[f32], target: usize, inv_scale: f32, d_logits: &mut [f32]) -> f32 {
    let max_l = logits.iter().fold(-1e30f32, |m, &v| if v > m { v } else { m });
    let mut sum_e = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let e = crate::math::expf(v - max_l);
        d_logits[i] = e;
        sum_e += e;
    }
    let inv_sum = 1.0f32 / sum_e.max(1e-12);
    let loss = -(logits[target] - max_l) + sum_e.max(1e-12).ln();
    for (i, dl) in d_logits.iter_mut().enumerate() {
        let p = *dl * inv_sum;
        *dl = (if i == target { p - 1.0 } else { p }) * inv_scale;
    }
    loss
}

// ==================== AVX2+FMA SIMD TRAINING KERNELS ====================
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], alpha: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let va = _mm256_set1_ps(alpha);
    let (dptr, sptr) = (dst.as_mut_ptr(), src.as_ptr());
    let mut i = 0usize;
    while i + 8 <= n {
        _mm256_storeu_ps(dptr.add(i), _mm256_fmadd_ps(va, _mm256_loadu_ps(sptr.add(i)), _mm256_loadu_ps(dptr.add(i))));
        i += 8;
    }
    while i < n {
        *dptr.add(i) += alpha * *sptr.add(i);
        i += 1;
    }
}

#[inline(always)]
fn axpy_f32_fast(dst: &mut [f32], src: &[f32], alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { axpy_f32_avx2(dst, src, alpha) };
        return;
    }
    for i in 0..dst.len() {
        dst[i] += alpha * src[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc);
        i += 8;
    }
    let s128 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    let sums = _mm_add_ps(s128, _mm_movehdup_ps(s128));
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(sums, sums)));
    while i < n {
        total += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    total
}

#[inline(always)]
fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { dot_f32_avx2(a, b) };
    }
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_int8_transpose_add_avx2(q_bytes: &[u8], s: &[f32], dy: &[f32], dx: &mut [f32], rows: usize, cols: usize) {
    use std::arch::x86_64::*;
    let (dptr, qptr) = (dx.as_mut_ptr(), q_bytes.as_ptr());
    for r in 0..rows {
        let dyr = *dy.get_unchecked(r);
        if dyr.abs() < 1e-7 {
            continue;
        }
        let coeff = dyr * *s.get_unchecked(r);
        let vc = _mm256_set1_ps(coeff);
        let row_ptr = qptr.add(r * cols);
        let mut c = 0usize;
        while c + 8 <= cols {
            let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(row_ptr.add(c) as *const __m128i)));
            _mm256_storeu_ps(dptr.add(c), _mm256_fmadd_ps(vc, qf, _mm256_loadu_ps(dptr.add(c))));
            c += 8;
        }
        while c < cols {
            *dptr.add(c) += coeff * (*row_ptr.add(c) as i8 as f32);
            c += 1;
        }
    }
}

/// Transposed quantized matrix-vector multiply: `dx += W^T @ dy` for `[rows, cols]` row-major `W`.
fn gemv_quant_transpose_add(qmode: QuantMode, q_bytes: &[u8], s: &[f32], dy: &[f32], dx: &mut [f32], rows: usize, cols: usize) {
    match qmode {
        QuantMode::Int8 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                unsafe { gemv_int8_transpose_add_avx2(q_bytes, s, dy, dx, rows, cols) };
                return;
            }
            for r in 0..rows {
                if dy[r].abs() < 1e-7 {
                    continue;
                }
                let coeff = dy[r] * s[r];
                let row = &q_bytes[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    dx[c] += coeff * (row[c] as i8 as f32);
                }
            }
        }
        QuantMode::Q4_0 => {
            let nb = cols / 32;
            let q_stride = nb * 16;
            for r in 0..rows {
                if dy[r].abs() < 1e-7 {
                    continue;
                }
                let row_q = &q_bytes[r * q_stride..(r + 1) * q_stride];
                let row_s = &s[r * nb..(r + 1) * nb];
                for b in 0..nb {
                    let coeff = dy[r] * row_s[b];
                    let qb = &row_q[b * 16..(b + 1) * 16];
                    let dst = &mut dx[b * 32..(b + 1) * 32];
                    for j in 0..16 {
                        dst[j] += coeff * (((qb[j] & 0x0F) as i32 - 8) as f32);
                        dst[16 + j] += coeff * ((((qb[j] >> 4) & 0x0F) as i32 - 8) as f32);
                    }
                }
            }
        }
    }
}

struct LayerAdapters {
    out_lora: LoraMatrix,
    f_norm: NormParam,
    sh_up_lora: LoraMatrix,
    sh_dn_lora: LoraMatrix,
}

/// Activations cached by the forward pass for one layer (all tokens, row-major).
struct LayerActCache {
    mixer_y: Vec<f32>,
    x_post_mixer: Vec<f32>,
    f_inv_rms: Vec<f32>,
    z_f: Vec<f32>,
    sh_u: Vec<f32>,
    sh_mid: Vec<f32>,
    out_in_dim: usize,
}

/// Forward-pass outputs: per-token logits, plus (when recording) what the backward pass needs.
struct Forward {
    logits: Vec<Vec<f32>>,
    h_final: Vec<Vec<f32>>,
    x_final: Vec<Vec<f32>>,
    final_inv_rms: Vec<f32>,
    layers: Vec<LayerActCache>,
}

/// Pure-Rust on-device LoRA + Norm trainer for DWC1 cartridges.
/// Runs full forward through the base cartridge + adapters, exact backward through
/// Head, Final RMSNorm, and all N layers' Shared SwiGLU FFN, f_norm, and Mixer output
/// projections, updates via AdamW, and merges directly back into a standalone DWC1 file.
pub struct NativeTrainer<'a, B: ComputeBackend> {
    pub engine: &'a ArchipielagoEngine<'a, B>,
    pub cfg: TrainConfig,
    layers: Vec<LayerAdapters>,
    norm_w: NormParam,
    head_lora: LoraMatrix,
    pub step: usize,
}

impl<'a, B: ComputeBackend> NativeTrainer<'a, B> {
    pub fn new(engine: &'a ArchipielagoEngine<'a, B>, cfg: TrainConfig) -> Result<Self, String> {
        if cfg.rank == 0 || cfg.rank > 64 {
            return Err(format!("LoRA rank must be in 1..=64, got {}", cfg.rank));
        }
        let mcfg = &engine.cart.header.config;
        let (d, h_sh) = (mcfg.d_model, mcfg.h_shared);
        let mut rng = Rng::new(cfg.seed);
        let mut layers = Vec::with_capacity(mcfg.n_layers);
        for i in 0..mcfg.n_layers {
            layers.push(LayerAdapters {
                out_lora: LoraMatrix::new(mixer_out_in(mcfg, mcfg.layer_types[i]), d, cfg.rank, cfg.alpha, &mut rng),
                f_norm: NormParam::from_slice(engine.layers[i].f_norm),
                sh_up_lora: LoraMatrix::new(d, 2 * h_sh, cfg.rank, cfg.alpha, &mut rng),
                sh_dn_lora: LoraMatrix::new(h_sh, d, cfg.rank, cfg.alpha, &mut rng),
            });
        }
        let norm_w = NormParam::from_slice(engine.norm_w);
        let head_lora = LoraMatrix::new(d, mcfg.vocab_size, cfg.rank, cfg.alpha, &mut rng);
        Ok(Self { engine, cfg, layers, norm_w, head_lora, step: 0 })
    }

    pub fn trainable_params(&self) -> usize {
        let per_layer: usize = self.layers.iter().map(|l| l.out_lora.param_count() + l.f_norm.w.len() + l.sh_up_lora.param_count() + l.sh_dn_lora.param_count()).sum();
        self.norm_w.w.len() + self.head_lora.param_count() + per_layer
    }

    /// Total RAM used by trainable weights, gradients, and AdamW moments (4 * f32 per param).
    pub fn adapter_ram_bytes(&self) -> usize {
        self.trainable_params() * 4 * 4
    }

    fn current_lr(&self, step: usize) -> f32 {
        let warm = self.cfg.warmup_steps.max(1);
        if step <= warm {
            self.cfg.lr_max * (step as f32) / (warm as f32)
        } else {
            let denom = self.cfg.total_steps.saturating_sub(warm).max(1) as f32;
            let prog = ((step - warm) as f32 / denom).min(1.0);
            self.cfg.lr_min + 0.5 * (self.cfg.lr_max - self.cfg.lr_min) * (1.0 + (std::f32::consts::PI * prog).cos())
        }
    }

    fn zero_grad(&mut self) {
        self.norm_w.zero_grad();
        self.head_lora.zero_grad();
        for l in &mut self.layers {
            l.out_lora.zero_grad();
            l.f_norm.zero_grad();
            l.sh_up_lora.zero_grad();
            l.sh_dn_lora.zero_grad();
        }
    }

    /// Forward pass for a sequence of `input_ids`, caching activations when `record_acts` is true.
    fn forward_sequence(&self, input_ids: &[usize], record_acts: bool) -> Result<Forward, String> {
        let eng = self.engine;
        let mcfg = &eng.cart.header.config;
        let (t_len, d, h_sh, h_ex) = (input_ids.len(), mcfg.d_model, mcfg.h_shared, mcfg.h_expert);
        let mut state = EngineState::new(mcfg);
        let mut sc = Scratch::new(mcfg);
        let cap = if record_acts { t_len } else { 0 };
        let mut fw = Forward {
            logits: Vec::with_capacity(t_len),
            h_final: Vec::with_capacity(cap),
            x_final: Vec::with_capacity(cap),
            final_inv_rms: Vec::with_capacity(cap),
            layers: (0..if record_acts { mcfg.n_layers } else { 0 })
                .map(|i| {
                    let out_in = mixer_out_in(mcfg, mcfg.layer_types[i]);
                    LayerActCache {
                        mixer_y: Vec::with_capacity(t_len * out_in),
                        x_post_mixer: Vec::with_capacity(t_len * d),
                        f_inv_rms: Vec::with_capacity(t_len),
                        z_f: Vec::with_capacity(t_len * d),
                        sh_u: Vec::with_capacity(t_len * 2 * h_sh),
                        sh_mid: Vec::with_capacity(t_len * h_sh),
                        out_in_dim: out_in,
                    }
                })
                .collect(),
        };

        for &tok_id in input_ids {
            eng.embed(tok_id, &mut sc.x);
            for i in 0..mcfg.n_layers {
                let (lw, la) = (&eng.layers[i], &self.layers[i]);
                eng.backend.rmsnorm(&sc.x, lw.m_norm, &mut sc.z);

                // 1. Frozen mixer -> (mixer output y, output projection)
                let (y, out_q, out_s): (&[f32], &[u8], &[f32]) = match (&mut state.layers[i], &lw.mixer) {
                    (LayerState::RgLru { h, c }, MixerWeights::RgLru { in_q, in_s, conv_w, conv_b, dt1_q, dt1_s, dt1_b, dt2_q, dt2_s, dt2_b, log_rate, out_q, out_s }) => {
                        let (m, r) = (mcfg.rglru_m, mcfg.rglru_r);
                        eng.gemv(in_q, in_s, None, &sc.z, &mut sc.vg, 2 * m, d);
                        conv4_silu_vec(conv_w, conv_b, c, &sc.vg[..m], &mut sc.vc);
                        eng.gemv(dt1_q, dt1_s, Some(dt1_b), &sc.vc, &mut sc.dt1, r, m);
                        sc.dt1.iter_mut().for_each(|v| *v = silu(*v));
                        eng.gemv(dt2_q, dt2_s, Some(dt2_b), &sc.dt1, &mut sc.dt2, m, r);
                        rglru_update(h, &sc.dt2, log_rate, &sc.vc, &sc.vg[m..], &mut sc.y_rg);
                        (&sc.y_rg[..m], *out_q, *out_s)
                    }
                    (LayerState::DeltaNet { s, c }, mw @ MixerWeights::DeltaNet { qkv_q, qkv_s, gate_q, gate_s, out_q, out_s, .. }) => {
                        let inner = mcfg.delta_heads * mcfg.delta_head_dim;
                        eng.gemv(qkv_q, qkv_s, None, &sc.z, &mut sc.qkv[..3 * inner], 3 * inner, d);
                        eng.gemv(gate_q, gate_s, None, &sc.z, &mut sc.gate, inner, d);
                        eng.deltanet_token(mw, s, c, &sc.z, &sc.qkv, &sc.gate, &mut sc.y_in, &mut sc.k_conv, &mut sc.alpha, &mut sc.beta, true);
                        (&sc.y_in[..inner], *out_q, *out_s)
                    }
                    (LayerState::LocalAttn { k_cache, v_cache, cache_len, ring_head, w }, MixerWeights::LocalAttn { qkv_q, qkv_s, qn_w, kn_w, out_q, out_s }) => {
                        eng.gemv(qkv_q, qkv_s, None, &sc.z, &mut sc.qkv[..3 * d], 3 * d, d);
                        eng.local_attn_token(&sc.qkv, &mut sc.y_in, k_cache, v_cache, cache_len, ring_head, *w, qn_w, kn_w, &mut sc.scores, AttnPath::Train);
                        (&sc.y_in[..d], *out_q, *out_s)
                    }
                    (LayerState::GqaAttn { k_cache, v_cache, pos, max_ctx }, MixerWeights::GqaAttn { q_q, q_s, q_b, k_q, k_s, k_b, v_q, v_s, v_b, out_q, out_s }) => {
                        let (n_q, n_kv) = (mcfg.attn_heads, mcfg.delta_heads.max(1));
                        let hd = d / n_q;
                        let kv_dim = n_kv * hd;
                        let (qb, kvb) = sc.qkv.split_at_mut(d);
                        let (kb, vb) = kvb.split_at_mut(kv_dim);
                        eng.gemv(q_q, q_s, *q_b, &sc.z, qb, d, d);
                        eng.gemv(k_q, k_s, *k_b, &sc.z, kb, kv_dim, d);
                        eng.gemv(v_q, v_s, *v_b, &sc.z, &mut vb[..kv_dim], kv_dim, d);
                        eng.gqa_token(qb, kb, vb, &mut sc.y_in, k_cache, v_cache, pos, *max_ctx, n_q, n_kv, hd, &mut sc.scores);
                        (&sc.y_in[..d], *out_q, *out_s)
                    }
                    _ => return Err(format!("LayerState / MixerWeights mismatch at L{i}")),
                };
                if record_acts {
                    fw.layers[i].mixer_y.extend_from_slice(y);
                }
                eng.gemv(out_q, out_s, None, y, &mut sc.proj, d, y.len());
                la.out_lora.add_forward(y, &mut sc.proj);
                add_into(&mut sc.x, &sc.proj);

                // 2. Trainable f_norm + Shared SwiGLU (+ LoRA) + Frozen MoE Top-2
                let f_inv = rmsnorm_forward(&sc.x, &la.f_norm.w, &mut sc.z);
                eng.gemv(lw.sh_up_q, lw.sh_up_s, None, &sc.z, &mut sc.sh_u, 2 * h_sh, d);
                la.sh_up_lora.add_forward(&sc.z, &mut sc.sh_u);
                for j in 0..h_sh {
                    sc.sh_mid[j] = silu(sc.sh_u[j]) * sc.sh_u[h_sh + j];
                }
                if record_acts {
                    let lc = &mut fw.layers[i];
                    lc.x_post_mixer.extend_from_slice(&sc.x);
                    lc.f_inv_rms.push(f_inv);
                    lc.z_f.extend_from_slice(&sc.z);
                    lc.sh_u.extend_from_slice(&sc.sh_u);
                    lc.sh_mid.extend_from_slice(&sc.sh_mid);
                }
                eng.gemv(lw.sh_dn_q, lw.sh_dn_s, None, &sc.sh_mid, &mut sc.sh_out, d, h_sh);
                la.sh_dn_lora.add_forward(&sc.sh_mid, &mut sc.sh_out);
                if mcfg.num_experts == 0 {
                    add_into(&mut sc.x, &sc.sh_out);
                    continue;
                }

                eng.backend.gemv_f32(lw.router_w, None, &sc.z, &mut sc.r_log, mcfg.num_experts, d);
                let (e0, p0, e1, p1) = top2_route(&sc.r_log, lw.exp_bias);
                for (e, u, m, o) in [(e0, &mut sc.ex_u0, &mut sc.ex_m0, &mut sc.ex_o0), (e1, &mut sc.ex_u1, &mut sc.ex_m1, &mut sc.ex_o1)] {
                    let ((uq, us), (dq, ds)) = eng.expert(lw, e);
                    eng.gemv(uq, us, None, &sc.z, u, 2 * h_ex, d);
                    for j in 0..h_ex {
                        m[j] = silu(u[j]) * u[h_ex + j];
                    }
                    eng.gemv(dq, ds, None, m, o, d, h_ex);
                }
                for j in 0..d {
                    sc.x[j] += sc.sh_out[j] + p0 * sc.ex_o0[j] + p1 * sc.ex_o1[j];
                }
            }

            // Final RMSNorm + LM Head (+ LoRA)
            let inv_f = rmsnorm_forward(&sc.x, &self.norm_w.w, &mut sc.z);
            eng.gemv(eng.head_q, eng.head_s, None, &sc.z, &mut sc.logits, mcfg.vocab_size, d);
            self.head_lora.add_forward(&sc.z, &mut sc.logits);
            fw.logits.push(sc.logits.clone());
            if record_acts {
                fw.x_final.push(sc.x.clone());
                fw.final_inv_rms.push(inv_f);
                fw.h_final.push(sc.z.clone());
            }
        }
        Ok(fw)
    }

    /// Evaluates mean cross-entropy loss on `(input_ids, target_ids)` without updating weights.
    pub fn eval_loss(&self, input_ids: &[usize], target_ids: &[usize]) -> Result<f32, String> {
        if input_ids.is_empty() || input_ids.len() != target_ids.len() {
            return Err("input_ids and target_ids must have equal non-zero length".into());
        }
        let fw = self.forward_sequence(input_ids, false)?;
        let mut d_logits = vec![0.0f32; self.engine.cart.header.config.vocab_size];
        let loss_sum: f32 = fw.logits.iter().zip(target_ids).map(|(l, &t)| cross_entropy_backward(l, t, 0.0, &mut d_logits)).sum();
        Ok(loss_sum / (input_ids.len() as f32))
    }

    /// Runs one full multi-threaded SIMD forward + exact backward + AdamW step over a batch
    /// of `(input_ids, target_ids)` sequences (gradient accumulation with constant low RAM).
    pub fn train_step_batch(&mut self, sequences: &[(&[usize], &[usize])]) -> Result<TrainStepStats, String> {
        if sequences.is_empty() {
            return Err("sequences batch must not be empty".into());
        }
        let t0 = Instant::now();
        let mcfg = &self.engine.cart.header.config;
        let (d, h_sh, vocab) = (mcfg.d_model, mcfg.h_shared, mcfg.vocab_size);
        let n_threads = self.engine.backend.threads().max(1);
        let total_tokens: usize = sequences.iter().map(|(x, _)| x.len()).sum();
        if total_tokens == 0 {
            return Err("total tokens must be > 0".into());
        }
        let inv_total = 1.0f32 / (total_tokens as f32);

        self.zero_grad();
        let mut loss_sum = 0.0f32;

        for &(input_ids, target_ids) in sequences {
            if input_ids.is_empty() || input_ids.len() != target_ids.len() {
                return Err("input_ids and target_ids must have equal non-zero length".into());
            }
            let t_len = input_ids.len();
            let fw = self.forward_sequence(input_ids, true)?;
            let mut d_x_seq: Vec<Vec<f32>> = vec![vec![0.0f32; d]; t_len];

            // 1. Multi-threaded token-parallel Softmax CE + LM Head (+ LoRA) + Final RMSNorm backward
            let workers = n_threads.min(t_len);
            let chunk = (t_len + workers - 1) / workers;
            let (qmode, head_q, head_s) = (self.engine.qmode, self.engine.head_q, self.engine.head_s);
            let (head_lora, norm_w, fw_ref) = (&self.head_lora, &self.norm_w.w, &fw);

            let head_results: Vec<(f32, Vec<f32>, Vec<f32>, Vec<f32>)> = std::thread::scope(|s| {
                let handles: Vec<_> = d_x_seq
                    .chunks_mut(chunk)
                    .enumerate()
                    .map(|(w_idx, dx_chunk)| {
                        s.spawn(move || {
                            let t_start = w_idx * chunk;
                            let mut l_sum = 0.0f32;
                            let mut ga = vec![0.0f32; head_lora.ga.len()];
                            let mut gb = vec![0.0f32; head_lora.gb.len()];
                            let mut nw = vec![0.0f32; d];
                            let mut d_logits = vec![0.0f32; vocab];
                            let mut d_h = vec![0.0f32; d];
                            for (local_t, dx_t) in dx_chunk.iter_mut().enumerate() {
                                let t = t_start + local_t;
                                l_sum += cross_entropy_backward(&fw_ref.logits[t], target_ids[t], inv_total, &mut d_logits);
                                d_h.fill(0.0);
                                gemv_quant_transpose_add(qmode, head_q, head_s, &d_logits, &mut d_h, vocab, d);
                                head_lora.backward_into(&fw_ref.h_final[t], &d_logits, &mut ga, &mut gb, Some(&mut d_h));
                                rmsnorm_backward(&fw_ref.x_final[t], norm_w, fw_ref.final_inv_rms[t], &d_h, &mut nw, dx_t);
                            }
                            (l_sum, ga, gb, nw)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (l_sum, ga, gb, nw) in head_results {
                loss_sum += l_sum;
                axpy_f32_fast(&mut self.head_lora.ga, &ga, 1.0);
                axpy_f32_fast(&mut self.head_lora.gb, &gb, 1.0);
                axpy_f32_fast(&mut self.norm_w.g, &nw, 1.0);
            }

            // 2. Multi-threaded token-parallel Layer-by-layer backward (N-1 .. 0)
            for i in (0..mcfg.n_layers).rev() {
                let lw = &self.engine.layers[i];
                let cache = &fw.layers[i];
                let out_in = cache.out_in_dim;
                let la = &self.layers[i];

                let layer_results: Vec<[Vec<f32>; 7]> = std::thread::scope(|s| {
                    let handles: Vec<_> = d_x_seq
                        .chunks_mut(chunk)
                        .enumerate()
                        .map(|(w_idx, dx_chunk)| {
                            s.spawn(move || {
                                let t_start = w_idx * chunk;
                                let mut dn_ga = vec![0.0f32; la.sh_dn_lora.ga.len()];
                                let mut dn_gb = vec![0.0f32; la.sh_dn_lora.gb.len()];
                                let mut up_ga = vec![0.0f32; la.sh_up_lora.ga.len()];
                                let mut up_gb = vec![0.0f32; la.sh_up_lora.gb.len()];
                                let mut fn_g = vec![0.0f32; d];
                                let mut out_ga = vec![0.0f32; la.out_lora.ga.len()];
                                let mut out_gb = vec![0.0f32; la.out_lora.gb.len()];
                                let mut d_sh_mid = vec![0.0f32; h_sh];
                                let mut d_sh_u = vec![0.0f32; 2 * h_sh];
                                let mut d_z_f = vec![0.0f32; d];
                                for (local_t, dx_t) in dx_chunk.iter_mut().enumerate() {
                                    let t = t_start + local_t;
                                    let sh_mid_t = &cache.sh_mid[t * h_sh..(t + 1) * h_sh];
                                    // sh_dn backward
                                    d_sh_mid.fill(0.0);
                                    gemv_quant_transpose_add(qmode, lw.sh_dn_q, lw.sh_dn_s, dx_t, &mut d_sh_mid, d, h_sh);
                                    la.sh_dn_lora.backward_into(sh_mid_t, dx_t, &mut dn_ga, &mut dn_gb, Some(&mut d_sh_mid));
                                    // SwiGLU backward
                                    swiglu_backward(&cache.sh_u[t * 2 * h_sh..(t + 1) * 2 * h_sh], &d_sh_mid, &mut d_sh_u);
                                    // sh_up backward
                                    d_z_f.fill(0.0);
                                    gemv_quant_transpose_add(qmode, lw.sh_up_q, lw.sh_up_s, &d_sh_u, &mut d_z_f, 2 * h_sh, d);
                                    la.sh_up_lora.backward_into(&cache.z_f[t * d..(t + 1) * d], &d_sh_u, &mut up_ga, &mut up_gb, Some(&mut d_z_f));
                                    // f_norm backward -> accumulates directly into residual dx_t
                                    rmsnorm_backward(&cache.x_post_mixer[t * d..(t + 1) * d], &la.f_norm.w, cache.f_inv_rms[t], &d_z_f, &mut fn_g, dx_t);
                                    // Mixer output projection LoRA backward
                                    la.out_lora.backward_into(&cache.mixer_y[t * out_in..(t + 1) * out_in], dx_t, &mut out_ga, &mut out_gb, None);
                                }
                                [dn_ga, dn_gb, up_ga, up_gb, fn_g, out_ga, out_gb]
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });

                let l = &mut self.layers[i];
                for [dn_ga, dn_gb, up_ga, up_gb, fn_g, out_ga, out_gb] in layer_results {
                    axpy_f32_fast(&mut l.sh_dn_lora.ga, &dn_ga, 1.0);
                    axpy_f32_fast(&mut l.sh_dn_lora.gb, &dn_gb, 1.0);
                    axpy_f32_fast(&mut l.sh_up_lora.ga, &up_ga, 1.0);
                    axpy_f32_fast(&mut l.sh_up_lora.gb, &up_gb, 1.0);
                    axpy_f32_fast(&mut l.f_norm.g, &fn_g, 1.0);
                    axpy_f32_fast(&mut l.out_lora.ga, &out_ga, 1.0);
                    axpy_f32_fast(&mut l.out_lora.gb, &out_gb, 1.0);
                }
            }
        }

        // 3. Global gradient norm clipping + Cosine LR + AdamW step
        self.step += 1;
        let mut gnorm_sq = self.norm_w.grad_norm_sq() + self.head_lora.grad_norm_sq();
        for l in &self.layers {
            gnorm_sq += l.out_lora.grad_norm_sq() + l.f_norm.grad_norm_sq() + l.sh_up_lora.grad_norm_sq() + l.sh_dn_lora.grad_norm_sq();
        }
        let grad_norm = gnorm_sq.sqrt() as f32;
        let clip_scale = if self.cfg.grad_clip > 0.0 && grad_norm > self.cfg.grad_clip { self.cfg.grad_clip / (grad_norm + 1e-8) } else { 1.0 };

        let lr = self.current_lr(self.step);
        let bc1 = 1.0f32 - 0.9f32.powi(self.step as i32);
        let bc2 = 1.0f32 - 0.999f32.powi(self.step as i32);
        let wd = self.cfg.weight_decay;
        self.norm_w.adamw_step(lr, clip_scale, bc1, bc2);
        self.head_lora.adamw_step(lr, wd, clip_scale, bc1, bc2);
        for l in &mut self.layers {
            l.out_lora.adamw_step(lr, wd, clip_scale, bc1, bc2);
            l.f_norm.adamw_step(lr, clip_scale, bc1, bc2);
            l.sh_up_lora.adamw_step(lr, wd, clip_scale, bc1, bc2);
            l.sh_dn_lora.adamw_step(lr, wd, clip_scale, bc1, bc2);
        }

        let mean_loss = loss_sum * inv_total;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tok_s = if step_ms > 0.001 { (total_tokens as f64) / (step_ms / 1000.0) } else { 0.0 };
        Ok(TrainStepStats { step: self.step, loss: mean_loss, ppl: mean_loss.min(20.0).exp(), lr, grad_norm, tokens: total_tokens, step_ms, tok_s })
    }

    /// Runs one full forward + exact backward + AdamW optimization step on a single token sequence.
    pub fn train_step(&mut self, input_ids: &[usize], target_ids: &[usize]) -> Result<TrainStepStats, String> {
        self.train_step_batch(&[(input_ids, target_ids)])
    }

    /// Merges all trained LoRA adapters and updated RMSNorm weights back into the base cartridge's
    /// quantization format (INT8 or Q4_0) and writes a standalone DWC1 v2 cartridge file.
    pub fn save_merged_dwc<P: AsRef<Path>>(&self, out_path: P, new_abi: Option<&str>) -> Result<(), String> {
        let cart = self.engine.cart;
        let mcfg = &cart.header.config;
        let qmode = cart.header.quant_mode;
        let (d, h_sh) = (mcfg.d_model, mcfg.h_shared);
        let mut overrides: HashMap<String, Vec<u8>> = HashMap::new();
        // Dequantize, merge the adapter, requantize and store `<name>.q` / `<name>.s`.
        let mut merge = |name: String, q: &[u8], s: &[f32], rows: usize, cols: usize, lora: &LoraMatrix| {
            let mut w = dequant_matrix(q, s, rows, cols, qmode);
            lora.merge_into(&mut w);
            let (mq, ms) = quantize_matrix(&w, rows, cols, qmode);
            overrides.insert(format!("{name}.q"), mq);
            overrides.insert(format!("{name}.s"), ms);
        };

        merge("head".into(), self.engine.head_q, self.engine.head_s, mcfg.vocab_size, d, &self.head_lora);
        for i in 0..mcfg.n_layers {
            let (lw, la) = (&self.engine.layers[i], &self.layers[i]);
            merge(format!("L{i}.sh_up"), lw.sh_up_q, lw.sh_up_s, 2 * h_sh, d, &la.sh_up_lora);
            merge(format!("L{i}.sh_dn"), lw.sh_dn_q, lw.sh_dn_s, d, h_sh, &la.sh_dn_lora);
            let (out_q, out_s) = match &lw.mixer {
                MixerWeights::RgLru { out_q, out_s, .. } | MixerWeights::DeltaNet { out_q, out_s, .. } | MixerWeights::LocalAttn { out_q, out_s, .. } | MixerWeights::GqaAttn { out_q, out_s, .. } => (*out_q, *out_s),
            };
            merge(format!("L{i}.out"), out_q, out_s, d, mixer_out_in(mcfg, mcfg.layer_types[i]), &la.out_lora);
        }
        overrides.insert("norm.w".into(), f32_to_le_bytes(&self.norm_w.w));
        for (i, la) in self.layers.iter().enumerate() {
            overrides.insert(format!("L{i}.f_norm"), f32_to_le_bytes(&la.f_norm.w));
        }
        cart.write_with_overrides(out_path, cart.header.step + (self.step as u64), new_abi, &overrides)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rmsnorm_backward_numerical() {
        let x = vec![0.4f32, -1.2, 0.8, 0.3, -0.5, 1.1];
        let w = vec![1.2f32, 0.7, 1.0, 0.9, 1.3, 0.8];
        let dz = vec![0.2f32, -0.4, 0.5, -0.1, 0.3, -0.6];
        let mut out = vec![0.0f32; x.len()];
        let inv = rmsnorm_forward(&x, &w, &mut out);
        let mut dw = vec![0.0f32; w.len()];
        let mut dx = vec![0.0f32; x.len()];
        rmsnorm_backward(&x, &w, inv, &dz, &mut dw, &mut dx);

        let eval_f64 = |xv: &[f64], wv: &[f64]| -> f64 {
            let ss: f64 = xv.iter().map(|v| v * v).sum();
            let inv_r = 1.0f64 / (ss / (xv.len() as f64) + 1e-6).sqrt();
            (0..xv.len()).map(|i| xv[i] * inv_r * wv[i] * (dz[i] as f64)).sum()
        };
        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let w64: Vec<f64> = w.iter().map(|&v| v as f64).collect();
        let eps = 1e-6f64;
        for i in 0..x.len() {
            let mut xp = x64.clone();
            let mut xm = x64.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = ((eval_f64(&xp, &w64) - eval_f64(&xm, &w64)) / (2.0 * eps)) as f32;
            assert!((dx[i] - num).abs() < 1e-5, "dx[{i}]: {} vs {num}", dx[i]);
        }
        for i in 0..w.len() {
            let mut wp = w64.clone();
            let mut wm = w64.clone();
            wp[i] += eps;
            wm[i] -= eps;
            let num = ((eval_f64(&x64, &wp) - eval_f64(&x64, &wm)) / (2.0 * eps)) as f32;
            assert!((dw[i] - num).abs() < 1e-5, "dw[{i}]: {} vs {num}", dw[i]);
        }
    }

    #[test]
    fn test_swiglu_backward_numerical() {
        let up = vec![0.5f32, -0.8, 1.3, -0.2, 0.9, -0.4, 0.7, 1.1];
        let d_mid = vec![0.3f32, -0.5, 0.2, 0.8];
        let mut d_up = vec![0.0f32; up.len()];
        swiglu_backward(&up, &d_mid, &mut d_up);

        let eval = |v: &[f32]| -> f32 {
            let h = v.len() / 2;
            (0..h).map(|j| silu(v[j]) * v[h + j] * d_mid[j]).sum()
        };
        let eps = 1e-4f32;
        for i in 0..up.len() {
            let mut vp = up.clone();
            let mut vm = up.clone();
            vp[i] += eps;
            vm[i] -= eps;
            let num = (eval(&vp) - eval(&vm)) / (2.0 * eps);
            assert!((d_up[i] - num).abs() < 1e-3, "d_up[{i}]: {} vs {num}", d_up[i]);
        }
    }

    #[test]
    fn test_lora_backward_numerical() {
        let mut rng = Rng::new(7);
        let mut lora = LoraMatrix::new(5, 4, 3, 6.0, &mut rng);
        for v in &mut lora.b {
            *v = rng.next_f32_signed() * 0.3;
        }
        let x = vec![0.2f32, -0.6, 0.9, 0.1, -0.4];
        let dy = vec![0.5f32, -0.3, 0.7, -0.2];
        let mut dx = vec![0.0f32; 5];
        lora.backward_accum(&x, &dy, Some(&mut dx));

        let eval = |l: &LoraMatrix, xv: &[f32]| -> f32 {
            let mut y = vec![0.0f32; 4];
            l.add_forward(xv, &mut y);
            y.iter().zip(&dy).map(|(a, b)| a * b).sum()
        };
        let eps = 1e-4f32;
        for i in 0..5 {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = (eval(&lora, &xp) - eval(&lora, &xm)) / (2.0 * eps);
            assert!((dx[i] - num).abs() < 1e-3, "dx[{i}]: {} vs {num}", dx[i]);
        }
        for i in 0..lora.a.len() {
            let orig = lora.a[i];
            lora.a[i] = orig + eps;
            let lp = eval(&lora, &x);
            lora.a[i] = orig - eps;
            let lm = eval(&lora, &x);
            lora.a[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!((lora.ga[i] - num).abs() < 1e-3, "ga[{i}]: {} vs {num}", lora.ga[i]);
        }
        for i in 0..lora.b.len() {
            let orig = lora.b[i];
            lora.b[i] = orig + eps;
            let lp = eval(&lora, &x);
            lora.b[i] = orig - eps;
            let lm = eval(&lora, &x);
            lora.b[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!((lora.gb[i] - num).abs() < 1e-3, "gb[{i}]: {} vs {num}", lora.gb[i]);
        }
    }

    #[test]
    fn test_cross_entropy_backward_numerical() {
        let logits = vec![1.2f32, -0.4, 2.1, 0.3, -1.1];
        let target = 2usize;
        let mut dl = vec![0.0f32; logits.len()];
        let _ = cross_entropy_backward(&logits, target, 1.0, &mut dl);

        let eval = |v: &[f32]| -> f32 {
            let mut tmp = vec![0.0f32; v.len()];
            cross_entropy_backward(v, target, 1.0, &mut tmp)
        };
        let eps = 1e-4f32;
        for i in 0..logits.len() {
            let mut vp = logits.clone();
            let mut vm = logits.clone();
            vp[i] += eps;
            vm[i] -= eps;
            let num = (eval(&vp) - eval(&vm)) / (2.0 * eps);
            assert!((dl[i] - num).abs() < 1e-3, "dl[{i}]: {} vs {num}", dl[i]);
        }
    }
}
