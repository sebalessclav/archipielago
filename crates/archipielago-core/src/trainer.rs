use crate::{
    sigmoid, silu, softplus, ArchipielagoEngine, LayerState, EngineState, MixerWeights, Scratch,
};
use archipielago_format::{dequant_matrix, f32_to_le_bytes, quantize_matrix};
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
        Self {
            rank: 16,
            alpha: 32.0,
            lr_max: 3.0e-4,
            lr_min: 1.0e-5,
            weight_decay: 0.01,
            grad_clip: 1.0,
            warmup_steps: 20,
            total_steps: 200,
            seed: 42,
        }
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
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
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
        let mut a = vec![0.0f32; rank * in_dim];
        for v in &mut a {
            *v = rng.next_f32_signed() * bound;
        }
        let b = vec![0.0f32; out_dim * rank];
        let a_len = a.len();
        let b_len = b.len();
        Self {
            in_dim,
            out_dim,
            rank,
            scale: alpha / (rank.max(1) as f32),
            a,
            b,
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
        let mut u = [0.0f32; 64];
        debug_assert!(r <= 64);
        for k in 0..r {
            let row = &self.a[k * self.in_dim..(k + 1) * self.in_dim];
            u[k] = dot_f32_fast(row, x) * self.scale;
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
    fn backward_into(
        &self,
        x: &[f32],
        dy: &[f32],
        ga: &mut [f32],
        gb: &mut [f32],
        dx: Option<&mut [f32]>,
    ) {
        let r = self.rank;
        let mut u = [0.0f32; 64];
        let mut du = [0.0f32; 64];
        // u = A @ x
        for k in 0..r {
            let arow = &self.a[k * self.in_dim..(k + 1) * self.in_dim];
            u[k] = dot_f32_fast(arow, x);
        }
        // dB += scale * outer(dy, u), du = scale * B^T @ dy
        for o in 0..self.out_dim {
            let dyo = dy[o];
            if dyo.abs() < 1e-12 {
                continue;
            }
            let s_dyo = dyo * self.scale;
            let brow = &self.b[o * r..(o + 1) * r];
            let gb_row = &mut gb[o * r..(o + 1) * r];
            for k in 0..r {
                gb_row[k] += s_dyo * u[k];
                du[k] += s_dyo * brow[k];
            }
        }
        // dA += outer(du, x)
        for k in 0..r {
            let duk = du[k];
            if duk.abs() < 1e-12 {
                continue;
            }
            let ga_row = &mut ga[k * self.in_dim..(k + 1) * self.in_dim];
            axpy_f32_fast(ga_row, x, duk);
        }
        // dx += A^T @ du
        if let Some(dx_buf) = dx {
            for k in 0..r {
                let duk = du[k];
                if duk.abs() < 1e-12 {
                    continue;
                }
                let arow = &self.a[k * self.in_dim..(k + 1) * self.in_dim];
                axpy_f32_fast(dx_buf, arow, duk);
            }
        }
    }

    #[cfg(test)]
    fn backward_accum(&mut self, x: &[f32], dy: &[f32], dx: Option<&mut [f32]>) {
        let mut ga = vec![0.0f32; self.ga.len()];
        let mut gb = vec![0.0f32; self.gb.len()];
        self.backward_into(x, dy, &mut ga, &mut gb, dx);
        for (dst, src) in self.ga.iter_mut().zip(&ga) {
            *dst += *src;
        }
        for (dst, src) in self.gb.iter_mut().zip(&gb) {
            *dst += *src;
        }
    }

    fn grad_norm_sq(&self) -> f64 {
        let mut s = 0.0f64;
        for &g in &self.ga {
            s += (g as f64) * (g as f64);
        }
        for &g in &self.gb {
            s += (g as f64) * (g as f64);
        }
        s
    }

    fn adamw_step(&mut self, lr: f32, wd: f32, clip_scale: f32, bc1: f32, bc2: f32) {
        adamw_update(
            &mut self.a,
            &self.ga,
            &mut self.ma,
            &mut self.va,
            lr,
            wd,
            clip_scale,
            bc1,
            bc2,
        );
        adamw_update(
            &mut self.b,
            &self.gb,
            &mut self.mb,
            &mut self.vb,
            lr,
            wd,
            clip_scale,
            bc1,
            bc2,
        );
    }

    /// Merges `scale * B @ A` into a row-major FP32 base matrix `[out_dim, in_dim]`.
    fn merge_into(&self, base_w: &mut [f32]) {
        let r = self.rank;
        for o in 0..self.out_dim {
            let brow = &self.b[o * r..(o + 1) * r];
            let wrow = &mut base_w[o * self.in_dim..(o + 1) * self.in_dim];
            for k in 0..r {
                let sb = self.scale * brow[k];
                if sb.abs() < 1e-12 {
                    continue;
                }
                let arow = &self.a[k * self.in_dim..(k + 1) * self.in_dim];
                axpy_f32_fast(wrow, arow, sb);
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
        Self {
            w: src.to_vec(),
            g: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn zero_grad(&mut self) {
        self.g.fill(0.0);
    }

    fn grad_norm_sq(&self) -> f64 {
        self.g.iter().map(|&x| (x as f64) * (x as f64)).sum()
    }

    fn adamw_step(&mut self, lr: f32, clip_scale: f32, bc1: f32, bc2: f32) {
        adamw_update(
            &mut self.w,
            &self.g,
            &mut self.m,
            &mut self.v,
            lr,
            0.0, // no weight decay on 1D norm weights
            clip_scale,
            bc1,
            bc2,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn adamw_update(
    p: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    wd: f32,
    clip_scale: f32,
    bc1: f32,
    bc2: f32,
) {
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPS: f32 = 1e-8;
    let wd_factor = 1.0 - lr * wd;
    for i in 0..p.len() {
        let gi = g[i] * clip_scale;
        m[i] = BETA1 * m[i] + (1.0 - BETA1) * gi;
        v[i] = BETA2 * v[i] + (1.0 - BETA2) * gi * gi;
        let m_hat = m[i] / bc1;
        let v_hat = v[i] / bc2;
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
fn rmsnorm_backward(
    x: &[f32],
    w: &[f32],
    inv_rms: f32,
    dz: &[f32],
    dw: &mut [f32],
    dx_out: &mut [f32],
) {
    let d = x.len() as f32;
    let mut dot = 0.0f32;
    for i in 0..x.len() {
        let dzw = dz[i] * w[i];
        dw[i] += dz[i] * x[i] * inv_rms;
        dot += dzw * x[i];
    }
    let coeff = dot * (inv_rms * inv_rms * inv_rms) / d;
    for i in 0..x.len() {
        dx_out[i] += dz[i] * w[i] * inv_rms - x[i] * coeff;
    }
}

/// Exact SwiGLU backward: `mid[j] = silu(g[j]) * u[j]`, where `up_out = [g, u]`.
fn swiglu_backward(up_out: &[f32], d_mid: &[f32], d_up_out: &mut [f32]) {
    let h = d_mid.len();
    for j in 0..h {
        let g = up_out[j];
        let u = up_out[h + j];
        let dm = d_mid[j];
        let sig = sigmoid(g);
        let silu_g = g * sig;
        let d_silu = sig * (1.0 + g * (1.0 - sig));
        d_up_out[j] = dm * u * d_silu;
        d_up_out[h + j] = dm * silu_g;
    }
}

/// Exact Cross-Entropy loss + softmax gradient for a single token.
/// Writes `d_logits = (softmax(logits) - one_hot(target)) * inv_scale`.
fn cross_entropy_backward(logits: &[f32], target: usize, inv_scale: f32, d_logits: &mut [f32]) -> f32 {
    let mut max_l = -1e30f32;
    for &v in logits {
        if v > max_l {
            max_l = v;
        }
    }
    let mut sum_e = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let e = (v - max_l).exp();
        d_logits[i] = e;
        sum_e += e;
    }
    let inv_sum = 1.0f32 / sum_e.max(1e-12);
    let loss = -(logits[target] - max_l) + sum_e.max(1e-12).ln();
    for (i, dl) in d_logits.iter_mut().enumerate() {
        let p = *dl * inv_sum;
        let g = if i == target { p - 1.0 } else { p };
        *dl = g * inv_scale;
    }
    loss
}

// ==================== AVX2+FMA SIMD TRAINING KERNELS ====================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], alpha: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    let dptr = dst.as_mut_ptr();
    let sptr = src.as_ptr();
    while i + 8 <= n {
        let vd = _mm256_loadu_ps(dptr.add(i));
        let vs = _mm256_loadu_ps(sptr.add(i));
        _mm256_storeu_ps(dptr.add(i), _mm256_fmadd_ps(va, vs, vd));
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
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                axpy_f32_avx2(dst, src, alpha);
            }
            return;
        }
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
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 8 <= n {
        let va = _mm256_loadu_ps(ap.add(i));
        let vb = _mm256_loadu_ps(bp.add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        total += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    total
}

#[inline(always)]
fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_int8_transpose_add_avx2(
    q_bytes: &[u8],
    s: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let dptr = dx.as_mut_ptr();
    let qptr = q_bytes.as_ptr();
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
            let q8 = _mm_loadl_epi64(row_ptr.add(c) as *const __m128i);
            let q32 = _mm256_cvtepi8_epi32(q8);
            let qf = _mm256_cvtepi32_ps(q32);
            let vd = _mm256_loadu_ps(dptr.add(c));
            _mm256_storeu_ps(dptr.add(c), _mm256_fmadd_ps(vc, qf, vd));
            c += 8;
        }
        while c < cols {
            *dptr.add(c) += coeff * (*row_ptr.add(c) as i8 as f32);
            c += 1;
        }
    }
}

/// Transposed quantized matrix-vector multiply: `dx += W^T @ dy` for `[rows, cols]` row-major `W`.
fn gemv_quant_transpose_add(
    qmode: QuantMode,
    q_bytes: &[u8],
    s: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    rows: usize,
    cols: usize,
) {
    match qmode {
        QuantMode::Int8 => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    unsafe {
                        gemv_int8_transpose_add_avx2(q_bytes, s, dy, dx, rows, cols);
                    }
                    return;
                }
            }
            for r in 0..rows {
                let dyr = dy[r];
                if dyr.abs() < 1e-7 {
                    continue;
                }
                let coeff = dyr * s[r];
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
                let dyr = dy[r];
                if dyr.abs() < 1e-7 {
                    continue;
                }
                let row_q = &q_bytes[r * q_stride..(r + 1) * q_stride];
                let row_s = &s[r * nb..(r + 1) * nb];
                for b in 0..nb {
                    let coeff = dyr * row_s[b];
                    let qb = &row_q[b * 16..(b + 1) * 16];
                    let dst = &mut dx[b * 32..(b + 1) * 32];
                    for j in 0..16 {
                        let byte = qb[j];
                        dst[j] += coeff * (((byte & 0x0F) as i32 - 8) as f32);
                        dst[16 + j] += coeff * ((((byte >> 4) & 0x0F) as i32 - 8) as f32);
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
        let d = mcfg.d_model;
        let h_sh = mcfg.h_shared;
        let inner = mcfg.delta_heads * mcfg.delta_head_dim;
        let mut rng = Rng::new(cfg.seed);

        let mut layers = Vec::with_capacity(mcfg.n_layers);
        for i in 0..mcfg.n_layers {
            let out_in_dim = match mcfg.layer_types[i] {
                0 => mcfg.rglru_m,
                1 => inner,
                2 | 3 => d,
                other => return Err(format!("Unknown layer type {other}")),
            };
            layers.push(LayerAdapters {
                out_lora: LoraMatrix::new(out_in_dim, d, cfg.rank, cfg.alpha, &mut rng),
                f_norm: NormParam::from_slice(engine.layers[i].f_norm),
                sh_up_lora: LoraMatrix::new(d, 2 * h_sh, cfg.rank, cfg.alpha, &mut rng),
                sh_dn_lora: LoraMatrix::new(h_sh, d, cfg.rank, cfg.alpha, &mut rng),
            });
        }

        let norm_w = NormParam::from_slice(engine.norm_w);
        let head_lora = LoraMatrix::new(d, mcfg.vocab_size, cfg.rank, cfg.alpha, &mut rng);

        Ok(Self {
            engine,
            cfg,
            layers,
            norm_w,
            head_lora,
            step: 0,
        })
    }

    pub fn trainable_params(&self) -> usize {
        let mut total = self.norm_w.w.len() + self.head_lora.param_count();
        for l in &self.layers {
            total += l.out_lora.param_count()
                + l.f_norm.w.len()
                + l.sh_up_lora.param_count()
                + l.sh_dn_lora.param_count();
        }
        total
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
            self.cfg.lr_min
                + 0.5 * (self.cfg.lr_max - self.cfg.lr_min) * (1.0 + (std::f32::consts::PI * prog).cos())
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
    #[allow(clippy::type_complexity)]
    fn forward_sequence(
        &self,
        input_ids: &[usize],
        record_acts: bool,
    ) -> Result<
        (
            Vec<Vec<f32>>,      // logits[t]
            Vec<Vec<f32>>,      // h_final[t]
            Vec<Vec<f32>>,      // x_final[t]
            Vec<f32>,           // final_inv_rms[t]
            Vec<LayerActCache>, // per-layer cached activations
        ),
        String,
    > {
        let mcfg = &self.engine.cart.header.config;
        let t_len = input_ids.len();
        let d = mcfg.d_model;
        let h_sh = mcfg.h_shared;
        let h_ex = mcfg.h_expert;
        let inner = mcfg.delta_heads * mcfg.delta_head_dim;

        let mut state = EngineState::new(mcfg);
        let mut sc = Scratch::new(mcfg);

        let mut logits_all = Vec::with_capacity(t_len);
        let mut h_final_all = Vec::with_capacity(if record_acts { t_len } else { 0 });
        let mut x_final_all = Vec::with_capacity(if record_acts { t_len } else { 0 });
        let mut final_inv_rms = Vec::with_capacity(if record_acts { t_len } else { 0 });

        let mut layer_caches: Vec<LayerActCache> = if record_acts {
            (0..mcfg.n_layers)
                .map(|i| {
                    let out_in = match mcfg.layer_types[i] {
                        0 => mcfg.rglru_m,
                        1 => inner,
                        _ => d,
                    };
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
                .collect()
        } else {
            Vec::new()
        };

        for &tok_id in input_ids {
            let row_s = self.engine.emb_s[tok_id];
            let row_q = unsafe {
                std::slice::from_raw_parts(self.engine.emb_q.as_ptr().add(tok_id * d) as *const i8, d)
            };
            for j in 0..d {
                sc.x[j] = (row_q[j] as f32) * row_s;
            }

            for i in 0..mcfg.n_layers {
                let lw = &self.engine.layers[i];
                let la = &self.layers[i];
                self.engine.backend.rmsnorm(&sc.x, lw.m_norm, &mut sc.z);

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
                        let m = mcfg.rglru_m;
                        let r = mcfg.rglru_r;
                        self.engine.backend.gemv_quant(
                            self.engine.qmode,
                            in_q,
                            in_s,
                            None,
                            &sc.z,
                            &mut sc.vg,
                            2 * m,
                            d,
                        );
                        for j in 0..m {
                            let cw = &conv_w[j * 4..(j + 1) * 4];
                            let cs = &mut c[j * 3..(j + 1) * 3];
                            let u = sc.vg[j];
                            let val = cs[0] * cw[0]
                                + cs[1] * cw[1]
                                + cs[2] * cw[2]
                                + u * cw[3]
                                + conv_b[j];
                            sc.vc[j] = silu(val);
                            cs[0] = cs[1];
                            cs[1] = cs[2];
                            cs[2] = u;
                        }
                        self.engine.backend.gemv_quant(
                            self.engine.qmode,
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
                        self.engine.backend.gemv_quant(
                            self.engine.qmode,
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
                        if record_acts {
                            layer_caches[i].mixer_y.extend_from_slice(&sc.y_rg[..m]);
                        }
                        self.engine.backend.gemv_quant(
                            self.engine.qmode,
                            out_q,
                            out_s,
                            None,
                            &sc.y_rg,
                            &mut sc.proj,
                            d,
                            m,
                        );
                        la.out_lora.add_forward(&sc.y_rg[..m], &mut sc.proj);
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
                        let h_cnt = mcfg.delta_heads;
                        let hd = mcfg.delta_head_dim;
                        self.engine.backend.gemv_quant(
                            self.engine.qmode,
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
                        self.engine.backend.gemv_f32(
                            alpha_w,
                            Some(alpha_b),
                            &sc.z,
                            &mut sc.alpha,
                            h_cnt,
                            d,
                        );
                        self.engine.backend.gemv_f32(
                            beta_w,
                            Some(beta_b),
                            &sc.z,
                            &mut sc.beta,
                            h_cnt,
                            d,
                        );
                        self.engine.backend.gemv_quant(
                            self.engine.qmode,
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
                            self.engine.backend.deltanet_step(
                                &mut s[sh_base..sh_base + hd * hd],
                                &qh[..hd],
                                &kh[..hd],
                                &vh[..hd],
                                at,
                                bt,
                                hd,
                                &mut yh[..hd],
                            );
                            self.engine.backend.rmsnorm(
                                &yh[..hd],
                                out_norm_w,
                                &mut sc.y_in[h * hd..(h + 1) * hd],
                            );
                            for j in 0..hd {
                                sc.y_in[h * hd + j] *= silu(sc.gate[h * hd + j]);
                            }
                        }
                        if record_acts {
                            layer_caches[i].mixer_y.extend_from_slice(&sc.y_in[..inner]);
                        }
                        self.engine.backend.gemv_quant(
                            self.engine.qmode,
                            out_q,
                            out_s,
                            None,
                            &sc.y_in[..inner],
                            &mut sc.proj,
                            d,
                            inner,
                        );
                        la.out_lora.add_forward(&sc.y_in[..inner], &mut sc.proj);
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
                        let h_cnt = mcfg.attn_heads;
                        let hd = d / h_cnt;
                        let half = hd / 2;
                        let w_win = *w;
                        let is_rel_rope = mcfg.pos_mode == 0;
                        self.engine.backend.gemv_quant(
                            self.engine.qmode,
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
                            self.engine
                                .backend
                                .rmsnorm(&sc.qkv[h * hd..(h + 1) * hd], qn_w, &mut qh[..hd]);
                            self.engine.backend.rmsnorm(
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
                                    let ct = &self.engine.cos_tab[dist * half..(dist + 1) * half];
                                    let st = &self.engine.sin_tab[dist * half..(dist + 1) * half];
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
                                    self.engine.backend.dot_f32(&qh[..hd], kt)
                                };
                                let s_val = dot * inv_sqrt_d;
                                sc.scores[t] = s_val;
                                if s_val > max_s {
                                    max_s = s_val;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for t in 0..cur_len {
                                let e = (sc.scores[t] - max_s).exp();
                                sc.scores[t] = e;
                                sum_e += e;
                            }
                            let inv_e = 1.0f32 / (sum_e + 1e-9);
                            let yh = &mut sc.y_in[h * hd..(h + 1) * hd];
                            yh.fill(0.0);
                            for t in 0..cur_len {
                                let mut slot = oldest + t;
                                if slot >= w_win {
                                    slot -= w_win;
                                }
                                let w_att = sc.scores[t] * inv_e;
                                let vt = &v_cache[vc_base + slot * hd..vc_base + (slot + 1) * hd];
                                self.engine.backend.axpy_f32(yh, vt, w_att);
                            }
                        }
                        if record_acts {
                            layer_caches[i].mixer_y.extend_from_slice(&sc.y_in[..d]);
                        }
                        self.engine.backend.gemv_quant(
                            self.engine.qmode,
                            out_q,
                            out_s,
                            None,
                            &sc.y_in[..d],
                            &mut sc.proj,
                            d,
                            d,
                        );
                        la.out_lora.add_forward(&sc.y_in[..d], &mut sc.proj);
                        for j in 0..d {
                            sc.x[j] += sc.proj[j];
                        }
                    }
                    _ => return Err(format!("LayerState / MixerWeights mismatch at L{i}")),
                }

                // 2. Trainable f_norm + Shared SwiGLU (+ LoRA) + Frozen MoE Top-2
                let f_inv = rmsnorm_forward(&sc.x, &la.f_norm.w, &mut sc.z);
                if record_acts {
                    layer_caches[i].x_post_mixer.extend_from_slice(&sc.x);
                    layer_caches[i].f_inv_rms.push(f_inv);
                    layer_caches[i].z_f.extend_from_slice(&sc.z);
                }

                self.engine.backend.gemv_f32(
                    lw.router_w,
                    None,
                    &sc.z,
                    &mut sc.r_log,
                    mcfg.num_experts,
                    d,
                );
                let (mut e0, mut e1) = (0usize, 1usize);
                let (mut s0, mut s1) = (-1e30f32, -1e30f32);
                for e in 0..mcfg.num_experts {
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

                // Shared SwiGLU + LoRA
                self.engine.backend.gemv_quant(
                    self.engine.qmode,
                    lw.sh_up_q,
                    lw.sh_up_s,
                    None,
                    &sc.z,
                    &mut sc.sh_u,
                    2 * h_sh,
                    d,
                );
                la.sh_up_lora.add_forward(&sc.z, &mut sc.sh_u);
                for j in 0..h_sh {
                    sc.sh_mid[j] = silu(sc.sh_u[j]) * sc.sh_u[h_sh + j];
                }
                if record_acts {
                    layer_caches[i].sh_u.extend_from_slice(&sc.sh_u);
                    layer_caches[i].sh_mid.extend_from_slice(&sc.sh_mid);
                }
                self.engine.backend.gemv_quant(
                    self.engine.qmode,
                    lw.sh_dn_q,
                    lw.sh_dn_s,
                    None,
                    &sc.sh_mid,
                    &mut sc.sh_out,
                    d,
                    h_sh,
                );
                la.sh_dn_lora.add_forward(&sc.sh_mid, &mut sc.sh_out);

                // Routed Top-2 Experts
                self.engine.backend.gemv_quant(
                    self.engine.qmode,
                    &lw.w_up_q[e0 * self.engine.up_q_stride..(e0 + 1) * self.engine.up_q_stride],
                    &lw.w_up_s[e0 * self.engine.up_s_stride..(e0 + 1) * self.engine.up_s_stride],
                    None,
                    &sc.z,
                    &mut sc.ex_u0,
                    2 * h_ex,
                    d,
                );
                for j in 0..h_ex {
                    sc.ex_m0[j] = silu(sc.ex_u0[j]) * sc.ex_u0[h_ex + j];
                }
                self.engine.backend.gemv_quant(
                    self.engine.qmode,
                    &lw.w_dn_q[e0 * self.engine.dn_q_stride..(e0 + 1) * self.engine.dn_q_stride],
                    &lw.w_dn_s[e0 * self.engine.dn_s_stride..(e0 + 1) * self.engine.dn_s_stride],
                    None,
                    &sc.ex_m0,
                    &mut sc.ex_o0,
                    d,
                    h_ex,
                );

                self.engine.backend.gemv_quant(
                    self.engine.qmode,
                    &lw.w_up_q[e1 * self.engine.up_q_stride..(e1 + 1) * self.engine.up_q_stride],
                    &lw.w_up_s[e1 * self.engine.up_s_stride..(e1 + 1) * self.engine.up_s_stride],
                    None,
                    &sc.z,
                    &mut sc.ex_u1,
                    2 * h_ex,
                    d,
                );
                for j in 0..h_ex {
                    sc.ex_m1[j] = silu(sc.ex_u1[j]) * sc.ex_u1[h_ex + j];
                }
                self.engine.backend.gemv_quant(
                    self.engine.qmode,
                    &lw.w_dn_q[e1 * self.engine.dn_q_stride..(e1 + 1) * self.engine.dn_q_stride],
                    &lw.w_dn_s[e1 * self.engine.dn_s_stride..(e1 + 1) * self.engine.dn_s_stride],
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

            // Final RMSNorm + LM Head (+ LoRA)
            let inv_f = rmsnorm_forward(&sc.x, &self.norm_w.w, &mut sc.z);
            self.engine.backend.gemv_quant(
                self.engine.qmode,
                self.engine.head_q,
                self.engine.head_s,
                None,
                &sc.z,
                &mut sc.logits,
                mcfg.vocab_size,
                d,
            );
            self.head_lora.add_forward(&sc.z, &mut sc.logits);

            logits_all.push(sc.logits.clone());
            if record_acts {
                x_final_all.push(sc.x.clone());
                final_inv_rms.push(inv_f);
                h_final_all.push(sc.z.clone());
            }
        }

        Ok((
            logits_all,
            h_final_all,
            x_final_all,
            final_inv_rms,
            layer_caches,
        ))
    }

    /// Evaluates mean cross-entropy loss on `(input_ids, target_ids)` without updating weights.
    pub fn eval_loss(&self, input_ids: &[usize], target_ids: &[usize]) -> Result<f32, String> {
        if input_ids.is_empty() || input_ids.len() != target_ids.len() {
            return Err("input_ids and target_ids must have equal non-zero length".into());
        }
        let (logits_all, _, _, _, _) = self.forward_sequence(input_ids, false)?;
        let mut d_logits = vec![0.0f32; self.engine.cart.header.config.vocab_size];
        let mut loss_sum = 0.0f32;
        for (t, logits) in logits_all.iter().enumerate() {
            loss_sum += cross_entropy_backward(logits, target_ids[t], 0.0, &mut d_logits);
        }
        Ok(loss_sum / (input_ids.len() as f32))
    }

    /// Runs one full multi-threaded SIMD forward + exact backward + AdamW step over a batch
    /// of `(input_ids, target_ids)` sequences (gradient accumulation with constant low RAM).
    pub fn train_step_batch(
        &mut self,
        sequences: &[(&[usize], &[usize])],
    ) -> Result<TrainStepStats, String> {
        if sequences.is_empty() {
            return Err("sequences batch must not be empty".into());
        }
        let t0 = Instant::now();
        let mcfg = &self.engine.cart.header.config;
        let d = mcfg.d_model;
        let h_sh = mcfg.h_shared;
        let vocab = mcfg.vocab_size;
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
            let (logits_all, h_final_all, x_final_all, final_inv_rms, layer_caches) =
                self.forward_sequence(input_ids, true)?;

            let mut d_x_seq: Vec<Vec<f32>> = vec![vec![0.0f32; d]; t_len];

            // 1. Multi-threaded token-parallel Softmax CE + LM Head (+ LoRA) + Final RMSNorm backward
            let workers = n_threads.min(t_len);
            let chunk = (t_len + workers - 1) / workers;
            let qmode = self.engine.qmode;
            let head_q = self.engine.head_q;
            let head_s = self.engine.head_s;
            let head_lora_ref = &self.head_lora;
            let norm_w_ref = &self.norm_w.w;
            let ga_len = head_lora_ref.ga.len();
            let gb_len = head_lora_ref.gb.len();

            let head_results: Vec<(f32, Vec<f32>, Vec<f32>, Vec<f32>)> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for (w_idx, dx_chunk) in d_x_seq.chunks_mut(chunk).enumerate() {
                    let t_start = w_idx * chunk;
                    let t_end = (t_start + dx_chunk.len()).min(t_len);
                    let logits_s = &logits_all[t_start..t_end];
                    let targets_s = &target_ids[t_start..t_end];
                    let hf_s = &h_final_all[t_start..t_end];
                    let xf_s = &x_final_all[t_start..t_end];
                    let inv_s = &final_inv_rms[t_start..t_end];
                    handles.push(s.spawn(move || {
                        let mut l_sum = 0.0f32;
                        let mut ga_loc = vec![0.0f32; ga_len];
                        let mut gb_loc = vec![0.0f32; gb_len];
                        let mut nw_loc = vec![0.0f32; d];
                        let mut d_logits = vec![0.0f32; vocab];
                        let mut d_h = vec![0.0f32; d];
                        for local_t in 0..dx_chunk.len() {
                            l_sum += cross_entropy_backward(
                                &logits_s[local_t],
                                targets_s[local_t],
                                inv_total,
                                &mut d_logits,
                            );
                            d_h.fill(0.0);
                            gemv_quant_transpose_add(
                                qmode,
                                head_q,
                                head_s,
                                &d_logits,
                                &mut d_h,
                                vocab,
                                d,
                            );
                            head_lora_ref.backward_into(
                                &hf_s[local_t],
                                &d_logits,
                                &mut ga_loc,
                                &mut gb_loc,
                                Some(&mut d_h),
                            );
                            rmsnorm_backward(
                                &xf_s[local_t],
                                norm_w_ref,
                                inv_s[local_t],
                                &d_h,
                                &mut nw_loc,
                                &mut dx_chunk[local_t],
                            );
                        }
                        (l_sum, ga_loc, gb_loc, nw_loc)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            for (l_sum, ga_loc, gb_loc, nw_loc) in head_results {
                loss_sum += l_sum;
                axpy_f32_fast(&mut self.head_lora.ga, &ga_loc, 1.0);
                axpy_f32_fast(&mut self.head_lora.gb, &gb_loc, 1.0);
                axpy_f32_fast(&mut self.norm_w.g, &nw_loc, 1.0);
            }

            // 2. Multi-threaded token-parallel Layer-by-layer backward (N-1 .. 0)
            for i in (0..mcfg.n_layers).rev() {
                let lw = &self.engine.layers[i];
                let cache = &layer_caches[i];
                let out_in = cache.out_in_dim;
                let la_ref = &self.layers[i];

                let layer_results: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> =
                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(workers);
                        for (w_idx, dx_chunk) in d_x_seq.chunks_mut(chunk).enumerate() {
                            let t_start = w_idx * chunk;
                            handles.push(s.spawn(move || {
                                let mut dn_ga = vec![0.0f32; la_ref.sh_dn_lora.ga.len()];
                                let mut dn_gb = vec![0.0f32; la_ref.sh_dn_lora.gb.len()];
                                let mut up_ga = vec![0.0f32; la_ref.sh_up_lora.ga.len()];
                                let mut up_gb = vec![0.0f32; la_ref.sh_up_lora.gb.len()];
                                let mut fn_g = vec![0.0f32; d];
                                let mut out_ga = vec![0.0f32; la_ref.out_lora.ga.len()];
                                let mut out_gb = vec![0.0f32; la_ref.out_lora.gb.len()];

                                let mut d_sh_mid = vec![0.0f32; h_sh];
                                let mut d_sh_u = vec![0.0f32; 2 * h_sh];
                                let mut d_z_f = vec![0.0f32; d];

                                for (local_t, dx_t) in dx_chunk.iter_mut().enumerate() {
                                    let t = t_start + local_t;
                                    let sh_mid_t = &cache.sh_mid[t * h_sh..(t + 1) * h_sh];
                                    let sh_u_t = &cache.sh_u[t * 2 * h_sh..(t + 1) * 2 * h_sh];
                                    let z_f_t = &cache.z_f[t * d..(t + 1) * d];
                                    let x_pm_t = &cache.x_post_mixer[t * d..(t + 1) * d];

                                    // sh_dn backward
                                    d_sh_mid.fill(0.0);
                                    gemv_quant_transpose_add(
                                        qmode,
                                        lw.sh_dn_q,
                                        lw.sh_dn_s,
                                        dx_t,
                                        &mut d_sh_mid,
                                        d,
                                        h_sh,
                                    );
                                    la_ref.sh_dn_lora.backward_into(
                                        sh_mid_t,
                                        dx_t,
                                        &mut dn_ga,
                                        &mut dn_gb,
                                        Some(&mut d_sh_mid),
                                    );

                                    // SwiGLU backward
                                    swiglu_backward(sh_u_t, &d_sh_mid, &mut d_sh_u);

                                    // sh_up backward
                                    d_z_f.fill(0.0);
                                    gemv_quant_transpose_add(
                                        qmode,
                                        lw.sh_up_q,
                                        lw.sh_up_s,
                                        &d_sh_u,
                                        &mut d_z_f,
                                        2 * h_sh,
                                        d,
                                    );
                                    la_ref.sh_up_lora.backward_into(
                                        z_f_t,
                                        &d_sh_u,
                                        &mut up_ga,
                                        &mut up_gb,
                                        Some(&mut d_z_f),
                                    );

                                    // f_norm backward -> accumulates directly into residual dx_t
                                    rmsnorm_backward(
                                        x_pm_t,
                                        &la_ref.f_norm.w,
                                        cache.f_inv_rms[t],
                                        &d_z_f,
                                        &mut fn_g,
                                        dx_t,
                                    );

                                    // Mixer output projection LoRA backward
                                    let my_t = &cache.mixer_y[t * out_in..(t + 1) * out_in];
                                    la_ref.out_lora.backward_into(
                                        my_t,
                                        dx_t,
                                        &mut out_ga,
                                        &mut out_gb,
                                        None,
                                    );
                                }
                                (dn_ga, dn_gb, up_ga, up_gb, fn_g, out_ga, out_gb)
                            }));
                        }
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });

                let la_mut = &mut self.layers[i];
                for (dn_ga, dn_gb, up_ga, up_gb, fn_g, out_ga, out_gb) in layer_results {
                    axpy_f32_fast(&mut la_mut.sh_dn_lora.ga, &dn_ga, 1.0);
                    axpy_f32_fast(&mut la_mut.sh_dn_lora.gb, &dn_gb, 1.0);
                    axpy_f32_fast(&mut la_mut.sh_up_lora.ga, &up_ga, 1.0);
                    axpy_f32_fast(&mut la_mut.sh_up_lora.gb, &up_gb, 1.0);
                    axpy_f32_fast(&mut la_mut.f_norm.g, &fn_g, 1.0);
                    axpy_f32_fast(&mut la_mut.out_lora.ga, &out_ga, 1.0);
                    axpy_f32_fast(&mut la_mut.out_lora.gb, &out_gb, 1.0);
                }
            }
        }

        // 3. Global gradient norm clipping + Cosine LR + AdamW step
        self.step += 1;
        let mut gnorm_sq = self.norm_w.grad_norm_sq() + self.head_lora.grad_norm_sq();
        for l in &self.layers {
            gnorm_sq += l.out_lora.grad_norm_sq()
                + l.f_norm.grad_norm_sq()
                + l.sh_up_lora.grad_norm_sq()
                + l.sh_dn_lora.grad_norm_sq();
        }
        let grad_norm = gnorm_sq.sqrt() as f32;
        let clip_scale = if self.cfg.grad_clip > 0.0 && grad_norm > self.cfg.grad_clip {
            self.cfg.grad_clip / (grad_norm + 1e-8)
        } else {
            1.0
        };

        let lr = self.current_lr(self.step);
        let bc1 = 1.0f32 - 0.9f32.powi(self.step as i32);
        let bc2 = 1.0f32 - 0.999f32.powi(self.step as i32);

        self.norm_w.adamw_step(lr, clip_scale, bc1, bc2);
        self.head_lora
            .adamw_step(lr, self.cfg.weight_decay, clip_scale, bc1, bc2);
        for l in &mut self.layers {
            l.out_lora
                .adamw_step(lr, self.cfg.weight_decay, clip_scale, bc1, bc2);
            l.f_norm.adamw_step(lr, clip_scale, bc1, bc2);
            l.sh_up_lora
                .adamw_step(lr, self.cfg.weight_decay, clip_scale, bc1, bc2);
            l.sh_dn_lora
                .adamw_step(lr, self.cfg.weight_decay, clip_scale, bc1, bc2);
        }

        let mean_loss = loss_sum * inv_total;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tok_s = if step_ms > 0.001 {
            (total_tokens as f64) / (step_ms / 1000.0)
        } else {
            0.0
        };

        Ok(TrainStepStats {
            step: self.step,
            loss: mean_loss,
            ppl: mean_loss.min(20.0).exp(),
            lr,
            grad_norm,
            tokens: total_tokens,
            step_ms,
            tok_s,
        })
    }

    /// Runs one full forward + exact backward + AdamW optimization step on a single token sequence.
    pub fn train_step(
        &mut self,
        input_ids: &[usize],
        target_ids: &[usize],
    ) -> Result<TrainStepStats, String> {
        self.train_step_batch(&[(input_ids, target_ids)])
    }

    /// Merges all trained LoRA adapters and updated RMSNorm weights back into the base cartridge's
    /// quantization format (INT8 or Q4_0) and writes a standalone DWC1 v2 cartridge file.
    pub fn save_merged_dwc<P: AsRef<Path>>(
        &self,
        out_path: P,
        new_abi: Option<&str>,
    ) -> Result<(), String> {
        let cart = self.engine.cart;
        let mcfg = &cart.header.config;
        let qmode = cart.header.quant_mode;
        let d = mcfg.d_model;
        let h_sh = mcfg.h_shared;
        let inner = mcfg.delta_heads * mcfg.delta_head_dim;

        let mut overrides: HashMap<String, Vec<u8>> = HashMap::new();

        // Final norm + LM Head
        overrides.insert("norm.w".into(), f32_to_le_bytes(&self.norm_w.w));
        let mut head_w = dequant_matrix(
            self.engine.head_q,
            self.engine.head_s,
            mcfg.vocab_size,
            d,
            qmode,
        );
        self.head_lora.merge_into(&mut head_w);
        let (hq, hs) = quantize_matrix(&head_w, mcfg.vocab_size, d, qmode);
        overrides.insert("head.q".into(), hq);
        overrides.insert("head.s".into(), hs);

        // Per-layer f_norm, sh_up, sh_dn, out
        for i in 0..mcfg.n_layers {
            let lw = &self.engine.layers[i];
            let la = &self.layers[i];

            overrides.insert(format!("L{i}.f_norm"), f32_to_le_bytes(&la.f_norm.w));

            let mut sh_up_w = dequant_matrix(lw.sh_up_q, lw.sh_up_s, 2 * h_sh, d, qmode);
            la.sh_up_lora.merge_into(&mut sh_up_w);
            let (uq, us) = quantize_matrix(&sh_up_w, 2 * h_sh, d, qmode);
            overrides.insert(format!("L{i}.sh_up.q"), uq);
            overrides.insert(format!("L{i}.sh_up.s"), us);

            let mut sh_dn_w = dequant_matrix(lw.sh_dn_q, lw.sh_dn_s, d, h_sh, qmode);
            la.sh_dn_lora.merge_into(&mut sh_dn_w);
            let (dq, ds) = quantize_matrix(&sh_dn_w, d, h_sh, qmode);
            overrides.insert(format!("L{i}.sh_dn.q"), dq);
            overrides.insert(format!("L{i}.sh_dn.s"), ds);

            let (out_q, out_s, out_in) = match &lw.mixer {
                MixerWeights::RgLru { out_q, out_s, .. } => (*out_q, *out_s, mcfg.rglru_m),
                MixerWeights::DeltaNet { out_q, out_s, .. } => (*out_q, *out_s, inner),
                MixerWeights::LocalAttn { out_q, out_s, .. }
                | MixerWeights::GqaAttn { out_q, out_s, .. } => (*out_q, *out_s, d),
            };
            let mut out_w = dequant_matrix(out_q, out_s, d, out_in, qmode);
            la.out_lora.merge_into(&mut out_w);
            let (oq, os) = quantize_matrix(&out_w, d, out_in, qmode);
            overrides.insert(format!("L{i}.out.q"), oq);
            overrides.insert(format!("L{i}.out.s"), os);
        }

        let new_step = cart.header.step + (self.step as u64);
        cart.write_with_overrides(out_path, new_step, new_abi, &overrides)
    }
}

struct LayerActCache {
    mixer_y: Vec<f32>,
    x_post_mixer: Vec<f32>,
    f_inv_rms: Vec<f32>,
    z_f: Vec<f32>,
    sh_u: Vec<f32>,
    sh_mid: Vec<f32>,
    out_in_dim: usize,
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
            (0..xv.len())
                .map(|i| xv[i] * inv_r * wv[i] * (dz[i] as f64))
                .sum()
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
