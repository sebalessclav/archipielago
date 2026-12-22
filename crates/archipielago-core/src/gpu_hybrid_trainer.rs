//! Full-parameter GPU trainer for hybrid cartridges: RG-LRU, Gated DeltaNet, sliding-window
//! attention (no positional encoding), shared SwiGLU FFN and top-2 MoE experts, in any order.
//!
//! The forward pass reproduces the CPU engine's math on f32 master weights (dequantized from the
//! cartridge); the backward pass is exact: backprop through time for both recurrences (DeltaNet
//! states are checkpointed every `DN_SEG` tokens and recomputed), flash-style recomputation for
//! attention, and gradients through the top-2 routing weights. AdamW with global-norm clipping.
//! `save_dwc` writes a standalone cartridge in the source quantization.
use archipielago_format::{quantize_matrix, DwcCartridge};
use archipielago_hal::cl::{as_bytes, ClKernel, ClMem, ClRuntime, KernelArg, CL_MEM_READ_WRITE};
use std::collections::HashMap;
use std::path::Path;

const SRC: &str = include_str!("kernels/train_hybrid.cl");
/// DeltaNet state checkpoint interval (tokens).
const DN_SEG: usize = 16;
/// Output tiles (128x128) from which a GEMM uses the large-tile kernels.
const BIG_TILE_MIN_GROUPS: usize = 20;
/// Large-tile GEMMs with fewer output tiles than this (and K >= 1024) also split K.
const BIG_SPLIT_TILES: usize = 80;
/// GEMMs with fewer 64x64 output tiles than this (and K >= 512) use split-K ...
const SPLITK_MAX_TILES: usize = 80;
/// ... over at most this many K slices.
const SPLITK_MAX_SLICES: usize = 16;
/// Largest `|BF16 - FP32| / sqrt(K)` the tensor-core self-test accepts (BF16 rounding gives ~3e-3).
const TC_MAX_ERR: f64 = 0.02;

macro_rules! kernels {
    ($($f:ident),* $(,)?) => {
        struct Kernels { $($f: ClKernel),* }
        impl Kernels {
            fn load(rt: &mut ClRuntime) -> Result<Self, String> {
                Ok(Self { $($f: rt.kernel(stringify!($f))?),* })
            }
            fn name(&self, k: ClKernel) -> &'static str {
                $(if k == self.$f { return stringify!($f); })*
                "?"
            }
        }
    };
}

kernels!(
    gemm_nt, gemm_nn, gemm_tn, gemm_nt_big, gemm_nn_big, gemm_tn_big, gemm_nt_tc, gemm_nn_tc, gemm_tn_tc, gemm_tn_splitk, gemm_nn_splitk, splitk_reduce, zero_buf, add2, bias_add, bias_silu, silu_bwd, col_sum, emb_fwd, emb_bwd,
    rmsnorm_fwd, rmsnorm_bwd_dx, rmsnorm_bwd_dw, headnorm_fwd, headnorm_bwd, headnorm_dw, swiglu_fwd, swiglu_bwd,
    conv4_fwd, conv4_bwd, rglru_fwd, rglru_bwd, dn_prep_fwd, dn_prep_bwd, dn_scan_fwd, dn_scan_bwd,
    gnorm_fwd, gnorm_bwd, gnorm_dw, la_fwd, la_bwd_pre, la_bwd_dq, la_bwd_dkv,
    router_top2, router_fixed, row_gather, moe_combine, moe_bwd_out, router_bwd, moe_gather_bwd, cross_entropy, sumsq, adamw,
);

/// How a trained tensor goes back into the cartridge.
#[derive(Clone, Copy)]
enum Save {
    F32,
    /// Quantized matrix; `int8` forces INT8 (the embedding is INT8 in every cartridge).
    Quant { rows: usize, cols: usize, int8: bool },
}

struct Param {
    name: String,
    w: ClMem,
    g: ClMem,
    m: ClMem,
    v: ClMem,
    len: usize,
    wd: f32,
    save: Save,
    trainable: bool,
}

struct RgAct {
    p_in: usize, conv_w: usize, conv_b: usize, dt1: usize, dt1_b: usize, dt2: usize, dt2_b: usize, log_rate: usize, out: usize,
    vg: ClMem, cpre: ClMem, vc: ClMem, d1pre: ClMem, d1: ClMem, dt2v: ClMem, hs: ClMem, y: ClMem,
}

struct DnAct {
    qkv: usize, conv_w: usize, conv_b: usize, alpha_w: usize, alpha_b: usize, beta_w: usize, beta_b: usize, gate: usize, out_norm_w: usize, out: usize,
    qkvb: ClMem, gateb: ClMem, kpre: ClMem, kc: ClMem, apre: ClMem, bpre: ClMem, at: ClMem, bt: ClMem,
    qn: ClMem, kn: ClMem, iq: ClMem, ik: ClMem, yr: ClMem, o: ClMem, ro: ClMem, ckpt: ClMem,
}

struct LaAct {
    qkv: usize, qn_w: usize, kn_w: usize, out: usize, window: usize,
    qkvb: ClMem, qh: ClMem, kh: ClMem, rq: ClMem, rk: ClMem, o: ClMem, lse: ClMem,
}

enum Mix {
    Rg(RgAct),
    Dn(DnAct),
    La(LaAct),
}

struct Moe {
    router: usize, w_up: usize, w_dn: usize,
    bias: ClMem, rlog: ClMem, eidx: ClMem, prob: ClMem, perm: ClMem, pos: ClMem,
    xg: ClMem, ug: ClMem, mg: ClMem, yg: ClMem,
}

struct Layer {
    m_norm: usize, f_norm: usize, sh_up: usize, sh_dn: usize,
    mix: Mix,
    moe: Option<Moe>,
    x_mid: ClMem, z1: ClMem, r1: ClMem, z2: ClMem, r2: ClMem, su: ClMem, sm: ClMem,
}

/// Gradient scratch shared by all layers (sized for the largest one).
struct Scratch {
    dx: ClMem, dz: ClMem, proj: ClMem, dmix: ClMem, da: ClMem, db: ClMem, dc: ClMem, dd: ClMem,
    e1: ClMem, e2: ClMem, e3: ClMem, s1: ClMem, s2: ClMem, s3: ClMem, s4: ClMem,
    dsu: ClMem, dsm: ClMem, dyg: ClMem, dmg: ClMem, dug: ClMem, dxg: ClMem, gprob: ClMem, drlog: ClMem,
    dn_scr: ClMem, partial: ClMem, splitk: ClMem,
}

/// VRAM-resident full-parameter trainer for RG-LRU / DeltaNet / sliding-window / MoE cartridges.
pub struct GpuHybridTrainer<'a> {
    pub cart: &'a DwcCartridge,
    pub device_name: String,
    pub batch_size: usize,
    pub seq_len: usize,
    /// Global gradient-norm clip threshold (default 1.0).
    pub max_grad_norm: f32,
    /// L2 norm of the last step's gradient, before clipping.
    pub last_grad_norm: f32,
    /// Reuse the previous forward pass's expert choices (the routing weights still follow the
    /// router logits), so finite-difference checks never cross a top-2 boundary.
    #[doc(hidden)]
    pub freeze_routing: bool,
    /// Step of the auxiliary-loss-free MoE load balancing (DeepSeek-V3 style): after every
    /// `train_step` each expert's routing bias moves by this much towards an even load, clamped to
    /// ±2. 0 (the default) leaves the biases as loaded. Saved cartridges carry the updated biases.
    pub expert_balance: f32,
    /// Host copy of every MoE layer's routing bias (empty for dense layers).
    exp_bias: Vec<Vec<f32>>,
    /// Large GEMMs run on the tensor cores (BF16 operands, FP32 sums); see tensor_cores.
    tc: bool,
    /// Relative RoPE tables for sliding-window attention (`pos_mode == 0`).
    cos_tab: ClMem,
    sin_tab: ClMem,
    is_rel: bool,
    /// When set (`ARCHIPIELAGO_PROFILE=1`), every launch is synchronized and timed per kernel.
    profile: Option<std::cell::RefCell<HashMap<&'static str, (f64, usize)>>>,
    rt: ClRuntime,
    k: Kernels,
    params: Vec<Param>,
    by_name: HashMap<String, usize>,
    emb: usize,
    head: usize,
    norm_w: usize,
    layers: Vec<Layer>,
    moe_offs: Vec<Vec<usize>>,
    xs: Vec<ClMem>,
    zf: ClMem,
    rf: ClMem,
    logits: ClMem,
    losses: ClMem,
    toks_in: ClMem,
    toks_tgt: ClMem,
    s: Scratch,
    step: usize,
}

/// Dequantizes `{name}.q` / `{name}.s` (the embedding is INT8 in every cartridge).
fn dequant(cart: &DwcCartridge, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    let q = cart.tensor_u8(&format!("{name}.q"))?;
    let s = cart.tensor_f32(&format!("{name}.s"))?;
    let mode = if name == "emb" { 0 } else { cart.header.quant_mode };
    let (nq, ns) = if mode == 0 { (rows * cols, rows) } else { (rows * cols / 2, rows * cols / 32) };
    if q.len() < nq || s.len() < ns || (mode == 1 && cols % 32 != 0) {
        return Err(format!("{name}: tensor shape does not match [{rows}, {cols}]"));
    }
    Ok(archipielago_format::dequant_matrix(q, s, rows, cols, mode))
}

impl<'a> GpuHybridTrainer<'a> {
    /// RG-LRU / DeltaNet / sliding-window layers (any mix), dense or top-2 MoE FFN. Sliding-window
    /// attention needs `pos_mode == 1` (no positional encoding); GQA layers use `GpuResidentTrainer`.
    pub fn supports(cart: &DwcCartridge) -> bool {
        Self::check(cart).is_ok()
    }

    fn check(cart: &DwcCartridge) -> Result<(), String> {
        let c = &cart.header.config;
        if c.layer_types.is_empty() || c.layer_types.iter().any(|&t| t > 2) {
            return Err("layer types must be RG-LRU (0), DeltaNet (1) or sliding-window attention (2)".into());
        }
        if cart.header.quant_mode > 1 {
            return Err("quant_mode must be INT8 or Q4_0".into());
        }
        if c.layer_types.contains(&2) && (c.pos_mode > 1 || c.d_model % c.attn_heads.max(1) != 0 || !matches!(c.d_model / c.attn_heads.max(1), 16 | 32 | 48 | 64)) {
            return Err("sliding-window attention needs pos_mode 0 or 1 and head_dim 16, 32, 48 or 64".into());
        }
        if c.layer_types.iter().zip(&c.local_windows).any(|(&t, &w)| t == 2 && !(1..=512).contains(&w)) {
            return Err("sliding windows must be 1..=512".into());
        }
        if c.layer_types.contains(&1) && !(2..=64).contains(&c.delta_head_dim) {
            return Err("DeltaNet head_dim must be 2..=64".into());
        }
        if c.num_experts == 1 || c.num_experts > 256 {
            return Err("MoE needs 2..=256 experts".into());
        }
        Ok(())
    }

    /// Approximate device memory (bytes) of `new(cart, _, batch_size, seq_len)`: weights with their
    /// gradients and Adam moments, plus the activations kept for the backward pass.
    pub fn vram_estimate(cart: &DwcCartridge, batch_size: usize, seq_len: usize) -> usize {
        let c = &cart.header.config;
        let (b, t) = (batch_size.max(1), seq_len.max(1));
        let n = b * t;
        let (d, m, r) = (c.d_model, c.rglru_m, c.rglru_r);
        let (dh, inner) = (c.delta_heads, c.delta_heads * c.delta_head_dim);
        let ah = c.attn_heads.max(1);
        let (h_sh, h_ex, ne) = (c.h_shared, c.h_expert, c.num_experts);
        let mut params = 2 * c.vocab_size * d + d;
        let mut per_tok = 2 * d + c.vocab_size + 4 + 3 * d + 2 * h_sh + h_sh; // xs, logits, scratch, shared FFN
        let mut fixed = SPLITK_MAX_SLICES * SPLITK_MAX_TILES * 64 * 64;
        for &ty in &c.layer_types {
            params += 2 * d + 3 * h_sh * d;
            per_tok += 4 * d + 3 * h_sh + 2;
            per_tok += match ty {
                0 => {
                    params += 2 * m * d + 5 * m + 2 * r * m + r + d * m;
                    8 * m + 2 * r
                }
                1 => {
                    params += 5 * inner * d + 5 * inner + 2 * dh * (d + 1) + c.delta_head_dim;
                    fixed += b * dh * t.div_ceil(DN_SEG) * c.delta_head_dim * c.delta_head_dim;
                    9 * inner + 8 * dh
                }
                _ => {
                    params += 4 * d * d + 2 * d / ah;
                    6 * d + 3 * ah
                }
            };
            if ne > 0 {
                params += ne * (d + 3 * h_ex * d);
                per_tok += ne + 4 + 2 * (2 * d + 3 * h_ex);
            }
        }
        if ne > 0 {
            per_tok += 2 * (2 * d + 3 * h_ex) + ne;
        }
        if c.layer_types.contains(&1) {
            fixed += b * dh * DN_SEG * c.delta_head_dim * c.delta_head_dim;
        }
        4 * (4 * params + n * per_tok + fixed)
    }

    pub fn new(cart: &'a DwcCartridge, device_index: usize, batch_size: usize, seq_len: usize) -> Result<Self, String> {
        Self::with_options(cart, device_index, batch_size, seq_len, false)
    }

    /// `precise` compiles the kernels without `-cl-fast-relaxed-math` (for gradient checks).
    pub fn with_options(cart: &'a DwcCartridge, device_index: usize, batch_size: usize, seq_len: usize, precise: bool) -> Result<Self, String> {
        Self::check(cart)?;
        let c = cart.header.config.clone();
        let (b, t) = (batch_size.max(1), seq_len.max(1));
        let n = b * t;
        let (d, v, l) = (c.d_model, c.vocab_size, c.n_layers);
        let (m, r) = (c.rglru_m, c.rglru_r);
        let (dh, dhd) = (c.delta_heads, c.delta_head_dim);
        let inner = dh * dhd;
        let ah = c.attn_heads.max(1);
        let (h_sh, h_ex, ne) = (c.h_shared, c.h_expert, c.num_experts);
        let has = |ty: u8| c.layer_types.contains(&ty);

        let la_hd = if has(2) { d / ah } else { 64 };
        let opts = format!("-DDN_HD={} -DLA_HD={la_hd}{}", if dhd > 0 { dhd } else { 64 }, if precise { "" } else { " -cl-fast-relaxed-math" });
        let mut rt = ClRuntime::new(device_index, SRC, &opts)?;
        let k = Kernels::load(&mut rt)?;
        let device_name = rt.info.name.clone();
        let f4 = |x: usize| x * 4;

        let mut params: Vec<Param> = Vec::new();
        let dummy = rt.zeros(4)?;
        let freeze_large = std::env::var("ARCHIPIELAGO_FREEZE_EXPERTS").map_or(false, |v| v == "1")
            || Self::vram_estimate(cart, b, t) > (rt.info.vram_mib as usize * (1 << 20)) * 85 / 100;
        let is_frozen = |name: &str| -> bool {
            if !freeze_large {
                return false;
            }
            name == "emb" || name == "head" || name.ends_with(".w_up") || name.ends_with(".w_dn")
        };
        let mut add = |rt: &mut ClRuntime, name: String, data: Vec<f32>, wd: f32, save: Save| -> Result<usize, String> {
            let len = data.len();
            let trainable = !is_frozen(&name);
            let w = rt.zeros(f4(len))?;
            rt.write(w, true, &data);
            let (g, m, v) = if trainable {
                (rt.zeros(f4(len))?, rt.zeros(f4(len))?, rt.zeros(f4(len))?)
            } else {
                (dummy, dummy, dummy)
            };
            let p = Param { w, g, m, v, name, len, wd, save, trainable };
            params.push(p);
            Ok(params.len() - 1)
        };
        let wd = 0.01f32;
        let quant = |rt: &mut ClRuntime, add: &mut dyn FnMut(&mut ClRuntime, String, Vec<f32>, f32, Save) -> Result<usize, String>, name: String, rows: usize, cols: usize| {
            let data = dequant(cart, &name, rows, cols)?;
            add(rt, name.clone(), data, wd, Save::Quant { rows, cols, int8: name == "emb" })
        };
        let vecf = |rt: &mut ClRuntime, add: &mut dyn FnMut(&mut ClRuntime, String, Vec<f32>, f32, Save) -> Result<usize, String>, name: String| {
            let data = cart.tensor_f32(&name)?.to_vec();
            add(rt, name, data, 0.0, Save::F32)
        };

        let emb = quant(&mut rt, &mut add, "emb".into(), v, d)?;
        let norm_w = vecf(&mut rt, &mut add, "norm.w".into())?;
        let head = quant(&mut rt, &mut add, "head".into(), v, d)?;

        let mut layers = Vec::with_capacity(l);
        for i in 0..l {
            let nm = |s: &str| format!("L{i}.{s}");
            let m_norm = vecf(&mut rt, &mut add, nm("m_norm"))?;
            let f_norm = vecf(&mut rt, &mut add, nm("f_norm"))?;
            let sh_up = quant(&mut rt, &mut add, nm("sh_up"), 2 * h_sh, d)?;
            let sh_dn = quant(&mut rt, &mut add, nm("sh_dn"), d, h_sh)?;
            let mix = match c.layer_types[i] {
                0 => Mix::Rg(RgAct {
                    p_in: quant(&mut rt, &mut add, nm("in"), 2 * m, d)?,
                    conv_w: vecf(&mut rt, &mut add, nm("conv_w"))?,
                    conv_b: vecf(&mut rt, &mut add, nm("conv_b"))?,
                    dt1: quant(&mut rt, &mut add, nm("dt1"), r, m)?,
                    dt1_b: vecf(&mut rt, &mut add, nm("dt1_b"))?,
                    dt2: quant(&mut rt, &mut add, nm("dt2"), m, r)?,
                    dt2_b: vecf(&mut rt, &mut add, nm("dt2_b"))?,
                    log_rate: vecf(&mut rt, &mut add, nm("log_rate"))?,
                    out: quant(&mut rt, &mut add, nm("out"), d, m)?,
                    vg: rt.zeros(f4(n * 2 * m))?, cpre: rt.zeros(f4(n * m))?, vc: rt.zeros(f4(n * m))?,
                    d1pre: rt.zeros(f4(n * r))?, d1: rt.zeros(f4(n * r))?, dt2v: rt.zeros(f4(n * m))?,
                    hs: rt.zeros(f4(n * m))?, y: rt.zeros(f4(n * m))?,
                }),
                1 => Mix::Dn(DnAct {
                    qkv: quant(&mut rt, &mut add, nm("qkv"), 3 * inner, d)?,
                    conv_w: vecf(&mut rt, &mut add, nm("conv_w"))?,
                    conv_b: vecf(&mut rt, &mut add, nm("conv_b"))?,
                    alpha_w: vecf(&mut rt, &mut add, nm("alpha_w"))?,
                    alpha_b: vecf(&mut rt, &mut add, nm("alpha_b"))?,
                    beta_w: vecf(&mut rt, &mut add, nm("beta_w"))?,
                    beta_b: vecf(&mut rt, &mut add, nm("beta_b"))?,
                    gate: quant(&mut rt, &mut add, nm("gate"), inner, d)?,
                    out_norm_w: vecf(&mut rt, &mut add, nm("out_norm_w"))?,
                    out: quant(&mut rt, &mut add, nm("out"), d, inner)?,
                    qkvb: rt.zeros(f4(n * 3 * inner))?, gateb: rt.zeros(f4(n * inner))?,
                    kpre: rt.zeros(f4(n * inner))?, kc: rt.zeros(f4(n * inner))?,
                    apre: rt.zeros(f4(n * dh))?, bpre: rt.zeros(f4(n * dh))?, at: rt.zeros(f4(n * dh))?, bt: rt.zeros(f4(n * dh))?,
                    qn: rt.zeros(f4(n * inner))?, kn: rt.zeros(f4(n * inner))?, iq: rt.zeros(f4(n * dh))?, ik: rt.zeros(f4(n * dh))?,
                    yr: rt.zeros(f4(n * inner))?, o: rt.zeros(f4(n * inner))?, ro: rt.zeros(f4(n * dh))?,
                    ckpt: rt.zeros(f4(b * dh * t.div_ceil(DN_SEG) * dhd * dhd))?,
                }),
                _ => Mix::La(LaAct {
                    qkv: quant(&mut rt, &mut add, nm("qkv"), 3 * d, d)?,
                    qn_w: vecf(&mut rt, &mut add, nm("qn_w"))?,
                    kn_w: vecf(&mut rt, &mut add, nm("kn_w"))?,
                    out: quant(&mut rt, &mut add, nm("out"), d, d)?,
                    window: c.local_windows[i],
                    qkvb: rt.zeros(f4(n * 3 * d))?, qh: rt.zeros(f4(n * d))?, kh: rt.zeros(f4(n * d))?,
                    rq: rt.zeros(f4(n * ah))?, rk: rt.zeros(f4(n * ah))?, o: rt.zeros(f4(n * d))?, lse: rt.zeros(f4(n * ah))?,
                }),
            };
            let moe = if ne > 0 {
                Some(Moe {
                    router: vecf(&mut rt, &mut add, nm("router_w"))?,
                    w_up: quant(&mut rt, &mut add, nm("w_up"), ne * 2 * h_ex, d)?,
                    w_dn: quant(&mut rt, &mut add, nm("w_dn"), ne * d, h_ex)?,
                    bias: rt.upload_f32(cart.tensor_f32(&nm("exp_bias"))?)?,
                    rlog: rt.zeros(f4(n * ne))?, eidx: rt.zeros(f4(2 * n))?, prob: rt.zeros(f4(2 * n))?,
                    perm: rt.zeros(f4(2 * n))?, pos: rt.zeros(f4(2 * n))?,
                    xg: rt.zeros(f4(2 * n * d))?, ug: rt.zeros(f4(2 * n * 2 * h_ex))?,
                    mg: rt.zeros(f4(2 * n * h_ex))?, yg: rt.zeros(f4(2 * n * d))?,
                })
            } else {
                None
            };
            layers.push(Layer {
                m_norm, f_norm, sh_up, sh_dn, mix, moe,
                x_mid: rt.zeros(f4(n * d))?, z1: rt.zeros(f4(n * d))?, r1: rt.zeros(f4(n))?,
                z2: rt.zeros(f4(n * d))?, r2: rt.zeros(f4(n))?, su: rt.zeros(f4(n * 2 * h_sh))?, sm: rt.zeros(f4(n * h_sh))?,
            });
        }

        let wide = [d, if has(0) { m } else { 0 }, if has(1) { inner } else { 0 }].into_iter().max().unwrap();
        let proj_in = [3 * d, if has(0) { 2 * m } else { 0 }, if has(1) { 3 * inner } else { 0 }].into_iter().max().unwrap();
        let heads = ah.max(dh);
        let s = Scratch {
            dx: rt.zeros(f4(n * d))?, dz: rt.zeros(f4(n * d))?, proj: rt.zeros(f4(n * d))?,
            dmix: rt.zeros(f4(n * wide))?, da: rt.zeros(f4(n * proj_in))?, db: rt.zeros(f4(n * wide))?,
            dc: rt.zeros(f4(n * wide))?, dd: rt.zeros(f4(n * r.max(1)))?,
            e1: rt.zeros(f4(n * wide))?, e2: rt.zeros(f4(n * wide))?, e3: rt.zeros(f4(n * wide))?,
            s1: rt.zeros(f4(n * heads))?, s2: rt.zeros(f4(n * heads))?, s3: rt.zeros(f4(n * heads))?, s4: rt.zeros(f4(n * heads))?,
            dsu: rt.zeros(f4(n * 2 * h_sh))?, dsm: rt.zeros(f4(n * h_sh))?,
            dyg: rt.zeros(f4(2 * n * d * (ne > 0) as usize))?, dmg: rt.zeros(f4(2 * n * h_ex * (ne > 0) as usize))?,
            dug: rt.zeros(f4(4 * n * h_ex * (ne > 0) as usize))?, dxg: rt.zeros(f4(2 * n * d * (ne > 0) as usize))?,
            gprob: rt.zeros(f4(2 * n))?, drlog: rt.zeros(f4(n * ne.max(1)))?,
            dn_scr: rt.zeros(f4(if has(1) { b * dh * DN_SEG * dhd * dhd } else { 1 }))?,
            partial: rt.zeros(f4(params.len() * 256))?,
            splitk: rt.zeros(f4(SPLITK_MAX_SLICES * SPLITK_MAX_TILES * 64 * 64))?,
        };
        let xs = (0..=l).map(|_| rt.zeros(f4(n * d))).collect::<Result<Vec<_>, _>>()?;
        let by_name = params.iter().enumerate().map(|(i, p)| (p.name.clone(), i)).collect();
        let nv = rt.info.vendor.contains("NVIDIA");
        let is_rel = c.pos_mode == 0;
        let max_w = c.local_windows.iter().copied().max().unwrap_or(1).max(t);
        let half_la = (la_hd / 2).max(1);
        let mut cos_v = vec![0.0f32; max_w * half_la];
        let mut sin_v = vec![0.0f32; max_w * half_la];
        for dist in 0..max_w {
            for j in 0..half_la {
                let ang = (dist as f32) * 10_000.0f32.powf(-(2.0 * j as f32) / (la_hd as f32));
                cos_v[dist * half_la + j] = ang.cos();
                sin_v[dist * half_la + j] = ang.sin();
            }
        }
        let cos_tab = rt.upload_f32(&cos_v)?;
        let sin_tab = rt.upload_f32(&sin_v)?;
        let mut tr = Self {
            cart, device_name, batch_size: b, seq_len: t, max_grad_norm: 1.0, last_grad_norm: 0.0, freeze_routing: false,
            expert_balance: 0.0,
            tc: false,
            cos_tab, sin_tab, is_rel,
            exp_bias: (0..l).map(|i| if ne > 0 { cart.tensor_f32(&format!("L{i}.exp_bias")).map(|s| s.to_vec()) } else { Ok(Vec::new()) }).collect::<Result<_, _>>()?,
            profile: std::env::var("ARCHIPIELAGO_PROFILE").ok().filter(|v| v == "1").map(|_| Default::default()),
            zf: rt.zeros(f4(n * d))?, rf: rt.zeros(f4(n))?, logits: rt.zeros(f4(n * v))?, losses: rt.zeros(f4(n))?,
            toks_in: rt.zeros(f4(n))?, toks_tgt: rt.zeros(f4(n))?,
            rt, k, params, by_name, emb, head, norm_w, layers, moe_offs: vec![Vec::new(); l], xs, s, step: 0,
        };
        // Tensor cores on NVIDIA unless asked for exact FP32 (gradient checks, ARCHIPIELAGO_TRAIN_FP32=1),
        // after a start-up check of the BF16 kernels against the FP32 ones.
        if nv && !precise && std::env::var("ARCHIPIELAGO_TRAIN_FP32").map_or(true, |v| v != "1") {
            tr.tc = tr.tc_selftest().is_ok_and(|e| e < TC_MAX_ERR);
        }
        Ok(tr)
    }

    /// Whether the large GEMMs run on the tensor cores: BF16 operands (rounded to nearest even) with
    /// FP32 sums, FP32 master weights and optimizer. NVIDIA only, after a start-up check;
    /// `ARCHIPIELAGO_TRAIN_FP32=1` keeps every GEMM in FP32.
    pub fn tensor_cores(&self) -> bool {
        self.tc
    }

    /// Worst error of the BF16 tensor-core GEMMs against the FP32 large-tile kernels (`|diff| / sqrt(K)`,
    /// operands in [-1, 1]) over every layout, with offsets, accumulation and a ragged edge.
    fn tc_selftest(&mut self) -> Result<f64, String> {
        let mut seed = 0x0bad_5eed_1234_5678u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
                })
                .collect()
        };
        let mut worst = 0.0f64;
        for &(m, n, kk) in &[(256usize, 384usize, 512usize), (300, 130, 1000), (130, 260, 72)] {
            let kinds = [(self.k.gemm_nt_big, self.k.gemm_nt_tc, kk, kk), (self.k.gemm_nn_big, self.k.gemm_nn_tc, kk, n), (self.k.gemm_tn_big, self.k.gemm_tn_tc, m, n)];
            for (fp, tc, lda, ldb) in kinds {
                for (ao, bo, co, add) in [(0usize, 0usize, 0usize, 0i32), (3, 1, 2, 1)] {
                    let (a, b, c0) = (rnd(ao + m * kk), rnd(bo + n * kk), rnd(co + m * n));
                    let mut bufs = Vec::new();
                    for v in [&a, &b, &c0, &c0] {
                        // Untracked, so they can be released right after the check.
                        bufs.push(self.rt.raw_buffer(CL_MEM_READ_WRITE, v.len() * 4, Some(as_bytes(v)))?);
                    }
                    let (va, vb) = (((ao | lda) % 4 == 0) as i32, ((bo | ldb) % 4 == 0) as i32);
                    let (mi, ni, ki, aoi, boi, coi) = (m as i32, n as i32, kk as i32, ao as i32, bo as i32, co as i32);
                    let g = [n.div_ceil(128) * 16, m.div_ceil(128) * 16, 1];
                    let mut out = [vec![0.0f32; co + m * n], vec![0.0f32; co + m * n]];
                    for (s, kern) in [fp, tc].into_iter().enumerate() {
                        let cb = bufs[2 + s];
                        let args: [&dyn KernelArg; 14] = [&bufs[0], &bufs[1], &cb, &mi, &ni, &ki, &add, &aoi, &boi, &coi, &va, &vb, &ki, &cb];
                        let rc = unsafe { self.rt.launch(kern, &args, &g, Some(&[16, 16, 1])) };
                        if rc != 0 {
                            return Err(format!("tensor-core self-test launch failed ({rc})"));
                        }
                        self.rt.read(cb, &mut out[s]);
                    }
                    for buf in bufs {
                        self.rt.release(buf);
                    }
                    if out[1][..co] != c0[..co] {
                        return Err("tensor-core GEMM wrote before c_off".into());
                    }
                    let e = out[0].iter().zip(&out[1]).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max) / (kk as f64).sqrt();
                    worst = worst.max(if e.is_finite() { e } else { f64::INFINITY });
                }
            }
        }
        Ok(worst)
    }

    pub fn trainable_params(&self) -> usize {
        self.params.iter().filter(|p| p.trainable).map(|p| p.len).sum()
    }

    // ---------------------------------------------------------------- launch helpers
    #[inline(always)]
    unsafe fn launch(&self, k: ClKernel, args: &[&dyn KernelArg], global: &[usize], local: &[usize], label: Option<&'static str>) {
        let Some(prof) = &self.profile else {
            let _ = self.rt.launch(k, args, global, Some(local));
            return;
        };
        self.rt.finish();
        let t0 = std::time::Instant::now();
        let _ = self.rt.launch(k, args, global, Some(local));
        self.rt.finish();
        let mut p = prof.borrow_mut();
        let e = p.entry(label.unwrap_or_else(|| self.k.name(k))).or_insert((0.0, 0));
        e.0 += t0.elapsed().as_secs_f64() * 1000.0;
        e.1 += 1;
    }

    #[inline(always)]
    unsafe fn run(&self, k: ClKernel, args: &[&dyn KernelArg], global: usize, local: usize) {
        let g = global.div_ceil(local) * local;
        self.launch(k, args, &[g.max(local)], &[local], None);
    }

    #[inline(always)]
    unsafe fn gemm(&self, k: ClKernel, a: ClMem, b: ClMem, c: ClMem, m: usize, n: usize, kk: usize, add: bool, off: (usize, usize, usize)) {
        if m == 0 || n == 0 {
            return;
        }
        // Few output tiles and a long K (weight gradients, small dX): split K over extra groups.
        let tiles = m.div_ceil(64) * n.div_ceil(64);
        if !self.tc && (k == self.k.gemm_tn || k == self.k.gemm_nn) && tiles < SPLITK_MAX_TILES && kk >= 512 {
            let splits = (2 * SPLITK_MAX_TILES).div_ceil(tiles).min(kk / 256).clamp(2, SPLITK_MAX_SLICES);
            let kc = kk.div_ceil(splits).div_ceil(16) * 16;
            let splits = kk.div_ceil(kc);
            let sk = if k == self.k.gemm_tn { self.k.gemm_tn_splitk } else { self.k.gemm_nn_splitk };
            let g = [n.div_ceil(64) * 16, m.div_ceil(64) * 16, splits];
            self.launch(sk, &[&a, &b, &self.s.splitk, &m, &n, &kk, &kc, &off.0, &off.1], &g, &[16, 16, 1], None);
            let mn = m * n;
            self.run(self.k.splitk_reduce, &[&self.s.splitk, &c, &mn, &splits, &add, &off.2], mn, 256);
            return;
        }
        let label = self.head_label(m, n, kk);
        // 128x128 tiles once they still give the GPU a few waves of work groups; 64x64 otherwise.
        // With tensor cores every GEMM takes the large-tile kernels (split-K included).
        if self.tc || m.div_ceil(128) * n.div_ceil(128) >= BIG_TILE_MIN_GROUPS {
            // float4 loads need each operand's offset and leading dimension to be multiples of 4.
            let (big_k, lda, ldb) = match k {
                k if k == self.k.gemm_nt => (if self.tc { self.k.gemm_nt_tc } else { self.k.gemm_nt_big }, kk, kk),
                k if k == self.k.gemm_nn => (if self.tc { self.k.gemm_nn_tc } else { self.k.gemm_nn_big }, kk, n),
                _ => (if self.tc { self.k.gemm_tn_tc } else { self.k.gemm_tn_big }, m, n),
            };
            if m == 0 || n == 0 || kk == 0 {
                return;
            }
            let (va, vb) = ((off.0 | lda) % 4 == 0, (off.1 | ldb) % 4 == 0);
            // Too few tiles for a long K: slice K too (bounded by the partial-product buffer).
            let tiles = m.div_ceil(128) * n.div_ceil(128);
            let room = SPLITK_MAX_SLICES * SPLITK_MAX_TILES * 64 * 64 / (m * n);
            let min_k = if self.tc { 512 } else { 1024 };
            let splits = if tiles < BIG_SPLIT_TILES && kk >= min_k {
                BIG_SPLIT_TILES.div_ceil(tiles).min(kk / (min_k / 2)).min(room).min(SPLITK_MAX_SLICES)
            } else {
                1
            };
            let kc = if splits > 1 { kk.div_ceil(splits).div_ceil(16) * 16 } else { kk };
            let splits = kk.div_ceil(kc).max(1);
            let g = [n.div_ceil(128) * 16, m.div_ceil(128) * 16, splits];
            let p = if splits > 1 { self.s.splitk } else { c };
            self.launch(big_k, &[&a, &b, &c, &m, &n, &kk, &add, &off.0, &off.1, &off.2, &va, &vb, &kc, &p], &g, &[16, 16, 1], label);
            if splits > 1 {
                let mn = m * n;
                self.run(self.k.splitk_reduce, &[&self.s.splitk, &c, &mn, &splits, &add, &off.2], mn, 256);
            }
            return;
        }
        let g = [n.div_ceil(64) * 16, m.div_ceil(64) * 16];
        self.launch(k, &[&a, &b, &c, &m, &n, &kk, &add, &off.0, &off.1, &off.2], &g, &[16, 16], label);
    }

    /// Runs every GEMM path (64- and 128-tiles, with and without split-K, float4 and scalar loads,
    /// offsets, accumulate) on random data against an f64 reference; returns the worst relative error
    /// with its case. Allocates its own buffers (kept until the trainer drops).
    #[doc(hidden)]
    pub fn gemm_selftest(&mut self) -> Result<(f64, String), String> {
        let shapes = [(70, 50, 40), (100, 90, 2000), (1100, 600, 300), (1100, 600, 3000), (2100, 1300, 200), (1030, 599, 1501), (2048, 384, 8192)];
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
                })
                .collect()
        };
        let mut worst = (0.0f64, String::new());
        for &(m, n, k) in &shapes {
            for (kind, name) in [(self.k.gemm_nt, "nt"), (self.k.gemm_nn, "nn"), (self.k.gemm_tn, "tn")] {
                for (ao, bo, co, add) in [(0usize, 0usize, 0usize, false), (3, 1, 2, true), (4, 8, 4, true)] {
                    let (a, b, c0) = (rnd(ao + m * k), rnd(bo + n * k), rnd(co + m * n));
                    let mut up = |v: &[f32]| -> Result<ClMem, String> {
                        let buf = self.rt.zeros(v.len() * 4)?;
                        self.rt.write(buf, true, v);
                        Ok(buf)
                    };
                    let (ab, bb, cb) = (up(&a)?, up(&b)?, up(&c0)?);
                    unsafe { self.gemm(kind, ab, bb, cb, m, n, k, add, (ao, bo, co)) };
                    let mut got = vec![0.0f32; co + m * n];
                    self.rt.read(cb, &mut got);
                    let mut err = 0.0f64;
                    // A grid of rows and columns, edges included.
                    let pick = |len: usize| (0..len).step_by((len / 37).max(1)).chain([len - 1]).collect::<Vec<_>>();
                    for &i in &pick(m) {
                        for &j in &pick(n) {
                            let mut s = if add { c0[co + i * n + j] as f64 } else { 0.0 };
                            for q in 0..k {
                                let av = if name == "tn" { a[ao + q * m + i] } else { a[ao + i * k + q] };
                                let bv = if name == "nt" { b[bo + j * k + q] } else { b[bo + q * n + j] };
                                s += av as f64 * bv as f64;
                            }
                            err = err.max((got[co + i * n + j] as f64 - s).abs() / (k as f64).sqrt());
                        }
                    }
                    if got[..co] != c0[..co] {
                        return Err(format!("{name} {m}x{n}x{k}: wrote before c_off"));
                    }
                    if err > worst.0 {
                        worst = (err, format!("{name} {m}x{n}x{k} off=({ao},{bo},{co}) add={add}"));
                    }
                }
            }
        }
        Ok(worst)
    }

    /// Profiler label for the LM-head GEMMs (the only ones with a vocab-sized dimension).
    fn head_label(&self, m: usize, n: usize, k: usize) -> Option<&'static str> {
        let v = self.cart.header.config.vocab_size;
        if self.profile.is_none() || (m != v && n != v && k != v) {
            return None;
        }
        Some(if n == v { "head logits (nt)" } else if k == v { "head dX (nn)" } else { "head dW (tn)" })
    }

    /// Per-kernel time since the last call (ms, launches), slowest first; empty unless profiling.
    pub fn take_profile(&self) -> Vec<(&'static str, f64, usize)> {
        let Some(prof) = &self.profile else { return Vec::new() };
        let mut v: Vec<_> = prof.borrow_mut().drain().map(|(k, (ms, n))| (k, ms, n)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    /// y[n, out] (+)= x[n, in] @ W[out, in]^T
    unsafe fn lin(&self, x: ClMem, w: ClMem, y: ClMem, n: usize, out: usize, inp: usize, add: bool) {
        self.gemm(self.k.gemm_nt, x, w, y, n, out, inp, add, (0, 0, 0));
    }

    /// dx[n, in] (+)= dy[n, out] @ W[out, in]
    unsafe fn lin_dx(&self, dy: ClMem, w: ClMem, dx: ClMem, n: usize, out: usize, inp: usize, add: bool) {
        self.gemm(self.k.gemm_nn, dy, w, dx, n, inp, out, add, (0, 0, 0));
    }

    /// dW[out, in] += dy[n, out]^T @ x[n, in]
    unsafe fn lin_dw(&self, dy: ClMem, x: ClMem, dw: ClMem, n: usize, out: usize, inp: usize) {
        self.gemm(self.k.gemm_tn, dy, x, dw, out, inp, n, true, (0, 0, 0));
    }

    fn p(&self, i: usize) -> &Param {
        &self.params[i]
    }

    unsafe fn zero(&self, buf: ClMem, len: usize) {
        self.run(self.k.zero_buf, &[&buf, &len], len, 256);
    }

    unsafe fn rmsnorm(&self, x: ClMem, w: ClMem, z: ClMem, rstd: ClMem, n: usize, d: usize) {
        self.run(self.k.rmsnorm_fwd, &[&x, &w, &z, &rstd, &n, &d], n * 128, 128);
    }

    /// Accumulates dW and writes / adds dX for z = rmsnorm(x) * w.
    unsafe fn rmsnorm_bwd(&self, dz: ClMem, x: ClMem, p: &Param, rstd: ClMem, dx: ClMem, n: usize, d: usize, add: bool) {
        self.run(self.k.rmsnorm_bwd_dw, &[&dz, &x, &rstd, &p.g, &n, &d], d * 64, 64);
        self.run(self.k.rmsnorm_bwd_dx, &[&dz, &x, &p.w, &rstd, &dx, &n, &d, &add], n * 128, 128);
    }

    // ---------------------------------------------------------------- forward
    unsafe fn forward(&mut self, inputs: &[i32], targets: &[i32]) -> Result<f64, String> {
        let c = self.cart.header.config.clone();
        let (b, t) = (self.batch_size, self.seq_len);
        let n = b * t;
        if inputs.len() != n || targets.len() != n {
            return Err(format!("expected {n} input and target tokens, got {} / {}", inputs.len(), targets.len()));
        }
        if inputs.iter().chain(targets).any(|&x| x < 0 || x as usize >= c.vocab_size) {
            return Err("token id out of range".into());
        }
        let (d, v) = (c.d_model, c.vocab_size);
        let (h_sh, h_ex, ne) = (c.h_shared, c.h_expert, c.num_experts);
        self.rt.write(self.toks_in, true, inputs);
        self.rt.write(self.toks_tgt, true, targets);
        let k = &self.k;
        self.run(k.emb_fwd, &[&self.p(self.emb).w, &self.toks_in, &self.xs[0], &n, &d], n * d, 256);

        for i in 0..c.n_layers {
            let ly = &self.layers[i];
            let x = self.xs[i];
            self.rmsnorm(x, self.p(ly.m_norm).w, ly.z1, ly.r1, n, d);
            self.mixer_fwd(ly, n);
            self.run(k.add2, &[&ly.x_mid, &x, &self.s.proj, &(n * d)], n * d, 256);
            self.rmsnorm(ly.x_mid, self.p(ly.f_norm).w, ly.z2, ly.r2, n, d);
            self.lin(ly.z2, self.p(ly.sh_up).w, ly.su, n, 2 * h_sh, d, false);
            self.run(k.swiglu_fwd, &[&ly.su, &ly.sm, &n, &h_sh], n * h_sh, 256);
            self.lin(ly.sm, self.p(ly.sh_dn).w, self.s.proj, n, d, h_sh, false);
            self.run(k.add2, &[&self.xs[i + 1], &ly.x_mid, &self.s.proj, &(n * d)], n * d, 256);
            if let Some(mo) = &ly.moe {
                self.lin(ly.z2, self.p(mo.router).w, mo.rlog, n, ne, d, false);
                let frozen = self.freeze_routing && self.moe_offs[i].len() == ne + 1;
                if frozen {
                    self.run(k.router_fixed, &[&mo.rlog, &mo.bias, &mo.eidx, &mo.prob, &n, &ne], n, 64);
                } else {
                    self.run(k.router_top2, &[&mo.rlog, &mo.bias, &mo.eidx, &mo.prob, &n, &ne], n, 64);
                    // Bucket token slots by expert on the host (the GEMM sizes need the counts anyway).
                    let mut eidx = vec![0i32; 2 * n];
                    self.rt.read(mo.eidx, &mut eidx);
                    let mut offs = vec![0usize; ne + 1];
                    for &e in &eidx {
                        offs[e as usize + 1] += 1;
                    }
                    for e in 0..ne {
                        offs[e + 1] += offs[e];
                    }
                    let (mut fill, mut perm, mut pos) = (offs.clone(), vec![0i32; 2 * n], vec![0i32; 2 * n]);
                    for (slot, &e) in eidx.iter().enumerate() {
                        let j = fill[e as usize];
                        fill[e as usize] += 1;
                        perm[j] = (slot / 2) as i32;
                        pos[slot] = j as i32;
                    }
                    self.rt.write(mo.perm, true, &perm);
                    self.rt.write(mo.pos, true, &pos);
                    self.moe_offs[i] = offs;
                }
                let offs = self.moe_offs[i].clone();
                let (wu, wdn) = (self.p(mo.w_up).w, self.p(mo.w_dn).w);
                self.run(k.row_gather, &[&ly.z2, &mo.perm, &mo.xg, &(2 * n), &d], 2 * n * d, 256);
                for e in 0..ne {
                    let (o, cnt) = (offs[e], offs[e + 1] - offs[e]);
                    self.gemm(k.gemm_nt, mo.xg, wu, mo.ug, cnt, 2 * h_ex, d, false, (o * d, e * 2 * h_ex * d, o * 2 * h_ex));
                }
                self.run(k.swiglu_fwd, &[&mo.ug, &mo.mg, &(2 * n), &h_ex], 2 * n * h_ex, 256);
                for e in 0..ne {
                    let (o, cnt) = (offs[e], offs[e + 1] - offs[e]);
                    self.gemm(k.gemm_nt, mo.mg, wdn, mo.yg, cnt, d, h_ex, false, (o * h_ex, e * d * h_ex, o * d));
                }
                self.run(k.moe_combine, &[&self.xs[i + 1], &mo.yg, &mo.pos, &mo.prob, &n, &d], n * d, 256);
            }
        }

        let xl = self.xs[c.n_layers];
        self.rmsnorm(xl, self.p(self.norm_w).w, self.zf, self.rf, n, d);
        self.lin(self.zf, self.p(self.head).w, self.logits, n, v, d, false);
        let inv_n = 1.0f32 / n as f32;
        self.run(k.cross_entropy, &[&self.logits, &self.toks_tgt, &self.losses, &v, &inv_n], n * 256, 256);
        let mut losses = vec![0.0f32; n];
        self.rt.read(self.losses, &mut losses);
        Ok(losses.iter().map(|&x| x as f64).sum::<f64>() / n as f64)
    }

    /// Mixer of layer `ly` on z1; leaves its output projection in `s.proj`.
    unsafe fn mixer_fwd(&self, ly: &Layer, n: usize) {
        let c = &self.cart.header.config;
        let (b, t, d) = (self.batch_size, self.seq_len, c.d_model);
        let k = &self.k;
        let z1 = ly.z1;
        match &ly.mix {
            Mix::Rg(a) => {
                let (m, r) = (c.rglru_m, c.rglru_r);
                self.lin(z1, self.p(a.p_in).w, a.vg, n, 2 * m, d, false);
                self.run(k.conv4_fwd, &[&a.vg, &(2 * m), &0usize, &self.p(a.conv_w).w, &self.p(a.conv_b).w, &a.cpre, &a.vc, &t, &m, &(n * m)], n * m, 256);
                self.lin(a.vc, self.p(a.dt1).w, a.d1pre, n, r, m, false);
                self.run(k.bias_silu, &[&a.d1pre, &self.p(a.dt1_b).w, &a.d1, &n, &r], n * r, 256);
                self.lin(a.d1, self.p(a.dt2).w, a.dt2v, n, m, r, false);
                self.run(k.bias_add, &[&a.dt2v, &self.p(a.dt2_b).w, &n, &m], n * m, 256);
                self.run(k.rglru_fwd, &[&a.dt2v, &self.p(a.log_rate).w, &a.vc, &a.vg, &a.hs, &a.y, &b, &t, &m], b * m, 64);
                self.lin(a.y, self.p(a.out).w, self.s.proj, n, d, m, false);
            }
            Mix::Dn(a) => {
                let (h, hd) = (c.delta_heads, c.delta_head_dim);
                let inner = h * hd;
                self.lin(z1, self.p(a.qkv).w, a.qkvb, n, 3 * inner, d, false);
                self.lin(z1, self.p(a.gate).w, a.gateb, n, inner, d, false);
                self.run(k.conv4_fwd, &[&a.qkvb, &(3 * inner), &inner, &self.p(a.conv_w).w, &self.p(a.conv_b).w, &a.kpre, &a.kc, &t, &inner, &(n * inner)], n * inner, 256);
                self.lin(z1, self.p(a.alpha_w).w, a.apre, n, h, d, false);
                self.run(k.bias_add, &[&a.apre, &self.p(a.alpha_b).w, &n, &h], n * h, 256);
                self.lin(z1, self.p(a.beta_w).w, a.bpre, n, h, d, false);
                self.run(k.bias_add, &[&a.bpre, &self.p(a.beta_b).w, &n, &h], n * h, 256);
                self.run(k.dn_prep_fwd, &[&a.qkvb, &a.kc, &a.apre, &a.bpre, &a.qn, &a.kn, &a.at, &a.bt, &a.iq, &a.ik, &h, &hd, &inner], n * h * 64, 64);
                self.run(k.dn_scan_fwd, &[&a.qn, &a.kn, &a.qkvb, &a.at, &a.bt, &a.yr, &a.ckpt, &t, &h, &inner, &DN_SEG], b * h * hd, hd);
                self.run(k.gnorm_fwd, &[&a.yr, &self.p(a.out_norm_w).w, &a.gateb, &a.o, &a.ro, &h, &hd], n * h * 64, 64);
                self.lin(a.o, self.p(a.out).w, self.s.proj, n, d, inner, false);
            }
            Mix::La(a) => {
                let h = c.attn_heads;
                let hd = d / h;
                self.lin(z1, self.p(a.qkv).w, a.qkvb, n, 3 * d, d, false);
                self.run(k.headnorm_fwd, &[&a.qkvb, &(3 * d), &0usize, &self.p(a.qn_w).w, &a.qh, &a.rq, &h, &hd], n * h * 64, 64);
                self.run(k.headnorm_fwd, &[&a.qkvb, &(3 * d), &d, &self.p(a.kn_w).w, &a.kh, &a.rk, &h, &hd], n * h * 64, 64);
                self.run(k.la_fwd, &[&a.qh, &a.kh, &a.qkvb, &self.cos_tab, &self.sin_tab, &self.is_rel, &a.o, &a.lse, &t, &h, &a.window], b * h * t.div_ceil(16) * 256, 256);
                self.lin(a.o, self.p(a.out).w, self.s.proj, n, d, d, false);
            }
        }
    }

    // ---------------------------------------------------------------- backward
    unsafe fn backward(&self) {
        let c = &self.cart.header.config;
        let n = self.batch_size * self.seq_len;
        let (d, v) = (c.d_model, c.vocab_size);
        let (h_sh, h_ex, ne) = (c.h_shared, c.h_expert, c.num_experts);
        let k = &self.k;
        let s = &self.s;
        let xl = self.xs[c.n_layers];
        let (head, norm_w) = (self.p(self.head), self.p(self.norm_w));
        if head.trainable {
            self.lin_dw(self.logits, self.zf, head.g, n, v, d);
        }
        self.lin_dx(self.logits, head.w, s.dz, n, v, d, false);
        self.rmsnorm_bwd(s.dz, xl, norm_w, self.rf, s.dx, n, d, false);

        for i in (0..c.n_layers).rev() {
            let ly = &self.layers[i];
            // FFN: x_out = x_mid + shared(z2) + moe(z2)
            let (up, dn) = (self.p(ly.sh_up), self.p(ly.sh_dn));
            self.lin_dw(s.dx, ly.sm, dn.g, n, d, h_sh);
            self.lin_dx(s.dx, dn.w, s.dsm, n, d, h_sh, false);
            self.run(k.swiglu_bwd, &[&s.dsm, &ly.su, &s.dsu, &n, &h_sh], n * h_sh, 256);
            self.lin_dw(s.dsu, ly.z2, up.g, n, 2 * h_sh, d);
            self.lin_dx(s.dsu, up.w, s.dz, n, 2 * h_sh, d, false);
            if let Some(mo) = &ly.moe {
                let offs = &self.moe_offs[i];
                let (wu, wdn, rt) = (self.p(mo.w_up), self.p(mo.w_dn), self.p(mo.router));
                self.run(k.moe_bwd_out, &[&s.dx, &mo.yg, &mo.pos, &mo.prob, &s.dyg, &s.gprob, &d], n * 64, 64);
                for e in 0..ne {
                    let (o, cnt) = (offs[e], offs[e + 1] - offs[e]);
                    if wdn.trainable {
                        self.gemm(k.gemm_tn, s.dyg, mo.mg, wdn.g, d, h_ex, cnt, true, (o * d, o * h_ex, e * d * h_ex));
                    }
                    self.gemm(k.gemm_nn, s.dyg, wdn.w, s.dmg, cnt, h_ex, d, false, (o * d, e * d * h_ex, o * h_ex));
                }
                self.run(k.swiglu_bwd, &[&s.dmg, &mo.ug, &s.dug, &(2 * n), &h_ex], 2 * n * h_ex, 256);
                for e in 0..ne {
                    let (o, cnt) = (offs[e], offs[e + 1] - offs[e]);
                    if wu.trainable {
                        self.gemm(k.gemm_tn, s.dug, mo.xg, wu.g, 2 * h_ex, d, cnt, true, (o * 2 * h_ex, o * d, e * 2 * h_ex * d));
                    }
                    self.gemm(k.gemm_nn, s.dug, wu.w, s.dxg, cnt, d, 2 * h_ex, false, (o * 2 * h_ex, e * 2 * h_ex * d, o * d));
                }
                self.run(k.moe_gather_bwd, &[&s.dxg, &mo.pos, &s.dz, &n, &d], n * d, 256);
                self.run(k.router_bwd, &[&mo.prob, &s.gprob, &mo.eidx, &s.drlog, &n, &ne], n, 64);
                self.lin_dw(s.drlog, ly.z2, rt.g, n, ne, d);
                self.lin_dx(s.drlog, rt.w, s.dz, n, ne, d, true);
            }
            self.rmsnorm_bwd(s.dz, ly.x_mid, self.p(ly.f_norm), ly.r2, s.dx, n, d, true);
            // Mixer: x_mid = x_in + out(mix(z1))
            self.mixer_bwd(ly, n);
            self.rmsnorm_bwd(s.dz, self.xs[i], self.p(ly.m_norm), ly.r1, s.dx, n, d, true);
        }
        let emb = self.p(self.emb);
        if emb.trainable {
            self.run(k.emb_bwd, &[&s.dx, &self.toks_in, &emb.g, &n, &d], d * 64, 64);
        }
    }

    /// Takes d(x_mid) in `s.dx`, accumulates the mixer's weight grads and writes d(z1) to `s.dz`.
    unsafe fn mixer_bwd(&self, ly: &Layer, n: usize) {
        let c = &self.cart.header.config;
        let (b, t, d) = (self.batch_size, self.seq_len, c.d_model);
        let k = &self.k;
        let s = &self.s;
        let z1 = ly.z1;
        match &ly.mix {
            Mix::Rg(a) => {
                let (m, r) = (c.rglru_m, c.rglru_r);
                let out = self.p(a.out);
                self.lin_dw(s.dx, a.y, out.g, n, d, m);
                self.lin_dx(s.dx, out.w, s.dmix, n, d, m, false);
                let lr = self.p(a.log_rate);
                self.run(k.rglru_bwd, &[&s.dmix, &a.dt2v, &lr.w, &a.vc, &a.vg, &a.hs, &s.dc, &s.db, &s.da, &lr.g, &b, &t, &m], m, 64);
                let (dt2, dt1) = (self.p(a.dt2), self.p(a.dt1));
                self.run(k.col_sum, &[&s.dc, &self.p(a.dt2_b).g, &n, &m], m * 64, 64);
                self.lin_dw(s.dc, a.d1, dt2.g, n, m, r);
                self.lin_dx(s.dc, dt2.w, s.dd, n, m, r, false);
                self.run(k.silu_bwd, &[&s.dd, &a.d1pre, &s.dd, &(n * r)], n * r, 256);
                self.run(k.col_sum, &[&s.dd, &self.p(a.dt1_b).g, &n, &r], r * 64, 64);
                self.lin_dw(s.dd, a.vc, dt1.g, n, r, m);
                self.lin_dx(s.dd, dt1.w, s.db, n, r, m, true);
                let (cw, cb) = (self.p(a.conv_w), self.p(a.conv_b));
                self.run(k.conv4_bwd, &[&s.db, &a.cpre, &a.vg, &(2 * m), &0usize, &cw.w, &cw.g, &cb.g, &s.da, &(2 * m), &0usize, &b, &t, &m], m, 64);
                let pin = self.p(a.p_in);
                self.lin_dw(s.da, z1, pin.g, n, 2 * m, d);
                self.lin_dx(s.da, pin.w, s.dz, n, 2 * m, d, false);
            }
            Mix::Dn(a) => {
                let (h, hd) = (c.delta_heads, c.delta_head_dim);
                let inner = h * hd;
                let out = self.p(a.out);
                self.lin_dw(s.dx, a.o, out.g, n, d, inner);
                self.lin_dx(s.dx, out.w, s.dmix, n, d, inner, false);
                let onw = self.p(a.out_norm_w);
                self.run(k.gnorm_dw, &[&s.dmix, &a.yr, &a.gateb, &a.ro, &onw.g, &(n * h), &hd], hd * 64, 64);
                // dyr -> dc, dgate -> db
                self.run(k.gnorm_bwd, &[&s.dmix, &a.yr, &onw.w, &a.gateb, &a.ro, &s.dc, &s.db, &h, &hd], n * h * 64, 64);
                // dqn -> e1, dkn -> e2, dqkv -> da, dat -> s1, dbt -> s2
                self.run(k.dn_scan_bwd, &[&a.qn, &a.kn, &a.qkvb, &a.at, &a.bt, &s.dc, &a.ckpt, &s.dn_scr, &s.e1, &s.e2, &s.da, &s.s1, &s.s2, &t, &h, &inner, &DN_SEG], b * h * hd, hd);
                // dkc -> e3, dapre -> s3, dbpre -> s4
                self.run(k.dn_prep_bwd, &[&a.qkvb, &a.qn, &a.kn, &a.iq, &a.ik, &s.e1, &s.e2, &a.at, &a.bt, &s.s1, &s.s2, &s.da, &s.e3, &s.s3, &s.s4, &h, &hd, &inner], n * h * 64, 64);
                let (cw, cb) = (self.p(a.conv_w), self.p(a.conv_b));
                self.run(k.conv4_bwd, &[&s.e3, &a.kpre, &a.qkvb, &(3 * inner), &inner, &cw.w, &cw.g, &cb.g, &s.da, &(3 * inner), &inner, &b, &t, &inner], inner, 64);
                let (aw, bw) = (self.p(a.alpha_w), self.p(a.beta_w));
                self.run(k.col_sum, &[&s.s3, &self.p(a.alpha_b).g, &n, &h], h * 64, 64);
                self.run(k.col_sum, &[&s.s4, &self.p(a.beta_b).g, &n, &h], h * 64, 64);
                self.lin_dw(s.s3, z1, aw.g, n, h, d);
                self.lin_dx(s.s3, aw.w, s.dz, n, h, d, false);
                self.lin_dw(s.s4, z1, bw.g, n, h, d);
                self.lin_dx(s.s4, bw.w, s.dz, n, h, d, true);
                let (gate, qkv) = (self.p(a.gate), self.p(a.qkv));
                self.lin_dw(s.db, z1, gate.g, n, inner, d);
                self.lin_dx(s.db, gate.w, s.dz, n, inner, d, true);
                self.lin_dw(s.da, z1, qkv.g, n, 3 * inner, d);
                self.lin_dx(s.da, qkv.w, s.dz, n, 3 * inner, d, true);
            }
            Mix::La(a) => {
                let h = c.attn_heads;
                let hd = d / h;
                let out = self.p(a.out);
                self.lin_dw(s.dx, a.o, out.g, n, d, d);
                self.lin_dx(s.dx, out.w, s.dmix, n, d, d, false);
                self.run(k.la_bwd_pre, &[&s.dmix, &a.o, &s.s1, &h, &hd], n * h * 64, 64);
                self.run(k.la_bwd_dq, &[&a.qh, &a.kh, &a.qkvb, &self.cos_tab, &self.sin_tab, &self.is_rel, &s.dmix, &a.lse, &s.s1, &s.e1, &t, &h, &a.window], b * h * t.div_ceil(16) * 256, 256);
                self.run(k.la_bwd_dkv, &[&a.qh, &a.kh, &a.qkvb, &self.cos_tab, &self.sin_tab, &self.is_rel, &s.dmix, &a.lse, &s.s1, &s.e2, &s.da, &t, &h, &a.window], b * h * t.div_ceil(16) * 256, 256);
                let (qn, kn) = (self.p(a.qn_w), self.p(a.kn_w));
                let rows = n * h;
                self.run(k.headnorm_dw, &[&s.e1, &a.qkvb, &(3 * d), &0usize, &a.rq, &qn.g, &rows, &h, &hd], hd * 64, 64);
                self.run(k.headnorm_bwd, &[&s.e1, &a.qkvb, &(3 * d), &0usize, &qn.w, &a.rq, &s.da, &h, &hd], rows * 64, 64);
                self.run(k.headnorm_dw, &[&s.e2, &a.qkvb, &(3 * d), &d, &a.rk, &kn.g, &rows, &h, &hd], hd * 64, 64);
                self.run(k.headnorm_bwd, &[&s.e2, &a.qkvb, &(3 * d), &d, &kn.w, &a.rk, &s.da, &h, &hd], rows * 64, 64);
                let qkv = self.p(a.qkv);
                self.lin_dw(s.da, z1, qkv.g, n, 3 * d, d);
                self.lin_dx(s.da, qkv.w, s.dz, n, 3 * d, d, false);
            }
        }
    }

    // ---------------------------------------------------------------- optimizer
    unsafe fn grad_norm(&self) -> f32 {
        for (i, p) in self.params.iter().enumerate() {
            if !p.trainable {
                continue;
            }
            let off = i * 256;
            self.run(self.k.sumsq, &[&p.g, &p.len, &self.s.partial, &off], 256 * 256, 256);
        }
        let mut part = vec![0.0f32; self.params.len() * 256];
        self.rt.read(self.s.partial, &mut part);
        part.iter().map(|&x| x as f64).sum::<f64>().sqrt() as f32
    }

    unsafe fn adamw_all(&self, lr: f32, clip: f32, step: usize) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bc1 = 1.0 / (1.0 - b1.powi(step as i32));
        let bc2 = 1.0 / (1.0 - b2.powi(step as i32));
        for p in &self.params {
            if !p.trainable {
                continue;
            }
            self.run(self.k.adamw, &[&p.w, &p.g, &p.m, &p.v, &p.len, &lr, &b1, &b2, &eps, &p.wd, &bc1, &bc2, &clip], p.len, 256);
        }
    }

    /// Forward + backward + AdamW (global-norm clipped) on `batch_size` sequences of `seq_len`
    /// tokens laid out back to back. Returns the mean cross-entropy.
    pub fn train_step(&mut self, inputs: &[i32], targets: &[i32], lr: f32) -> Result<f32, String> {
        unsafe {
            let loss = self.forward(inputs, targets)?;
            self.backward();
            let norm = self.grad_norm();
            self.last_grad_norm = norm;
            if !norm.is_finite() {
                self.zero_grads();
                return Err(format!("non-finite gradient norm at step {}", self.step + 1));
            }
            self.step += 1;
            let clip = if norm > self.max_grad_norm { self.max_grad_norm / norm } else { 1.0 };
            self.adamw_all(lr, clip, self.step);
            self.balance_experts();
            Ok(loss as f32)
        }
    }

    /// Nudges each expert's routing bias towards an even share of the last forward pass's
    /// top-2 slots (no-op unless `expert_balance > 0`).
    fn balance_experts(&mut self) {
        if self.expert_balance <= 0.0 {
            return;
        }
        for (i, ly) in self.layers.iter().enumerate() {
            let (Some(mo), offs) = (&ly.moe, &self.moe_offs[i]) else { continue };
            let ne = self.exp_bias[i].len();
            if offs.len() != ne + 1 || ne == 0 {
                continue;
            }
            let target = offs[ne] as f32 / ne as f32;
            for (e, b) in self.exp_bias[i].iter_mut().enumerate() {
                let load = (offs[e + 1] - offs[e]) as f32;
                let dir = if load < target { 1.0 } else if load > target { -1.0 } else { 0.0 };
                *b = (*b + self.expert_balance * dir).clamp(-2.0, 2.0);
            }
            self.rt.write(mo.bias, true, &self.exp_bias[i]);
        }
    }

    /// Fraction of the last forward pass's top-2 slots taken by each expert, per MoE layer.
    pub fn expert_load(&self) -> Vec<Vec<f32>> {
        self.moe_offs
            .iter()
            .filter(|o| o.len() > 1)
            .map(|o| {
                let tot = o[o.len() - 1].max(1) as f32;
                o.windows(2).map(|w| (w[1] - w[0]) as f32 / tot).collect()
            })
            .collect()
    }

    /// Mean cross-entropy without touching gradients or weights.
    pub fn eval_loss(&mut self, inputs: &[i32], targets: &[i32]) -> Result<f32, String> {
        Ok(self.eval_loss_f64(inputs, targets)? as f32)
    }

    /// `eval_loss` averaged in f64 (for finite-difference checks).
    #[doc(hidden)]
    pub fn eval_loss_f64(&mut self, inputs: &[i32], targets: &[i32]) -> Result<f64, String> {
        unsafe { self.forward(inputs, targets) }
    }

    /// Forward + backward, accumulating into the gradient buffers (no update). For gradient checks.
    #[doc(hidden)]
    pub fn forward_backward(&mut self, inputs: &[i32], targets: &[i32]) -> Result<f64, String> {
        unsafe {
            let loss = self.forward(inputs, targets)?;
            self.backward();
            self.rt.finish();
            Ok(loss)
        }
    }

    #[doc(hidden)]
    pub fn zero_grads(&mut self) {
        unsafe {
            for p in &self.params {
                if p.trainable {
                    self.zero(p.g, p.len);
                }
            }
        }
        self.rt.finish();
    }

    /// Names of the trained tensors, as stored in the cartridge (quantized ones without `.q`).
    pub fn tensor_names(&self) -> Vec<String> {
        self.params.iter().map(|p| p.name.clone()).collect()
    }

    /// The f32 master weights (or their gradient) of a trained tensor.
    pub fn read_tensor(&self, name: &str, grad: bool) -> Option<Vec<f32>> {
        let p = &self.params[*self.by_name.get(name)?];
        let mut out = vec![0.0f32; p.len];
        self.rt.read(if grad { p.g } else { p.w }, &mut out);
        Some(out)
    }

    /// Overwrites the f32 master weights of a trained tensor.
    pub fn write_tensor(&mut self, name: &str, data: &[f32]) -> Result<(), String> {
        let p = &self.params[*self.by_name.get(name).ok_or_else(|| format!("unknown tensor {name}"))?];
        if data.len() != p.len {
            return Err(format!("{name}: expected {} values, got {}", p.len, data.len()));
        }
        self.rt.write(p.w, true, data);
        Ok(())
    }

    /// Optimizer steps taken so far.
    pub fn steps(&self) -> usize {
        self.step
    }

    /// Writes a standalone cartridge: every trained tensor requantized in the source format
    /// (the embedding stays INT8), everything else (expert biases, tokenizer) copied.
    pub fn save_dwc(&self, out_path: &Path) -> Result<(), String> {
        let qmode = self.cart.header.quant_mode;
        let mut overrides: HashMap<String, Vec<u8>> = HashMap::with_capacity(2 * self.params.len());
        for p in &self.params {
            if !p.trainable {
                continue;
            }
            let mut w = vec![0.0f32; p.len];
            self.rt.read(p.w, &mut w);
            match p.save {
                Save::F32 => {
                    overrides.insert(p.name.clone(), as_bytes(&w).to_vec());
                }
                Save::Quant { rows, cols, int8 } => {
                    let (q, s) = quantize_matrix(&w, rows, cols, if int8 { 0 } else { qmode });
                    overrides.insert(format!("{}.q", p.name), q);
                    overrides.insert(format!("{}.s", p.name), s);
                }
            }
        }
        for (i, bias) in self.exp_bias.iter().enumerate().filter(|(_, b)| !b.is_empty()) {
            overrides.insert(format!("L{i}.exp_bias"), as_bytes(bias).to_vec());
        }
        self.cart.write_with_overrides(out_path, self.cart.header.step + self.step as u64, None, &overrides)
    }
}
