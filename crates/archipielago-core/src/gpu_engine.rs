//! 100% GPU-resident inference: all weights, recurrent state and KV caches live in VRAM and each token runs
//! as ~50 fused OpenCL kernels with zero PCIe sync between layers. Kernels live in `kernels/resident.cl`.
use archipielago_format::{DwcCartridge, ModelConfig};
use archipielago_hal::cl::{ClKernel, ClMem, ClRuntime, KernelArg};
use std::cell::Cell;
use std::os::raw::c_int;

const RESIDENT_CL_SRC: &str = include_str!("kernels/resident.cl");

/// Declares the kernel table: `field: "int8_kernel"` or `field: "int8_kernel" / "q4_0_kernel"`.
macro_rules! kernel_set {
    ($($f:ident : $i8:literal $(/ $q4:literal)?),* $(,)?) => {
        struct Kernels { $($f: ClKernel),* }
        impl Kernels {
            fn load(rt: &mut ClRuntime, q4: bool, gqa_only: bool, hyb_only: bool) -> Result<Self, String> {
                let get = |rt: &mut ClRuntime, name: &str| -> Result<ClKernel, String> {
                    if (gqa_only && name == "hyb_token") || (hyb_only && name == "gqa_token") {
                        return Ok(std::ptr::null_mut());
                    }
                    rt.kernel(name)
                };
                Ok(Self { $($f: get(rt, if q4 { kernel_set!(@q4 $i8 $(, $q4)?) } else { $i8 })?),* })
            }
        }
    };
    (@q4 $i8:literal) => { $i8 };
    (@q4 $i8:literal, $q4:literal) => { $q4 };
}

kernel_set! {
    emb: "emb_lookup_i8",
    gemv_multi: "gemv_multi",
    rg_dt1: "rglru_dt1",
    rg_dt2_rec: "rglru_dt2_rec",
    dn_step: "deltanet_step",
    la_heads: "local_attn_heads",
    gqa_heads: "gqa_attn_heads",
    ffn_up: "ffn_up",
    moe_dn: "moe_dn_combine",
    argmax: "argmax_f32",
    emb_batch: "emb_lookup_i8_batch",
    rmsnorm_batch: "rmsnorm_f32_batch",
    gemm_tiled: "gemm_i8_tiled" / "gemm_q4_tiled",
    swiglu_batch: "swiglu_batch",
    gqa_kv_batch: "gqa_rope_kv_write_batch",
    gqa_heads_batch: "gqa_attn_heads_batch",
    gqa_flash_batch: "gqa_attn_flash_batch",
    gqa_flash_tc: "gqa_attn_flash_tc",
    copy_row: "copy_row_f32",
    silu: "silu_inplace",
    rg_conv_batch: "rglru_conv_silu_batch",
    rg_rec_batch: "rglru_recurrence_batch",
    dn_conv_batch: "deltanet_conv_silu_batch",
    dn_ab_batch: "deltanet_alpha_beta_batch",
    dn_heads_batch: "deltanet_heads_batch",
    la_norm_batch: "local_attn_norm_batch",
    la_batch: "local_attn_batch",
    la_commit_batch: "local_attn_commit_batch",
    router_batch: "moe_router_batch",
    bucket: "moe_bucket",
    combine_batch: "moe_combine_batch",
    token: "gqa_token",
    gemm_wide: "gemm_wide",
    gemm_q8x: "gemm_q8x",
    gemm_mma: "gemm_mma",
    gemm_mma64: "gemm_mma64",
    quant_q8: "quant_q8_rows",
    gemm_mma3: "gemm_mma3",
    swiglu_q8: "swiglu_q8_batch",
    rmsnorm_q8_1tok: "rmsnorm_q8_1tok",
    gemv_multi_dp4a: "gemv_multi_q4_dp4a",
    ffn_up_dp4a: "ffn_up_q4_dp4a",
    hyb: "hyb_token",
}

/// One output of a `gemv_multi` launch: `y[m] (+)= act(W·x + bias)`.
#[derive(Clone, Copy)]
struct Proj {
    q: ClMem,
    s: ClMem,
    bias: Option<ClMem>,
    y: ClMem,
    m: usize,
    flags: c_int,
}

/// `Proj::flags` bit: accumulate into `y` (residual add). The kernel's bias bit is set from `Proj::bias`.
const ADD: c_int = 2;

fn proj(q: ClMem, s: ClMem, y: ClMem, m: usize) -> Proj {
    Proj { q, s, bias: None, y, m, flags: 0 }
}

/// Ring-buffer (length, oldest slot) of a sliding-window KV cache after `n` tokens.
fn ring_pos(n: usize, w: usize) -> (usize, usize) {
    (n.min(w), if n > w { (n - w) % w } else { 0 })
}

/// 64-wide work-groups for `m` outputs at 4 rows per group.
fn groups4(m: usize) -> usize {
    (m + 3) / 4 * 64
}
/// Tokens per batched-prefill chunk.
const BATCH: usize = 512;

/// KV positions a dense GQA model gets on the GPU unless `ARCHIPIELAGO_GPU_CTX` says otherwise: the 32k context
/// of Qwen2.5 / Llama-class models. A cartridge's `local_windows` entry for a GQA layer is only the KV size
/// it was packed with (`pack_hf.py --window`, 2048 by default), not the context the model supports.
const GQA_CTX_DEFAULT: usize = 32768;

/// KV-cache positions for the GQA layers (type 3) of a model, or 0 when it has none: `ARCHIPIELAGO_GPU_CTX`
/// if set, else the larger of `GQA_CTX_DEFAULT` and the cartridge's windows, cut down (in steps of 256, to
/// no less than 256) to what fits next to the weights: K and V of every layer within 3/4 of VRAM minus
/// `weight_bytes`, each of the two cache buffers within 1/4 of VRAM (a common per-allocation limit), and
/// every offset within an i32.
fn gqa_capacity(cfg: &ModelConfig, vram_mib: u64, weight_bytes: u64) -> usize {
    let gqa: Vec<usize> = (0..cfg.n_layers).filter(|&i| cfg.layer_types[i] == 3).collect();
    if gqa.is_empty() {
        return 0;
    }
    let want = match std::env::var("ARCHIPIELAGO_GPU_CTX").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) => n.max(16),
        None => gqa.iter().map(|&i| cfg.local_windows[i]).max().unwrap_or(0).max(GQA_CTX_DEFAULT),
    };
    let ahd = cfg.d_model / cfg.attn_heads.max(1);
    // FP16 bytes per position of one cache buffer (K or V) over all GQA layers.
    let per_pos = (gqa.len() * cfg.delta_heads.max(1) * ahd * 2).max(1) as u64;
    let vram = vram_mib * 1024 * 1024;
    let total = (vram * 3 / 4).saturating_sub(weight_bytes) / 2;
    let fit = (total.min(vram / 4) / per_pos) as usize;
    let fit = fit.min(i32::MAX as usize / (cfg.delta_heads.max(1) * ahd).max(1)) / 256 * 256;
    want.min(fit.max(256))
}

/// One-launch-per-token decode for hybrid models (`hyb_token`): every layer's weights packed into two buffers
/// (indexed by `offs`, `HY_SLOTS` per layer), recurrent state and window caches in `st`, whose regions are
/// also the layers' own state buffers (sub-buffers), and the grid-barrier counter.
struct HybLaunch {
    wq: ClMem, wf: ClMem, st: ClMem, offs: ClMem,
    /// Per-group best logit and its index (the LM head's argmax partials).
    part_v: ClMem, part_i: ClMem,
    bar: ClMem, err: ClMem,
    groups: Cell<usize>,
    /// Barrier waits per token before the LM head.
    syncs: usize,
    bar_base: Cell<usize>,
}

/// Per-layer slots of `hyb_token`'s offset table (see the kernel).
const HY_SLOTS: usize = 28;

/// `hyb_token` groups per compute unit to try, most first: the grid barrier needs every group resident at once,
/// which depends on the device's registers and local memory, so the first count that passes the self-test wins.
/// `ARCHIPIELAGO_HYB_GROUPS` pins one count (1-16).
const HY_PER_CU: [usize; 4] = [8, 6, 4, 2];

/// One-launch-per-token decode for dense GQA models (gqa_token): every layer's weights packed into two
/// buffers (indexed by offs), the KV caches of all layers in one buffer pair (each layer's GqaAttn
/// cache is a sub-buffer of it, shared with prefill), and the grid-barrier counter.
struct OneLaunch {
    wq: ClMem, wf: ClMem, offs: ClMem,
    /// FP16-packed LM head scales for `Q4_0 × Q8_1 dp4a` (-50% scale traffic on `lm_head`).
    head_s_h: Option<ClMem>,
    k_all: ClMem, v_all: ClMem, kv_stride: usize, max_ctx: usize,
    part_v: ClMem, part_i: ClMem, bar: ClMem, err: ClMem,
    groups: usize,
    /// Barrier arrivals counted so far (the counter is never reset mid-launch).
    bar_base: Cell<usize>,
}

/// Converts IEEE-754 `f32` to `f16` (`u16`, round-to-nearest-even) for compact VRAM scale packing.
#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (frac | 0x80_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let half_frac = (frac + 0x0FFF + ((frac >> 13) & 1)) >> 13;
    if half_frac >= 0x0400 {
        sign | (((e + 1) as u16) << 10)
    } else {
        sign | ((e as u16) << 10) | (half_frac as u16)
    }
}

/// Packs every layer's weights for gqa_token (see OneLaunch), or None when they would not fit in
/// 32-bit offsets or in ~35% of VRAM next to the per-layer copies the other paths use.
fn pack_one_launch(rt: &mut ClRuntime, cart: &DwcCartridge, k_all: ClMem, v_all: ClMem, kv_stride: usize, max_ctx: usize) -> Result<Option<OneLaunch>, String> {
    let cfg = &cart.header.config;
    let q4_f16_scales = cart.header.quant_mode == 1 && rt.info.vendor.contains("NVIDIA");
    let (mut wq, mut wf) = (Vec::<u8>::new(), Vec::<f32>::new());
    let mut offs = Vec::<i32>::with_capacity(cfg.n_layers * 17);
    // Order must match the offs layout documented on gqa_token; s = weight scales, b = optional bias.
    const PARTS: [(&str, u8); 17] = [
        ("q.q", b'q'), ("q.s", b's'), ("q.b", b'b'), ("k.q", b'q'), ("k.s", b's'), ("k.b", b'b'),
        ("v.q", b'q'), ("v.s", b's'), ("v.b", b'b'), ("out.q", b'q'), ("out.s", b's'),
        ("sh_up.q", b'q'), ("sh_up.s", b's'), ("sh_dn.q", b'q'), ("sh_dn.s", b's'), ("m_norm", b'f'), ("f_norm", b'f'),
    ];
    for i in 0..cfg.n_layers {
        for (part, kind) in PARTS {
            let name = format!("L{i}.{part}");
            let off = match kind {
                b'q' => {
                    wq.resize(wq.len().div_ceil(16) * 16, 0);
                    let o = wq.len();
                    wq.extend_from_slice(cart.tensor_u8(&name)?);
                    o
                }
                b's' if q4_f16_scales => {
                    let o = wf.len();
                    let s = cart.tensor_f32(&name)?;
                    for pair in s.chunks(2) {
                        let lo = f32_to_f16(pair[0]) as u32;
                        let hi = if pair.len() > 1 { f32_to_f16(pair[1]) as u32 } else { 0 };
                        wf.push(f32::from_bits(lo | (hi << 16)));
                    }
                    o
                }
                b'b' if cart.tensor_f32(&name).is_err() => {
                    offs.push(-1);
                    continue;
                }
                _ => {
                    let o = wf.len();
                    wf.extend_from_slice(cart.tensor_f32(&name)?);
                    o
                }
            };
            offs.push(off as i32);
        }
    }
    let bytes = (wq.len() + wf.len() * 4) as u64;
    if wq.len() > i32::MAX as usize || wf.len() > i32::MAX as usize || bytes > rt.info.vram_mib * 1024 * 1024 * 35 / 100 {
        return Ok(None);
    }
    let head_s_h = if q4_f16_scales {
        let hs = cart.tensor_f32("head.s")?;
        let mut hbuf = Vec::<u16>::with_capacity(hs.len());
        for &v in hs {
            hbuf.push(f32_to_f16(v));
        }
        Some(rt.upload(archipielago_hal::cl::as_bytes(&hbuf))?)
    } else {
        None
    };
    // Two 256-lane groups per compute unit by default (overridable via ARCHIPIELAGO_GQA_GPC).
    let gpc = std::env::var("ARCHIPIELAGO_GQA_GPC").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(2).clamp(1, 4);
    let groups = rt.info.compute_units as usize * gpc;
    Ok(Some(OneLaunch {
        wq: rt.upload(&wq)?,
        wf: rt.upload_f32(&wf)?,
        offs: rt.upload(archipielago_hal::cl::as_bytes(&offs))?,
        head_s_h,
        k_all, v_all, kv_stride, max_ctx,
        part_v: rt.zeros(groups * 4)?,
        part_i: rt.zeros(groups * 4)?,
        bar: rt.zeros(4)?,
        err: rt.zeros(4)?,
        groups,
        bar_base: Cell::new(0),
    }))
}

/// Packs every layer's weights for hyb_token (see HybLaunch); `st_offs` are each layer's two state regions
/// (bytes into `st`). None when the copies would not fit in 32-bit offsets or in ~35% of VRAM.
fn pack_hybrid(rt: &mut ClRuntime, cart: &DwcCartridge, st: ClMem, st_offs: &[[usize; 2]]) -> Result<Option<HybLaunch>, String> {
    let cfg = &cart.header.config;
    let has_moe = cfg.num_experts > 0;
    let (mut wq, mut wf) = (Vec::<u8>::new(), Vec::<f32>::new());
    let mut offs = vec![0i32; cfg.n_layers * HY_SLOTS];
    let mut syncs = 1;
    for i in 0..cfg.n_layers {
        let o = &mut offs[i * HY_SLOTS..(i + 1) * HY_SLOTS];
        // Slot order as documented on hyb_token: b'q' = quantized bytes, b'f' = f32, b'm' = f32 only with MoE.
        let mut put = |slot: usize, part: &str, kind: u8| -> Result<(), String> {
            let name = format!("L{i}.{part}");
            o[slot] = match kind {
                b'q' | b'Q' if kind == b'q' || has_moe => {
                    wq.resize(wq.len().div_ceil(16) * 16, 0);
                    let at = wq.len();
                    wq.extend_from_slice(cart.tensor_u8(&name)?);
                    at
                }
                b'f' | b'm' if kind == b'f' || has_moe => {
                    wf.resize(wf.len().div_ceil(4) * 4, 0.0);
                    let at = wf.len();
                    wf.extend_from_slice(cart.tensor_f32(&name)?);
                    at
                }
                _ => 0,
            } as i32;
            Ok(())
        };
        for (slot, (part, kind)) in [
            ("m_norm", b'f'), ("f_norm", b'f'), ("router_w", b'm'), ("exp_bias", b'm'), ("sh_up.q", b'q'), ("sh_up.s", b'f'),
            ("sh_dn.q", b'q'), ("sh_dn.s", b'f'), ("w_up.q", b'Q'), ("w_up.s", b'm'), ("w_dn.q", b'Q'), ("w_dn.s", b'm'),
        ]
        .into_iter()
        .enumerate()
        {
            put(slot, part, kind)?;
        }
        let mixer: &[(&str, u8)] = match cfg.layer_types[i] {
            0 => &[
                ("in.q", b'q'), ("in.s", b'f'), ("conv_w", b'f'), ("conv_b", b'f'), ("dt1.q", b'q'), ("dt1.s", b'f'), ("dt1_b", b'f'),
                ("dt2.q", b'q'), ("dt2.s", b'f'), ("dt2_b", b'f'), ("log_rate", b'f'), ("out.q", b'q'), ("out.s", b'f'),
            ],
            1 => &[
                ("qkv.q", b'q'), ("qkv.s", b'f'), ("conv_w", b'f'), ("conv_b", b'f'), ("alpha_w", b'f'), ("alpha_b", b'f'),
                ("beta_w", b'f'), ("beta_b", b'f'), ("gate.q", b'q'), ("gate.s", b'f'), ("out_norm_w", b'f'), ("out.q", b'q'), ("out.s", b'f'),
            ],
            _ => &[("qkv.q", b'q'), ("qkv.s", b'f'), ("qn_w", b'f'), ("kn_w", b'f'), ("out.q", b'q'), ("out.s", b'f')],
        };
        for (j, &(part, kind)) in mixer.iter().enumerate() {
            put(13 + j, part, kind)?;
        }
        let (s0, s1) = ((st_offs[i][0] / 4) as i32, (st_offs[i][1] / 4) as i32);
        o[12] = cfg.layer_types[i] as i32;
        match cfg.layer_types[i] {
            0 => (o[26], o[27], syncs) = (s0, s1, syncs + 6),
            1 => (o[26], o[27], syncs) = (s0, s1, syncs + 5),
            _ => (o[19], o[20], o[21], syncs) = (s0, s1, cfg.local_windows[i] as i32, syncs + 5),
        }
    }
    let bytes = (wq.len() + wf.len() * 4) as u64;
    if wq.len() > i32::MAX as usize || wf.len() > i32::MAX as usize || bytes > rt.info.vram_mib * 1024 * 1024 * 35 / 100 {
        return Ok(None);
    }
    // Persistent 64-lane groups (~5 KiB of local memory each); the engine settles their number at start-up.
    let groups = rt.info.compute_units as usize * HY_PER_CU[0];
    Ok(Some(HybLaunch {
        wq: rt.upload(&wq)?,
        wf: rt.upload_f32(&wf)?,
        st,
        offs: rt.upload(archipielago_hal::cl::as_bytes(&offs))?,
        part_v: rt.zeros(rt.info.compute_units as usize * 16 * 4)?,
        part_i: rt.zeros(rt.info.compute_units as usize * 16 * 4)?,
        bar: rt.zeros(4)?,
        err: rt.zeros(4)?,
        groups: Cell::new(groups),
        syncs,
        bar_base: Cell::new(0),
    }))
}

enum GpuMixer {    RgLru {
        in_q: ClMem, in_s: ClMem, conv_w: ClMem, conv_b: ClMem,
        dt1_q: ClMem, dt1_s: ClMem, dt1_b: ClMem,
        dt2_q: ClMem, dt2_s: ClMem, dt2_b: ClMem,
        log_rate: ClMem, out_q: ClMem, out_s: ClMem,
        h_state: ClMem, c_state: ClMem,
    },
    DeltaNet {
        qkv_q: ClMem, qkv_s: ClMem, conv_w: ClMem, conv_b: ClMem,
        alpha_w: ClMem, alpha_b: ClMem, beta_w: ClMem, beta_b: ClMem,
        gate_q: ClMem, gate_s: ClMem, out_norm_w: ClMem, out_q: ClMem, out_s: ClMem,
        s_state: ClMem, c_state: ClMem,
    },
    LocalAttn {
        qkv_q: ClMem, qkv_s: ClMem, qn_w: ClMem, kn_w: ClMem, out_q: ClMem, out_s: ClMem,
        k_cache: ClMem, v_cache: ClMem, w_win: usize,
    },
    GqaAttn {
        q_q: ClMem, q_s: ClMem, q_b: Option<ClMem>,
        k_q: ClMem, k_s: ClMem, k_b: Option<ClMem>,
        v_q: ClMem, v_s: ClMem, v_b: Option<ClMem>,
        out_q: ClMem, out_s: ClMem,
        k_cache: ClMem, v_cache: ClMem, max_ctx: usize,
    },
}

struct GpuLayer {
    m_norm: ClMem,
    mixer: GpuMixer,
    f_norm: ClMem,
    router_w: ClMem,
    exp_bias: ClMem,
    sh_up_q: ClMem, sh_up_s: ClMem, sh_dn_q: ClMem, sh_dn_s: ClMem,
    w_up_q: ClMem, w_up_s: ClMem, w_dn_q: ClMem, w_dn_s: ClMem,
}

/// 100% Full-GPU Resident Fused OpenCL Engine (~55 fused kernels/token, 0 PCIe sync between layers).
pub struct GpuResidentEngine<'a> {
    pub cart: &'a DwcCartridge,
    pub device_name: String,
    pub vram_mib: u64,
    rt: ClRuntime,
    k: Kernels,
    emb_q: ClMem, emb_s: ClMem, norm_w: ClMem, head_q: ClMem, head_s: ClMem,
    cos_tab: ClMem, sin_tab: ClMem, dummy_bias: ClMem,
    no_rope_layers: Vec<bool>, cos_id: Option<ClMem>, sin_id: Option<ClMem>,
    layers: Vec<GpuLayer>,
    // Single-token scratch
    x: ClMem, z: ClMem,
    vg: ClMem, dt1: ClMem, y_rg: ClMem,
    qkv: ClMem, k_buf: ClMem, v_buf: ClMem, gate: ClMem, y_in: ClMem,
    sh_mid: ClMem, ex_m0: ClMem, ex_m1: ClMem,
    route_idx: ClMem, route_prob: ClMem,
    logits: ClMem, top_tok: ClMem,
    // Batched-prefill scratch, `batch_cap` token rows each (0 = the model takes the token-by-token path)
    b_toks: ClMem, bx: ClMem, bz: ClMem, bq: ClMem, bk: ClMem, bv: ClMem, by_in: ClMem,
    b_up: ClMem, b_mid: ClMem, b_dt1: ClMem, b_gate: ClMem, b_alpha: ClMem, b_beta: ClMem, bsh_mid: ClMem, bsh_out: ClMem,
    b_ridx: ClMem, b_rprob: ClMem, b_rows: ClMem, b_counts: ClMem, bex_up: ClMem, bex_mid: ClMem, bex_out: ClMem,
    /// `batch_cap` rows of int8 activations (and per-32 scales) for `gemm_mma`.
    bxq: ClMem, bxs: ClMem,
    batch_cap: usize,
    /// Positions every GQA layer's KV cache holds (0: no GQA layers, no limit); see `gqa_capacity`.
    kv_cap: usize,
    /// Tokens run since the last `reset_state` (the position of the next one).
    gqa_pos: Cell<usize>,
    one: Option<OneLaunch>,
    hyb: Option<HybLaunch>,
    /// Pinned 4-slot ring `decode_greedy` reads token ids into.
    tok_ring: *mut c_int,
    /// `one` passed the start-up self-test.
    one_on: Cell<bool>,
    /// Batched GEMMs use int8 activations and dot products (`gemm_q8x`, NVIDIA, after a self-test).
    q8x_on: Cell<bool>,
    /// ... on tensor cores (`gemm_mma`, bit-identical to `gemm_q8x`, after a self-test).
    mma_on: Cell<bool>,
}

impl<'a> GpuResidentEngine<'a> {
    pub fn new(cart: &'a DwcCartridge, device_index: usize) -> Result<Self, String> {
        if cart.header.config.num_experts > 128 {
            return Err("GpuResidentEngine supports up to 128 experts".into());
        }
        if cart.header.quant_mode > 1 {
            return Err("GpuResidentEngine supports INT8 (quant_mode=0) and Q4_0 (quant_mode=1) cartridges".into());
        }
        let cfg = &cart.header.config;
        let gqa_only = !cfg.layer_types.is_empty() && cfg.layer_types.iter().all(|&t| t == 3);
        let hyb_only = !cfg.layer_types.is_empty() && cfg.layer_types.iter().all(|&t| t <= 2);
        let build_opts = if gqa_only {
            "-cl-fast-relaxed-math -D ARCHIPIELAGO_GQA_ONLY"
        } else if hyb_only {
            "-cl-fast-relaxed-math -D ARCHIPIELAGO_HYB_ONLY"
        } else {
            "-cl-fast-relaxed-math"
        };
        let mut rt = ClRuntime::new(device_index, RESIDENT_CL_SRC, build_opts)?;
        let mut k = Kernels::load(&mut rt, cart.header.quant_mode == 1, gqa_only, hyb_only)?;
        // Compile gqa_token in its own cached program with an explicit register cap on NVIDIA so
        // persistent decode keeps 2-3 blocks/SM resident while gemm_mma64 keeps unlimited registers!
        if gqa_only && cart.header.quant_mode == 1 && rt.info.vendor.contains("NVIDIA") {
            let max_regs = std::env::var("ARCHIPIELAGO_GQA_REGS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(128);
            let tok_opts = format!("-cl-fast-relaxed-math -D ARCHIPIELAGO_GQA_ONLY -D ARCHIPIELAGO_GQA_Q4_DP4A -cl-nv-maxrregcount={max_regs}");
            k.token = rt.extra_kernel(RESIDENT_CL_SRC, &tok_opts, "gqa_token")?;
        }
        let d = cfg.d_model;
        let inner = cfg.delta_heads * cfg.delta_head_dim;
        let ahd = d / cfg.attn_heads;
        let half = ahd / 2;
        // Dense GQA models decode in one launch per token (see OneLaunch); compute eligibility first so
        // models that skip the packed second weight copy (e.g. 3B with h_shared > 5120) don't double-count VRAM.
        let n_kv = cfg.delta_heads.max(1);
        let one_shape = cfg.num_experts == 0
            && cfg.n_layers > 0
            && cfg.layer_types.iter().all(|&t| t == 3)
            && d % 32 == 0 && cfg.h_shared % 32 == 0
            && d <= 5120 && cfg.h_shared <= 5120
            && ahd <= 128 && ahd % 4 == 0 && cfg.attn_heads % n_kv == 0 && cfg.attn_heads * ahd == d
            && rt.info.compute_units > 0
            && std::env::var("ARCHIPIELAGO_MULTI_LAUNCH").is_err();
        let weight_budget = if one_shape { 2 * cart.file_size() as u64 } else { cart.file_size() as u64 };
        let kv_cap = gqa_capacity(cfg, rt.info.vram_mib, weight_budget);
        let max_w = cfg.local_windows.iter().copied().max().unwrap_or(512).max(16).max(kv_cap);
        let rope_theta = cart
            .tensor_f32("rope.theta")
            .ok()
            .and_then(|s| s.first().copied())
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or_else(|| if cfg.pos_mode == 2 { 1_000_000.0f32 } else { 10_000.0f32 });
        let mut cos_v = vec![0.0f32; max_w * half];
        let mut sin_v = vec![0.0f32; max_w * half];
        for dist in 0..max_w {
            for j in 0..half {
                let ang = (dist as f32) * rope_theta.powf(-(2.0 * (j as f32)) / (ahd as f32));
                cos_v[dist * half + j] = ang.cos();
                sin_v[dist * half + j] = ang.sin();
            }
        }

        let r = &mut rt;
        let emb_q = r.upload(cart.tensor_u8("emb.q")?)?;
        let emb_s = r.upload_f32(cart.tensor_f32("emb.s")?)?;
        let norm_w = r.upload_f32(cart.tensor_f32("norm.w")?)?;
        let head_q = r.upload(cart.tensor_u8("head.q")?)?;
        let head_s = r.upload_f32(cart.tensor_f32("head.s")?)?;
        let cos_tab = r.upload_f32(&cos_v)?;
        let sin_tab = r.upload_f32(&sin_v)?;
        let no_rope_layers: Vec<bool> = cart
            .tensor_f32("no_rope.mask")
            .ok()
            .filter(|m| m.len() == cfg.n_layers)
            .map(|m| m.iter().map(|&v| v == 0.0).collect())
            .unwrap_or_default();
        let (cos_id, sin_id) = if no_rope_layers.iter().any(|&b| b) {
            (Some(r.upload_f32(&vec![1.0f32; max_w * half])?), Some(r.upload_f32(&vec![0.0f32; max_w * half])?))
        } else {
            (None, None)
        };
        let dummy_bias = r.upload_f32(&[0.0f32])?;
        // Hybrid models (RG-LRU / DeltaNet / sliding-window layers) decode with `hyb_token`; their recurrent
        // state and window caches then live in one buffer, each layer's two regions 4 KiB-aligned within it.
        let hyb_shape = cfg.n_layers > 0
            && cfg.layer_types.iter().all(|&t| t <= 2)
            && cfg.num_experts <= 128
            && r.info.compute_units > 0
            && std::env::var("ARCHIPIELAGO_MULTI_LAUNCH").is_err();
        let state_bytes = |i: usize| -> [usize; 2] {
            match cfg.layer_types[i] {
                0 => [cfg.rglru_m * 4, cfg.rglru_m * 12],
                1 => [cfg.delta_heads * cfg.delta_head_dim * cfg.delta_head_dim * 4, inner * 12],
                _ => [cfg.attn_heads * cfg.local_windows[i] * ahd * 4; 2],
            }
        };
        let st_arena = if hyb_shape {
            let (mut offs, mut total) = (Vec::with_capacity(cfg.n_layers), 0usize);
            for i in 0..cfg.n_layers {
                let [a, b] = state_bytes(i);
                let oa = total;
                let ob = oa + a.div_ceil(4096) * 4096;
                total = ob + b.max(4).div_ceil(4096) * 4096;
                offs.push([oa, ob]);
            }
            Some((r.zeros(total)?, offs))
        } else {
            None
        };
        // Layer i's state region `which` (`n` bytes): a sub-buffer of the arena, or its own buffer.
        let stz = |r: &mut ClRuntime, i: usize, which: usize, n: usize| match &st_arena {
            Some((mem, offs)) => r.sub_buffer(*mem, offs[i][which], n),
            None => r.zeros(n),
        };
        let kv_all = if one_shape {
            let stride = (n_kv * kv_cap * ahd * 2).div_ceil(4096) * 4096;
            // Not zeroed: attention only reads positions already written.
            Some((r.alloc(cfg.n_layers * stride)?, r.alloc(cfg.n_layers * stride)?, stride))
        } else {
            None
        };
        let has_moe = cfg.num_experts > 0;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            // Per-layer tensor uploads: q = quantized bytes, f = f32, of = optional f32 (biases).
            let q = |r: &mut ClRuntime, s: &str| r.upload(cart.tensor_u8(&format!("L{i}.{s}"))?);
            let f = |r: &mut ClRuntime, s: &str| r.upload_f32(cart.tensor_f32(&format!("L{i}.{s}"))?);
            let of = |r: &mut ClRuntime, s: &str| cart.tensor_f32(&format!("L{i}.{s}")).ok().map(|t| r.upload_f32(t)).transpose();
            let mixer = match cfg.layer_types[i] {
                0 => GpuMixer::RgLru {
                    in_q: q(r, "in.q")?, in_s: f(r, "in.s")?, conv_w: f(r, "conv_w")?, conv_b: f(r, "conv_b")?,
                    dt1_q: q(r, "dt1.q")?, dt1_s: f(r, "dt1.s")?, dt1_b: f(r, "dt1_b")?,
                    dt2_q: q(r, "dt2.q")?, dt2_s: f(r, "dt2.s")?, dt2_b: f(r, "dt2_b")?,
                    log_rate: f(r, "log_rate")?, out_q: q(r, "out.q")?, out_s: f(r, "out.s")?,
                    h_state: stz(r, i, 0, cfg.rglru_m * 4)?, c_state: stz(r, i, 1, cfg.rglru_m * 3 * 4)?,
                },
                1 => GpuMixer::DeltaNet {
                    qkv_q: q(r, "qkv.q")?, qkv_s: f(r, "qkv.s")?, conv_w: f(r, "conv_w")?, conv_b: f(r, "conv_b")?,
                    alpha_w: f(r, "alpha_w")?, alpha_b: f(r, "alpha_b")?, beta_w: f(r, "beta_w")?, beta_b: f(r, "beta_b")?,
                    gate_q: q(r, "gate.q")?, gate_s: f(r, "gate.s")?, out_norm_w: f(r, "out_norm_w")?,
                    out_q: q(r, "out.q")?, out_s: f(r, "out.s")?,
                    s_state: stz(r, i, 0, cfg.delta_heads * cfg.delta_head_dim * cfg.delta_head_dim * 4)?,
                    c_state: stz(r, i, 1, inner * 3 * 4)?,
                },
                2 => {
                    let w_win = cfg.local_windows[i];
                    GpuMixer::LocalAttn {
                        qkv_q: q(r, "qkv.q")?, qkv_s: f(r, "qkv.s")?, qn_w: f(r, "qn_w")?, kn_w: f(r, "kn_w")?,
                        out_q: q(r, "out.q")?, out_s: f(r, "out.s")?,
                        k_cache: stz(r, i, 0, cfg.attn_heads * w_win * ahd * 4)?,
                        v_cache: stz(r, i, 1, cfg.attn_heads * w_win * ahd * 4)?,
                        w_win,
                    }
                }
                3 => {
                    let max_ctx = kv_cap;
                    let kv_bytes = cfg.delta_heads.max(1) * max_ctx * ahd * 2; // FP16 KV cache
                    let (k_cache, v_cache) = match kv_all {
                        Some((ka, va, stride)) => (r.sub_buffer(ka, i * stride, kv_bytes)?, r.sub_buffer(va, i * stride, kv_bytes)?),
                        None => (r.alloc(kv_bytes)?, r.alloc(kv_bytes)?),
                    };
                    GpuMixer::GqaAttn {
                        q_q: q(r, "q.q")?, q_s: f(r, "q.s")?, q_b: of(r, "q.b")?,
                        k_q: q(r, "k.q")?, k_s: f(r, "k.s")?, k_b: of(r, "k.b")?,
                        v_q: q(r, "v.q")?, v_s: f(r, "v.s")?, v_b: of(r, "v.b")?,
                        out_q: q(r, "out.q")?, out_s: f(r, "out.s")?,
                        k_cache, v_cache,
                        max_ctx,
                    }
                }
                other => return Err(format!("Unknown layer type {other}")),
            };
            let moe_q = |r: &mut ClRuntime, s: &str| if has_moe { q(r, s) } else { Ok(dummy_bias) };
            let moe_f = |r: &mut ClRuntime, s: &str| if has_moe { f(r, s) } else { Ok(dummy_bias) };
            layers.push(GpuLayer {
                m_norm: f(r, "m_norm")?,
                mixer,
                f_norm: f(r, "f_norm")?,
                router_w: moe_f(r, "router_w")?,
                exp_bias: moe_f(r, "exp_bias")?,
                sh_up_q: q(r, "sh_up.q")?, sh_up_s: f(r, "sh_up.s")?, sh_dn_q: q(r, "sh_dn.q")?, sh_dn_s: f(r, "sh_dn.s")?,
                w_up_q: moe_q(r, "w_up.q")?, w_up_s: moe_f(r, "w_up.s")?, w_dn_q: moe_q(r, "w_dn.q")?, w_dn_s: moe_f(r, "w_dn.s")?,
            });
        }

        let tok_ring = rt.pinned(4 * std::mem::size_of::<c_int>())? as *mut c_int;
        let one = match kv_all {
            Some((k_all, v_all, stride)) => pack_one_launch(&mut rt, cart, k_all, v_all, stride, kv_cap)?,
            None => None,
        };
        let hyb = match st_arena {
            Some((st, offs)) => pack_hybrid(&mut rt, cart, st, &offs)?,
            None => None,
        };

        // f32 scratch buffer of `n` elements (at least one).
        let mut buf = |n: usize| rt.zeros(n.max(1) * 4);
        let (m_rg, h_sh, h_ex, n_exp) = (cfg.rglru_m, cfg.h_shared, cfg.h_expert, cfg.num_experts);
        let gqa_kv_dim = cfg.delta_heads.max(1) * ahd;
        // Batched prefill needs every GEMM depth to be a multiple of the 32-wide tile and the per-head
        // kernels' local-memory limits; any other shape keeps the token-by-token path.
        let k32 = |k: usize| k % 32 == 0;
        let layers_batchable = cfg.layer_types.iter().enumerate().all(|(i, &t)| match t {
            0 => k32(m_rg) && k32(cfg.rglru_r),
            1 => k32(inner) && cfg.delta_head_dim <= 64,
            2 => ahd <= 64 && (1..=512).contains(&cfg.local_windows[i]),
            3 => ahd <= 128,
            _ => false,
        });
        let ffn_batchable = k32(h_sh) && (!has_moe || (k32(h_ex) && n_exp <= 128));
        let batch_cap = if k32(d) && layers_batchable && ffn_batchable { BATCH } else { 0 };
        let cap = batch_cap;
        let moe_cap = if has_moe { cap } else { 0 };
        let k_max = d.max(m_rg).max(cfg.rglru_r).max(inner).max(h_sh);

        let mut eng = Self {
            x: buf(d)?, z: buf(d)?,
            vg: buf(2 * m_rg)?, dt1: buf(cfg.rglru_r)?, y_rg: buf(m_rg)?,
            qkv: buf((3 * inner).max(3 * d))?, k_buf: buf(gqa_kv_dim)?, v_buf: buf(gqa_kv_dim)?,
            gate: buf(inner)?, y_in: buf(inner.max(d))?,
            sh_mid: buf(h_sh)?, ex_m0: buf(cfg.h_expert)?, ex_m1: buf(cfg.h_expert)?,
            route_idx: buf(2)?, route_prob: buf(2)?,
            logits: buf(cfg.vocab_size)?, top_tok: buf(1)?,
            b_toks: buf(cap)?, bx: buf(cap * d)?, bz: buf(cap * d)?, bq: buf(cap * d)?,
            bk: buf(cap * gqa_kv_dim.max(d))?, bv: buf(cap * gqa_kv_dim)?, by_in: buf(cap * d.max(m_rg).max(inner))?,
            b_up: buf(cap * (2 * m_rg).max(3 * inner).max(3 * d).max(2 * h_sh))?,
            b_mid: buf(cap * m_rg.max(inner))?, b_dt1: buf(cap * cfg.rglru_r)?, b_gate: buf(cap * m_rg.max(inner))?,
            b_alpha: buf(cap * cfg.delta_heads)?, b_beta: buf(cap * cfg.delta_heads)?,
            bsh_mid: buf(cap * h_sh)?, bsh_out: buf(cap * d)?,
            b_ridx: buf(moe_cap * 2)?, b_rprob: buf(moe_cap * 2)?, b_rows: buf(moe_cap * n_exp)?, b_counts: buf(n_exp)?,
            bex_up: buf(moe_cap * 4 * h_ex)?, bex_mid: buf(moe_cap * 2 * h_ex)?, bex_out: buf(moe_cap * 2 * d)?,
            bxq: buf(cap * k_max / 4)?, bxs: buf(cap * k_max / 32)?,
            batch_cap,
            kv_cap,
            gqa_pos: Cell::new(0),
            one, hyb, one_on: Cell::new(false), q8x_on: Cell::new(false), mma_on: Cell::new(false),
            tok_ring,
            device_name: rt.info.name.clone(),
            vram_mib: rt.info.vram_mib,
            cart, k, emb_q, emb_s, norm_w, head_q, head_s, cos_tab, sin_tab, dummy_bias,
            no_rope_layers, cos_id, sin_id, layers, rt,
        };
        if eng.rt.info.vendor.contains("NVIDIA") && std::env::var("ARCHIPIELAGO_GPU_FP32_PREFILL").is_err() {
            let (q8x, mma) = eng.gemm_q8x_selftest().unwrap_or((false, false));
            eng.q8x_on.set(q8x);
            eng.mma_on.set(q8x && mma);
        }
        if eng.one.is_some() || eng.hyb.is_some() {
            let ok = match &eng.hyb {
                Some(h) => {
                    let cu = eng.rt.info.compute_units as usize;
                    let pinned = std::env::var("ARCHIPIELAGO_HYB_GROUPS").ok().and_then(|v| v.parse::<usize>().ok()).map(|n| n.clamp(1, 16));
                    let tries: Vec<usize> = pinned.map_or(HY_PER_CU.to_vec(), |n| vec![n]);
                    tries.into_iter().any(|per_cu| {
                        h.groups.set(cu * per_cu);
                        // A failed try leaves the barrier counter anywhere: start each one from zero.
                        eng.rt.write(h.bar, true, &[0i32]);
                        h.bar_base.set(0);
                        eng.one_launch_selftest()
                    })
                }
                None => eng.one_launch_selftest(),
            };
            eng.one_on.set(ok);
            eng.reset_state();
        }
        eng.rt.finish();
        Ok(eng)
    }


    /// Clears every recurrent state; attention caches are invalidated by rewinding the token counter.
    pub fn reset_state(&self) {
        self.gqa_pos.set(0);
        let cfg = &self.cart.header.config;
        let inner = cfg.delta_heads * cfg.delta_head_dim;
        let s_bytes = inner * cfg.delta_head_dim * 4;
        let zeros = vec![0u8; s_bytes.max(inner * 12).max(cfg.rglru_m * 12)];
        let clear = |mem: ClMem, n: usize| self.rt.write(mem, false, &zeros[..n]);
        for lw in &self.layers {
            match &lw.mixer {
                GpuMixer::RgLru { h_state, c_state, .. } => {
                    clear(*h_state, cfg.rglru_m * 4);
                    clear(*c_state, cfg.rglru_m * 12);
                }
                GpuMixer::DeltaNet { s_state, c_state, .. } => {
                    clear(*s_state, s_bytes);
                    clear(*c_state, inner * 12);
                }
                GpuMixer::LocalAttn { .. } | GpuMixer::GqaAttn { .. } => {}
            }
        }
        self.rt.finish();
    }
    #[inline(always)]
    unsafe fn run(&self, k: ClKernel, args: &[&dyn KernelArg], global: usize, local: Option<usize>) {
        let local = local.map(|l| [l]);
        let _ = self.rt.launch(k, args, &[global], local.as_ref().map(|l| &l[..]));
    }

    #[inline(always)]
    /// Whether `gemm_mma` handles inputs of width `k`; producers of such inputs then quantize them as they write
    /// them (`rmsnorm`, attention, SwiGLU), and the GEMM that follows reuses `bxq` instead of quantizing again.
    fn q8_fused(&self, k: usize) -> bool {
        self.mma_on.get() && k % 128 == 0
    }

    #[inline(always)]
    unsafe fn run_rmsnorm_batch(&self, w: ClMem, b_len: usize) {
        let d = self.cart.header.config.d_model;
        let q8 = self.q8_fused(d);
        self.run(self.k.rmsnorm_batch, &[&self.bx, &w, &self.bz, &b_len, &d, &self.bxq, &self.bxs, &q8], b_len * 128, Some(128));
    }

    /// Up to three projections of the same `k`-long input in one launch, RMS-normed on the fly by `norm`
    /// (and the normed vector stored in `z_out`, if given).
    unsafe fn run_gemv_multi(&self, x: ClMem, norm: Option<ClMem>, z_out: Option<ClMem>, k: usize, projs: &[Proj]) {
        let none = Proj { q: self.dummy_bias, s: self.dummy_bias, bias: None, y: self.dummy_bias, m: 0, flags: 0 };
        let p: [Proj; 3] = std::array::from_fn(|i| projs.get(i).copied().unwrap_or(none));
        let b: [ClMem; 3] = std::array::from_fn(|i| p[i].bias.unwrap_or(self.dummy_bias));
        let f: [c_int; 3] = std::array::from_fn(|i| p[i].flags | p[i].bias.is_some() as c_int);
        let (nw, z, q4) = (norm.unwrap_or(self.dummy_bias), z_out.unwrap_or(self.dummy_bias), self.cart.header.quant_mode == 1);
        if q4 && z_out.is_none() && self.one.is_none() && self.hyb.is_none() && self.q8x_on.get() && self.rt.info.vendor.contains("NVIDIA") && k % 32 == 0 && self.batch_cap > 0 {
            let use_norm = norm.is_some();
            self.run(self.k.rmsnorm_q8_1tok, &[&x, &nw, &use_norm, &self.bxq, &self.bxs, &k], 256, Some(256));
            let args: [&dyn KernelArg; 21] = [
                &self.bxq, &self.bxs, &k,
                &p[0].q, &p[0].s, &b[0], &p[0].y, &p[0].m, &f[0],
                &p[1].q, &p[1].s, &b[1], &p[1].y, &p[1].m, &f[1],
                &p[2].q, &p[2].s, &b[2], &p[2].y, &p[2].m, &f[2],
            ];
            self.run(self.k.gemv_multi_dp4a, &args, p.iter().map(|p| (p.m + 31) / 32 * 256).sum(), Some(256));
            return;
        }
        let args: [&dyn KernelArg; 25] = [
            &x, &nw, &norm.is_some(), &z, &z_out.is_some(), &k, &q4,
            &p[0].q, &p[0].s, &b[0], &p[0].y, &p[0].m, &f[0],
            &p[1].q, &p[1].s, &b[1], &p[1].y, &p[1].m, &f[1],
            &p[2].q, &p[2].s, &b[2], &p[2].y, &p[2].m, &f[2],
        ];
        self.run(self.k.gemv_multi, &args, p.iter().map(|p| groups4(p.m)).sum(), Some(64));
    }
    /// Y[n_tok,m] (+)= X[n_tok,k]·Wᵀ: `gemm_q8x` / `gemm_wide` (64x64 tiles) when m % 64 == 0, else 32x32 tiles.
    #[inline(always)]
    unsafe fn run_gemm_tiled(&self, q: ClMem, s: ClMem, bias: Option<ClMem>, add_res: bool, x: ClMem, y: ClMem, m: usize, n_tok: usize, k: usize) {
        self.run_gemm(q, s, bias, add_res, x, y, m, n_tok, k, true);
    }

    /// `run_gemm_tiled`; with `quantize` false, `gemm_mma` reuses the int8 activations of the previous call,
    /// which must have had the same `x`, `n_tok` and `k`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_gemm(&self, q: ClMem, s: ClMem, bias: Option<ClMem>, add_res: bool, x: ClMem, y: ClMem, m: usize, n_tok: usize, k: usize, quantize: bool) {
        let (b, hb, none) = (bias.unwrap_or(self.dummy_bias), bias.is_some(), self.dummy_bias);
        if self.mma_on.get() && m % 32 == 0 && k % 128 == 0 {
            let q4 = self.cart.header.quant_mode == 1;
            if quantize {
                self.run(self.k.quant_q8, &[&x, &self.bxq, &self.bxs, &n_tok, &k], n_tok * k / 32, None);
            }
            let args: [&dyn KernelArg; 12] = [&q, &s, &b, &hb, &add_res, &self.bxq, &self.bxs, &y, &m, &n_tok, &k, &q4];
            if m % 64 == 0 && (m / 64) * n_tok.div_ceil(128) >= 20 {
                let _ = self.rt.launch(self.k.gemm_mma64, &args, &[n_tok.div_ceil(128) * 128, m / 64], Some(&[128, 1]));
            } else {
                let _ = self.rt.launch(self.k.gemm_mma, &args, &[n_tok.div_ceil(128) * 128, m / 32], Some(&[128, 1]));
            }
            return;
        }
        if m % 64 == 0 {
            let q4 = self.cart.header.quant_mode == 1;
            let args: [&dyn KernelArg; 11] = [&q, &s, &b, &hb, &add_res, &x, &y, &m, &n_tok, &k, &q4];
            let kern = if self.q8x_on.get() { self.k.gemm_q8x } else { self.k.gemm_wide };
            let _ = self.rt.launch(kern, &args, &[n_tok.div_ceil(64) * 256, m / 64], Some(&[256, 1]));
            return;
        }
        let global = [((n_tok + 31) / 32) * 16, ((m + 31) / 32) * 16, 1];
        let args: [&dyn KernelArg; 16] = [&q, &s, &b, &hb, &add_res, &x, &y, &m, &n_tok, &k, &none, &none, &0, &0, &0, &0];
        let _ = self.rt.launch(self.k.gemm_tiled, &args, &global, Some(&[16, 16, 1]));
    }

    /// Per-expert GEMM over the rows bucketed in `b_rows`/`b_counts`: expert e computes
    /// `y[r] = W_e · x[r >> x_shift]` for each bucketed slot row r (at most `n_tok` per expert).
    unsafe fn run_gemm_grouped(&self, q: ClMem, s: ClMem, strides: (usize, usize), x_shift: usize, x: ClMem, y: ClMem, m: usize, n_tok: usize, k: usize) {
        let (none, no) = (self.dummy_bias, false);
        let global = [((n_tok + 31) / 32) * 16, ((m + 31) / 32) * 16, self.cart.header.config.num_experts];
        let args: [&dyn KernelArg; 16] = [
            &q, &s, &none, &no, &no, &x, &y, &m, &n_tok, &k, &self.b_rows, &self.b_counts, &self.batch_cap, &x_shift, &strides.0, &strides.1,
        ];
        let _ = self.rt.launch(self.k.gemm_tiled, &args, &global, Some(&[16, 16, 1]));
    }

    /// Byte and scale strides between consecutive experts' (up, down) weight blocks.
    fn expert_strides(&self) -> ((usize, usize), (usize, usize)) {
        let cfg = &self.cart.header.config;
        let (d, h_ex) = (cfg.d_model, cfg.h_expert);
        if self.cart.header.quant_mode == 1 {
            ((2 * h_ex * (d / 32) * 16, 2 * h_ex * (d / 32)), (d * (h_ex / 32) * 16, d * (h_ex / 32)))
        } else {
            ((2 * h_ex * d, 2 * h_ex), (d * h_ex, d))
        }
    }

    /// Final norm + LM head of the hidden state in `x` into `logits`.
    unsafe fn head(&self) {
        let cfg = &self.cart.header.config;
        self.run_gemv_multi(self.x, Some(self.norm_w), None, cfg.d_model, &[proj(self.head_q, self.head_s, self.logits, cfg.vocab_size)]);
    }

    /// `head` + on-device argmax into `top_tok`.
    unsafe fn head_argmax(&self) {
        let vocab = self.cart.header.config.vocab_size;
        self.head();
        self.run(self.k.argmax, &[&self.logits, &self.top_tok, &vocab], 256, Some(256));
    }

    /// `head` + on-device argmax; only the winning id crosses PCIe.
    unsafe fn logits_argmax(&self) -> usize {
        self.head_argmax();
        let mut out: [c_int; 1] = [0];
        self.rt.read(self.top_tok, &mut out);
        out[0].max(0) as usize
    }

    /// Positions the GPU KV cache of the GQA layers holds: the longest sequence (prompt plus generated tokens)
    /// between two `reset_state` calls. `None` when the model has no GQA layers (recurrent and sliding-window
    /// state has no length limit).
    pub fn max_context(&self) -> Option<usize> {
        (self.kv_cap > 0).then_some(self.kv_cap)
    }

    /// Tokens that can still run before the GQA KV cache is full (`usize::MAX` without GQA layers).
    pub fn context_room(&self) -> usize {
        if self.kv_cap == 0 {
            usize::MAX
        } else {
            self.kv_cap.saturating_sub(self.gqa_pos.get())
        }
    }

    /// Err, before anything runs, when `n` more tokens would not fit in the GQA KV cache.
    fn check_room(&self, n: usize) -> Result<(), String> {
        if n <= self.context_room() {
            return Ok(());
        }
        Err(format!(
            "context too long for the GPU KV cache: {} tokens so far + {n} new > {} positions (ARCHIPIELAGO_GPU_CTX sets the size)",
            self.gqa_pos.get(),
            self.kv_cap
        ))
    }

    /// Greedy decoding that continues from the last argmax still on the device (the token returned by
    /// `prefill_tokens_argmax` or `step_token_argmax` with `compute_logits`): each step embeds the
    /// previous argmax straight from VRAM, and token i+1 is enqueued before token i is read back, so the
    /// GPU never idles waiting for the host. Calls `on_token` for each new token until it returns false or
    /// `max` tokens were produced. One token is computed past the last accepted one, so call
    /// `reset_state` before reusing the engine for another sequence.
    ///
    /// Returns Err when the GQA KV cache fills up first: the tokens that fit were passed to `on_token`.
    pub fn decode_greedy(&self, max: usize, on_token: &mut dyn FnMut(usize) -> bool) -> Result<(), String> {
        // Token i lands in ring slot i % 4, pinned so the copy overlaps the next token's work; with one token
        // in flight a slot is rewritten only after its value was taken.
        let ring = self.tok_ring;
        let wanted = max;
        let max = max.min(self.context_room());
        let mut events = Vec::with_capacity(max);
        let mut stopped = false;
        unsafe {
            let enqueue = |i: usize| {
                if self.one_on.get() {
                    self.one_token(-1, 1);
                } else {
                    self.step_dev(-1);
                    self.head_argmax();
                }
                self.rt.read_async(self.top_tok, ring.add(i % 4), 1)
            };
            if max > 0 {
                events.push(enqueue(0));
            }
            let mut stop = max;
            for i in 0..max {
                if i + 1 < max {
                    events.push(enqueue(i + 1));
                }
                self.rt.wait(events[i]);
                if !on_token(std::ptr::read_volatile(ring.add(i % 4)).max(0) as usize) {
                    stop = i + 1;
                    stopped = true;
                    break;
                }
            }
            for &ev in &events[stop.min(events.len())..] {
                self.rt.wait(ev);
            }
        }
        if !stopped && max < wanted {
            return Err(format!("GPU KV cache full after {} positions: generation stopped", self.kv_cap));
        }
        Ok(())
    }

    /// Runs one token and returns the greedy next token (`compute_logits`) or 0; Err when the GQA KV cache is full.
    pub fn step_token_argmax(&self, tok_id: usize, compute_logits: bool) -> Result<usize, String> {
        self.check_room(1)?;
        unsafe {
            if !compute_logits {
                self.step(tok_id);
                return Ok(0);
            }
            if self.one_on.get() {
                self.one_token(tok_id as c_int, 1);
                let mut out: [c_int; 1] = [0];
                self.rt.read(self.top_tok, &mut out);
                return Ok(out[0].max(0) as usize);
            }
            self.step(tok_id);
            Ok(self.logits_argmax())
        }
    }

    /// Runs one token and copies the next-token logits into `logits` (`vocab_size` floats); Err when the GQA KV
    /// cache is full.
    pub fn step_token_logits(&self, tok_id: usize, logits: &mut [f32]) -> Result<(), String> {
        self.check_room(1)?;
        unsafe {
            if self.one_on.get() {
                self.one_token(tok_id as c_int, 2);
            } else {
                self.step(tok_id);
                self.head();
            }
        }
        self.read_logits(logits);
        Ok(())
    }

    /// One `hyb_token` launch: token `tok` (or the argmax in `top_tok` when negative) through every layer of a
    /// hybrid model, plus the LM head and argmax when `do_head`.
    unsafe fn hyb_token(&self, tok: c_int, do_head: bool) {
        let Some(h) = &self.hyb else { return };
        let cfg = &self.cart.header.config;
        let syncs = h.syncs + do_head as usize;
        let mut base = h.bar_base.get();
        if base + syncs * h.groups.get() > 1 << 30 {
            self.rt.write(h.bar, true, &[0i32]);
            base = 0;
        }
        let n = self.gqa_pos.get();
        let q4 = self.cart.header.quant_mode == 1;
        let ((up_qs, up_ss), (dn_qs, dn_ss)) = self.expert_strides();
        let is_rel = cfg.pos_mode == 0;
        let groups = h.groups.get();
        let args: [&dyn KernelArg; 51] = [
            &self.emb_q, &self.emb_s, &tok, &self.top_tok, &h.wq, &h.wf, &h.st, &h.offs, &self.cos_tab, &self.sin_tab,
            &self.norm_w, &self.head_q, &self.head_s,
            &self.x, &self.z, &self.vg, &self.dt1, &self.y_rg, &self.qkv, &self.gate, &self.y_in,
            &self.sh_mid, &self.ex_m0, &self.ex_m1, &self.route_idx, &self.route_prob, &self.logits, &h.part_v, &h.part_i, &h.bar, &base, &h.err,
            &cfg.n_layers, &cfg.d_model, &cfg.rglru_m, &cfg.rglru_r, &cfg.delta_heads, &cfg.delta_head_dim, &cfg.attn_heads,
            &cfg.h_shared, &cfg.h_expert, &cfg.num_experts, &up_qs, &up_ss, &dn_qs, &dn_ss, &cfg.vocab_size, &q4, &n, &is_rel, &do_head,
        ];
        let _ = self.rt.launch(self.k.hyb, &args, &[groups * 64], Some(&[64]));
        h.bar_base.set(base + syncs * groups);
        self.gqa_pos.set(n + 1);
    }

    /// The one-launch decode kernel for this model: `gqa_token` (dense GQA) or `hyb_token` (hybrid).
    /// `do_head`: 0 = skip LM head, 1 = fused greedy argmax only, 2 = write logits + argmax.
    unsafe fn one_token(&self, tok: c_int, do_head: c_int) {
        if self.hyb.is_some() {
            return self.hyb_token(tok, do_head != 0);
        }
        self.gqa_one_token(tok, do_head);
    }

    /// One `gqa_token` launch: token `tok` (or the argmax in `top_tok` when negative) through every layer,
    /// plus the LM head and argmax when `do_head > 0` (`1` = argmax only, `2` = logits + argmax).
    unsafe fn gqa_one_token(&self, tok: c_int, do_head: c_int) {
        let Some(one) = &self.one else { return };
        let cfg = &self.cart.header.config;
        let (l, d, n_q, n_kv) = (cfg.n_layers, cfg.d_model, cfg.attn_heads, cfg.delta_heads.max(1));
        let hd = d / n_q;
        let syncs = 1 + 5 * l + if do_head > 0 { 1 } else { 0 };
        let mut base = one.bar_base.get();
        if base + syncs * one.groups > 1 << 30 {
            // In-order queue: the reset runs after every launch that still counts on the old value.
            self.rt.write(one.bar, true, &[0i32]);
            base = 0;
        }
        let n = self.gqa_pos.get();
        let kv_stride = one.kv_stride / 2; // in halves
        let q4 = self.cart.header.quant_mode == 1;
        let head_s = one.head_s_h.unwrap_or(self.head_s);
        let args: [&dyn KernelArg; 38] = [
            &self.emb_q, &self.emb_s, &tok, &self.top_tok, &one.wq, &one.wf, &one.offs,
            &one.k_all, &one.v_all, &kv_stride, &n, &one.max_ctx, &self.cos_tab, &self.sin_tab,
            &self.norm_w, &self.head_q, &head_s,
            &self.x, &self.qkv, &self.k_buf, &self.v_buf, &self.y_in, &self.sh_mid, &self.logits, &one.part_v, &one.part_i,
            &one.bar, &base, &one.err, &l, &d, &n_q, &n_kv, &hd, &cfg.h_shared, &cfg.vocab_size, &q4, &do_head,
        ];
        let _ = self.rt.launch(self.k.token, &args, &[one.groups * 256], Some(&[256]));
        one.bar_base.set(base + syncs * one.groups);
        self.gqa_pos.set(n + 1);
    }

    /// Runs two tokens through the multi-launch path and through `gqa_token` and compares the logits and the
    /// argmax; any mismatch, or a grid barrier that timed out, keeps the multi-launch path.
    fn one_launch_selftest(&self) -> bool {
        let err_mem = match (&self.one, &self.hyb) {
            (_, Some(h)) => h.err,
            (Some(one), None) => one.err,
            _ => return false,
        };
        let vocab = self.cart.header.config.vocab_size;
        let (t0, t1) = (1.min(vocab - 1), 2.min(vocab - 1));
        let (mut a, mut b) = (vec![0.0f32; vocab], vec![0.0f32; vocab]);
        let (mut err, mut top) = ([0i32], [0 as c_int]);
        unsafe {
            self.reset_state();
            self.step_dev(t0 as c_int);
            self.step_dev(t1 as c_int);
            self.head();
            self.read_logits(&mut a);
            self.reset_state();
            self.rt.write(err_mem, true, &[0i32]);
            self.one_token(t0 as c_int, 0);
            self.one_token(t1 as c_int, 2);
            self.read_logits(&mut b);
            self.rt.read(err_mem, &mut err);
            self.rt.read(self.top_tok, &mut top);
        }
        let scale = a.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        let diff = a.iter().zip(&b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        let best = b.iter().enumerate().fold(0, |bi, (i, v)| if *v > b[bi] { i } else { bi });
        let q4_dp4a = self.one.is_some() && self.cart.header.quant_mode == 1 && self.rt.info.vendor.contains("NVIDIA");
        let tol = if q4_dp4a { 4e-2 * scale } else { 1e-3 * scale };
        if std::env::var("ARCHIPIELAGO_DEBUG").is_ok() {
            eprintln!("[one_launch_selftest] err={} diff={:.5} scale={:.5} rel={:.5} top={} best={} q4_dp4a={}",
                err[0], diff, scale, diff / scale, top[0], best, q4_dp4a);
        }
        err[0] == 0 && diff.is_finite() && diff <= tol && top[0] as usize == best
    }

    /// Runs `gemm_wide`, `gemm_q8x` and `gemm_mma` on a synthetic 128x256 matrix in this cartridge's format and
    /// 200 tokens (two 128-token tiles, one partial), with bias and residual. Returns whether `gemm_q8x` agrees
    /// with `gemm_wide` to 2% of the output range, and whether `gemm_mma` equals `gemm_q8x` exactly.
    fn gemm_q8x_selftest(&mut self) -> Result<(bool, bool), String> {
        let (m, k, n) = (128usize, 256usize, 200usize);
        let q4 = self.cart.header.quant_mode == 1;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as u32
        };
        let wq: Vec<u8> = (0..if q4 { m * k / 2 } else { m * k }).map(|_| rnd() as u8).collect();
        let ws: Vec<f32> = (0..if q4 { m * k / 32 } else { m }).map(|_| 0.001 + (rnd() % 1000) as f32 * 2e-5).collect();
        let xs: Vec<f32> = (0..n * k).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
        let bias: Vec<f32> = (0..m).map(|i| i as f32 * 0.01).collect();
        let y0: Vec<f32> = (0..n * m).map(|i| (i % 7) as f32 * 0.1).collect();
        let r = &mut self.rt;
        let (q, s, b, x) = (r.upload(&wq)?, r.upload_f32(&ws)?, r.upload_f32(&bias)?, r.upload_f32(&xs)?);
        let ys = [r.upload_f32(&y0)?, r.upload_f32(&y0)?, r.upload_f32(&y0)?];
        let wide = [n.div_ceil(64) * 256, m / 64];
        let (xq, xs) = (r.zeros(n * k)?, r.zeros(n * k / 8)?);
        let mut out = vec![vec![0.0f32; n * m]; 3];
        // SAFETY: every buffer is sized for the (m, k, n) shapes passed with it.
        unsafe {
            for (i, kern) in [self.k.gemm_wide, self.k.gemm_q8x].into_iter().enumerate() {
                let args: [&dyn KernelArg; 11] = [&q, &s, &b, &true, &true, &x, &ys[i], &m, &n, &k, &q4];
                if self.rt.launch(kern, &args, &wide, Some(&[256, 1])) != 0 {
                    return Ok((false, false));
                }
            }
            let qa: [&dyn KernelArg; 5] = [&x, &xq, &xs, &n, &k];
            let ma: [&dyn KernelArg; 12] = [&q, &s, &b, &true, &true, &xq, &xs, &ys[2], &m, &n, &k, &q4];
            let mma_ok = self.rt.launch(self.k.quant_q8, &qa, &[(n * k / 32).div_ceil(64) * 64], Some(&[64])) == 0
                && self.rt.launch(self.k.gemm_mma, &ma, &[n.div_ceil(128) * 128, m / 32], Some(&[128, 1])) == 0;
            for i in 0..3 {
                self.rt.read(ys[i], &mut out[i]);
            }
            if !mma_ok {
                out[2].clear();
            }
        }
        let scale = out[0].iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let diff = out[0].iter().zip(&out[1]).fold(0.0f32, |a, (u, v)| a.max((u - v).abs()));
        let q8x = scale > 0.0 && diff.is_finite() && diff <= 0.02 * scale;
        let mma = self.rt.info.vendor.contains("NVIDIA") && out[1] == out[2];
        Ok((q8x, mma))
    }

    /// Whether batched prefill runs on int8 tensor cores.
    pub fn tensor_core_prefill(&self) -> bool {
        self.mma_on.get()
    }
    /// Whether batched prefill uses int8 activations and dot products.
    pub fn int8_prefill(&self) -> bool {
        self.q8x_on.get()
    }
    /// Whether greedy decoding runs as one launch per token (dense GQA and hybrid models that passed the self-test).
    pub fn one_launch_decode(&self) -> bool {
        self.one_on.get()
    }

    /// Runs one token through every layer in VRAM (2-4 fused launches per mixer, 2 per FFN, no host sync),
    /// leaving its hidden state in `x`.
    unsafe fn step(&self, tok_id: usize) {
        if self.one_on.get() {
            self.one_token(tok_id as c_int, 0);
        } else {
            self.step_dev(tok_id as c_int);
        }
    }

    /// `step` for token `tok_id`, or for the argmax left in `top_tok` when `tok_id` is negative.
    unsafe fn step_dev(&self, tok_id: c_int) {
        let cfg = &self.cart.header.config;
        let d = cfg.d_model;
        let (m_rg, r_rg) = (cfg.rglru_m, cfg.rglru_r);
        let (nh, dn_hd) = (cfg.delta_heads, cfg.delta_head_dim);
        let inner = nh * dn_hd;
        let (h_sh, h_ex, n_exp) = (cfg.h_shared, cfg.h_expert, cfg.num_experts);
        let q4 = self.cart.header.quant_mode == 1;
        let ((up_q_stride, up_s_stride), (dn_q_stride, dn_s_stride)) = self.expert_strides();
        let ffn_groups = groups4(h_sh) + if n_exp > 0 { 2 * groups4(h_ex) } else { 0 };
        let n_seen = self.gqa_pos.get();
        let k = &self.k;

        {
            self.run(k.emb, &[&self.emb_q, &self.emb_s, &self.x, &tok_id, &d, &self.top_tok], d, None);

            for (li, lw) in self.layers.iter().enumerate() {
                let norm = Some(lw.m_norm);
                match &lw.mixer {
                    GpuMixer::RgLru { in_q, in_s, conv_w, conv_b, dt1_q, dt1_s, dt1_b, dt2_q, dt2_s, dt2_b, log_rate, out_q, out_s, h_state, c_state } => {
                        self.run_gemv_multi(self.x, norm, None, d, &[proj(*in_q, *in_s, self.vg, 2 * m_rg)]);
                        self.run(
                            k.rg_dt1,
                            &[&self.vg, conv_w, conv_b, c_state, dt1_q, dt1_s, dt1_b, &self.dt1, &r_rg, &m_rg, &q4],
                            groups4(r_rg),
                            Some(64),
                        );
                        self.run(
                            k.rg_dt2_rec,
                            &[&self.dt1, dt2_q, dt2_s, dt2_b, &self.vg, conv_w, conv_b, c_state, log_rate, h_state, &self.y_rg, &m_rg, &r_rg, &q4],
                            groups4(m_rg),
                            Some(64),
                        );
                        self.run_gemv_multi(self.y_rg, None, None, m_rg, &[Proj { flags: ADD, ..proj(*out_q, *out_s, self.x, d) }]);
                    }
                    GpuMixer::DeltaNet { qkv_q, qkv_s, conv_w, conv_b, alpha_w, alpha_b, beta_w, beta_b, gate_q, gate_s, out_norm_w, out_q, out_s, s_state, c_state } => {
                        self.run_gemv_multi(self.x, norm, Some(self.z), d, &[proj(*qkv_q, *qkv_s, self.qkv, 3 * inner), proj(*gate_q, *gate_s, self.gate, inner)]);
                        self.run(
                            k.dn_step,
                            &[&self.qkv, &self.z, conv_w, conv_b, c_state, alpha_w, alpha_b, beta_w, beta_b, &self.gate, out_norm_w, s_state, &self.y_in, &inner, &dn_hd, &d],
                            nh * 64,
                            Some(64),
                        );
                        self.run_gemv_multi(self.y_in, None, None, inner, &[Proj { flags: ADD, ..proj(*out_q, *out_s, self.x, d) }]);
                    }
                    GpuMixer::LocalAttn { qkv_q, qkv_s, qn_w, kn_w, out_q, out_s, k_cache, v_cache, w_win } => {
                        let hd = d / cfg.attn_heads;
                        let is_rel = cfg.pos_mode == 0;
                        let (cache_len, ring_head) = ring_pos(n_seen, *w_win);
                        self.run_gemv_multi(self.x, norm, None, d, &[proj(*qkv_q, *qkv_s, self.qkv, 3 * d)]);
                        self.run(
                            k.la_heads,
                            &[&self.qkv, qn_w, kn_w, &self.cos_tab, &self.sin_tab, k_cache, v_cache, &cache_len, &ring_head, &self.y_in, &d, &hd, w_win, &is_rel],
                            cfg.attn_heads * 256,
                            Some(256),
                        );
                        self.run_gemv_multi(self.y_in, None, None, d, &[Proj { flags: ADD, ..proj(*out_q, *out_s, self.x, d) }]);
                    }
                    GpuMixer::GqaAttn { q_q, q_s, q_b, k_q, k_s, k_b, v_q, v_s, v_b, out_q, out_s, k_cache, v_cache, max_ctx } => {
                        let (n_q, n_kv) = (cfg.attn_heads, cfg.delta_heads.max(1));
                        let hd = d / n_q;
                        let kv_dim = n_kv * hd;
                        let cur_pos = n_seen; // < max_ctx: the public entry points check the room first
                        self.run_gemv_multi(self.x, norm, None, d, &[
                            Proj { bias: *q_b, ..proj(*q_q, *q_s, self.qkv, d) },
                            Proj { bias: *k_b, ..proj(*k_q, *k_s, self.k_buf, kv_dim) },
                            Proj { bias: *v_b, ..proj(*v_q, *v_s, self.v_buf, kv_dim) },
                        ]);
                        let is_nope = self.no_rope_layers.get(li).copied().unwrap_or(false);
                        let (ct, st) = if is_nope {
                            (self.cos_id.as_ref().unwrap_or(&self.cos_tab), self.sin_id.as_ref().unwrap_or(&self.sin_tab))
                        } else {
                            (&self.cos_tab, &self.sin_tab)
                        };
                        self.run(
                            k.gqa_heads,
                            &[&self.qkv, ct, st, k_cache, v_cache, &cur_pos, &self.y_in, &n_q, &n_kv, &hd, max_ctx, &self.k_buf, &self.v_buf],
                            n_q * 256,
                            Some(256),
                        );
                        self.run_gemv_multi(self.y_in, None, None, d, &[Proj { flags: ADD, ..proj(*out_q, *out_s, self.x, d) }]);
                    }
                }

                // FFN: norm (+ router) + shared/expert up-projections in one launch, then down-projection + residual.
                if n_exp == 0 && q4 && self.one.is_none() && self.hyb.is_none() && self.q8x_on.get() && self.rt.info.vendor.contains("NVIDIA") && d % 32 == 0 && self.batch_cap > 0 {
                    self.run(k.rmsnorm_q8_1tok, &[&self.x, &lw.f_norm, &true, &self.bxq, &self.bxs, &d], 256, Some(256));
                    self.run(k.ffn_up_dp4a, &[&self.bxq, &self.bxs, &lw.sh_up_q, &lw.sh_up_s, &self.sh_mid, &h_sh, &d], (h_sh + 31) / 32 * 256, Some(256));
                } else {
                    let up_args: [&dyn KernelArg; 20] = [
                        &self.x, &lw.f_norm, &lw.router_w, &lw.exp_bias, &lw.sh_up_q, &lw.sh_up_s, &lw.w_up_q, &lw.w_up_s,
                        &up_q_stride, &up_s_stride, &self.route_idx, &self.route_prob, &self.sh_mid, &self.ex_m0, &self.ex_m1,
                        &h_sh, &h_ex, &d, &n_exp, &q4,
                    ];
                    self.run(k.ffn_up, &up_args, ffn_groups, Some(64));
                }
                if n_exp == 0 {
                    self.run_gemv_multi(self.sh_mid, None, None, h_sh, &[Proj { flags: ADD, ..proj(lw.sh_dn_q, lw.sh_dn_s, self.x, d) }]);
                } else {
                    let dn_args: [&dyn KernelArg; 16] = [
                        &lw.sh_dn_q, &lw.sh_dn_s, &lw.w_dn_q, &lw.w_dn_s, &self.route_idx, &self.route_prob, &dn_q_stride, &dn_s_stride,
                        &self.sh_mid, &self.ex_m0, &self.ex_m1, &self.x, &d, &h_sh, &h_ex, &q4,
                    ];
                    self.run(k.moe_dn, &dn_args, d * 32, Some(32));
                }
            }
            self.gqa_pos.set(n_seen + 1);
        }
    }
    /// Runs `tok_ids` through the model in chunks of `BATCH` tokens: projections as tiled GEMMs, the
    /// recurrences (RG-LRU, DeltaNet) as one in-order pass per chunk, attention and MoE routing per token in
    /// parallel. Very short prompts and shapes the batched kernels do not cover go token by token.
    /// Returns the greedy next token (`compute_logits`) or 0. Err, with nothing run, when the tokens do not fit
    /// in the GQA KV cache (see `max_context`).
    pub fn prefill_tokens_argmax(&self, tok_ids: &[usize], compute_logits: bool) -> Result<usize, String> {
        if tok_ids.is_empty() {
            return Ok(0);
        }
        self.check_room(tok_ids.len())?;
        unsafe {
            self.prefill(tok_ids);
            if compute_logits {
                return Ok(self.logits_argmax());
            }
        }
        self.rt.finish();
        Ok(0)
    }

    /// Prefills `tok_ids` (non-empty) and copies the next-token logits into `logits`; Err, with nothing run,
    /// when they do not fit in the GQA KV cache.
    pub fn prefill_tokens_logits(&self, tok_ids: &[usize], logits: &mut [f32]) -> Result<(), String> {
        self.check_room(tok_ids.len())?;
        unsafe {
            self.prefill(tok_ids);
            self.head();
        }
        self.read_logits(logits);
        Ok(())
    }

    /// Leaves the hidden state of the last token of `tok_ids` in `x`.
    unsafe fn prefill(&self, tok_ids: &[usize]) {
        if self.batch_cap == 0 || tok_ids.len() < 4 {
            for &tid in tok_ids {
                self.step(tid);
            }
            return;
        }
        let cfg = &self.cart.header.config;
        let d = cfg.d_model;
        let (m_rg, r_rg) = (cfg.rglru_m, cfg.rglru_r);
        let (h_sh, h_ex, n_exp) = (cfg.h_shared, cfg.h_expert, cfg.num_experts);
        let (dn_heads, dn_hd) = (cfg.delta_heads, cfg.delta_head_dim);
        let inner = dn_heads * dn_hd;
        let (n_q, n_kv) = (cfg.attn_heads, cfg.delta_heads.max(1));
        let hd = d / n_q;
        let kv_dim = n_kv * hd;
        let is_rel = cfg.pos_mode == 0;
        let (up_strides, dn_strides) = self.expert_strides();
        let k = &self.k;

        {
            for chunk in tok_ids.chunks(self.batch_cap) {
                let b = chunk.len();
                let pos0 = self.gqa_pos.get();
                let tids: Vec<c_int> = chunk.iter().map(|&t| t as c_int).collect();
                self.rt.write(self.b_toks, true, &tids);
                self.run(k.emb_batch, &[&self.emb_q, &self.emb_s, &self.b_toks, &self.bx, &b, &d], b * d, None);

                for (li, lw) in self.layers.iter().enumerate() {
                    self.run_rmsnorm_batch(lw.m_norm, b);
                    match &lw.mixer {
                        GpuMixer::RgLru { in_q, in_s, conv_w, conv_b, dt1_q, dt1_s, dt1_b, dt2_q, dt2_s, dt2_b, log_rate, out_q, out_s, h_state, c_state } => {
                            self.run_gemm(*in_q, *in_s, None, false, self.bz, self.b_up, 2 * m_rg, b, d, !self.q8_fused(d));
                            self.run(k.rg_conv_batch, &[&self.b_up, conv_w, conv_b, c_state, &self.b_mid, &m_rg, &b], m_rg, None);
                            self.run_gemm_tiled(*dt1_q, *dt1_s, Some(*dt1_b), false, self.b_mid, self.b_dt1, r_rg, b, m_rg);
                            self.run(k.silu, &[&self.b_dt1, &(b * r_rg)], b * r_rg, None);
                            self.run_gemm_tiled(*dt2_q, *dt2_s, Some(*dt2_b), false, self.b_dt1, self.b_gate, m_rg, b, r_rg);
                            self.run(k.rg_rec_batch, &[&self.b_up, &self.b_mid, &self.b_gate, log_rate, h_state, &self.by_in, &m_rg, &b], m_rg, None);
                            self.run_gemm_tiled(*out_q, *out_s, None, true, self.by_in, self.bx, d, b, m_rg);
                        }
                        GpuMixer::DeltaNet { qkv_q, qkv_s, conv_w, conv_b, alpha_w, alpha_b, beta_w, beta_b, gate_q, gate_s, out_norm_w, out_q, out_s, s_state, c_state } => {
                            self.run_gemm(*qkv_q, *qkv_s, None, false, self.bz, self.b_up, 3 * inner, b, d, !self.q8_fused(d));
                            self.run(k.dn_conv_batch, &[&self.b_up, conv_w, conv_b, c_state, &self.b_mid, &inner, &b], inner, None);
                            self.run(
                                k.dn_ab_batch,
                                &[alpha_w, alpha_b, beta_w, beta_b, &self.bz, &self.b_alpha, &self.b_beta, &dn_heads, &d, &b],
                                b * dn_heads,
                                None,
                            );
                            self.run_gemm(*gate_q, *gate_s, None, false, self.bz, self.b_gate, inner, b, d, !self.q8_fused(d));
                            self.run(
                                k.dn_heads_batch,
                                &[&self.b_up, &self.b_mid, &self.b_alpha, &self.b_beta, &self.b_gate, out_norm_w, s_state, &self.by_in, &inner, &dn_hd, &b],
                                dn_heads * 64,
                                Some(64),
                            );
                            self.run_gemm_tiled(*out_q, *out_s, None, true, self.by_in, self.bx, d, b, inner);
                        }
                        GpuMixer::LocalAttn { qkv_q, qkv_s, qn_w, kn_w, out_q, out_s, k_cache, v_cache, w_win } => {
                            let grid = [n_q * 64, b];
                            let (cache_len, ring_head) = ring_pos(pos0, *w_win);
                            self.run_gemm(*qkv_q, *qkv_s, None, false, self.bz, self.b_up, 3 * d, b, d, !self.q8_fused(d));
                            let _ = self.rt.launch(k.la_norm_batch, &[&self.b_up, qn_w, kn_w, &self.bq, &self.bk, &d, &hd], &grid, Some(&[64, 1]));
                            let _ = self.rt.launch(
                                k.la_batch,
                                &[&self.bq, &self.bk, &self.b_up, &self.cos_tab, &self.sin_tab, k_cache, v_cache, &cache_len, &ring_head, &self.by_in, &d, &hd, w_win, &is_rel],
                                &grid,
                                Some(&[64, 1]),
                            );
                            self.run(k.la_commit_batch, &[&self.bk, &self.b_up, k_cache, v_cache, &cache_len, &ring_head, &d, &hd, w_win, &b], d, None);
                            self.run_gemm_tiled(*out_q, *out_s, None, true, self.by_in, self.bx, d, b, d);
                        }
                        GpuMixer::GqaAttn { q_q, q_s, q_b, k_q, k_s, k_b, v_q, v_s, v_b, out_q, out_s, k_cache, v_cache, max_ctx } => {
                            let attn_q8 = self.q8_fused(d) && hd % 32 == 0;
                            if self.q8_fused(d) && d % 64 == 0 && kv_dim % 64 == 0 {
                                // Q, K and V in one 64x128 tensor-core launch, from the activations rmsnorm quantized.
                                let q4 = self.cart.header.quant_mode == 1;
                                let bias = |p: &Option<ClMem>| (p.unwrap_or(self.dummy_bias), p.is_some());
                                let ((qb, qh), (kb, kh), (vb, vh)) = (bias(q_b), bias(k_b), bias(v_b));
                                let args: [&dyn KernelArg; 23] = [
                                    q_q, q_s, &qb, &qh, &self.bq, &d, k_q, k_s, &kb, &kh, &self.bk, &kv_dim, v_q, v_s, &vb, &vh, &self.bv, &kv_dim,
                                    &self.bxq, &self.bxs, &b, &d, &q4,
                                ];
                                let _ = self.rt.launch(k.gemm_mma3, &args, &[b.div_ceil(128) * 128, (d + 2 * kv_dim) / 64], Some(&[128, 1]));
                            } else {
                                self.run_gemm(*q_q, *q_s, *q_b, false, self.bz, self.bq, d, b, d, !self.q8_fused(d));
                                self.run_gemm(*k_q, *k_s, *k_b, false, self.bz, self.bk, kv_dim, b, d, false);
                                self.run_gemm(*v_q, *v_s, *v_b, false, self.bz, self.bv, kv_dim, b, d, false);
                            }
                            let is_nope = self.no_rope_layers.get(li).copied().unwrap_or(false);
                            let (ct, st) = if is_nope {
                                (self.cos_id.as_ref().unwrap_or(&self.cos_tab), self.sin_id.as_ref().unwrap_or(&self.sin_tab))
                            } else {
                                (&self.cos_tab, &self.sin_tab)
                            };
                            self.run(
                                k.gqa_kv_batch,
                                &[&self.bk, &self.bv, ct, st, k_cache, v_cache, &pos0, &b, &n_kv, &hd, max_ctx],
                                b * kv_dim,
                                None,
                            );
                            let args: [&dyn KernelArg; 15] =
                                [&self.bq, ct, st, k_cache, v_cache, &pos0, &b, &self.by_in, &n_q, &n_kv, &hd, max_ctx, &self.bxq, &self.bxs, &attn_q8];
                            // Tiled flash attention (16 queries share each K/V tile) when the head size allows it.
                            let _ = if hd == 64 && self.rt.info.vendor.contains("NVIDIA") && std::env::var("ARCHIPIELAGO_ATTN_FP32").map_or(true, |v| v != "1") {
                                // Tensor-core flash attention (FP16 Q, K, V and P; FP32 sums).
                                self.rt.launch(k.gqa_flash_tc, &args, &[n_q * 128, b.div_ceil(64)], Some(&[128, 1]))
                            } else if hd % 16 == 0 && (64..=128).contains(&hd) {
                                self.rt.launch(k.gqa_flash_batch, &args, &[n_q * 256, b.div_ceil(16)], Some(&[256, 1]))
                            } else {
                                self.rt.launch(k.gqa_heads_batch, &args, &[n_q * 64, b], Some(&[64, 1]))
                            };
                            self.run_gemm(*out_q, *out_s, None, true, self.by_in, self.bx, d, b, d, !attn_q8);
                        }
                    }

                    // FFN: shared SwiGLU expert, plus the top-2 routed experts bucketed per expert.
                    self.run_rmsnorm_batch(lw.f_norm, b);
                    self.run_gemm(lw.sh_up_q, lw.sh_up_s, None, false, self.bz, self.b_up, 2 * h_sh, b, d, !self.q8_fused(d));
                    if n_exp == 0 && self.q8_fused(h_sh) {
                        self.run(k.swiglu_q8, &[&self.b_up, &self.bsh_mid, &b, &h_sh, &self.bxq, &self.bxs], b * h_sh / 32, None);
                        self.run_gemm(lw.sh_dn_q, lw.sh_dn_s, None, true, self.bsh_mid, self.bx, d, b, h_sh, false);
                        continue;
                    }
                    self.run(k.swiglu_batch, &[&self.b_up, &self.bsh_mid, &b, &h_sh], b * h_sh, None);
                    if n_exp == 0 {
                        self.run_gemm_tiled(lw.sh_dn_q, lw.sh_dn_s, None, true, self.bsh_mid, self.bx, d, b, h_sh);
                        continue;
                    }
                    self.run(
                        k.router_batch,
                        &[&self.bz, &lw.router_w, &lw.exp_bias, &self.b_ridx, &self.b_rprob, &d, &n_exp],
                        b * 128,
                        Some(128),
                    );
                    self.run(k.bucket, &[&self.b_ridx, &self.b_rows, &self.b_counts, &n_exp, &self.batch_cap, &b], 1, None);
                    self.run_gemm_grouped(lw.w_up_q, lw.w_up_s, up_strides, 1, self.bz, self.bex_up, 2 * h_ex, b, d);
                    self.run(k.swiglu_batch, &[&self.bex_up, &self.bex_mid, &(2 * b), &h_ex], 2 * b * h_ex, None);
                    self.run_gemm_grouped(lw.w_dn_q, lw.w_dn_s, dn_strides, 0, self.bex_mid, self.bex_out, d, b, h_ex);
                    self.run_gemm_tiled(lw.sh_dn_q, lw.sh_dn_s, None, false, self.bsh_mid, self.bsh_out, d, b, h_sh);
                    self.run(k.combine_batch, &[&self.bsh_out, &self.bex_out, &self.b_rprob, &self.bx, &d, &b], b * d, None);
                }

                self.gqa_pos.set(pos0 + b);
                let last_row = b - 1;
                self.run(k.copy_row, &[&self.bx, &self.x, &last_row, &d], d, None);
            }
        }
    }

    /// Copies the logits of the last call made with `compute_logits = true` into `out` (`vocab_size` floats).
    pub fn read_logits(&self, out: &mut [f32]) {
        self.rt.read(self.logits, out);
    }

    pub fn sync(&self) {
        self.rt.finish();
    }
}
