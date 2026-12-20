//! CPU inference engine over any `ComputeBackend`: single-token decode (`step_token`), chunked
//! batched-GEMM prefill (`prefill_tokens`) and streaming generation. Hybrid layer stack:
//! 0 = RG-LRU, 1 = Gated DeltaNet, 2 = sliding-window attention, 3 = GQA attention (Qwen2.5 / Llama),
//! each followed by a shared SwiGLU FFN plus optional top-2 MoE experts.
use crate::math::*;
use crate::sampler::{GenerateStats, Sampler, SamplerConfig};
use crate::state::{EngineState, LayerState, Scratch};
use archipielago_format::DwcCartridge;
use archipielago_hal::{ComputeBackend, QuantMode};

// ==================== PRE-RESOLVED ZERO-LOOKUP WEIGHT VIEWS ====================
pub(crate) enum MixerWeights<'a> {
    RgLru {
        in_q: &'a [u8], in_s: &'a [f32], conv_w: &'a [f32], conv_b: &'a [f32],
        dt1_q: &'a [u8], dt1_s: &'a [f32], dt1_b: &'a [f32],
        dt2_q: &'a [u8], dt2_s: &'a [f32], dt2_b: &'a [f32],
        log_rate: &'a [f32], out_q: &'a [u8], out_s: &'a [f32],
    },
    DeltaNet {
        qkv_q: &'a [u8], qkv_s: &'a [f32], conv_w: &'a [f32], conv_b: &'a [f32],
        alpha_w: &'a [f32], alpha_b: &'a [f32], beta_w: &'a [f32], beta_b: &'a [f32],
        gate_q: &'a [u8], gate_s: &'a [f32], out_norm_w: &'a [f32], out_q: &'a [u8], out_s: &'a [f32],
    },
    LocalAttn {
        qkv_q: &'a [u8], qkv_s: &'a [f32], qn_w: &'a [f32], kn_w: &'a [f32], out_q: &'a [u8], out_s: &'a [f32],
    },
    GqaAttn {
        q_q: &'a [u8], q_s: &'a [f32], q_b: Option<&'a [f32]>,
        k_q: &'a [u8], k_s: &'a [f32], k_b: Option<&'a [f32]>,
        v_q: &'a [u8], v_s: &'a [f32], v_b: Option<&'a [f32]>,
        out_q: &'a [u8], out_s: &'a [f32],
    },
}

pub(crate) struct LayerWeights<'a> {
    pub(crate) m_norm: &'a [f32],
    pub(crate) mixer: MixerWeights<'a>,
    pub(crate) f_norm: &'a [f32],
    pub(crate) router_w: &'a [f32],
    pub(crate) exp_bias: &'a [f32],
    pub(crate) sh_up_q: &'a [u8],
    pub(crate) sh_up_s: &'a [f32],
    pub(crate) sh_dn_q: &'a [u8],
    pub(crate) sh_dn_s: &'a [f32],
    pub(crate) w_up_q: &'a [u8],
    pub(crate) w_up_s: &'a [f32],
    pub(crate) w_dn_q: &'a [u8],
    pub(crate) w_dn_s: &'a [f32],
}

/// Which kernels sliding-window attention uses: decode = AVX2 softmax + backend AXPY,
/// prefill = AVX2 softmax + scalar AXPY, train = libm softmax + backend AXPY.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttnPath {
    Decode,
    Prefill,
    Train,
}

/// Where one token's K/V land in a sliding-window ring cache and which slots its window covers.
#[derive(Clone, Copy)]
struct Ring {
    write_slot: usize,
    cur_len: usize,
    oldest: usize,
}

/// Appends one token to a ring of `w_win` slots (`cache_len` filled, oldest at `ring_head` once full).
fn ring_advance(cache_len: &mut usize, ring_head: &mut usize, w_win: usize) -> Ring {
    let write_slot = if *cache_len < w_win {
        *cache_len += 1;
        *cache_len - 1
    } else {
        let ws = *ring_head;
        *ring_head = (*ring_head + 1) % w_win;
        ws
    };
    let cur_len = *cache_len;
    Ring { write_slot, cur_len, oldest: if cur_len < w_win { 0 } else { *ring_head } }
}

/// Channels per RG-LRU prefill task.
const RG_BLOCK: usize = 32;

/// Delta-rule update of one state row for one token; returns its readout `row . q`.
#[inline(always)]
fn delta_row(row: &mut [f32], qh: &[f32], kh: &[f32], v: f32, a: f32, b: f32) -> f32 {
    let mut dk = 0.0f32;
    for ci in 0..row.len() {
        row[ci] *= a;
        dk += row[ci] * kh[ci];
    }
    let err = b * (v - dk);
    let mut dq = 0.0f32;
    for ci in 0..row.len() {
        row[ci] += err * kh[ci];
        dq += row[ci] * qh[ci];
    }
    dq
}

/// One token's (q, k, v-slice, decay, write strength, readout slice) for a block of state rows.
type DeltaTok<'t> = dyn Fn(usize) -> (&'t [f32], &'t [f32], &'t [f32], f32, f32, &'t mut [f32]) + 't;

/// `delta_row` for 8 rows at once over tokens `0..b_len`, with the block transposed (`blk[ci][i]` is
/// row i, column ci) so the rows are SIMD lanes. Each lane does exactly `delta_row`'s operations in
/// the same order (Rust never fuses the mul/add pairs), so the results are bit-identical.
fn delta_block(blk: &mut [[f32; 8]], b_len: usize, tok: &DeltaTok) {
    #[inline(always)]
    fn body(blk: &mut [[f32; 8]], b_len: usize, tok: &DeltaTok) {
        for t in 0..b_len {
            let (qh, kh, vh, a, b, y) = tok(t);
            let mut dk = [0.0f32; 8];
            for (col, &k) in blk.iter_mut().zip(kh) {
                for i in 0..8 {
                    col[i] *= a;
                    dk[i] += col[i] * k;
                }
            }
            let mut err = [0.0f32; 8];
            for i in 0..8 {
                err[i] = b * (vh[i] - dk[i]);
            }
            let mut dq = [0.0f32; 8];
            for ((col, &k), &q) in blk.iter_mut().zip(kh).zip(qh) {
                for i in 0..8 {
                    col[i] += err[i] * k;
                    dq[i] += col[i] * q;
                }
            }
            y[..8].copy_from_slice(&dq);
        }
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx") {
        #[target_feature(enable = "avx")]
        unsafe fn body_avx(blk: &mut [[f32; 8]], b_len: usize, tok: &DeltaTok) {
            body(blk, b_len, tok)
        }
        return unsafe { body_avx(blk, b_len, tok) };
    }
    body(blk, b_len, tok)
}
/// A mutable buffer that parallel tasks share, each one reading and writing only its own ranges.
struct Disjoint<'b> {
    ptr: *mut f32,
    len: usize,
    _buf: std::marker::PhantomData<&'b mut [f32]>,
}
unsafe impl Sync for Disjoint<'_> {}

impl<'b> Disjoint<'b> {
    fn new(buf: &'b mut [f32]) -> Self {
        Self { ptr: buf.as_mut_ptr(), len: buf.len(), _buf: std::marker::PhantomData }
    }

    /// Safety: no other task may access `[off, off + n)` while the returned slice is alive.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, off: usize, n: usize) -> &'b mut [f32] {
        assert!(off + n <= self.len);
        std::slice::from_raw_parts_mut(self.ptr.add(off), n)
    }
}
pub struct ArchipielagoEngine<'a, B: ComputeBackend> {
    pub cart: &'a DwcCartridge,
    pub backend: B,
    pub qmode: QuantMode,
    pub(crate) emb_q: &'a [u8],
    pub(crate) emb_s: &'a [f32],
    pub(crate) norm_w: &'a [f32],
    pub(crate) head_q: &'a [u8],
    pub(crate) head_s: &'a [f32],
    pub(crate) layers: Vec<LayerWeights<'a>>,
    /// Per-expert strides into the stacked expert tensors (bytes for `.q`, floats for `.s`).
    pub(crate) up_q_stride: usize,
    pub(crate) up_s_stride: usize,
    pub(crate) dn_q_stride: usize,
    pub(crate) dn_s_stride: usize,
    pub(crate) cos_tab: Vec<f32>,
    pub(crate) sin_tab: Vec<f32>,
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
        let (d, h_ex) = (cfg.d_model, cfg.h_expert);
        let (cos_tab, sin_tab, max_w) = rope_tables(cfg);
        let has_moe = cfg.num_experts > 0;

        // Pre-resolve every tensor slice once at init -> zero HashMap lookups & zero heap allocs per token
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let q = move |s: &str| cart.tensor_u8(&format!("L{i}.{s}"));
            let f = move |s: &str| cart.tensor_f32(&format!("L{i}.{s}"));
            let m_norm = f("m_norm")?;
            let mixer = match cfg.layer_types[i] {
                0 => MixerWeights::RgLru {
                    in_q: q("in.q")?, in_s: f("in.s")?, conv_w: f("conv_w")?, conv_b: f("conv_b")?,
                    dt1_q: q("dt1.q")?, dt1_s: f("dt1.s")?, dt1_b: f("dt1_b")?,
                    dt2_q: q("dt2.q")?, dt2_s: f("dt2.s")?, dt2_b: f("dt2_b")?,
                    log_rate: f("log_rate")?, out_q: q("out.q")?, out_s: f("out.s")?,
                },
                1 => MixerWeights::DeltaNet {
                    qkv_q: q("qkv.q")?, qkv_s: f("qkv.s")?, conv_w: f("conv_w")?, conv_b: f("conv_b")?,
                    alpha_w: f("alpha_w")?, alpha_b: f("alpha_b")?, beta_w: f("beta_w")?, beta_b: f("beta_b")?,
                    gate_q: q("gate.q")?, gate_s: f("gate.s")?, out_norm_w: f("out_norm_w")?,
                    out_q: q("out.q")?, out_s: f("out.s")?,
                },
                2 => MixerWeights::LocalAttn {
                    qkv_q: q("qkv.q")?, qkv_s: f("qkv.s")?, qn_w: f("qn_w")?, kn_w: f("kn_w")?,
                    out_q: q("out.q")?, out_s: f("out.s")?,
                },
                3 => MixerWeights::GqaAttn {
                    q_q: q("q.q")?, q_s: f("q.s")?, q_b: f("q.b").ok(),
                    k_q: q("k.q")?, k_s: f("k.s")?, k_b: f("k.b").ok(),
                    v_q: q("v.q")?, v_s: f("v.s")?, v_b: f("v.b").ok(),
                    out_q: q("out.q")?, out_s: f("out.s")?,
                },
                other => return Err(format!("Unknown layer type {other} at L{i}")),
            };
            // MoE tensors are absent on dense models.
            let mq = |s: &str| if has_moe { q(s) } else { Ok(&[][..]) };
            let mf = |s: &str| if has_moe { f(s) } else { Ok(&[][..]) };
            layers.push(LayerWeights {
                m_norm,
                mixer,
                f_norm: f("f_norm")?,
                router_w: mf("router_w")?,
                exp_bias: mf("exp_bias")?,
                sh_up_q: q("sh_up.q")?,
                sh_up_s: f("sh_up.s")?,
                sh_dn_q: q("sh_dn.q")?,
                sh_dn_s: f("sh_dn.s")?,
                w_up_q: mq("w_up.q")?,
                w_up_s: mf("w_up.s")?,
                w_dn_q: mq("w_dn.q")?,
                w_dn_s: mf("w_dn.s")?,
            });
        }

        let (up_q_stride, up_s_stride, dn_q_stride, dn_s_stride) = match qmode {
            QuantMode::Int8 => (2 * h_ex * d, 2 * h_ex, d * h_ex, d),
            QuantMode::Q4_0 => (2 * h_ex * (d >> 1), 2 * h_ex * (d >> 5), d * (h_ex >> 1), d * (h_ex >> 5)),
        };

        Ok(Self {
            cart,
            backend,
            qmode,
            emb_q: cart.tensor_u8("emb.q")?,
            emb_s: cart.tensor_f32("emb.s")?,
            norm_w: cart.tensor_f32("norm.w")?,
            head_q: cart.tensor_u8("head.q")?,
            head_s: cart.tensor_f32("head.s")?,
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

    pub fn max_window(&self) -> usize {
        self.max_w
    }

    #[inline(always)]
    pub(crate) fn gemv(&self, q: &[u8], s: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        self.backend.gemv_quant(self.qmode, q, s, bias, x, y, m, k);
    }

    #[inline(always)]
    fn gemm(&self, q: &[u8], s: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], n_tok: usize, m: usize, k: usize) {
        self.backend.gemm_quant(self.qmode, q, s, bias, x, y, n_tok, m, k);
    }

    /// Dequantizes the INT8 embedding row of `tok` into `dst` (len = d_model).
    #[inline(always)]
    pub(crate) fn embed(&self, tok: usize, dst: &mut [f32]) {
        let d = dst.len();
        let row_s = self.emb_s[tok];
        let row_q = unsafe { std::slice::from_raw_parts(self.emb_q.as_ptr().add(tok * d) as *const i8, d) };
        for j in 0..d {
            dst[j] = (row_q[j] as f32) * row_s;
        }
    }

    /// Quantized up-projection (`[2*h_expert, d]`) and down-projection (`[d, h_expert]`) of expert `e`.
    #[inline(always)]
    pub(crate) fn expert(&self, lw: &LayerWeights<'a>, e: usize) -> ((&'a [u8], &'a [f32]), (&'a [u8], &'a [f32])) {
        (
            (&lw.w_up_q[e * self.up_q_stride..(e + 1) * self.up_q_stride], &lw.w_up_s[e * self.up_s_stride..(e + 1) * self.up_s_stride]),
            (&lw.w_dn_q[e * self.dn_q_stride..(e + 1) * self.dn_q_stride], &lw.w_dn_s[e * self.dn_s_stride..(e + 1) * self.dn_s_stride]),
        )
    }

    /// Final RMSNorm + LM head: `logits = head(norm(x))`.
    #[inline(always)]
    fn final_logits(&self, x: &[f32], z: &mut [f32], logits: &mut [f32]) {
        let cfg = &self.cart.header.config;
        self.backend.rmsnorm(x, self.norm_w, z);
        self.gemv(self.head_q, self.head_s, None, z, logits, cfg.vocab_size, cfg.d_model);
    }

    /// DeltaNet for one token: conv on K, alpha/beta gates, per-head delta-rule state update,
    /// gated RMSNorm into `y_in`. `qkv` and `gate` are this token's projections. Decode uses the
    /// backend's SIMD `deltanet_step`; prefill uses the scalar update (kept separate for bit-stability).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn deltanet_token(&self, mw: &MixerWeights, s: &mut [f32], c: &mut [f32], zt: &[f32], qkv: &[f32], gate: &[f32], y_in: &mut [f32], k_conv: &mut [f32], alpha: &mut [f32], beta: &mut [f32], simd_step: bool) {
        let MixerWeights::DeltaNet { conv_w, conv_b, alpha_w, alpha_b, beta_w, beta_b, .. } = mw else { unreachable!() };
        let cfg = &self.cart.header.config;
        let (h_cnt, hd, d) = (cfg.delta_heads, cfg.delta_head_dim, cfg.d_model);
        let inner = h_cnt * hd;
        conv4_silu_vec(conv_w, conv_b, c, &qkv[inner..2 * inner], &mut k_conv[..inner]);
        self.backend.gemv_f32(alpha_w, Some(alpha_b), zt, alpha, h_cnt, d);
        self.backend.gemv_f32(beta_w, Some(beta_b), zt, beta, h_cnt, d);
        for h in 0..h_cnt {
            let sh = &mut s[h * hd * hd..(h + 1) * hd * hd];
            self.deltanet_head(mw, h, sh, qkv, k_conv, gate, alpha[h], beta[h], &mut y_in[h * hd..(h + 1) * hd], simd_step);
        }
    }

    /// DeltaNet head `h` for one token: delta-rule update of its state `sh` (hd x hd) and gated
    /// RMSNorm of the readout into `yo` (hd).
    #[allow(clippy::too_many_arguments)]
    fn deltanet_head(&self, mw: &MixerWeights, h: usize, sh: &mut [f32], qkv: &[f32], k_conv: &[f32], gate: &[f32], alpha: f32, beta: f32, yo: &mut [f32], simd_step: bool) {
        let MixerWeights::DeltaNet { out_norm_w, .. } = mw else { unreachable!() };
        let cfg = &self.cart.header.config;
        let (hd, inner) = (cfg.delta_head_dim, cfg.delta_heads * cfg.delta_head_dim);
        let (mut qh, mut kh, mut vh, mut yh) = ([0.0f32; 64], [0.0f32; 64], [0.0f32; 64], [0.0f32; 64]);
        let (at, bt) = (sigmoid(alpha), sigmoid(beta));
        deltanet_head_inputs(qkv, k_conv, inner, hd, h, &mut qh, &mut kh, &mut vh);
        if simd_step {
            self.backend.deltanet_step(sh, &qh[..hd], &kh[..hd], &vh[..hd], at, bt, hd, &mut yh[..hd]);
        } else {
            for r in 0..hd {
                let row = &mut sh[r * hd..(r + 1) * hd];
                let mut dk = 0.0f32;
                for ci in 0..hd {
                    row[ci] *= at;
                    dk += row[ci] * kh[ci];
                }
                let err = bt * (vh[r] - dk);
                let mut dq = 0.0f32;
                for ci in 0..hd {
                    row[ci] += err * kh[ci];
                    dq += row[ci] * qh[ci];
                }
                yh[r] = dq;
            }
        }
        self.backend.rmsnorm(&yh[..hd], out_norm_w, yo);
        for j in 0..hd {
            yo[j] *= silu(gate[h * hd + j]);
        }
    }

    /// Prefill DeltaNet over a chunk of `b_len` tokens in three parallel passes, with the same per-element
    /// arithmetic as `deltanet_token(.., false)`: (1) per block of tokens, the K conv, normalized q/k and
    /// the decay/write gates; (2) per block of state rows, the delta rule over every token (rows are
    /// independent given q, k, v); (3) per block of tokens, the gated RMSNorm of each head's readout.
    #[allow(clippy::too_many_arguments)]
    fn deltanet_chunk(&self, mw: &MixerWeights, s: &mut [f32], c: &mut [f32], z: &[f32], qkv: &[f32], gate: &[f32], y_in: &mut [f32], k_n: &mut [f32], q_n: &mut [f32], at: &mut [f32], bt: &mut [f32], b_len: usize) {
        let MixerWeights::DeltaNet { conv_w, conv_b, alpha_w, alpha_b, beta_w, beta_b, out_norm_w, .. } = mw else { unreachable!() };
        let cfg = &self.cart.header.config;
        let (h_cnt, hd, d) = (cfg.delta_heads, cfg.delta_head_dim, cfg.d_model);
        let inner = h_cnt * hd;
        // The conv taps of token t are the K inputs of tokens t-3..t-1: earlier tokens of this chunk,
        // or the history `c` carried in from the previous one. So tokens need no sequential pass.
        let k_in = |t: usize, back: usize, j: usize| if t >= back { qkv[(t - back) * 3 * inner + inner + j] } else { c[j * 3 + 3 + t - back] };
        const TOKS: usize = 8;
        let (kn, qn, al, be) = (Disjoint::new(k_n), Disjoint::new(q_n), Disjoint::new(at), Disjoint::new(bt));
        self.backend.parallel_for((b_len + TOKS - 1) / TOKS, &|blk| {
            for t in blk * TOKS..((blk + 1) * TOKS).min(b_len) {
                // Safety: a task owns the q/k rows and gate slots of its tokens.
                let (kt, qt) = unsafe { (kn.slice(t * inner, inner), qn.slice(t * inner, inner)) };
                let (qkv_t, zt) = (&qkv[t * 3 * inner..(t + 1) * 3 * inner], &z[t * d..(t + 1) * d]);
                for j in 0..inner {
                    kt[j] = conv4_tap(&conv_w[j * 4..(j + 1) * 4], conv_b[j], [k_in(t, 3, j), k_in(t, 2, j), k_in(t, 1, j)], qkv_t[inner + j]);
                }
                let (ga, gb) = unsafe { (al.slice(t * h_cnt, h_cnt), be.slice(t * h_cnt, h_cnt)) };
                for h in 0..h_cnt {
                    let ch = h * hd..(h + 1) * hd;
                    deltanet_qk_norm(&qkv_t[ch.clone()], &mut qt[ch.clone()], &mut kt[ch]);
                    ga[h] = sigmoid(self.backend.dot_f32(&alpha_w[h * d..(h + 1) * d], zt) + alpha_b[h]);
                    gb[h] = sigmoid(self.backend.dot_f32(&beta_w[h * d..(h + 1) * d], zt) + beta_b[h]);
                }
            }
        });
        let hist: Vec<f32> = (0..inner).flat_map(|j| [k_in(b_len, 3, j), k_in(b_len, 2, j), k_in(b_len, 1, j)]).collect();
        c[..3 * inner].copy_from_slice(&hist);
        let (k_n, q_n, at, bt) = (&*k_n, &*q_n, &*at, &*bt);
        const ROWS: usize = 8;
        let blocks = (hd + ROWS - 1) / ROWS;
        let (s_all, y_all) = (Disjoint::new(s), Disjoint::new(y_in));
        self.backend.parallel_for(h_cnt * blocks, &|task| {
            // Safety: a task owns state rows [r0, r1) of head h and the same readout columns per token.
            let (h, r0) = (task / blocks, (task % blocks) * ROWS);
            let r1 = (r0 + ROWS).min(hd);
            let sh = unsafe { s_all.slice(h * hd * hd + r0 * hd, (r1 - r0) * hd) };
            let tok = |t: usize| {
                let off = t * inner + h * hd;
                let vh = &qkv[t * 3 * inner + 2 * inner + h * hd + r0..t * 3 * inner + 2 * inner + h * hd + r1];
                (&q_n[off..off + hd], &k_n[off..off + hd], vh, at[t * h_cnt + h], bt[t * h_cnt + h], unsafe { y_all.slice(off + r0, r1 - r0) })
            };
            if r1 - r0 == ROWS {
                // Rows as SIMD lanes: transpose the block, run every token, transpose back.
                let mut blk = [[0.0f32; ROWS]; 64];
                for (i, row) in sh.chunks_exact(hd).enumerate() {
                    row.iter().enumerate().for_each(|(ci, &v)| blk[ci][i] = v);
                }
                delta_block(&mut blk[..hd], b_len, &tok);
                for (i, row) in sh.chunks_exact_mut(hd).enumerate() {
                    row.iter_mut().enumerate().for_each(|(ci, v)| *v = blk[ci][i]);
                }
            } else {
                for t in 0..b_len {
                    let (qh, kh, vh, a, b, yr) = tok(t);
                    for (i, row) in sh.chunks_exact_mut(hd).enumerate() {
                        yr[i] = delta_row(row, qh, kh, vh[i], a, b);
                    }
                }
            }
        });
        self.backend.parallel_for((b_len + TOKS - 1) / TOKS, &|blk| {
            for t in blk * TOKS..((blk + 1) * TOKS).min(b_len) {
                // Safety: a task owns the readout rows of its tokens.
                let yt = unsafe { y_all.slice(t * inner, inner) };
                for h in 0..h_cnt {
                    let mut yh = [0.0f32; 64];
                    yh[..hd].copy_from_slice(&yt[h * hd..(h + 1) * hd]);
                    let yo = &mut yt[h * hd..(h + 1) * hd];
                    self.backend.rmsnorm(&yh[..hd], out_norm_w, yo);
                    for j in 0..hd {
                        yo[j] *= silu(gate[t * inner + h * hd + j]);
                    }
                }
            }
        });
    }

    /// Prefill RG-LRU conv over a chunk: `vc[t] = silu(conv(vg[t][..m]))`, blocks of channels in parallel.
    fn rglru_conv_chunk(&self, conv_w: &[f32], conv_b: &[f32], c: &mut [f32], vg: &[f32], vc: &mut [f32], m: usize, b_len: usize) {
        let (cs, out) = (Disjoint::new(c), Disjoint::new(vc));
        self.backend.parallel_for((m + RG_BLOCK - 1) / RG_BLOCK, &|blk| {
            let (j0, j1) = (blk * RG_BLOCK, ((blk + 1) * RG_BLOCK).min(m));
            // Safety: a task owns channels [j0, j1): their conv history and outputs.
            let conv_state = unsafe { cs.slice(j0 * 3, (j1 - j0) * 3) };
            for t in 0..b_len {
                let o = unsafe { out.slice(t * m + j0, j1 - j0) };
                conv4_silu_vec(&conv_w[j0 * 4..j1 * 4], &conv_b[j0..j1], conv_state, &vg[t * 2 * m + j0..t * 2 * m + j1], o);
            }
        });
    }

    /// Prefill RG-LRU recurrence over a chunk, blocks of channels in parallel (same cell as decode).
    #[allow(clippy::too_many_arguments)]
    fn rglru_rec_chunk(&self, h: &mut [f32], dt2: &[f32], log_rate: &[f32], vc: &[f32], vg: &[f32], y: &mut [f32], m: usize, b_len: usize) {
        let (hs, ys) = (Disjoint::new(h), Disjoint::new(y));
        self.backend.parallel_for((m + RG_BLOCK - 1) / RG_BLOCK, &|blk| {
            let (j0, j1) = (blk * RG_BLOCK, ((blk + 1) * RG_BLOCK).min(m));
            let mut rate = [0.0f32; RG_BLOCK];
            for j in j0..j1 {
                rate[j - j0] = softplus(log_rate[j]);
            }
            // Safety: a task owns channels [j0, j1) of the state and of every token's output.
            let hb = unsafe { hs.slice(j0, j1 - j0) };
            for t in 0..b_len {
                let yb = unsafe { ys.slice(t * m + j0, j1 - j0) };
                for j in j0..j1 {
                    let i = j - j0;
                    (hb[i], yb[i]) = rglru_cell(hb[i], dt2[t * m + j], rate[i], vc[t * m + j], vg[t * 2 * m + m + j]);
                }
            }
        });
    }
    /// Sliding-window attention for one token: appends K/V to the ring cache and writes every head to
    /// `y`. `path` picks the softmax / V-accumulation kernels each caller has always used (bit-stable).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn local_attn_token(&self, qkv: &[f32], y: &mut [f32], k_cache: &mut [f32], v_cache: &mut [f32], cache_len: &mut usize, ring_head: &mut usize, w_win: usize, qn_w: &[f32], kn_w: &[f32], scores: &mut [f32], path: AttnPath) {
        let cfg = &self.cart.header.config;
        let hd = cfg.d_model / cfg.attn_heads;
        let ring = ring_advance(cache_len, ring_head, w_win);
        for h in 0..cfg.attn_heads {
            let (cache, yh) = (h * w_win * hd..(h + 1) * w_win * hd, &mut y[h * hd..(h + 1) * hd]);
            self.local_attn_head(h, qkv, yh, &mut k_cache[cache.clone()], &mut v_cache[cache], ring, w_win, qn_w, kn_w, scores, path);
        }
    }

    /// Prefill sliding-window attention over a chunk: the ring positions are replayed token by token,
    /// then every head walks the chunk in order on its own thread (same arithmetic as the token path).
    #[allow(clippy::too_many_arguments)]
    fn local_attn_chunk(&self, qkv: &[f32], y: &mut [f32], k_cache: &mut [f32], v_cache: &mut [f32], cache_len: &mut usize, ring_head: &mut usize, w_win: usize, qn_w: &[f32], kn_w: &[f32], scores: &mut [f32], b_len: usize) {
        let cfg = &self.cart.header.config;
        let d = cfg.d_model;
        let hd = d / cfg.attn_heads;
        let rings: Vec<Ring> = (0..b_len).map(|_| ring_advance(cache_len, ring_head, w_win)).collect();
        let (kc, vc, ys, sc) = (Disjoint::new(k_cache), Disjoint::new(v_cache), Disjoint::new(y), Disjoint::new(scores));
        self.backend.parallel_for(cfg.attn_heads, &|h| {
            // Safety: head h owns its cache rows, its score scratch and output columns [h*hd, (h+1)*hd).
            let (kh, vh) = unsafe { (kc.slice(h * w_win * hd, w_win * hd), vc.slice(h * w_win * hd, w_win * hd)) };
            let sh = unsafe { sc.slice(h * w_win, w_win) };
            for (t, &ring) in rings.iter().enumerate() {
                let yh = unsafe { ys.slice(t * d + h * hd, hd) };
                self.local_attn_head(h, &qkv[t * 3 * d..(t + 1) * 3 * d], yh, kh, vh, ring, w_win, qn_w, kn_w, sh, AttnPath::Prefill);
            }
        });
    }

    /// One head of sliding-window attention for one token; `k_cache`/`v_cache` are this head's
    /// `w_win * hd` ring rows and `ring` the token's slot and window.
    #[allow(clippy::too_many_arguments)]
    fn local_attn_head(&self, h: usize, qkv: &[f32], yh: &mut [f32], k_cache: &mut [f32], v_cache: &mut [f32], ring: Ring, w_win: usize, qn_w: &[f32], kn_w: &[f32], scores: &mut [f32], path: AttnPath) {
        let cfg = &self.cart.header.config;
        let d = cfg.d_model;
        let hd = d / cfg.attn_heads;
        let half = hd / 2;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
        let Ring { write_slot, cur_len, oldest } = ring;
        let slot = |t: usize| if oldest + t >= w_win { oldest + t - w_win } else { oldest + t };
        let row = |t: usize| slot(t) * hd..(slot(t) + 1) * hd;
        let (mut qh, mut kh) = ([0.0f32; 64], [0.0f32; 64]);
        self.backend.rmsnorm(&qkv[h * hd..(h + 1) * hd], qn_w, &mut qh[..hd]);
        self.backend.rmsnorm(&qkv[d + h * hd..d + (h + 1) * hd], kn_w, &mut kh[..hd]);
        k_cache[write_slot * hd..(write_slot + 1) * hd].copy_from_slice(&kh[..hd]);
        v_cache[write_slot * hd..(write_slot + 1) * hd].copy_from_slice(&qkv[2 * d + h * hd..2 * d + (h + 1) * hd]);

        let mut max_s = -1e30f32;
        for t in 0..cur_len {
            let kt = &k_cache[row(t)];
            let dot = if cfg.pos_mode == 0 {
                // Relative RoPE: rotate q by the query-key distance.
                let dist = (cur_len - 1) - t;
                let ct = &self.cos_tab[dist * half..(dist + 1) * half];
                let st = &self.sin_tab[dist * half..(dist + 1) * half];
                let mut acc = 0.0f32;
                for j in 0..half {
                    let (q0, q1) = (qh[2 * j], qh[2 * j + 1]);
                    acc += (q0 * ct[j] - q1 * st[j]) * kt[2 * j] + (q0 * st[j] + q1 * ct[j]) * kt[2 * j + 1];
                }
                acc
            } else {
                self.backend.dot_f32(&qh[..hd], kt)
            };
            scores[t] = dot * inv_sqrt_d;
            max_s = max_s.max(scores[t]);
        }
        if path == AttnPath::Train {
            softmax_scalar(&mut scores[..cur_len], max_s);
        } else {
            softmax_inplace_slice(&mut scores[..cur_len], max_s);
        }
        yh.fill(0.0);
        for t in 0..cur_len {
            let vt = &v_cache[row(t)];
            if path != AttnPath::Prefill {
                self.backend.axpy_f32(yh, vt, scores[t]);
            } else {
                for j in 0..hd {
                    yh[j] += scores[t] * vt[j];
                }
            }
        }
    }
    /// Causal GQA attention for one token with split-half RoPE (Qwen2.5 / Llama / Mistral) and an FP16
    /// KV cache: `q` is rotated in place, `k`/`v` are rotated and stored at the current position.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gqa_token(&self, q: &mut [f32], k: &[f32], v: &[f32], y: &mut [f32], k_cache: &mut [u16], v_cache: &mut [u16], pos: &mut usize, mc: usize, n_q: usize, n_kv: usize, hd: usize, scores: &mut [f32]) {
        let half = hd / 2;
        let p = (*pos).min(mc - 1);
        let seq_len = p + 1;
        *pos = (*pos + 1).min(mc - 1);
        let ct = &self.cos_tab[p * half..(p + 1) * half];
        let st = &self.sin_tab[p * half..(p + 1) * half];
        for h in 0..n_q {
            let b = h * hd;
            for j in 0..half {
                let (x0, x1) = (q[b + j], q[b + half + j]);
                q[b + j] = x0 * ct[j] - x1 * st[j];
                q[b + half + j] = x0 * st[j] + x1 * ct[j];
            }
        }
        for kh in 0..n_kv {
            let (b, off) = (kh * hd, (kh * mc + p) * hd);
            for j in 0..half {
                let (x0, x1) = (k[b + j], k[b + half + j]);
                k_cache[off + j] = f32_to_f16(x0 * ct[j] - x1 * st[j]);
                k_cache[off + half + j] = f32_to_f16(x0 * st[j] + x1 * ct[j]);
            }
            for j in 0..hd {
                v_cache[off + j] = f32_to_f16(v[b + j]);
            }
        }
        let group = (n_q / n_kv).max(1);
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
        for h in 0..n_q {
            let qh = &q[h * hd..(h + 1) * hd];
            let base = (h / group) * mc * hd;
            let mut max_s = -1e30f32;
            for t in 0..seq_len {
                scores[t] = dot_f32_f16(qh, &k_cache[base + t * hd..base + (t + 1) * hd]) * inv_sqrt_d;
                max_s = max_s.max(scores[t]);
            }
            softmax_inplace_slice(&mut scores[..seq_len], max_s);
            let yh = &mut y[h * hd..(h + 1) * hd];
            yh.fill(0.0);
            for t in 0..seq_len {
                axpy_f32_f16(yh, &v_cache[base + t * hd..base + (t + 1) * hd], scores[t]);
            }
        }
    }

    /// Single-token decode step (zero heap allocations, zero HashMap lookups).
    pub fn step_token(&self, tok_id: usize, state: &mut EngineState, sc: &mut Scratch, compute_logits: bool) -> Result<(), String> {
        let cfg = &self.cart.header.config;
        let d = cfg.d_model;
        self.embed(tok_id, &mut sc.x);

        for i in 0..cfg.n_layers {
            let lw = &self.layers[i];
            self.backend.rmsnorm(&sc.x, lw.m_norm, &mut sc.z);

            match (&mut state.layers[i], &lw.mixer) {
                (LayerState::RgLru { h, c }, MixerWeights::RgLru { in_q, in_s, conv_w, conv_b, dt1_q, dt1_s, dt1_b, dt2_q, dt2_s, dt2_b, log_rate, out_q, out_s }) => {
                    let (m, r) = (cfg.rglru_m, cfg.rglru_r);
                    self.gemv(in_q, in_s, None, &sc.z, &mut sc.vg, 2 * m, d);
                    self.rglru_conv_chunk(conv_w, conv_b, c, &sc.vg, &mut sc.vc, m, 1);
                    self.gemv(dt1_q, dt1_s, Some(dt1_b), &sc.vc, &mut sc.dt1, r, m);
                    sc.dt1.iter_mut().for_each(|v| *v = silu(*v));
                    self.gemv(dt2_q, dt2_s, Some(dt2_b), &sc.dt1, &mut sc.dt2, m, r);
                    self.rglru_rec_chunk(h, &sc.dt2, log_rate, &sc.vc, &sc.vg, &mut sc.y_rg, m, 1);
                    self.gemv(out_q, out_s, None, &sc.y_rg, &mut sc.proj, d, m);
                }
                (LayerState::DeltaNet { s, c }, mw @ MixerWeights::DeltaNet { qkv_q, qkv_s, gate_q, gate_s, out_q, out_s, .. }) => {
                    let inner = cfg.delta_heads * cfg.delta_head_dim;
                    self.gemv(qkv_q, qkv_s, None, &sc.z, &mut sc.qkv[..3 * inner], 3 * inner, d);
                    self.gemv(gate_q, gate_s, None, &sc.z, &mut sc.gate, inner, d);
                    self.deltanet_token(mw, s, c, &sc.z, &sc.qkv, &sc.gate, &mut sc.y_in, &mut sc.k_conv, &mut sc.alpha, &mut sc.beta, true);
                    self.gemv(out_q, out_s, None, &sc.y_in[..inner], &mut sc.proj, d, inner);
                }
                (LayerState::LocalAttn { k_cache, v_cache, cache_len, ring_head, w }, MixerWeights::LocalAttn { qkv_q, qkv_s, qn_w, kn_w, out_q, out_s }) => {
                    self.gemv(qkv_q, qkv_s, None, &sc.z, &mut sc.qkv[..3 * d], 3 * d, d);
                    self.local_attn_token(&sc.qkv, &mut sc.y_in, k_cache, v_cache, cache_len, ring_head, *w, qn_w, kn_w, &mut sc.scores, AttnPath::Decode);
                    self.gemv(out_q, out_s, None, &sc.y_in[..d], &mut sc.proj, d, d);
                }
                (LayerState::GqaAttn { k_cache, v_cache, pos, max_ctx }, MixerWeights::GqaAttn { q_q, q_s, q_b, k_q, k_s, k_b, v_q, v_s, v_b, out_q, out_s }) => {
                    let (n_q, n_kv) = (cfg.attn_heads, cfg.delta_heads.max(1));
                    let hd = d / n_q;
                    let kv_dim = n_kv * hd;
                    let (qb, kvb) = sc.qkv.split_at_mut(d);
                    let (kb, vb) = kvb.split_at_mut(kv_dim);
                    self.gemv(q_q, q_s, *q_b, &sc.z, qb, d, d);
                    self.gemv(k_q, k_s, *k_b, &sc.z, kb, kv_dim, d);
                    self.gemv(v_q, v_s, *v_b, &sc.z, &mut vb[..kv_dim], kv_dim, d);
                    self.gqa_token(qb, kb, vb, &mut sc.y_in, k_cache, v_cache, pos, *max_ctx, n_q, n_kv, hd, &mut sc.scores);
                    self.gemv(out_q, out_s, None, &sc.y_in[..d], &mut sc.proj, d, d);
                }
                _ => return Err(format!("LayerState / MixerWeights mismatch at L{i}")),
            }
            add_into(&mut sc.x, &sc.proj);

            // Dense SwiGLU (num_experts == 0) or Sparse MoE Top-2 + Shared SwiGLU
            self.backend.rmsnorm(&sc.x, lw.f_norm, &mut sc.z);
            let h_sh = cfg.h_shared;
            self.gemv(lw.sh_up_q, lw.sh_up_s, None, &sc.z, &mut sc.sh_u, 2 * h_sh, d);
            silu_mul_slice(&sc.sh_u[..h_sh], &sc.sh_u[h_sh..2 * h_sh], &mut sc.sh_mid[..h_sh]);
            self.gemv(lw.sh_dn_q, lw.sh_dn_s, None, &sc.sh_mid, &mut sc.sh_out, d, h_sh);
            if cfg.num_experts == 0 {
                add_into(&mut sc.x, &sc.sh_out);
                continue;
            }

            self.backend.gemv_f32(lw.router_w, None, &sc.z, &mut sc.r_log, cfg.num_experts, d);
            let (e0, p0, e1, p1) = top2_route(&sc.r_log, lw.exp_bias);
            let h_ex = cfg.h_expert;
            for (e, u, m, o) in [(e0, &mut sc.ex_u0, &mut sc.ex_m0, &mut sc.ex_o0), (e1, &mut sc.ex_u1, &mut sc.ex_m1, &mut sc.ex_o1)] {
                let ((uq, us), (dq, ds)) = self.expert(lw, e);
                self.gemv(uq, us, None, &sc.z, u, 2 * h_ex, d);
                silu_mul_slice(&u[..h_ex], &u[h_ex..2 * h_ex], &mut m[..h_ex]);
                self.gemv(dq, ds, None, m, o, d, h_ex);
            }
            for j in 0..d {
                sc.x[j] += sc.sh_out[j] + p0 * sc.ex_o0[j] + p1 * sc.ex_o1[j];
            }
        }

        if compute_logits {
            self.final_logits(&sc.x, &mut sc.z, &mut sc.logits);
        }
        Ok(())
    }

    /// Batched GEMM Prefill: processes prompts in L1/L2 weight-reuse chunks (up to 128 tokens),
    /// loading quantized mixer, shared FFN, and expert weights once per chunk instead of per token.
    /// Set `ARCHIPIELAGO_PROFILE=1` to print a per-stage timing breakdown.
    pub fn prefill_tokens(&self, tok_ids: &[usize], state: &mut EngineState, sc: &mut Scratch, compute_last_logits: bool) -> Result<(), String> {
        if tok_ids.is_empty() {
            return Ok(());
        }
        if tok_ids.len() == 1 {
            return self.step_token(tok_ids[0], state, sc, compute_last_logits);
        }

        const MAX_CHUNK: usize = 128;
        let chunk_cap = tok_ids.len().min(MAX_CHUNK);
        let cfg = &self.cart.header.config;
        let d = cfg.d_model;
        let (m_rg, r_rg) = (cfg.rglru_m, cfg.rglru_r);
        let inner = cfg.delta_heads * cfg.delta_head_dim;
        let (h_sh, h_ex, n_exp) = (cfg.h_shared, cfg.h_expert, cfg.num_experts);
        let gqa_q_dim = cfg.attn_heads * cfg.delta_head_dim;
        let gqa_kv_dim = cfg.delta_heads * cfg.delta_head_dim;

        // Chunk scratch, sized only for the layer kinds this model actually has.
        let has = |t: u8| cfg.layer_types.contains(&t);
        let buf = |on: bool, n: usize| vec![0.0f32; if on { chunk_cap * n } else { 0 }];
        let (has_rg, has_dn, has_gqa, has_moe) = (has(0), has(1), has(3), n_exp > 0);
        let mut x_b = buf(true, d);
        let mut z_b = buf(true, d);
        let mut proj_b = buf(true, d);
        let mut vg_b = buf(has_rg, 2 * m_rg);
        let mut vc_b = buf(has_rg, m_rg);
        let mut dt1_b_buf = buf(has_rg, r_rg);
        let mut dt2_b_buf = buf(has_rg, m_rg);
        let mut y_rg_b = buf(has_rg, m_rg);
        let mut qkv_b = buf(has_dn || has(2), (3 * inner).max(3 * d));
        let mut gate_b = buf(has_dn, inner);
        let mut kconv_b = buf(has_dn, inner);
        let mut qn_b = buf(has_dn, inner);
        let mut alpha_b = buf(has_dn, cfg.delta_heads);
        let mut beta_b = buf(has_dn, cfg.delta_heads);
        let mut attn_sc = vec![0.0f32; if has(2) { cfg.attn_heads * self.max_w } else { 0 }];
        let mut y_in_b = buf(true, inner.max(d).max(gqa_q_dim));
        let mut gqa_q_b = buf(has_gqa, gqa_q_dim);
        let mut gqa_k_b = buf(has_gqa, gqa_kv_dim);
        let mut gqa_v_b = buf(has_gqa, gqa_kv_dim);
        let mut sh_u_b = buf(true, 2 * h_sh);
        let mut sh_m_b = buf(true, h_sh);
        let mut sh_o_b = buf(true, d);
        // Expert-grouped scratch for batched MoE GEMM
        let mut exp_x = buf(has_moe, d);
        let mut exp_u = buf(has_moe, 2 * h_ex);
        let mut exp_m = buf(has_moe, h_ex);
        let mut exp_o = buf(has_moe, d);
        let mut exp_buckets: Vec<Vec<(usize, f32)>> = (0..n_exp).map(|_| Vec::with_capacity(chunk_cap)).collect();

        let prof = std::env::var_os("ARCHIPIELAGO_PROFILE").is_some();
        let [mut t_norm, mut t_proj, mut t_up, mut t_silu, mut t_dn, mut t_exp, mut t_head] = [0.0f64; 7];
        let mut t_mix = [0.0f64; 4]; // sequential mixer time per layer type
        macro_rules! timed {
            ($acc:expr, $body:expr) => {{
                let t0 = prof.then(std::time::Instant::now);
                let r = $body;
                if let Some(t) = t0 {
                    $acc += t.elapsed().as_secs_f64() * 1000.0;
                }
                r
            }};
        }

        let total_chunks = (tok_ids.len() + chunk_cap - 1) / chunk_cap;
        for (c_idx, chunk) in tok_ids.chunks(chunk_cap).enumerate() {
            let b_len = chunk.len();
            let bd = b_len * d;
            for (t, &tid) in chunk.iter().enumerate() {
                self.embed(tid, &mut x_b[t * d..(t + 1) * d]);
            }

            for i in 0..cfg.n_layers {
                let lw = &self.layers[i];
                timed!(t_norm, for t in 0..b_len {
                    self.backend.rmsnorm(&x_b[t * d..(t + 1) * d], lw.m_norm, &mut z_b[t * d..(t + 1) * d]);
                });

                match (&mut state.layers[i], &lw.mixer) {
                    (LayerState::RgLru { h, c }, MixerWeights::RgLru { in_q, in_s, conv_w, conv_b, dt1_q, dt1_s, dt1_b, dt2_q, dt2_s, dt2_b, log_rate, out_q, out_s }) => {
                        timed!(t_proj, self.gemm(in_q, in_s, None, &z_b[..bd], &mut vg_b[..b_len * 2 * m_rg], b_len, 2 * m_rg, d));
                        timed!(t_mix[0], self.rglru_conv_chunk(conv_w, conv_b, c, &vg_b, &mut vc_b, m_rg, b_len));

                        timed!(t_proj, {
                            self.gemm(dt1_q, dt1_s, Some(dt1_b), &vc_b[..b_len * m_rg], &mut dt1_b_buf[..b_len * r_rg], b_len, r_rg, m_rg);
                            dt1_b_buf[..b_len * r_rg].iter_mut().for_each(|v| *v = silu(*v));
                            self.gemm(dt2_q, dt2_s, Some(dt2_b), &dt1_b_buf[..b_len * r_rg], &mut dt2_b_buf[..b_len * m_rg], b_len, m_rg, r_rg);
                        });
                        timed!(t_mix[0], self.rglru_rec_chunk(h, &dt2_b_buf, log_rate, &vc_b, &vg_b, &mut y_rg_b, m_rg, b_len));

                        timed!(t_proj, self.gemm(out_q, out_s, None, &y_rg_b[..b_len * m_rg], &mut proj_b[..bd], b_len, d, m_rg));
                    }
                    (LayerState::DeltaNet { s, c }, mw @ MixerWeights::DeltaNet { qkv_q, qkv_s, gate_q, gate_s, out_q, out_s, .. }) => {
                        timed!(t_proj, {
                            self.gemm(qkv_q, qkv_s, None, &z_b[..bd], &mut qkv_b[..b_len * 3 * inner], b_len, 3 * inner, d);
                            self.gemm(gate_q, gate_s, None, &z_b[..bd], &mut gate_b[..b_len * inner], b_len, inner, d);
                        });
                        timed!(t_mix[1], self.deltanet_chunk(mw, s, c, &z_b[..bd], &qkv_b, &gate_b, &mut y_in_b, &mut kconv_b, &mut qn_b, &mut alpha_b, &mut beta_b, b_len));
                        timed!(t_proj, self.gemm(out_q, out_s, None, &y_in_b[..b_len * inner], &mut proj_b[..bd], b_len, d, inner));
                    }
                    (LayerState::LocalAttn { k_cache, v_cache, cache_len, ring_head, w }, MixerWeights::LocalAttn { qkv_q, qkv_s, qn_w, kn_w, out_q, out_s }) => {
                        timed!(t_proj, self.gemm(qkv_q, qkv_s, None, &z_b[..bd], &mut qkv_b[..b_len * 3 * d], b_len, 3 * d, d));
                        timed!(t_mix[2], self.local_attn_chunk(&qkv_b, &mut y_in_b, k_cache, v_cache, cache_len, ring_head, *w, qn_w, kn_w, &mut attn_sc[..cfg.attn_heads * *w], b_len));
                        timed!(t_proj, self.gemm(out_q, out_s, None, &y_in_b[..bd], &mut proj_b[..bd], b_len, d, d));
                    }
                    (LayerState::GqaAttn { k_cache, v_cache, pos, max_ctx }, MixerWeights::GqaAttn { q_q, q_s, q_b, k_q, k_s, k_b, v_q, v_s, v_b, out_q, out_s }) => {
                        let (n_heads, n_kv, hd) = (cfg.attn_heads, cfg.delta_heads, cfg.delta_head_dim);
                        let (q_dim, kv_dim) = (n_heads * hd, n_kv * hd);
                        timed!(t_proj, {
                            self.gemm(q_q, q_s, *q_b, &z_b[..bd], &mut gqa_q_b[..b_len * q_dim], b_len, q_dim, d);
                            self.gemm(k_q, k_s, *k_b, &z_b[..bd], &mut gqa_k_b[..b_len * kv_dim], b_len, kv_dim, d);
                            self.gemm(v_q, v_s, *v_b, &z_b[..bd], &mut gqa_v_b[..b_len * kv_dim], b_len, kv_dim, d);
                        });
                        timed!(t_mix[3], for t in 0..b_len {
                            self.gqa_token(
                                &mut gqa_q_b[t * q_dim..(t + 1) * q_dim],
                                &gqa_k_b[t * kv_dim..(t + 1) * kv_dim],
                                &gqa_v_b[t * kv_dim..(t + 1) * kv_dim],
                                &mut y_in_b[t * q_dim..(t + 1) * q_dim],
                                k_cache, v_cache, pos, *max_ctx, n_heads, n_kv, hd, &mut sc.scores,
                            );
                        });
                        timed!(t_proj, self.gemm(out_q, out_s, None, &y_in_b[..b_len * q_dim], &mut proj_b[..bd], b_len, d, q_dim));
                    }
                    _ => return Err(format!("LayerState / MixerWeights mismatch at L{i}")),
                }
                add_into(&mut x_b[..bd], &proj_b[..bd]);

                // Batched Shared SwiGLU + Expert-Grouped MoE GEMM
                exp_buckets.iter_mut().for_each(|b| b.clear());
                timed!(t_norm, for t in 0..b_len {
                    let zt = &mut z_b[t * d..(t + 1) * d];
                    self.backend.rmsnorm(&x_b[t * d..(t + 1) * d], lw.f_norm, zt);
                    if has_moe {
                        self.backend.gemv_f32(lw.router_w, None, zt, &mut sc.r_log, n_exp, d);
                        let (e0, p0, e1, p1) = top2_route(&sc.r_log, lw.exp_bias);
                        exp_buckets[e0].push((t, p0));
                        exp_buckets[e1].push((t, p1));
                    }
                });

                timed!(t_up, self.gemm(lw.sh_up_q, lw.sh_up_s, None, &z_b[..bd], &mut sh_u_b[..b_len * 2 * h_sh], b_len, 2 * h_sh, d));
                timed!(t_silu, {
                    for t in 0..b_len {
                        let su = &sh_u_b[t * 2 * h_sh..(t + 1) * 2 * h_sh];
                        silu_mul_slice(&su[..h_sh], &su[h_sh..], &mut sh_m_b[t * h_sh..(t + 1) * h_sh]);
                    }
                });
                timed!(t_dn, self.gemm(lw.sh_dn_q, lw.sh_dn_s, None, &sh_m_b[..b_len * h_sh], &mut sh_o_b[..bd], b_len, d, h_sh));
                add_into(&mut x_b[..bd], &sh_o_b[..bd]);

                // Expert-grouped GEMM: load each active expert ONCE for all tokens routed to it
                timed!(t_exp, for (e, bucket) in exp_buckets.iter().enumerate() {
                    let cnt = bucket.len();
                    if cnt == 0 {
                        continue;
                    }
                    for (k_i, &(t, _)) in bucket.iter().enumerate() {
                        exp_x[k_i * d..(k_i + 1) * d].copy_from_slice(&z_b[t * d..(t + 1) * d]);
                    }
                    let ((uq, us), (dq, ds)) = self.expert(lw, e);
                    self.gemm(uq, us, None, &exp_x[..cnt * d], &mut exp_u[..cnt * 2 * h_ex], cnt, 2 * h_ex, d);
                    for k_i in 0..cnt {
                        let eu = &exp_u[k_i * 2 * h_ex..(k_i + 1) * 2 * h_ex];
                        silu_mul_slice(&eu[..h_ex], &eu[h_ex..], &mut exp_m[k_i * h_ex..(k_i + 1) * h_ex]);
                    }
                    self.gemm(dq, ds, None, &exp_m[..cnt * h_ex], &mut exp_o[..cnt * d], cnt, d, h_ex);
                    for (k_i, &(t, p)) in bucket.iter().enumerate() {
                        let (dst, src) = (&mut x_b[t * d..(t + 1) * d], &exp_o[k_i * d..(k_i + 1) * d]);
                        for j in 0..d {
                            dst[j] += p * src[j];
                        }
                    }
                });
            }
            if c_idx + 1 == total_chunks && compute_last_logits {
                timed!(t_head, self.final_logits(&x_b[(b_len - 1) * d..bd], &mut sc.z, &mut sc.logits));
            }
        }
        if prof {
            eprintln!(
                "[PROFILE PREFILL n={}] norm+route={:.1}ms mixer_proj={:.1}ms mixer_seq={:.1}ms (rglru {:.1} / deltanet {:.1} / local {:.1} / gqa {:.1}) ffn_up={:.1}ms silu={:.1}ms ffn_dn={:.1}ms experts={:.1}ms head={:.1}ms",
                tok_ids.len(), t_norm, t_proj, t_mix.iter().sum::<f64>(), t_mix[0], t_mix[1], t_mix[2], t_mix[3], t_up, t_silu, t_dn, t_exp, t_head
            );
        }
        Ok(())
    }

    /// Streams generated tokens in real time using batched GEMM prefill + zero-alloc decode.
    /// Return `false` from `on_token` to stop generation early.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream<F>(&self, prompt_ids: &[usize], state: &mut EngineState, sc: &mut Scratch, max_new: usize, eos_id: usize, sampler_cfg: SamplerConfig, mut on_token: F) -> Result<(Vec<usize>, GenerateStats), String>
    where
        F: FnMut(usize) -> bool,
    {
        let mut stats = GenerateStats { prompt_tokens: prompt_ids.len(), generated_tokens: 0, prefill_ms: 0.0, decode_ms: 0.0 };
        if prompt_ids.is_empty() || max_new == 0 {
            return Ok((Vec::new(), stats));
        }

        let t_pre = std::time::Instant::now();
        self.prefill_tokens(prompt_ids, state, sc, true)?;
        stats.prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let t_dec = std::time::Instant::now();
        let mut sampler = Sampler::new(sampler_cfg);
        let mut history: Vec<usize> = Vec::with_capacity(prompt_ids.len() + max_new);
        history.extend_from_slice(prompt_ids);
        let mut out_ids = Vec::with_capacity(max_new);
        for step in 0..max_new {
            if step > 0 {
                self.step_token(out_ids[step - 1], state, sc, true)?;
            }
            let cur = sampler.sample(&mut sc.logits, &history);
            if cur == eos_id {
                break;
            }
            out_ids.push(cur);
            history.push(cur);
            if !on_token(cur) {
                break;
            }
        }
        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        stats.generated_tokens = out_ids.len();
        Ok((out_ids, stats))
    }
}
