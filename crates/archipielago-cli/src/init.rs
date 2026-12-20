//! `archipielago init`: a brand-new CALF cartridge from a text corpus, with no Python and no base
//! model. Trains a ByteLevel BPE tokenizer on the corpus, then writes randomly initialized weights
//! (the CALF 1.1 recipe: RG-LRU / Gated DeltaNet / sliding-window attention, shared SwiGLU FFN and
//! top-2 MoE in every layer, no positional encoding) ready for `archipielago train --gpu`.
use archipielago_format::{f32_to_le_bytes, quantize_matrix, DwcCartridge, ModelConfig};
use archipielago_tok::train_tok1;

/// Tiny CALF 1.1 shape: ~1.15M parameters (~0.96M active per token) at the default 1,024 vocab.
fn calf_1m(vocab: usize) -> ModelConfig {
    ModelConfig {
        vocab_size: vocab,
        d_model: 128,
        n_layers: 4,
        attn_heads: 4,
        delta_heads: 4,
        delta_head_dim: 32,
        num_experts: 4,
        top_k: 2,
        h_shared: 96,
        h_expert: 64,
        pos_mode: 1,
        rglru_m: 256,
        rglru_r: 32,
        layer_types: vec![0, 1, 2, 1],
        local_windows: vec![128; 4],
    }
}

/// xorshift64* with Box-Muller normals: deterministic for a given seed.
struct Rng(u64);

impl Rng {
    fn u01(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn normal(&mut self, n: usize, std: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let (a, b) = (self.u01(), self.u01());
                std * (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
            })
            .collect()
    }
    fn uniform(&mut self, n: usize, bound: f32) -> Vec<f32> {
        (0..n).map(|_| bound * (2.0 * self.u01() - 1.0)).collect()
    }
}

fn linspace(n: usize, a: f32, b: f32) -> Vec<f32> {
    (0..n).map(|i| if n < 2 { a } else { a + (b - a) * i as f32 / (n - 1) as f32 }).collect()
}

/// Every tensor the inference engine and the hybrid GPU trainer read, randomly initialized:
/// N(0, 0.02) projections (residual outputs scaled by 1/sqrt(2L)), unit norms, PyTorch-default
/// uniform convolutions and gate projections, RG-LRU `log_rate` in [-1.5, 1.5] and DeltaNet decay
/// biases spread over [2.5, 12.5] (fast to slow heads), zero MoE routing biases.
pub fn init_tensors(c: &ModelConfig, seed: u64) -> Vec<(String, Vec<u8>)> {
    let mut rng = Rng(seed | 1);
    let (d, v, l) = (c.d_model, c.vocab_size, c.n_layers);
    let out_std = 0.02 / ((2 * l) as f32).sqrt();
    let mut t: Vec<(String, Vec<u8>)> = Vec::new();
    let quant = |t: &mut Vec<(String, Vec<u8>)>, name: String, w: Vec<f32>, rows: usize, cols: usize| {
        let (q, s) = quantize_matrix(&w, rows, cols, 0);
        t.push((format!("{name}.q"), q));
        t.push((format!("{name}.s"), s));
    };
    let f32v = |t: &mut Vec<(String, Vec<u8>)>, name: String, w: Vec<f32>| t.push((name, f32_to_le_bytes(&w)));

    quant(&mut t, "emb".into(), rng.normal(v * d, 0.02), v, d);
    quant(&mut t, "head".into(), rng.normal(v * d, 0.02), v, d);
    f32v(&mut t, "norm.w".into(), vec![1.0; d]);
    let (m, r) = (c.rglru_m, c.rglru_r);
    let (dh, dhd) = (c.delta_heads, c.delta_head_dim);
    let inner = dh * dhd;
    let (h_sh, h_ex, ne) = (c.h_shared, c.h_expert, c.num_experts);
    for i in 0..l {
        let nm = |s: &str| format!("L{i}.{s}");
        f32v(&mut t, nm("m_norm"), vec![1.0; d]);
        f32v(&mut t, nm("f_norm"), vec![1.0; d]);
        quant(&mut t, nm("sh_up"), rng.normal(2 * h_sh * d, 0.02), 2 * h_sh, d);
        quant(&mut t, nm("sh_dn"), rng.normal(d * h_sh, out_std), d, h_sh);
        match c.layer_types[i] {
            0 => {
                quant(&mut t, nm("in"), rng.normal(2 * m * d, 0.02), 2 * m, d);
                f32v(&mut t, nm("conv_w"), rng.uniform(4 * m, 0.5));
                f32v(&mut t, nm("conv_b"), rng.uniform(m, 0.5));
                let (bm, br) = (1.0 / (m as f32).sqrt(), 1.0 / (r as f32).sqrt());
                quant(&mut t, nm("dt1"), rng.uniform(r * m, bm), r, m);
                f32v(&mut t, nm("dt1_b"), rng.uniform(r, bm));
                quant(&mut t, nm("dt2"), rng.uniform(m * r, br), m, r);
                f32v(&mut t, nm("dt2_b"), rng.uniform(m, br));
                f32v(&mut t, nm("log_rate"), linspace(m, -1.5, 1.5));
                quant(&mut t, nm("out"), rng.normal(d * m, out_std), d, m);
            }
            1 => {
                quant(&mut t, nm("qkv"), rng.normal(3 * inner * d, 0.02), 3 * inner, d);
                f32v(&mut t, nm("conv_w"), rng.uniform(4 * inner, 0.5));
                f32v(&mut t, nm("conv_b"), rng.uniform(inner, 0.5));
                let bd = 1.0 / (d as f32).sqrt();
                f32v(&mut t, nm("alpha_w"), rng.uniform(dh * d, bd));
                f32v(&mut t, nm("alpha_b"), linspace(dh, 2.5, 12.5));
                f32v(&mut t, nm("beta_w"), rng.uniform(dh * d, bd));
                f32v(&mut t, nm("beta_b"), vec![0.0; dh]);
                quant(&mut t, nm("gate"), rng.normal(inner * d, 0.02), inner, d);
                f32v(&mut t, nm("out_norm_w"), vec![1.0; dhd]);
                quant(&mut t, nm("out"), rng.normal(d * inner, out_std), d, inner);
            }
            _ => {
                let hd = d / c.attn_heads.max(1);
                quant(&mut t, nm("qkv"), rng.normal(3 * d * d, 0.02), 3 * d, d);
                f32v(&mut t, nm("qn_w"), vec![1.0; hd]);
                f32v(&mut t, nm("kn_w"), vec![1.0; hd]);
                quant(&mut t, nm("out"), rng.normal(d * d, out_std), d, d);
            }
        }
        if ne > 0 {
            f32v(&mut t, nm("router_w"), rng.normal(ne * d, 0.02));
            f32v(&mut t, nm("exp_bias"), vec![0.0; ne]);
            quant(&mut t, nm("w_up"), rng.normal(ne * 2 * h_ex * d, 0.02), ne * 2 * h_ex, d);
            quant(&mut t, nm("w_dn"), rng.normal(ne * d * h_ex, out_std), ne * d, h_ex);
        }
    }
    t
}

/// Total and per-token active parameter counts of `c` (the MoE runs `top_k` of its experts).
pub fn param_counts(c: &ModelConfig) -> (usize, usize) {
    let (d, l) = (c.d_model, c.n_layers);
    let (m, r, inner, dh) = (c.rglru_m, c.rglru_r, c.delta_heads * c.delta_head_dim, c.delta_heads);
    let mut total = 2 * c.vocab_size * d + d;
    let mut experts = 0;
    for &ty in &c.layer_types[..l] {
        total += 2 * d + 3 * c.h_shared * d;
        total += match ty {
            0 => 3 * m * d + 7 * m + 2 * r * m + r,
            1 => 5 * inner * d + 5 * inner + 2 * dh * (d + 1) + c.delta_head_dim,
            _ => 4 * d * d + 2 * d / c.attn_heads.max(1),
        };
        if c.num_experts > 0 {
            total += c.num_experts * d;
            experts += c.num_experts * 3 * c.h_expert * d;
        }
    }
    let active = total + experts * c.top_k / c.num_experts.max(1);
    (total + experts, active)
}

/// `archipielago init <out.dwc> --data <corpus.txt> [--vocab N]`.
pub fn run(out: &str, data: &str, vocab: usize) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let text = std::fs::read_to_string(data).map_err(|e| format!("reading --data '{data}': {e}"))?;
    let tok = train_tok1(&text, vocab, &["<pad>", "<unk>", "<bos>", "<eos>"])?;
    let tok_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let cfg = calf_1m(vocab);
    let tensors = init_tensors(&cfg, 0x00C0_FFEE_CA1F);
    DwcCartridge::write_new(out, "calf.1.1.1m.int8", 0, 0, &cfg, &tensors, &tok)?;
    let (total, active) = param_counts(&cfg);
    println!("=== ARCHIPIELAGO INIT: CALF 1.1 ~1M (from scratch, zero Python) ===");
    println!("  Corpus     : {data} ({:.1} MB)", text.len() as f64 / 1e6);
    println!("  Tokenizer  : ByteLevel BPE, {vocab} tokens, trained in {tok_ms:.0} ms");
    println!(
        "  Arch       : {} layers {:?} (0=RG-LRU 1=DeltaNet 2=local attn), d={}, MoE {}x top-{}, NoPE",
        cfg.n_layers, cfg.layer_types, cfg.d_model, cfg.num_experts, cfg.top_k
    );
    println!("  Parameters : {:.3}M total, {:.3}M active per token", total as f64 / 1e6, active as f64 / 1e6);
    println!("  Chinchilla : ~{:.1}M training tokens (20 per parameter)", 20.0 * total as f64 / 1e6);
    println!("  Saved      : {out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_cartridge_loads_and_counts_match() {
        let cfg = calf_1m(512);
        let tensors = init_tensors(&cfg, 7);
        let text = "hola mundo, hola amigos. ".repeat(50);
        let tok = train_tok1(&text, 300, &["<pad>", "<unk>", "<bos>", "<eos>"]).unwrap();
        let p = std::env::temp_dir().join("archipielago_init_test.dwc");
        DwcCartridge::write_new(&p, "test", 0, 0, &cfg, &tensors, &tok).unwrap();
        let cart = DwcCartridge::open(&p).unwrap();
        assert_eq!(cart.header.config.layer_types, cfg.layer_types);
        assert_eq!(cart.tokenizer_bytes().unwrap(), &tok[..]);
        let stored: usize = cart
            .header
            .tensors
            .iter()
            .map(|(n, &(_, len))| if n.ends_with(".q") { len } else if n.ends_with(".s") || n.ends_with("exp_bias") { 0 } else { len / 4 })
            .sum();
        assert_eq!(stored, param_counts(&cfg).0);
        let engine = archipielago_core::ArchipielagoEngine::new(&cart, archipielago_hal::CpuSimdBackend::new(1));
        assert!(engine.is_ok(), "{:?}", engine.err());
        drop(cart);
        let _ = std::fs::remove_file(p);
    }
}
