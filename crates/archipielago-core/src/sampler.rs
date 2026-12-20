//! Token sampling: greedy argmax, temperature + top-k + top-p, and repetition penalty.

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
    /// Reused (token, scaled logit) candidates, so sampling allocates nothing after the first token.
    top: Vec<(usize, f32)>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self { cfg, rng_state: seed, top: Vec::new() }
    }

    /// xorshift64* (zero-dependency deterministic PRNG) mapped to [0, 1).
    #[inline(always)]
    fn next_f32(&mut self) -> f32 {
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
            for &tid in &history[history.len().saturating_sub(64)..] {
                if let Some(l) = logits.get_mut(tid) {
                    if *l > 0.0 { *l /= rp } else { *l *= rp }
                }
            }
        }

        if self.cfg.temperature <= 1e-5 {
            return logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
        }

        let inv_t = 1.0f32 / self.cfg.temperature;
        let k = self.cfg.top_k.max(1).min(logits.len());
        let mut top = std::mem::take(&mut self.top);
        top.clear();
        top.extend(logits.iter().enumerate().map(|(i, &v)| (i, v * inv_t)));
        top.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        top.truncate(k);
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_l = top[0].1;
        let mut sum = 0.0f32;
        for (_, v) in top.iter_mut() {
            *v = crate::math::expf(*v - max_l);
            sum += *v;
        }
        let inv_sum = 1.0f32 / sum.max(1e-12);
        let mut cum = 0.0f32;
        let mut cutoff = top.len();
        for (i, (_, p)) in top.iter_mut().enumerate() {
            *p *= inv_sum;
            cum += *p;
            if cum >= self.cfg.top_p {
                cutoff = i + 1;
                break;
            }
        }
        top.truncate(cutoff);
        let renorm: f32 = top.iter().map(|(_, p)| *p).sum();
        let r = self.next_f32() * renorm;
        let mut acc = 0.0f32;
        let pick = top.iter().find(|&&(_, p)| {
            acc += p;
            acc >= r
        });
        let id = pick.unwrap_or(&top[0]).0;
        self.top = top;
        id
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sampler_greedy_and_rep_penalty() {
        let mut logits = vec![0.1, 2.5, 5.0, 4.0];
        assert_eq!(Sampler::new(SamplerConfig::default()).sample(&mut logits, &[]), 2);
        // With rep_penalty=2.0 on token 2, logit[2]=5.0/2.0=2.5 < logit[3]=4.0 -> picks 3
        let mut s_rep = Sampler::new(SamplerConfig { temperature: 0.0, rep_penalty: 2.0, ..Default::default() });
        assert_eq!(s_rep.sample(&mut logits, &[2]), 3);
    }
}
