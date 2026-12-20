//! Per-session recurrent / KV state (constant size, cloneable, zeroized on drop) and the
//! pre-allocated scratch that keeps token decode free of heap allocations.
use archipielago_format::ModelConfig;

#[derive(Clone)]
pub enum LayerState {
    RgLru { h: Vec<f32>, c: Vec<f32> },
    DeltaNet { s: Vec<f32>, c: Vec<f32> },
    LocalAttn { k_cache: Vec<f32>, v_cache: Vec<f32>, cache_len: usize, ring_head: usize, w: usize },
    /// FP16 KV cache.
    GqaAttn { k_cache: Vec<u16>, v_cache: Vec<u16>, pos: usize, max_ctx: usize },
}

#[derive(Clone)]
pub struct EngineState {
    pub layers: Vec<LayerState>,
}

impl EngineState {
    pub fn new(cfg: &ModelConfig) -> Self {
        let inner = cfg.delta_heads * cfg.delta_head_dim;
        let ahd = cfg.d_model / cfg.attn_heads;
        let layers = (0..cfg.n_layers)
            .map(|i| match cfg.layer_types[i] {
                0 => LayerState::RgLru { h: vec![0.0; cfg.rglru_m], c: vec![0.0; cfg.rglru_m * 3] },
                1 => LayerState::DeltaNet { s: vec![0.0; cfg.delta_heads * cfg.delta_head_dim * cfg.delta_head_dim], c: vec![0.0; inner * 3] },
                2 => {
                    let w = cfg.local_windows[i];
                    let n = cfg.attn_heads * w * ahd;
                    LayerState::LocalAttn { k_cache: vec![0.0; n], v_cache: vec![0.0; n], cache_len: 0, ring_head: 0, w }
                }
                3 => {
                    let max_ctx = cfg.local_windows[i].max(256);
                    let n = cfg.delta_heads.max(1) * max_ctx * cfg.delta_head_dim.max(ahd);
                    LayerState::GqaAttn { k_cache: vec![0u16; n], v_cache: vec![0u16; n], pos: 0, max_ctx }
                }
                other => panic!("Unknown layer type: {other}"),
            })
            .collect();
        Self { layers }
    }

    pub fn state_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|st| match st {
                LayerState::RgLru { h: a, c: b } | LayerState::DeltaNet { s: a, c: b } => (a.len() + b.len()) * 4,
                LayerState::LocalAttn { k_cache, v_cache, .. } => (k_cache.len() + v_cache.len()) * 4,
                LayerState::GqaAttn { k_cache, v_cache, .. } => (k_cache.len() + v_cache.len()) * 2,
            })
            .sum()
    }

    /// Zeroes all recurrent and attention state in-place for instant session reset.
    pub fn reset(&mut self) {
        for st in &mut self.layers {
            match st {
                LayerState::RgLru { h: a, c: b } | LayerState::DeltaNet { s: a, c: b } => {
                    a.fill(0.0);
                    b.fill(0.0);
                }
                LayerState::LocalAttn { k_cache, v_cache, cache_len, ring_head, .. } => {
                    k_cache.fill(0.0);
                    v_cache.fill(0.0);
                    *cache_len = 0;
                    *ring_head = 0;
                }
                LayerState::GqaAttn { k_cache, v_cache, pos, .. } => {
                    k_cache.fill(0);
                    v_cache.fill(0);
                    *pos = 0;
                }
            }
        }
    }
}

/// Zeroes a buffer with volatile writes the optimizer cannot elide (secure session teardown).
#[inline(never)]
pub(crate) fn volatile_zero<T: Copy + Default>(buf: &mut [T]) {
    for x in buf.iter_mut() {
        unsafe { std::ptr::write_volatile(x as *mut T, T::default()) };
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

impl Drop for EngineState {
    fn drop(&mut self) {
        for st in &mut self.layers {
            match st {
                LayerState::RgLru { h: a, c: b }
                | LayerState::DeltaNet { s: a, c: b }
                | LayerState::LocalAttn { k_cache: a, v_cache: b, .. } => {
                    volatile_zero(a);
                    volatile_zero(b);
                }
                LayerState::GqaAttn { k_cache, v_cache, .. } => {
                    volatile_zero(k_cache);
                    volatile_zero(v_cache);
                }
            }
        }
    }
}

/// Pre-allocated scratch buffers -> ZERO heap allocations during token decode.
pub struct Scratch {
    pub(crate) x: Vec<f32>,
    pub(crate) z: Vec<f32>,
    pub(crate) proj: Vec<f32>,
    pub(crate) vg: Vec<f32>,
    pub(crate) vc: Vec<f32>,
    pub(crate) dt1: Vec<f32>,
    pub(crate) dt2: Vec<f32>,
    pub(crate) y_rg: Vec<f32>,
    pub(crate) qkv: Vec<f32>,
    pub(crate) k_conv: Vec<f32>,
    pub(crate) alpha: Vec<f32>,
    pub(crate) beta: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) y_in: Vec<f32>,
    pub(crate) sh_u: Vec<f32>,
    pub(crate) sh_mid: Vec<f32>,
    pub(crate) sh_out: Vec<f32>,
    pub(crate) ex_u0: Vec<f32>,
    pub(crate) ex_m0: Vec<f32>,
    pub(crate) ex_o0: Vec<f32>,
    pub(crate) ex_u1: Vec<f32>,
    pub(crate) ex_m1: Vec<f32>,
    pub(crate) ex_o1: Vec<f32>,
    pub(crate) r_log: Vec<f32>,
    pub(crate) scores: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Scratch {
    pub fn new(cfg: &ModelConfig) -> Self {
        let d = cfg.d_model;
        let inner = cfg.delta_heads * cfg.delta_head_dim;
        let max_w = cfg.local_windows.iter().copied().max().unwrap_or(512).max(16);
        let z = |n: usize| vec![0.0f32; n];
        let (m, hs, he) = (cfg.rglru_m, cfg.h_shared, cfg.h_expert);
        Self {
            x: z(d), z: z(d), proj: z(d),
            vg: z(2 * m), vc: z(m), dt1: z(cfg.rglru_r), dt2: z(m), y_rg: z(m),
            qkv: z((3 * inner).max(3 * d)), k_conv: z(inner), alpha: z(cfg.delta_heads), beta: z(cfg.delta_heads),
            gate: z(inner), y_in: z(inner.max(d)),
            sh_u: z(2 * hs), sh_mid: z(hs), sh_out: z(d),
            ex_u0: z(2 * he), ex_m0: z(he), ex_o0: z(d),
            ex_u1: z(2 * he), ex_m1: z(he), ex_o1: z(d),
            r_log: z(cfg.num_experts), scores: z(max_w), logits: z(cfg.vocab_size),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn sample_config() -> ModelConfig {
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
        assert_eq!(Scratch::new(&cfg).logits.len(), cfg.vocab_size);
    }

    #[test]
    fn test_volatile_zero_clears_buffer() {
        let mut buf = vec![42.0f32; 128];
        volatile_zero(&mut buf);
        assert!(buf.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_state_clone_and_reset() {
        let mut st = EngineState::new(&sample_config());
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
