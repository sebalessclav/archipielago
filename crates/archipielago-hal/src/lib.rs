//! Hardware abstraction layer: the `ComputeBackend` trait, the multi-threaded SIMD CPU backend
//! (`cpu` over the `pool` worker pool, AVX2 kernels in `x86`), and OpenCL GPUs (`cl`, `opencl`).
pub mod cl;
mod cpu;
pub mod opencl;
mod pool;
#[cfg(target_arch = "x86_64")]
mod x86;

pub use cpu::CpuSimdBackend;
pub use opencl::{discover_gpus, AnyBackend, GpuDeviceInfo, OpenClGpuBackend};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Int8,
    Q4_0,
}

/// Compute backend used by the engines: x86_64 AVX2+FMA, ARM64 NEON, portable scalar, or OpenCL.
#[allow(clippy::too_many_arguments)]
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn threads(&self) -> usize;
    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]);
    fn gemv_f32(&self, w: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize);
    fn gemv_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize);
    /// Batched projection for prefill: `x_batch` is `[n_tok, k]`, `y_batch` is `[n_tok, m]`; each
    /// quantized weight row is loaded ONCE for all `n_tok` tokens.
    fn gemm_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x_batch: &[f32], y_batch: &mut [f32], n_tok: usize, m: usize, k: usize);
    fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32;
    /// Fused DeltaNet rank-1 state update + query readout for one head (hd x hd).
    fn deltanet_step(&self, s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], at: f32, bt: f32, hd: usize, y_out: &mut [f32]);
    /// Vectorized dst[i] += alpha * src[i].
    fn axpy_f32(&self, dst: &mut [f32], src: &[f32], alpha: f32);
    /// Runs `f(i)` once for every `i < n`, spread over the backend's threads in any order. `f` may use
    /// the vector helpers above but not `gemv_quant`/`gemm_quant`, which need the threads it occupies.
    fn parallel_for(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        (0..n).for_each(f);
    }
}

impl<B: ComputeBackend + ?Sized> ComputeBackend for &B {
    fn name(&self) -> &'static str {
        (**self).name()
    }
    fn threads(&self) -> usize {
        (**self).threads()
    }
    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]) {
        (**self).rmsnorm(x, w, out)
    }
    fn gemv_f32(&self, w: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        (**self).gemv_f32(w, bias, x, y, m, k)
    }
    fn gemv_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        (**self).gemv_quant(mode, q, s, bias, x, y, m, k)
    }
    fn gemm_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x_batch: &[f32], y_batch: &mut [f32], n_tok: usize, m: usize, k: usize) {
        (**self).gemm_quant(mode, q, s, bias, x_batch, y_batch, n_tok, m, k)
    }
    fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        (**self).dot_f32(a, b)
    }
    fn deltanet_step(&self, s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], at: f32, bt: f32, hd: usize, y_out: &mut [f32]) {
        (**self).deltanet_step(s, q, k, v, at, bt, hd, y_out)
    }
    fn axpy_f32(&self, dst: &mut [f32], src: &[f32], alpha: f32) {
        (**self).axpy_f32(dst, src, alpha)
    }
    fn parallel_for(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        (**self).parallel_for(n, f)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "mismatch at idx {i}: got {x}, expected {y} (diff={})",
                (x - y).abs()
            );
        }
    }

    #[test]
    fn test_rmsnorm_and_dot_parity() {
        let backend = CpuSimdBackend::new(2);
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.1).collect();
        let w: Vec<f32> = (0..64).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let mut out = vec![0.0f32; 64];
        backend.rmsnorm(&x, &w, &mut out);

        let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
        let inv = 1.0f32 / (ss + 1e-6).sqrt();
        let expected: Vec<f32> = x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect();
        approx_eq(&out, &expected, 1e-5);

        let dot_simd = backend.dot_f32(&x, &w);
        let dot_ref: f32 = x.iter().zip(w.iter()).map(|(&a, &b)| a * b).sum();
        assert!((dot_simd - dot_ref).abs() < 1e-4);
    }

    #[test]
    fn test_gemv_and_gemm_int8_parity() {
        let m = 400; // >= 384 to exercise persistent worker pool
        let k = 64;
        let n_tok = 4;
        let q: Vec<u8> = (0..(m * k)).map(|i| (((i * 37 + 11) % 251) as i32 - 125) as i8 as u8).collect();
        let s: Vec<f32> = (0..m).map(|i| 0.01 + ((i % 13) as f32) * 0.002).collect();
        let bias: Vec<f32> = (0..m).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let x_batch: Vec<f32> = (0..(n_tok * k)).map(|i| ((i % 29) as f32 - 14.0) * 0.07).collect();

        let mut expected = vec![0.0f32; n_tok * m];
        for t in 0..n_tok {
            let xt = &x_batch[t * k..(t + 1) * k];
            for row in 0..m {
                let mut acc = 0.0f32;
                for c in 0..k {
                    let qv = q[row * k + c] as i8 as f32;
                    acc += qv * xt[c];
                }
                expected[t * m + row] = acc * s[row] + bias[row];
            }
        }

        let backend = CpuSimdBackend::new(4);
        let mut y_gemv = vec![0.0f32; m];
        backend.gemv_quant(QuantMode::Int8, &q, &s, Some(&bias), &x_batch[0..k], &mut y_gemv, m, k);
        approx_eq(&y_gemv, &expected[0..m], 1e-3);

        let mut y_gemm = vec![0.0f32; n_tok * m];
        backend.gemm_quant(QuantMode::Int8, &q, &s, Some(&bias), &x_batch, &mut y_gemm, n_tok, m, k);
        approx_eq(&y_gemm, &expected, 1e-3);
    }

    #[test]
    fn test_gemv_and_gemm_q4_0_parity() {
        let m = 96;
        let k = 64; // 2 blocks of 32
        let n_tok = 3;
        let q: Vec<u8> = (0..(m * (k / 2))).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
        let s: Vec<f32> = (0..(m * (k / 32))).map(|i| 0.02 + ((i % 9) as f32) * 0.003).collect();
        let x_batch: Vec<f32> = (0..(n_tok * k)).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();

        let mut expected = vec![0.0f32; n_tok * m];
        let n_blocks = k / 32;
        for t in 0..n_tok {
            let xt = &x_batch[t * k..(t + 1) * k];
            for row in 0..m {
                let mut acc = 0.0f32;
                for b in 0..n_blocks {
                    let scale = s[row * n_blocks + b];
                    let q_base = row * (k / 2) + b * 16;
                    let x_base = b * 32;
                    let mut bacc = 0.0f32;
                    for j in 0..16 {
                        let byte = q[q_base + j];
                        let lo = ((byte & 0x0F) as i32 - 8) as f32;
                        let hi = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                        bacc += lo * xt[x_base + j] + hi * xt[x_base + 16 + j];
                    }
                    acc += bacc * scale;
                }
                expected[t * m + row] = acc;
            }
        }

        // Exact FP32 activation reference (dot2_q4_0_avx2 & gemm_1x4_q4_0_avx2 operate in full FP32).
        let q8 = false;
        let reference = |x: &[f32]| -> Vec<f32> {
            let n = x.len() / k;
            let mut out = vec![0.0f32; n * m];
            for t in 0..n {
                let mut xt = x[t * k..(t + 1) * k].to_vec();
                if q8 {
                    for block in xt.chunks_mut(32) {
                        let sc = block.iter().fold(1e-8f32, |a, v| a.max(v.abs())) / 127.0;
                        for v in block {
                            *v = (*v / sc).round().clamp(-127.0, 127.0) * sc;
                        }
                    }
                }
                for row in 0..m {
                    let mut acc = 0.0f32;
                    for b in 0..n_blocks {
                        let mut bacc = 0.0f32;
                        for j in 0..16 {
                            let byte = q[row * (k / 2) + b * 16 + j];
                            let lo = ((byte & 0x0F) as i32 - 8) as f32;
                            let hi = ((byte >> 4) as i32 - 8) as f32;
                            bacc += lo * xt[b * 32 + j] + hi * xt[b * 32 + 16 + j];
                        }
                        acc += bacc * s[row * n_blocks + b];
                    }
                    out[t * m + row] = acc;
                }
            }
            out
        };

        let backend = CpuSimdBackend::new(4);
        let mut y_gemv = vec![0.0f32; m];
        backend.gemv_quant(QuantMode::Q4_0, &q, &s, None, &x_batch[0..k], &mut y_gemv, m, k);
        approx_eq(&y_gemv, &reference(&x_batch[0..k]), 1e-4);

        // Fewer than 4 tokens take the exact f32 path.
        let mut y_gemm = vec![0.0f32; n_tok * m];
        backend.gemm_quant(QuantMode::Q4_0, &q, &s, None, &x_batch, &mut y_gemm, n_tok, m, k);
        approx_eq(&y_gemm, &expected, 1e-3);

        // 5 tokens cover the 1x4 kernel and its tail.
        let x5: Vec<f32> = (0..(5 * k)).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let mut y5 = vec![0.0f32; 5 * m];
        backend.gemm_quant(QuantMode::Q4_0, &q, &s, None, &x5, &mut y5, 5, m, k);
        approx_eq(&y5, &reference(&x5), 1e-4);
    }

    #[test]
    fn test_deltanet_step_and_axpy_parity() {
        let hd = 32;
        let mut s_simd: Vec<f32> = (0..(hd * hd)).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
        let mut s_ref = s_simd.clone();
        let q: Vec<f32> = (0..hd).map(|i| ((i as f32) - 15.0) * 0.05).collect();
        let k: Vec<f32> = (0..hd).map(|i| ((i as f32) - 10.0) * 0.04).collect();
        let v: Vec<f32> = (0..hd).map(|i| ((i % 11) as f32 - 5.0) * 0.08).collect();
        let (at, bt) = (0.92f32, 0.35f32);

        let mut y_simd = vec![0.0f32; hd];
        let mut y_ref = vec![0.0f32; hd];
        for r in 0..hd {
            let row = &mut s_ref[r * hd..(r + 1) * hd];
            let mut dk = 0.0f32;
            for c in 0..hd {
                row[c] *= at;
                dk += row[c] * k[c];
            }
            let err = bt * (v[r] - dk);
            let mut dq = 0.0f32;
            for c in 0..hd {
                row[c] += err * k[c];
                dq += row[c] * q[c];
            }
            y_ref[r] = dq;
        }

        let backend = CpuSimdBackend::new(2);
        backend.deltanet_step(&mut s_simd, &q, &k, &v, at, bt, hd, &mut y_simd);
        approx_eq(&y_simd, &y_ref, 1e-5);
        approx_eq(&s_simd, &s_ref, 1e-5);

        let mut dst = vec![1.0f32; 40];
        let src: Vec<f32> = (0..40).map(|i| i as f32 * 0.5).collect();
        backend.axpy_f32(&mut dst, &src, 0.25);
        let exp_axpy: Vec<f32> = src.iter().map(|&v| 1.0 + 0.25 * v).collect();
        approx_eq(&dst, &exp_axpy, 1e-6);
    }

    #[test]
    fn parallel_for_runs_every_index_once_and_interleaves_with_gemv() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let backend = CpuSimdBackend::new(4);
        for n in [0usize, 1, 3, 4, 97, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            backend.parallel_for(n, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "n={n}");
            // A projection right after a task list must still see the pool in a clean state.
            let (m, k) = (512, 32);
            let q = vec![1u8; m * k];
            let s = vec![0.5f32; m];
            let x = vec![1.0f32; k];
            let mut y = vec![0.0f32; m];
            backend.gemv_quant(QuantMode::Int8, &q, &s, None, &x, &mut y, m, k);
            assert!(y.iter().all(|&v| v == 16.0));
        }
    }

    #[test]
    fn test_opencl_gpu_discovery_and_parity() {
        let gpus = discover_gpus();
        if gpus.is_empty() {
            return;
        }
        if let Ok(gpu) = OpenClGpuBackend::new(0, 4) {
            let cpu = CpuSimdBackend::new(4);
            let (n_tok, m, k) = (8, 512, 64);
            let q: Vec<u8> = (0..(m * k)).map(|i| (((i * 31 + 7) % 251) as i32 - 125) as i8 as u8).collect();
            let s: Vec<f32> = (0..m).map(|i| 0.01 + ((i % 11) as f32) * 0.002).collect();
            let bias: Vec<f32> = (0..m).map(|i| ((i % 5) as f32 - 2.0) * 0.05).collect();
            let x: Vec<f32> = (0..(n_tok * k)).map(|i| ((i % 23) as f32 - 11.0) * 0.06).collect();
            let mut y_cpu = vec![0.0f32; n_tok * m];
            let mut y_gpu = vec![0.0f32; n_tok * m];
            cpu.gemm_quant(QuantMode::Int8, &q, &s, Some(&bias), &x, &mut y_cpu, n_tok, m, k);
            gpu.gemm_quant(QuantMode::Int8, &q, &s, Some(&bias), &x, &mut y_gpu, n_tok, m, k);
            approx_eq(&y_gpu, &y_cpu, 1e-2);
        }
    }
}
