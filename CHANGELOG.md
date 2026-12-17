# Changelog

All notable changes to **Archipiélago** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Conventional Commits](https://www.conventionalcommits.org/).

## [0.9.0] - 2026-12-14

### Added
- **Native On-Device Training (`archipielago train`):** Pure-Rust zero-dependency LoRA + Norm fine-tuning engine (`NativeTrainer`) with AVX2+FMA SIMD transposed kernels, multi-threaded token-parallel backward (`std::thread::scope`), AdamW optimizer, cosine LR schedule, gradient clipping, and gradient accumulation (`--grad-accum`).
- **Native `DWC1 v2` Cartridge Writer (`archipielago-format`):** Merges trained LoRA adapters into base FP32 weights, re-quantizes to `INT8` or `Q4_0`, and writes standalone 64-byte aligned `.dwc` cartridges with zero Python.
- Finite-difference numerical gradient verification tests (`RMSNorm`, `SwiGLU`, `LoRA`, `Cross-Entropy`) and `INT8`/`Q4_0` quantization round-trip tests (`17/17` workspace tests passing).

## [0.8.0] - 2026-12-13

### Added
- Full-GPU `--gpu` support inside `archipielago serve` (headless OpenAI-compatible HTTP/SSE server).
- Official Archipiélago "A" atoll logo (`assets/logo.jpg`) and SVG icon (`assets/favicon.svg`).
- Open-source governance files (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, GitHub Actions CI, and issue/PR templates).

## [0.7.0] - 2026-12-13

### Added
- Simple `ollama`-style CLI UX: `archipielago run <model.dwc> ["prompt"] [--gpu]`, `archipielago serve`, `archipielago bench`, `archipielago devices`.

### Changed
- **Performance (`GPU`):** Fused OpenCL kernels (FFN Norm + Router + Top-2 Softmax, Shared + Top-2 Experts Up/SwiGLU, Down/Combine, residual-add GEMV, and 4-row `__local`-cached LM Head), reducing per-token launches from ~130 to ~50 and reaching **781–835 tok/s** on RTX 3050 Ti and **307 tok/s** on Intel UHD Graphics without CUDA or ROCm.

## [0.6.0] - 2026-12-13

### Added
- 100% **Full-GPU Resident OpenCL engine** (`GpuResidentEngine`) keeping all layers, `O(1)` state, and MoE routing inside VRAM with zero PCIe sync between layers (runs on NVIDIA, AMD, and Intel GPUs).

## [0.5.0] - 2026-12-13

### Added
- Vendor-neutral OpenCL GPU discovery (`archipielago devices`) and multi-device `AnyBackend` router.
- Built-in zero-dependency OpenAI-compatible HTTP/SSE server (`archipielago serve`: `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`).

## [0.4.0] - 2026-12-13

### Added
- **Zero-copy OS `mmap`** cartridge loader (`CreateFileMappingW`/`MapViewOfFile` on Windows, `mmap` on Unix) achieving **0.24–0.79 ms** cold load and **64.4 MiB** peak process RAM on CPU.
- `AVX2+FMA` `2×4` INT8 GEMM microkernel, software prefetching, SIMD RMSNorm, AXPY, and vectorized recurrent state update.
- Real-time token streaming (`generate_stream`), deterministic sampling (`temperature`, `top_k`, `top_p`, `rep_penalty`), `EngineState::clone`/`reset`, and C-ABI `arch_complete_stream`.

## [0.3.0] - 2026-12-13

### Added
- Pre-resolved zero-lookup layer tensor views and expert-grouped batched GEMM prefill (`prefill_tokens`).
- Offline interactive `repl` mode and automated workspace unit test suite (`cargo test --offline`).

## [0.2.0] - 2026-12-13

### Added
- Initial pure-Rust `std`-only workspace (`archipielago-format`, `archipielago-hal`, `archipielago-tok`, `archipielago-core`, `archipielago-ffi`, `archipielago-cli`) under **Apache-2.0**.
