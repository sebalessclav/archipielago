# Changelog

All notable changes to **Archipiélago** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Conventional Commits](https://www.conventionalcommits.org/).

## [Unreleased]

### Added
- **Full-parameter GPU training for hybrid cartridges** (`GpuHybridTrainer`, `train --device gpu`): RG-LRU, Gated DeltaNet, sliding-window attention, shared SwiGLU and top-2 MoE layers in any order, INT8 or Q4_0. Until now hybrid models (CALF) could only be trained with CPU LoRA on the mixer output and FFN, without gradients through the recurrences.
  - Exact backward pass: backprop through time for RG-LRU (clamp masks included) and DeltaNet (state checkpoints every 16 tokens, recomputed per segment with the state in registers), flash-style recomputation for attention, and gradients through the top-2 routing weights. Every trained tensor passes finite-difference checks, and the forward loss matches the CPU engine to 1e-7 (INT8).
  - FP32 master weights, AdamW with global gradient-norm clipping, batch picked to fit VRAM; checkpoints are standalone `.dwc` files requantized to the source format.
  - Kernels: 128x128 GEMM tiles with double-buffered local memory and float4 loads, split-K for long-K products with few output tiles, blocked sliding-window attention (16 rows per group, 32-row chunks in local memory, online softmax), and a DeltaNet scan with the state in a local tile.
  - CALF 50M on an RTX 3050 Ti Laptop: 73.6M parameters, 2048 tokens per step in ~240 ms (~8,500 tok/s steady). On held-out Rust code, 60 steps (18 s) took the loss from 5.41 to 3.00.
  - `ARCHIPIELAGO_PROFILE=1` times every trainer kernel (`take_profile`).
  - Auxiliary-loss-free MoE load balancing (`expert_balance`, DeepSeek-V3 style): after every step each expert's routing bias moves 1e-3 towards an even share of the slots, and saved cartridges carry the updated biases. `train --gpu` turns it on; `expert_load()` reports the shares.
  - `train --gpu` keeps the last 1% of corpora of 1M+ tokens out of training and reports a held-out loss (with the busiest expert's share) every 5 log lines; `--batch N` sets the sequences per step; long runs warm up over 2% of the steps (up to 1,000).
- **`archipielago init <out.dwc> --data <corpus.txt> [--vocab N]`: a new CALF 1.1 model from scratch, with no Python and no base model.** It trains a ByteLevel BPE tokenizer on the corpus (`archipielago_tok::train_tok1`) and writes randomly initialized weights (`DwcCartridge::write_new`) in the CALF 1.1 layout: RG-LRU / DeltaNet / sliding-window / DeltaNet layers, shared SwiGLU and 4-expert top-2 MoE in every layer, no positional encoding; 1.155M parameters (0.959M active) at 1,024 tokens.
  - CALF 1.1 1M trained on 243 public-domain Spanish books from Project Gutenberg (92 MB, 35.8M tokens), Chinchilla-sized (23.1M tokens, 20 per parameter): 3 min 39 s on an RTX 3050 Ti Laptop at ~105,000 tok/s. Held-out loss 6.95 -> 3.47 (perplexity 32, ~1.95 bits per byte); the busiest expert takes 39% of the slots (25% is even). The model decodes at ~2,500 tok/s on the CPU and ~3,400-5,100 tok/s on the GPU, the same after 17,600 tokens of context as after 170.
- `serve`: `stop` sequences (string or array), `top_p`, `top_k`, `seed` and `max_completion_tokens`; responses carry `id`, `created` and `usage.total_tokens`, chat streams open with a `role` chunk and close with a `finish_reason` chunk, and errors use the OpenAI `{"error":{"message","type"}}` shape.
- `archipielago-tok`: `decode_bytes` and `Utf8Stream`, an incremental decoder for streaming token output.
- `archipielago-tok`: cartridges whose embedded tokenizer is a HuggingFace `tokenizer.json` (ByteLevel BPE) now load, through a small built-in JSON reader. The shipped `CALF_1_1_50M_SFT_q4_0` and `CALF_1_1_50M_BASE_int8` cartridges used to panic in `run` / `serve` / `complete`; the JSON path encodes exactly like `TOK1` (verified on 145k tokens).
- Full-GPU `serve` samples: `temperature`, `top_p`, `top_k`, `repetition_penalty` and `seed` now work on `--gpu` (greedy requests still take the on-device argmax).
- `GpuResidentEngine::step_token_logits`, `prefill_tokens_logits` and `read_logits` return the full logits row.
- `GpuResidentEngine::decode_greedy`: greedy decoding that feeds each argmax back on the device and reads token i while token i+1 runs (`run`, `complete`, `fim`, greedy `serve` requests and the GPU `bench` use it). `one_launch_decode()`, `int8_prefill()` and `tensor_core_prefill()` report which fast paths passed their start-up checks.
- `archipielago-hal`: `ClRuntime::sub_buffer`, `pinned` (page-locked host memory), `read_async` / `wait`; kernels built on NVIDIA see `ARCHIPIELAGO_NV` and may use inline PTX.
- `ARCHIPIELAGO_PROFILE=1` breaks CPU prefill time down by stage, with the sequential mixer time split per layer type.
- `train --gpu` runs the hybrid trainer's GEMMs on NVIDIA tensor cores (`mma.sync` BF16 operands, FP32 sums; FP32 master weights and AdamW), after a start-up check against the FP32 kernels. CALF 50M (B=8, T=256, RTX 3050 Ti): 241.5 → 151.7 ms/step (~13,500 tok/s), same loss curve. `ARCHIPIELAGO_TRAIN_FP32=1` or gradient-check (`precise`) mode keeps FP32. The CLI prints which GEMMs it uses.
- Dense GQA prefill attention (Qwen2.5 / Llama) on NVIDIA tensor cores for head size 64: tiled flash attention with `mma.sync` FP16 (FP32 softmax and sums); other head sizes 64-128 use a tiled FP32 flash kernel. Qwen2.5-Coder 0.5B Q4, 1024-token prompt: ~2,000 → ~10,500 tok/s. `ARCHIPIELAGO_ATTN_FP32=1` keeps the FP32 kernel.
- `bench --gpu` also reports a warm 1024-token prefill and decoding on top of that context.

### Changed
- The dense GQA decode megakernel splits attention over the history ("flash decoding"): one unit per KV head and chunk serves every query head of that KV head, so the cache is read once per group and all work-groups share the work (before, one group per query head walked the whole history on 64 of 256 lanes). Prefill runs in 512-token chunks (was 128). Qwen2.5-Coder 0.5B, decoding at 1024 tokens of context: ~140 → ~160-185 tok/s.
- Quantizing a cartridge (`save`, checkpoints) rounds without the libm `round` call: saving CALF went from 3.6 s to 1.0 s. Results equal `f32::round` on every f32 input except ±0.49999997, which now rounds to 0 as it should (the platform `roundf` gave ±1).
- **Performance (`CPU`):** 4-5x faster decode and ~1.8x faster prefill on a 10-core laptop, ~3x faster CPU training, all with bit-identical outputs.
  - The worker pool no longer waits for every worker to check in: threads claim 4-row-aligned chunks from one packed atomic word, so a parked or slow worker cannot stall a projection and decode now scales with threads (it used to get slower past 4).
  - Scalar `exp` / `ln_1p` (SiLU, sigmoid, softplus, softmax tails, MoE routing, sampling and the vocab-wide training softmax) use correctly rounded f64 polynomials instead of the Windows UCRT functions, which cost ~300 ns a call; results are bit-identical.
  - The sampler reuses its candidate buffer instead of allocating a vocab-sized vector per token.
- **Performance (full GPU):** prefill ~26x faster (470 -> 12,100 tok/s on an RTX 3050 Ti Laptop, int8; q4_0 447 -> 12,300) and decode ~1.6x faster (391 -> 640 tok/s); same greedy outputs.
  - Prefill runs every layer type batched: tiled GEMMs (expert-grouped for MoE, one launch for all experts), chunk-parallel RG-LRU / DeltaNet / sliding-window kernels, instead of falling back to token-by-token steps for hybrid models.
  - Decode is bound by the ~23 us cost of each OpenCL launch, so the step is fused into fewer kernels: one multi-projection GEMV, conv and recurrence folded into the RG-LRU / DeltaNet kernels, norm + router + top-2 + SwiGLU in one FFN kernel, and down-projection + combine in another. 26 superseded kernels were removed.
- **Performance (CPU prefill):** a further ~1.6x (557-token prompt: ~1000 -> ~600 ms), bit-identical.
  - The pool runs generic task lists (`ComputeBackend::parallel_for`); RG-LRU channels, DeltaNet heads / state-row blocks and sliding-window heads are spread over the threads. DeltaNet advances 8 state rows as SIMD lanes and computes its conv taps from the chunk instead of sequentially. Sequential mixer time: 540 -> ~100 ms.
  - `expf` no longer calls libm `round` (a function call on baseline x86_64); same bits on every f32 input, checked exhaustively.
- **Performance (full GPU, dense GQA models such as Qwen2.5 / Llama):** decode ~1.5x and prefill ~5x. Qwen2.5-Coder-0.5B q4_0 on an RTX 3050 Ti Laptop, 120-token prompts: decode 156 -> 232 tok/s (Ollama 0.40 on the same machine: 220), prefill 1,250 -> ~6,500 tok/s (Ollama: 6,030).
  - Decode was bound by the CPU cost of ~125 OpenCL launches per token (~35 us each), not by the GPU. It now runs as one persistent kernel per token (`gqa_token`): two work-groups per compute unit run every phase (norm + QKV, attention with the KV write, output projection, SwiGLU up, down projection, LM head, argmax) and meet at a global barrier between phases. A barrier that waits too long flags an error instead of hanging, and a start-up self-test against the multi-launch path decides whether it is used. Same outputs; `ARCHIPIELAGO_MULTI_LAUNCH=1` forces the old path.
  - Batched GEMMs use 64x64 tiles with 4x4 outputs per thread (bit-identical to the previous 32x32 kernel, ~2.2x faster). On NVIDIA they quantize activations to int8 per 32-wide block (as llama.cpp's Q8_1) and use `dp4a` dot products, after a start-up check against the FP32 kernel; greedy text can drift from the FP32 path after many tokens. `ARCHIPIELAGO_GPU_FP32_PREFILL=1` keeps FP32.
  - On NVIDIA, prefill GEMMs whose shapes allow it run on the int8 tensor cores (`mma.sync` m16n8k32 through inline PTX, 32x128 tiles), with the same per-block activation quantization and bit-identical results to the `dp4a` kernel; a start-up check compares the two. Activations are quantized once, by the kernel that produces them (RMS-norm, attention, SwiGLU), and Q/K/V are one launch.
  - The GQA KV-cache write is fused into the attention kernel.
- **Performance (full GPU, hybrid models such as CALF):** decode ~2.5-3x. CALF 50M on an RTX 3050 Ti Laptop: int8 575 -> ~1,300-1,500 tok/s, q4_0 477 -> ~1,600 tok/s; same greedy outputs. The per-token cost no longer depends on the context: CALF q4_0 decodes at ~1,620 tok/s after a 135-token prompt and ~1,595 after 2,565 tokens, while Qwen2.5-0.5B drops from 229 to 140 tok/s over the same range.
  - Decode runs as one persistent kernel per token (`hyb_token`), like `gqa_token`: 64-lane groups run every RG-LRU / DeltaNet / sliding-window / MoE phase with the multi-launch kernels' own bodies and meet at a grid barrier between phases. Each group stages and RMS-norms its input once per phase (and the MoE router once per FFN) and computes four rows at a time; the LM head keeps per-group argmax partials. Recurrent state and window caches live in one buffer that the multi-launch path also uses.
  - The number of groups per compute unit is the largest of 8 / 6 / 4 / 2 that passes the start-up self-test (every group must be resident for the barrier); `ARCHIPIELAGO_HYB_GROUPS` pins it, `ARCHIPIELAGO_MULTI_LAUNCH=1` forces the old path.
  - The DeltaNet state is stored column-major, so the 64 lanes of a head read and write it in contiguous runs (the DeltaNet step went from ~33 to ~13 us, prefill included).
  - Groups waiting at a grid barrier poll with plain loads and back off with `nanosleep` on NVIDIA, leaving the memory system to the groups still working.
- `serve`: the CPU and full-GPU servers share one request loop.
- **Code organization:** `archipielago-core/lib.rs` split into `engine`, `state`, `sampler` and `math`; `archipielago-hal/lib.rs` split into `cpu`, `x86`, `pool`; a single `cl` OpenCL runtime (`ClRuntime`, `KernelArg`) now backs both the hybrid backend and the GPU-resident engine, whose OpenCL C sources moved to `.cl` files. Decode, prefill and training share the same per-token mixer blocks. Outputs are bit-identical to the previous version.

### Fixed
- Full-GPU dense GQA models (Qwen2.5 / Llama) silently lost context past 2,048 tokens: the KV cache was capped at 2,048 positions and every later token overwrote the last slot, so the model attended to the wrong history. The cache now holds 32,768 positions by default (`ARCHIPIELAGO_GPU_CTX` sets another size), cut down only if K and V of every layer would not fit in 3/4 of VRAM next to the weights; Qwen2.5-0.5B uses 384 MiB for 32k. The cache is allocated without a host-side zero fill, so start-up time does not change.
  - The attention kernels (multi-launch decode, `gqa_token` and batched prefill) take the softmax in 2,048-position tiles in local memory with a running maximum and sum (online softmax), instead of one 2,048-entry score buffer. Histories of up to 2,048 positions give the same results as before; short-context speed is unchanged (Qwen2.5-0.5B q4_0: ~6,500 tok/s prefill). A 3,576-token prompt gives the same greedy text with the one-launch and multi-launch paths.
  - Sequences longer than the cache are refused instead of clamped: `prefill_tokens_argmax`, `prefill_tokens_logits`, `step_token_argmax` and `step_token_logits` return `Err` before running anything, and `decode_greedy` stops with `Err` once the cache is full (`max_context()` and `context_room()` give the limits). The full-GPU server takes its prompt limit from `max_context()`, no longer a fixed 2,048.
  - A cartridge's `local_windows` entry for a GQA layer is only the KV size it was packed with (`pack_hf.py --window`, 2,048 by default). The CPU engine still caps the context there.
- Full-GPU GQA attention (Qwen2.5 / Llama, prefill and decode) had a race: lanes could read the softmax maximum after another warp had overwritten it with a partial sum, giving NaN logits and output like `!!!!`. Prompts of 30-55 words failed 40 times in 78 runs; 0 now.
- Full-GPU `complete` ignored `--temp`, `--top-k`, `--top-p` and `--rep-penalty` and always decoded greedily; it now samples when asked (greedy runs keep the on-device argmax). It also printed token by token, so characters split across tokens came out as U+FFFD.
- `train --gpu` no longer builds a GPU inference engine it never uses before starting the trainer.
- `NativeTrainer` no longer panics on dense (`num_experts = 0`) cartridges, and trains GQA (`Qwen2.5` / `Llama`) layers instead of rejecting them.
- `DWC1` header parsing returns an error instead of panicking on truncated or corrupt files.
- `serve` streams no longer turn characters split across tokens (CJK, emoji) into U+FFFD, and `/v1/chat/completions` with an empty `messages` list returns 400 for every cartridge.

### Removed
- Unused code paths: packed-panel Q4_0 GEMM kernel, unused Q8_0 activation sums, and two unused GPU kernels (`gemv_128`, `gqa_meta`).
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
