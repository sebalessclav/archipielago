<p align="center">
  <img src="assets/logo.jpg" alt="Archipiélago Logo" width="140" />
</p>

# Archipiélago

**Run and fine-tune AI models anywhere — CPU, NVIDIA, AMD, or Intel GPU — with one tiny `<1 MiB` binary.**

No Python. No PyTorch. No CUDA Toolkit. No ROCm. Zero external Rust crates.

---

## 30-Second Quick Start

### 1. Build (100% offline)

```bash
cargo build --release --offline
```

### 2. Run a model (like `ollama`)

```bash
# Interactive offline coding chat (CPU)
archipielago run models/CALF_1_1_50M_SFT_int8.dwc

# Instant code completion (CPU)
archipielago run models/CALF_1_1_50M_SFT_int8.dwc "def is_prime(n):\n"

# Run 100% resident on your GPU (NVIDIA, AMD Radeon, or Intel Arc/UHD)
archipielago run models/CALF_1_1_50M_SFT_int8.dwc "def is_prime(n):\n" --gpu

# Start a headless OpenAI-compatible API server on http://127.0.0.1:8080
archipielago serve models/CALF_1_1_50M_SFT_int8.dwc [--gpu]

# Fine-tune on-device (pure Rust LoRA + AdamW + AVX2/FMA SIMD, outputs standalone .dwc)
archipielago train models/CALF_1_1_50M_SFT_int8.dwc --data corpus.txt --out models/tuned.dwc --steps 50

# Full-parameter training on the GPU (RG-LRU / DeltaNet / sliding-window / MoE, exact backprop through time)
archipielago train models/CALF_1_1_50M_SFT_int8.dwc --data corpus.txt --out models/tuned.dwc --steps 500 --device gpu
```

### 3. Check your hardware & benchmark

```bash
# List detected CPU and GPUs (NVIDIA / AMD / Intel)
archipielago devices

# Benchmark CPU or GPU
archipielago bench models/CALF_1_1_50M_SFT_int8.dwc
archipielago bench models/CALF_1_1_50M_SFT_int8.dwc --gpu
```

### 4. Pack any HuggingFace GQA model (`Qwen2.5` / `Llama`) into `.dwc`

```bash
python tools/pack_hf.py --repo Qwen/Qwen2.5-Coder-0.5B-Instruct --quant q4 --out models/qwen25_0.5b_q4.dwc
archipielago run models/qwen25_0.5b_q4.dwc "def is_prime(n: int) -> bool:\n" --gpu
```

---

## Verified Benchmarks (`● EMPÍRICO`, `Qwen2.5-Coder-0.5B-Instruct`, `v1.0.0`)

Measured apples-to-apples on the exact same laptop (`NVIDIA RTX 3050 Ti 4 GB` + `Intel Core i7-12650H 6T`), **zero Python, zero CUDA Toolkit**:

| Environment | Runtime | Format / Size | Cold Load | `Prefill 128` | `Decode T=1` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU (`RTX 3050 Ti`)** | **Archipiélago (`OpenCL`, 0 CUDA)** | **`Q4_0`** (`428.4 MiB`) | **`4.04 s`** (`1.49 ms` mmap) | **`270.8 tok/s`** | **`227.6 tok/s`** (`+20%` vs Ollama) |
| **GPU (`RTX 3050 Ti`)** | **Archipiélago (`OpenCL`, 0 CUDA)** | `INT8` (`606.8 MiB`) | **`3.91 s`** (`1.14 ms` mmap) | `53.9 tok/s` | **`212.8 tok/s`** |
| **GPU (`RTX 3050 Ti`)** | Ollama (`llama.cpp` CUDA) | `Q4_K_M` (`397.0 MiB`) | `6.45 s` | `259.8 tok/s` | `189.8 tok/s` |
| **CPU (`6T AVX2+FMA`)** | **Archipiélago (`AVX2+FMA`)** | **`Q4_0`** (`428.4 MiB`) | **`0.58 ms`** | **`65.8 tok/s`** | **`42.0 tok/s`** |
| **CPU (`6T AVX2+FMA`)** | Ollama (`llama.cpp`) | `Q4_K_M` (`397.0 MiB`) | `2,183.8 ms` | `251.3 tok/s` | `72.4 tok/s` |

---

## Architecture

| Crate | Role |
| :--- | :--- |
| `archipielago-format` | 64-byte aligned `DWC1 v2` binary cartridge loader (**zero-copy OS `mmap`**, `<0.5 ms` load) and native `INT8`/`Q4_0` cartridge writer |
| `archipielago-hal` | Vendor-neutral HAL: `ComputeBackend` trait; `cpu` (row-parallel GEMV/GEMM dispatch, `ARM64 NEON`, portable scalar), `x86` (`AVX2+FMA` kernels: `2×4` INT8 GEMM, `1×4`/`1×8` Q4_0 GEMM, L1-tiled SGEMM, Q8_0 activation GEMV), `pool` (lock-free `SpinPool`), `cl` (dynamically loaded OpenCL runtime shared by all GPU code) and `opencl` (hybrid CPU+GPU backend) |
| `archipielago-tok` | Native ByteLevel BPE tokenizer: compact `TOK1` binary or embedded HuggingFace `tokenizer.json` (arbitrary vocab size incl. `151K` Qwen2.5, zero Python) |
| `archipielago-core` | `engine` (CPU decode + chunked GEMM prefill for RG-LRU / DeltaNet / sliding-window / GQA layers with MoE), `gpu_engine` (fused full-GPU resident OpenCL engine, kernels in `kernels/resident.cl`), `trainer` (native on-device LoRA + AdamW, reuses the engine's mixer blocks), `gpu_hybrid_trainer` (full-parameter OpenCL training of hybrid cartridges, kernels in `kernels/train_hybrid.cl`), `state` (cloneable sessions, volatile zeroize on `Drop`), `sampler`, `math` |
| `archipielago-ffi` | C-ABI library (`include/archipielago.h`) with `arch_complete_stream` callback for Flutter, Swift, Kotlin, and C++ |
| `archipielago-cli` | Standalone `<1 MiB` headless CLI + OpenAI-compatible HTTP/SSE server (`run`, `train`, `serve`, `bench`, `devices`, `fim`, `info`) |

## Advanced Commands & Flags

```bash
# Fill-in-the-Middle (FIM)
archipielago fim models/CALF_1_1_50M_SFT_int8.dwc --prefix "def is_palindrome(s):\n" --suffix "\n" --gpu

# Select a specific GPU (e.g. integrated Intel/AMD GPU #1)
archipielago bench models/CALF_1_1_50M_SFT_int8.dwc --device gpu:1

# Sampling controls & server port
archipielago run models/CALF_1_1_50M_SFT_int8.dwc "def sort_list(a):\n" --temp 0.2 --rep-penalty 1.1 --max-new 64
archipielago serve models/CALF_1_1_50M_SFT_int8.dwc --port 8080 --threads 6
```

## License

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
