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
archipielago run models/model_60m_int8.dwc

# Instant code completion (CPU)
archipielago run models/model_60m_int8.dwc "def is_prime(n):\n"

# Run 100% resident on your GPU (NVIDIA, AMD Radeon, or Intel Arc/UHD)
archipielago run models/model_60m_int8.dwc "def is_prime(n):\n" --gpu

# Start a headless OpenAI-compatible API server on http://127.0.0.1:8080
archipielago serve models/model_60m_int8.dwc [--gpu]

# Fine-tune on-device (pure Rust LoRA + AdamW + AVX2/FMA SIMD, outputs standalone .dwc)
archipielago train models/model_60m_int8.dwc --data corpus.txt --out models/tuned.dwc --steps 50
```

### 3. Check your hardware & benchmark

```bash
# List detected CPU and GPUs (NVIDIA / AMD / Intel)
archipielago devices

# Benchmark CPU or GPU
archipielago bench models/model_60m_int8.dwc
archipielago bench models/model_60m_int8.dwc --gpu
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

## Verified Multi-Hardware Benchmarks (`● EMPÍRICO`, 60M LRA Model, v0.8.0)

Measured locally on the same laptop running a **60M-parameter LRA model** (`INT8 .dwc`, `71.76 MiB`, embedded `TOK1` BPE, `1.63 MiB` `O(1)` state, zero Python, zero CUDA Toolkit, zero ROCm):

| Backend / Hardware | Cold Load (`mmap`) | `Prefill 128` | `Decode T=1` | Latency / tok | vs PyTorch CUDA (`44.2 tok/s`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Archipiélago Fused GPU (`NVIDIA RTX 3050 Ti`, `--gpu`)** | `0.24 – 0.34 ms` | **`907.1 – 980.8 tok/s`** | **`781.2 – 835.5 tok/s`** | **`1.20 – 1.28 ms`** | **17.7× – 18.9× faster** |
| **Archipiélago CPU (`x86_64 AVX2+FMA`, 4T–6T, `0 MiB` VRAM)** | **`0.25 ms`** | `440.3 – 486.8 tok/s` | **`321.1 – 337.5 tok/s`** | `2.96 – 3.11 ms` | **7.3× – 7.6× faster** *(64.4 MiB RAM)* |
| **Archipiélago Fused GPU (`Intel UHD Graphics`, `--device gpu:1`)** | `0.26 – 0.33 ms` | `368.9 – 380.7 tok/s` | **`292.9 – 307.4 tok/s`** | `3.25 – 3.41 ms` | **6.6× – 7.0× faster (on iGPU!)** |
| **Archipiélago CPU (`1T` single-core)** | `0.49 ms` | `383.6 tok/s` | **`207.5 tok/s`** | `4.82 ms` | **4.7× faster (1 core)** |
| **PyTorch CUDA (`RTX 3050 Ti`, BF16/FP16)** | `>2,500 ms` | — | `44.2 tok/s` | `22.62 ms` | `1.0×` (baseline) |
| **PyTorch CPU (`FP32`)** | `>2,500 ms` | `~45 tok/s` | `43.5 tok/s` | `22.99 ms` | `0.98×` |

---

## Architecture

| Crate | Role |
| :--- | :--- |
| `archipielago-format` | 64-byte aligned `DWC1 v2` binary cartridge loader (**zero-copy OS `mmap`**, `<0.5 ms` load) and native `INT8`/`Q4_0` cartridge writer |
| `archipielago-hal` | Vendor-neutral HAL: `AVX2+FMA` (`2×4` INT8 GEMM, `1×4` Q4_0 GEMM, `4-row` prefetched GEMV, SIMD RMSNorm/AXPY/recurrent state step), `ARM64 NEON`, portable scalar, lock-free `SpinPool`, and OpenCL GPU discovery |
| `archipielago-tok` | Native `TOK1` ByteLevel BPE tokenizer (arbitrary vocab size incl. `151K` Qwen2.5, zero Python) |
| `archipielago-core` | Constant-memory `O(1)` LRA + GQA Transformer (`Qwen2.5`/`Llama`) engine (CPU + **Fused Full-GPU Resident OpenCL** with `4-row shared-x` kernels and 0 PCIe sync between layers) + **Native On-Device LoRA + AdamW Trainer** (AVX2+FMA multi-threaded backward), cloneable state snapshots, sampling, streaming, and volatile zeroize on `Drop` |
| `archipielago-ffi` | C-ABI library (`include/archipielago.h`) with `arch_complete_stream` callback for Flutter, Swift, Kotlin, and C++ |
| `archipielago-cli` | Standalone `<1 MiB` headless CLI + OpenAI-compatible HTTP/SSE server (`run`, `train`, `serve`, `bench`, `devices`, `fim`, `info`) |

## Advanced Commands & Flags

```bash
# Fill-in-the-Middle (FIM)
archipielago fim models/model_60m_int8.dwc --prefix "def is_palindrome(s):\n" --suffix "\n" --gpu

# Select a specific GPU (e.g. integrated Intel/AMD GPU #1)
archipielago bench models/model_60m_int8.dwc --device gpu:1

# Sampling controls & server port
archipielago run models/model_60m_int8.dwc "def sort_list(a):\n" --temp 0.2 --rep-penalty 1.1 --max-new 64
archipielago serve models/model_60m_int8.dwc --port 8080 --threads 6
```

## License

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
