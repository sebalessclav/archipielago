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

---

## Verified Multi-Hardware Benchmarks (`● EMPÍRICO`, 60M Model, v0.8.0)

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
| `archipielago-hal` | Vendor-neutral HAL: `AVX2+FMA` (`2×4` GEMM, `4-row` prefetched GEMV, SIMD RMSNorm/AXPY/recurrent state step), `ARM64 NEON`, portable scalar, lock-free `SpinPool`, and OpenCL GPU discovery |
| `archipielago-tok` | Native `TOK1` ByteLevel BPE tokenizer (`32K` vocab, zero Python) |
| `archipielago-core` | Constant-memory `O(1)` LRA engine (CPU + **Fused Full-GPU Resident OpenCL** with 0 PCIe sync between layers) + **Native On-Device LoRA + AdamW Trainer** (AVX2+FMA multi-threaded backward), cloneable state snapshots, sampling, streaming, and volatile zeroize on `Drop` |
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
