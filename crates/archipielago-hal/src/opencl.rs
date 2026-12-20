use crate::cl::{ClKernel, ClMem, ClRuntime, CL_MEM_READ_ONLY, CL_MEM_WRITE_ONLY, CL_SUCCESS};
use crate::{ComputeBackend, CpuSimdBackend, QuantMode};
use std::collections::HashMap;
use std::sync::Mutex;

pub use crate::cl::{discover_gpus, GpuDeviceInfo};

const HYBRID_CL_SRC: &str = include_str!("kernels/hybrid.cl");

struct GpuState {
    rt: ClRuntime,
    k_gemm_i8: ClKernel,
    // Resident VRAM cache keyed by host pointer address (mmap/static slices stay fixed!)
    weight_cache: HashMap<usize, ClMem>,
    x_buf: ClMem,
    x_cap: usize,
    y_buf: ClMem,
    y_cap: usize,
    dummy_bias: ClMem,
}

// Only ever touched behind the backend's Mutex.
unsafe impl Send for GpuState {}

impl GpuState {
    fn cached(&mut self, ptr: usize, len_bytes: usize) -> Option<ClMem> {
        if let Some(&mem) = self.weight_cache.get(&ptr) {
            return Some(mem);
        }
        let host = unsafe { std::slice::from_raw_parts(ptr as *const u8, len_bytes) };
        let mem = self.rt.raw_buffer(CL_MEM_READ_ONLY, len_bytes, Some(host)).ok()?;
        self.weight_cache.insert(ptr, mem);
        Some(mem)
    }

    /// Grows a scratch buffer to at least `need` bytes.
    fn ensure(rt: &ClRuntime, buf: &mut ClMem, cap: &mut usize, need: usize, flags: u64) {
        if need > *cap {
            rt.release(*buf);
            *buf = rt.raw_buffer(flags, need, None).unwrap_or(std::ptr::null_mut());
            *cap = need;
        }
    }

    /// Batched INT8 GEMM on the device; `None` means "fall back to CPU".
    fn gemm_i8(&mut self, q: &[u8], s: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], n_tok: usize, m: usize, k: usize) -> Option<()> {
        let (x_bytes, y_bytes) = (n_tok * k * 4, n_tok * m * 4);
        Self::ensure(&self.rt, &mut self.x_buf, &mut self.x_cap, x_bytes, CL_MEM_READ_ONLY);
        Self::ensure(&self.rt, &mut self.y_buf, &mut self.y_cap, y_bytes, CL_MEM_WRITE_ONLY);
        let q_mem = self.cached(q.as_ptr() as usize, m * k)?;
        let s_mem = self.cached(s.as_ptr() as usize, m * 4)?;
        let (b_mem, has_bias) = match bias.and_then(|b| self.cached(b.as_ptr() as usize, m * 4)) {
            Some(bm) => (bm, true),
            None => (self.dummy_bias, false),
        };
        let rt = &self.rt;
        rt.write(self.x_buf, true, &x[..n_tok * k]);
        let args: [&dyn crate::cl::KernelArg; 9] = [&q_mem, &s_mem, &b_mem, &has_bias, &self.x_buf, &self.y_buf, &n_tok, &m, &k];
        if unsafe { rt.launch(self.k_gemm_i8, &args, &[m, n_tok], None) } != CL_SUCCESS {
            return None;
        }
        (rt.read(self.y_buf, &mut y[..n_tok * m]) == CL_SUCCESS).then_some(())
    }
}

impl Drop for GpuState {
    fn drop(&mut self) {
        for (_, mem) in self.weight_cache.drain() {
            self.rt.release(mem);
        }
        for mem in [self.x_buf, self.y_buf, self.dummy_bias] {
            self.rt.release(mem);
        }
    }
}

/// Vendor-neutral GPU Compute Backend (runs on NVIDIA, AMD Radeon, Intel Arc/Iris via OpenCL JIT).
/// Uses a hybrid strategy: resident VRAM caching for heavy batched GEMM (prefill) + CpuSimdBackend for
/// ultra-low-latency scalar/T=1 ops where PCIe dispatch would hurt latency.
pub struct OpenClGpuBackend {
    gpu: Mutex<GpuState>,
    cpu: CpuSimdBackend,
    pub info: GpuDeviceInfo,
    label: &'static str,
}

impl OpenClGpuBackend {
    pub fn new(device_index: usize, cpu_threads: usize) -> Result<Self, String> {
        let mut rt = ClRuntime::new(device_index, HYBRID_CL_SRC, "-cl-fast-relaxed-math")?;
        let k_gemm_i8 = rt.kernel("gemm_int8")?;
        let (x_cap, y_cap) = (32 * 4096 * 4, 32 * 32768 * 4);
        let x_buf = rt.raw_buffer(CL_MEM_READ_ONLY, x_cap, None)?;
        let y_buf = rt.raw_buffer(CL_MEM_WRITE_ONLY, y_cap, None)?;
        let dummy_bias = rt.raw_buffer(CL_MEM_READ_ONLY, 4, Some(&[0u8; 4]))?;
        let info = rt.info.clone();
        let label = format!("Hybrid GPU OpenCL ({} | {} MiB VRAM) + CPU AVX2", info.name, info.vram_mib);
        Ok(Self {
            gpu: Mutex::new(GpuState { rt, k_gemm_i8, weight_cache: HashMap::with_capacity(256), x_buf, x_cap, y_buf, y_cap, dummy_bias }),
            cpu: CpuSimdBackend::new(cpu_threads),
            info,
            label: Box::leak(label.into_boxed_str()),
        })
    }
}

impl ComputeBackend for OpenClGpuBackend {
    fn name(&self) -> &'static str {
        self.label
    }
    fn threads(&self) -> usize {
        self.cpu.threads()
    }
    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]) {
        self.cpu.rmsnorm(x, w, out);
    }
    fn gemv_f32(&self, w: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        self.cpu.gemv_f32(w, bias, x, y, m, k);
    }
    fn gemv_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        // Hybrid hardware-aware routing: T=1 small/medium matrices run faster on AVX2 L2/L3 cache
        // without a PCIe round-trip; only batched GEMM is offloaded to the GPU.
        self.cpu.gemv_quant(mode, q, s, bias, x, y, m, k);
    }
    fn gemm_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x_batch: &[f32], y_batch: &mut [f32], n_tok: usize, m: usize, k: usize) {
        // Offload heavy INT8 batched projections (Prefill) directly to GPU VRAM
        if mode == QuantMode::Int8 && n_tok >= 8 && m >= 512 {
            if let Ok(mut st) = self.gpu.lock() {
                if st.gemm_i8(q, s, bias, x_batch, y_batch, n_tok, m, k).is_some() {
                    return;
                }
            }
        }
        self.cpu.gemm_quant(mode, q, s, bias, x_batch, y_batch, n_tok, m, k);
    }
    fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        self.cpu.dot_f32(a, b)
    }
    fn deltanet_step(&self, s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], at: f32, bt: f32, hd: usize, y_out: &mut [f32]) {
        self.cpu.deltanet_step(s, q, k, v, at, bt, hd, y_out);
    }
    fn axpy_f32(&self, dst: &mut [f32], src: &[f32], alpha: f32) {
        self.cpu.axpy_f32(dst, src, alpha);
    }
    fn parallel_for(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        self.cpu.parallel_for(n, f);
    }
}

/// Unified multi-device backend (CPU SIMD or Hybrid GPU OpenCL + CPU SIMD).
pub enum AnyBackend {
    Cpu(CpuSimdBackend),
    Gpu(OpenClGpuBackend),
}

impl AnyBackend {
    pub fn select(device: &str, threads: usize) -> Result<Self, String> {
        match device {
            "cpu" => Ok(AnyBackend::Cpu(CpuSimdBackend::new(threads))),
            "gpu" => Ok(AnyBackend::Gpu(OpenClGpuBackend::new(0, threads)?)),
            // Auto picks Hybrid GPU if available, else CPU SIMD
            "auto" => Ok(OpenClGpuBackend::new(0, threads).map(AnyBackend::Gpu).unwrap_or_else(|_| AnyBackend::Cpu(CpuSimdBackend::new(threads)))),
            other => Err(format!("Unknown --device '{other}' (expected auto|cpu|gpu)")),
        }
    }
}

macro_rules! dispatch {
    ($($name:ident(&self $(, $arg:ident: $ty:ty)*) $(-> $ret:ty)?;)*) => {
        impl ComputeBackend for AnyBackend {
            $(fn $name(&self $(, $arg: $ty)*) $(-> $ret)? {
                match self { AnyBackend::Cpu(b) => b.$name($($arg),*), AnyBackend::Gpu(b) => b.$name($($arg),*) }
            })*
        }
    };
}

dispatch! {
    name(&self) -> &'static str;
    threads(&self) -> usize;
    rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]);
    gemv_f32(&self, w: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize);
    gemv_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize);
    gemm_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x_batch: &[f32], y_batch: &mut [f32], n_tok: usize, m: usize, k: usize);
    dot_f32(&self, a: &[f32], b: &[f32]) -> f32;
    deltanet_step(&self, s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], at: f32, bt: f32, hd: usize, y_out: &mut [f32]);
    axpy_f32(&self, dst: &mut [f32], src: &[f32], alpha: f32);
    parallel_for(&self, n: usize, f: &(dyn Fn(usize) + Sync));
}
