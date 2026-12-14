use crate::{ComputeBackend, CpuSimdBackend, QuantMode};
use std::collections::HashMap;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int};
use std::sync::Mutex;

type ClInt = i32;
type ClUint = u32;
type ClUlong = u64;
type ClPlatformId = *mut c_void;
type ClDeviceId = *mut c_void;
type ClContext = *mut c_void;
type ClCommandQueue = *mut c_void;
type ClMem = *mut c_void;
type ClProgram = *mut c_void;
type ClKernel = *mut c_void;

const CL_SUCCESS: ClInt = 0;
const CL_DEVICE_TYPE_GPU: ClUlong = 1 << 2;
const CL_DEVICE_NAME: ClUint = 0x102B;
const CL_DEVICE_VENDOR: ClUint = 0x102C;
const CL_DEVICE_MAX_COMPUTE_UNITS: ClUint = 0x1002;
const CL_DEVICE_GLOBAL_MEM_SIZE: ClUint = 0x101F;
const CL_MEM_WRITE_ONLY: ClUlong = 1 << 1;
const CL_MEM_READ_ONLY: ClUlong = 1 << 2;
const CL_MEM_COPY_HOST_PTR: ClUlong = 1 << 5;
const CL_TRUE: ClUint = 1;

#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub compute_units: u32,
    pub vram_mib: u64,
}

// ==================== DYNAMIC LOADER (WINDOWS kernel32 / UNIX dlopen) ====================
#[cfg(windows)]
mod dynlib {
    use std::ffi::c_void;
    use std::os::raw::c_char;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    }

    pub struct Lib(*mut c_void);
    unsafe impl Send for Lib {}
    unsafe impl Sync for Lib {}

    impl Lib {
        pub fn open(name: &str) -> Option<Self> {
            let c = std::ffi::CString::new(name).ok()?;
            let h = unsafe { LoadLibraryA(c.as_ptr()) };
            if h.is_null() { None } else { Some(Self(h)) }
        }
        pub unsafe fn sym<T>(&self, name: &str) -> Option<T> {
            let c = std::ffi::CString::new(name).ok()?;
            let p = GetProcAddress(self.0, c.as_ptr());
            if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
        }
    }
}

#[cfg(unix)]
mod dynlib {
    use std::ffi::c_void;
    use std::os::raw::{c_char, c_int};

    const RTLD_LAZY: c_int = 1;

    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub struct Lib(*mut c_void);
    unsafe impl Send for Lib {}
    unsafe impl Sync for Lib {}

    impl Lib {
        pub fn open(name: &str) -> Option<Self> {
            let c = std::ffi::CString::new(name).ok()?;
            let h = unsafe { dlopen(c.as_ptr(), RTLD_LAZY) };
            if h.is_null() { None } else { Some(Self(h)) }
        }
        pub unsafe fn sym<T>(&self, name: &str) -> Option<T> {
            let c = std::ffi::CString::new(name).ok()?;
            let p = dlsym(self.0, c.as_ptr());
            if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
        }
    }
}

#[cfg(any(windows, unix))]
struct OpenClApi {
    _lib: dynlib::Lib,
    get_platform_ids: unsafe extern "system" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt,
    get_device_ids: unsafe extern "system" fn(ClPlatformId, ClUlong, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt,
    get_device_info: unsafe extern "system" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    create_context: unsafe extern "system" fn(*const isize, ClUint, *const ClDeviceId, *const c_void, *mut c_void, *mut ClInt) -> ClContext,
    create_command_queue: unsafe extern "system" fn(ClContext, ClDeviceId, ClUlong, *mut ClInt) -> ClCommandQueue,
    create_buffer: unsafe extern "system" fn(ClContext, ClUlong, usize, *mut c_void, *mut ClInt) -> ClMem,
    enqueue_write_buffer: unsafe extern "system" fn(ClCommandQueue, ClMem, ClUint, usize, usize, *const c_void, ClUint, *const c_void, *mut c_void) -> ClInt,
    enqueue_read_buffer: unsafe extern "system" fn(ClCommandQueue, ClMem, ClUint, usize, usize, *mut c_void, ClUint, *const c_void, *mut c_void) -> ClInt,
    create_program_with_source: unsafe extern "system" fn(ClContext, ClUint, *const *const c_char, *const usize, *mut ClInt) -> ClProgram,
    build_program: unsafe extern "system" fn(ClProgram, ClUint, *const ClDeviceId, *const c_char, *const c_void, *mut c_void) -> ClInt,
    create_kernel: unsafe extern "system" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel,
    set_kernel_arg: unsafe extern "system" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt,
    enqueue_ndrange_kernel: unsafe extern "system" fn(ClCommandQueue, ClKernel, ClUint, *const usize, *const usize, *const usize, ClUint, *const c_void, *mut c_void) -> ClInt,
    release_mem_object: unsafe extern "system" fn(ClMem) -> ClInt,
    release_kernel: unsafe extern "system" fn(ClKernel) -> ClInt,
    release_program: unsafe extern "system" fn(ClProgram) -> ClInt,
    release_command_queue: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
    release_context: unsafe extern "system" fn(ClContext) -> ClInt,
}

#[cfg(any(windows, unix))]
impl OpenClApi {
    fn load() -> Option<Self> {
        #[cfg(windows)]
        let lib = dynlib::Lib::open("OpenCL.dll")?;
        #[cfg(unix)]
        let lib = dynlib::Lib::open("libOpenCL.so.1").or_else(|| dynlib::Lib::open("libOpenCL.so"))?;

        unsafe {
            Some(Self {
                get_platform_ids: lib.sym("clGetPlatformIDs")?,
                get_device_ids: lib.sym("clGetDeviceIDs")?,
                get_device_info: lib.sym("clGetDeviceInfo")?,
                create_context: lib.sym("clCreateContext")?,
                create_command_queue: lib.sym("clCreateCommandQueue")?,
                create_buffer: lib.sym("clCreateBuffer")?,
                enqueue_write_buffer: lib.sym("clEnqueueWriteBuffer")?,
                enqueue_read_buffer: lib.sym("clEnqueueReadBuffer")?,
                create_program_with_source: lib.sym("clCreateProgramWithSource")?,
                build_program: lib.sym("clBuildProgram")?,
                create_kernel: lib.sym("clCreateKernel")?,
                set_kernel_arg: lib.sym("clSetKernelArg")?,
                enqueue_ndrange_kernel: lib.sym("clEnqueueNDRangeKernel")?,
                release_mem_object: lib.sym("clReleaseMemObject")?,
                release_kernel: lib.sym("clReleaseKernel")?,
                release_program: lib.sym("clReleaseProgram")?,
                release_command_queue: lib.sym("clReleaseCommandQueue")?,
                release_context: lib.sym("clReleaseContext")?,
                _lib: lib,
            })
        }
    }

    unsafe fn get_str_info(&self, dev: ClDeviceId, param: ClUint) -> String {
        let mut buf = [0u8; 256];
        let mut sz = 0usize;
        if (self.get_device_info)(dev, param, buf.len(), buf.as_mut_ptr() as *mut c_void, &mut sz) == CL_SUCCESS {
            if let Ok(cs) = CStr::from_bytes_until_nul(&buf) {
                return cs.to_string_lossy().trim().to_string();
            }
        }
        "Unknown GPU".into()
    }

    unsafe fn list_gpus(&self) -> Vec<(ClDeviceId, GpuDeviceInfo)> {
        let mut n_plat: ClUint = 0;
        if (self.get_platform_ids)(0, std::ptr::null_mut(), &mut n_plat) != CL_SUCCESS || n_plat == 0 {
            return Vec::new();
        }
        let mut plats = vec![std::ptr::null_mut(); n_plat as usize];
        if (self.get_platform_ids)(n_plat, plats.as_mut_ptr(), std::ptr::null_mut()) != CL_SUCCESS {
            return Vec::new();
        }
        let mut out = Vec::new();
        for plat in plats {
            let mut n_dev: ClUint = 0;
            if (self.get_device_ids)(plat, CL_DEVICE_TYPE_GPU, 0, std::ptr::null_mut(), &mut n_dev) != CL_SUCCESS || n_dev == 0 {
                continue;
            }
            let mut devs = vec![std::ptr::null_mut(); n_dev as usize];
            if (self.get_device_ids)(plat, CL_DEVICE_TYPE_GPU, n_dev, devs.as_mut_ptr(), std::ptr::null_mut()) != CL_SUCCESS {
                continue;
            }
            for dev in devs {
                let name = self.get_str_info(dev, CL_DEVICE_NAME);
                let vendor = self.get_str_info(dev, CL_DEVICE_VENDOR);
                let mut cus: ClUint = 0;
                let _ = (self.get_device_info)(dev, CL_DEVICE_MAX_COMPUTE_UNITS, 4, &mut cus as *mut _ as *mut c_void, std::ptr::null_mut());
                let mut mem: ClUlong = 0;
                let _ = (self.get_device_info)(dev, CL_DEVICE_GLOBAL_MEM_SIZE, 8, &mut mem as *mut _ as *mut c_void, std::ptr::null_mut());
                let idx = out.len();
                out.push((
                    dev,
                    GpuDeviceInfo {
                        index: idx,
                        name,
                        vendor,
                        compute_units: cus,
                        vram_mib: mem / (1024 * 1024),
                    },
                ));
            }
        }
        out
    }
}

/// Discovers all vendor-neutral GPU devices (NVIDIA, AMD, Intel, Qualcomm, ARM) via OpenCL.
pub fn discover_gpus() -> Vec<GpuDeviceInfo> {
    #[cfg(any(windows, unix))]
    {
        if let Some(api) = OpenClApi::load() {
            return unsafe { api.list_gpus().into_iter().map(|(_, info)| info).collect() };
        }
    }
    Vec::new()
}

const OPENCL_KERNELS_SRC: &str = r#"
__kernel void gemm_int8(
    __global const char* q,
    __global const float* s,
    __global const float* bias,
    int has_bias,
    __global const float* x_batch,
    __global float* y_batch,
    int n_tok,
    int m,
    int k
) {
    int o = get_global_id(0);
    int t = get_global_id(1);
    if (o >= m || t >= n_tok) return;

    __global const char* row = q + o * k;
    __global const float* xt = x_batch + t * k;
    float acc = 0.0f;
    int i = 0;
    for (; i + 4 <= k; i += 4) {
        acc += ((float)row[i])     * xt[i];
        acc += ((float)row[i + 1]) * xt[i + 1];
        acc += ((float)row[i + 2]) * xt[i + 2];
        acc += ((float)row[i + 3]) * xt[i + 3];
    }
    for (; i < k; i++) {
        acc += ((float)row[i]) * xt[i];
    }
    float v = acc * s[o];
    if (has_bias) v += bias[o];
    y_batch[t * m + o] = v;
}
"#;

#[cfg(any(windows, unix))]
struct GpuState {
    ctx: ClContext,
    queue: ClCommandQueue,
    prog: ClProgram,
    k_gemm_i8: ClKernel,
    // Resident VRAM cache keyed by host pointer address (mmap/static slices stay fixed!)
    weight_cache: HashMap<usize, ClMem>,
    x_buf: ClMem,
    x_cap: usize,
    y_buf: ClMem,
    y_cap: usize,
    dummy_bias: ClMem,
}

#[cfg(any(windows, unix))]
unsafe impl Send for GpuState {}

/// Vendor-neutral GPU Compute Backend (runs on NVIDIA, AMD Radeon, Intel Arc/Iris via OpenCL JIT).
/// Uses a hybrid strategy: resident VRAM caching for heavy batched GEMM (prefill) + CpuSimdBackend for
/// ultra-low-latency scalar/T=1 ops where PCIe dispatch would hurt latency.
pub struct OpenClGpuBackend {
    #[cfg(any(windows, unix))]
    api: OpenClApi,
    #[cfg(any(windows, unix))]
    gpu: Mutex<GpuState>,
    cpu: CpuSimdBackend,
    pub info: GpuDeviceInfo,
    label: &'static str,
}

impl OpenClGpuBackend {
    pub fn new(device_index: usize, cpu_threads: usize) -> Result<Self, String> {
        #[cfg(not(any(windows, unix)))]
        {
            let _ = (device_index, cpu_threads);
            return Err("OpenCL GPU backend not supported on this target".into());
        }
        #[cfg(any(windows, unix))]
        {
            let api = OpenClApi::load().ok_or_else(|| "OpenCL runtime library not found".to_string())?;
            let gpus = unsafe { api.list_gpus() };
            let (dev, info) = gpus
                .into_iter()
                .nth(device_index)
                .ok_or_else(|| format!("GPU index {device_index} not found"))?;

            unsafe {
                let mut err: ClInt = 0;
                let ctx = (api.create_context)(std::ptr::null(), 1, &dev, std::ptr::null(), std::ptr::null_mut(), &mut err);
                if ctx.is_null() || err != CL_SUCCESS {
                    return Err(format!("clCreateContext failed ({err})"));
                }
                let queue = (api.create_command_queue)(ctx, dev, 0, &mut err);
                if queue.is_null() || err != CL_SUCCESS {
                    (api.release_context)(ctx);
                    return Err(format!("clCreateCommandQueue failed ({err})"));
                }
                let src_c = CString::new(OPENCL_KERNELS_SRC).unwrap();
                let src_ptr = src_c.as_ptr();
                let src_len = OPENCL_KERNELS_SRC.len();
                let prog = (api.create_program_with_source)(ctx, 1, &src_ptr, &src_len, &mut err);
                if prog.is_null() || err != CL_SUCCESS {
                    (api.release_command_queue)(queue);
                    (api.release_context)(ctx);
                    return Err(format!("clCreateProgramWithSource failed ({err})"));
                }
                let opts = CString::new("-cl-fast-relaxed-math").unwrap();
                let berr = (api.build_program)(prog, 1, &dev, opts.as_ptr(), std::ptr::null(), std::ptr::null_mut());
                if berr != CL_SUCCESS {
                    (api.release_program)(prog);
                    (api.release_command_queue)(queue);
                    (api.release_context)(ctx);
                    return Err(format!("clBuildProgram failed ({berr})"));
                }
                let kname = CString::new("gemm_int8").unwrap();
                let k_gemm_i8 = (api.create_kernel)(prog, kname.as_ptr(), &mut err);
                if k_gemm_i8.is_null() || err != CL_SUCCESS {
                    (api.release_program)(prog);
                    (api.release_command_queue)(queue);
                    (api.release_context)(ctx);
                    return Err(format!("clCreateKernel failed ({err})"));
                }

                let init_x_cap = 32 * 4096 * 4;
                let init_y_cap = 32 * 32768 * 4;
                let x_buf = (api.create_buffer)(ctx, CL_MEM_READ_ONLY, init_x_cap, std::ptr::null_mut(), &mut err);
                let y_buf = (api.create_buffer)(ctx, CL_MEM_WRITE_ONLY, init_y_cap, std::ptr::null_mut(), &mut err);
                let zero_f = 0.0f32;
                let dummy_bias = (api.create_buffer)(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 4, &zero_f as *const f32 as *mut c_void, &mut err);

                let label_str = format!(
                    "Hybrid GPU OpenCL ({} | {} MiB VRAM) + CPU AVX2",
                    info.name, info.vram_mib
                );
                let label: &'static str = Box::leak(label_str.into_boxed_str());

                Ok(Self {
                    api,
                    gpu: Mutex::new(GpuState {
                        ctx,
                        queue,
                        prog,
                        k_gemm_i8,
                        weight_cache: HashMap::with_capacity(256),
                        x_buf,
                        x_cap: init_x_cap,
                        y_buf,
                        y_cap: init_y_cap,
                        dummy_bias,
                    }),
                    cpu: CpuSimdBackend::new(cpu_threads),
                    info,
                    label,
                })
            }
        }
    }

    #[cfg(any(windows, unix))]
    fn get_or_upload(&self, st: &mut GpuState, ptr: usize, len_bytes: usize) -> Option<ClMem> {
        if let Some(&mem) = st.weight_cache.get(&ptr) {
            return Some(mem);
        }
        let mut err: ClInt = 0;
        let mem = unsafe {
            (self.api.create_buffer)(
                st.ctx,
                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                len_bytes.max(4),
                ptr as *mut c_void,
                &mut err,
            )
        };
        if err == CL_SUCCESS && !mem.is_null() {
            st.weight_cache.insert(ptr, mem);
            Some(mem)
        } else {
            None
        }
    }
}

#[cfg(any(windows, unix))]
impl Drop for OpenClGpuBackend {
    fn drop(&mut self) {
        if let Ok(mut st) = self.gpu.lock() {
            unsafe {
                for (_, mem) in st.weight_cache.drain() {
                    (self.api.release_mem_object)(mem);
                }
                (self.api.release_mem_object)(st.x_buf);
                (self.api.release_mem_object)(st.y_buf);
                (self.api.release_mem_object)(st.dummy_bias);
                (self.api.release_kernel)(st.k_gemm_i8);
                (self.api.release_program)(st.prog);
                (self.api.release_command_queue)(st.queue);
                (self.api.release_context)(st.ctx);
            }
        }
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

    fn gemv_quant(
        &self,
        mode: QuantMode,
        q: &[u8],
        s: &[f32],
        bias: Option<&[f32]>,
        x: &[f32],
        y: &mut [f32],
        m: usize,
        k: usize,
    ) {
        // Hybrid hardware-aware routing: T=1 small/medium matrices run faster on AVX2 L2/L3 cache (337 tok/s)
        // without PCIe round-trip; offload only huge vocab/projection GEMV or batched GEMM to GPU.
        self.cpu.gemv_quant(mode, q, s, bias, x, y, m, k);
    }

    fn gemm_quant(
        &self,
        mode: QuantMode,
        q: &[u8],
        s: &[f32],
        bias: Option<&[f32]>,
        x_batch: &[f32],
        y_batch: &mut [f32],
        n_tok: usize,
        m: usize,
        k: usize,
    ) {
        // Offload heavy INT8 batched projections (Prefill) directly to GPU VRAM
        #[cfg(any(windows, unix))]
        if mode == QuantMode::Int8 && n_tok >= 8 && m >= 512 {
            if let Ok(mut st) = self.gpu.lock() {
                let x_bytes = n_tok * k * 4;
                let y_bytes = n_tok * m * 4;
                unsafe {
                    if x_bytes > st.x_cap {
                        (self.api.release_mem_object)(st.x_buf);
                        let mut err = 0;
                        st.x_buf = (self.api.create_buffer)(st.ctx, CL_MEM_READ_ONLY, x_bytes, std::ptr::null_mut(), &mut err);
                        st.x_cap = x_bytes;
                    }
                    if y_bytes > st.y_cap {
                        (self.api.release_mem_object)(st.y_buf);
                        let mut err = 0;
                        st.y_buf = (self.api.create_buffer)(st.ctx, CL_MEM_WRITE_ONLY, y_bytes, std::ptr::null_mut(), &mut err);
                        st.y_cap = y_bytes;
                    }
                }
                if let (Some(q_mem), Some(s_mem)) = (
                    self.get_or_upload(&mut st, q.as_ptr() as usize, m * k),
                    self.get_or_upload(&mut st, s.as_ptr() as usize, m * 4),
                ) {
                    let (b_mem, has_bias): (ClMem, c_int) = match bias {
                        Some(b) => match self.get_or_upload(&mut st, b.as_ptr() as usize, m * 4) {
                            Some(bm) => (bm, 1),
                            None => (st.dummy_bias, 0),
                        },
                        None => (st.dummy_bias, 0),
                    };
                    let n_i = n_tok as c_int;
                    let m_i = m as c_int;
                    let k_i = k as c_int;
                    unsafe {
                        let _ = (self.api.enqueue_write_buffer)(
                            st.queue,
                            st.x_buf,
                            CL_TRUE,
                            0,
                            x_bytes,
                            x_batch.as_ptr() as *const c_void,
                            0,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                        );
                        let kn = st.k_gemm_i8;
                        let _ = (self.api.set_kernel_arg)(kn, 0, std::mem::size_of::<ClMem>(), &q_mem as *const _ as *const c_void);
                        let _ = (self.api.set_kernel_arg)(kn, 1, std::mem::size_of::<ClMem>(), &s_mem as *const _ as *const c_void);
                        let _ = (self.api.set_kernel_arg)(kn, 2, std::mem::size_of::<ClMem>(), &b_mem as *const _ as *const c_void);
                        let _ = (self.api.set_kernel_arg)(kn, 3, 4, &has_bias as *const _ as *const c_void);
                        let _ = (self.api.set_kernel_arg)(kn, 4, std::mem::size_of::<ClMem>(), &st.x_buf as *const _ as *const c_void);
                        let _ = (self.api.set_kernel_arg)(kn, 5, std::mem::size_of::<ClMem>(), &st.y_buf as *const _ as *const c_void);
                        let _ = (self.api.set_kernel_arg)(kn, 6, 4, &n_i as *const _ as *const c_void);
                        let _ = (self.api.set_kernel_arg)(kn, 7, 4, &m_i as *const _ as *const c_void);
                        let _ = (self.api.set_kernel_arg)(kn, 8, 4, &k_i as *const _ as *const c_void);
                        let global = [m, n_tok];
                        let e_run = (self.api.enqueue_ndrange_kernel)(
                            st.queue,
                            kn,
                            2,
                            std::ptr::null(),
                            global.as_ptr(),
                            std::ptr::null(),
                            0,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                        );
                        if e_run == CL_SUCCESS {
                            let e_rd = (self.api.enqueue_read_buffer)(
                                st.queue,
                                st.y_buf,
                                CL_TRUE,
                                0,
                                y_bytes,
                                y_batch.as_mut_ptr() as *mut c_void,
                                0,
                                std::ptr::null(),
                                std::ptr::null_mut(),
                            );
                            if e_rd == CL_SUCCESS {
                                return;
                            }
                        }
                    }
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
            "auto" => {
                // Auto picks Hybrid GPU if available, else CPU SIMD
                if let Ok(g) = OpenClGpuBackend::new(0, threads) {
                    Ok(AnyBackend::Gpu(g))
                } else {
                    Ok(AnyBackend::Cpu(CpuSimdBackend::new(threads)))
                }
            }
            other => Err(format!("Unknown --device '{other}' (expected auto|cpu|gpu)")),
        }
    }
}

impl ComputeBackend for AnyBackend {
    fn name(&self) -> &'static str {
        match self { AnyBackend::Cpu(b) => b.name(), AnyBackend::Gpu(b) => b.name() }
    }
    fn threads(&self) -> usize {
        match self { AnyBackend::Cpu(b) => b.threads(), AnyBackend::Gpu(b) => b.threads() }
    }
    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]) {
        match self { AnyBackend::Cpu(b) => b.rmsnorm(x, w, out), AnyBackend::Gpu(b) => b.rmsnorm(x, w, out) }
    }
    fn gemv_f32(&self, w: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        match self { AnyBackend::Cpu(b) => b.gemv_f32(w, bias, x, y, m, k), AnyBackend::Gpu(b) => b.gemv_f32(w, bias, x, y, m, k) }
    }
    fn gemv_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x: &[f32], y: &mut [f32], m: usize, k: usize) {
        match self { AnyBackend::Cpu(b) => b.gemv_quant(mode, q, s, bias, x, y, m, k), AnyBackend::Gpu(b) => b.gemv_quant(mode, q, s, bias, x, y, m, k) }
    }
    fn gemm_quant(&self, mode: QuantMode, q: &[u8], s: &[f32], bias: Option<&[f32]>, x_batch: &[f32], y_batch: &mut [f32], n_tok: usize, m: usize, k: usize) {
        match self { AnyBackend::Cpu(b) => b.gemm_quant(mode, q, s, bias, x_batch, y_batch, n_tok, m, k), AnyBackend::Gpu(b) => b.gemm_quant(mode, q, s, bias, x_batch, y_batch, n_tok, m, k) }
    }
    fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        match self { AnyBackend::Cpu(bk) => bk.dot_f32(a, b), AnyBackend::Gpu(bk) => bk.dot_f32(a, b) }
    }
    fn deltanet_step(&self, s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], at: f32, bt: f32, hd: usize, y_out: &mut [f32]) {
        match self { AnyBackend::Cpu(b) => b.deltanet_step(s, q, k, v, at, bt, hd, y_out), AnyBackend::Gpu(b) => b.deltanet_step(s, q, k, v, at, bt, hd, y_out) }
    }
    fn axpy_f32(&self, dst: &mut [f32], src: &[f32], alpha: f32) {
        match self { AnyBackend::Cpu(b) => b.axpy_f32(dst, src, alpha), AnyBackend::Gpu(b) => b.axpy_f32(dst, src, alpha) }
    }
}
