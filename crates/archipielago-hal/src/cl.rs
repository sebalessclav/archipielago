//! Minimal zero-dependency OpenCL runtime shared by every GPU path (hybrid backend, resident engine).
//! The OpenCL ICD loader is opened at runtime (`OpenCL.dll` / `libOpenCL.so`), so no SDK is needed to build.
//! On other targets `ClApi::load` simply returns `None` and every GPU path falls back to the CPU.
//!
//! OpenCL handles (`ClMem`, `ClKernel`, ...) are opaque pointers that only the driver dereferences.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int};

pub type ClInt = i32;
pub type ClUint = u32;
pub type ClUlong = u64;
pub type ClPlatformId = *mut c_void;
pub type ClDeviceId = *mut c_void;
pub type ClContext = *mut c_void;
pub type ClCommandQueue = *mut c_void;
pub type ClMem = *mut c_void;
pub type ClProgram = *mut c_void;
pub type ClKernel = *mut c_void;
pub type ClEvent = *mut c_void;

pub const CL_SUCCESS: ClInt = 0;
pub const CL_DEVICE_TYPE_GPU: ClUlong = 1 << 2;
pub const CL_DEVICE_NAME: ClUint = 0x102B;
pub const CL_DEVICE_VENDOR: ClUint = 0x102C;
pub const CL_DEVICE_MAX_COMPUTE_UNITS: ClUint = 0x1002;
pub const CL_DEVICE_GLOBAL_MEM_SIZE: ClUint = 0x101F;
pub const CL_MEM_READ_WRITE: ClUlong = 1 << 0;
pub const CL_MEM_WRITE_ONLY: ClUlong = 1 << 1;
pub const CL_MEM_READ_ONLY: ClUlong = 1 << 2;
pub const CL_MEM_ALLOC_HOST_PTR: ClUlong = 1 << 4;
pub const CL_MEM_COPY_HOST_PTR: ClUlong = 1 << 5;
pub const CL_TRUE: ClUint = 1;
pub const CL_FALSE: ClUint = 0;
pub const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;

#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub compute_units: u32,
    pub vram_mib: u64,
}

// ==================== DYNAMIC LOADER (WINDOWS kernel32 / UNIX dlopen) ====================
mod dynlib {
    use std::ffi::{c_void, CString};
    use std::os::raw::c_char;

    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    #[cfg(unix)]
    extern "C" {
        fn dlopen(name: *const c_char, flag: std::os::raw::c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub struct Lib(*mut c_void);
    unsafe impl Send for Lib {}
    unsafe impl Sync for Lib {}

    impl Lib {
        pub fn open(name: &str) -> Option<Self> {
            let c = CString::new(name).ok()?;
            #[cfg(windows)]
            let h = unsafe { LoadLibraryA(c.as_ptr()) };
            #[cfg(unix)]
            let h = unsafe { dlopen(c.as_ptr(), 1 /* RTLD_LAZY */) };
            #[cfg(not(any(windows, unix)))]
            let h: *mut c_void = std::ptr::null_mut();
            if h.is_null() { None } else { Some(Self(h)) }
        }
        pub unsafe fn sym<T>(&self, name: &str) -> Option<T> {
            let c = CString::new(name).ok()?;
            #[cfg(windows)]
            let p = GetProcAddress(self.0, c.as_ptr());
            #[cfg(unix)]
            let p = dlsym(self.0, c.as_ptr());
            #[cfg(not(any(windows, unix)))]
            let p: *mut c_void = std::ptr::null_mut();
            if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
        }
    }
}

/// Raw OpenCL 1.2 entry points resolved from the ICD loader.
pub struct ClApi {
    _lib: dynlib::Lib,
    pub get_platform_ids: unsafe extern "system" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt,
    pub get_device_ids: unsafe extern "system" fn(ClPlatformId, ClUlong, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt,
    pub get_device_info: unsafe extern "system" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    pub create_context: unsafe extern "system" fn(*const isize, ClUint, *const ClDeviceId, *const c_void, *mut c_void, *mut ClInt) -> ClContext,
    pub create_command_queue: unsafe extern "system" fn(ClContext, ClDeviceId, ClUlong, *mut ClInt) -> ClCommandQueue,
    pub create_buffer: unsafe extern "system" fn(ClContext, ClUlong, usize, *mut c_void, *mut ClInt) -> ClMem,
    pub create_sub_buffer: unsafe extern "system" fn(ClMem, ClUlong, ClUint, *const c_void, *mut ClInt) -> ClMem,
    pub enqueue_write_buffer: unsafe extern "system" fn(ClCommandQueue, ClMem, ClUint, usize, usize, *const c_void, ClUint, *const c_void, *mut c_void) -> ClInt,
    pub enqueue_read_buffer: unsafe extern "system" fn(ClCommandQueue, ClMem, ClUint, usize, usize, *mut c_void, ClUint, *const c_void, *mut c_void) -> ClInt,
    pub create_program_with_source: unsafe extern "system" fn(ClContext, ClUint, *const *const c_char, *const usize, *mut ClInt) -> ClProgram,
    pub create_program_with_binary: unsafe extern "system" fn(ClContext, ClUint, *const ClDeviceId, *const usize, *const *const u8, *mut ClInt, *mut ClInt) -> ClProgram,
    pub get_program_info: unsafe extern "system" fn(ClProgram, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    pub build_program: unsafe extern "system" fn(ClProgram, ClUint, *const ClDeviceId, *const c_char, *const c_void, *mut c_void) -> ClInt,
    pub get_program_build_info: unsafe extern "system" fn(ClProgram, ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    pub create_kernel: unsafe extern "system" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel,
    pub set_kernel_arg: unsafe extern "system" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt,
    pub enqueue_ndrange_kernel: unsafe extern "system" fn(ClCommandQueue, ClKernel, ClUint, *const usize, *const usize, *const usize, ClUint, *const c_void, *mut c_void) -> ClInt,
    pub finish: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
    pub enqueue_map_buffer: unsafe extern "system" fn(ClCommandQueue, ClMem, ClUint, ClUlong, usize, usize, ClUint, *const c_void, *mut c_void, *mut ClInt) -> *mut c_void,
    pub enqueue_unmap: unsafe extern "system" fn(ClCommandQueue, ClMem, *mut c_void, ClUint, *const c_void, *mut c_void) -> ClInt,
    pub wait_for_events: unsafe extern "system" fn(ClUint, *const ClEvent) -> ClInt,
    pub release_event: unsafe extern "system" fn(ClEvent) -> ClInt,
    pub release_mem_object: unsafe extern "system" fn(ClMem) -> ClInt,
    pub release_kernel: unsafe extern "system" fn(ClKernel) -> ClInt,
    pub release_program: unsafe extern "system" fn(ClProgram) -> ClInt,
    pub release_command_queue: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
    pub release_context: unsafe extern "system" fn(ClContext) -> ClInt,
}

impl ClApi {
    pub fn load() -> Option<Self> {
        #[cfg(windows)]
        let lib = dynlib::Lib::open("OpenCL.dll")?;
        #[cfg(not(windows))]
        let lib = dynlib::Lib::open("libOpenCL.so.1").or_else(|| dynlib::Lib::open("libOpenCL.so"))?;
        unsafe {
            Some(Self {
                get_platform_ids: lib.sym("clGetPlatformIDs")?,
                get_device_ids: lib.sym("clGetDeviceIDs")?,
                get_device_info: lib.sym("clGetDeviceInfo")?,
                create_context: lib.sym("clCreateContext")?,
                create_command_queue: lib.sym("clCreateCommandQueue")?,
                create_buffer: lib.sym("clCreateBuffer")?,
                create_sub_buffer: lib.sym("clCreateSubBuffer")?,
                enqueue_write_buffer: lib.sym("clEnqueueWriteBuffer")?,
                enqueue_read_buffer: lib.sym("clEnqueueReadBuffer")?,
                enqueue_map_buffer: lib.sym("clEnqueueMapBuffer")?,
                enqueue_unmap: lib.sym("clEnqueueUnmapMemObject")?,
                create_program_with_source: lib.sym("clCreateProgramWithSource")?,
                create_program_with_binary: lib.sym("clCreateProgramWithBinary")?,
                get_program_info: lib.sym("clGetProgramInfo")?,
                build_program: lib.sym("clBuildProgram")?,
                get_program_build_info: lib.sym("clGetProgramBuildInfo")?,
                create_kernel: lib.sym("clCreateKernel")?,
                set_kernel_arg: lib.sym("clSetKernelArg")?,
                enqueue_ndrange_kernel: lib.sym("clEnqueueNDRangeKernel")?,
                finish: lib.sym("clFinish")?,
                wait_for_events: lib.sym("clWaitForEvents")?,
                release_event: lib.sym("clReleaseEvent")?,
                release_mem_object: lib.sym("clReleaseMemObject")?,
                release_kernel: lib.sym("clReleaseKernel")?,
                release_program: lib.sym("clReleaseProgram")?,
                release_command_queue: lib.sym("clReleaseCommandQueue")?,
                release_context: lib.sym("clReleaseContext")?,
                _lib: lib,
            })
        }
    }

    unsafe fn device_str(&self, dev: ClDeviceId, param: ClUint) -> String {
        let mut buf = [0u8; 256];
        let mut sz = 0usize;
        if (self.get_device_info)(dev, param, buf.len(), buf.as_mut_ptr() as *mut c_void, &mut sz) == CL_SUCCESS {
            if let Ok(cs) = CStr::from_bytes_until_nul(&buf) {
                return cs.to_string_lossy().trim().to_string();
            }
        }
        "Unknown GPU".into()
    }

    unsafe fn device_u<T: Default>(&self, dev: ClDeviceId, param: ClUint) -> T {
        let mut v = T::default();
        let _ = (self.get_device_info)(dev, param, std::mem::size_of::<T>(), &mut v as *mut T as *mut c_void, std::ptr::null_mut());
        v
    }

    unsafe fn ids<T>(query: impl Fn(ClUint, *mut T, *mut ClUint) -> ClInt) -> Vec<T> {
        let mut n: ClUint = 0;
        if query(0, std::ptr::null_mut(), &mut n) != CL_SUCCESS || n == 0 {
            return Vec::new();
        }
        let mut v = Vec::with_capacity(n as usize);
        if query(n, v.as_mut_ptr(), std::ptr::null_mut()) != CL_SUCCESS {
            return Vec::new();
        }
        v.set_len(n as usize);
        v
    }

    /// Enumerates every GPU across all OpenCL platforms, in a stable order (the `gpu:N` index).
    pub fn list_gpus(&self) -> Vec<(ClDeviceId, GpuDeviceInfo)> {
        unsafe {
            let plats = Self::ids(|n, p, out| (self.get_platform_ids)(n, p, out));
            let mut out = Vec::new();
            for plat in plats {
                for dev in Self::ids(|n, d, o| (self.get_device_ids)(plat, CL_DEVICE_TYPE_GPU, n, d, o)) {
                    let info = GpuDeviceInfo {
                        index: out.len(),
                        name: self.device_str(dev, CL_DEVICE_NAME),
                        vendor: self.device_str(dev, CL_DEVICE_VENDOR),
                        compute_units: self.device_u::<ClUint>(dev, CL_DEVICE_MAX_COMPUTE_UNITS),
                        vram_mib: self.device_u::<ClUlong>(dev, CL_DEVICE_GLOBAL_MEM_SIZE) / (1024 * 1024),
                    };
                    out.push((dev, info));
                }
            }
            out
        }
    }
}

/// Discovers all vendor-neutral GPU devices (NVIDIA, AMD, Intel, Qualcomm, ARM) via OpenCL.
pub fn discover_gpus() -> Vec<GpuDeviceInfo> {
    ClApi::load().map(|api| api.list_gpus().into_iter().map(|(_, info)| info).collect()).unwrap_or_default()
}

/// A scalar or buffer passed to `clSetKernelArg`. `usize` is narrowed to OpenCL `int`.
pub trait KernelArg {
    /// # Safety
    /// `k` must be a live kernel of `api`'s context whose argument `idx` has this type.
    unsafe fn set(&self, api: &ClApi, k: ClKernel, idx: ClUint);
}

macro_rules! pod_arg {
    ($($t:ty),*) => {$(
        impl KernelArg for $t {
            unsafe fn set(&self, api: &ClApi, k: ClKernel, idx: ClUint) {
                let _ = (api.set_kernel_arg)(k, idx, std::mem::size_of::<$t>(), self as *const $t as *const c_void);
            }
        }
    )*};
}
pod_arg!(ClMem, c_int, f32);

impl KernelArg for usize {
    unsafe fn set(&self, api: &ClApi, k: ClKernel, idx: ClUint) {
        (*self as c_int).set(api, k, idx)
    }
}

impl KernelArg for bool {
    unsafe fn set(&self, api: &ClApi, k: ClKernel, idx: ClUint) {
        (*self as c_int).set(api, k, idx)
    }
}

/// One device + context + queue + compiled program. Every buffer and kernel created through it is
/// released on drop, so callers never hand-write release lists.
pub struct ClRuntime {
    pub api: ClApi,
    pub info: GpuDeviceInfo,
    dev: ClDeviceId,
    pub ctx: ClContext,
    pub queue: ClCommandQueue,
    prog: ClProgram,
    extra_progs: Vec<ClProgram>,
    mems: Vec<ClMem>,
    /// Pinned buffers still mapped (see `pinned`), unmapped on drop.
    mapped: Vec<(ClMem, *mut c_void)>,
    kernels: Vec<ClKernel>,
}

// OpenCL objects are thread-safe handles; callers serialize kernel-arg mutation themselves.
unsafe impl Send for ClRuntime {}

impl ClRuntime {
    /// Opens GPU `device_index`, then JIT-compiles `src` (returning the build log on failure). On NVIDIA devices
    /// `ARCHIPIELAGO_NV` is defined, so kernels can use inline PTX (e.g. `dp4a`) behind `#ifdef`.
    pub fn new(device_index: usize, src: &str, opts: &str) -> Result<Self, String> {
        let api = ClApi::load().ok_or_else(|| "OpenCL runtime library not found".to_string())?;
        let (dev, info) = api
            .list_gpus()
            .into_iter()
            .nth(device_index)
            .ok_or_else(|| format!("GPU #{device_index} not found"))?;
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
            // From here on, `rt`'s Drop releases whatever was created.
            let mut rt = Self {
                api, info, dev, ctx, queue,
                prog: std::ptr::null_mut(), extra_progs: Vec::new(),
                mems: Vec::new(), mapped: Vec::new(), kernels: Vec::new(),
            };
            rt.prog = rt.build_cached_program(src, opts)?;
            Ok(rt)
        }
    }

    fn build_cached_program(&self, src: &str, opts: &str) -> Result<ClProgram, String> {
        unsafe {
            let opts = if self.info.vendor.contains("NVIDIA") { format!("{opts} -D ARCHIPIELAGO_NV") } else { opts.to_string() };
            let cache_path = if std::env::var_os("ARCHIPIELAGO_NO_CL_CACHE").is_none() {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for chunk in [self.info.name.as_bytes(), self.info.vendor.as_bytes(), opts.as_bytes(), src.as_bytes()] {
                    for &b in chunk {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                    h ^= 0xff;
                }
                let dir = std::env::temp_dir().join("archipielago_cl_cache");
                let _ = std::fs::create_dir_all(&dir);
                Some(dir.join(format!("{h:016x}.bin")))
            } else {
                None
            };
            let mut err: ClInt = 0;
            if let Some(ref cp) = cache_path {
                if let Ok(bin) = std::fs::read(cp) {
                    if !bin.is_empty() {
                        let len = bin.len();
                        let ptr = bin.as_ptr();
                        let mut bstat: ClInt = 0;
                        let p = (self.api.create_program_with_binary)(self.ctx, 1, &self.dev, &len, &ptr, &mut bstat, &mut err);
                        if !p.is_null() && err == CL_SUCCESS && bstat == CL_SUCCESS {
                            // On NVIDIA, cached binaries are PTX: forward any -cl-nv-maxrregcount flag so ptxas keeps the cap.
                            let reg_opt = opts.split_whitespace().find(|t| t.starts_with("-cl-nv-maxrregcount="));
                            let reg_c = reg_opt.and_then(|s| CString::new(s).ok());
                            let b_opts = reg_c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
                            let berr = (self.api.build_program)(p, 1, &self.dev, b_opts, std::ptr::null(), std::ptr::null_mut());
                            if berr == CL_SUCCESS {
                                return Ok(p);
                            }
                            (self.api.release_program)(p);
                        } else if !p.is_null() {
                            (self.api.release_program)(p);
                        }
                    }
                }
            }
            let src_c = CString::new(src).map_err(|e| e.to_string())?;
            let (src_ptr, src_len) = (src_c.as_ptr(), src.len());
            let prog = (self.api.create_program_with_source)(self.ctx, 1, &src_ptr, &src_len, &mut err);
            if prog.is_null() || err != CL_SUCCESS {
                return Err(format!("clCreateProgramWithSource failed ({err})"));
            }
            let opts_c = CString::new(opts).map_err(|e| e.to_string())?;
            let berr = (self.api.build_program)(prog, 1, &self.dev, opts_c.as_ptr(), std::ptr::null(), std::ptr::null_mut());
            if berr != CL_SUCCESS {
                let mut log = vec![0u8; 8192];
                let mut lsz = 0usize;
                let _ = (self.api.get_program_build_info)(prog, self.dev, CL_PROGRAM_BUILD_LOG, log.len(), log.as_mut_ptr() as *mut c_void, &mut lsz);
                (self.api.release_program)(prog);
                return Err(format!("OpenCL JIT build failed ({berr}): {}", String::from_utf8_lossy(&log[..lsz.min(log.len())])));
            }
            if let Some(ref cp) = cache_path {
                const CL_PROGRAM_BINARY_SIZES: ClUint = 0x1165;
                const CL_PROGRAM_BINARIES: ClUint = 0x1166;
                let mut bsize: usize = 0;
                if (self.api.get_program_info)(prog, CL_PROGRAM_BINARY_SIZES, std::mem::size_of::<usize>(), &mut bsize as *mut _ as *mut c_void, std::ptr::null_mut()) == CL_SUCCESS && bsize > 0 {
                    let mut bin = vec![0u8; bsize];
                    let mut bptr = bin.as_mut_ptr();
                    if (self.api.get_program_info)(prog, CL_PROGRAM_BINARIES, std::mem::size_of::<*mut u8>(), &mut bptr as *mut _ as *mut c_void, std::ptr::null_mut()) == CL_SUCCESS {
                        let tmp = cp.with_extension("tmp");
                        if std::fs::write(&tmp, &bin).is_ok() {
                            let _ = std::fs::rename(&tmp, cp);
                        }
                    }
                }
            }
            Ok(prog)
        }
    }

    /// Compiles a separate cached program (e.g., with per-kernel register limits) and extracts one kernel.
    pub fn extra_kernel(&mut self, src: &str, opts: &str, name: &str) -> Result<ClKernel, String> {
        let prog = self.build_cached_program(src, opts)?;
        self.extra_progs.push(prog);
        let c = CString::new(name).map_err(|e| e.to_string())?;
        let mut err = 0;
        let k = unsafe { (self.api.create_kernel)(prog, c.as_ptr(), &mut err) };
        if k.is_null() || err != CL_SUCCESS {
            return Err(format!("create_kernel({name}) failed ({err})"));
        }
        self.kernels.push(k);
        Ok(k)
    }

    pub fn kernel(&mut self, name: &str) -> Result<ClKernel, String> {
        let c = CString::new(name).map_err(|e| e.to_string())?;
        let mut err = 0;
        let k = unsafe { (self.api.create_kernel)(self.prog, c.as_ptr(), &mut err) };
        if k.is_null() || err != CL_SUCCESS {
            return Err(format!("create_kernel({name}) failed ({err})"));
        }
        self.kernels.push(k);
        Ok(k)
    }

    /// Creates an untracked buffer (caller releases it with `release`); `host` is copied when given.
    pub fn raw_buffer(&self, flags: ClUlong, size: usize, host: Option<&[u8]>) -> Result<ClMem, String> {
        let (flags, ptr) = match host {
            Some(h) => (flags | CL_MEM_COPY_HOST_PTR, h.as_ptr() as *mut c_void),
            None => (flags, std::ptr::null_mut()),
        };
        let mut err = 0;
        let mem = unsafe { (self.api.create_buffer)(self.ctx, flags, size.max(4), ptr, &mut err) };
        if err != CL_SUCCESS || mem.is_null() {
            return Err(format!("clCreateBuffer failed ({err})"));
        }
        Ok(mem)
    }

    pub fn release(&self, mem: ClMem) {
        unsafe { (self.api.release_mem_object)(mem) };
    }

    /// Read-only device copy of `bytes`, released with the runtime.
    pub fn upload(&mut self, bytes: &[u8]) -> Result<ClMem, String> {
        let padded;
        let src = if bytes.len() < 4 { padded = [bytes, &[0u8; 4][bytes.len()..]].concat(); &padded[..] } else { bytes };
        let mem = self.raw_buffer(CL_MEM_READ_ONLY, src.len(), Some(src))?;
        self.mems.push(mem);
        Ok(mem)
    }

    /// Read-write device copy of `f32` slice, released with the runtime.
    pub fn upload_rw_f32(&mut self, data: &[f32]) -> Result<ClMem, String> {
        let bytes = as_bytes(data);
        let mem = self.raw_buffer(CL_MEM_READ_WRITE, bytes.len().max(4), Some(bytes))?;
        self.mems.push(mem);
        Ok(mem)
    }

    /// A view of `size` bytes of `parent` starting at `offset` (a multiple of the device's base-address
    /// alignment, 4 KiB is always enough), released with the runtime.
    pub fn sub_buffer(&mut self, parent: ClMem, offset: usize, size: usize) -> Result<ClMem, String> {
        const CL_BUFFER_CREATE_TYPE_REGION: ClUint = 0x1220;
        let region = [offset, size];
        let mut err = 0;
        let mem = unsafe { (self.api.create_sub_buffer)(parent, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, region.as_ptr() as *const c_void, &mut err) };
        if err != CL_SUCCESS || mem.is_null() {
            return Err(format!("clCreateSubBuffer failed ({err})"));
        }
        self.mems.push(mem);
        Ok(mem)
    }
    /// `n_bytes` of zeroed page-locked host memory, mapped for the runtime's lifetime. A `read_async`
    /// into it really runs in the background (into pageable memory most drivers copy synchronously).
    pub fn pinned(&mut self, n_bytes: usize) -> Result<*mut u8, String> {
        const CL_MAP_READ_WRITE: ClUlong = 0b11;
        let mem = self.raw_buffer(CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, n_bytes, None)?;
        let mut err = 0;
        let ptr = unsafe { (self.api.enqueue_map_buffer)(self.queue, mem, CL_TRUE, CL_MAP_READ_WRITE, 0, n_bytes.max(4), 0, std::ptr::null(), std::ptr::null_mut(), &mut err) };
        if err != CL_SUCCESS || ptr.is_null() {
            unsafe { (self.api.release_mem_object)(mem) };
            return Err(format!("clEnqueueMapBuffer failed ({err})"));
        }
        unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, n_bytes) };
        self.mems.push(mem);
        self.mapped.push((mem, ptr));
        Ok(ptr as *mut u8)
    }
    pub fn upload_f32(&mut self, data: &[f32]) -> Result<ClMem, String> {
        self.upload(as_bytes(data))
    }

    /// Uninitialized read-write device buffer of `n_bytes`, released with the runtime: for large buffers whose
    /// every byte is written before it is read (no host copy, unlike `zeros`).
    pub fn alloc(&mut self, n_bytes: usize) -> Result<ClMem, String> {
        let mem = self.raw_buffer(CL_MEM_READ_WRITE, n_bytes, None)?;
        self.mems.push(mem);
        Ok(mem)
    }

    /// Zero-initialized read-write device buffer of `n_bytes`, released with the runtime.
    pub fn zeros(&mut self, n_bytes: usize) -> Result<ClMem, String> {
        let zeros = vec![0u8; n_bytes.max(4)];
        let mem = self.raw_buffer(CL_MEM_READ_WRITE, zeros.len(), Some(&zeros))?;
        self.mems.push(mem);
        Ok(mem)
    }

    /// Sets `args` in order and enqueues `k` over `global` work-items (1D or 2D).
    ///
    /// # Safety
    /// `args` must match the kernel's signature, and every buffer must be large enough for what the kernel
    /// reads and writes over that range.
    pub unsafe fn launch(&self, k: ClKernel, args: &[&dyn KernelArg], global: &[usize], local: Option<&[usize]>) -> ClInt {
        for (i, a) in args.iter().enumerate() {
            a.set(&self.api, k, i as ClUint);
        }
        let lptr = local.map_or(std::ptr::null(), |l| l.as_ptr());
        (self.api.enqueue_ndrange_kernel)(self.queue, k, global.len() as ClUint, std::ptr::null(), global.as_ptr(), lptr, 0, std::ptr::null(), std::ptr::null_mut())
    }

    pub fn write<T>(&self, mem: ClMem, blocking: bool, data: &[T]) -> ClInt {
        let b = as_bytes(data);
        let flag = if blocking { CL_TRUE } else { CL_FALSE };
        unsafe { (self.api.enqueue_write_buffer)(self.queue, mem, flag, 0, b.len(), b.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut()) }
    }

    /// Blocking read of `out.len()` elements from the start of `mem`.
    pub fn read<T>(&self, mem: ClMem, out: &mut [T]) -> ClInt {
        let n = std::mem::size_of_val(out);
        unsafe { (self.api.enqueue_read_buffer)(self.queue, mem, CL_TRUE, 0, n, out.as_mut_ptr() as *mut c_void, 0, std::ptr::null(), std::ptr::null_mut()) }
    }

    /// Non-blocking read of `n` elements from the start of `mem` into `out`, which must stay valid until
    /// the returned event is passed to `wait`.
    ///
    /// # Safety
    /// `mem` must hold at least `n` elements and `out` must be valid for `n` writes until then.
    pub unsafe fn read_async<T>(&self, mem: ClMem, out: *mut T, n: usize) -> ClEvent {
        let mut ev: ClEvent = std::ptr::null_mut();
        let bytes = n * std::mem::size_of::<T>();
        let _ = (self.api.enqueue_read_buffer)(self.queue, mem, CL_FALSE, 0, bytes, out as *mut c_void, 0, std::ptr::null(), &mut ev as *mut ClEvent as *mut c_void);
        ev
    }

    /// Blocks until `ev` completes, then releases it.
    pub fn wait(&self, ev: ClEvent) {
        if !ev.is_null() {
            unsafe {
                (self.api.wait_for_events)(1, &ev);
                (self.api.release_event)(ev);
            }
        }
    }
    pub fn finish(&self) {
        unsafe { (self.api.finish)(self.queue) };
    }
}

impl Drop for ClRuntime {
    fn drop(&mut self) {
        unsafe {
            for &(m, ptr) in &self.mapped {
                (self.api.enqueue_unmap)(self.queue, m, ptr, 0, std::ptr::null(), std::ptr::null_mut());
            }
            if !self.mapped.is_empty() {
                (self.api.finish)(self.queue);
            }
            // Newest first, so sub-buffers go before their parents.
            for &m in self.mems.iter().rev() {
                (self.api.release_mem_object)(m);
            }
            for &k in &self.kernels {
                (self.api.release_kernel)(k);
            }
            for &p in &self.extra_progs {
                (self.api.release_program)(p);
            }
            if !self.prog.is_null() {
                (self.api.release_program)(self.prog);
            }
            (self.api.release_command_queue)(self.queue);
            (self.api.release_context)(self.ctx);
        }
    }
}

/// Reinterprets a POD slice as bytes (for host <-> device copies).
pub fn as_bytes<T>(data: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}
