use archipielago_format::DwcCartridge;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int};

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
const CL_DEVICE_GLOBAL_MEM_SIZE: ClUint = 0x101F;
const CL_MEM_READ_WRITE: ClUlong = 1 << 0;
const CL_MEM_READ_ONLY: ClUlong = 1 << 2;
const CL_MEM_COPY_HOST_PTR: ClUlong = 1 << 5;
const CL_TRUE: ClUint = 1;
const CL_FALSE: ClUint = 0;
const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;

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
struct ClApi {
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
    get_program_build_info: unsafe extern "system" fn(ClProgram, ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    create_kernel: unsafe extern "system" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel,
    set_kernel_arg: unsafe extern "system" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt,
    enqueue_ndrange_kernel: unsafe extern "system" fn(ClCommandQueue, ClKernel, ClUint, *const usize, *const usize, *const usize, ClUint, *const c_void, *mut c_void) -> ClInt,
    finish: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
    release_mem_object: unsafe extern "system" fn(ClMem) -> ClInt,
    release_kernel: unsafe extern "system" fn(ClKernel) -> ClInt,
    release_program: unsafe extern "system" fn(ClProgram) -> ClInt,
    release_command_queue: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
    release_context: unsafe extern "system" fn(ClContext) -> ClInt,
}

#[cfg(any(windows, unix))]
impl ClApi {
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
                get_program_build_info: lib.sym("clGetProgramBuildInfo")?,
                create_kernel: lib.sym("clCreateKernel")?,
                set_kernel_arg: lib.sym("clSetKernelArg")?,
                enqueue_ndrange_kernel: lib.sym("clEnqueueNDRangeKernel")?,
                finish: lib.sym("clFinish")?,
                release_mem_object: lib.sym("clReleaseMemObject")?,
                release_kernel: lib.sym("clReleaseKernel")?,
                release_program: lib.sym("clReleaseProgram")?,
                release_command_queue: lib.sym("clReleaseCommandQueue")?,
                release_context: lib.sym("clReleaseContext")?,
                _lib: lib,
            })
        }
    }
}

const RESIDENT_CL_SRC: &str = r#"
inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float softplus_f(float x) { return (x > 20.0f) ? x : log(1.0f + exp(x)); }

inline float dot_i8_vec4_coop(__global const char* row, __global const float* x, int k, int lid, __local float* lacc) {
    float acc = 0.0f;
    int k4 = k >> 2;
    __global const char4* row4 = (__global const char4*)row;
    __global const float4* x4 = (__global const float4*)x;
    for (int i = lid; i < k4; i += 32) {
        char4 qv = row4[i];
        float4 xv = x4[i];
        acc += ((float)qv.x) * xv.x + ((float)qv.y) * xv.y + ((float)qv.z) * xv.z + ((float)qv.w) * xv.w;
    }
    lacc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) lacc[lid] += lacc[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 8)  lacc[lid] += lacc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 4)  lacc[lid] += lacc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 2)  lacc[lid] += lacc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    return lacc[0] + lacc[1];
}

__kernel void emb_lookup_i8(
    __global const char* emb_q,
    __global const float* emb_s,
    __global float* x,
    int tok_id,
    int d
) {
    int j = get_global_id(0);
    if (j < d) {
        x[j] = ((float)emb_q[tok_id * d + j]) * emb_s[tok_id];
    }
}

__kernel void rmsnorm_f32(
    __global const float* x,
    __global const float* w,
    __global float* out,
    int n
) {
    __local float lsum[128];
    int lid = get_local_id(0);
    float s = 0.0f;
    for (int i = lid; i < n; i += 128) {
        float v = x[i];
        s += v * v;
    }
    lsum[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off) lsum[lid] += lsum[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(lsum[0] / (float)n + 1e-6f);
    for (int i = lid; i < n; i += 128) {
        out[i] = x[i] * inv * w[i];
    }
}

// General warp-cooperative INT8 GEMV with optional bias & optional residual add (y[o] += v)
__kernel void gemv_i8_coop(
    __global const char* q,
    __global const float* s,
    __global const float* bias,
    int has_bias,
    int add_residual,
    __global const float* x,
    __global float* y,
    int m,
    int k
) {
    __local float lacc[32];
    int o = get_group_id(0);
    int lid = get_local_id(0);
    if (o >= m) return;
    float dval = dot_i8_vec4_coop(q + o * k, x, k, lid, lacc);
    if (lid == 0) {
        float v = dval * s[o];
        if (has_bias) v += bias[o];
        if (add_residual) y[o] += v; else y[o] = v;
    }
}

// 4-row-per-workgroup LM Head GEMV: caches x[0..k] in __local once for 4 vocab rows!
__kernel void gemv_i8_head_4row(
    __global const char* q,
    __global const float* s,
    __global const float* x,
    __global float* y,
    int m,
    int k
) {
    __local float lx[1024];
    __local float lacc[64];
    int base_o = get_group_id(0) * 4;
    int lid = get_local_id(0); // 0..63 -> 4 sub-groups of 16 threads
    for (int i = lid; i < k; i += 64) {
        lx[i] = x[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int sub = lid >> 4;   // 0..3 (which row)
    int lane = lid & 15;  // 0..15
    int o = base_o + sub;
    float acc = 0.0f;
    if (o < m) {
        __global const char4* row4 = (__global const char4*)(q + o * k);
        int k4 = k >> 2;
        for (int i = lane; i < k4; i += 16) {
            char4 qv = row4[i];
            int idx = i << 2;
            acc += ((float)qv.x) * lx[idx] + ((float)qv.y) * lx[idx + 1]
                 + ((float)qv.z) * lx[idx + 2] + ((float)qv.w) * lx[idx + 3];
        }
    }
    lacc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) lacc[lid] += lacc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) lacc[lid] += lacc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) lacc[lid] += lacc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && o < m) {
        y[o] = (lacc[lid] + lacc[lid + 1]) * s[o];
    }
}

// Fused Shared + Top-2 Experts Up-Projection + SwiGLU in ONE kernel launch!
// Workgroups 0..h_sh-1 => Shared SwiGLU; h_sh..h_sh+h_ex-1 => Expert 0; h_sh+h_ex..h_sh+2*h_ex-1 => Expert 1
__kernel void moe_all_up_swiglu(
    __global const char* sh_q, __global const float* sh_s,
    __global const char* ex_q, __global const float* ex_s,
    __global const int* route_idx,
    int ex_q_stride, int ex_s_stride,
    __global const float* z,
    __global float* sh_mid, __global float* ex_m0, __global float* ex_m1,
    int h_sh, int h_ex, int d
) {
    __local float lacc[32];
    int gid = get_group_id(0);
    int lid = get_local_id(0);

    __global const char* row_g;
    __global const char* row_u;
    float sc_g, sc_u;
    __global float* dst;
    int out_idx;

    if (gid < h_sh) {
        out_idx = gid;
        row_g = sh_q + out_idx * d;
        row_u = sh_q + (h_sh + out_idx) * d;
        sc_g = sh_s[out_idx];
        sc_u = sh_s[h_sh + out_idx];
        dst = sh_mid;
    } else if (gid < h_sh + h_ex) {
        out_idx = gid - h_sh;
        int e = route_idx[0];
        row_g = ex_q + e * ex_q_stride + out_idx * d;
        row_u = ex_q + e * ex_q_stride + (h_ex + out_idx) * d;
        sc_g = ex_s[e * ex_s_stride + out_idx];
        sc_u = ex_s[e * ex_s_stride + h_ex + out_idx];
        dst = ex_m0;
    } else {
        out_idx = gid - h_sh - h_ex;
        int e = route_idx[1];
        row_g = ex_q + e * ex_q_stride + out_idx * d;
        row_u = ex_q + e * ex_q_stride + (h_ex + out_idx) * d;
        sc_g = ex_s[e * ex_s_stride + out_idx];
        sc_u = ex_s[e * ex_s_stride + h_ex + out_idx];
        dst = ex_m1;
    }

    float dg = dot_i8_vec4_coop(row_g, z, d, lid, lacc);
    float du = dot_i8_vec4_coop(row_u, z, d, lid, lacc);
    if (lid == 0) {
        dst[out_idx] = silu_f(dg * sc_g) * (du * sc_u);
    }
}

// Fused Shared + Top-2 Experts Down-Projection + Residual Combine in ONE kernel launch!
// Workgroups 0..d-1: each workgroup computes sh_dn[o] + p0*ex0_dn[o] + p1*ex1_dn[o] and adds to x[o]!
__kernel void moe_all_dn_combine(
    __global const char* sh_dn_q, __global const float* sh_dn_s,
    __global const char* ex_dn_q, __global const float* ex_dn_s,
    __global const int* route_idx, __global const float* route_prob,
    int dn_q_stride, int dn_s_stride,
    __global const float* sh_mid, __global const float* ex_m0, __global const float* ex_m1,
    __global float* x,
    int d, int h_sh, int h_ex
) {
    __local float lacc[32];
    int o = get_group_id(0);
    int lid = get_local_id(0);
    if (o >= d) return;

    int e0 = route_idx[0];
    int e1 = route_idx[1];

    float v_sh = dot_i8_vec4_coop(sh_dn_q + o * h_sh, sh_mid, h_sh, lid, lacc);
    float v_e0 = dot_i8_vec4_coop(ex_dn_q + e0 * dn_q_stride + o * h_ex, ex_m0, h_ex, lid, lacc);
    float v_e1 = dot_i8_vec4_coop(ex_dn_q + e1 * dn_q_stride + o * h_ex, ex_m1, h_ex, lid, lacc);
    if (lid == 0) {
        float res = v_sh * sh_dn_s[o]
                  + route_prob[0] * (v_e0 * ex_dn_s[e0 * dn_s_stride + o])
                  + route_prob[1] * (v_e1 * ex_dn_s[e1 * dn_s_stride + o]);
        x[o] += res;
    }
}

// Fused FFN RMSNorm + Router GEMV + Top-2 Softmax in ONE kernel launch!
__kernel void ffn_norm_and_router(
    __global const float* x,
    __global const float* f_norm,
    __global const float* router_w,
    __global const float* exp_bias,
    __global float* z,
    __global int* route_idx,
    __global float* route_prob,
    int d,
    int n_exp
) {
    __local float lsum[128];
    int lid = get_local_id(0);
    float s = 0.0f;
    for (int i = lid; i < d; i += 128) {
        float v = x[i];
        s += v * v;
    }
    lsum[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off) lsum[lid] += lsum[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(lsum[0] / (float)d + 1e-6f);
    for (int i = lid; i < d; i += 128) {
        z[i] = x[i] * inv * f_norm[i];
    }
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

    if (lid < n_exp) {
        __global const float* row = router_w + lid * d;
        float acc = exp_bias[lid];
        for (int i = 0; i < d; i++) acc += row[i] * z[i];
        lsum[lid] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int e0 = 0, e1 = 1;
        float s0 = -1e30f, s1 = -1e30f;
        for (int e = 0; e < n_exp; e++) {
            float v = lsum[e];
            if (v > s0) { s1 = s0; e1 = e0; s0 = v; e0 = e; }
            else if (v > s1) { s1 = v; e1 = e; }
        }
        float mx = fmax(s0, s1);
        float p0 = exp(s0 - mx);
        float p1 = exp(s1 - mx);
        float inv_p = 1.0f / (p0 + p1 + 1e-9f);
        route_idx[0] = e0;
        route_idx[1] = e1;
        route_prob[0] = p0 * inv_p;
        route_prob[1] = p1 * inv_p;
    }
}

// Fused DeltaNet alpha + beta small GEMV in ONE kernel launch
__kernel void deltanet_alpha_beta(
    __global const float* alpha_w, __global const float* alpha_b,
    __global const float* beta_w, __global const float* beta_b,
    __global const float* z,
    __global float* alpha, __global float* beta,
    int h_cnt, int d
) {
    int h = get_global_id(0);
    if (h >= h_cnt) return;
    float a = alpha_b[h];
    float b = beta_b[h];
    __global const float* aw = alpha_w + h * d;
    __global const float* bw = beta_w + h * d;
    for (int i = 0; i < d; i++) {
        float zi = z[i];
        a += aw[i] * zi;
        b += bw[i] * zi;
    }
    alpha[h] = a;
    beta[h] = b;
}

__kernel void rglru_conv_silu(
    __global const float* vg,
    __global const float* conv_w,
    __global const float* conv_b,
    __global float* c_state,
    __global float* vc,
    int m
) {
    int j = get_global_id(0);
    if (j >= m) return;
    int cw = j * 4;
    int cs = j * 3;
    float u = vg[j];
    float val = c_state[cs] * conv_w[cw] + c_state[cs + 1] * conv_w[cw + 1]
              + c_state[cs + 2] * conv_w[cw + 2] + u * conv_w[cw + 3] + conv_b[j];
    vc[j] = silu_f(val);
    c_state[cs] = c_state[cs + 1];
    c_state[cs + 1] = c_state[cs + 2];
    c_state[cs + 2] = u;
}

// Fused dt1 GEMV + SiLU in ONE kernel
__kernel void gemv_i8_silu_coop(
    __global const char* q, __global const float* s, __global const float* bias,
    __global const float* x, __global float* y, int m, int k
) {
    __local float lacc[32];
    int o = get_group_id(0);
    int lid = get_local_id(0);
    if (o >= m) return;
    float dval = dot_i8_vec4_coop(q + o * k, x, k, lid, lacc);
    if (lid == 0) {
        y[o] = silu_f(dval * s[o] + bias[o]);
    }
}

__kernel void rglru_recurrence(
    __global const float* vg,
    __global const float* vc,
    __global const float* dt2,
    __global const float* log_rate,
    __global float* h_state,
    __global float* y_rg,
    int m
) {
    int j = get_global_id(0);
    if (j >= m) return;
    float dt = softplus_f(dt2[j]);
    float rate = softplus_f(log_rate[j]);
    float a = clamp(exp(-dt * rate), 1e-4f, 0.99995f);
    float om = fmax(1.0f - a * a, 1e-6f);
    float hn = a * h_state[j] + sqrt(om) * vc[j];
    h_state[j] = hn;
    y_rg[j] = hn * silu_f(vg[m + j]);
}

__kernel void deltanet_conv_silu(
    __global const float* qkv,
    __global const float* conv_w,
    __global const float* conv_b,
    __global float* c_state,
    __global float* k_conv,
    int inner
) {
    int j = get_global_id(0);
    if (j >= inner) return;
    int cw = j * 4;
    int cs = j * 3;
    float kv = qkv[inner + j];
    float val = c_state[cs] * conv_w[cw] + c_state[cs + 1] * conv_w[cw + 1]
              + c_state[cs + 2] * conv_w[cw + 2] + kv * conv_w[cw + 3] + conv_b[j];
    k_conv[j] = silu_f(val);
    c_state[cs] = c_state[cs + 1];
    c_state[cs + 1] = c_state[cs + 2];
    c_state[cs + 2] = kv;
}

__kernel void deltanet_heads(
    __global const float* qkv,
    __global const float* k_conv,
    __global const float* alpha,
    __global const float* beta,
    __global const float* gate,
    __global const float* out_norm_w,
    __global float* s_state,
    __global float* y_in,
    int inner,
    int hd
) {
    __local float lq[64];
    __local float lk[64];
    __local float lv[64];
    __local float ly[64];
    __local float lred[64];

    int h = get_group_id(0);
    int tid = get_local_id(0);

    float qv = (tid < hd) ? silu_f(qkv[h * hd + tid]) : 0.0f;
    float kv = (tid < hd) ? k_conv[h * hd + tid] : 0.0f;
    float vv = (tid < hd) ? qkv[2 * inner + h * hd + tid] : 0.0f;

    lred[tid] = qv * qv;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] += lred[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float iq = 1.0f / fmax(sqrt(lred[0]), 1e-6f);

    lred[tid] = kv * kv;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] += lred[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float ik = 1.0f / fmax(sqrt(lred[0]), 1e-6f);

    if (tid < hd) {
        lq[tid] = qv * iq;
        lk[tid] = kv * ik;
        lv[tid] = vv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float at = sigmoid_f(alpha[h]);
    float bt = sigmoid_f(beta[h]);
    int sh_base = h * hd * hd;

    if (tid < hd) {
        int r = tid;
        __global float* row = s_state + sh_base + r * hd;
        float dk = 0.0f;
        for (int c = 0; c < hd; c++) {
            float rv = row[c] * at;
            row[c] = rv;
            dk += rv * lk[c];
        }
        float err = bt * (lv[r] - dk);
        float dq = 0.0f;
        for (int c = 0; c < hd; c++) {
            float rv = row[c] + err * lk[c];
            row[c] = rv;
            dq += rv * lq[c];
        }
        ly[r] = dq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float yv = (tid < hd) ? ly[tid] : 0.0f;
    lred[tid] = yv * yv;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] += lred[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_y = rsqrt(lred[0] / (float)hd + 1e-6f);
    if (tid < hd) {
        y_in[h * hd + tid] = (yv * inv_y * out_norm_w[tid]) * silu_f(gate[h * hd + tid]);
    }
}

__kernel void local_attn_heads(
    __global const float* qkv,
    __global const float* qn_w,
    __global const float* kn_w,
    __global const float* cos_tab,
    __global const float* sin_tab,
    __global float* k_cache,
    __global float* v_cache,
    __global int* meta,
    __global float* y_in,
    int d,
    int hd,
    int w_win,
    int is_rel_rope
) {
    __local float lq[64];
    __local float lk[64];
    __local float lred[64];
    __local float scores[512];

    int h = get_group_id(0);
    int tid = get_local_id(0);

    float qv = (tid < hd) ? qkv[h * hd + tid] : 0.0f;
    float kv = (tid < hd) ? qkv[d + h * hd + tid] : 0.0f;

    lred[tid] = qv * qv;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] += lred[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_q = rsqrt(lred[0] / (float)hd + 1e-6f);

    lred[tid] = kv * kv;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] += lred[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_k = rsqrt(lred[0] / (float)hd + 1e-6f);

    int cache_len = meta[0];
    int ring_head = meta[1];
    int write_slot = (cache_len < w_win) ? cache_len : ring_head;
    int cur_len = (cache_len < w_win) ? (cache_len + 1) : w_win;
    int next_head = (cache_len < w_win) ? ring_head : ((ring_head + 1) % w_win);
    int oldest = (cur_len < w_win) ? 0 : next_head;

    int kc_base = h * w_win * hd;
    if (tid < hd) {
        lq[tid] = qv * inv_q * qn_w[tid];
        lk[tid] = kv * inv_k * kn_w[tid];
        k_cache[kc_base + write_slot * hd + tid] = lk[tid];
        v_cache[kc_base + write_slot * hd + tid] = qkv[2 * d + h * hd + tid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_sqrt_d = rsqrt((float)hd);
    int half_hd = hd >> 1;
    for (int t = tid; t < cur_len; t += 64) {
        int slot = oldest + t;
        if (slot >= w_win) slot -= w_win;
        __global const float* kt = k_cache + kc_base + slot * hd;
        float dot = 0.0f;
        if (is_rel_rope) {
            int dist = (cur_len - 1) - t;
            __global const float* ct = cos_tab + dist * half_hd;
            __global const float* st = sin_tab + dist * half_hd;
            for (int j = 0; j < half_hd; j++) {
                float q0 = lq[2 * j], q1 = lq[2 * j + 1];
                float qr0 = q0 * ct[j] - q1 * st[j];
                float qr1 = q0 * st[j] + q1 * ct[j];
                dot += qr0 * kt[2 * j] + qr1 * kt[2 * j + 1];
            }
        } else {
            for (int j = 0; j < hd; j++) dot += lq[j] * kt[j];
        }
        scores[t] = dot * inv_sqrt_d;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float tmax = -1e30f;
    for (int t = tid; t < cur_len; t += 64) tmax = fmax(tmax, scores[t]);
    lred[tid] = tmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] = fmax(lred[tid], lred[tid + off]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float max_s = lred[0];

    float tsum = 0.0f;
    for (int t = tid; t < cur_len; t += 64) {
        float e = exp(scores[t] - max_s);
        scores[t] = e;
        tsum += e;
    }
    lred[tid] = tsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) lred[tid] += lred[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_e = 1.0f / (lred[0] + 1e-9f);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < hd) {
        float acc = 0.0f;
        for (int t = 0; t < cur_len; t++) {
            int slot = oldest + t;
            if (slot >= w_win) slot -= w_win;
            acc += (scores[t] * inv_e) * v_cache[kc_base + slot * hd + tid];
        }
        y_in[h * hd + tid] = acc;
    }
}

__kernel void local_attn_advance_meta(__global int* meta, int w_win) {
    if (get_global_id(0) == 0) {
        if (meta[0] < w_win) meta[0] += 1;
        else meta[1] = (meta[1] + 1) % w_win;
    }
}

__kernel void argmax_f32(__global const float* logits, __global int* out_idx, int n) {
    __local float lval[256];
    __local int lidx[256];
    int lid = get_local_id(0);
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = lid; i < n; i += 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    lval[lid] = best_v;
    lidx[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (lid < off && lval[lid + off] > lval[lid]) {
            lval[lid] = lval[lid + off];
            lidx[lid] = lidx[lid + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out_idx[0] = lidx[0];
}

// ==================== GQA TRANSFORMER (QWEN2.5 / LLAMA / MISTRAL) ====================
__kernel void gqa_rope_kv_write(
    __global const float* k_in,
    __global const float* v_in,
    __global const float* cos_tab,
    __global const float* sin_tab,
    __global float* k_cache,
    __global float* v_cache,
    __global const int* meta,
    int n_kv,
    int hd,
    int max_ctx
) {
    int gid = get_global_id(0);
    int total = n_kv * hd;
    if (gid >= total) return;
    int kh = gid / hd;
    int j = gid - kh * hd;
    int half_d = hd >> 1;
    int pos = meta[0];
    if (pos >= max_ctx) pos = max_ctx - 1;
    int c_off = (kh * max_ctx + pos) * hd + j;
    v_cache[c_off] = v_in[gid];
    int base = kh * hd;
    if (j < half_d) {
        float x0 = k_in[base + j];
        float x1 = k_in[base + half_d + j];
        float c = cos_tab[pos * half_d + j];
        float s = sin_tab[pos * half_d + j];
        k_cache[c_off] = x0 * c - x1 * s;
    } else {
        int jj = j - half_d;
        float x0 = k_in[base + jj];
        float x1 = k_in[base + half_d + jj];
        float c = cos_tab[pos * half_d + jj];
        float s = sin_tab[pos * half_d + jj];
        k_cache[c_off] = x0 * s + x1 * c;
    }
}

__kernel void gqa_attn_heads(
    __global const float* q_in,
    __global const float* cos_tab,
    __global const float* sin_tab,
    __global const float* k_cache,
    __global const float* v_cache,
    __global const int* meta,
    __global float* y_out,
    int n_q,
    int n_kv,
    int hd,
    int max_ctx
) {
    __local float qh[128];
    __local float scores[2048];
    __local float lred[64];
    int h = get_group_id(0);
    int lid = get_local_id(0);
    if (h >= n_q) return;
    int half_d = hd >> 1;
    int pos = meta[0];
    if (pos >= max_ctx) pos = max_ctx - 1;
    int seq_len = pos + 1;
    int group = n_q / n_kv;
    int kh = h / (group > 0 ? group : 1);

    int qbase = h * hd;
    for (int j = lid; j < half_d; j += 64) {
        float x0 = q_in[qbase + j];
        float x1 = q_in[qbase + half_d + j];
        float c = cos_tab[pos * half_d + j];
        float s = sin_tab[pos * half_d + j];
        qh[j] = x0 * c - x1 * s;
        qh[half_d + j] = x0 * s + x1 * c;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_sqrt_d = rsqrt((float)hd);
    int kc_base = kh * max_ctx * hd;
    float local_max = -1e30f;
    for (int t = lid; t < seq_len; t += 64) {
        __global const float* kt = k_cache + kc_base + t * hd;
        float dot = 0.0f;
        for (int j = 0; j < hd; j++) dot += qh[j] * kt[j];
        float sv = dot * inv_sqrt_d;
        scores[t] = sv;
        if (sv > local_max) local_max = sv;
    }
    lred[lid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (lid < off && lred[lid + off] > lred[lid]) lred[lid] = lred[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float max_s = lred[0];

    float local_sum = 0.0f;
    for (int t = lid; t < seq_len; t += 64) {
        float e = exp(scores[t] - max_s);
        scores[t] = e;
        local_sum += e;
    }
    lred[lid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (lid < off) lred[lid] += lred[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_e = 1.0f / (lred[0] + 1e-9f);

    for (int j = lid; j < hd; j += 64) {
        float acc = 0.0f;
        for (int t = 0; t < seq_len; t++) {
            acc += (scores[t] * inv_e) * v_cache[kc_base + t * hd + j];
        }
        y_out[h * hd + j] = acc;
    }
}

__kernel void gqa_meta_step(__global int* meta, int max_ctx) {
    int p = meta[0] + 1;
    if (p >= max_ctx) p = max_ctx - 1;
    meta[0] = p;
}

// ==================== Q4_0 GPU KERNELS (16 bytes + 1 float scale per 32 weights) ====================
inline float dot_q4_coop(
    __global const uchar* row_q,
    __global const float* row_s,
    __global const float* x,
    int k,
    int lid,
    __local float* lacc
) {
    int nb = k >> 5;
    int total_bytes = nb << 4;
    float acc = 0.0f;
    for (int idx = lid; idx < total_bytes; idx += 32) {
        int b = idx >> 4;
        int j = idx & 15;
        uchar byte = row_q[idx];
        float sc = row_s[b];
        int base = b << 5;
        float lo = (float)((int)(byte & 0x0Fu) - 8);
        float hi = (float)((int)((byte >> 4) & 0x0Fu) - 8);
        acc += (lo * x[base + j] + hi * x[base + 16 + j]) * sc;
    }
    lacc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) lacc[lid] += lacc[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 8)  lacc[lid] += lacc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 4)  lacc[lid] += lacc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 2)  lacc[lid] += lacc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    return lacc[0] + lacc[1];
}

__kernel void gemv_q4_coop(
    __global const uchar* q,
    __global const float* s,
    __global const float* bias,
    int has_bias,
    int add_residual,
    __global const float* x,
    __global float* y,
    int m,
    int k
) {
    __local float lacc[32];
    int o = get_group_id(0);
    int lid = get_local_id(0);
    if (o >= m) return;
    int nb = k >> 5;
    float v = dot_q4_coop(q + (long)o * (nb << 4), s + (long)o * nb, x, k, lid, lacc);
    if (lid == 0) {
        if (has_bias) v += bias[o];
        if (add_residual) y[o] += v; else y[o] = v;
    }
}

__kernel void gemv_q4_silu_coop(
    __global const uchar* q, __global const float* s, __global const float* bias,
    __global const float* x, __global float* y, int m, int k
) {
    __local float lacc[32];
    int o = get_group_id(0);
    int lid = get_local_id(0);
    if (o >= m) return;
    int nb = k >> 5;
    float v = dot_q4_coop(q + (long)o * (nb << 4), s + (long)o * nb, x, k, lid, lacc);
    if (lid == 0) {
        y[o] = silu_f(v + bias[o]);
    }
}

__kernel void gemv_q4_head_4row(
    __global const uchar* q,
    __global const float* s,
    __global const float* x,
    __global float* y,
    int m,
    int k
) {
    __local float lx[1024];
    __local float lacc[64];
    int base_o = get_group_id(0) * 4;
    int lid = get_local_id(0);
    for (int i = lid; i < k; i += 64) {
        lx[i] = x[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int sub = lid >> 4;
    int lane = lid & 15;
    int o = base_o + sub;
    int nb = k >> 5;
    float acc = 0.0f;
    if (o < m) {
        __global const uchar* row_q = q + (long)o * (nb << 4);
        __global const float* row_s = s + (long)o * nb;
        for (int b = 0; b < nb; b++) {
            uchar byte = row_q[(b << 4) + lane];
            float sc = row_s[b];
            int base = b << 5;
            float lo = (float)((int)(byte & 0x0Fu) - 8);
            float hi = (float)((int)((byte >> 4) & 0x0Fu) - 8);
            acc += (lo * lx[base + lane] + hi * lx[base + 16 + lane]) * sc;
        }
    }
    lacc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) lacc[lid] += lacc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) lacc[lid] += lacc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) lacc[lid] += lacc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && o < m) {
        y[o] = lacc[lid] + lacc[lid + 1];
    }
}

__kernel void moe_all_up_swiglu_q4(
    __global const uchar* sh_q, __global const float* sh_s,
    __global const uchar* ex_q, __global const float* ex_s,
    __global const int* route_idx,
    int ex_q_stride, int ex_s_stride,
    __global const float* z,
    __global float* sh_mid, __global float* ex_m0, __global float* ex_m1,
    int h_sh, int h_ex, int d
) {
    __local float lacc[32];
    int gid = get_group_id(0);
    int lid = get_local_id(0);
    int nb = d >> 5;
    int row_qb = nb << 4;

    __global const uchar* row_g;
    __global const uchar* row_u;
    __global const float* sc_g;
    __global const float* sc_u;
    __global float* dst;
    int out_idx;

    if (gid < h_sh) {
        out_idx = gid;
        row_g = sh_q + (long)out_idx * row_qb;
        row_u = sh_q + (long)(h_sh + out_idx) * row_qb;
        sc_g = sh_s + (long)out_idx * nb;
        sc_u = sh_s + (long)(h_sh + out_idx) * nb;
        dst = sh_mid;
    } else if (gid < h_sh + h_ex) {
        out_idx = gid - h_sh;
        int e = route_idx[0];
        row_g = ex_q + (long)e * ex_q_stride + (long)out_idx * row_qb;
        row_u = ex_q + (long)e * ex_q_stride + (long)(h_ex + out_idx) * row_qb;
        sc_g = ex_s + (long)e * ex_s_stride + (long)out_idx * nb;
        sc_u = ex_s + (long)e * ex_s_stride + (long)(h_ex + out_idx) * nb;
        dst = ex_m0;
    } else {
        out_idx = gid - h_sh - h_ex;
        int e = route_idx[1];
        row_g = ex_q + (long)e * ex_q_stride + (long)out_idx * row_qb;
        row_u = ex_q + (long)e * ex_q_stride + (long)(h_ex + out_idx) * row_qb;
        sc_g = ex_s + (long)e * ex_s_stride + (long)out_idx * nb;
        sc_u = ex_s + (long)e * ex_s_stride + (long)(h_ex + out_idx) * nb;
        dst = ex_m1;
    }

    float g = dot_q4_coop(row_g, sc_g, z, d, lid, lacc);
    float u = dot_q4_coop(row_u, sc_u, z, d, lid, lacc);
    if (lid == 0) {
        dst[out_idx] = silu_f(g) * u;
    }
}

__kernel void moe_all_dn_combine_q4(
    __global const uchar* sh_q, __global const float* sh_s,
    __global const uchar* ex_q, __global const float* ex_s,
    __global const int* route_idx, __global const float* route_prob,
    int ex_q_stride, int ex_s_stride,
    __global const float* sh_mid, __global const float* ex_m0, __global const float* ex_m1,
    __global float* x,
    int d, int h_sh, int h_ex
) {
    __local float lacc[32];
    int o = get_group_id(0);
    int lid = get_local_id(0);
    if (o >= d) return;

    int nb_sh = h_sh >> 5;
    int nb_ex = h_ex >> 5;
    float s_sh = dot_q4_coop(sh_q + (long)o * (nb_sh << 4), sh_s + (long)o * nb_sh, sh_mid, h_sh, lid, lacc);
    int e0 = route_idx[0];
    int e1 = route_idx[1];
    float s_e0 = dot_q4_coop(ex_q + (long)e0 * ex_q_stride + (long)o * (nb_ex << 4), ex_s + (long)e0 * ex_s_stride + (long)o * nb_ex, ex_m0, h_ex, lid, lacc);
    float s_e1 = dot_q4_coop(ex_q + (long)e1 * ex_q_stride + (long)o * (nb_ex << 4), ex_s + (long)e1 * ex_s_stride + (long)o * nb_ex, ex_m1, h_ex, lid, lacc);
    if (lid == 0) {
        x[o] += s_sh + route_prob[0] * s_e0 + route_prob[1] * s_e1;
    }
}

// ==================== v1.0 TURBO 4-ROW SHARED-X KERNELS (4x-8x FEWER GLOBAL X READS) ====================
__kernel void gemv_i8_4row_gen(
    __global const char* q,
    __global const float* s,
    __global const float* bias,
    int has_bias,
    int add_residual,
    __global const float* x,
    __global float* y,
    int m,
    int k
) {
    __local float lx[1024];
    __local float lacc[64];
    int base_o = get_group_id(0) * 4;
    int lid = get_local_id(0);
    for (int i = lid; i < k; i += 64) {
        lx[i] = x[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int sub = lid >> 4;
    int lane = lid & 15;
    int o = base_o + sub;
    float acc = 0.0f;
    if (o < m) {
        __global const char4* row4 = (__global const char4*)(q + (long)o * k);
        int k4 = k >> 2;
        for (int i = lane; i < k4; i += 16) {
            char4 qv = row4[i];
            int idx = i << 2;
            acc += ((float)qv.x) * lx[idx] + ((float)qv.y) * lx[idx + 1]
                 + ((float)qv.z) * lx[idx + 2] + ((float)qv.w) * lx[idx + 3];
        }
    }
    lacc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) lacc[lid] += lacc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) lacc[lid] += lacc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) lacc[lid] += lacc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && o < m) {
        float v = (lacc[lid] + lacc[lid + 1]) * s[o];
        if (has_bias) v += bias[o];
        if (add_residual) y[o] += v; else y[o] = v;
    }
}

__kernel void gemv_q4_4row_gen(
    __global const uchar* q,
    __global const float* s,
    __global const float* bias,
    int has_bias,
    int add_residual,
    __global const float* x,
    __global float* y,
    int m,
    int k
) {
    __local float lx[1024];
    __local float lacc[64];
    int base_o = get_group_id(0) * 4;
    int lid = get_local_id(0);
    for (int i = lid; i < k; i += 64) {
        lx[i] = x[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int sub = lid >> 4;
    int lane = lid & 15;
    int o = base_o + sub;
    int nb = k >> 5;
    float acc = 0.0f;
    if (o < m) {
        __global const uchar* row_q = q + (long)o * (nb << 4);
        __global const float* row_s = s + (long)o * nb;
        for (int b = 0; b < nb; b++) {
            uchar byte = row_q[(b << 4) + lane];
            float sc = row_s[b];
            int base = b << 5;
            float lo = (float)((int)(byte & 0x0Fu) - 8);
            float hi = (float)((int)((byte >> 4) & 0x0Fu) - 8);
            acc += (lo * lx[base + lane] + hi * lx[base + 16 + lane]) * sc;
        }
    }
    lacc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) lacc[lid] += lacc[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) lacc[lid] += lacc[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) lacc[lid] += lacc[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && o < m) {
        float v = lacc[lid] + lacc[lid + 1];
        if (has_bias) v += bias[o];
        if (add_residual) y[o] += v; else y[o] = v;
    }
}

// 4-pair-per-workgroup Dense SwiGLU Up-Projection (caches z[0..d] ONCE for 8 rows = 4 gate + 4 up!)
__kernel void dense_swiglu_up_i8_4row(
    __global const char* sh_q,
    __global const float* sh_s,
    __global const float* z,
    __global float* sh_mid,
    int h_sh,
    int d
) {
    __local float lx[1024];
    __local float lg[64];
    __local float lu[64];
    int base_o = get_group_id(0) * 4;
    int lid = get_local_id(0);
    for (int i = lid; i < d; i += 64) {
        lx[i] = z[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int sub = lid >> 4;
    int lane = lid & 15;
    int o = base_o + sub;
    float ag = 0.0f;
    float au = 0.0f;
    if (o < h_sh) {
        __global const char4* rg = (__global const char4*)(sh_q + (long)o * d);
        __global const char4* ru = (__global const char4*)(sh_q + (long)(h_sh + o) * d);
        int d4 = d >> 2;
        for (int i = lane; i < d4; i += 16) {
            int idx = i << 2;
            float x0 = lx[idx], x1 = lx[idx + 1], x2 = lx[idx + 2], x3 = lx[idx + 3];
            char4 qg = rg[i];
            char4 qu = ru[i];
            ag += ((float)qg.x) * x0 + ((float)qg.y) * x1 + ((float)qg.z) * x2 + ((float)qg.w) * x3;
            au += ((float)qu.x) * x0 + ((float)qu.y) * x1 + ((float)qu.z) * x2 + ((float)qu.w) * x3;
        }
    }
    lg[lid] = ag;
    lu[lid] = au;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { lg[lid] += lg[lid + 8]; lu[lid] += lu[lid + 8]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { lg[lid] += lg[lid + 4]; lu[lid] += lu[lid + 4]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { lg[lid] += lg[lid + 2]; lu[lid] += lu[lid + 2]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && o < h_sh) {
        float g = (lg[lid] + lg[lid + 1]) * sh_s[o];
        float u = (lu[lid] + lu[lid + 1]) * sh_s[h_sh + o];
        sh_mid[o] = silu_f(g) * u;
    }
}

__kernel void dense_swiglu_up_q4_4row(
    __global const uchar* sh_q,
    __global const float* sh_s,
    __global const float* z,
    __global float* sh_mid,
    int h_sh,
    int d
) {
    __local float lx[1024];
    __local float lg[64];
    __local float lu[64];
    int base_o = get_group_id(0) * 4;
    int lid = get_local_id(0);
    for (int i = lid; i < d; i += 64) {
        lx[i] = z[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int sub = lid >> 4;
    int lane = lid & 15;
    int o = base_o + sub;
    int nb = d >> 5;
    int row_qb = nb << 4;
    float ag = 0.0f;
    float au = 0.0f;
    if (o < h_sh) {
        __global const uchar* rg = sh_q + (long)o * row_qb;
        __global const uchar* ru = sh_q + (long)(h_sh + o) * row_qb;
        __global const float* sg = sh_s + (long)o * nb;
        __global const float* su = sh_s + (long)(h_sh + o) * nb;
        for (int b = 0; b < nb; b++) {
            int base = b << 5;
            float xlo = lx[base + lane];
            float xhi = lx[base + 16 + lane];
            uchar bg = rg[(b << 4) + lane];
            uchar bu = ru[(b << 4) + lane];
            ag += (((float)((int)(bg & 0x0Fu) - 8)) * xlo + ((float)((int)((bg >> 4) & 0x0Fu) - 8)) * xhi) * sg[b];
            au += (((float)((int)(bu & 0x0Fu) - 8)) * xlo + ((float)((int)((bu >> 4) & 0x0Fu) - 8)) * xhi) * su[b];
        }
    }
    lg[lid] = ag;
    lu[lid] = au;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { lg[lid] += lg[lid + 8]; lu[lid] += lu[lid + 8]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { lg[lid] += lg[lid + 4]; lu[lid] += lu[lid + 4]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { lg[lid] += lg[lid + 2]; lu[lid] += lu[lid + 2]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && o < h_sh) {
        float g = lg[lid] + lg[lid + 1];
        float u = lu[lid] + lu[lid + 1];
        sh_mid[o] = silu_f(g) * u;
    }
}

// 128-thread wide-K GEMV (saturates VRAM bandwidth for sh_dn k=4864+)
__kernel void gemv_i8_128(
    __global const char* q,
    __global const float* s,
    __global const float* bias,
    int has_bias,
    int add_residual,
    __global const float* x,
    __global float* y,
    int m,
    int k
) {
    __local float lacc[128];
    int o = get_group_id(0);
    int lid = get_local_id(0);
    if (o >= m) return;
    __global const char4* q4 = (__global const char4*)(q + (long)o * k);
    __global const float4* x4 = (__global const float4*)x;
    int k4 = k >> 2;
    float acc = 0.0f;
    for (int i = lid; i < k4; i += 128) {
        char4 qv = q4[i];
        float4 xv = x4[i];
        acc += ((float)qv.x) * xv.x + ((float)qv.y) * xv.y
             + ((float)qv.z) * xv.z + ((float)qv.w) * xv.w;
    }
    lacc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off) lacc[lid] += lacc[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        float v = lacc[0] * s[o];
        if (has_bias) v += bias[o];
        if (add_residual) y[o] += v; else y[o] = v;
    }
}

__kernel void gemv_q4_128(
    __global const uchar* q,
    __global const float* s,
    __global const float* bias,
    int has_bias,
    int add_residual,
    __global const float* x,
    __global float* y,
    int m,
    int k
) {
    __local float lacc[128];
    int o = get_group_id(0);
    int lid = get_local_id(0);
    if (o >= m) return;
    int nb = k >> 5;
    int total_bytes = nb << 4;
    __global const uchar* row_q = q + (long)o * total_bytes;
    __global const float* row_s = s + (long)o * nb;
    float acc = 0.0f;
    for (int idx = lid; idx < total_bytes; idx += 128) {
        int b = idx >> 4;
        int j = idx & 15;
        uchar byte = row_q[idx];
        int base = b << 5;
        float lo = (float)((int)(byte & 0x0Fu) - 8);
        float hi = (float)((int)((byte >> 4) & 0x0Fu) - 8);
        acc += (lo * x[base + j] + hi * x[base + 16 + j]) * row_s[b];
    }
    lacc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {
        if (lid < off) lacc[lid] += lacc[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        float v = lacc[0];
        if (has_bias) v += bias[o];
        if (add_residual) y[o] += v; else y[o] = v;
    }
}
"#;

#[cfg(any(windows, unix))]
enum GpuMixer {
    RgLru {
        in_q: ClMem, in_s: ClMem, conv_w: ClMem, conv_b: ClMem,
        dt1_q: ClMem, dt1_s: ClMem, dt1_b: ClMem,
        dt2_q: ClMem, dt2_s: ClMem, dt2_b: ClMem,
        log_rate: ClMem, out_q: ClMem, out_s: ClMem,
        h_state: ClMem, c_state: ClMem,
    },
    DeltaNet {
        qkv_q: ClMem, qkv_s: ClMem, conv_w: ClMem, conv_b: ClMem,
        alpha_w: ClMem, alpha_b: ClMem, beta_w: ClMem, beta_b: ClMem,
        gate_q: ClMem, gate_s: ClMem, out_norm_w: ClMem, out_q: ClMem, out_s: ClMem,
        s_state: ClMem, c_state: ClMem,
    },
    LocalAttn {
        qkv_q: ClMem, qkv_s: ClMem, qn_w: ClMem, kn_w: ClMem, out_q: ClMem, out_s: ClMem,
        k_cache: ClMem, v_cache: ClMem, meta: ClMem, w_win: usize,
    },
    GqaAttn {
        q_q: ClMem, q_s: ClMem, q_b: Option<ClMem>,
        k_q: ClMem, k_s: ClMem, k_b: Option<ClMem>,
        v_q: ClMem, v_s: ClMem, v_b: Option<ClMem>,
        out_q: ClMem, out_s: ClMem,
        k_cache: ClMem, v_cache: ClMem, meta: ClMem, max_ctx: usize,
    },
}

#[cfg(any(windows, unix))]
struct GpuLayer {
    m_norm: ClMem,
    mixer: GpuMixer,
    f_norm: ClMem,
    router_w: ClMem,
    exp_bias: ClMem,
    sh_up_q: ClMem, sh_up_s: ClMem, sh_dn_q: ClMem, sh_dn_s: ClMem,
    w_up_q: ClMem, w_up_s: ClMem, w_dn_q: ClMem, w_dn_s: ClMem,
}

/// 100% Full-GPU Resident Fused OpenCL LRA Engine (~55 fused kernels/token, 0 PCIe sync between layers).
#[cfg(any(windows, unix))]
pub struct GpuResidentEngine<'a> {
    pub cart: &'a DwcCartridge,
    pub device_name: String,
    pub vram_mib: u64,
    api: ClApi,
    ctx: ClContext,
    queue: ClCommandQueue,
    prog: ClProgram,
    all_mems: Vec<ClMem>,
    k_emb: ClKernel,
    k_rmsnorm: ClKernel,
    k_gemv_i8: ClKernel,
    k_gemv_128: ClKernel,
    k_gemv_4row: ClKernel,
    k_dense_up_4row: ClKernel,
    k_gemv_silu: ClKernel,
    k_head_4row: ClKernel,
    k_ffn_norm_router: ClKernel,
    k_moe_up: ClKernel,
    k_moe_dn: ClKernel,
    k_dn_ab: ClKernel,
    k_rg_conv: ClKernel,
    k_rg_rec: ClKernel,
    k_dn_conv: ClKernel,
    k_dn_heads: ClKernel,
    k_la_heads: ClKernel,
    k_la_meta: ClKernel,
    k_gqa_kv: ClKernel,
    k_gqa_heads: ClKernel,
    k_gqa_meta: ClKernel,
    k_argmax: ClKernel,
    emb_q: ClMem, emb_s: ClMem, norm_w: ClMem, head_q: ClMem, head_s: ClMem,
    cos_tab: ClMem, sin_tab: ClMem, dummy_bias: ClMem,
    layers: Vec<GpuLayer>,
    x: ClMem, z: ClMem,
    vg: ClMem, vc: ClMem, dt1: ClMem, dt2: ClMem, y_rg: ClMem,
    qkv: ClMem, k_buf: ClMem, v_buf: ClMem, k_conv: ClMem, alpha: ClMem, beta: ClMem, gate: ClMem, y_in: ClMem,
    sh_mid: ClMem, ex_m0: ClMem, ex_m1: ClMem,
    route_idx: ClMem, route_prob: ClMem,
    logits: ClMem, top_tok: ClMem,
}

#[cfg(any(windows, unix))]
impl<'a> GpuResidentEngine<'a> {
    fn upload_bytes(api: &ClApi, ctx: ClContext, all: &mut Vec<ClMem>, bytes: &[u8]) -> Result<ClMem, String> {
        let mut err = 0;
        let mem = unsafe {
            (api.create_buffer)(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes.len().max(4), bytes.as_ptr() as *mut c_void, &mut err)
        };
        if err != CL_SUCCESS || mem.is_null() {
            return Err(format!("GPU upload failed ({err})"));
        }
        all.push(mem);
        Ok(mem)
    }

    fn upload_f32(api: &ClApi, ctx: ClContext, all: &mut Vec<ClMem>, data: &[f32]) -> Result<ClMem, String> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        Self::upload_bytes(api, ctx, all, bytes)
    }

    fn alloc_zero_rw(api: &ClApi, ctx: ClContext, all: &mut Vec<ClMem>, n_bytes: usize) -> Result<ClMem, String> {
        let zeros = vec![0u8; n_bytes.max(4)];
        let mut err = 0;
        let mem = unsafe {
            (api.create_buffer)(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, zeros.len(), zeros.as_ptr() as *mut c_void, &mut err)
        };
        if err != CL_SUCCESS || mem.is_null() {
            return Err(format!("GPU alloc failed ({err})"));
        }
        all.push(mem);
        Ok(mem)
    }

    pub fn new(cart: &'a DwcCartridge, device_index: usize) -> Result<Self, String> {
        if cart.header.quant_mode > 1 {
            return Err("GpuResidentEngine supports INT8 (quant_mode=0) and Q4_0 (quant_mode=1) cartridges".into());
        }
        let is_q4 = cart.header.quant_mode == 1;
        let api = ClApi::load().ok_or_else(|| "OpenCL runtime not found".to_string())?;
        let mut all_mems = Vec::with_capacity(256);

        let (dev, device_name, vram_mib) = unsafe {
            let mut n_plat = 0;
            if (api.get_platform_ids)(0, std::ptr::null_mut(), &mut n_plat) != CL_SUCCESS || n_plat == 0 {
                return Err("No OpenCL platforms found".into());
            }
            let mut plats = vec![std::ptr::null_mut(); n_plat as usize];
            (api.get_platform_ids)(n_plat, plats.as_mut_ptr(), std::ptr::null_mut());
            let mut found = Vec::new();
            for plat in plats {
                let mut n_dev = 0;
                if (api.get_device_ids)(plat, CL_DEVICE_TYPE_GPU, 0, std::ptr::null_mut(), &mut n_dev) != CL_SUCCESS || n_dev == 0 {
                    continue;
                }
                let mut devs = vec![std::ptr::null_mut(); n_dev as usize];
                (api.get_device_ids)(plat, CL_DEVICE_TYPE_GPU, n_dev, devs.as_mut_ptr(), std::ptr::null_mut());
                for d in devs {
                    let mut nbuf = [0u8; 256];
                    let mut sz = 0;
                    let _ = (api.get_device_info)(d, CL_DEVICE_NAME, 256, nbuf.as_mut_ptr() as *mut c_void, &mut sz);
                    let name = CStr::from_bytes_until_nul(&nbuf).map(|c| c.to_string_lossy().trim().to_string()).unwrap_or_else(|_| "GPU".into());
                    let mut mem = 0u64;
                    let _ = (api.get_device_info)(d, CL_DEVICE_GLOBAL_MEM_SIZE, 8, &mut mem as *mut _ as *mut c_void, std::ptr::null_mut());
                    found.push((d, name, mem / (1024 * 1024)));
                }
            }
            found.into_iter().nth(device_index).ok_or_else(|| format!("GPU #{device_index} not found"))?
        };

        let (ctx, queue, prog) = unsafe {
            let mut err = 0;
            let ctx = (api.create_context)(std::ptr::null(), 1, &dev, std::ptr::null(), std::ptr::null_mut(), &mut err);
            if ctx.is_null() || err != CL_SUCCESS { return Err(format!("clCreateContext failed ({err})")); }
            let queue = (api.create_command_queue)(ctx, dev, 0, &mut err);
            if queue.is_null() || err != CL_SUCCESS { (api.release_context)(ctx); return Err(format!("clCreateCommandQueue failed ({err})")); }
            let src_c = CString::new(RESIDENT_CL_SRC).unwrap();
            let src_ptr = src_c.as_ptr();
            let src_len = RESIDENT_CL_SRC.len();
            let prog = (api.create_program_with_source)(ctx, 1, &src_ptr, &src_len, &mut err);
            let opts = CString::new("-cl-fast-relaxed-math").unwrap();
            let berr = (api.build_program)(prog, 1, &dev, opts.as_ptr(), std::ptr::null(), std::ptr::null_mut());
            if berr != CL_SUCCESS {
                let mut log = vec![0u8; 8192];
                let mut lsz = 0;
                let _ = (api.get_program_build_info)(prog, dev, CL_PROGRAM_BUILD_LOG, log.len(), log.as_mut_ptr() as *mut c_void, &mut lsz);
                let log_s = String::from_utf8_lossy(&log[..lsz.min(log.len())]).to_string();
                (api.release_program)(prog); (api.release_command_queue)(queue); (api.release_context)(ctx);
                return Err(format!("OpenCL JIT build failed ({berr}): {log_s}"));
            }
            (ctx, queue, prog)
        };

        let mk_k = |name: &str| -> Result<ClKernel, String> {
            let c = CString::new(name).unwrap();
            let mut err = 0;
            let k = unsafe { (api.create_kernel)(prog, c.as_ptr(), &mut err) };
            if k.is_null() || err != CL_SUCCESS { Err(format!("create_kernel({name}) failed ({err})")) } else { Ok(k) }
        };

        let k_emb = mk_k("emb_lookup_i8")?;
        let k_rmsnorm = mk_k("rmsnorm_f32")?;
        let k_gemv_i8 = mk_k(if is_q4 { "gemv_q4_coop" } else { "gemv_i8_coop" })?;
        let k_gemv_128 = mk_k(if is_q4 { "gemv_q4_128" } else { "gemv_i8_128" })?;
        let k_gemv_4row = mk_k(if is_q4 { "gemv_q4_4row_gen" } else { "gemv_i8_4row_gen" })?;
        let k_dense_up_4row = mk_k(if is_q4 { "dense_swiglu_up_q4_4row" } else { "dense_swiglu_up_i8_4row" })?;
        let k_gemv_silu = mk_k(if is_q4 { "gemv_q4_silu_coop" } else { "gemv_i8_silu_coop" })?;
        let k_head_4row = mk_k(if is_q4 { "gemv_q4_head_4row" } else { "gemv_i8_head_4row" })?;
        let k_ffn_norm_router = mk_k("ffn_norm_and_router")?;
        let k_moe_up = mk_k(if is_q4 { "moe_all_up_swiglu_q4" } else { "moe_all_up_swiglu" })?;
        let k_moe_dn = mk_k(if is_q4 { "moe_all_dn_combine_q4" } else { "moe_all_dn_combine" })?;
        let k_dn_ab = mk_k("deltanet_alpha_beta")?;
        let k_rg_conv = mk_k("rglru_conv_silu")?;
        let k_rg_rec = mk_k("rglru_recurrence")?;
        let k_dn_conv = mk_k("deltanet_conv_silu")?;
        let k_dn_heads = mk_k("deltanet_heads")?;
        let k_la_heads = mk_k("local_attn_heads")?;
        let k_la_meta = mk_k("local_attn_advance_meta")?;
        let k_gqa_kv = mk_k("gqa_rope_kv_write")?;
        let k_gqa_heads = mk_k("gqa_attn_heads")?;
        let k_gqa_meta = mk_k("gqa_meta_step")?;
        let k_argmax = mk_k("argmax_f32")?;

        let cfg = &cart.header.config;
        let d = cfg.d_model;
        let inner = cfg.delta_heads * cfg.delta_head_dim;
        let ahd = d / cfg.attn_heads;
        let half = ahd / 2;
        let max_w = cfg.local_windows.iter().copied().max().unwrap_or(512).max(16);
        let rope_theta = if cfg.pos_mode == 2 { 1_000_000.0f32 } else { 10_000.0f32 };
        let mut cos_v = vec![0.0f32; max_w * half];
        let mut sin_v = vec![0.0f32; max_w * half];
        for dist in 0..max_w {
            for j in 0..half {
                let freq = rope_theta.powf(-(2.0 * (j as f32)) / (ahd as f32));
                let ang = (dist as f32) * freq;
                cos_v[dist * half + j] = ang.cos();
                sin_v[dist * half + j] = ang.sin();
            }
        }

        let emb_q = Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8("emb.q")?)?;
        let emb_s = Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32("emb.s")?)?;
        let norm_w = Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32("norm.w")?)?;
        let head_q = Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8("head.q")?)?;
        let head_s = Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32("head.s")?)?;
        let cos_tab = Self::upload_f32(&api, ctx, &mut all_mems, &cos_v)?;
        let sin_tab = Self::upload_f32(&api, ctx, &mut all_mems, &sin_v)?;
        let dummy_bias = Self::upload_f32(&api, ctx, &mut all_mems, &[0.0f32])?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let m_norm = Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.m_norm"))?)?;
            let mixer = match cfg.layer_types[i] {
                0 => GpuMixer::RgLru {
                    in_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.in.q"))?)?,
                    in_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.in.s"))?)?,
                    conv_w: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.conv_w"))?)?,
                    conv_b: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.conv_b"))?)?,
                    dt1_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.dt1.q"))?)?,
                    dt1_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.dt1.s"))?)?,
                    dt1_b: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.dt1_b"))?)?,
                    dt2_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.dt2.q"))?)?,
                    dt2_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.dt2.s"))?)?,
                    dt2_b: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.dt2_b"))?)?,
                    log_rate: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.log_rate"))?)?,
                    out_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.out.q"))?)?,
                    out_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.out.s"))?)?,
                    h_state: Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.rglru_m * 4)?,
                    c_state: Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.rglru_m * 3 * 4)?,
                },
                1 => GpuMixer::DeltaNet {
                    qkv_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.qkv.q"))?)?,
                    qkv_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.qkv.s"))?)?,
                    conv_w: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.conv_w"))?)?,
                    conv_b: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.conv_b"))?)?,
                    alpha_w: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.alpha_w"))?)?,
                    alpha_b: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.alpha_b"))?)?,
                    beta_w: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.beta_w"))?)?,
                    beta_b: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.beta_b"))?)?,
                    gate_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.gate.q"))?)?,
                    gate_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.gate.s"))?)?,
                    out_norm_w: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.out_norm_w"))?)?,
                    out_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.out.q"))?)?,
                    out_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.out.s"))?)?,
                    s_state: Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.delta_heads * cfg.delta_head_dim * cfg.delta_head_dim * 4)?,
                    c_state: Self::alloc_zero_rw(&api, ctx, &mut all_mems, inner * 3 * 4)?,
                },
                2 => {
                    let w_win = cfg.local_windows[i];
                    GpuMixer::LocalAttn {
                        qkv_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.qkv.q"))?)?,
                        qkv_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.qkv.s"))?)?,
                        qn_w: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.qn_w"))?)?,
                        kn_w: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.kn_w"))?)?,
                        out_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.out.q"))?)?,
                        out_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.out.s"))?)?,
                        k_cache: Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.attn_heads * w_win * ahd * 4)?,
                        v_cache: Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.attn_heads * w_win * ahd * 4)?,
                        meta: Self::alloc_zero_rw(&api, ctx, &mut all_mems, 8)?,
                        w_win,
                    }
                }
                3 => {
                    let max_ctx = cfg.local_windows[i].max(256).min(2048);
                    let kv_heads = cfg.delta_heads.max(1);
                    let hd = d / cfg.attn_heads;
                    let q_b = match cart.tensor_f32(&format!("L{i}.q.b")) {
                        Ok(s) => Some(Self::upload_f32(&api, ctx, &mut all_mems, s)?),
                        Err(_) => None,
                    };
                    let k_b = match cart.tensor_f32(&format!("L{i}.k.b")) {
                        Ok(s) => Some(Self::upload_f32(&api, ctx, &mut all_mems, s)?),
                        Err(_) => None,
                    };
                    let v_b = match cart.tensor_f32(&format!("L{i}.v.b")) {
                        Ok(s) => Some(Self::upload_f32(&api, ctx, &mut all_mems, s)?),
                        Err(_) => None,
                    };
                    GpuMixer::GqaAttn {
                        q_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.q.q"))?)?,
                        q_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.q.s"))?)?,
                        q_b,
                        k_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.k.q"))?)?,
                        k_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.k.s"))?)?,
                        k_b,
                        v_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.v.q"))?)?,
                        v_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.v.s"))?)?,
                        v_b,
                        out_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.out.q"))?)?,
                        out_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.out.s"))?)?,
                        k_cache: Self::alloc_zero_rw(&api, ctx, &mut all_mems, kv_heads * max_ctx * hd * 4)?,
                        v_cache: Self::alloc_zero_rw(&api, ctx, &mut all_mems, kv_heads * max_ctx * hd * 4)?,
                        meta: Self::alloc_zero_rw(&api, ctx, &mut all_mems, 8)?,
                        max_ctx,
                    }
                }
                other => return Err(format!("Unknown layer type {other}")),
            };
            let has_moe = cfg.num_experts > 0;
            layers.push(GpuLayer {
                m_norm,
                mixer,
                f_norm: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.f_norm"))?)?,
                router_w: if has_moe { Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.router_w"))?)? } else { dummy_bias },
                exp_bias: if has_moe { Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.exp_bias"))?)? } else { dummy_bias },
                sh_up_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.sh_up.q"))?)?,
                sh_up_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.sh_up.s"))?)?,
                sh_dn_q: Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.sh_dn.q"))?)?,
                sh_dn_s: Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.sh_dn.s"))?)?,
                w_up_q: if has_moe { Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.w_up.q"))?)? } else { dummy_bias },
                w_up_s: if has_moe { Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.w_up.s"))?)? } else { dummy_bias },
                w_dn_q: if has_moe { Self::upload_bytes(&api, ctx, &mut all_mems, cart.tensor_u8(&format!("L{i}.w_dn.q"))?)? } else { dummy_bias },
                w_dn_s: if has_moe { Self::upload_f32(&api, ctx, &mut all_mems, cart.tensor_f32(&format!("L{i}.w_dn.s"))?)? } else { dummy_bias },
            });
        }

        let max_qkv = (3 * inner).max(3 * d);
        let x = Self::alloc_zero_rw(&api, ctx, &mut all_mems, d * 4)?;
        let z = Self::alloc_zero_rw(&api, ctx, &mut all_mems, d * 4)?;
        let vg = Self::alloc_zero_rw(&api, ctx, &mut all_mems, 2 * cfg.rglru_m.max(1) * 4)?;
        let vc = Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.rglru_m.max(1) * 4)?;
        let dt1 = Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.rglru_r.max(1) * 4)?;
        let dt2 = Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.rglru_m.max(1) * 4)?;
        let y_rg = Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.rglru_m.max(1) * 4)?;
        let qkv = Self::alloc_zero_rw(&api, ctx, &mut all_mems, max_qkv * 4)?;
        let k_buf = Self::alloc_zero_rw(&api, ctx, &mut all_mems, inner.max(d) * 4)?;
        let v_buf = Self::alloc_zero_rw(&api, ctx, &mut all_mems, inner.max(d) * 4)?;
        let k_conv = Self::alloc_zero_rw(&api, ctx, &mut all_mems, inner.max(1) * 4)?;
        let alpha = Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.delta_heads.max(1) * 4)?;
        let beta = Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.delta_heads.max(1) * 4)?;
        let gate = Self::alloc_zero_rw(&api, ctx, &mut all_mems, inner.max(1) * 4)?;
        let y_in = Self::alloc_zero_rw(&api, ctx, &mut all_mems, inner.max(d) * 4)?;
        let sh_mid = Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.h_shared.max(1) * 4)?;
        let ex_m0 = Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.h_expert.max(1) * 4)?;
        let ex_m1 = Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.h_expert.max(1) * 4)?;
        let route_idx = Self::alloc_zero_rw(&api, ctx, &mut all_mems, 8)?;
        let route_prob = Self::alloc_zero_rw(&api, ctx, &mut all_mems, 8)?;
        let logits = Self::alloc_zero_rw(&api, ctx, &mut all_mems, cfg.vocab_size * 4)?;
        let top_tok = Self::alloc_zero_rw(&api, ctx, &mut all_mems, 4)?;

        unsafe { (api.finish)(queue); }

        Ok(Self {
            cart, device_name, vram_mib, api, ctx, queue, prog, all_mems,
            k_emb, k_rmsnorm, k_gemv_i8, k_gemv_128, k_gemv_4row, k_dense_up_4row, k_gemv_silu, k_head_4row, k_ffn_norm_router,
            k_moe_up, k_moe_dn, k_dn_ab, k_rg_conv, k_rg_rec, k_dn_conv, k_dn_heads,
            k_la_heads, k_la_meta, k_gqa_kv, k_gqa_heads, k_gqa_meta, k_argmax,
            emb_q, emb_s, norm_w, head_q, head_s, cos_tab, sin_tab, dummy_bias, layers,
            x, z, vg, vc, dt1, dt2, y_rg, qkv, k_buf, v_buf, k_conv, alpha, beta, gate, y_in,
            sh_mid, ex_m0, ex_m1, route_idx, route_prob, logits, top_tok,
        })
    }

    pub fn reset_state(&self) {
        let cfg = &self.cart.header.config;
        let inner = cfg.delta_heads * cfg.delta_head_dim;
        let ahd = cfg.d_model / cfg.attn_heads;
        let max_bytes = (cfg.attn_heads * 512 * ahd * 4)
            .max(cfg.delta_heads * cfg.delta_head_dim * cfg.delta_head_dim * 4)
            .max(cfg.rglru_m * 3 * 4);
        let zeros = vec![0u8; max_bytes];
        unsafe {
            for lw in &self.layers {
                match &lw.mixer {
                    GpuMixer::RgLru { h_state, c_state, .. } => {
                        let _ = (self.api.enqueue_write_buffer)(self.queue, *h_state, CL_FALSE, 0, cfg.rglru_m * 4, zeros.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut());
                        let _ = (self.api.enqueue_write_buffer)(self.queue, *c_state, CL_FALSE, 0, cfg.rglru_m * 3 * 4, zeros.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut());
                    }
                    GpuMixer::DeltaNet { s_state, c_state, .. } => {
                        let _ = (self.api.enqueue_write_buffer)(self.queue, *s_state, CL_FALSE, 0, cfg.delta_heads * cfg.delta_head_dim * cfg.delta_head_dim * 4, zeros.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut());
                        let _ = (self.api.enqueue_write_buffer)(self.queue, *c_state, CL_FALSE, 0, inner * 3 * 4, zeros.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut());
                    }
                    GpuMixer::LocalAttn { meta, .. }
                    | GpuMixer::GqaAttn { meta, .. } => {
                        let _ = (self.api.enqueue_write_buffer)(self.queue, *meta, CL_FALSE, 0, 8, zeros.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut());
                    }
                }
            }
            (self.api.finish)(self.queue);
        }
    }

    #[inline(always)]
    unsafe fn arg_mem(&self, k: ClKernel, idx: u32, m: ClMem) {
        let _ = (self.api.set_kernel_arg)(k, idx, std::mem::size_of::<ClMem>(), &m as *const _ as *const c_void);
    }

    #[inline(always)]
    unsafe fn arg_i32(&self, k: ClKernel, idx: u32, v: c_int) {
        let _ = (self.api.set_kernel_arg)(k, idx, 4, &v as *const _ as *const c_void);
    }

    #[inline(always)]
    unsafe fn run_1d(&self, k: ClKernel, global: usize, local: Option<usize>) {
        let lptr = match local {
            Some(ref l) => l as *const usize,
            None => std::ptr::null(),
        };
        let _ = (self.api.enqueue_ndrange_kernel)(self.queue, k, 1, std::ptr::null(), &global, lptr, 0, std::ptr::null(), std::ptr::null_mut());
    }

    #[inline(always)]
    unsafe fn run_rmsnorm(&self, x: ClMem, w: ClMem, out: ClMem, n: usize) {
        self.arg_mem(self.k_rmsnorm, 0, x);
        self.arg_mem(self.k_rmsnorm, 1, w);
        self.arg_mem(self.k_rmsnorm, 2, out);
        self.arg_i32(self.k_rmsnorm, 3, n as c_int);
        self.run_1d(self.k_rmsnorm, 128, Some(128));
    }

    #[inline(always)]
    unsafe fn run_gemv_i8(&self, q: ClMem, s: ClMem, bias: Option<ClMem>, add_res: bool, x: ClMem, y: ClMem, m: usize, k: usize) {
        let (bm, hb) = match bias { Some(b) => (b, 1), None => (self.dummy_bias, 0) };
        if k <= 1024 && (k & 3) == 0 && m >= 64 {
            let n_groups = (m + 3) / 4;
            self.arg_mem(self.k_gemv_4row, 0, q);
            self.arg_mem(self.k_gemv_4row, 1, s);
            self.arg_mem(self.k_gemv_4row, 2, bm);
            self.arg_i32(self.k_gemv_4row, 3, hb);
            self.arg_i32(self.k_gemv_4row, 4, if add_res { 1 } else { 0 });
            self.arg_mem(self.k_gemv_4row, 5, x);
            self.arg_mem(self.k_gemv_4row, 6, y);
            self.arg_i32(self.k_gemv_4row, 7, m as c_int);
            self.arg_i32(self.k_gemv_4row, 8, k as c_int);
            self.run_1d(self.k_gemv_4row, n_groups * 64, Some(64));
            return;
        }
        if k > 1024 && (k & 3) == 0 {
            self.arg_mem(self.k_gemv_128, 0, q);
            self.arg_mem(self.k_gemv_128, 1, s);
            self.arg_mem(self.k_gemv_128, 2, bm);
            self.arg_i32(self.k_gemv_128, 3, hb);
            self.arg_i32(self.k_gemv_128, 4, if add_res { 1 } else { 0 });
            self.arg_mem(self.k_gemv_128, 5, x);
            self.arg_mem(self.k_gemv_128, 6, y);
            self.arg_i32(self.k_gemv_128, 7, m as c_int);
            self.arg_i32(self.k_gemv_128, 8, k as c_int);
            self.run_1d(self.k_gemv_128, m * 128, Some(128));
            return;
        }
        self.arg_mem(self.k_gemv_i8, 0, q);
        self.arg_mem(self.k_gemv_i8, 1, s);
        self.arg_mem(self.k_gemv_i8, 2, bm);
        self.arg_i32(self.k_gemv_i8, 3, hb);
        self.arg_i32(self.k_gemv_i8, 4, if add_res { 1 } else { 0 });
        self.arg_mem(self.k_gemv_i8, 5, x);
        self.arg_mem(self.k_gemv_i8, 6, y);
        self.arg_i32(self.k_gemv_i8, 7, m as c_int);
        self.arg_i32(self.k_gemv_i8, 8, k as c_int);
        self.run_1d(self.k_gemv_i8, m * 32, Some(32));
    }

    /// Executes all 8 layers in VRAM with ~55 fused kernels (zero PCIe sync between layers).
    pub fn step_token_argmax(&self, tok_id: usize, compute_logits: bool) -> usize {
        let cfg = &self.cart.header.config;
        let d = cfg.d_model;
        let m_rg = cfg.rglru_m;
        let r_rg = cfg.rglru_r;
        let inner = cfg.delta_heads * cfg.delta_head_dim;
        let h_sh = cfg.h_shared;
        let h_ex = cfg.h_expert;
        let is_q4 = self.cart.header.quant_mode == 1;
        let up_q_stride = if is_q4 { 2 * h_ex * (d / 32) * 16 } else { 2 * h_ex * d };
        let up_s_stride = if is_q4 { 2 * h_ex * (d / 32) } else { 2 * h_ex };
        let dn_q_stride = if is_q4 { d * (h_ex / 32) * 16 } else { d * h_ex };
        let dn_s_stride = if is_q4 { d * (h_ex / 32) } else { d };

        unsafe {
            self.arg_mem(self.k_emb, 0, self.emb_q);
            self.arg_mem(self.k_emb, 1, self.emb_s);
            self.arg_mem(self.k_emb, 2, self.x);
            self.arg_i32(self.k_emb, 3, tok_id as c_int);
            self.arg_i32(self.k_emb, 4, d as c_int);
            self.run_1d(self.k_emb, d, None);

            for lw in &self.layers {
                self.run_rmsnorm(self.x, lw.m_norm, self.z, d);

                match &lw.mixer {
                    GpuMixer::RgLru {
                        in_q, in_s, conv_w, conv_b, dt1_q, dt1_s, dt1_b,
                        dt2_q, dt2_s, dt2_b, log_rate, out_q, out_s, h_state, c_state,
                    } => {
                        self.run_gemv_i8(*in_q, *in_s, None, false, self.z, self.vg, 2 * m_rg, d);
                        self.arg_mem(self.k_rg_conv, 0, self.vg);
                        self.arg_mem(self.k_rg_conv, 1, *conv_w);
                        self.arg_mem(self.k_rg_conv, 2, *conv_b);
                        self.arg_mem(self.k_rg_conv, 3, *c_state);
                        self.arg_mem(self.k_rg_conv, 4, self.vc);
                        self.arg_i32(self.k_rg_conv, 5, m_rg as c_int);
                        self.run_1d(self.k_rg_conv, m_rg, None);

                        // Fused dt1 + SiLU
                        self.arg_mem(self.k_gemv_silu, 0, *dt1_q);
                        self.arg_mem(self.k_gemv_silu, 1, *dt1_s);
                        self.arg_mem(self.k_gemv_silu, 2, *dt1_b);
                        self.arg_mem(self.k_gemv_silu, 3, self.vc);
                        self.arg_mem(self.k_gemv_silu, 4, self.dt1);
                        self.arg_i32(self.k_gemv_silu, 5, r_rg as c_int);
                        self.arg_i32(self.k_gemv_silu, 6, m_rg as c_int);
                        self.run_1d(self.k_gemv_silu, r_rg * 32, Some(32));

                        self.run_gemv_i8(*dt2_q, *dt2_s, Some(*dt2_b), false, self.dt1, self.dt2, m_rg, r_rg);
                        self.arg_mem(self.k_rg_rec, 0, self.vg);
                        self.arg_mem(self.k_rg_rec, 1, self.vc);
                        self.arg_mem(self.k_rg_rec, 2, self.dt2);
                        self.arg_mem(self.k_rg_rec, 3, *log_rate);
                        self.arg_mem(self.k_rg_rec, 4, *h_state);
                        self.arg_mem(self.k_rg_rec, 5, self.y_rg);
                        self.arg_i32(self.k_rg_rec, 6, m_rg as c_int);
                        self.run_1d(self.k_rg_rec, m_rg, None);

                        // Fused out_proj + residual add into x
                        self.run_gemv_i8(*out_q, *out_s, None, true, self.y_rg, self.x, d, m_rg);
                    }
                    GpuMixer::DeltaNet {
                        qkv_q, qkv_s, conv_w, conv_b, alpha_w, alpha_b, beta_w, beta_b,
                        gate_q, gate_s, out_norm_w, out_q, out_s, s_state, c_state,
                    } => {
                        self.run_gemv_i8(*qkv_q, *qkv_s, None, false, self.z, self.qkv, 3 * inner, d);
                        self.arg_mem(self.k_dn_conv, 0, self.qkv);
                        self.arg_mem(self.k_dn_conv, 1, *conv_w);
                        self.arg_mem(self.k_dn_conv, 2, *conv_b);
                        self.arg_mem(self.k_dn_conv, 3, *c_state);
                        self.arg_mem(self.k_dn_conv, 4, self.k_conv);
                        self.arg_i32(self.k_dn_conv, 5, inner as c_int);
                        self.run_1d(self.k_dn_conv, inner, None);

                        // Fused alpha + beta
                        self.arg_mem(self.k_dn_ab, 0, *alpha_w);
                        self.arg_mem(self.k_dn_ab, 1, *alpha_b);
                        self.arg_mem(self.k_dn_ab, 2, *beta_w);
                        self.arg_mem(self.k_dn_ab, 3, *beta_b);
                        self.arg_mem(self.k_dn_ab, 4, self.z);
                        self.arg_mem(self.k_dn_ab, 5, self.alpha);
                        self.arg_mem(self.k_dn_ab, 6, self.beta);
                        self.arg_i32(self.k_dn_ab, 7, cfg.delta_heads as c_int);
                        self.arg_i32(self.k_dn_ab, 8, d as c_int);
                        self.run_1d(self.k_dn_ab, cfg.delta_heads, None);

                        self.run_gemv_i8(*gate_q, *gate_s, None, false, self.z, self.gate, inner, d);

                        self.arg_mem(self.k_dn_heads, 0, self.qkv);
                        self.arg_mem(self.k_dn_heads, 1, self.k_conv);
                        self.arg_mem(self.k_dn_heads, 2, self.alpha);
                        self.arg_mem(self.k_dn_heads, 3, self.beta);
                        self.arg_mem(self.k_dn_heads, 4, self.gate);
                        self.arg_mem(self.k_dn_heads, 5, *out_norm_w);
                        self.arg_mem(self.k_dn_heads, 6, *s_state);
                        self.arg_mem(self.k_dn_heads, 7, self.y_in);
                        self.arg_i32(self.k_dn_heads, 8, inner as c_int);
                        self.arg_i32(self.k_dn_heads, 9, cfg.delta_head_dim as c_int);
                        self.run_1d(self.k_dn_heads, cfg.delta_heads * 64, Some(64));

                        // Fused out_proj + residual add into x
                        self.run_gemv_i8(*out_q, *out_s, None, true, self.y_in, self.x, d, inner);
                    }
                    GpuMixer::LocalAttn {
                        qkv_q, qkv_s, qn_w, kn_w, out_q, out_s, k_cache, v_cache, meta, w_win,
                    } => {
                        let hd = d / cfg.attn_heads;
                        let is_rel = if cfg.pos_mode == 0 { 1 } else { 0 };
                        self.run_gemv_i8(*qkv_q, *qkv_s, None, false, self.z, self.qkv, 3 * d, d);
                        self.arg_mem(self.k_la_heads, 0, self.qkv);
                        self.arg_mem(self.k_la_heads, 1, *qn_w);
                        self.arg_mem(self.k_la_heads, 2, *kn_w);
                        self.arg_mem(self.k_la_heads, 3, self.cos_tab);
                        self.arg_mem(self.k_la_heads, 4, self.sin_tab);
                        self.arg_mem(self.k_la_heads, 5, *k_cache);
                        self.arg_mem(self.k_la_heads, 6, *v_cache);
                        self.arg_mem(self.k_la_heads, 7, *meta);
                        self.arg_mem(self.k_la_heads, 8, self.y_in);
                        self.arg_i32(self.k_la_heads, 9, d as c_int);
                        self.arg_i32(self.k_la_heads, 10, hd as c_int);
                        self.arg_i32(self.k_la_heads, 11, *w_win as c_int);
                        self.arg_i32(self.k_la_heads, 12, is_rel);
                        self.run_1d(self.k_la_heads, cfg.attn_heads * 64, Some(64));

                        self.arg_mem(self.k_la_meta, 0, *meta);
                        self.arg_i32(self.k_la_meta, 1, *w_win as c_int);
                        self.run_1d(self.k_la_meta, 1, None);

                        // Fused out_proj + residual add into x
                        self.run_gemv_i8(*out_q, *out_s, None, true, self.y_in, self.x, d, d);
                    }
                    GpuMixer::GqaAttn {
                        q_q, q_s, q_b, k_q, k_s, k_b, v_q, v_s, v_b, out_q, out_s,
                        k_cache, v_cache, meta, max_ctx,
                    } => {
                        let n_q = cfg.attn_heads;
                        let n_kv = cfg.delta_heads.max(1);
                        let hd = d / n_q;
                        let kv_dim = n_kv * hd;
                        self.run_gemv_i8(*q_q, *q_s, *q_b, false, self.z, self.qkv, d, d);
                        self.run_gemv_i8(*k_q, *k_s, *k_b, false, self.z, self.k_buf, kv_dim, d);
                        self.run_gemv_i8(*v_q, *v_s, *v_b, false, self.z, self.v_buf, kv_dim, d);

                        self.arg_mem(self.k_gqa_kv, 0, self.k_buf);
                        self.arg_mem(self.k_gqa_kv, 1, self.v_buf);
                        self.arg_mem(self.k_gqa_kv, 2, self.cos_tab);
                        self.arg_mem(self.k_gqa_kv, 3, self.sin_tab);
                        self.arg_mem(self.k_gqa_kv, 4, *k_cache);
                        self.arg_mem(self.k_gqa_kv, 5, *v_cache);
                        self.arg_mem(self.k_gqa_kv, 6, *meta);
                        self.arg_i32(self.k_gqa_kv, 7, n_kv as c_int);
                        self.arg_i32(self.k_gqa_kv, 8, hd as c_int);
                        self.arg_i32(self.k_gqa_kv, 9, *max_ctx as c_int);
                        self.run_1d(self.k_gqa_kv, kv_dim, None);

                        self.arg_mem(self.k_gqa_heads, 0, self.qkv);
                        self.arg_mem(self.k_gqa_heads, 1, self.cos_tab);
                        self.arg_mem(self.k_gqa_heads, 2, self.sin_tab);
                        self.arg_mem(self.k_gqa_heads, 3, *k_cache);
                        self.arg_mem(self.k_gqa_heads, 4, *v_cache);
                        self.arg_mem(self.k_gqa_heads, 5, *meta);
                        self.arg_mem(self.k_gqa_heads, 6, self.y_in);
                        self.arg_i32(self.k_gqa_heads, 7, n_q as c_int);
                        self.arg_i32(self.k_gqa_heads, 8, n_kv as c_int);
                        self.arg_i32(self.k_gqa_heads, 9, hd as c_int);
                        self.arg_i32(self.k_gqa_heads, 10, *max_ctx as c_int);
                        self.run_1d(self.k_gqa_heads, n_q * 64, Some(64));

                        self.arg_mem(self.k_gqa_meta, 0, *meta);
                        self.arg_i32(self.k_gqa_meta, 1, *max_ctx as c_int);
                        self.run_1d(self.k_gqa_meta, 1, None);

                        self.run_gemv_i8(*out_q, *out_s, None, true, self.y_in, self.x, d, d);
                    }
                }

                if cfg.num_experts == 0 {
                    self.run_rmsnorm(self.x, lw.f_norm, self.z, d);
                    if d <= 1024 && (d & 3) == 0 {
                        let n_groups = (h_sh + 3) / 4;
                        self.arg_mem(self.k_dense_up_4row, 0, lw.sh_up_q);
                        self.arg_mem(self.k_dense_up_4row, 1, lw.sh_up_s);
                        self.arg_mem(self.k_dense_up_4row, 2, self.z);
                        self.arg_mem(self.k_dense_up_4row, 3, self.sh_mid);
                        self.arg_i32(self.k_dense_up_4row, 4, h_sh as c_int);
                        self.arg_i32(self.k_dense_up_4row, 5, d as c_int);
                        self.run_1d(self.k_dense_up_4row, n_groups * 64, Some(64));
                    } else {
                        self.arg_mem(self.k_moe_up, 0, lw.sh_up_q);
                        self.arg_mem(self.k_moe_up, 1, lw.sh_up_s);
                        self.arg_mem(self.k_moe_up, 2, lw.w_up_q);
                        self.arg_mem(self.k_moe_up, 3, lw.w_up_s);
                        self.arg_mem(self.k_moe_up, 4, self.route_idx);
                        self.arg_i32(self.k_moe_up, 5, 0);
                        self.arg_i32(self.k_moe_up, 6, 0);
                        self.arg_mem(self.k_moe_up, 7, self.z);
                        self.arg_mem(self.k_moe_up, 8, self.sh_mid);
                        self.arg_mem(self.k_moe_up, 9, self.ex_m0);
                        self.arg_mem(self.k_moe_up, 10, self.ex_m1);
                        self.arg_i32(self.k_moe_up, 11, h_sh as c_int);
                        self.arg_i32(self.k_moe_up, 12, 0);
                        self.arg_i32(self.k_moe_up, 13, d as c_int);
                        self.run_1d(self.k_moe_up, h_sh * 32, Some(32));
                    }
                    self.run_gemv_i8(lw.sh_dn_q, lw.sh_dn_s, None, true, self.sh_mid, self.x, d, h_sh);
                    continue;
                }

                // Fused FFN: ONLY 3 KERNELS FOR ENTIRE MoE + SHARED SwiGLU BLOCK! (was 13 kernels!)
                // 1) FFN RMSNorm + Router + Top-2 Softmax
                self.arg_mem(self.k_ffn_norm_router, 0, self.x);
                self.arg_mem(self.k_ffn_norm_router, 1, lw.f_norm);
                self.arg_mem(self.k_ffn_norm_router, 2, lw.router_w);
                self.arg_mem(self.k_ffn_norm_router, 3, lw.exp_bias);
                self.arg_mem(self.k_ffn_norm_router, 4, self.z);
                self.arg_mem(self.k_ffn_norm_router, 5, self.route_idx);
                self.arg_mem(self.k_ffn_norm_router, 6, self.route_prob);
                self.arg_i32(self.k_ffn_norm_router, 7, d as c_int);
                self.arg_i32(self.k_ffn_norm_router, 8, cfg.num_experts as c_int);
                self.run_1d(self.k_ffn_norm_router, 128, Some(128));

                // 2) Shared + Expert 0 + Expert 1 Up-Proj + SwiGLU
                self.arg_mem(self.k_moe_up, 0, lw.sh_up_q);
                self.arg_mem(self.k_moe_up, 1, lw.sh_up_s);
                self.arg_mem(self.k_moe_up, 2, lw.w_up_q);
                self.arg_mem(self.k_moe_up, 3, lw.w_up_s);
                self.arg_mem(self.k_moe_up, 4, self.route_idx);
                self.arg_i32(self.k_moe_up, 5, up_q_stride as c_int);
                self.arg_i32(self.k_moe_up, 6, up_s_stride as c_int);
                self.arg_mem(self.k_moe_up, 7, self.z);
                self.arg_mem(self.k_moe_up, 8, self.sh_mid);
                self.arg_mem(self.k_moe_up, 9, self.ex_m0);
                self.arg_mem(self.k_moe_up, 10, self.ex_m1);
                self.arg_i32(self.k_moe_up, 11, h_sh as c_int);
                self.arg_i32(self.k_moe_up, 12, h_ex as c_int);
                self.arg_i32(self.k_moe_up, 13, d as c_int);
                self.run_1d(self.k_moe_up, (h_sh + 2 * h_ex) * 32, Some(32));

                // 3) Shared + Expert 0 + Expert 1 Down-Proj + Residual Combine into x
                self.arg_mem(self.k_moe_dn, 0, lw.sh_dn_q);
                self.arg_mem(self.k_moe_dn, 1, lw.sh_dn_s);
                self.arg_mem(self.k_moe_dn, 2, lw.w_dn_q);
                self.arg_mem(self.k_moe_dn, 3, lw.w_dn_s);
                self.arg_mem(self.k_moe_dn, 4, self.route_idx);
                self.arg_mem(self.k_moe_dn, 5, self.route_prob);
                self.arg_i32(self.k_moe_dn, 6, dn_q_stride as c_int);
                self.arg_i32(self.k_moe_dn, 7, dn_s_stride as c_int);
                self.arg_mem(self.k_moe_dn, 8, self.sh_mid);
                self.arg_mem(self.k_moe_dn, 9, self.ex_m0);
                self.arg_mem(self.k_moe_dn, 10, self.ex_m1);
                self.arg_mem(self.k_moe_dn, 11, self.x);
                self.arg_i32(self.k_moe_dn, 12, d as c_int);
                self.arg_i32(self.k_moe_dn, 13, h_sh as c_int);
                self.arg_i32(self.k_moe_dn, 14, h_ex as c_int);
                self.run_1d(self.k_moe_dn, d * 32, Some(32));
            }

            if !compute_logits {
                return 0;
            }

            self.run_rmsnorm(self.x, self.norm_w, self.z, d);
            // 4-row-per-workgroup cached LM Head (4x less global reads of z)
            if d <= 1024 {
                let n_groups = (cfg.vocab_size + 3) / 4;
                self.arg_mem(self.k_head_4row, 0, self.head_q);
                self.arg_mem(self.k_head_4row, 1, self.head_s);
                self.arg_mem(self.k_head_4row, 2, self.z);
                self.arg_mem(self.k_head_4row, 3, self.logits);
                self.arg_i32(self.k_head_4row, 4, cfg.vocab_size as c_int);
                self.arg_i32(self.k_head_4row, 5, d as c_int);
                self.run_1d(self.k_head_4row, n_groups * 64, Some(64));
            } else {
                self.run_gemv_i8(self.head_q, self.head_s, None, false, self.z, self.logits, cfg.vocab_size, d);
            }

            self.arg_mem(self.k_argmax, 0, self.logits);
            self.arg_mem(self.k_argmax, 1, self.top_tok);
            self.arg_i32(self.k_argmax, 2, cfg.vocab_size as c_int);
            self.run_1d(self.k_argmax, 256, Some(256));

            let mut out: c_int = 0;
            let _ = (self.api.enqueue_read_buffer)(
                self.queue,
                self.top_tok,
                CL_TRUE,
                0,
                4,
                &mut out as *mut c_int as *mut c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            out.max(0) as usize
        }
    }

    pub fn sync(&self) {
        unsafe { (self.api.finish)(self.queue); }
    }
}

#[cfg(any(windows, unix))]
impl<'a> Drop for GpuResidentEngine<'a> {
    fn drop(&mut self) {
        unsafe {
            for &m in &self.all_mems {
                (self.api.release_mem_object)(m);
            }
            for &k in &[
                self.k_emb, self.k_rmsnorm, self.k_gemv_i8, self.k_gemv_128, self.k_gemv_4row, self.k_dense_up_4row,
                self.k_gemv_silu, self.k_head_4row,
                self.k_ffn_norm_router, self.k_moe_up, self.k_moe_dn, self.k_dn_ab,
                self.k_rg_conv, self.k_rg_rec, self.k_dn_conv, self.k_dn_heads,
                self.k_la_heads, self.k_la_meta, self.k_gqa_kv, self.k_gqa_heads, self.k_gqa_meta,
                self.k_argmax,
            ] {
                (self.api.release_kernel)(k);
            }
            (self.api.release_program)(self.prog);
            (self.api.release_command_queue)(self.queue);
            (self.api.release_context)(self.ctx);
        }
    }
}
