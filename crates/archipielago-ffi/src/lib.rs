use archipielago_core::{ArchipielagoEngine, EngineState, SamplerConfig, Scratch};
use archipielago_format::DwcCartridge;
use archipielago_hal::{ComputeBackend, CpuSimdBackend};
use archipielago_tok::{BpeTokenizer, BOS_ID, EOS_ID};
use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int};

pub type ArchTokenCb = extern "C" fn(*const c_char, *mut c_void) -> c_int;

pub struct ArchHandle {
    cart: Box<DwcCartridge>,
    tok: BpeTokenizer,
    backend: CpuSimdBackend,
    backend_cstr: CString,
}

fn run_generate(
    h: &ArchHandle,
    prompt_ids: &[usize],
    max_new: usize,
) -> Result<String, String> {
    // Reuses h.backend persistent SpinPool with zero thread spawn overhead!
    let engine = ArchipielagoEngine::new(&h.cart, &h.backend)?;
    let cfg = &h.cart.header.config;
    let mut state = EngineState::new(cfg);
    let mut sc = Scratch::new(cfg);
    let (out_ids, _) = engine.generate_stream(
        prompt_ids,
        &mut state,
        &mut sc,
        max_new,
        EOS_ID,
        SamplerConfig::default(),
        |_| true,
    )?;
    Ok(h.tok.decode(&out_ids))
}

fn write_out(s: &str, out_buf: *mut c_char, out_cap: c_int) -> c_int {
    if out_buf.is_null() || out_cap <= 0 {
        return -1;
    }
    let bytes = s.as_bytes();
    let n = bytes.len().min((out_cap as usize) - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, n);
        *out_buf.add(n) = 0;
    }
    n as c_int
}

#[no_mangle]
pub extern "C" fn arch_open(path: *const c_char, threads: c_int) -> *mut ArchHandle {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    let cart = match DwcCartridge::open(path_str) {
        Ok(c) => Box::new(c),
        Err(_) => return std::ptr::null_mut(),
    };
    let tok_bytes = match cart.tokenizer_bytes() {
        Ok(b) => b,
        Err(_) => return std::ptr::null_mut(),
    };
    let tok = match BpeTokenizer::from_tok1_bytes(tok_bytes) {
        Ok(t) => t,
        Err(_) => return std::ptr::null_mut(),
    };
    let backend = CpuSimdBackend::new(threads.max(1) as usize);
    let backend_cstr = CString::new(backend.name()).unwrap_or_else(|_| CString::new("CPU").unwrap());
    Box::into_raw(Box::new(ArchHandle {
        cart,
        tok,
        backend,
        backend_cstr,
    }))
}

#[no_mangle]
pub extern "C" fn arch_backend_name(handle: *const ArchHandle) -> *const c_char {
    if handle.is_null() {
        return std::ptr::null();
    }
    unsafe { (*handle).backend_cstr.as_ptr() }
}

#[no_mangle]
pub extern "C" fn arch_is_mmap(handle: *const ArchHandle) -> c_int {
    if handle.is_null() {
        return 0;
    }
    if unsafe { (*handle).cart.is_mmap() } { 1 } else { 0 }
}

#[no_mangle]
pub extern "C" fn arch_complete(
    handle: *const ArchHandle,
    prompt: *const c_char,
    max_tokens: c_int,
    out_buf: *mut c_char,
    out_cap: c_int,
) -> c_int {
    if handle.is_null() || prompt.is_null() {
        return -1;
    }
    let h = unsafe { &*handle };
    let p_str = match unsafe { CStr::from_ptr(prompt) }.to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let mut ids = vec![BOS_ID];
    ids.extend(h.tok.encode(p_str));
    match run_generate(h, &ids, max_tokens.max(1) as usize) {
        Ok(txt) => write_out(&txt, out_buf, out_cap),
        Err(_) => -3,
    }
}

#[no_mangle]
pub extern "C" fn arch_complete_stream(
    handle: *const ArchHandle,
    prompt: *const c_char,
    max_tokens: c_int,
    temperature: f32,
    rep_penalty: f32,
    cb: Option<ArchTokenCb>,
    user_data: *mut c_void,
) -> c_int {
    if handle.is_null() || prompt.is_null() {
        return -1;
    }
    let cb_fn = match cb {
        Some(f) => f,
        None => return -1,
    };
    let h = unsafe { &*handle };
    let p_str = match unsafe { CStr::from_ptr(prompt) }.to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let engine = match ArchipielagoEngine::new(&h.cart, &h.backend) {
        Ok(e) => e,
        Err(_) => return -3,
    };
    let cfg = &h.cart.header.config;
    let mut state = EngineState::new(cfg);
    let mut sc = Scratch::new(cfg);
    let mut ids = vec![BOS_ID];
    ids.extend(h.tok.encode(p_str));

    let scfg = SamplerConfig {
        temperature: temperature.max(0.0),
        rep_penalty: if rep_penalty > 1.0 { rep_penalty } else { 1.0 },
        ..Default::default()
    };

    let res = engine.generate_stream(
        &ids,
        &mut state,
        &mut sc,
        max_tokens.max(1) as usize,
        EOS_ID,
        scfg,
        |tid| {
            let piece = h.tok.decode(&[tid]);
            if let Ok(cs) = CString::new(piece) {
                cb_fn(cs.as_ptr(), user_data) != 0
            } else {
                true
            }
        },
    );
    match res {
        Ok((out_ids, _)) => out_ids.len() as c_int,
        Err(_) => -3,
    }
}

#[no_mangle]
pub extern "C" fn arch_fim(
    handle: *const ArchHandle,
    prefix: *const c_char,
    suffix: *const c_char,
    max_tokens: c_int,
    out_buf: *mut c_char,
    out_cap: c_int,
) -> c_int {
    if handle.is_null() || prefix.is_null() || suffix.is_null() {
        return -1;
    }
    let h = unsafe { &*handle };
    let pre = match unsafe { CStr::from_ptr(prefix) }.to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let suf = match unsafe { CStr::from_ptr(suffix) }.to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let fim_pre = h.tok.special_id("<fim_prefix>").unwrap_or(18);
    let fim_suf = h.tok.special_id("<fim_suffix>").unwrap_or(19);
    let fim_mid = h.tok.special_id("<fim_middle>").unwrap_or(20);
    let mut ids = vec![BOS_ID, fim_pre];
    ids.extend(h.tok.encode(pre));
    ids.push(fim_suf);
    ids.extend(h.tok.encode(suf));
    ids.push(fim_mid);
    match run_generate(h, &ids, max_tokens.max(1) as usize) {
        Ok(txt) => write_out(&txt, out_buf, out_cap),
        Err(_) => -3,
    }
}

#[no_mangle]
pub extern "C" fn arch_close(handle: *mut ArchHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}
