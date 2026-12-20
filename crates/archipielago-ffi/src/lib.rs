//! C ABI over the CPU engine. Return codes: >= 0 success (bytes written or tokens generated),
//! -1 null argument / missing callback / no output buffer, -2 invalid UTF-8, -3 engine error.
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

/// Borrows a C string as UTF-8 (`None` if null or invalid).
fn c_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p) }.to_str().ok()
}

/// Runs prefill + decode on a fresh session, reusing the handle's persistent worker pool.
fn generate(h: &ArchHandle, prompt_ids: &[usize], max_tokens: c_int, scfg: SamplerConfig, on_token: impl FnMut(usize) -> bool) -> Result<Vec<usize>, String> {
    let engine = ArchipielagoEngine::new(&h.cart, &h.backend)?;
    let cfg = &h.cart.header.config;
    let (mut state, mut sc) = (EngineState::new(cfg), Scratch::new(cfg));
    Ok(engine.generate_stream(prompt_ids, &mut state, &mut sc, max_tokens.max(1) as usize, EOS_ID, scfg, on_token)?.0)
}

/// Greedy generation decoded into `out_buf` (NUL-terminated, truncated to `out_cap - 1` bytes).
fn complete_into(h: &ArchHandle, ids: &[usize], max_tokens: c_int, out_buf: *mut c_char, out_cap: c_int) -> c_int {
    let txt = match generate(h, ids, max_tokens, SamplerConfig::default(), |_| true) {
        Ok(out_ids) => h.tok.decode(&out_ids),
        Err(_) => return -3,
    };
    if out_buf.is_null() || out_cap <= 0 {
        return -1;
    }
    let n = txt.len().min((out_cap as usize) - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(txt.as_ptr(), out_buf as *mut u8, n);
        *out_buf.add(n) = 0;
    }
    n as c_int
}

fn prompt_ids(h: &ArchHandle, prompt: &str) -> Vec<usize> {
    let mut ids = vec![BOS_ID];
    ids.extend(h.tok.encode(prompt));
    ids
}

#[no_mangle]
pub extern "C" fn arch_open(path: *const c_char, threads: c_int) -> *mut ArchHandle {
    let open = || -> Option<ArchHandle> {
        let cart = Box::new(DwcCartridge::open(c_str(path)?).ok()?);
        let tok = BpeTokenizer::from_tok1_bytes(cart.tokenizer_bytes().ok()?).ok()?;
        let backend = CpuSimdBackend::new(threads.max(1) as usize);
        let backend_cstr = CString::new(backend.name()).unwrap_or_else(|_| CString::new("CPU").unwrap());
        Some(ArchHandle { cart, tok, backend, backend_cstr })
    };
    open().map_or(std::ptr::null_mut(), |h| Box::into_raw(Box::new(h)))
}

#[no_mangle]
pub extern "C" fn arch_backend_name(handle: *const ArchHandle) -> *const c_char {
    unsafe { handle.as_ref() }.map_or(std::ptr::null(), |h| h.backend_cstr.as_ptr())
}

#[no_mangle]
pub extern "C" fn arch_is_mmap(handle: *const ArchHandle) -> c_int {
    unsafe { handle.as_ref() }.map_or(0, |h| h.cart.is_mmap() as c_int)
}

#[no_mangle]
pub extern "C" fn arch_complete(handle: *const ArchHandle, prompt: *const c_char, max_tokens: c_int, out_buf: *mut c_char, out_cap: c_int) -> c_int {
    let Some(h) = (unsafe { handle.as_ref() }).filter(|_| !prompt.is_null()) else { return -1 };
    let Some(p) = c_str(prompt) else { return -2 };
    complete_into(h, &prompt_ids(h, p), max_tokens, out_buf, out_cap)
}

#[no_mangle]
pub extern "C" fn arch_complete_stream(handle: *const ArchHandle, prompt: *const c_char, max_tokens: c_int, temperature: f32, rep_penalty: f32, cb: Option<ArchTokenCb>, user_data: *mut c_void) -> c_int {
    let (Some(h), Some(cb)) = ((unsafe { handle.as_ref() }).filter(|_| !prompt.is_null()), cb) else { return -1 };
    let Some(p) = c_str(prompt) else { return -2 };
    let scfg = SamplerConfig { temperature: temperature.max(0.0), rep_penalty: if rep_penalty > 1.0 { rep_penalty } else { 1.0 }, ..Default::default() };
    let on_token = |tid| match CString::new(h.tok.decode(&[tid])) {
        Ok(cs) => cb(cs.as_ptr(), user_data) != 0,
        Err(_) => true,
    };
    match generate(h, &prompt_ids(h, p), max_tokens, scfg, on_token) {
        Ok(out_ids) => out_ids.len() as c_int,
        Err(_) => -3,
    }
}

#[no_mangle]
pub extern "C" fn arch_fim(handle: *const ArchHandle, prefix: *const c_char, suffix: *const c_char, max_tokens: c_int, out_buf: *mut c_char, out_cap: c_int) -> c_int {
    let Some(h) = (unsafe { handle.as_ref() }).filter(|_| !prefix.is_null() && !suffix.is_null()) else { return -1 };
    let (Some(pre), Some(suf)) = (c_str(prefix), c_str(suffix)) else { return -2 };
    let special = |name: &str, fallback: usize| h.tok.special_id(name).unwrap_or(fallback);
    let mut ids = vec![BOS_ID, special("<fim_prefix>", 18)];
    ids.extend(h.tok.encode(pre));
    ids.push(special("<fim_suffix>", 19));
    ids.extend(h.tok.encode(suf));
    ids.push(special("<fim_middle>", 20));
    complete_into(h, &ids, max_tokens, out_buf, out_cap)
}

#[no_mangle]
pub extern "C" fn arch_close(handle: *mut ArchHandle) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle)) };
    }
}
