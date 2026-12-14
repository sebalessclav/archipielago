use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const DWC_MAGIC: &[u8; 4] = b"DWC1";

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub attn_heads: usize,
    pub delta_heads: usize,
    pub delta_head_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub h_shared: usize,
    pub h_expert: usize,
    pub pos_mode: u32, // 0=rel_rope, 1=nope
    pub rglru_m: usize,
    pub rglru_r: usize,
    pub layer_types: Vec<u8>, // 0=rglru, 1=deltanet, 2=localattn
    pub local_windows: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct DwcHeader {
    pub abi: String,
    pub quant_mode: u32, // 0=int8, 1=q4_0
    pub step: u64,
    pub config: ModelConfig,
    pub tensors: HashMap<String, (usize, usize)>,
    pub tokenizer_offset: usize,
    pub tokenizer_len: usize,
}

// ==================== ZERO-COPY OS MMAP (PURE STD, ZERO CRATES) ====================
#[cfg(windows)]
mod os_mmap {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    type HANDLE = *mut c_void;
    const INVALID_HANDLE_VALUE: HANDLE = (-1isize) as HANDLE;
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *const c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: HANDLE,
        ) -> HANDLE;
        fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *mut i64) -> i32;
        fn CreateFileMappingW(
            hFile: HANDLE,
            lpFileMappingAttributes: *const c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> HANDLE;
        fn MapViewOfFile(
            hFileMappingObject: HANDLE,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *const u8;
        fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        fn CloseHandle(hObject: HANDLE) -> i32;
    }

    pub struct MmapView {
        ptr: *const u8,
        len: usize,
        map_handle: HANDLE,
        file_handle: HANDLE,
    }

    unsafe impl Send for MmapView {}
    unsafe impl Sync for MmapView {}

    impl MmapView {
        pub fn open(path: &Path) -> Result<Self, String> {
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            wide.push(0);
            unsafe {
                let fh = CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL,
                    std::ptr::null_mut(),
                );
                if fh == INVALID_HANDLE_VALUE || fh.is_null() {
                    return Err("CreateFileW failed".into());
                }
                let mut fsize: i64 = 0;
                if GetFileSizeEx(fh, &mut fsize) == 0 || fsize <= 0 {
                    CloseHandle(fh);
                    return Err("GetFileSizeEx failed or empty file".into());
                }
                let mh = CreateFileMappingW(
                    fh,
                    std::ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                );
                if mh.is_null() {
                    CloseHandle(fh);
                    return Err("CreateFileMappingW failed".into());
                }
                let ptr = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, fsize as usize);
                if ptr.is_null() {
                    CloseHandle(mh);
                    CloseHandle(fh);
                    return Err("MapViewOfFile failed".into());
                }
                Ok(Self {
                    ptr,
                    len: fsize as usize,
                    map_handle: mh,
                    file_handle: fh,
                })
            }
        }

        #[inline(always)]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl Drop for MmapView {
        fn drop(&mut self) {
            unsafe {
                if !self.ptr.is_null() {
                    UnmapViewOfFile(self.ptr as *const c_void);
                }
                if !self.map_handle.is_null() {
                    CloseHandle(self.map_handle);
                }
                if !self.file_handle.is_null() && self.file_handle != INVALID_HANDLE_VALUE {
                    CloseHandle(self.file_handle);
                }
            }
        }
    }
}

#[cfg(unix)]
mod os_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::unix::io::AsRawFd;
    use std::path::Path;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
    }

    pub struct MmapView {
        ptr: *const u8,
        len: usize,
        _file: File,
    }

    unsafe impl Send for MmapView {}
    unsafe impl Sync for MmapView {}

    impl MmapView {
        pub fn open(path: &Path) -> Result<Self, String> {
            let file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
            let len = file
                .metadata()
                .map_err(|e| format!("metadata failed: {e}"))?
                .len() as usize;
            if len == 0 {
                return Err("empty file".into());
            }
            unsafe {
                let p = mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                );
                if p == (!0usize as *mut c_void) || p.is_null() {
                    return Err("mmap failed".into());
                }
                Ok(Self {
                    ptr: p as *const u8,
                    len,
                    _file: file,
                })
            }
        }

        #[inline(always)]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl Drop for MmapView {
        fn drop(&mut self) {
            unsafe {
                if !self.ptr.is_null() {
                    munmap(self.ptr as *mut c_void, self.len);
                }
            }
        }
    }
}

enum CartridgeBacking {
    #[cfg(any(windows, unix))]
    Mmap(os_mmap::MmapView),
    Owned(Vec<u64>, usize),
}

impl CartridgeBacking {
    #[inline(always)]
    fn as_bytes(&self) -> &[u8] {
        match self {
            #[cfg(any(windows, unix))]
            CartridgeBacking::Mmap(m) => m.as_slice(),
            CartridgeBacking::Owned(buf, len) => unsafe {
                std::slice::from_raw_parts(buf.as_ptr() as *const u8, *len)
            },
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.as_bytes().len()
    }

    fn is_mmap(&self) -> bool {
        #[cfg(any(windows, unix))]
        {
            matches!(self, CartridgeBacking::Mmap(_))
        }
        #[cfg(not(any(windows, unix)))]
        {
            false
        }
    }
}

pub struct DwcCartridge {
    backing: CartridgeBacking,
    pub header: DwcHeader,
    pub data_start: usize,
}

fn read_u16(b: &[u8], pos: &mut usize) -> Result<u16, String> {
    if *pos + 2 > b.len() {
        return Err("EOF u16".into());
    }
    let v = u16::from_le_bytes([b[*pos], b[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_u32(b: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > b.len() {
        return Err("EOF u32".into());
    }
    let v = u32::from_le_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn read_u64(b: &[u8], pos: &mut usize) -> Result<u64, String> {
    if *pos + 8 > b.len() {
        return Err("EOF u64".into());
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&b[*pos..*pos + 8]);
    *pos += 8;
    Ok(u64::from_le_bytes(arr))
}

impl DwcCartridge {
    /// Opens a DWC1 v2 cartridge using zero-copy OS mmap when available, falling back to aligned heap read.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let backing = {
            #[cfg(any(windows, unix))]
            {
                match os_mmap::MmapView::open(p) {
                    Ok(mv) => CartridgeBacking::Mmap(mv),
                    Err(_) => Self::read_owned(p)?,
                }
            }
            #[cfg(not(any(windows, unix)))]
            {
                Self::read_owned(p)?
            }
        };
        Self::from_backing(backing)
    }

    fn read_owned(path: &Path) -> Result<CartridgeBacking, String> {
        let raw = fs::read(path).map_err(|e| format!("read failed: {e}"))?;
        let file_len = raw.len();
        let n_u64 = (file_len + 7) / 8;
        let mut buf_u64 = vec![0u64; n_u64];
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), buf_u64.as_mut_ptr() as *mut u8, file_len);
        }
        Ok(CartridgeBacking::Owned(buf_u64, file_len))
    }

    fn from_backing(backing: CartridgeBacking) -> Result<Self, String> {
        let (header, data_start) = {
            let b = backing.as_bytes();
            if b.len() < 16 || &b[0..4] != DWC_MAGIC {
                return Err("Invalid DWC1 magic".into());
            }
            let mut pos = 4usize;
            let ver = read_u32(b, &mut pos)?;
            if ver != 2 {
                return Err(format!("Expected DWC1 v2 binary header, got v{ver}"));
            }
            let quant_mode = read_u32(b, &mut pos)?;
            let step = read_u64(b, &mut pos)?;
            let abi_len = read_u16(b, &mut pos)? as usize;
            let abi = String::from_utf8_lossy(&b[pos..pos + abi_len]).to_string();
            pos += abi_len;

            let vocab_size = read_u32(b, &mut pos)? as usize;
            let d_model = read_u32(b, &mut pos)? as usize;
            let n_layers = read_u32(b, &mut pos)? as usize;
            let attn_heads = read_u32(b, &mut pos)? as usize;
            let delta_heads = read_u32(b, &mut pos)? as usize;
            let delta_head_dim = read_u32(b, &mut pos)? as usize;
            let num_experts = read_u32(b, &mut pos)? as usize;
            let top_k = read_u32(b, &mut pos)? as usize;
            let h_shared = read_u32(b, &mut pos)? as usize;
            let h_expert = read_u32(b, &mut pos)? as usize;
            let pos_mode = read_u32(b, &mut pos)?;
            let rglru_m = read_u32(b, &mut pos)? as usize;
            let rglru_r = read_u32(b, &mut pos)? as usize;

            let layer_types = b[pos..pos + n_layers].to_vec();
            pos += n_layers;
            let mut local_windows = Vec::with_capacity(n_layers);
            for _ in 0..n_layers {
                local_windows.push(read_u32(b, &mut pos)? as usize);
            }

            let num_tensors = read_u32(b, &mut pos)? as usize;
            let mut tensors = HashMap::with_capacity(num_tensors);
            for _ in 0..num_tensors {
                let nlen = read_u16(b, &mut pos)? as usize;
                let name = String::from_utf8_lossy(&b[pos..pos + nlen]).to_string();
                pos += nlen;
                let off = read_u64(b, &mut pos)? as usize;
                let len = read_u64(b, &mut pos)? as usize;
                tensors.insert(name, (off, len));
            }

            let tokenizer_offset = read_u64(b, &mut pos)? as usize;
            let tokenizer_len = read_u64(b, &mut pos)? as usize;
            let data_start = (pos + 63) & !63;

            let header = DwcHeader {
                abi,
                quant_mode,
                step,
                config: ModelConfig {
                    vocab_size,
                    d_model,
                    n_layers,
                    attn_heads,
                    delta_heads,
                    delta_head_dim,
                    num_experts,
                    top_k,
                    h_shared,
                    h_expert,
                    pos_mode,
                    rglru_m,
                    rglru_r,
                    layer_types,
                    local_windows,
                },
                tensors,
                tokenizer_offset,
                tokenizer_len,
            };
            (header, data_start)
        };

        Ok(Self {
            backing,
            header,
            data_start,
        })
    }

    #[inline(always)]
    fn as_bytes(&self) -> &[u8] {
        self.backing.as_bytes()
    }

    pub fn is_mmap(&self) -> bool {
        self.backing.is_mmap()
    }

    pub fn file_size(&self) -> usize {
        self.backing.len()
    }

    pub fn quant_name(&self) -> &'static str {
        if self.header.quant_mode == 0 {
            "int8"
        } else {
            "q4_0"
        }
    }

    pub fn tensor_u8(&self, name: &str) -> Result<&[u8], String> {
        let &(off, len) = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor: {name}"))?;
        let start = self.data_start + off;
        let end = start + len;
        let b = self.as_bytes();
        if end > b.len() {
            return Err(format!("tensor out of bounds: {name}"));
        }
        Ok(&b[start..end])
    }

    pub fn tensor_f32(&self, name: &str) -> Result<&[f32], String> {
        let b = self.tensor_u8(name)?;
        if b.len() % 4 != 0 || (b.as_ptr() as usize) % 4 != 0 {
            return Err(format!("misaligned f32 tensor: {name}"));
        }
        Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) })
    }

    pub fn tokenizer_bytes(&self) -> Result<&[u8], String> {
        if self.header.tokenizer_len == 0 {
            return Err("No embedded tokenizer in DWC cartridge".into());
        }
        let start = self.data_start + self.header.tokenizer_offset;
        let end = start + self.header.tokenizer_len;
        let b = self.as_bytes();
        if end > b.len() {
            return Err("Tokenizer slice out of bounds".into());
        }
        Ok(&b[start..end])
    }

    /// Writes a new standalone DWC1 v2 cartridge, copying all untouched tensors and the
    /// embedded TOK1 tokenizer while replacing any tensor present in `overrides`.
    /// All tensor blobs and the header remain 64-byte aligned for zero-copy OS mmap.
    pub fn write_with_overrides<P: AsRef<Path>>(
        &self,
        out_path: P,
        new_step: u64,
        new_abi: Option<&str>,
        overrides: &HashMap<String, Vec<u8>>,
    ) -> Result<(), String> {
        let mut names: Vec<String> = self.header.tensors.keys().cloned().collect();
        names.sort();

        let mut blobs: Vec<u8> = Vec::with_capacity(self.file_size());
        let mut meta: Vec<(String, u64, u64)> = Vec::with_capacity(names.len());

        for name in &names {
            let pad = (64 - (blobs.len() % 64)) % 64;
            if pad > 0 {
                blobs.resize(blobs.len() + pad, 0u8);
            }
            let off = blobs.len() as u64;
            let data: &[u8] = if let Some(ov) = overrides.get(name) {
                ov.as_slice()
            } else {
                self.tensor_u8(name)?
            };
            blobs.extend_from_slice(data);
            meta.push((name.clone(), off, data.len() as u64));
        }

        let (tok_off, tok_len) = if self.header.tokenizer_len > 0 {
            let pad = (64 - (blobs.len() % 64)) % 64;
            if pad > 0 {
                blobs.resize(blobs.len() + pad, 0u8);
            }
            let off = blobs.len() as u64;
            let tb = self.tokenizer_bytes()?;
            blobs.extend_from_slice(tb);
            (off, tb.len() as u64)
        } else {
            (0u64, 0u64)
        };

        let cfg = &self.header.config;
        let abi_str = new_abi.unwrap_or(&self.header.abi);
        let abi_b = abi_str.as_bytes();

        let mut hdr: Vec<u8> = Vec::with_capacity(4096);
        hdr.extend_from_slice(DWC_MAGIC);
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&self.header.quant_mode.to_le_bytes());
        hdr.extend_from_slice(&new_step.to_le_bytes());
        hdr.extend_from_slice(&(abi_b.len() as u16).to_le_bytes());
        hdr.extend_from_slice(abi_b);

        for &v in &[
            cfg.vocab_size as u32,
            cfg.d_model as u32,
            cfg.n_layers as u32,
            cfg.attn_heads as u32,
            cfg.delta_heads as u32,
            cfg.delta_head_dim as u32,
            cfg.num_experts as u32,
            cfg.top_k as u32,
            cfg.h_shared as u32,
            cfg.h_expert as u32,
            cfg.pos_mode,
            cfg.rglru_m as u32,
            cfg.rglru_r as u32,
        ] {
            hdr.extend_from_slice(&v.to_le_bytes());
        }
        hdr.extend_from_slice(&cfg.layer_types);
        for &w in &cfg.local_windows {
            hdr.extend_from_slice(&(w as u32).to_le_bytes());
        }

        hdr.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        for (name, off, len) in &meta {
            let nb = name.as_bytes();
            hdr.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            hdr.extend_from_slice(nb);
            hdr.extend_from_slice(&off.to_le_bytes());
            hdr.extend_from_slice(&len.to_le_bytes());
        }
        hdr.extend_from_slice(&tok_off.to_le_bytes());
        hdr.extend_from_slice(&tok_len.to_le_bytes());

        let hdr_pad = (64 - (hdr.len() % 64)) % 64;
        if hdr_pad > 0 {
            hdr.resize(hdr.len() + hdr_pad, 0u8);
        }

        let p = out_path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
            }
        }
        let mut file = fs::File::create(p).map_err(|e| format!("create failed: {e}"))?;
        use std::io::Write;
        file.write_all(&hdr).map_err(|e| format!("write hdr failed: {e}"))?;
        file.write_all(&blobs).map_err(|e| format!("write blobs failed: {e}"))?;
        Ok(())
    }
}

/// Converts a slice of f32 values into little-endian bytes for DWC1 storage.
pub fn f32_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Dequantizes a row-major weight matrix `[rows, cols]` from INT8 or Q4_0 into FP32.
pub fn dequant_matrix(q_bytes: &[u8], s: &[f32], rows: usize, cols: usize, quant_mode: u32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    if quant_mode == 0 {
        for r in 0..rows {
            let sc = s[r];
            let base = r * cols;
            for c in 0..cols {
                out[base + c] = (q_bytes[base + c] as i8 as f32) * sc;
            }
        }
    } else {
        let nb = cols / 32;
        let q_stride = nb * 16;
        for r in 0..rows {
            let row_q = &q_bytes[r * q_stride..(r + 1) * q_stride];
            let row_s = &s[r * nb..(r + 1) * nb];
            let dst = &mut out[r * cols..(r + 1) * cols];
            for b in 0..nb {
                let sc = row_s[b];
                let qb = &row_q[b * 16..(b + 1) * 16];
                let db = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qb[j];
                    db[j] = ((byte & 0x0F) as i32 - 8) as f32 * sc;
                    db[16 + j] = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * sc;
                }
            }
        }
    }
    out
}

/// Quantizes a row-major FP32 matrix `[rows, cols]` into DWC1 INT8 or Q4_0 `(q_bytes, s_bytes)`.
pub fn quantize_matrix(w: &[f32], rows: usize, cols: usize, quant_mode: u32) -> (Vec<u8>, Vec<u8>) {
    if quant_mode == 0 {
        let mut q_bytes = vec![0u8; rows * cols];
        let mut scales = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let mut amax = 1e-8f32;
            for &v in row {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let sc = amax / 127.0;
            scales[r] = sc;
            let inv = 1.0 / sc;
            let dst = &mut q_bytes[r * cols..(r + 1) * cols];
            for c in 0..cols {
                let q = (row[c] * inv).round().clamp(-127.0, 127.0) as i8;
                dst[c] = q as u8;
            }
        }
        (q_bytes, f32_to_le_bytes(&scales))
    } else {
        let nb = cols / 32;
        let q_stride = nb * 16;
        let mut q_bytes = vec![0u8; rows * q_stride];
        let mut scales = vec![0.0f32; rows * nb];
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            for b in 0..nb {
                let blk = &row[b * 32..(b + 1) * 32];
                let mut amax = 1e-8f32;
                for &v in blk {
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let sc = amax / 7.0;
                scales[r * nb + b] = sc;
                let inv = 1.0 / sc;
                let dst = &mut q_bytes[r * q_stride + b * 16..r * q_stride + (b + 1) * 16];
                for j in 0..16 {
                    let lo = ((blk[j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                    let hi = ((blk[16 + j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                    dst[j] = lo | (hi << 4);
                }
            }
        }
        (q_bytes, f32_to_le_bytes(&scales))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_invalid_magic_rejected() {
        let backing = CartridgeBacking::Owned(vec![0u64; 4], 32);
        assert!(DwcCartridge::from_backing(backing).is_err());
    }

    #[test]
    fn test_quant_dequant_roundtrip_int8_and_q4() {
        let rows = 4;
        let cols = 64;
        let mut w = vec![0.0f32; rows * cols];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i as f32 * 0.17).sin()) * 0.5;
        }
        for qmode in [0u32, 1u32] {
            let (qb, sb) = quantize_matrix(&w, rows, cols, qmode);
            let s_f32: Vec<f32> = sb
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let rec = dequant_matrix(&qb, &s_f32, rows, cols, qmode);
            let max_err = w
                .iter()
                .zip(rec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let tol = if qmode == 0 { 0.01 } else { 0.09 };
            assert!(max_err < tol, "qmode={qmode} max_err={max_err}");
        }
    }
}
