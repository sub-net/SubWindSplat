//! Panic-safe C99 FFI bindings for `sub-windsplat-core`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

#[cfg(feature = "ruzstd")]
use sub_windsplat_core::atlas::decode_atlas_ruzstd;
#[cfg(feature = "zstd")]
use sub_windsplat_core::atlas::{decode_atlas, encode_atlas, encode_progressive_atlas};
use sub_windsplat_core::atlas::{
    decode_atlas_no_zstd, encode_atlas_no_zstd, encode_progressive_atlas_no_zstd,
    extract_progressive_layer, inspect_atlas, read_atlas_header, read_progressive_header,
    AtlasOptions, AtlasPredictor, Gaussian3D, PlaneCodec, ProgressiveAtlasOptions,
    FLAG_COMPACT_ROT_8BIT, FLAG_HAS_SH1, FLAG_RANS_PLANES, FLAG_ZSTD_PLANES,
    MAX_PROGRESSIVE_LAYERS,
};
#[cfg(feature = "ruzstd")]
use sub_windsplat_core::RuzstdDecoder;
#[cfg(feature = "zstd")]
use sub_windsplat_core::ZstdCodec;
#[cfg(any(feature = "zstd", feature = "ruzstd"))]
use sub_windsplat_core::Decoder;
use sub_windsplat_core::{Entry, Options, Result as WspResult};

/// Operation succeeded.
pub const SUB_WSP_OK: i32 = 0;
/// A required pointer argument was NULL.
pub const SUB_WSP_ERR_NULL_POINTER: i32 = -1;
/// An argument value (index, buffer length, overlapping pointers, etc.) was invalid.
pub const SUB_WSP_ERR_INVALID_ARG: i32 = -2;
/// The caller-supplied output buffer was smaller than the decoded drawing size.
pub const SUB_WSP_ERR_BUFFER_TOO_SMALL: i32 = -3;
/// Stream parsing, decompression, or checksum verification failed.
pub const SUB_WSP_ERR_CODEC: i32 = -4;
/// Requested backend or feature was not compiled into this library.
pub const SUB_WSP_ERR_UNSUPPORTED: i32 = -5;
/// An internal Rust panic was caught at the FFI boundary.
pub const SUB_WSP_ERR_PANIC: i32 = -6;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_FALLBACK_CSTR: &[u8] = b"internal panic\0";

enum LastError {
    None,
    Static(&'static [u8]),
    Owned(CString),
}

thread_local! {
    static LAST_ERROR: RefCell<LastError> = const { RefCell::new(LastError::None) };
}

fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = LastError::None;
        }
    });
}

fn set_static_error(msg: &'static [u8]) {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = LastError::Static(msg);
        }
    });
}

fn set_last_error(msg: impl Into<String>) {
    let mut s = msg.into();
    if s.as_bytes().contains(&0) {
        s = s.replace('\0', " ");
    }
    let val = match CString::new(s) {
        Ok(cstr) => LastError::Owned(cstr),
        Err(_) => LastError::Static(b"SubWindSplat FFI error\0"),
    };
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = val;
        }
    });
}

/// Record a caught panic payload without ever panicking or aborting across the FFI boundary.
fn record_panic(payload: Box<dyn std::any::Any + Send>) {
    set_static_error(PANIC_FALLBACK_CSTR);
    let _ = catch_unwind(AssertUnwindSafe(move || {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("internal panic: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("internal panic: {s}")
        } else {
            "internal panic".to_string()
        };
        set_last_error(msg);
        drop(payload);
    }));
}

fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

/// Container-level stream metadata matching `SubWspStreamInfo` in `sub_windsplat.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubWspStreamInfo {
    pub format_version: u32,
    pub drawing_count: u32,
    pub stride: u32,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub group: u32,
    pub key_count: u32,
    pub spatial_count: u32,
    pub total_raw_bytes: u64,
    pub max_frame_bytes: u64,
}

/// Per-drawing directory metadata matching `SubWspEntryInfo` in `sub_windsplat.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubWspEntryInfo {
    pub frame: u32,
    pub hold: u32,
    pub lens: [f32; 4],
    pub record_count: u32,
    pub decoded_bytes: u32,
    pub key_index: u32,
    pub packet_bytes: u32,
    pub packet_offset: u64,
    pub raw_bytes: u32,
    pub decoded_crc: u32,
    pub packet_crc: u32,
    pub coding: u32,
    pub spatial: u8,
    pub lattice: u8,
    pub _reserved: [u8; 6],
}

enum InnerDecoder {
    #[cfg(feature = "zstd")]
    Zstd(Box<Decoder<Vec<u8>, ZstdCodec>>),
    #[cfg(feature = "ruzstd")]
    Ruzstd(Box<Decoder<Vec<u8>, RuzstdDecoder>>),
}

impl InnerDecoder {
    fn version(&self) -> u32 {
        match *self {
            #[cfg(feature = "zstd")]
            Self::Zstd(ref d) => d.version(),
            #[cfg(feature = "ruzstd")]
            Self::Ruzstd(ref d) => d.version(),
        }
    }

    fn options(&self) -> &Options {
        match *self {
            #[cfg(feature = "zstd")]
            Self::Zstd(ref d) => d.options(),
            #[cfg(feature = "ruzstd")]
            Self::Ruzstd(ref d) => d.options(),
        }
    }

    fn index(&self) -> &[Entry] {
        match *self {
            #[cfg(feature = "zstd")]
            Self::Zstd(ref d) => d.index(),
            #[cfg(feature = "ruzstd")]
            Self::Ruzstd(ref d) => d.index(),
        }
    }

    #[cfg_attr(all(not(feature = "zstd"), not(feature = "ruzstd")), allow(unused_variables))]
    fn find(&self, tick: u32) -> WspResult<usize> {
        match *self {
            #[cfg(feature = "zstd")]
            Self::Zstd(ref d) => d.find(tick),
            #[cfg(feature = "ruzstd")]
            Self::Ruzstd(ref d) => d.find(tick),
        }
    }

    #[cfg_attr(all(not(feature = "zstd"), not(feature = "ruzstd")), allow(unused_variables))]
    fn decode(&mut self, index: usize) -> WspResult<&[u8]> {
        match *self {
            #[cfg(feature = "zstd")]
            Self::Zstd(ref mut d) => d.decode(index),
            #[cfg(feature = "ruzstd")]
            Self::Ruzstd(ref mut d) => d.decode(index),
        }
    }
}

/// Opaque WindSplat decoder handle exposed to C callers.
pub struct SubWspDecoder {
    inner: InnerDecoder,
}

unsafe fn copy_input_bytes(data: *const u8, len: usize) -> Result<Vec<u8>, &'static str> {
    if data.is_null() {
        return Err("null data pointer");
    }
    if len == 0 {
        return Err("empty stream buffer");
    }
    if len > isize::MAX as usize {
        return Err("stream length exceeds addressable range");
    }
    if (data as usize).checked_add(len).is_none() {
        return Err("input buffer range overflows address space");
    }
    // SAFETY: Caller guarantees `data` points to `len` readable bytes for the duration of this call.
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    Ok(slice.to_vec())
}

/// Return the static NUL-terminated library version string (e.g. `"0.9.3"`).
///
/// Does not modify `sub_wsp_last_error()`.
#[no_mangle]
pub extern "C" fn sub_wsp_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Return the thread-local NUL-terminated error message from the last failed call on this thread,
/// or `""` if no error is recorded.
#[no_mangle]
pub extern "C" fn sub_wsp_last_error() -> *const c_char {
    let res = catch_unwind(|| {
        LAST_ERROR
            .try_with(|slot| match slot.try_borrow() {
                Ok(guard) => match &*guard {
                    LastError::None => EMPTY_CSTR.as_ptr().cast::<c_char>(),
                    LastError::Static(bytes) => bytes.as_ptr().cast::<c_char>(),
                    LastError::Owned(cstr) => cstr.as_ptr(),
                },
                Err(_) => EMPTY_CSTR.as_ptr().cast::<c_char>(),
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
    });
    match res {
        Ok(ptr) => ptr,
        Err(payload) => {
            record_panic(payload);
            PANIC_FALLBACK_CSTR.as_ptr().cast::<c_char>()
        }
    }
}

/// Open a WindSplat stream from an in-memory buffer using the default Zstd backend.
///
/// # Safety
/// If `data` is non-null, it must point to at least `len` readable bytes for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_open_bytes(data: *const u8, len: usize) -> *mut SubWspDecoder {
    let res = catch_unwind(|| {
        clear_last_error();
        let owned = match unsafe { copy_input_bytes(data, len) } {
            Ok(v) => v,
            Err(msg) => {
                set_last_error(msg);
                return ptr::null_mut();
            }
        };

        #[cfg(feature = "zstd")]
        {
            let codec = match ZstdCodec::new() {
                Ok(c) => c,
                Err(e) => {
                    set_last_error(e.to_string());
                    return ptr::null_mut();
                }
            };
            match Decoder::new(owned, codec) {
                Ok(dec) => Box::into_raw(Box::new(SubWspDecoder {
                    inner: InnerDecoder::Zstd(Box::new(dec)),
                })),
                Err(e) => {
                    set_last_error(e.to_string());
                    ptr::null_mut()
                }
            }
        }

        #[cfg(all(not(feature = "zstd"), feature = "ruzstd"))]
        {
            match Decoder::new(owned, RuzstdDecoder::new()) {
                Ok(dec) => Box::into_raw(Box::new(SubWspDecoder {
                    inner: InnerDecoder::Ruzstd(Box::new(dec)),
                })),
                Err(e) => {
                    set_last_error(e.to_string());
                    ptr::null_mut()
                }
            }
        }

        #[cfg(all(not(feature = "zstd"), not(feature = "ruzstd")))]
        {
            let _ = owned;
            set_last_error("no Zstd decoder backend enabled at compile time");
            ptr::null_mut()
        }
    });

    match res {
        Ok(ptr) => ptr,
        Err(payload) => {
            record_panic(payload);
            ptr::null_mut()
        }
    }
}

/// Open a WindSplat stream from an in-memory buffer using the pure-Rust `ruzstd` backend.
///
/// # Safety
/// If `data` is non-null, it must point to at least `len` readable bytes for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_open_bytes_ruzstd(
    data: *const u8,
    len: usize,
) -> *mut SubWspDecoder {
    let res = catch_unwind(|| {
        clear_last_error();
        let owned = match unsafe { copy_input_bytes(data, len) } {
            Ok(v) => v,
            Err(msg) => {
                set_last_error(msg);
                return ptr::null_mut();
            }
        };

        #[cfg(feature = "ruzstd")]
        {
            match Decoder::new(owned, RuzstdDecoder::new()) {
                Ok(dec) => Box::into_raw(Box::new(SubWspDecoder {
                    inner: InnerDecoder::Ruzstd(Box::new(dec)),
                })),
                Err(e) => {
                    set_last_error(e.to_string());
                    ptr::null_mut()
                }
            }
        }

        #[cfg(not(feature = "ruzstd"))]
        {
            let _ = owned;
            set_last_error("ruzstd backend not enabled at compile time");
            ptr::null_mut()
        }
    });

    match res {
        Ok(ptr) => ptr,
        Err(payload) => {
            record_panic(payload);
            ptr::null_mut()
        }
    }
}

/// Populate container-level stream metadata into `*out_info`.
///
/// # Safety
/// `decoder` must be a valid live handle returned by `sub_wsp_open_bytes*` (or NULL).
/// `out_info` must be properly aligned and writable for `SubWspStreamInfo` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_info(
    decoder: *const SubWspDecoder,
    out_info: *mut SubWspStreamInfo,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if decoder.is_null() || out_info.is_null() {
            set_last_error("null pointer passed to sub_wsp_info");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        // SAFETY: Both pointers are non-null and caller-owned for this call.
        let dec = unsafe { &*decoder };
        let opts = dec.inner.options();
        let index = dec.inner.index();

        let mut key_count = 0u32;
        let mut spatial_count = 0u32;
        let mut total_raw_bytes = 0u64;
        let mut max_frame_bytes = 0u64;

        for (i, entry) in index.iter().enumerate() {
            if entry.key as usize == i {
                key_count += 1;
            }
            if entry.spatial {
                spatial_count += 1;
            }
            let frame_bytes = u64::from(entry.count) * u64::from(opts.stride);
            total_raw_bytes = total_raw_bytes.saturating_add(frame_bytes);
            if frame_bytes > max_frame_bytes {
                max_frame_bytes = frame_bytes;
            }
        }

        let info = SubWspStreamInfo {
            format_version: dec.inner.version(),
            drawing_count: index.len() as u32,
            stride: opts.stride,
            width: opts.width,
            height: opts.height,
            fps_num: opts.fps_num,
            fps_den: opts.fps_den,
            group: opts.group,
            key_count,
            spatial_count,
            total_raw_bytes,
            max_frame_bytes,
        };

        // SAFETY: `out_info` is non-null and aligned for `SubWspStreamInfo`.
        unsafe {
            out_info.write(info);
        }
        SUB_WSP_OK
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Populate directory metadata for drawing `index` into `*out_entry`.
///
/// # Safety
/// `decoder` must be a valid live handle returned by `sub_wsp_open_bytes*` (or NULL).
/// `out_entry` must be properly aligned and writable for `SubWspEntryInfo` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_entry_info(
    decoder: *const SubWspDecoder,
    index: u32,
    out_entry: *mut SubWspEntryInfo,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if decoder.is_null() || out_entry.is_null() {
            set_last_error("null pointer passed to sub_wsp_entry_info");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        // SAFETY: `decoder` is non-null and valid for the duration of this call.
        let dec = unsafe { &*decoder };
        let Some(entry) = dec.inner.index().get(index as usize) else {
            set_last_error("drawing index out of range");
            return SUB_WSP_ERR_INVALID_ARG;
        };
        let stride = dec.inner.options().stride;
        let decoded_bytes = entry.count.saturating_mul(stride);

        let info = SubWspEntryInfo {
            frame: entry.timing.frame,
            hold: entry.timing.hold,
            lens: entry.timing.lens,
            record_count: entry.count,
            decoded_bytes,
            key_index: entry.key,
            packet_bytes: entry.bytes,
            packet_offset: entry.offset,
            raw_bytes: entry.raw,
            decoded_crc: entry.crc,
            packet_crc: entry.packet_crc,
            coding: entry.coding,
            spatial: u8::from(entry.spatial),
            lattice: u8::from(entry.lattice),
            _reserved: [0; 6],
        };

        // SAFETY: `out_entry` is non-null and aligned for `SubWspEntryInfo`.
        unsafe {
            out_entry.write(info);
        }
        SUB_WSP_OK
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Locate the drawing index covering absolute timeline `tick` (including holds).
///
/// # Safety
/// `decoder` must be a valid live handle returned by `sub_wsp_open_bytes*` (or NULL).
/// `out_index` must be properly aligned and writable for `u32` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_find_tick(
    decoder: *const SubWspDecoder,
    tick: u32,
    out_index: *mut u32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if decoder.is_null() || out_index.is_null() {
            set_last_error("null pointer passed to sub_wsp_find_tick");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        // SAFETY: `decoder` is non-null and valid for the duration of this call.
        let dec = unsafe { &*decoder };
        match dec.inner.find(tick) {
            Ok(idx) => {
                // SAFETY: `out_index` is non-null and writable.
                unsafe {
                    out_index.write(idx as u32);
                }
                SUB_WSP_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                SUB_WSP_ERR_INVALID_ARG
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Decode drawing `index` into caller-supplied `out_buf` (capacity `out_cap`).
///
/// # Safety
/// - `decoder` must be a valid live, exclusively accessed handle returned by `sub_wsp_open_bytes*` (or NULL).
/// - If `out_buf` is non-null, it must point to at least `out_cap` writable bytes.
/// - If `out_len` is non-null, it must be properly aligned and writable for `usize`, and must not overlap `out_buf[..out_cap]`.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_decode(
    decoder: *mut SubWspDecoder,
    index: u32,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if decoder.is_null() {
            set_last_error("null decoder pointer");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        if out_buf.is_null() && out_cap > 0 {
            set_last_error("null output buffer with non-zero capacity");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        if out_cap > isize::MAX as usize {
            set_last_error("output buffer capacity exceeds addressable range");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if !out_buf.is_null() && (out_buf as usize).checked_add(out_cap).is_none() {
            set_last_error("output buffer range overflows address space");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if !out_buf.is_null()
            && !out_len.is_null()
            && ranges_overlap(
                out_buf as usize,
                out_cap,
                out_len as usize,
                std::mem::size_of::<usize>(),
            )
        {
            set_last_error("out_buf and out_len must not overlap");
            return SUB_WSP_ERR_INVALID_ARG;
        }

        // SAFETY: `decoder` is non-null and exclusively borrowed for this call.
        let dec = unsafe { &mut *decoder };
        let Some(entry) = dec.inner.index().get(index as usize).copied() else {
            set_last_error("drawing index out of range");
            return SUB_WSP_ERR_INVALID_ARG;
        };

        let expected = (entry.count as usize).saturating_mul(dec.inner.options().stride as usize);
        if !out_len.is_null() {
            // SAFETY: `out_len` is non-null, aligned, and disjoint from `out_buf`.
            unsafe {
                out_len.write(expected);
            }
        }
        if out_buf.is_null() || out_cap < expected {
            set_last_error(format!(
                "output buffer too small: need {expected} bytes, got {out_cap}"
            ));
            return SUB_WSP_ERR_BUFFER_TOO_SMALL;
        }

        match dec.inner.decode(index as usize) {
            Ok(bytes) => {
                if !out_len.is_null() {
                    // SAFETY: `out_len` is non-null, aligned, and disjoint from `out_buf`.
                    unsafe {
                        out_len.write(bytes.len());
                    }
                }
                if out_cap < bytes.len() {
                    set_last_error(format!(
                        "output buffer too small: need {} bytes, got {out_cap}",
                        bytes.len()
                    ));
                    return SUB_WSP_ERR_BUFFER_TOO_SMALL;
                }
                if !bytes.is_empty() {
                    // SAFETY: `out_buf` is non-null with at least `bytes.len()` writable bytes,
                    // disjoint from `out_len` and from the decoder's internal Vec buffer.
                    unsafe {
                        ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
                    }
                }
                SUB_WSP_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                SUB_WSP_ERR_CODEC
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Decode and CRC-verify every drawing in the stream.
///
/// # Safety
/// `decoder` must be a valid live, exclusively accessed handle returned by `sub_wsp_open_bytes*` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_verify(decoder: *mut SubWspDecoder) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if decoder.is_null() {
            set_last_error("null decoder pointer");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        // SAFETY: `decoder` is non-null and exclusively borrowed for this call.
        let dec = unsafe { &mut *decoder };
        let count = dec.inner.index().len();
        for i in 0..count {
            if let Err(e) = dec.inner.decode(i) {
                set_last_error(format!("drawing {i}: {e}"));
                return SUB_WSP_ERR_CODEC;
            }
        }
        SUB_WSP_OK
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Free a decoder handle previously returned by `sub_wsp_open_bytes*`.
/// Passing NULL is a safe no-op. Does not clear `sub_wsp_last_error()`.
///
/// # Safety
/// If `decoder` is non-null, it must be a live handle returned by `sub_wsp_open_bytes*`
/// that has not already been closed, and must not be used again after this call.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_close(decoder: *mut SubWspDecoder) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !decoder.is_null() {
            // SAFETY: `decoder` was allocated via `Box::into_raw` by `sub_wsp_open_bytes*`.
            unsafe {
                drop(Box::from_raw(decoder));
            }
        }
    }));
}

// =========================================================================
// Additive AtlasLC (WSA1) object-centric 3DGS FFI exports
// =========================================================================

/// `WSA1` header flag bit 0: degree-1 SH planes present.
pub const SUB_WSP_ATLAS_FLAG_HAS_SH1: u8 = FLAG_HAS_SH1;
/// `WSA1` header flag bit 1: compact 24-bit smallest-three rotation planes.
pub const SUB_WSP_ATLAS_FLAG_COMPACT_ROT_8BIT: u8 = FLAG_COMPACT_ROT_8BIT;
/// `WSA1` header flag bit 2: Zstandard plane payloads.
pub const SUB_WSP_ATLAS_FLAG_ZSTD_PLANES: u8 = FLAG_ZSTD_PLANES;
/// `WSA1` header flag bit 3: 4-state 12-bit rANS plane payloads.
pub const SUB_WSP_ATLAS_FLAG_RANS_PLANES: u8 = FLAG_RANS_PLANES;

/// Uncompressed 2D-predicted planes (`PlaneCodec::Raw`).
pub const SUB_WSP_ATLAS_CODEC_RAW: u8 = 0;
/// Single-frame Zstandard per plane (`PlaneCodec::Zstd`).
pub const SUB_WSP_ATLAS_CODEC_ZSTD: u8 = 1;
/// Pure-Rust 4-state 12-bit rANS per plane (`PlaneCodec::Rans`).
pub const SUB_WSP_ATLAS_CODEC_RANS: u8 = 2;

/// No spatial prediction (`AtlasPredictor::Raw`).
pub const SUB_WSP_ATLAS_PREDICTOR_RAW: u8 = 0;
/// Left-neighbor delta prediction (`AtlasPredictor::LeftDelta`).
pub const SUB_WSP_ATLAS_PREDICTOR_LEFT_DELTA: u8 = 1;
/// JPEG-LS median edge detector (`AtlasPredictor::Med2d`).
pub const SUB_WSP_ATLAS_PREDICTOR_MED_2D: u8 = 2;
/// PNG Paeth 2D predictor (`AtlasPredictor::Paeth2d`).
pub const SUB_WSP_ATLAS_PREDICTOR_PAETH_2D: u8 = 3;
/// Automatic predictor selection (`AtlasOptions.predictor = None`).
pub const SUB_WSP_ATLAS_PREDICTOR_AUTO: u8 = 255;

/// C99-compatible 3DGS record matching `SubWspAtlasGaussian` in `sub_windsplat.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubWspAtlasGaussian {
    pub pos: [f32; 3],
    pub scale: [f32; 3],
    pub rot: [f32; 4],
    pub opacity: f32,
    pub sh_dc: [f32; 3],
    pub sh_rest: [f32; 9],
    pub has_sh1: u8,
    pub _reserved: [u8; 3],
}

impl From<&Gaussian3D> for SubWspAtlasGaussian {
    fn from(g: &Gaussian3D) -> Self {
        let (sh_rest, has_sh1) = match g.sh_rest {
            Some(r) => (
                [
                    r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1],
                    r[2][2],
                ],
                1u8,
            ),
            None => ([0.0; 9], 0u8),
        };
        Self {
            pos: g.pos,
            scale: g.scale,
            rot: g.rot,
            opacity: g.opacity,
            sh_dc: g.sh_dc,
            sh_rest,
            has_sh1,
            _reserved: [0; 3],
        }
    }
}

impl From<&SubWspAtlasGaussian> for Gaussian3D {
    fn from(c: &SubWspAtlasGaussian) -> Self {
        let sh_rest = if c.has_sh1 != 0 {
            Some([
                [c.sh_rest[0], c.sh_rest[1], c.sh_rest[2]],
                [c.sh_rest[3], c.sh_rest[4], c.sh_rest[5]],
                [c.sh_rest[6], c.sh_rest[7], c.sh_rest[8]],
            ])
        } else {
            None
        };
        Self {
            pos: c.pos,
            scale: c.scale,
            rot: c.rot,
            opacity: c.opacity,
            sh_dc: c.sh_dc,
            sh_rest,
        }
    }
}

/// C99-compatible AtlasLC encode options matching `SubWspAtlasOptions` in `sub_windsplat.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubWspAtlasOptions {
    pub grid_resolution: u32,
    pub retention_ratio: f32,
    pub target_splats: u32,
    pub silhouette_weight: f32,
    pub min_per_boundary_cell: u32,
    pub zstd_level: i32,
    pub pos_bits: u8,
    pub compact_rot: u8,
    pub include_sh1: u8,
    pub predictor: u8,
    pub plane_codec: u8,
    pub _reserved: [u8; 3],
}

impl Default for SubWspAtlasOptions {
    fn default() -> Self {
        let d = AtlasOptions::default();
        Self {
            grid_resolution: d.grid_resolution,
            retention_ratio: d.retention_ratio,
            target_splats: d.target_splats.unwrap_or(0),
            silhouette_weight: d.silhouette_weight,
            min_per_boundary_cell: d.min_per_boundary_cell,
            zstd_level: d.zstd_level,
            pos_bits: d.pos_bits,
            compact_rot: u8::from(d.compact_rot),
            include_sh1: u8::from(d.include_sh1),
            predictor: SUB_WSP_ATLAS_PREDICTOR_AUTO,
            plane_codec: SUB_WSP_ATLAS_CODEC_ZSTD,
            _reserved: [0; 3],
        }
    }
}

impl TryFrom<&SubWspAtlasOptions> for AtlasOptions {
    type Error = &'static str;

    fn try_from(c: &SubWspAtlasOptions) -> Result<Self, Self::Error> {
        let predictor = match c.predictor {
            SUB_WSP_ATLAS_PREDICTOR_AUTO => None,
            SUB_WSP_ATLAS_PREDICTOR_RAW => Some(AtlasPredictor::Raw),
            SUB_WSP_ATLAS_PREDICTOR_LEFT_DELTA => Some(AtlasPredictor::LeftDelta),
            SUB_WSP_ATLAS_PREDICTOR_MED_2D => Some(AtlasPredictor::Med2d),
            SUB_WSP_ATLAS_PREDICTOR_PAETH_2D => Some(AtlasPredictor::Paeth2d),
            _ => return Err("invalid atlas predictor value"),
        };
        let plane_codec = match c.plane_codec {
            SUB_WSP_ATLAS_CODEC_RAW => PlaneCodec::Raw,
            SUB_WSP_ATLAS_CODEC_ZSTD => PlaneCodec::Zstd,
            SUB_WSP_ATLAS_CODEC_RANS => PlaneCodec::Rans,
            _ => return Err("invalid atlas plane_codec value"),
        };
        Ok(Self {
            grid_resolution: c.grid_resolution,
            retention_ratio: c.retention_ratio,
            target_splats: if c.target_splats == 0 {
                None
            } else {
                Some(c.target_splats)
            },
            silhouette_weight: c.silhouette_weight,
            min_per_boundary_cell: c.min_per_boundary_cell,
            pos_bits: c.pos_bits,
            compact_rot: c.compact_rot != 0,
            include_sh1: c.include_sh1 != 0,
            predictor,
            plane_codec,
            zstd_level: c.zstd_level,
        })
    }
}

/// Parsed `WSA1` container metadata matching `SubWspAtlasInfo` in `sub_windsplat.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubWspAtlasInfo {
    pub version: u8,
    pub flags: u8,
    pub pos_bits: u8,
    pub plane_count: u8,
    pub splat_count: u32,
    pub atlas_width: u32,
    pub atlas_height: u32,
    pub pos_min_m: [f32; 3],
    pub pos_max_m: [f32; 3],
    pub scale_log_min: f32,
    pub scale_log_max: f32,
    pub sh_min: f32,
    pub sh_max: f32,
    pub opacity_min: f32,
    pub opacity_max: f32,
    pub header_crc32: u32,
    pub _reserved: u32,
    pub uncompressed_plane_bytes: u64,
    pub compressed_plane_bytes: u64,
    pub encoded_bytes: u64,
}

/// Library-owned `WSA1` byte buffer matching `SubWspAtlasBuffer` in `sub_windsplat.h`.
#[repr(C)]
#[derive(Debug)]
pub struct SubWspAtlasBuffer {
    pub data: *mut u8,
    pub len: usize,
    pub _capacity: usize,
}

impl Default for SubWspAtlasBuffer {
    fn default() -> Self {
        Self {
            data: ptr::null_mut(),
            len: 0,
            _capacity: 0,
        }
    }
}

/// Populate `*out_options` with default AtlasLC encoding options.
/// Passing NULL is a safe no-op. Preserves `sub_wsp_last_error()`.
///
/// # Safety
/// If `out_options` is non-null, it must be properly aligned and writable for `SubWspAtlasOptions`.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_atlas_options_default(out_options: *mut SubWspAtlasOptions) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !out_options.is_null() {
            // SAFETY: Caller guarantees `out_options` is aligned and writable.
            unsafe {
                out_options.write(SubWspAtlasOptions::default());
            }
        }
    }));
}

/// Parse and validate a `WSA1` container header and plane table without decompressing payloads.
///
/// # Safety
/// - If `data` is non-null, it must point to at least `len` readable bytes.
/// - If `out_info` is non-null, it must be properly aligned and writable for `SubWspAtlasInfo`.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_atlas_info(
    data: *const u8,
    len: usize,
    out_info: *mut SubWspAtlasInfo,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if data.is_null() || out_info.is_null() {
            set_last_error("null pointer passed to sub_wsp_atlas_info");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        if len == 0 || len > isize::MAX as usize {
            set_last_error("invalid WSA1 buffer length");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if (data as usize).checked_add(len).is_none()
            || (out_info as usize)
                .checked_add(std::mem::size_of::<SubWspAtlasInfo>())
                .is_none()
        {
            set_last_error("buffer range overflows address space");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if ranges_overlap(
            data as usize,
            len,
            out_info as usize,
            std::mem::size_of::<SubWspAtlasInfo>(),
        ) {
            set_last_error("data and out_info must not overlap");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        // SAFETY: `data` is non-null and readable for `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        match inspect_atlas(bytes) {
            Ok(info) => {
                let h = info.header;
                let c_info = SubWspAtlasInfo {
                    version: h.version,
                    flags: h.flags,
                    pos_bits: h.pos_bits,
                    plane_count: info.planes.len() as u8,
                    splat_count: h.splat_count,
                    atlas_width: h.atlas_width,
                    atlas_height: h.atlas_height,
                    pos_min_m: h.pos_min_m,
                    pos_max_m: h.pos_max_m,
                    scale_log_min: h.scale_log_min,
                    scale_log_max: h.scale_log_max,
                    sh_min: h.sh_min,
                    sh_max: h.sh_max,
                    opacity_min: h.opacity_min,
                    opacity_max: h.opacity_max,
                    header_crc32: h.header_crc32,
                    _reserved: 0,
                    uncompressed_plane_bytes: info.total_uncompressed_plane_bytes as u64,
                    compressed_plane_bytes: info.total_compressed_plane_bytes as u64,
                    encoded_bytes: info.encoded_bytes as u64,
                };
                // SAFETY: `out_info` is non-null, aligned, and writable.
                unsafe {
                    out_info.write(c_info);
                }
                SUB_WSP_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                SUB_WSP_ERR_CODEC
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Encode `count` 3DGS Gaussians into a `WSA1` container stored in `*out_buf`.
///
/// # Safety
/// - `splats` must point to `count` readable `SubWspAtlasGaussian` elements.
/// - `options` may be NULL or point to a valid `SubWspAtlasOptions`.
/// - `out_buf` must be aligned and writable for `SubWspAtlasBuffer`.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_atlas_encode(
    splats: *const SubWspAtlasGaussian,
    count: usize,
    options: *const SubWspAtlasOptions,
    out_buf: *mut SubWspAtlasBuffer,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if out_buf.is_null() {
            set_last_error("null pointer passed to sub_wsp_atlas_encode");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        let out_size = std::mem::size_of::<SubWspAtlasBuffer>();
        if (out_buf as usize).checked_add(out_size).is_none() {
            set_last_error("buffer range overflows address space");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if !options.is_null() {
            let opt_size = std::mem::size_of::<SubWspAtlasOptions>();
            if (options as usize).checked_add(opt_size).is_some()
                && ranges_overlap(options as usize, opt_size, out_buf as usize, out_size)
            {
                set_last_error("options and out_buf must not overlap");
                return SUB_WSP_ERR_INVALID_ARG;
            }
        }
        if !splats.is_null() && count > 0 {
            if let Some(input_bytes) =
                count.checked_mul(std::mem::size_of::<SubWspAtlasGaussian>())
            {
                if input_bytes <= isize::MAX as usize
                    && (splats as usize).checked_add(input_bytes).is_some()
                    && ranges_overlap(splats as usize, input_bytes, out_buf as usize, out_size)
                {
                    set_last_error("splats and out_buf must not overlap");
                    return SUB_WSP_ERR_INVALID_ARG;
                }
            }
        }

        // SAFETY: `out_buf` is non-null, aligned, writable, and disjoint from `splats` and `options`.
        // Zeroing here guarantees `*out_buf` is zeroed on every non-overlapping error path.
        unsafe {
            out_buf.write(SubWspAtlasBuffer::default());
        }

        if !options.is_null()
            && (options as usize)
                .checked_add(std::mem::size_of::<SubWspAtlasOptions>())
                .is_none()
        {
            set_last_error("options range overflows address space");
            return SUB_WSP_ERR_INVALID_ARG;
        }

        if splats.is_null() {
            set_last_error("null pointer passed to sub_wsp_atlas_encode");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        if count == 0 {
            set_last_error("empty splat array passed to sub_wsp_atlas_encode");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        let Some(input_bytes) = count.checked_mul(std::mem::size_of::<SubWspAtlasGaussian>())
        else {
            set_last_error("splat count overflows byte length");
            return SUB_WSP_ERR_INVALID_ARG;
        };
        if input_bytes > isize::MAX as usize
            || (splats as usize).checked_add(input_bytes).is_none()
        {
            set_last_error("splat array exceeds addressable range");
            return SUB_WSP_ERR_INVALID_ARG;
        }

        let opts = if options.is_null() {
            AtlasOptions::default()
        } else {
            // SAFETY: `options` is non-null and readable for `SubWspAtlasOptions`.
            let c_opts = unsafe { &*options };
            match AtlasOptions::try_from(c_opts) {
                Ok(o) => o,
                Err(msg) => {
                    set_last_error(msg);
                    return SUB_WSP_ERR_INVALID_ARG;
                }
            }
        };

        // SAFETY: `splats` is non-null and readable for `count` elements.
        let c_slice = unsafe { std::slice::from_raw_parts(splats, count) };
        let rust_splats: Vec<Gaussian3D> = c_slice.iter().map(Gaussian3D::from).collect();

        let encoded_res = match opts.plane_codec {
            PlaneCodec::Zstd => {
                #[cfg(feature = "zstd")]
                {
                    encode_atlas(&rust_splats, &opts)
                }
                #[cfg(not(feature = "zstd"))]
                {
                    set_last_error("zstd encoder backend not enabled at compile time");
                    return SUB_WSP_ERR_UNSUPPORTED;
                }
            }
            PlaneCodec::Rans | PlaneCodec::Raw => encode_atlas_no_zstd(&rust_splats, &opts),
        };

        match encoded_res {
            Ok((mut bytes, _info)) => {
                // Transfer Vec ownership directly without shrink_to_fit() reallocation/copy;
                // SubWspAtlasBuffer preserves `_capacity` for sub_wsp_atlas_free().
                let ptr = bytes.as_mut_ptr();
                let len = bytes.len();
                let cap = bytes.capacity();
                std::mem::forget(bytes);
                // SAFETY: `out_buf` is non-null, aligned, and disjoint from `splats`.
                unsafe {
                    out_buf.write(SubWspAtlasBuffer {
                        data: ptr,
                        len,
                        _capacity: cap,
                    });
                }
                SUB_WSP_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                SUB_WSP_ERR_CODEC
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

unsafe fn atlas_decode_impl(
    data: *const u8,
    len: usize,
    out_splats: *mut SubWspAtlasGaussian,
    out_cap_count: usize,
    out_count: *mut usize,
    force_ruzstd: bool,
) -> i32 {
    clear_last_error();
    if data.is_null() {
        set_last_error("null data pointer passed to sub_wsp_atlas_decode");
        return SUB_WSP_ERR_NULL_POINTER;
    }
    if len == 0 || len > isize::MAX as usize {
        set_last_error("invalid WSA1 buffer length");
        return SUB_WSP_ERR_INVALID_ARG;
    }
    if out_splats.is_null() && out_cap_count > 0 {
        set_last_error("null output buffer with non-zero capacity");
        return SUB_WSP_ERR_NULL_POINTER;
    }
    let Some(out_cap_bytes) =
        out_cap_count.checked_mul(std::mem::size_of::<SubWspAtlasGaussian>())
    else {
        set_last_error("output buffer capacity overflows byte length");
        return SUB_WSP_ERR_INVALID_ARG;
    };
    if out_cap_bytes > isize::MAX as usize {
        set_last_error("output buffer capacity exceeds addressable range");
        return SUB_WSP_ERR_INVALID_ARG;
    }
    if !out_splats.is_null() && (out_splats as usize).checked_add(out_cap_bytes).is_none() {
        set_last_error("output buffer range overflows address space");
        return SUB_WSP_ERR_INVALID_ARG;
    }
    if !out_splats.is_null()
        && !out_count.is_null()
        && ranges_overlap(
            out_splats as usize,
            out_cap_bytes,
            out_count as usize,
            std::mem::size_of::<usize>(),
        )
    {
        set_last_error("out_splats and out_count must not overlap");
        return SUB_WSP_ERR_INVALID_ARG;
    }
    if !out_splats.is_null()
        && ranges_overlap(data as usize, len, out_splats as usize, out_cap_bytes)
    {
        set_last_error("input data and out_splats must not overlap");
        return SUB_WSP_ERR_INVALID_ARG;
    }
    if !out_count.is_null()
        && ranges_overlap(
            data as usize,
            len,
            out_count as usize,
            std::mem::size_of::<usize>(),
        )
    {
        set_last_error("input data and out_count must not overlap");
        return SUB_WSP_ERR_INVALID_ARG;
    }

    if force_ruzstd {
        #[cfg(not(feature = "ruzstd"))]
        {
            set_last_error("ruzstd backend not enabled at compile time");
            return SUB_WSP_ERR_UNSUPPORTED;
        }
    }

    // SAFETY: `data` is non-null and readable for `len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };

    // Parse fixed 72-byte header on the stack (zero heap allocations for size queries & dispatch).
    let header = match read_atlas_header(bytes) {
        Ok(h) => h,
        Err(e) => {
            set_last_error(e.to_string());
            return SUB_WSP_ERR_CODEC;
        }
    };
    let expected = header.splat_count as usize;
    if !out_count.is_null() {
        // SAFETY: `out_count` is non-null, aligned, and disjoint from `data` and `out_splats`.
        unsafe {
            out_count.write(expected);
        }
    }
    if out_splats.is_null() || out_cap_count < expected {
        set_last_error(format!(
            "output buffer too small: need {expected} splats, got {out_cap_count}"
        ));
        return SUB_WSP_ERR_BUFFER_TOO_SMALL;
    }

    let decoded_res = if force_ruzstd {
        #[cfg(feature = "ruzstd")]
        {
            decode_atlas_ruzstd(bytes)
        }
        #[cfg(not(feature = "ruzstd"))]
        {
            unreachable!()
        }
    } else {
        match header.plane_codec() {
            PlaneCodec::Zstd => {
                #[cfg(feature = "zstd")]
                {
                    decode_atlas(bytes)
                }
                #[cfg(all(not(feature = "zstd"), feature = "ruzstd"))]
                {
                    decode_atlas_ruzstd(bytes)
                }
                #[cfg(all(not(feature = "zstd"), not(feature = "ruzstd")))]
                {
                    set_last_error("no Zstd decoder backend enabled at compile time");
                    return SUB_WSP_ERR_UNSUPPORTED;
                }
            }
            PlaneCodec::Rans | PlaneCodec::Raw => decode_atlas_no_zstd(bytes),
        }
    };

    match decoded_res {
        Ok(decoded) => {
            let n = decoded.splats.len();
            if !out_count.is_null() {
                // SAFETY: `out_count` is non-null, aligned, and disjoint.
                unsafe {
                    out_count.write(n);
                }
            }
            if out_cap_count < n {
                set_last_error(format!(
                    "output buffer too small: need {n} splats, got {out_cap_count}"
                ));
                return SUB_WSP_ERR_BUFFER_TOO_SMALL;
            }
            // SAFETY: `out_splats` is non-null, aligned, disjoint, and writable for `n` elements.
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    out_splats.cast::<std::mem::MaybeUninit<SubWspAtlasGaussian>>(),
                    n,
                )
            };
            for (dst, g) in dst_slice.iter_mut().zip(decoded.splats.iter()) {
                dst.write(SubWspAtlasGaussian::from(g));
            }
            SUB_WSP_OK
        }
        Err(e) => {
            set_last_error(e.to_string());
            SUB_WSP_ERR_CODEC
        }
    }
}

/// Decode a `WSA1` container into caller-supplied `out_splats` using the default backend.
///
/// # Safety
/// - `data` must point to `len` readable bytes.
/// - If `out_splats` is non-null, it must be aligned and writable for `out_cap_count` elements.
/// - If `out_count` is non-null, it must be aligned and writable for `usize` and disjoint from `data` and `out_splats`.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_atlas_decode(
    data: *const u8,
    len: usize,
    out_splats: *mut SubWspAtlasGaussian,
    out_cap_count: usize,
    out_count: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
        atlas_decode_impl(data, len, out_splats, out_cap_count, out_count, false)
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Decode a `WSA1` container into caller-supplied `out_splats` using pure-Rust `ruzstd`.
///
/// # Safety
/// Same preconditions as [`sub_wsp_atlas_decode`].
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_atlas_decode_ruzstd(
    data: *const u8,
    len: usize,
    out_splats: *mut SubWspAtlasGaussian,
    out_cap_count: usize,
    out_count: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
        atlas_decode_impl(data, len, out_splats, out_cap_count, out_count, true)
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Release a `SubWspAtlasBuffer` returned by `sub_wsp_atlas_encode()` or
/// `sub_wsp_atlas_lod_encode()` and zero its fields.
/// Passing NULL or a zeroed buffer is a safe no-op. Preserves `sub_wsp_last_error()`.
///
/// # Safety
/// If `buf` is non-null and `buf.data` is non-null, `buf` must have been populated by
/// `sub_wsp_atlas_encode()` or `sub_wsp_atlas_lod_encode()` and not already freed.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_atlas_free(buf: *mut SubWspAtlasBuffer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !buf.is_null() {
            // SAFETY: `buf` is non-null and owned by caller.
            let b = unsafe { &mut *buf };
            if !b.data.is_null() {
                // SAFETY: `data`/`len`/`_capacity` came from `Vec` via `sub_wsp_atlas*_encode`.
                unsafe {
                    drop(Vec::from_raw_parts(b.data, b.len, b._capacity));
                }
            }
            b.data = ptr::null_mut();
            b.len = 0;
            b._capacity = 0;
        }
    }));
}

// =========================================================================
// Additive Progressive LOD Streaming (WSAP) FFI exports
// =========================================================================

/// Maximum progressive LOD layers supported in `SubWspAtlasLodInfo`.
pub const SUB_WSP_ATLAS_MAX_LOD_LAYERS: usize = MAX_PROGRESSIVE_LAYERS;

/// Per-layer metadata matching `SubWspAtlasLodLayerInfo` in `sub_windsplat.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubWspAtlasLodLayerInfo {
    pub layer_index: u8,
    pub _reserved: [u8; 3],
    pub byte_offset: u32,
    pub byte_len: u32,
    pub splat_count: u32,
    pub layer_crc32: u32,
}

/// Parsed `WSAP` container metadata matching `SubWspAtlasLodInfo` in `sub_windsplat.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubWspAtlasLodInfo {
    pub version: u8,
    pub layer_count: u8,
    pub flags: u16,
    pub total_splat_count: u32,
    pub total_bytes: u32,
    pub base_flags: u8,
    pub pos_bits: u8,
    pub _reserved: [u8; 2],
    pub header_crc32: u32,
    pub layers: [SubWspAtlasLodLayerInfo; SUB_WSP_ATLAS_MAX_LOD_LAYERS],
}

/// Encode `count` 3DGS Gaussians into a progressive `WSAP` container stored in `*out_buf`.
///
/// # Safety
/// - `splats` must point to `count` readable `SubWspAtlasGaussian` records.
/// - `base_options` may be NULL or point to a valid `SubWspAtlasOptions`.
/// - `layer_fractions` may be NULL when `layer_count == 0`, else readable for `layer_count` floats.
/// - `out_buf` must be aligned, writable, and disjoint from all input buffers.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_atlas_lod_encode(
    splats: *const SubWspAtlasGaussian,
    count: usize,
    base_options: *const SubWspAtlasOptions,
    layer_fractions: *const f32,
    layer_count: usize,
    out_buf: *mut SubWspAtlasBuffer,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if out_buf.is_null() {
            set_last_error("null pointer passed to sub_wsp_atlas_lod_encode");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        let out_size = std::mem::size_of::<SubWspAtlasBuffer>();
        if (out_buf as usize).checked_add(out_size).is_none() {
            set_last_error("buffer range overflows address space");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if !base_options.is_null() {
            let opt_size = std::mem::size_of::<SubWspAtlasOptions>();
            if (base_options as usize).checked_add(opt_size).is_some()
                && ranges_overlap(base_options as usize, opt_size, out_buf as usize, out_size)
            {
                set_last_error("base_options and out_buf must not overlap");
                return SUB_WSP_ERR_INVALID_ARG;
            }
        }
        if !layer_fractions.is_null()
            && layer_count > 0
            && layer_count <= SUB_WSP_ATLAS_MAX_LOD_LAYERS
        {
            let frac_bytes = layer_count * std::mem::size_of::<f32>();
            if (layer_fractions as usize).checked_add(frac_bytes).is_some()
                && ranges_overlap(
                    layer_fractions as usize,
                    frac_bytes,
                    out_buf as usize,
                    out_size,
                )
            {
                set_last_error("layer_fractions and out_buf must not overlap");
                return SUB_WSP_ERR_INVALID_ARG;
            }
        }
        if !splats.is_null() && count > 0 {
            if let Some(input_bytes) =
                count.checked_mul(std::mem::size_of::<SubWspAtlasGaussian>())
            {
                if input_bytes <= isize::MAX as usize
                    && (splats as usize).checked_add(input_bytes).is_some()
                    && ranges_overlap(splats as usize, input_bytes, out_buf as usize, out_size)
                {
                    set_last_error("splats and out_buf must not overlap");
                    return SUB_WSP_ERR_INVALID_ARG;
                }
            }
        }

        // SAFETY: `out_buf` is non-null, aligned, writable, and disjoint from all inputs.
        // Zeroing here guarantees `*out_buf` is zeroed on every non-overlapping error path.
        unsafe {
            out_buf.write(SubWspAtlasBuffer::default());
        }

        if !base_options.is_null()
            && (base_options as usize)
                .checked_add(std::mem::size_of::<SubWspAtlasOptions>())
                .is_none()
        {
            set_last_error("base_options range overflows address space");
            return SUB_WSP_ERR_INVALID_ARG;
        }

        if splats.is_null() {
            set_last_error("null pointer passed to sub_wsp_atlas_lod_encode");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        if layer_fractions.is_null() && layer_count > 0 {
            set_last_error("null layer_fractions with non-zero layer_count");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        if !layer_fractions.is_null()
            && (layer_count == 0 || layer_count > SUB_WSP_ATLAS_MAX_LOD_LAYERS)
        {
            set_last_error("invalid progressive layer_count (expected 1..=8)");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if !layer_fractions.is_null() {
            let frac_bytes = layer_count * std::mem::size_of::<f32>();
            if (layer_fractions as usize).checked_add(frac_bytes).is_none() {
                set_last_error("layer_fractions range overflows address space");
                return SUB_WSP_ERR_INVALID_ARG;
            }
        }
        if count == 0 {
            set_last_error("empty splat array passed to sub_wsp_atlas_lod_encode");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        let Some(input_bytes) = count.checked_mul(std::mem::size_of::<SubWspAtlasGaussian>())
        else {
            set_last_error("splat count overflows byte length");
            return SUB_WSP_ERR_INVALID_ARG;
        };
        if input_bytes > isize::MAX as usize
            || (splats as usize).checked_add(input_bytes).is_none()
        {
            set_last_error("splat array exceeds addressable range");
            return SUB_WSP_ERR_INVALID_ARG;
        }

        let base_opts = if base_options.is_null() {
            AtlasOptions::default()
        } else {
            // SAFETY: `base_options` is non-null and readable for `SubWspAtlasOptions`.
            let c_opts = unsafe { &*base_options };
            match AtlasOptions::try_from(c_opts) {
                Ok(o) => o,
                Err(msg) => {
                    set_last_error(msg);
                    return SUB_WSP_ERR_INVALID_ARG;
                }
            }
        };

        let prog_opts = if layer_fractions.is_null() {
            ProgressiveAtlasOptions {
                base_options: base_opts,
                ..ProgressiveAtlasOptions::default()
            }
        } else {
            // SAFETY: `layer_fractions` is non-null and readable for `layer_count` elements.
            let fracs = unsafe { std::slice::from_raw_parts(layer_fractions, layer_count) };
            ProgressiveAtlasOptions {
                layer_fractions: fracs.to_vec(),
                base_options: base_opts,
            }
        };

        // SAFETY: `splats` is non-null and readable for `count` elements.
        let c_slice = unsafe { std::slice::from_raw_parts(splats, count) };
        let rust_splats: Vec<Gaussian3D> = c_slice.iter().map(Gaussian3D::from).collect();

        let encoded_res = match prog_opts.base_options.plane_codec {
            PlaneCodec::Zstd => {
                #[cfg(feature = "zstd")]
                {
                    encode_progressive_atlas(&rust_splats, &prog_opts)
                }
                #[cfg(not(feature = "zstd"))]
                {
                    set_last_error("zstd encoder backend not enabled at compile time");
                    return SUB_WSP_ERR_UNSUPPORTED;
                }
            }
            PlaneCodec::Rans | PlaneCodec::Raw => {
                encode_progressive_atlas_no_zstd(&rust_splats, &prog_opts)
            }
        };

        match encoded_res {
            Ok((mut bytes, _info)) => {
                let ptr = bytes.as_mut_ptr();
                let len = bytes.len();
                let cap = bytes.capacity();
                std::mem::forget(bytes);
                // SAFETY: `out_buf` is non-null, aligned, and disjoint from all inputs.
                unsafe {
                    out_buf.write(SubWspAtlasBuffer {
                        data: ptr,
                        len,
                        _capacity: cap,
                    });
                }
                SUB_WSP_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                SUB_WSP_ERR_CODEC
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Parse and validate a `WSAP` progressive container header and layer table.
///
/// # Safety
/// - `data` must point to `len` readable bytes.
/// - `out_info` must be aligned, writable, and disjoint from `data`.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_atlas_lod_info(
    data: *const u8,
    len: usize,
    out_info: *mut SubWspAtlasLodInfo,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if data.is_null() || out_info.is_null() {
            set_last_error("null pointer passed to sub_wsp_atlas_lod_info");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        if len == 0 || len > isize::MAX as usize {
            set_last_error("invalid WSAP buffer length");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if (data as usize).checked_add(len).is_none()
            || (out_info as usize)
                .checked_add(std::mem::size_of::<SubWspAtlasLodInfo>())
                .is_none()
        {
            set_last_error("buffer range overflows address space");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if ranges_overlap(
            data as usize,
            len,
            out_info as usize,
            std::mem::size_of::<SubWspAtlasLodInfo>(),
        ) {
            set_last_error("data and out_info must not overlap");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        // SAFETY: `data` is non-null and readable for `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        match read_progressive_header(bytes) {
            Ok(h) => {
                let mut c_info = SubWspAtlasLodInfo {
                    version: h.version,
                    layer_count: h.layer_count,
                    flags: h.flags,
                    total_splat_count: h.total_splat_count,
                    total_bytes: h.total_bytes,
                    base_flags: h.base_flags,
                    pos_bits: h.pos_bits,
                    _reserved: [0; 2],
                    header_crc32: h.header_crc32,
                    layers: [SubWspAtlasLodLayerInfo::default(); SUB_WSP_ATLAS_MAX_LOD_LAYERS],
                };
                for (dst, src) in c_info.layers.iter_mut().zip(h.layers.iter()) {
                    *dst = SubWspAtlasLodLayerInfo {
                        layer_index: src.layer_index,
                        _reserved: [0; 3],
                        byte_offset: src.byte_offset,
                        byte_len: src.byte_len,
                        splat_count: src.splat_count,
                        layer_crc32: src.layer_crc32,
                    };
                }
                // SAFETY: `out_info` is non-null, aligned, writable, and disjoint from `data`.
                unsafe {
                    out_info.write(c_info);
                }
                SUB_WSP_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                SUB_WSP_ERR_CODEC
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Validate CRC-32C and extract a zero-copy pointer + length for embedded `WSA1` layer
/// `layer_index` inside `data[..len]`.
///
/// # Safety
/// - `data` must point to `len` readable bytes.
/// - `out_layer_ptr` and `out_layer_len` must be aligned, writable, and mutually disjoint from
///   each other and from `data`.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_atlas_lod_extract_layer(
    data: *const u8,
    len: usize,
    layer_index: u32,
    out_layer_ptr: *mut *const u8,
    out_layer_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if data.is_null() || out_layer_ptr.is_null() || out_layer_len.is_null() {
            set_last_error("null pointer passed to sub_wsp_atlas_lod_extract_layer");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        if len == 0 || len > isize::MAX as usize {
            set_last_error("invalid WSAP buffer length");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        let ptr_sz = std::mem::size_of::<*const u8>();
        let len_sz = std::mem::size_of::<usize>();
        if (data as usize).checked_add(len).is_none()
            || (out_layer_ptr as usize).checked_add(ptr_sz).is_none()
            || (out_layer_len as usize).checked_add(len_sz).is_none()
        {
            set_last_error("buffer range overflows address space");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if ranges_overlap(data as usize, len, out_layer_ptr as usize, ptr_sz)
            || ranges_overlap(data as usize, len, out_layer_len as usize, len_sz)
            || ranges_overlap(
                out_layer_ptr as usize,
                ptr_sz,
                out_layer_len as usize,
                len_sz,
            )
        {
            set_last_error("overlapping pointers passed to sub_wsp_atlas_lod_extract_layer");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        // SAFETY: `data` is non-null and readable for `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        match extract_progressive_layer(bytes, layer_index as usize) {
            Ok(slice) => {
                // SAFETY: `out_layer_ptr` and `out_layer_len` are non-null, aligned, and disjoint.
                unsafe {
                    out_layer_ptr.write(slice.as_ptr());
                    out_layer_len.write(slice.len());
                }
                SUB_WSP_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                SUB_WSP_ERR_CODEC
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}
