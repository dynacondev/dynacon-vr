//! Icon loading for the DynaconVR server, as a C ABI (see dcvr_icons.h).
//!
//! Replaces the libpng + libarchive debs: `png` handles all PNG encode/decode
//! and `zip` reads Steam icon packs. The ICO/BMP-in-ICO decoders are a faithful
//! port of the previous C++ implementation (including its quirks, e.g. 16bpp
//! frames are treated as palette-indexed), so icon payloads stay identical.
//!
//! The SVG path stays in C++ (resvg via //third_party/resvg:c_api); this crate
//! exposes `dcvr_icons_encode_png` so that path does not need libpng either.

use std::collections::HashMap;
use std::ffi::{c_char, CString};
use std::io::Cursor;
use std::sync::Mutex;

mod ico;
mod zipload;

/// A decoded icon, normalized to PNG bytes (the IPC payload shape).
pub struct Icon {
    pub width: u32,
    pub height: u32,
    pub bpp: u32,
    pub png: Vec<u8>,
}

/// The last failure message, for `dcvr_icons_last_error`. C++ callers fold it
/// into their exception text.
static LAST_ERROR: Mutex<Option<CString>> = Mutex::new(None);

fn set_error(msg: String) {
    *LAST_ERROR.lock().unwrap() = CString::new(msg).ok();
}

/// Output buffers handed to C live here until `dcvr_icons_free`; keying by
/// pointer keeps the free call a plain pointer (no length/allocator contract).
static LIVE_BUFFERS: Mutex<Option<HashMap<usize, Vec<u8>>>> = Mutex::new(None);

fn hand_off(buf: Vec<u8>) -> (*mut u8, usize) {
    let mut live = LIVE_BUFFERS.lock().unwrap();
    let live = live.get_or_insert_with(HashMap::new);
    let ptr = buf.as_ptr() as usize;
    let len = buf.len();
    live.insert(ptr, buf);
    (ptr as *mut u8, len)
}

/// Loads the best icon (highest bpp, then largest area — the ranking the old
/// C++ consumer performed) from ICO / ZIP / PNG data.
pub fn best_icon_png(data: &[u8]) -> Result<Icon, String> {
    // First loader that does not fail wins (matching the old try/catch
    // chain); a loader may legitimately produce zero icons.
    let icons = match ico::load(data) {
        Ok(icons) => icons,
        Err(e) => {
            match zipload::load(data) {
                Ok(icons) => icons,
                Err(e2) => {
                    match load_png(data) {
                        Ok(icons) => icons,
                        Err(_) => return Err(format!("{e}; {e2}")),
                    }
                }
            }
        }
    };

    if icons.is_empty() {
        return Err("no decodable icons found".to_string());
    }

    // First maximum wins, like std::ranges::max.
    let mut best_idx = 0;
    for (idx, icon) in icons.iter().enumerate().skip(1) {
        let best = &icons[best_idx];
        if (icon.bpp, icon.width * icon.height) > (best.bpp, best.width * best.height) {
            best_idx = idx;
        }
    }
    let mut icons = icons;
    Ok(icons.swap_remove(best_idx))
}

/// Validates a PNG fully (decodes all pixels) and returns its dimensions; the
/// original bytes are the payload, like the old libpng simplified-API probe.
fn png_probe(data: &[u8]) -> Result<(u32, u32), String> {
    let decoder = png::Decoder::new(Cursor::new(data));
    let mut reader = decoder.read_info().map_err(|e| format!("invalid PNG: {e}"))?;
    let (width, height) = (reader.info().width, reader.info().height);
    let mut pixels = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    reader.next_frame(&mut pixels).map_err(|e| format!("invalid PNG: {e}"))?;
    Ok((width, height))
}

/// A plain PNG file: keep the original bytes.
fn load_png(data: &[u8]) -> Result<Vec<Icon>, String> {
    let (width, height) = png_probe(data)?;
    Ok(vec![Icon { width, height, bpp: 32, png: data.to_vec() }])
}

/// Encodes straight-alpha RGBA8888 pixels as PNG (the resvg SVG path's
/// replacement for libpng's png_image_write_to_memory).
pub fn encode_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let expected = width as usize * height as usize * 4;
    if rgba.len() != expected {
        return Err(format!("pixel buffer is {} bytes, expected {expected}", rgba.len()));
    }

    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| format!("PNG header: {e}"))?;
    writer.write_image_data(rgba).map_err(|e| format!("PNG data: {e}"))?;
    writer.finish().map_err(|e| format!("PNG finish: {e}"))?;
    Ok(out)
}

// --- C ABI ---

/// # Safety
/// `data` must be valid for reads of `data_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn dcvr_icons_best_png(
    data: *const u8,
    data_len: usize,
    width: *mut u32,
    height: *mut u32,
    bpp: *mut u32,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let data = std::slice::from_raw_parts(data, data_len);
    match best_icon_png(data) {
        Ok(icon) => {
            let (ptr, len) = hand_off(icon.png);
            *width = icon.width;
            *height = icon.height;
            *bpp = icon.bpp;
            *out = ptr;
            *out_len = len;
            0
        }
        Err(e) => {
            set_error(e);
            1
        }
    }
}

/// # Safety
/// `rgba` must be valid for reads of width*height*4 bytes.
#[no_mangle]
pub unsafe extern "C" fn dcvr_icons_encode_png(
    width: u32,
    height: u32,
    rgba: *const u8,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let rgba = std::slice::from_raw_parts(rgba, width as usize * height as usize * 4);
    match encode_png_rgba(width, height, rgba) {
        Ok(png) => {
            let (ptr, len) = hand_off(png);
            *out = ptr;
            *out_len = len;
            0
        }
        Err(e) => {
            set_error(e);
            1
        }
    }
}

#[no_mangle]
pub extern "C" fn dcvr_icons_last_error() -> *const c_char {
    match LAST_ERROR.lock().unwrap().as_ref() {
        // Leaked on purpose? No: hand out a pointer into the boxed CString
        // kept alive by LAST_ERROR until the next error replaces it.
        Some(msg) => msg.as_ptr(),
        None => b"\0".as_ptr() as *const c_char,
    }
}

/// # Safety
/// `buf` must have been returned by this crate and not freed yet.
#[no_mangle]
pub unsafe extern "C" fn dcvr_icons_free(buf: *mut u8) {
    if buf.is_null() {
        return;
    }
    if let Some(live) = LIVE_BUFFERS.lock().unwrap().as_mut() {
        live.remove(&(buf as usize));
    }
}
