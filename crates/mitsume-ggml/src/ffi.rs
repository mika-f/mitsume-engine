//! Cross-platform C API for embedding the full-parity `mitsume-v1` ggml runtime
//! in Windows (TSF) and Linux (fcitx5 / IBus) input methods.

use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr;

use crate::{DeviceMode, GgmlRuntime, QuantMode, RuntimeOptions};

#[repr(C)]
pub struct MitsumeGgmlConfig {
    pub model_dir: *const libc::c_char,
    /// 0 = auto (best GPU if available, else CPU), 1 = force CPU, 2 = force GPU
    pub device_mode: i32,
    /// -1 = default (Q8_0), 0 = Q4_0, 1 = Q4_K, 2 = Q8_0, 3 = F16, 4 = Q4_1, 5 = Q5_K, 6 = Q6_K
    pub lm_quant: i32,
    /// 0 = auto thread count
    pub n_threads: i32,
}

#[repr(C)]
pub struct MitsumeGgmlCandidate {
    pub text: *mut libc::c_char,
    pub score: f32,
    pub english: bool,
    pub user: bool,
}

#[repr(C)]
pub struct MitsumeGgmlCandidateList {
    pub items: *mut MitsumeGgmlCandidate,
    pub count: usize,
}

#[no_mangle]
pub extern "C" fn mitsume_ggml_open(cfg: *const MitsumeGgmlConfig) -> *mut GgmlRuntime {
    if cfg.is_null() {
        return ptr::null_mut();
    }
    let cfg = unsafe { &*cfg };
    if cfg.model_dir.is_null() {
        return ptr::null_mut();
    }
    let Ok(dir) = unsafe { CStr::from_ptr(cfg.model_dir) }.to_str() else {
        return ptr::null_mut();
    };
    let mut opts = RuntimeOptions::default();
    opts.device = match cfg.device_mode {
        1 => DeviceMode::Cpu,
        2 => DeviceMode::Gpu,
        _ => DeviceMode::Auto,
    };
    opts.lm_quant = match cfg.lm_quant {
        0 => QuantMode::Q4_0,
        1 => QuantMode::Q4K,
        2 => QuantMode::Q8_0,
        3 => QuantMode::F16,
        4 => QuantMode::Q4_1,
        5 => QuantMode::Q5K,
        6 => QuantMode::Q6K,
        _ => QuantMode::Q8_0,
    };
    opts.n_threads = cfg.n_threads;
    match GgmlRuntime::open(Path::new(dir), opts) {
        Ok(rt) => Box::into_raw(Box::new(rt)),
        Err(e) => {
            eprintln!("mitsume_ggml_open failed: {e}");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn mitsume_ggml_close(rt: *mut GgmlRuntime) {
    if !rt.is_null() {
        unsafe { drop(Box::from_raw(rt)) };
    }
}

#[no_mangle]
pub extern "C" fn mitsume_ggml_prefill_context(rt: *mut GgmlRuntime, context: *const libc::c_char) {
    if rt.is_null() || context.is_null() {
        return;
    }
    let rt = unsafe { &mut *rt };
    if let Ok(ctx) = unsafe { CStr::from_ptr(context) }.to_str() {
        rt.prefill_context(ctx);
    }
}

#[no_mangle]
pub extern "C" fn mitsume_ggml_clear_cache(rt: *mut GgmlRuntime) {
    if !rt.is_null() {
        unsafe { (&mut *rt).clear_cache() };
    }
}

#[no_mangle]
pub extern "C" fn mitsume_ggml_reset_live(rt: *mut GgmlRuntime) {
    if !rt.is_null() {
        unsafe { (&mut *rt).reset_live_window() };
    }
}

fn fill_candidate_list(cands: Vec<mitsume_core::Candidate>, out: *mut MitsumeGgmlCandidateList) {
    let mut vec: Vec<MitsumeGgmlCandidate> = cands
        .into_iter()
        .map(|c| MitsumeGgmlCandidate {
            text: CString::new(c.text).unwrap_or_default().into_raw(),
            score: c.score,
            english: c.english,
            user: c.user,
        })
        .collect();
    let count = vec.len();
    let items = vec.as_mut_ptr();
    std::mem::forget(vec);
    unsafe {
        (*out).items = items;
        (*out).count = count;
    }
}

#[no_mangle]
pub extern "C" fn mitsume_ggml_convert(
    rt: *mut GgmlRuntime,
    context: *const libc::c_char,
    reading: *const libc::c_char,
    limit: u32,
    out: *mut MitsumeGgmlCandidateList,
) -> i32 {
    if rt.is_null() || reading.is_null() || out.is_null() {
        return -1;
    }
    let rt = unsafe { &mut *rt };
    let ctx_str = if context.is_null() {
        ""
    } else {
        match unsafe { CStr::from_ptr(context) }.to_str() {
            Ok(s) => s,
            Err(_) => return -2,
        }
    };
    let read_str = match unsafe { CStr::from_ptr(reading) }.to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    match rt.convert(ctx_str, read_str, limit.max(1) as usize) {
        Ok((cands, _)) => {
            fill_candidate_list(cands, out);
            0
        }
        Err(_) => -3,
    }
}

#[no_mangle]
pub extern "C" fn mitsume_ggml_convert_live(
    rt: *mut GgmlRuntime,
    context: *const libc::c_char,
    reading: *const libc::c_char,
    limit: u32,
    out: *mut MitsumeGgmlCandidateList,
) -> i32 {
    if rt.is_null() || reading.is_null() || out.is_null() {
        return -1;
    }
    let rt = unsafe { &mut *rt };
    let ctx_str = if context.is_null() {
        ""
    } else {
        match unsafe { CStr::from_ptr(context) }.to_str() {
            Ok(s) => s,
            Err(_) => return -2,
        }
    };
    let read_str = match unsafe { CStr::from_ptr(reading) }.to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    match rt.convert_live(ctx_str, read_str, limit.max(1) as usize) {
        Ok(cands) => {
            fill_candidate_list(cands, out);
            0
        }
        Err(_) => -3,
    }
}

#[no_mangle]
pub extern "C" fn mitsume_ggml_candidate_list_free(list: *mut MitsumeGgmlCandidateList) {
    if list.is_null() {
        return;
    }
    unsafe {
        let count = (*list).count;
        let items = (*list).items;
        if !items.is_null() {
            let vec = Vec::from_raw_parts(items, count, count);
            for c in vec {
                if !c.text.is_null() {
                    drop(CString::from_raw(c.text));
                }
            }
        }
        (*list).items = ptr::null_mut();
        (*list).count = 0;
    }
}
