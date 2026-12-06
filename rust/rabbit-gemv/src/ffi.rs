//! Thin, paranoid C ABI for optional acceleration.
//!
//! All panics are caught. Pointers are validated before `from_raw_parts`.
//! C owns all buffers; Rust only borrows for the duration of the call.

use crate::{gemv_f32, gemv_int4_grouped};
use std::panic::{self, AssertUnwindSafe};

/// Bump when the C ABI changes incompatibly.
pub const RABBIT_RUST_ABI_VERSION: u32 = 1;

pub const RABBIT_RUST_OK: i32 = 0;
pub const RABBIT_RUST_ERR_NULL: i32 = -1;
pub const RABBIT_RUST_ERR_DIM: i32 = -2;
pub const RABBIT_RUST_ERR_LEN: i32 = -3;
pub const RABBIT_RUST_ERR_OVERFLOW: i32 = -4;
pub const RABBIT_RUST_ERR_PANIC: i32 = -5;

#[no_mangle]
pub extern "C" fn rabbit_rust_abi_version() -> u32 {
    RABBIT_RUST_ABI_VERSION
}

/// Optional int4-grouped GEMV. Layout matches C `rabbit_gemv_int4_grouped`.
///
/// Returns 0 on success, negative error code otherwise. Never aborts.
///
/// # Safety
///
/// C must ensure:
/// - `w` points to at least `w_len` bytes (or is null only if w_len==0)
/// - `x` / `y` are valid for the given lengths when non-null
/// - `x` and `y` do not alias in a way that breaks disjoint row writes to `y`
/// - buffers remain valid for the duration of the call
#[no_mangle]
pub unsafe extern "C" fn rabbit_rust_gemv_int4_grouped(
    w: *const u8,
    w_len: usize,
    x: *const f32,
    x_len: usize,
    y: *mut f32,
    y_len: usize,
    out_dim: i32,
    in_dim: i32,
) -> i32 {
    if out_dim <= 0 || in_dim <= 0 {
        return RABBIT_RUST_ERR_DIM;
    }
    let out_dim = out_dim as usize;
    let in_dim = in_dim as usize;

    let n = match out_dim.checked_mul(in_dim) {
        Some(v) => v,
        None => return RABBIT_RUST_ERR_OVERFLOW,
    };

    if x.is_null() || y.is_null() || (w.is_null() && w_len > 0) {
        return RABBIT_RUST_ERR_NULL;
    }
    if x_len < in_dim || y_len < out_dim {
        return RABBIT_RUST_ERR_LEN;
    }
    // Minimum header for grouped blob; deeper checks happen in safe code.
    if w_len < 4 && n > 0 {
        return RABBIT_RUST_ERR_LEN;
    }

    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        let w_s = std::slice::from_raw_parts(w, w_len);
        let x_s = std::slice::from_raw_parts(x, in_dim);
        let y_s = std::slice::from_raw_parts_mut(y, out_dim);
        gemv_int4_grouped(w_s, x_s, y_s, out_dim, in_dim);
        RABBIT_RUST_OK
    }));

    match result {
        Ok(code) => code,
        Err(_) => RABBIT_RUST_ERR_PANIC,
    }
}

/// Optional dense f32 GEMV (row-major W).
///
/// # Safety
/// Same ownership rules as `rabbit_rust_gemv_int4_grouped`.
#[no_mangle]
pub unsafe extern "C" fn rabbit_rust_gemv_f32(
    w: *const f32,
    w_len: usize,
    x: *const f32,
    x_len: usize,
    y: *mut f32,
    y_len: usize,
    out_dim: i32,
    in_dim: i32,
) -> i32 {
    if out_dim <= 0 || in_dim <= 0 {
        return RABBIT_RUST_ERR_DIM;
    }
    let out_dim = out_dim as usize;
    let in_dim = in_dim as usize;

    let need_w = match out_dim.checked_mul(in_dim) {
        Some(v) => v,
        None => return RABBIT_RUST_ERR_OVERFLOW,
    };

    if w.is_null() || x.is_null() || y.is_null() {
        return RABBIT_RUST_ERR_NULL;
    }
    if w_len < need_w || x_len < in_dim || y_len < out_dim {
        return RABBIT_RUST_ERR_LEN;
    }

    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        let w_s = std::slice::from_raw_parts(w, need_w);
        let x_s = std::slice::from_raw_parts(x, in_dim);
        let y_s = std::slice::from_raw_parts_mut(y, out_dim);
        gemv_f32(w_s, x_s, y_s, out_dim, in_dim);
        RABBIT_RUST_OK
    }));

    match result {
        Ok(code) => code,
        Err(_) => RABBIT_RUST_ERR_PANIC,
    }
}
