//! OpenCV-compatible `INTER_LINEAR` and `INTER_CUBIC` image resizing.
//!
//! Uses OpenCV's half-pixel center mapping `((dx + 0.5) * scale - 0.5)`,
//! 11-bit fixed-point weights (`INTER_RESIZE_COEF_BITS = 11`, scale 2048),
//! and `FixedPtCast<int, uchar, 22>` rounding without antialiasing.

use image::{GrayImage, RgbImage};

use super::error::{ImgOpsError, validate_raw_image};

const COEF_BITS: i32 = 11;
const COEF_SCALE: f32 = (1 << COEF_BITS) as f32;
const SHIFT_TOTAL: i32 = COEF_BITS * 2;
const SHIFT_ROUND: i64 = 1 << (SHIFT_TOTAL - 1);
const CUBIC_A: f32 = -0.75;

#[derive(Clone, Copy)]
struct LinearTap {
    i0: usize,
    i1: usize,
    w0: i32,
    w1: i32,
}

#[derive(Clone, Copy)]
struct CubicTap {
    idx: [usize; 4],
    w: [i32; 4],
}

/// Computes OpenCV output dimensions for `(fx, fy)` using `round_ties_even`.
pub fn scaled_dims(src_w: u32, src_h: u32, fx: f64, fy: f64) -> Result<(u32, u32), ImgOpsError> {
    if src_w == 0 || src_h == 0 {
        return Err(ImgOpsError::InvalidDimensions {
            width: src_w,
            height: src_h,
            channels: 1,
        });
    }
    if !fx.is_finite() || !fy.is_finite() || fx <= 0.0 || fy <= 0.0 {
        return Err(ImgOpsError::InvalidScale { fx, fy });
    }
    let dw = (f64::from(src_w) * fx).round_ties_even();
    let dh = (f64::from(src_h) * fy).round_ties_even();
    if dw < 1.0 || dh < 1.0 || dw > f64::from(u32::MAX) || dh > f64::from(u32::MAX) {
        return Err(ImgOpsError::InvalidScale { fx, fy });
    }
    Ok((dw as u32, dh as u32))
}

fn build_linear_taps(src_len: usize, dst_len: usize, scale: f64) -> Vec<LinearTap> {
    let max_idx = src_len as i32 - 1;
    (0..dst_len)
        .map(|d| {
            let fx = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let mut sx = fx.floor() as i32;
            let mut frac = fx - sx as f32;
            if sx < 0 {
                frac = 0.0;
                sx = 0;
            }
            if sx >= max_idx {
                frac = 0.0;
                sx = max_idx;
            }
            let i0 = sx as usize;
            let i1 = (i0 + 1).min(src_len - 1);
            let w0 = ((1.0_f32 - frac) * COEF_SCALE).round_ties_even() as i32;
            let w1 = (frac * COEF_SCALE).round_ties_even() as i32;
            LinearTap { i0, i1, w0, w1 }
        })
        .collect()
}

fn cubic_coeffs(x: f32) -> [f32; 4] {
    let c0 = ((CUBIC_A * (x + 1.0) - 5.0 * CUBIC_A) * (x + 1.0) + 8.0 * CUBIC_A) * (x + 1.0)
        - 4.0 * CUBIC_A;
    let c1 = ((CUBIC_A + 2.0) * x - (CUBIC_A + 3.0)) * x * x + 1.0;
    let c2 = ((CUBIC_A + 2.0) * (1.0 - x) - (CUBIC_A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    let c3 = 1.0_f32 - c0 - c1 - c2;
    [c0, c1, c2, c3]
}

fn build_cubic_taps(src_len: usize, dst_len: usize, scale: f64) -> Vec<CubicTap> {
    let max_idx = src_len as i32 - 1;
    (0..dst_len)
        .map(|d| {
            let fx = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let sx = fx.floor() as i32;
            let c = cubic_coeffs(fx - sx as f32);
            let idx = [
                (sx - 1).clamp(0, max_idx) as usize,
                sx.clamp(0, max_idx) as usize,
                (sx + 1).clamp(0, max_idx) as usize,
                (sx + 2).clamp(0, max_idx) as usize,
            ];
            let w = c.map(|v| (v * COEF_SCALE).round_ties_even() as i32);
            CubicTap { idx, w }
        })
        .collect()
}

fn hpass_linear(src_row: &[u8], channels: usize, x_taps: &[LinearTap], dst_row: &mut [i32]) {
    for (dx, tap) in x_taps.iter().enumerate() {
        let p0 = tap.i0 * channels;
        let p1 = tap.i1 * channels;
        let out = dx * channels;
        for c in 0..channels {
            dst_row[out + c] =
                i32::from(src_row[p0 + c]) * tap.w0 + i32::from(src_row[p1 + c]) * tap.w1;
        }
    }
}

fn hpass_cubic(src_row: &[u8], channels: usize, x_taps: &[CubicTap], dst_row: &mut [i32]) {
    for (dx, tap) in x_taps.iter().enumerate() {
        let out = dx * channels;
        for c in 0..channels {
            let mut sum = 0_i32;
            for k in 0..4 {
                sum += i32::from(src_row[tap.idx[k] * channels + c]) * tap.w[k];
            }
            dst_row[out + c] = sum;
        }
    }
}

#[inline]
fn fixed_to_u8(val: i64) -> u8 {
    ((val + SHIFT_ROUND) >> SHIFT_TOTAL).clamp(0, 255) as u8
}

#[derive(Clone, Copy)]
struct ResizeSpec {
    src_w: usize,
    src_h: usize,
    channels: usize,
    dst_w: usize,
    dst_h: usize,
    inv_scale_x: f64,
    inv_scale_y: f64,
}

fn dsize_spec(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    dst_w: u32,
    dst_h: u32,
) -> Result<ResizeSpec, ImgOpsError> {
    validate_raw_image(src, src_w, src_h, channels)?;
    if dst_w == 0 || dst_h == 0 {
        return Err(ImgOpsError::InvalidDimensions {
            width: dst_w,
            height: dst_h,
            channels,
        });
    }
    Ok(ResizeSpec {
        src_w: src_w as usize,
        src_h: src_h as usize,
        channels,
        dst_w: dst_w as usize,
        dst_h: dst_h as usize,
        inv_scale_x: f64::from(dst_w) / f64::from(src_w),
        inv_scale_y: f64::from(dst_h) / f64::from(src_h),
    })
}

fn scale_spec(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    fx: f64,
    fy: f64,
) -> Result<(u32, u32, ResizeSpec), ImgOpsError> {
    validate_raw_image(src, src_w, src_h, channels)?;
    let (dst_w, dst_h) = scaled_dims(src_w, src_h, fx, fy)?;
    let spec = ResizeSpec {
        src_w: src_w as usize,
        src_h: src_h as usize,
        channels,
        dst_w: dst_w as usize,
        dst_h: dst_h as usize,
        inv_scale_x: fx,
        inv_scale_y: fy,
    };
    Ok((dst_w, dst_h, spec))
}

fn resize_linear_inner(src: &[u8], spec: ResizeSpec) -> Vec<u8> {
    let x_taps = build_linear_taps(spec.src_w, spec.dst_w, 1.0 / spec.inv_scale_x);
    let y_taps = build_linear_taps(spec.src_h, spec.dst_h, 1.0 / spec.inv_scale_y);
    let row_elems = spec.dst_w * spec.channels;
    let src_stride = spec.src_w * spec.channels;
    let mut row0 = vec![0_i32; row_elems];
    let mut row1 = vec![0_i32; row_elems];
    let mut out = vec![0_u8; spec.dst_h * row_elems];
    for (dy, yt) in y_taps.iter().enumerate() {
        let s0 = yt.i0 * src_stride;
        let s1 = yt.i1 * src_stride;
        hpass_linear(&src[s0..s0 + src_stride], spec.channels, &x_taps, &mut row0);
        hpass_linear(&src[s1..s1 + src_stride], spec.channels, &x_taps, &mut row1);
        let dst_slice = &mut out[dy * row_elems..(dy + 1) * row_elems];
        for i in 0..row_elems {
            let val = i64::from(row0[i]) * i64::from(yt.w0) + i64::from(row1[i]) * i64::from(yt.w1);
            dst_slice[i] = fixed_to_u8(val);
        }
    }
    out
}

fn resize_cubic_inner(src: &[u8], spec: ResizeSpec) -> Vec<u8> {
    let x_taps = build_cubic_taps(spec.src_w, spec.dst_w, 1.0 / spec.inv_scale_x);
    let y_taps = build_cubic_taps(spec.src_h, spec.dst_h, 1.0 / spec.inv_scale_y);
    let row_elems = spec.dst_w * spec.channels;
    let src_stride = spec.src_w * spec.channels;
    let mut rows = vec![vec![0_i32; row_elems]; 4];
    let mut out = vec![0_u8; spec.dst_h * row_elems];
    for (dy, yt) in y_taps.iter().enumerate() {
        for k in 0..4 {
            let s = yt.idx[k] * src_stride;
            hpass_cubic(
                &src[s..s + src_stride],
                spec.channels,
                &x_taps,
                &mut rows[k],
            );
        }
        let dst_slice = &mut out[dy * row_elems..(dy + 1) * row_elems];
        for i in 0..row_elems {
            let mut val = 0_i64;
            for k in 0..4 {
                val += i64::from(rows[k][i]) * i64::from(yt.w[k]);
            }
            dst_slice[i] = fixed_to_u8(val);
        }
    }
    out
}

/// Resizes an interleaved row-major `u8` image to `(dst_w, dst_h)` using `INTER_LINEAR`.
pub fn resize_linear(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>, ImgOpsError> {
    let spec = dsize_spec(src, src_w, src_h, channels, dst_w, dst_h)?;
    Ok(resize_linear_inner(src, spec))
}

/// Resizes an interleaved row-major `u8` image by `(fx, fy)` using `INTER_LINEAR`.
pub fn resize_linear_scale(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    fx: f64,
    fy: f64,
) -> Result<(u32, u32, Vec<u8>), ImgOpsError> {
    let (dst_w, dst_h, spec) = scale_spec(src, src_w, src_h, channels, fx, fy)?;
    Ok((dst_w, dst_h, resize_linear_inner(src, spec)))
}

/// Resizes an interleaved row-major `u8` image to `(dst_w, dst_h)` using `INTER_CUBIC` (`a=-0.75`).
pub fn resize_cubic(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>, ImgOpsError> {
    let spec = dsize_spec(src, src_w, src_h, channels, dst_w, dst_h)?;
    Ok(resize_cubic_inner(src, spec))
}

/// Resizes an interleaved row-major `u8` image by `(fx, fy)` using `INTER_CUBIC` (`a=-0.75`).
pub fn resize_cubic_scale(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    fx: f64,
    fy: f64,
) -> Result<(u32, u32, Vec<u8>), ImgOpsError> {
    let (dst_w, dst_h, spec) = scale_spec(src, src_w, src_h, channels, fx, fy)?;
    Ok((dst_w, dst_h, resize_cubic_inner(src, spec)))
}

/// Resizes an `RgbImage` to `(dst_w, dst_h)` using `INTER_LINEAR`.
pub fn resize_linear_rgb(src: &RgbImage, dst_w: u32, dst_h: u32) -> Result<RgbImage, ImgOpsError> {
    let data = resize_linear(src.as_raw(), src.width(), src.height(), 3, dst_w, dst_h)?;
    RgbImage::from_raw(dst_w, dst_h, data).ok_or(ImgOpsError::InvalidDimensions {
        width: dst_w,
        height: dst_h,
        channels: 3,
    })
}

/// Resizes a `GrayImage` to `(dst_w, dst_h)` using `INTER_LINEAR`.
pub fn resize_linear_gray(
    src: &GrayImage,
    dst_w: u32,
    dst_h: u32,
) -> Result<GrayImage, ImgOpsError> {
    let data = resize_linear(src.as_raw(), src.width(), src.height(), 1, dst_w, dst_h)?;
    GrayImage::from_raw(dst_w, dst_h, data).ok_or(ImgOpsError::InvalidDimensions {
        width: dst_w,
        height: dst_h,
        channels: 1,
    })
}

/// Resizes an `RgbImage` to `(dst_w, dst_h)` using `INTER_CUBIC`.
pub fn resize_cubic_rgb(src: &RgbImage, dst_w: u32, dst_h: u32) -> Result<RgbImage, ImgOpsError> {
    let data = resize_cubic(src.as_raw(), src.width(), src.height(), 3, dst_w, dst_h)?;
    RgbImage::from_raw(dst_w, dst_h, data).ok_or(ImgOpsError::InvalidDimensions {
        width: dst_w,
        height: dst_h,
        channels: 3,
    })
}

/// Resizes an `RgbImage` by `(fx, fy)` using `INTER_CUBIC`.
pub fn resize_cubic_rgb_scale(src: &RgbImage, fx: f64, fy: f64) -> Result<RgbImage, ImgOpsError> {
    let (dst_w, dst_h, data) =
        resize_cubic_scale(src.as_raw(), src.width(), src.height(), 3, fx, fy)?;
    RgbImage::from_raw(dst_w, dst_h, data).ok_or(ImgOpsError::InvalidDimensions {
        width: dst_w,
        height: dst_h,
        channels: 3,
    })
}

/// Resizes a `GrayImage` to `(dst_w, dst_h)` using `INTER_CUBIC`.
pub fn resize_cubic_gray(
    src: &GrayImage,
    dst_w: u32,
    dst_h: u32,
) -> Result<GrayImage, ImgOpsError> {
    let data = resize_cubic(src.as_raw(), src.width(), src.height(), 1, dst_w, dst_h)?;
    GrayImage::from_raw(dst_w, dst_h, data).ok_or(ImgOpsError::InvalidDimensions {
        width: dst_w,
        height: dst_h,
        channels: 1,
    })
}
