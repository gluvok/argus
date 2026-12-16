//! carotene (OpenCV's `tegra_hal`) 1-channel `INTER_LINEAR`, the HAL after KleidiCV.
//!
//! Source: `hal/carotene/src/resize.cpp` and `hal/carotene/hal/tegra_hal.hpp` (`TEGRA_RESIZE`)
//! of OpenCV 5.1.0. `resizeLinearOpenCVchan<1>` blends rows first with 7-bit weights and
//! `vrshrn #7`, then columns the same way; `downsample_bilinear_8uc1` uses 11-bit weights and
//! the `>> 4`, `vqdmulh`, `>> 1`, `vqrshrun #2` chain. Positions are single-precision; which
//! of them GCC fused into FMAs was settled against cv2 on random sizes and the golden cases.

use super::ResizeRequest;

const ROW_WEIGHT_ONE: u16 = 128;
const DOWN_WEIGHT_BITS: i32 = 11;
const DOWN_WEIGHT_ONE: i32 = 1 << DOWN_WEIGHT_BITS;
const MIN_SIDE: usize = 8;
const DOWNSAMPLE_MIN_SRC_WIDTH: usize = 16;
const SIZE_SLACK: f64 = 0.1;

/// Lower index, upper index and the lower index's weight.
#[derive(Clone, Copy)]
struct Blend<W> {
    lo: usize,
    hi: usize,
    w: W,
}

/// Scalar `i * scale + offset`, which GCC contracts into one fused multiply-add on aarch64.
fn position(offset: f32, scale: f32, i: usize) -> f32 {
    scale.mul_add(i as f32, offset)
}

/// `vmlaq_f32(offset, scale, i)`: the NEON intrinsic stays a separate multiply and add.
fn vector_position(offset: f32, scale: f32, i: usize) -> f32 {
    offset + scale * i as f32
}

fn chan_cols(w: usize, dw: usize, wr: f32) -> Vec<Blend<u16>> {
    let offset = 0.5 * wr - 0.5;
    (0..dw)
        .map(|i| {
            let p = vector_position(offset, wr, i);
            let t = p as i32;
            let hi = if (t as f32) < p { t + 1 } else { t };
            let weight = ((hi as f32 - p) * 128.0) as u32 as u8;
            let last = w as i32 - 1;
            Blend {
                lo: (hi - 1).clamp(0, last) as usize,
                hi: hi.min(last) as usize,
                w: u16::from(weight),
            }
        })
        .collect()
}

fn chan_rows(h: usize, dh: usize, hr: f32) -> Vec<Blend<u16>> {
    let offset = 0.5 * hr - 0.5;
    (0..dh)
        .map(|r| {
            let p = position(offset, hr, r);
            let lo = p.floor() as i64;
            let weight = (((lo + 1) as f32 - p) * 128.0) as u8;
            Blend {
                lo: lo.clamp(0, h as i64 - 1) as usize,
                hi: (lo + 1).min(h as i64 - 1) as usize,
                w: u16::from(weight),
            }
        })
        .collect()
}

fn blend7(a: u8, b: u8, w: u16) -> u8 {
    ((u16::from(a) * w + u16::from(b) * (ROW_WEIGHT_ONE - w) + 64) >> 7) as u8
}

/// `resizeLinearOpenCVchan<1>`: vertical blend, then horizontal, both 7-bit.
fn chan1(src: &[u8], req: &ResizeRequest, wr: f32, hr: f32) -> Vec<u8> {
    let cols = chan_cols(req.w, req.dw, wr);
    let rows = chan_rows(req.h, req.dh, hr);
    let mut mid = vec![0_u8; req.w];
    let mut out = vec![0_u8; req.dw * req.dh];
    for (dst_row, r) in out.chunks_exact_mut(req.dw).zip(&rows) {
        let top = &src[r.lo * req.w..(r.lo + 1) * req.w];
        let bottom = &src[r.hi * req.w..(r.hi + 1) * req.w];
        for ((m, &a), &b) in mid.iter_mut().zip(top).zip(bottom) {
            *m = blend7(a, b, r.w);
        }
        for (o, c) in dst_row.iter_mut().zip(&cols) {
            *o = blend7(mid[c.lo], mid[c.hi], c.w);
        }
    }
    out
}

fn down_rows(h: usize, dh: usize, hr: f32) -> Vec<Blend<i32>> {
    let offset = 0.5 * hr - 0.5;
    (0..dh)
        .map(|row| {
            let r = position(offset, hr, row);
            let lo = r.floor() as i64;
            let weight = ((lo + 1) as f32 - r) * DOWN_WEIGHT_ONE as f32 + 0.5;
            Blend {
                lo: lo.clamp(0, h as i64 - 1) as usize,
                hi: (lo + 1).min(h as i64 - 1) as usize,
                w: weight.floor() as i32,
            }
        })
        .collect()
}

fn down_cols(w: usize, dw: usize, wr: f32) -> Vec<Blend<i32>> {
    let offset = 0.5 * wr - 0.5;
    (0..dw)
        .map(|col| {
            let c = position(offset, wr, col);
            let lo = c as i64;
            let raw = ((lo + 1) as f32 - c) * DOWN_WEIGHT_ONE as f32 + 0.5;
            let weight = if c < 0.0 {
                DOWN_WEIGHT_ONE
            } else {
                i32::from(raw.floor() as i16)
            };
            Blend {
                lo: lo.clamp(0, w as i64 - 1) as usize,
                hi: (lo + 1).min(w as i64 - 1) as usize,
                w: weight,
            }
        })
        .collect()
}

/// One row's horizontal blend, `>> 4` and narrowed to `int16` (`vshrn_n_s32`).
fn down_hblend(row: &[u8], c: &Blend<i32>) -> i16 {
    let hi = i32::from(row[c.hi]);
    let v = (hi << DOWN_WEIGHT_BITS) + (i32::from(row[c.lo]) - hi) * c.w;
    (v >> 4) as i16
}

/// `vqdmulh` of one lane.
fn qdmulh(a: i16, b: i16) -> i16 {
    ((2 * i32::from(a) * i32::from(b)) >> 16).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// `downsample_bilinear_8uc1` ("ugly version matching to OpenCV's SSE optimization").
fn downsample(src: &[u8], req: &ResizeRequest, wr: f32, hr: f32) -> Vec<u8> {
    let cols = down_cols(req.w, req.dw, wr);
    let rows = down_rows(req.h, req.dh, hr);
    let mut out = vec![0_u8; req.dw * req.dh];
    for (dst_row, r) in out.chunks_exact_mut(req.dw).zip(&rows) {
        let top = &src[r.lo * req.w..(r.lo + 1) * req.w];
        let bottom = &src[r.hi * req.w..(r.hi + 1) * req.w];
        let (rw, rw_inv) = (r.w as i16, (DOWN_WEIGHT_ONE - r.w) as i16);
        for (o, c) in dst_row.iter_mut().zip(&cols) {
            let v1 = qdmulh(down_hblend(top, c), rw);
            let v2 = qdmulh(down_hblend(bottom, c), rw_inv);
            let sum = i32::from((v1 >> 1).wrapping_add(v2 >> 1));
            *o = ((sum + 2) >> 2).clamp(0, 255) as u8;
        }
    }
    out
}

/// `TEGRA_RESIZE` linear gate (with `isResizeLinearOpenCVSupported` for one channel).
fn accepts(req: &ResizeRequest) -> bool {
    if req.ch != 1 || req.w < MIN_SIDE || req.dw < MIN_SIDE || req.dh < MIN_SIDE {
        return false;
    }
    let (w, h) = (req.w as f64, req.h as f64);
    let (dw, dh) = (req.dw as f64, req.dh as f64);
    let (ix, iy) = (req.inv_x, req.inv_y);
    ix > 0.0
        && iy > 0.0
        && (dw - 0.5) / ix - 0.5 < w
        && (dh - 0.5) / iy - 0.5 < h
        && (dw + 0.5) / ix + 0.5 >= w
        && (dh + 0.5) / iy + 0.5 >= h
        && (dw / ix - w).abs() < SIZE_SLACK
        && (dh / iy - h).abs() < SIZE_SLACK
}

/// Runs carotene if `TEGRA_RESIZE` would take this call, else `None`.
pub(super) fn try_resize(src: &[u8], req: &ResizeRequest) -> Option<Vec<u8>> {
    if !accepts(req) {
        return None;
    }
    let wr = (1.0 / req.inv_x) as f32;
    let hr = (1.0 / req.inv_y) as f32;
    let out = if wr <= 1.0 && hr <= 1.0 {
        chan1(src, req, wr, hr)
    } else if wr <= 2.0 && hr <= 2.0 && req.w >= DOWNSAMPLE_MIN_SRC_WIDTH {
        downsample(src, req, wr, hr)
    } else {
        chan1(src, req, wr, hr)
    };
    Some(out)
}
