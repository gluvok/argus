//! RapidOCR `get_rotate_crop_image`: `cv2.getPerspectiveTransform` +
//! `cv2.warpPerspective(INTER_CUBIC, BORDER_REPLICATE)` as implemented by the
//! OpenCV 5.1 table-free warp kernel on aarch64 (inverse matrix cast to `f32`,
//! per-pixel source coordinates in `f64` stored as `f32`, bicubic `A = -0.75`
//! weights and accumulation in IEEE binary16 like its NEON fp16 path,
//! round-half-even to `u8`), then `np.rot90` when the crop is at least 1.5x
//! taller than wide.

use image::{RgbImage, imageops};

use super::error::RapidOcrError;
use super::geometry::Quad;
use super::preprocess::checked_dims;

const CUBIC_A: f64 = -0.75;
/// binary16: 10 explicit mantissa bits, smallest normal exponent -14.
const F16_MANTISSA_BITS: i32 = 10;
const F16_MIN_EXP: i32 = -14;
/// cv2 clamps source coordinates to `[-max(n, 16), 2 * max(n, 16)]`.
const MIN_CLAMP_SIZE: i64 = 16;
const ROTATE_RATIO: f64 = 1.5;
/// Below this magnitude a pivot or determinant is treated as singular.
const SINGULAR_EPS: f64 = 1e-12;

/// Gauss-Jordan solve of an 8x8 system with partial pivoting.
fn solve8(mut a: [[f64; 9]; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let pivot = (col..8).max_by(|&r1, &r2| a[r1][col].abs().total_cmp(&a[r2][col].abs()))?;
        a.swap(col, pivot);
        let div = a[col][col];
        if div.abs() < SINGULAR_EPS {
            return None;
        }
        for v in &mut a[col][col..] {
            *v /= div;
        }
        let pivot_row = a[col];
        for (r, row) in a.iter_mut().enumerate() {
            if r != col {
                let f = row[col];
                for c in col..9 {
                    row[c] -= f * pivot_row[c];
                }
            }
        }
    }
    let mut x = [0.0; 8];
    for (i, row) in a.iter().enumerate() {
        x[i] = row[8];
    }
    Some(x)
}

/// `cv2.getPerspectiveTransform(src, dst)` (row-major 3x3, `m[8] = 1`).
fn perspective_transform(src: &Quad, dst: &Quad) -> Option<[f64; 9]> {
    let mut a = [[0.0_f64; 9]; 8];
    for i in 0..4 {
        let ([x, y], [u, v]) = (src[i], dst[i]);
        a[i] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u, u];
        a[i + 4] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v, v];
    }
    let s = solve8(a)?;
    Some([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], 1.0])
}

/// `cv::invert` 3x3 fast path (adjugate / determinant).
fn invert3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let at = |r: usize, c: usize| m[r * 3 + c];
    let det = at(0, 0) * (at(1, 1) * at(2, 2) - at(1, 2) * at(2, 1))
        - at(0, 1) * (at(1, 0) * at(2, 2) - at(1, 2) * at(2, 0))
        + at(0, 2) * (at(1, 0) * at(2, 1) - at(1, 1) * at(2, 0));
    if det.abs() < SINGULAR_EPS {
        return None;
    }
    let d = 1.0 / det;
    Some([
        (at(1, 1) * at(2, 2) - at(1, 2) * at(2, 1)) * d,
        (at(0, 2) * at(2, 1) - at(0, 1) * at(2, 2)) * d,
        (at(0, 1) * at(1, 2) - at(0, 2) * at(1, 1)) * d,
        (at(1, 2) * at(2, 0) - at(1, 0) * at(2, 2)) * d,
        (at(0, 0) * at(2, 2) - at(0, 2) * at(2, 0)) * d,
        (at(0, 2) * at(1, 0) - at(0, 0) * at(1, 2)) * d,
        (at(1, 0) * at(2, 1) - at(1, 1) * at(2, 0)) * d,
        (at(0, 1) * at(2, 0) - at(0, 0) * at(2, 1)) * d,
        (at(0, 0) * at(1, 1) - at(0, 1) * at(1, 0)) * d,
    ])
}

/// Round to the nearest IEEE binary16 value (ties to even), returned as `f64`.
/// Inputs here are finite and far below the f16 maximum.
fn f16(v: f64) -> f64 {
    if v == 0.0 {
        return v;
    }
    let exp = ((v.abs().to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let quantum = 2.0_f64.powi(exp.max(F16_MIN_EXP) - F16_MANTISSA_BITS);
    (v / quantum).round_ties_even() * quantum
}

/// Bicubic weights as cv2's NEON fp16 kernel computes them: every product,
/// fused multiply-add and subtraction rounded to binary16 (exact in `f64`
/// first, so each step is a single correctly rounded f16 operation).
fn cubic_weights_f16(alpha: f64) -> [f64; 4] {
    let a2 = f16(alpha * alpha);
    let b = f16(1.0 - alpha);
    let b2 = f16(b * b);
    let w0 = f16(CUBIC_A * f16(alpha * b2));
    let w3 = f16(CUBIC_A * f16(a2 * b));
    let w1 = f16(a2 * f16((CUBIC_A + 2.0) * alpha - (CUBIC_A + 3.0)) + 1.0);
    let w2 = f16(f16(f16(1.0 - w0) - w1) - w3);
    [w0, w1, w2, w3]
}

/// One output pixel of cv2 5.1's 8UC3 bicubic warp on aarch64 (fp16 SIMD):
/// `f32` coordinate clamp, fractional parts rounded to f16, per row
/// `sum = fma(v3, w3, fma(v2, w2, fma(v1, w1, v0 * w0)))`, `acc = fma(sum, wy, acc)`
/// in f16, then round half to even and saturate. Border is replicate.
fn sample_bicubic(img: &RgbImage, xs: f32, ys: f32) -> [u8; 3] {
    let (w, h) = (i64::from(img.width()), i64::from(img.height()));
    let clamp_coord = |v: f32, n: i64| {
        let big = n.max(MIN_CLAMP_SIZE) as f32;
        v.clamp(-big, big * 2.0)
    };
    let (vx, vy) = (clamp_coord(xs, w), clamp_coord(ys, h));
    let (ix, iy) = (vx.floor(), vy.floor());
    let wx = cubic_weights_f16(f16(f64::from(vx - ix)));
    let wy = cubic_weights_f16(f16(f64::from(vy - iy)));
    let (x0, y0) = (ix as i64 - 1, iy as i64 - 1);
    let raw = img.as_raw();
    let mut acc = [0.0_f64; 3];
    for (r, &wyr) in wy.iter().enumerate() {
        let row = (y0 + r as i64).clamp(0, h - 1) as usize * w as usize;
        for (c, slot) in acc.iter_mut().enumerate() {
            let px = |i: i64| f64::from(raw[(row + (x0 + i).clamp(0, w - 1) as usize) * 3 + c]);
            let mut sum = f16(px(0) * wx[0]);
            for (i, &wxi) in wx.iter().enumerate().skip(1) {
                sum = f16(px(i as i64) * wxi + sum);
            }
            *slot = f16(sum * wyr + *slot);
        }
    }
    acc.map(|v| v.round_ties_even().clamp(0.0, 255.0) as u8)
}

fn warp(img: &RgbImage, inv: &[f32; 9], out_w: u32, out_h: u32) -> RgbImage {
    let mut out = RgbImage::new(out_w, out_h);
    for y in 0..out_h {
        let yf = y as f32;
        let m_x = yf.mul_add(inv[1], inv[2]);
        let m_y = yf.mul_add(inv[4], inv[5]);
        let m_z = yf.mul_add(inv[7], inv[8]);
        for x in 0..out_w {
            let xf = f64::from(x);
            let invz = 1.0 / (f64::from(m_z) + f64::from(inv[6]) * xf);
            let xs = ((f64::from(m_x) + f64::from(inv[0]) * xf) * invz) as f32;
            let ys = ((f64::from(m_y) + f64::from(inv[3]) * xf) * invz) as f32;
            out.put_pixel(x, y, image::Rgb(sample_bicubic(img, xs, ys)));
        }
    }
    out
}

/// Perspective-crop `quad` from `img`; `None` when the crop is empty or the
/// transform is singular (cv2 would raise there), `InvalidShape` when the
/// crop exceeds [`MAX_STAGE_PIXELS`](super::preprocess::MAX_STAGE_PIXELS).
pub fn get_rotate_crop_image(
    img: &RgbImage,
    quad: &Quad,
) -> Result<Option<RgbImage>, RapidOcrError> {
    let norm = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]) as f32).hypot((a[1] - b[1]) as f32);
    let crop_w = norm(quad[0], quad[1]).max(norm(quad[2], quad[3])) as u32;
    let crop_h = norm(quad[0], quad[3]).max(norm(quad[1], quad[2])) as u32;
    if crop_w == 0 || crop_h == 0 || img.width() == 0 || img.height() == 0 {
        return Ok(None);
    }
    checked_dims("crop warp", crop_w.into(), crop_h.into(), 1)?;
    let (fw, fh) = (f64::from(crop_w), f64::from(crop_h));
    let dst = [[0.0, 0.0], [fw, 0.0], [fw, fh], [0.0, fh]];
    let Some(inv) = perspective_transform(quad, &dst).and_then(|m| invert3(&m)) else {
        return Ok(None);
    };
    let out = warp(img, &inv.map(|v| v as f32), crop_w, crop_h);
    if fh / fw >= ROTATE_RATIO {
        Ok(Some(imageops::rotate270(&out)))
    } else {
        Ok(Some(out))
    }
}
