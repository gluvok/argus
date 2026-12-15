//! RapidOCR `get_rotate_crop_image`: `cv2.getPerspectiveTransform` +
//! `cv2.warpPerspective(INTER_CUBIC, BORDER_REPLICATE)` as implemented by the
//! OpenCV 5 table-free warp kernel (inverse matrix cast to `f32`, per-pixel
//! source coordinates in `f64` stored as `f32`, bicubic `A = -0.75` weights and
//! accumulation in `f32`, round-half-even to `u8`), then `np.rot90` when the
//! crop is at least 1.5x taller than wide.

use image::{RgbImage, imageops};

use super::geometry::Quad;

const CUBIC_A: f32 = -0.75;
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

fn cubic_weights(alpha: f32) -> [f32; 4] {
    let a2 = alpha * alpha;
    let b = 1.0 - alpha;
    let w0 = CUBIC_A * alpha * (b * b);
    let w3 = CUBIC_A * a2 * b;
    let w1 = a2 * ((CUBIC_A + 2.0) * alpha - (CUBIC_A + 3.0)) + 1.0;
    [w0, w1, 1.0 - w0 - w1 - w3, w3]
}

fn sample_bicubic(img: &RgbImage, xs: f32, ys: f32) -> [u8; 3] {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let clamp_coord = |v: f32, n: i64| {
        let big = n.max(16) as f32;
        v.clamp(-big, big * 2.0)
    };
    let (vx, vy) = (clamp_coord(xs, w), clamp_coord(ys, h));
    let (ix, iy) = (vx.floor(), vy.floor());
    let wx = cubic_weights(vx - ix);
    let wy = cubic_weights(vy - iy);
    let (x0, y0) = (ix as i64 - 1, iy as i64 - 1);
    let raw = img.as_raw();
    let mut acc = [0.0_f32; 3];
    for (r, &wyr) in wy.iter().enumerate() {
        let row = (y0 + r as i64).clamp(0, h - 1) as usize * w as usize;
        for (c, slot) in acc.iter_mut().enumerate() {
            let px = |i: i64| f32::from(raw[(row + (x0 + i).clamp(0, w - 1) as usize) * 3 + c]);
            *slot += (px(0) * wx[0] + px(1) * wx[1] + px(2) * wx[2] + px(3) * wx[3]) * wyr;
        }
    }
    acc.map(|v| v.round_ties_even().clamp(0.0, 255.0) as u8)
}

fn warp(img: &RgbImage, inv: &[f32; 9], out_w: u32, out_h: u32) -> RgbImage {
    let mut out = RgbImage::new(out_w, out_h);
    for y in 0..out_h {
        let yf = y as f32;
        let m_x = yf * inv[1] + inv[2];
        let m_y = yf * inv[4] + inv[5];
        let m_z = yf * inv[7] + inv[8];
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
/// transform is singular (cv2 would raise there).
#[must_use]
pub fn get_rotate_crop_image(img: &RgbImage, quad: &Quad) -> Option<RgbImage> {
    let norm = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]) as f32).hypot((a[1] - b[1]) as f32);
    let crop_w = norm(quad[0], quad[1]).max(norm(quad[2], quad[3])) as u32;
    let crop_h = norm(quad[0], quad[3]).max(norm(quad[1], quad[2])) as u32;
    if crop_w == 0 || crop_h == 0 || img.width() == 0 || img.height() == 0 {
        return None;
    }
    let (fw, fh) = (f64::from(crop_w), f64::from(crop_h));
    let dst = [[0.0, 0.0], [fw, 0.0], [fw, fh], [0.0, fh]];
    let inv = invert3(&perspective_transform(quad, &dst)?)?;
    let out = warp(img, &inv.map(|v| v as f32), crop_w, crop_h);
    if fh / fw >= ROTATE_RATIO {
        Some(imageops::rotate270(&out))
    } else {
        Some(out)
    }
}
