//! OpenCV-compatible color conversions, blackhat morphology, Gaussian blur, and blending.

use image::{GrayImage, RgbImage};

use super::error::{ImgOpsError, saturate_u8_f32, validate_matching_gray};

const R2Y: u32 = 9798;
const G2Y: u32 = 19235;
const B2Y: u32 = 3735;
const YUV_ROUND: u32 = 1 << 14;

/// Converts an `RgbImage` to grayscale using OpenCV fixed-point RGB2GRAY weights.
pub fn rgb_to_gray(src: &RgbImage) -> GrayImage {
    let raw = src.as_raw();
    let mut out = Vec::with_capacity((src.width() as usize) * (src.height() as usize));
    for px in raw.as_chunks::<3>().0 {
        let y =
            (u32::from(px[0]) * R2Y + u32::from(px[1]) * G2Y + u32::from(px[2]) * B2Y + YUV_ROUND)
                >> 15;
        out.push(y as u8);
    }
    GrayImage::from_raw(src.width(), src.height(), out).expect("valid gray dimensions")
}

/// Replicates a grayscale image across three RGB channels (`GRAY2RGB`).
pub fn gray_to_rgb(src: &GrayImage) -> RgbImage {
    let raw = src.as_raw();
    let mut out = Vec::with_capacity(raw.len() * 3);
    for &g in raw {
        out.extend_from_slice(&[g, g, g]);
    }
    RgbImage::from_raw(src.width(), src.height(), out).expect("valid rgb dimensions")
}

fn morph_pass(src: &[u8], w: usize, h: usize, radius: usize, is_max: bool) -> Vec<u8> {
    let mut horiz = vec![0_u8; w * h];
    for y in 0..h {
        let srow = &src[y * w..(y + 1) * w];
        let hrow = &mut horiz[y * w..(y + 1) * w];
        for (x, dst) in hrow.iter_mut().enumerate() {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius).min(w - 1);
            let mut acc = srow[lo];
            for &v in &srow[lo + 1..=hi] {
                acc = if is_max { acc.max(v) } else { acc.min(v) };
            }
            *dst = acc;
        }
    }
    let mut out = vec![0_u8; w * h];
    for y in 0..h {
        let lo = y.saturating_sub(radius);
        let hi = (y + radius).min(h - 1);
        let out_row = &mut out[y * w..(y + 1) * w];
        out_row.copy_from_slice(&horiz[lo * w..(lo + 1) * w]);
        for sy in lo + 1..=hi {
            let srow = &horiz[sy * w..(sy + 1) * w];
            for (dst, &v) in out_row.iter_mut().zip(srow.iter()) {
                *dst = if is_max { (*dst).max(v) } else { (*dst).min(v) };
            }
        }
    }
    out
}

/// Computes `cv2.morphologyEx(src, MORPH_BLACKHAT, MORPH_RECT(ksize, ksize))`.
pub fn blackhat_rect(src: &GrayImage, ksize: usize) -> Result<GrayImage, ImgOpsError> {
    if ksize == 0 || ksize.is_multiple_of(2) {
        return Err(ImgOpsError::InvalidKernelSize { ksize });
    }
    let (w, h) = (src.width() as usize, src.height() as usize);
    if w == 0 || h == 0 {
        return Err(ImgOpsError::InvalidDimensions {
            width: src.width(),
            height: src.height(),
            channels: 1,
        });
    }
    let radius = ksize / 2;
    let dilated = morph_pass(src.as_raw(), w, h, radius, true);
    let closed = morph_pass(&dilated, w, h, radius, false);
    let out: Vec<u8> = closed
        .iter()
        .zip(src.as_raw().iter())
        .map(|(&c, &s)| c.saturating_sub(s))
        .collect();
    Ok(GrayImage::from_raw(src.width(), src.height(), out).expect("valid blackhat dimensions"))
}

/// Computes saturating subtraction `a - b` (`cv2.subtract`).
pub fn subtract_saturating(a: &GrayImage, b: &GrayImage) -> Result<GrayImage, ImgOpsError> {
    validate_matching_gray(a, b)?;
    let out: Vec<u8> = a
        .as_raw()
        .iter()
        .zip(b.as_raw().iter())
        .map(|(&lhs, &rhs)| lhs.saturating_sub(rhs))
        .collect();
    Ok(GrayImage::from_raw(a.width(), a.height(), out).expect("valid subtract dimensions"))
}

fn border_reflect_101_signed(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = len as isize - 1;
    loop {
        if idx < 0 {
            idx = -idx;
        } else if idx > last {
            idx = 2 * last - idx;
        } else {
            return idx as usize;
        }
    }
}

const GAUSS_Q8_KERNEL: [u32; 7] = [1, 14, 62, 102, 62, 14, 1];
const GAUSS_SHIFT: u32 = 16;
const GAUSS_ROUND: u32 = 1 << (GAUSS_SHIFT - 1);

/// Computes `cv2.GaussianBlur(src, (0, 0), sigmaX=1.0)` (7x7 `Q8` kernel, `BORDER_REFLECT_101`).
pub fn gaussian_blur_sigma1(src: &GrayImage) -> Result<GrayImage, ImgOpsError> {
    let (w, h) = (src.width() as usize, src.height() as usize);
    if w == 0 || h == 0 {
        return Err(ImgOpsError::InvalidDimensions {
            width: src.width(),
            height: src.height(),
            channels: 1,
        });
    }
    let raw = src.as_raw();
    let mut horiz = vec![0_u32; w * h];
    for y in 0..h {
        let srow = &raw[y * w..(y + 1) * w];
        let hrow = &mut horiz[y * w..(y + 1) * w];
        for (x, dst) in hrow.iter_mut().enumerate() {
            let mut acc = 0_u32;
            for (t, &wt) in GAUSS_Q8_KERNEL.iter().enumerate() {
                let sx = border_reflect_101_signed(x as isize + t as isize - 3, w);
                acc += u32::from(srow[sx]) * wt;
            }
            *dst = acc;
        }
    }
    let mut out = vec![0_u8; w * h];
    for y in 0..h {
        let ys =
            [0, 1, 2, 3, 4, 5, 6].map(|t| border_reflect_101_signed(y as isize + t - 3, h) * w);
        let dst_row = &mut out[y * w..(y + 1) * w];
        for (x, dst) in dst_row.iter_mut().enumerate() {
            let mut acc = 0_u32;
            for (t, &wt) in GAUSS_Q8_KERNEL.iter().enumerate() {
                acc += horiz[ys[t] + x] * wt;
            }
            *dst = ((acc + GAUSS_ROUND) >> GAUSS_SHIFT).min(255) as u8;
        }
    }
    Ok(GrayImage::from_raw(src.width(), src.height(), out).expect("valid blur dimensions"))
}

/// Computes `cv2.addWeighted(a, alpha, b, beta, gamma)` with saturating rounding.
pub fn add_weighted_saturating(
    a: &GrayImage,
    alpha: f64,
    b: &GrayImage,
    beta: f64,
    gamma: f64,
) -> Result<GrayImage, ImgOpsError> {
    validate_matching_gray(a, b)?;
    let (al, be, ga) = (alpha as f32, beta as f32, gamma as f32);
    let out: Vec<u8> = a
        .as_raw()
        .iter()
        .zip(b.as_raw().iter())
        .map(|(&lhs, &rhs)| {
            saturate_u8_f32(f32::from(lhs).mul_add(al, f32::from(rhs).mul_add(be, ga)))
        })
        .collect();
    Ok(GrayImage::from_raw(a.width(), a.height(), out).expect("valid blend dimensions"))
}
