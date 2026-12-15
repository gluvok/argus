//! Two-pass `INTER_LINEAR` resize that rounds to `u8` after the horizontal pass.
//!
//! The Python oracle (opencv 5.1.0, arm64) keeps an 8-bit intermediate between the horizontal
//! and vertical passes. `anpr::imgops::resize_linear` keeps a 22-bit intermediate and differs by
//! +/-1 on about 16 % of values, which flips OCR characters. This module reproduces the oracle
//! bit for bit on upscales to the 128x64 OCR input (28 of 30 sampled plate crops; the two
//! misses were crops downscaled about 4x). For mild detector downscales it is not bit exact but
//! is far closer than the 22-bit intermediate (about 0.2 % of values differ by 1, against 16 %).

use image::RgbImage;

const COEF_BITS: u32 = 11;
const COEF_ONE: i32 = 1 << COEF_BITS;
const ROUND: i32 = 1 << (COEF_BITS - 1);

#[derive(Clone, Copy)]
struct Tap {
    i0: usize,
    i1: usize,
    w0: i32,
    w1: i32,
}

fn build_taps(src_len: usize, dst_len: usize) -> Vec<Tap> {
    let scale = src_len as f64 / dst_len as f64;
    let last = src_len - 1;
    (0..dst_len)
        .map(|d| {
            let fx = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let floor = fx.floor();
            let (sx, frac) = if floor < 0.0 {
                (0, 0.0)
            } else if floor as usize >= last {
                (last, 0.0)
            } else {
                (floor as usize, fx - floor)
            };
            let w1 = (frac * COEF_ONE as f32).round_ties_even() as i32;
            Tap {
                i0: sx,
                i1: (sx + 1).min(last),
                w0: COEF_ONE - w1,
                w1,
            }
        })
        .collect()
}

fn blend(a: u8, b: u8, tap: Tap) -> u8 {
    let v = (i32::from(a) * tap.w0 + i32::from(b) * tap.w1 + ROUND) >> COEF_BITS;
    v.clamp(0, 255) as u8
}

/// Resize an RGB image to `dst_w` x `dst_h`, rounding to `u8` after the horizontal pass.
///
/// Callers must pass non-zero source and destination dimensions.
pub fn resize_linear_two_pass(src: &RgbImage, dst_w: u32, dst_h: u32) -> RgbImage {
    let (sw, sh) = (src.width() as usize, src.height() as usize);
    let (dw, dh) = (dst_w as usize, dst_h as usize);
    let xt = build_taps(sw, dw);
    let yt = build_taps(sh, dh);
    let raw = src.as_raw();

    let mut mid = vec![0_u8; dw * sh * 3];
    for y in 0..sh {
        for (dx, tap) in xt.iter().enumerate() {
            for c in 0..3 {
                let a = raw[(y * sw + tap.i0) * 3 + c];
                let b = raw[(y * sw + tap.i1) * 3 + c];
                mid[(y * dw + dx) * 3 + c] = blend(a, b, *tap);
            }
        }
    }
    let mut out = vec![0_u8; dw * dh * 3];
    for (dy, tap) in yt.iter().enumerate() {
        for i in 0..dw * 3 {
            out[dy * dw * 3 + i] = blend(mid[tap.i0 * dw * 3 + i], mid[tap.i1 * dw * 3 + i], *tap);
        }
    }
    RgbImage::from_raw(dst_w, dst_h, out).expect("buffer length equals dst_w * dst_h * 3")
}
