//! RapidOCR `utils/process_img.py` and the cls/rec `resize_norm_img` helpers:
//! side-length bounds, vertical letterbox padding, mapping boxes back to the
//! input image, and batch tensor normalisation.

use image::{RgbImage, imageops};
use ndarray::Array4;

use super::config::GlobalConfig;
use super::error::RapidOcrError;
use super::geometry::Quad;
use crate::imgops::resize_linear_rgb;

/// `int(round(v / 32) * 32)` with Python's round-half-even.
#[must_use]
pub fn round_to_32(v: u32) -> u32 {
    ((f64::from(v) / 32.0).round_ties_even() as u32) * 32
}

/// Image after `preprocess_img` plus the `ratio_h` / `ratio_w` that map it back.
pub struct Scaled {
    pub img: RgbImage,
    pub ratio_h: f64,
    pub ratio_w: f64,
}

/// `reduce_max_side` / `increase_min_side`: scale by `ratio`, snap both sides
/// to multiples of 32, linear resize.
fn resize_by(img: &RgbImage, ratio: f64) -> Result<Scaled, RapidOcrError> {
    let (w, h) = img.dimensions();
    let rh = round_to_32((f64::from(h) * ratio) as u32);
    let rw = round_to_32((f64::from(w) * ratio) as u32);
    if rw == 0 || rh == 0 {
        return Err(RapidOcrError::InvalidShape(format!(
            "resize target {rw}x{rh} is empty"
        )));
    }
    Ok(Scaled {
        img: resize_linear_rgb(img, rw, rh)?,
        ratio_h: f64::from(h) / f64::from(rh),
        ratio_w: f64::from(w) / f64::from(rw),
    })
}

/// `RapidOCR.preprocess_img` (`resize_image_within_bounds`). As in RapidOCR,
/// the returned ratios are those of the last resize applied.
pub fn preprocess_img(img: &RgbImage, cfg: &GlobalConfig) -> Result<Scaled, RapidOcrError> {
    let mut cur = Scaled {
        img: img.clone(),
        ratio_h: 1.0,
        ratio_w: 1.0,
    };
    if !cfg.use_preprocess_img {
        return Ok(cur);
    }
    let (w, h) = cur.img.dimensions();
    if w.max(h) > cfg.max_side_len {
        cur = resize_by(&cur.img, f64::from(cfg.max_side_len) / f64::from(w.max(h)))?;
    }
    let (w, h) = cur.img.dimensions();
    if w.min(h) < cfg.min_side_len {
        cur = resize_by(&cur.img, f64::from(cfg.min_side_len) / f64::from(w.min(h)))?;
    }
    Ok(cur)
}

/// `apply_vertical_padding`: letterbox short or very wide images with black
/// rows top and bottom. Returns the padded image and the top padding.
#[must_use]
pub fn apply_vertical_padding(img: &RgbImage, cfg: &GlobalConfig) -> (RgbImage, u32) {
    let (w, h) = img.dimensions();
    let ratio = cfg.width_height_ratio;
    let wide = ratio != -1.0 && f64::from(w) / f64::from(h) > ratio;
    if h > cfg.min_height && !wide {
        return (img.clone(), 0);
    }
    let new_h = ((f64::from(w) / ratio) as i64).max(i64::from(cfg.min_height)) * 2;
    let pad = ((new_h - i64::from(h)).abs() / 2) as u32;
    let mut padded = RgbImage::new(w, h + 2 * pad);
    imageops::replace(&mut padded, img, 0, i64::from(pad));
    (padded, pad)
}

/// `map_boxes_to_original`: undo the padding then the resize (in `f32`, as
/// the boxes are a float32 array), clamp to `[0, ori]`.
#[must_use]
pub fn map_boxes_to_original(
    boxes: &[Quad],
    pad_top: u32,
    scaled: &Scaled,
    ori: (u32, u32),
) -> Vec<Quad> {
    let (rw, rh) = (scaled.ratio_w as f32, scaled.ratio_h as f32);
    let (max_w, max_h) = (ori.0 as f32, ori.1 as f32);
    let pad = pad_top as f32;
    boxes
        .iter()
        .map(|quad| {
            quad.map(|[x, y]| {
                let mx = ((x as f32) * rw).max(0.0).min(max_w);
                let my = ((y as f32 - pad) * rh).max(0.0).min(max_h);
                [f64::from(mx), f64::from(my)]
            })
        })
        .collect()
}

/// Crop indices sorted by aspect ratio `w / h` (stable).
#[must_use]
pub fn sort_indices_by_aspect(crops: &[RgbImage]) -> Vec<usize> {
    let ratio = |img: &RgbImage| f64::from(img.width()) / f64::from(img.height());
    let mut indices: Vec<usize> = (0..crops.len()).collect();
    indices.sort_by(|&a, &b| ratio(&crops[a]).total_cmp(&ratio(&crops[b])));
    indices
}

/// cls/rec `resize_norm_img`: resize to height `target_h` keeping the aspect
/// ratio (width `ceil(h * w / h)` capped at `max_w`), scale to `[-1, 1]` and
/// write into batch slot `batch_idx`; the rest of the row stays zero padding.
pub fn resize_norm_into(
    img: &RgbImage,
    target_h: u32,
    max_w: u32,
    tensor: &mut Array4<f32>,
    batch_idx: usize,
) -> Result<(), RapidOcrError> {
    let (w, h) = img.dimensions();
    let ratio = f64::from(w) / f64::from(h);
    let ceil_w = (f64::from(target_h) * ratio).ceil();
    let resized_w = if ceil_w > f64::from(max_w) {
        max_w
    } else {
        ceil_w as u32
    };
    let resized = resize_linear_rgb(img, resized_w, target_h)?;
    for (x, y, px) in resized.enumerate_pixels() {
        for c in 0..3 {
            let v = f32::from(px[c]) / 255.0;
            tensor[[batch_idx, c, y as usize, x as usize]] = (v - 0.5) / 0.5;
        }
    }
    Ok(())
}
