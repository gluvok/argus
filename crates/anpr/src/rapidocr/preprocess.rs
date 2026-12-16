//! RapidOCR `utils/process_img.py` and the cls/rec `resize_norm_img` helpers:
//! side-length bounds, vertical letterbox padding, mapping boxes back to the
//! input image, and batch tensor normalisation.

use image::{RgbImage, imageops};
use ndarray::Array4;

use super::config::GlobalConfig;
use super::error::RapidOcrError;
use super::geometry::Quad;
use crate::imgops::resize_linear_rgb;

/// Largest pixel count (`batch * width * height`) one RapidOCR stage may
/// allocate: the `preprocess_img` resize, the vertical padding, the det resize
/// and its f32 tensor, a perspective crop, a rec batch tensor.
///
/// Derivation: `preprocess_img` caps the long side at `max_side_len` (2000),
/// so the largest legit work image is 2000 x 2000 = 4,000,000 px, which det
/// (`limit_type` min, `limit_side_len` 736) does not upscale. Wide images at
/// normal aspects stay below it (2000 x 30 pads to 2000 x 500, det input
/// 2944 x 736 = 2,166,784 px). Twice that for headroom: 8,000,000 px, i.e.
/// 24 MB as RGB8 and 96 MB as the f32 det tensor. The largest stage over the
/// 127 golden inputs is 1984 x 1120 = 2,222,080 px.
///
/// Deliberate deviation from RapidOCR, which allocates whatever these sizes
/// come to: `increase_min_side` does not re-apply the max-side cap, so a
/// 2000 x 1 upload becomes 60000 x 32, pads to 60000 x 15000 (~2.7 GB) and
/// needs a ~10.8 GB det tensor; a 1 x 2000 upload needs a 736 x 1,380,000 det
/// input. That aborts a 4 GB Pi. Here the stage fails with `InvalidShape`
/// before allocating, and the request yields no tokens.
pub const MAX_STAGE_PIXELS: u64 = 8_000_000;

/// `(width, height)` as `u32` when `batch * width * height` (checked `u64`
/// math) is within [`MAX_STAGE_PIXELS`], else `InvalidShape`. Call it before
/// allocating a stage's image or tensor.
pub fn checked_dims(
    stage: &str,
    width: u64,
    height: u64,
    batch: u64,
) -> Result<(u32, u32), RapidOcrError> {
    let pixels = width.checked_mul(height).and_then(|p| p.checked_mul(batch));
    match (pixels, u32::try_from(width), u32::try_from(height)) {
        (Some(p), Ok(w), Ok(h)) if p <= MAX_STAGE_PIXELS => Ok((w, h)),
        _ => Err(RapidOcrError::InvalidShape(format!(
            "{stage} target {batch}x{width}x{height} exceeds the {MAX_STAGE_PIXELS}-pixel budget"
        ))),
    }
}

/// `int(round(v / 32) * 32)` with Python's round-half-even, in `u64` so huge
/// targets saturate instead of overflowing before [`checked_dims`] sees them.
#[must_use]
pub fn round_to_32(v: u64) -> u64 {
    ((v as f64 / 32.0).round_ties_even() as u64).saturating_mul(32)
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
    let rh = round_to_32((f64::from(h) * ratio) as u64);
    let rw = round_to_32((f64::from(w) * ratio) as u64);
    if rw == 0 || rh == 0 {
        return Err(RapidOcrError::InvalidShape(format!(
            "resize target {rw}x{rh} is empty"
        )));
    }
    let (rw, rh) = checked_dims("preprocess resize", rw, rh, 1)?;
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
/// rows top and bottom. Returns the padded image and the top padding, or
/// `InvalidShape` when the padded image would exceed [`MAX_STAGE_PIXELS`].
pub fn apply_vertical_padding(
    img: &RgbImage,
    cfg: &GlobalConfig,
) -> Result<(RgbImage, u32), RapidOcrError> {
    let (w, h) = img.dimensions();
    let ratio = cfg.width_height_ratio;
    let wide = ratio != -1.0 && f64::from(w) / f64::from(h) > ratio;
    if h > cfg.min_height && !wide {
        return Ok((img.clone(), 0));
    }
    let new_h = ((f64::from(w) / ratio) as i64)
        .max(i64::from(cfg.min_height))
        .saturating_mul(2);
    let pad = (new_h - i64::from(h)).unsigned_abs() / 2;
    let (_, padded_h) = checked_dims("vertical padding", w.into(), u64::from(h) + 2 * pad, 1)?;
    let pad = (padded_h - h) / 2;
    let mut padded = RgbImage::new(w, padded_h);
    imageops::replace(&mut padded, img, 0, i64::from(pad));
    Ok((padded, pad))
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
