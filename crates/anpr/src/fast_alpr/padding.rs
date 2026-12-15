//! Margin expansion utility matching `app/services/ocr/fast_alpr/padding.py`.

use image::{RgbImage, imageops::crop_imm};

/// Default horizontal padding fraction (`pad_x_pct = 0.15`).
pub const DEFAULT_PAD_X_PCT: f64 = 0.15;
/// Default vertical padding fraction (`pad_y_pct = 0.10`).
pub const DEFAULT_PAD_Y_PCT: f64 = 0.10;

/// Compute the expanded and clamped `[x1, y1, x2, y2]` box for a plate detection.
#[must_use]
pub fn compute_padded_box(
    img_w: u32,
    img_h: u32,
    bbox: [i32; 4],
    pad_x_pct: f64,
    pad_y_pct: f64,
) -> [i32; 4] {
    let w = i32::try_from(img_w).unwrap_or(i32::MAX);
    let h = i32::try_from(img_h).unwrap_or(i32::MAX);
    let box_w = bbox[2].saturating_sub(bbox[0]);
    let box_h = bbox[3].saturating_sub(bbox[1]);

    let px = 10_i32.max((f64::from(box_w) * pad_x_pct) as i32);
    let py = 5_i32.max((f64::from(box_h) * pad_y_pct) as i32);

    let x1 = 0_i32.max(bbox[0].saturating_sub(px)).min(w);
    let y1 = 0_i32.max(bbox[1].saturating_sub(py)).min(h);
    let x2 = w.min(bbox[2].saturating_add(px)).max(x1);
    let y2 = h.min(bbox[3].saturating_add(py)).max(y1);

    [x1, y1, x2, y2]
}

/// Crop the image using the margin-expanded bounding box.
#[must_use]
pub fn compute_padded_crop(
    img: &RgbImage,
    bbox: [i32; 4],
    pad_x_pct: f64,
    pad_y_pct: f64,
) -> RgbImage {
    let [x1, y1, x2, y2] =
        compute_padded_box(img.width(), img.height(), bbox, pad_x_pct, pad_y_pct);
    let ux = u32::try_from(x1).unwrap_or(0);
    let uy = u32::try_from(y1).unwrap_or(0);
    let uw = u32::try_from(x2 - x1).unwrap_or(0);
    let uh = u32::try_from(y2 - y1).unwrap_or(0);
    crop_imm(img, ux, uy, uw, uh).to_image()
}
