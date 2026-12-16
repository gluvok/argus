//! cv2-compatible image operations: resize, CLAHE, blackhat, blur, and `enhance_contrast`.
//!
//! Operates on `image::{GrayImage, RgbImage}` and flat row-major `&[u8]` buffers.
//! Every operation reproduces OpenCV's fixed-point / rounding semantics rather than
//! antialiasing downscales so detector and OCR tensors match the Python pipeline.

mod clahe;
mod error;
mod filters;
mod resize;

use image::RgbImage;

pub use clahe::clahe;
pub use error::ImgOpsError;
pub use filters::{
    add_weighted_saturating, blackhat_rect, gaussian_blur_sigma1, gray_to_rgb, rgb_to_gray,
    subtract_saturating,
};
pub use resize::{
    ChannelOrder, resize_cubic, resize_cubic_gray, resize_cubic_rgb, resize_cubic_rgb_scale,
    resize_cubic_scale, resize_linear, resize_linear_gray, resize_linear_rgb,
    resize_linear_rgb_ordered, resize_linear_scale, scaled_dims, swap_rb,
};

/// Enhances low-contrast plate crops via bicubic upscaling, CLAHE, blackhat subtraction,
/// and unsharp masking, matching `app/services/ocr/spatial/enhancer.py`.
///
/// The morphological kernel size is computed from the ORIGINAL dimensions `(w, h)` before
/// optional upscaling, matching the Python implementation.
pub fn enhance_contrast(src: &RgbImage) -> Result<RgbImage, ImgOpsError> {
    let (w, h) = src.dimensions();
    if w == 0 || h == 0 {
        return Err(ImgOpsError::InvalidDimensions {
            width: w,
            height: h,
            channels: 3,
        });
    }
    let min_dim = w.min(h);
    let upscaled = if min_dim < 300 {
        let max_dim = w.max(h).max(1);
        let scale = (640.0_f64 / f64::from(max_dim)).min(2.0);
        if scale > 1.05 {
            Some(resize_cubic_rgb_scale(src, scale, scale)?)
        } else {
            None
        }
    } else {
        None
    };
    let working = upscaled.as_ref().unwrap_or(src);
    let gray = rgb_to_gray(working);
    let cl = clahe(&gray, 2.5, (8, 8))?;
    let k_size = ((f64::from(min_dim) * 0.05) as usize | 1).max(5);
    let blackhat = blackhat_rect(&cl, k_size)?;
    let enhanced = subtract_saturating(&cl, &blackhat)?;
    let blur = gaussian_blur_sigma1(&enhanced)?;
    let sharpened = add_weighted_saturating(&enhanced, 1.3, &blur, -0.3, 0.0)?;
    Ok(gray_to_rgb(&sharpened))
}
