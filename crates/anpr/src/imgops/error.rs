//! Error types and boundary validation helpers for `anpr::imgops`.

use image::GrayImage;

/// Errors returned by image processing operations when inputs fail validation.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ImgOpsError {
    /// Image width, height, or channel count is zero or unsupported.
    #[error("invalid image dimensions {width}x{height}x{channels}")]
    InvalidDimensions {
        width: u32,
        height: u32,
        channels: usize,
    },
    /// Raw slice length does not match `width * height * channels`.
    #[error(
        "buffer length {actual} does not match expected {expected} ({width}x{height}x{channels})"
    )]
    BufferLengthMismatch {
        expected: usize,
        actual: usize,
        width: u32,
        height: u32,
        channels: usize,
    },
    /// Binary image operation received images of different dimensions.
    #[error("mismatched image dimensions: {left_w}x{left_h} vs {right_w}x{right_h}")]
    DimensionMismatch {
        left_w: u32,
        left_h: u32,
        right_w: u32,
        right_h: u32,
    },
    /// Resize scale factor is non-finite, non-positive, or produces zero output size.
    #[error("invalid resize scale ({fx}, {fy})")]
    InvalidScale { fx: f64, fy: f64 },
    /// Morphological kernel size must be odd and at least 1.
    #[error("invalid kernel size {ksize} (must be odd and >= 1)")]
    InvalidKernelSize { ksize: usize },
    /// CLAHE clip limit or tile grid dimensions are invalid.
    #[error("invalid CLAHE parameters: clip_limit={clip_limit}, tiles={tiles_x}x{tiles_y}")]
    InvalidClaheParams {
        clip_limit: f64,
        tiles_x: usize,
        tiles_y: usize,
    },
}

pub(crate) fn validate_raw_image(
    src: &[u8],
    width: u32,
    height: u32,
    channels: usize,
) -> Result<(), ImgOpsError> {
    if width == 0 || height == 0 || channels == 0 {
        return Err(ImgOpsError::InvalidDimensions {
            width,
            height,
            channels,
        });
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(channels))
        .ok_or(ImgOpsError::InvalidDimensions {
            width,
            height,
            channels,
        })?;
    if src.len() != expected {
        return Err(ImgOpsError::BufferLengthMismatch {
            expected,
            actual: src.len(),
            width,
            height,
            channels,
        });
    }
    Ok(())
}

pub(crate) fn validate_matching_gray(a: &GrayImage, b: &GrayImage) -> Result<(), ImgOpsError> {
    if a.dimensions() != b.dimensions() {
        return Err(ImgOpsError::DimensionMismatch {
            left_w: a.width(),
            left_h: a.height(),
            right_w: b.width(),
            right_h: b.height(),
        });
    }
    Ok(())
}

#[inline]
pub(crate) fn saturate_u8_f32(value: f32) -> u8 {
    value.round_ties_even().clamp(0.0, 255.0) as u8
}
