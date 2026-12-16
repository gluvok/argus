//! Upload validation and single-pass, EXIF-oriented decode (Task A3).
//!
//! JPEG/MPO decode through libjpeg-turbo (`jpeg`, Task X1) so pixels match
//! Pillow bit for bit; PNG, WEBP and BMP decode through the `image` crate.

pub mod constants;
pub mod error;
mod jpeg;

use std::fs;
use std::io::Cursor;
use std::path::Path;

use image::error::LimitErrorKind;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageError, ImageFormat, ImageReader, RgbImage};

use constants::{ALLOWED_FORMAT_NAMES, ALLOWED_MIME_LIST};
pub use constants::{
    ALLOWED_IMAGE_MIME_TYPES, MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS, image_limits,
};
pub use error::InvalidImage;

/// Validate content type, non-empty bytes, and image format, then decode into an
/// EXIF-oriented RGB image in a single pass with explicit memory and pixel bounds.
pub fn decode_image(bytes: &[u8], content_type: Option<&str>) -> Result<RgbImage, InvalidImage> {
    validate_content_type(content_type)?;

    if bytes.is_empty() {
        return Err(InvalidImage::new("Uploaded image file is empty."));
    }

    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| InvalidImage::new("Uploaded file is not a valid image."))?;

    let format = reader
        .format()
        .ok_or_else(|| InvalidImage::new("Uploaded file is not a valid image."))?;

    if !is_allowed_format(format) {
        return Err(InvalidImage::new(format!(
            "Unsupported image format '{}'. Allowed formats: {ALLOWED_FORMAT_NAMES}.",
            format_label(format)
        )));
    }

    decode_with_limits(reader, bytes, "Uploaded file is not a valid image")
}

/// Decode polymorphic raw image bytes (without upload MIME validation) into an
/// EXIF-oriented RGB image, matching `app.services.image_processing.loader.load_rgb`.
pub fn load_rgb_bytes(bytes: &[u8]) -> Result<RgbImage, InvalidImage> {
    if bytes.is_empty() {
        return Err(InvalidImage::new(
            "Could not decode uploaded image: empty input.",
        ));
    }

    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| {
            InvalidImage::new("Could not decode uploaded image: unrecognized image data.")
        })?;

    if reader.format().is_none() {
        return Err(InvalidImage::new(
            "Could not decode uploaded image: unrecognized image format.",
        ));
    }

    decode_with_limits(reader, bytes, "Could not decode uploaded image")
}

/// Read an image file from `path` (closing the handle before decoding) and return
/// an EXIF-oriented RGB image.
pub fn load_rgb_path(path: &Path) -> Result<RgbImage, InvalidImage> {
    let bytes = fs::read(path).map_err(|_| {
        InvalidImage::new("Could not decode uploaded image: failed to read image file.")
    })?;
    load_rgb_bytes(&bytes)
}

/// Convert a packed 4-channel BGRA pixel slice (`B, G, R, A`) into an `RgbImage`.
pub fn bgra_to_rgb(width: u32, height: u32, bgra: &[u8]) -> Result<RgbImage, InvalidImage> {
    let expected = expected_len(width, height, 4)?;
    if bgra.len() != expected {
        return Err(InvalidImage::new(
            "Could not decode uploaded image: BGRA buffer length mismatch.",
        ));
    }
    let mut rgb = Vec::with_capacity(expected_len(width, height, 3)?);
    for px in bgra.as_chunks::<4>().0 {
        rgb.push(px[2]);
        rgb.push(px[1]);
        rgb.push(px[0]);
    }
    RgbImage::from_raw(width, height, rgb)
        .ok_or_else(|| InvalidImage::new("Could not decode uploaded image: invalid dimensions."))
}

/// Convert a packed 1-channel grayscale pixel slice into an `RgbImage`.
pub fn gray_to_rgb(width: u32, height: u32, gray: &[u8]) -> Result<RgbImage, InvalidImage> {
    let expected = expected_len(width, height, 1)?;
    if gray.len() != expected {
        return Err(InvalidImage::new(
            "Could not decode uploaded image: grayscale buffer length mismatch.",
        ));
    }
    let mut rgb = Vec::with_capacity(expected_len(width, height, 3)?);
    for &luma in gray {
        rgb.extend_from_slice(&[luma, luma, luma]);
    }
    RgbImage::from_raw(width, height, rgb)
        .ok_or_else(|| InvalidImage::new("Could not decode uploaded image: invalid dimensions."))
}

/// Create a zero-filled RGB frame for model warm-up.
#[must_use]
pub fn make_dummy_frame(height: u32, width: u32) -> RgbImage {
    RgbImage::new(width, height)
}

fn validate_content_type(content_type: Option<&str>) -> Result<(), InvalidImage> {
    let Some(raw) = content_type else {
        return Ok(());
    };
    if raw.is_empty() {
        return Ok(());
    }
    let clean = raw
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if clean != "application/octet-stream" && !ALLOWED_IMAGE_MIME_TYPES.contains(&clean.as_str()) {
        return Err(InvalidImage::new(format!(
            "Unsupported content type '{raw}'. Allowed types: {ALLOWED_MIME_LIST}."
        )));
    }
    Ok(())
}

fn is_allowed_format(format: ImageFormat) -> bool {
    matches!(
        format,
        ImageFormat::Jpeg | ImageFormat::Png | ImageFormat::WebP | ImageFormat::Bmp
    )
}

fn format_label(format: ImageFormat) -> &'static str {
    match format {
        ImageFormat::Png => "PNG",
        ImageFormat::Jpeg => "JPEG",
        ImageFormat::Gif => "GIF",
        ImageFormat::WebP => "WEBP",
        ImageFormat::Pnm => "PNM",
        ImageFormat::Tiff => "TIFF",
        ImageFormat::Tga => "TGA",
        ImageFormat::Dds => "DDS",
        ImageFormat::Bmp => "BMP",
        ImageFormat::Ico => "ICO",
        ImageFormat::Hdr => "HDR",
        ImageFormat::OpenExr => "EXR",
        ImageFormat::Farbfeld => "FARBFELD",
        ImageFormat::Avif => "AVIF",
        ImageFormat::Qoi => "QOI",
        _ => "UNKNOWN",
    }
}

/// Route JPEG to libjpeg-turbo and every other format to the `image` crate.
fn decode_with_limits(
    reader: ImageReader<Cursor<&[u8]>>,
    bytes: &[u8],
    error_prefix: &str,
) -> Result<RgbImage, InvalidImage> {
    if reader.format() == Some(ImageFormat::Jpeg)
        && let Some(rgb) = jpeg::decode(bytes, error_prefix)?
    {
        return Ok(rgb);
    }
    decode_with_image_crate(reader, error_prefix)
}

/// Reject images over [`MAX_IMAGE_PIXELS`] from their declared dimensions alone.
pub(crate) fn check_pixel_budget(width: u32, height: u32) -> Result<(), InvalidImage> {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels > MAX_IMAGE_PIXELS {
        return Err(InvalidImage::new(format!(
            "Image dimensions exceed permitted budget: {width}x{height} ({pixels} pixels) exceeds maximum of {MAX_IMAGE_PIXELS} pixels."
        )));
    }
    Ok(())
}

fn decode_with_image_crate(
    mut reader: ImageReader<Cursor<&[u8]>>,
    error_prefix: &str,
) -> Result<RgbImage, InvalidImage> {
    let mut limits = image_limits();
    reader.limits(limits.clone());

    let mut decoder = reader
        .into_decoder()
        .map_err(|err| map_image_error(&err, error_prefix))?;

    let (width, height) = decoder.dimensions();
    check_pixel_budget(width, height)?;

    limits
        .reserve(decoder.total_bytes())
        .map_err(|err| map_image_error(&err, error_prefix))?;

    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dynamic =
        DynamicImage::from_decoder(decoder).map_err(|err| map_image_error(&err, error_prefix))?;
    dynamic.apply_orientation(orientation);
    Ok(dynamic.into_rgb8())
}

fn map_image_error(err: &ImageError, prefix: &str) -> InvalidImage {
    let message = match err {
        ImageError::Limits(limit) => match limit.kind() {
            LimitErrorKind::DimensionError => {
                "Image dimensions exceed permitted budget: image dimensions exceed maximum allowed size."
                    .to_owned()
            }
            LimitErrorKind::InsufficientMemory => {
                "Image dimensions exceed permitted budget: decoded buffer exceeds permitted allocation budget."
                    .to_owned()
            }
            _ => "Image dimensions exceed permitted budget: decoder limits exceeded.".to_owned(),
        },
        ImageError::Decoding(_) => format!("{prefix}: corrupted or truncated image data."),
        ImageError::Unsupported(_) => {
            format!("{prefix}: unsupported image encoding or color format.")
        }
        ImageError::IoError(_) => format!("{prefix}: unexpected end of image data."),
        ImageError::Parameter(_) => format!("{prefix}: invalid image parameters."),
        ImageError::Encoding(_) => format!("{prefix}: image encoding error."),
    };
    InvalidImage::new(message)
}

fn expected_len(width: u32, height: u32, channels: usize) -> Result<usize, InvalidImage> {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels > MAX_IMAGE_PIXELS {
        return Err(InvalidImage::new(format!(
            "Image dimensions exceed permitted budget: {width}x{height} ({pixels} pixels) exceeds maximum of {MAX_IMAGE_PIXELS} pixels."
        )));
    }
    usize::try_from(pixels)
        .ok()
        .and_then(|p| p.checked_mul(channels))
        .ok_or_else(|| {
            InvalidImage::new("Image dimensions exceed permitted budget: buffer size overflow.")
        })
}
