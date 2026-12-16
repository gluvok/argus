//! JPEG/MPO decode through libjpeg-turbo, bit-identical to Pillow (Task X1).
//!
//! Pillow decodes JPEG with libjpeg-turbo using libjpeg defaults: the accurate
//! integer DCT (`JDCT_ISLOW`), "fancy" (triangle-filter) chroma upsampling, and
//! the libjpeg YCbCr-to-RGB conversion. TurboJPEG's `tj3Decompress8` uses the
//! same defaults (`TJPARAM_FASTDCT` = 0, `TJPARAM_FASTUPSAMPLE` = 0), and the
//! crate's `set_fast_upsample` documents "smooth upsampling" as the default, so
//! no knob is turned here. The vendored library is libjpeg-turbo 3.1.0.
//!
//! The first frame is decoded; an MPO's extra pictures follow the first EOI and
//! are never read, matching Pillow's primary-image behaviour.

use image::DynamicImage;
use image::RgbImage;
use image::metadata::Orientation;
use turbojpeg::{Colorspace, Decompressor, Image, PixelFormat};

use super::{InvalidImage, check_pixel_budget};

/// Cap on progressive scans per image. Real progressive files use well under 20;
/// an unbounded count lets a small upload burn CPU (libjpeg-turbo advisory on
/// progressive JPEG scan bombs).
const MAX_PROGRESSIVE_SCANS: u32 = 100;

const RGB_CHANNELS: usize = 3;
const SOI: [u8; 2] = [0xFF, 0xD8];
const EXIF_PREFIX: &[u8] = b"Exif\0\0";
const MARKER_APP1: u8 = 0xE1;
const MARKER_SOS: u8 = 0xDA;
const MARKER_EOI: u8 = 0xD9;

/// Decode a JPEG into an EXIF-oriented RGB image.
///
/// The header is read first so the pixel budget is enforced before any pixel
/// buffer exists. Returns `Ok(None)` for CMYK/YCCK JPEGs, which TurboJPEG cannot
/// convert to RGB; the caller decodes those through the `image` crate.
pub(super) fn decode(bytes: &[u8], error_prefix: &str) -> Result<Option<RgbImage>, InvalidImage> {
    let corrupt = || {
        InvalidImage::new(format!(
            "{error_prefix}: corrupted or truncated image data."
        ))
    };

    let mut decompressor = Decompressor::new().map_err(|_| corrupt())?;
    decompressor
        .set_scan_limit(MAX_PROGRESSIVE_SCANS)
        .map_err(|_| corrupt())?;
    let header = decompressor.read_header(bytes).map_err(|_| corrupt())?;

    if matches!(header.colorspace, Colorspace::CMYK | Colorspace::YCCK) {
        return Ok(None);
    }

    let width = u32::try_from(header.width).map_err(|_| corrupt())?;
    let height = u32::try_from(header.height).map_err(|_| corrupt())?;
    check_pixel_budget(width, height)?;

    let pitch = header.width * RGB_CHANNELS;
    let mut image = Image {
        pixels: vec![0u8; pitch * header.height],
        width: header.width,
        pitch,
        height: header.height,
        format: PixelFormat::RGB,
    };
    decompressor
        .decompress(bytes, image.as_deref_mut())
        .map_err(|_| corrupt())?;

    let rgb = RgbImage::from_raw(width, height, image.pixels).ok_or_else(corrupt)?;
    let mut dynamic = DynamicImage::ImageRgb8(rgb);
    dynamic.apply_orientation(exif_orientation(bytes));
    Ok(Some(dynamic.into_rgb8()))
}

/// EXIF orientation of the first `Exif` APP1 segment before the scan data, as
/// Pillow reads it. Missing, malformed or out-of-range values mean no transform.
fn exif_orientation(bytes: &[u8]) -> Orientation {
    exif_chunk(bytes)
        .and_then(Orientation::from_exif_chunk)
        .unwrap_or(Orientation::NoTransforms)
}

/// TIFF payload (after the `Exif\0\0` prefix) of the first Exif APP1 segment.
fn exif_chunk(bytes: &[u8]) -> Option<&[u8]> {
    let mut rest = bytes.strip_prefix(&SOI)?;
    loop {
        // Skip fill bytes, then read the marker code.
        let after_ff = rest.strip_prefix(&[0xFF])?;
        let skip = after_ff.iter().take_while(|&&b| b == 0xFF).count();
        let (&marker, after_marker) = after_ff[skip..].split_first()?;
        if marker == MARKER_SOS || marker == MARKER_EOI {
            return None;
        }
        // Standalone markers (TEM, RSTn) carry no length.
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            rest = after_marker;
            continue;
        }
        let (len_bytes, body) = after_marker.split_first_chunk::<2>()?;
        let payload_len = usize::from(u16::from_be_bytes(*len_bytes)).checked_sub(2)?;
        let (payload, next) = body.split_at_checked(payload_len)?;
        if marker == MARKER_APP1
            && let Some(tiff) = payload.strip_prefix(EXIF_PREFIX)
        {
            return Some(tiff);
        }
        rest = next;
    }
}
