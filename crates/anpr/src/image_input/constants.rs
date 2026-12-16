//! Validation constants and explicit decoding limits for upload decoding.

use image::Limits;

/// Maximum permitted pixel count (`width * height`).
///
/// **Deviation from Python (`178,956,970` px = `2 * Pillow.MAX_IMAGE_PIXELS`):**
/// Measured in Docker (`linux/arm64`) on a `13377x13377` (`178,944,129` px) RGB8 PNG:
/// single-decode peak RSS reached `522.67 MiB` (`514.50 MiB` above `8.16 MiB` baseline),
/// plus a `511.96 MiB` RGB copy (`1,026.46 MiB` per request, or `4,105.85 MiB` for
/// 4 concurrent decodes + copies — exceeding 4 GB Pi RAM before OS, ONNX models,
/// or RGBA8/EXIF buffers). First lowered to `67,108,864` px (`64 MiPx`, `8192x8192`).
///
/// That was still too high for the whole pipeline: Gate B measured the release
/// build serving a `8192x8192` JPEG (the decode, the RGB copy, the resize and
/// CLAHE buffers and the OCR crops) at 1.88 GiB peak for one request and
/// `4 x 8192^2 = 3.79 GiB` peak for four concurrent requests, which does not
/// leave room for the models on a 4 GB Pi. Lowered to `25,000,000` px, which
/// still admits a `6000x4000` camera frame (24 MP): `4 x 6000x4000 = 2.04 GiB`
/// peak for four concurrent requests in the same measurement.
/// [`image_limits`] derives `max_alloc` from this value.
pub const MAX_IMAGE_PIXELS: u64 = 25_000_000;

/// Maximum permitted single-axis image dimension for `image::Limits`.
pub const MAX_IMAGE_DIMENSION: u32 = 65_535;

/// Allowed upload MIME types (after parameter stripping and ASCII lowercasing).
/// `application/octet-stream` is handled alongside this allowlist in `decode_image`.
pub const ALLOWED_IMAGE_MIME_TYPES: &[&str] = &[
    "image/jpeg",
    "image/jpg",
    "image/pjpeg",
    "image/png",
    "image/x-png",
    "image/webp",
    "image/bmp",
    "image/x-ms-bmp",
];

pub(crate) const ALLOWED_FORMAT_NAMES: &str = "BMP, JPEG, MPO, PNG, WEBP";
pub(crate) const ALLOWED_MIME_LIST: &str = "image/jpeg, image/png, image/webp, image/bmp";

/// Explicit resource bounds enforced by `image` decoders before buffer allocation.
#[must_use]
pub fn image_limits() -> Limits {
    let mut limits = Limits::no_limits();
    limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
    limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
    limits.max_alloc = Some(MAX_IMAGE_PIXELS.saturating_mul(4));
    limits
}
