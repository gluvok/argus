//! `cv2.resize` `INTER_LINEAR` / `INTER_CUBIC` on 8-bit images, bit-exact against
//! opencv-python 5.1.0 on aarch64 running single-threaded (`cv2.setNumThreads(0)`).
//!
//! That build answers a resize from the first of three implementations that accepts it, and
//! each rounds differently, so this module reproduces the whole chain:
//!
//! 1. `INTER_LINEAR` goes to the KleidiCV 26.09 HAL (`kleidicv`) for 1 and 3 channels when
//!    its gate and size rules allow (most letterbox and OCR resizes);
//! 2. otherwise 1-channel `INTER_LINEAR` goes to carotene (`carotene`), which takes the
//!    single-thread 1-channel horizontal upscales above 1.4x that KleidiCV declines;
//! 3. everything else, and every `INTER_CUBIC`, runs OpenCV's own `resizeGeneric_`
//!    (`cv_generic`), except exact 2x linear downscales (`fx = fy = 0.5` on odd sides),
//!    which OpenCV turns into its `INTER_AREA` 2x2 kernel.
//!
//! The vector lanes of these kernels see interleaved elements, not pixels, so the result for
//! 3 channels can depend on the channel order in memory: a BGR buffer and its RGB twin do not
//! always resize to channel-swapped twins (on the golden corpus a few percent of linear
//! letterbox and RapidOCR resizes differ). Resize the buffer in the order the Python pipeline
//! hands to cv2; [`resize_linear_rgb_ordered`] does that for an `RgbImage` whose Python twin
//! was BGR. Bit-exact for 1 and 3 channels; other channel counts use the OpenCV generic path.

mod carotene;
mod cv_generic;
mod kleidicv;

use image::{GrayImage, RgbImage};

use super::error::{ImgOpsError, validate_raw_image};

/// Memory order of a 3-channel buffer as the Python pipeline hands it to cv2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelOrder {
    /// Channels as stored (`RgbImage` order).
    Rgb,
    /// Channels reversed (OpenCV / ultralytics BGR).
    Bgr,
}

#[derive(Clone, Copy)]
enum Interpolation {
    Linear,
    Cubic,
}

/// Geometry of one resize call: sizes plus cv2's `inv_scale` (`dsize / ssize` or `fx`, `fy`).
#[derive(Clone, Copy)]
struct ResizeRequest {
    w: usize,
    h: usize,
    ch: usize,
    dw: usize,
    dh: usize,
    inv_x: f64,
    inv_y: f64,
}

/// Computes OpenCV output dimensions for `(fx, fy)` using `round_ties_even`.
pub fn scaled_dims(src_w: u32, src_h: u32, fx: f64, fy: f64) -> Result<(u32, u32), ImgOpsError> {
    if src_w == 0 || src_h == 0 {
        return Err(ImgOpsError::InvalidDimensions {
            width: src_w,
            height: src_h,
            channels: 1,
        });
    }
    if !fx.is_finite() || !fy.is_finite() || fx <= 0.0 || fy <= 0.0 {
        return Err(ImgOpsError::InvalidScale { fx, fy });
    }
    let dw = (f64::from(src_w) * fx).round_ties_even();
    let dh = (f64::from(src_h) * fy).round_ties_even();
    if dw < 1.0 || dh < 1.0 || dw > f64::from(u32::MAX) || dh > f64::from(u32::MAX) {
        return Err(ImgOpsError::InvalidScale { fx, fy });
    }
    Ok((dw as u32, dh as u32))
}

/// Rejects empty outputs and outputs whose byte length does not fit `usize`.
fn validate_output(dst_w: u32, dst_h: u32, channels: usize) -> Result<(), ImgOpsError> {
    (dst_w as usize)
        .checked_mul(dst_h as usize)
        .and_then(|px| px.checked_mul(channels))
        .filter(|&len| len > 0)
        .map(|_| ())
        .ok_or(ImgOpsError::InvalidDimensions {
            width: dst_w,
            height: dst_h,
            channels,
        })
}

fn request(
    src_w: u32,
    src_h: u32,
    channels: usize,
    dst: (u32, u32),
    inv: (f64, f64),
) -> ResizeRequest {
    ResizeRequest {
        w: src_w as usize,
        h: src_h as usize,
        ch: channels,
        dw: dst.0 as usize,
        dh: dst.1 as usize,
        inv_x: inv.0,
        inv_y: inv.1,
    }
}

fn dsize_request(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    dst_w: u32,
    dst_h: u32,
) -> Result<ResizeRequest, ImgOpsError> {
    validate_raw_image(src, src_w, src_h, channels)?;
    validate_output(dst_w, dst_h, channels)?;
    let inv = (
        f64::from(dst_w) / f64::from(src_w),
        f64::from(dst_h) / f64::from(src_h),
    );
    Ok(request(src_w, src_h, channels, (dst_w, dst_h), inv))
}

fn scale_request(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    fx: f64,
    fy: f64,
) -> Result<(u32, u32, ResizeRequest), ImgOpsError> {
    validate_raw_image(src, src_w, src_h, channels)?;
    let (dst_w, dst_h) = scaled_dims(src_w, src_h, fx, fy)?;
    validate_output(dst_w, dst_h, channels)?;
    let req = request(src_w, src_h, channels, (dst_w, dst_h), (fx, fy));
    Ok((dst_w, dst_h, req))
}

/// cv2's dispatch: copy when the size is unchanged, then the HAL chain or OpenCV itself.
fn run(src: &[u8], req: &ResizeRequest, interp: Interpolation) -> Vec<u8> {
    if req.dw == req.w && req.dh == req.h {
        return src.to_vec();
    }
    match interp {
        Interpolation::Cubic => cv_generic::cubic(src, req),
        Interpolation::Linear => kleidicv::try_resize(src, req)
            .or_else(|| carotene::try_resize(src, req))
            .unwrap_or_else(|| {
                if cv_generic::is_area_half(req) {
                    cv_generic::area_half(src, req)
                } else {
                    cv_generic::linear(src, req)
                }
            }),
    }
}

/// Resizes an interleaved row-major `u8` image to `(dst_w, dst_h)` using `INTER_LINEAR`.
pub fn resize_linear(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>, ImgOpsError> {
    let req = dsize_request(src, src_w, src_h, channels, dst_w, dst_h)?;
    Ok(run(src, &req, Interpolation::Linear))
}

/// Resizes an interleaved row-major `u8` image by `(fx, fy)` using `INTER_LINEAR`.
pub fn resize_linear_scale(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    fx: f64,
    fy: f64,
) -> Result<(u32, u32, Vec<u8>), ImgOpsError> {
    let (dst_w, dst_h, req) = scale_request(src, src_w, src_h, channels, fx, fy)?;
    Ok((dst_w, dst_h, run(src, &req, Interpolation::Linear)))
}

/// Resizes an interleaved row-major `u8` image to `(dst_w, dst_h)` using `INTER_CUBIC` (`a=-0.75`).
pub fn resize_cubic(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>, ImgOpsError> {
    let req = dsize_request(src, src_w, src_h, channels, dst_w, dst_h)?;
    Ok(run(src, &req, Interpolation::Cubic))
}

/// Resizes an interleaved row-major `u8` image by `(fx, fy)` using `INTER_CUBIC` (`a=-0.75`).
pub fn resize_cubic_scale(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    fx: f64,
    fy: f64,
) -> Result<(u32, u32, Vec<u8>), ImgOpsError> {
    let (dst_w, dst_h, req) = scale_request(src, src_w, src_h, channels, fx, fy)?;
    Ok((dst_w, dst_h, run(src, &req, Interpolation::Cubic)))
}

fn rgb_from_raw(w: u32, h: u32, data: Vec<u8>) -> Result<RgbImage, ImgOpsError> {
    RgbImage::from_raw(w, h, data).ok_or(ImgOpsError::InvalidDimensions {
        width: w,
        height: h,
        channels: 3,
    })
}

fn gray_from_raw(w: u32, h: u32, data: Vec<u8>) -> Result<GrayImage, ImgOpsError> {
    GrayImage::from_raw(w, h, data).ok_or(ImgOpsError::InvalidDimensions {
        width: w,
        height: h,
        channels: 1,
    })
}

/// Reverses the channel order of packed 3-channel pixels (RGB to BGR and back).
pub fn swap_rb(data: &[u8]) -> Vec<u8> {
    data.as_chunks::<3>()
        .0
        .iter()
        .flat_map(|&[r, g, b]| [b, g, r])
        .collect()
}

/// Resizes an `RgbImage` to `(dst_w, dst_h)` using `INTER_LINEAR`, exactly as cv2 does when
/// handed the pixels in `order`; the result is returned in RGB order either way.
pub fn resize_linear_rgb_ordered(
    src: &RgbImage,
    dst_w: u32,
    dst_h: u32,
    order: ChannelOrder,
) -> Result<RgbImage, ImgOpsError> {
    let (w, h) = src.dimensions();
    let data = match order {
        ChannelOrder::Rgb => resize_linear(src.as_raw(), w, h, 3, dst_w, dst_h)?,
        ChannelOrder::Bgr => {
            let bgr = resize_linear(&swap_rb(src.as_raw()), w, h, 3, dst_w, dst_h)?;
            swap_rb(&bgr)
        }
    };
    rgb_from_raw(dst_w, dst_h, data)
}

/// Resizes an `RgbImage` to `(dst_w, dst_h)` using `INTER_LINEAR` on the RGB-ordered buffer.
pub fn resize_linear_rgb(src: &RgbImage, dst_w: u32, dst_h: u32) -> Result<RgbImage, ImgOpsError> {
    resize_linear_rgb_ordered(src, dst_w, dst_h, ChannelOrder::Rgb)
}

/// Resizes a `GrayImage` to `(dst_w, dst_h)` using `INTER_LINEAR`.
pub fn resize_linear_gray(
    src: &GrayImage,
    dst_w: u32,
    dst_h: u32,
) -> Result<GrayImage, ImgOpsError> {
    let data = resize_linear(src.as_raw(), src.width(), src.height(), 1, dst_w, dst_h)?;
    gray_from_raw(dst_w, dst_h, data)
}

/// Resizes an `RgbImage` to `(dst_w, dst_h)` using `INTER_CUBIC` on the RGB-ordered buffer.
pub fn resize_cubic_rgb(src: &RgbImage, dst_w: u32, dst_h: u32) -> Result<RgbImage, ImgOpsError> {
    let data = resize_cubic(src.as_raw(), src.width(), src.height(), 3, dst_w, dst_h)?;
    rgb_from_raw(dst_w, dst_h, data)
}

/// Resizes an `RgbImage` by `(fx, fy)` using `INTER_CUBIC` on the RGB-ordered buffer.
pub fn resize_cubic_rgb_scale(src: &RgbImage, fx: f64, fy: f64) -> Result<RgbImage, ImgOpsError> {
    let (dst_w, dst_h, data) =
        resize_cubic_scale(src.as_raw(), src.width(), src.height(), 3, fx, fy)?;
    rgb_from_raw(dst_w, dst_h, data)
}

/// Resizes a `GrayImage` to `(dst_w, dst_h)` using `INTER_CUBIC`.
pub fn resize_cubic_gray(
    src: &GrayImage,
    dst_w: u32,
    dst_h: u32,
) -> Result<GrayImage, ImgOpsError> {
    let data = resize_cubic(src.as_raw(), src.width(), src.height(), 1, dst_w, dst_h)?;
    gray_from_raw(dst_w, dst_h, data)
}
