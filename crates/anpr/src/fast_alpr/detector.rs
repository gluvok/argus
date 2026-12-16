//! Fast-ALPR YOLOv9-s-608 end-to-end license plate detector.

use image::RgbImage;
use ndarray::Array4;
use ort::{inputs, session::Session, value::Tensor};

use crate::api_types::ServiceError;
use crate::imgops::{ChannelOrder, resize_linear_rgb_ordered};

/// Model input side length (608x608).
pub const DETECTOR_INPUT_SIZE: u32 = 608;
/// Confidence threshold matching `app/services/ocr/fast_alpr/engine.py`.
pub const DETECTOR_CONF_THRESH: f32 = 0.25;
const PAD_BYTE: u8 = 114;

/// A single plate bounding-box detection from the Fast-ALPR detector.
#[derive(Debug, Clone, PartialEq)]
pub struct PlateDetection {
    pub bbox: [i32; 4],
    pub conf: f32,
}

/// Letterbox metadata needed to rescale detector coordinates back to image space.
pub struct LetterboxPrep {
    pub tensor: Array4<f32>,
    pub ratio: f64,
    /// Un-rounded half-padding (`dw`, `dh`). `open-image-models` rescales boxes with these
    /// floats even though the border itself is drawn with rounded integers.
    pub pad_x: f64,
    pub pad_y: f64,
}

/// Letterbox an `RgbImage` into a `f32[1, 3, 608, 608]` NCHW RGB tensor.
///
/// The resize runs on a BGR-ordered buffer, as cv2 receives it in Python.
/// Mirrors `open_image_models.detection.core.yolo_v9.preprocess` (Python rounds half to even).
pub fn letterbox_detector(img: &RgbImage) -> Result<LetterboxPrep, ServiceError> {
    let (src_w, src_h) = img.dimensions();
    if src_w == 0 || src_h == 0 {
        return Err(ServiceError::new(
            "Fast-ALPR detector received empty image",
            500,
        ));
    }
    let side = f64::from(DETECTOR_INPUT_SIZE);
    let ratio = (side / f64::from(src_w)).min(side / f64::from(src_h));
    let new_w = ((f64::from(src_w) * ratio).round_ties_even() as u32).clamp(1, DETECTOR_INPUT_SIZE);
    let new_h = ((f64::from(src_h) * ratio).round_ties_even() as u32).clamp(1, DETECTOR_INPUT_SIZE);
    let pad_x = (side - f64::from(new_w)) / 2.0;
    let pad_y = (side - f64::from(new_h)) / 2.0;
    let left = (pad_x - 0.1).round_ties_even().max(0.0) as usize;
    let top = (pad_y - 0.1).round_ties_even().max(0.0) as usize;

    let resized = if (src_w, src_h) == (new_w, new_h) {
        img.clone()
    } else {
        resize_linear_rgb_ordered(img, new_w, new_h, ChannelOrder::Bgr)
            .map_err(|_| ServiceError::new("Fast-ALPR detector resize failed", 500))?
    };

    let side_usize = DETECTOR_INPUT_SIZE as usize;
    let mut tensor = Array4::from_elem((1, 3, side_usize, side_usize), f32::from(PAD_BYTE) / 255.0);
    for (x, y, px) in resized.enumerate_pixels() {
        let dst_y = top + y as usize;
        let dst_x = left + x as usize;
        if dst_y < side_usize && dst_x < side_usize {
            for (c, &v) in px.0.iter().enumerate() {
                tensor[[0, c, dst_y, dst_x]] = f32::from(v) / 255.0;
            }
        }
    }

    Ok(LetterboxPrep {
        tensor,
        ratio,
        pad_x,
        pad_y,
    })
}

fn rescale_coord(coord: f32, pad: f64, ratio: f64, max_dim: u32) -> i32 {
    let max_i = i32::try_from(max_dim).unwrap_or(i32::MAX);
    let val = ((f64::from(coord) - pad) / ratio) as i32;
    val.clamp(0, max_i)
}

/// Run the Fast-ALPR end-to-end plate detector on `img`.
pub fn detect_plates(
    session: &mut Session,
    img: &RgbImage,
) -> Result<Vec<PlateDetection>, ServiceError> {
    let prep = letterbox_detector(img)?;
    let (img_w, img_h) = img.dimensions();
    let input = Tensor::from_array(prep.tensor)
        .map_err(|_| ServiceError::new("Fast-ALPR detector tensor creation failed", 500))?;
    let outputs = session
        .run(inputs!["images" => input])
        .map_err(|_| ServiceError::new("Fast-ALPR detector inference failed", 500))?;
    let out = outputs["output0"]
        .try_extract_array::<f32>()
        .map_err(|_| ServiceError::new("Fast-ALPR detector output extraction failed", 500))?;

    let shape = out.shape();
    if shape.len() != 2 || shape[1] != 7 {
        return Err(ServiceError::new(
            "Fast-ALPR detector output shape mismatch",
            500,
        ));
    }

    let mut detections = Vec::new();
    for row in 0..shape[0] {
        let conf = out[[row, 6]];
        if !conf.is_finite() || conf < DETECTOR_CONF_THRESH {
            continue;
        }
        let x1 = rescale_coord(out[[row, 1]], prep.pad_x, prep.ratio, img_w);
        let y1 = rescale_coord(out[[row, 2]], prep.pad_y, prep.ratio, img_h);
        let x2 = rescale_coord(out[[row, 3]], prep.pad_x, prep.ratio, img_w);
        let y2 = rescale_coord(out[[row, 4]], prep.pad_y, prep.ratio, img_h);
        if x2 > x1 && y2 > y1 {
            detections.push(PlateDetection {
                bbox: [x1, y1, x2, y2],
                conf,
            });
        }
    }
    Ok(detections)
}
