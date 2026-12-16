//! YOLO26n preprocessing (640x640 letterbox), ONNX inference, NMS, and cropping.

use std::sync::OnceLock;

use image::RgbImage;
use image::imageops::crop_imm;
use ndarray::{Array4, ArrayD, ArrayViewD};
use ort::inputs;
use ort::session::Session;
use ort::value::Tensor;
use parking_lot::Mutex;
use tracing::warn;

use crate::image_input::make_dummy_frame;
use crate::imgops::{ChannelOrder, resize_linear_rgb_ordered};
use crate::models::load_verified;

use super::DetectorError;
use super::bbox::BoundingBox;
use super::constants::{
    DEFAULT_YOLO_IMGSZ, HUMAN_CONF_THRESH, LETTERBOX_PAD_VALUE, VEHICLE_CONF_THRESH, YOLO_MAX_DET,
    YOLO_NMS_IOU_THRESH,
};
use super::parser::{RawDetection, VehicleType, count_humans, parse_detections};

/// Detected vehicle with its cropped RGB sub-image.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedVehicle {
    pub vehicle_type: VehicleType,
    pub bbox: BoundingBox,
    pub crop: RgbImage,
}

/// Combined vehicle and human-count output from Stage 1 YOLO26n detection.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DetectionResult {
    pub vehicles: Vec<DetectedVehicle>,
    pub human_count: usize,
}

/// Geometry recorded during 640x640 letterboxing for rescaling boxes back.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxMeta {
    /// Uniform letterbox scale `min(640 / h, 640 / w)` used to size the resize.
    pub gain: f64,
    /// Effective x scale after rounding, `new_w / orig_w` (ultralytics `gain_x`).
    pub gain_x: f64,
    /// Effective y scale after rounding, `new_h / orig_h` (ultralytics `gain_y`).
    pub gain_y: f64,
    pub pad_x: f64,
    pub pad_y: f64,
    pub orig_w: u32,
    pub orig_h: u32,
}

/// Inference backend abstraction allowing deterministic raw-tensor mocks in tests.
pub trait YoloBackend: Send + Sync {
    /// Execute the YOLO model on `[1, 3, 640, 640]` RGB/255.0 input.
    fn run(&mut self, input: Array4<f32>) -> Result<ArrayD<f32>, DetectorError>;
}

/// Production ONNX Runtime backend loading `yolo26n` strictly via
/// `anpr::models::load_verified("yolo26n")`.
#[derive(Default)]
pub struct OrtYoloBackend {
    session: Option<Session>,
}

impl OrtYoloBackend {
    /// Create a lazily initialized `yolo26n` ONNX Runtime backend.
    #[must_use]
    pub const fn new() -> Self {
        Self { session: None }
    }

    /// Eagerly load and verify `yolo26n` via `anpr::models::load_verified`.
    pub fn from_loaded() -> Result<Self, DetectorError> {
        let session = load_verified("yolo26n")?;
        Ok(Self {
            session: Some(session),
        })
    }

    fn session_mut(&mut self) -> Result<&mut Session, DetectorError> {
        if self.session.is_none() {
            self.session = Some(load_verified("yolo26n")?);
        }
        Ok(self.session.as_mut().expect("session initialized above"))
    }
}

impl YoloBackend for OrtYoloBackend {
    fn run(&mut self, input: Array4<f32>) -> Result<ArrayD<f32>, DetectorError> {
        let session = self.session_mut()?;
        let tensor = Tensor::from_array(input).map_err(|err| {
            warn!("failed to construct YOLO input tensor: {err}");
            DetectorError::Inference("failed to build YOLO input tensor".to_owned())
        })?;
        let outputs = session.run(inputs!["images" => tensor]).map_err(|err| {
            warn!("YOLO26n ONNX Runtime execution failed: {err}");
            DetectorError::Inference("YOLO26n ONNX Runtime inference failed".to_owned())
        })?;
        let output_val = outputs
            .get("output0")
            .ok_or_else(|| DetectorError::MalformedOutput("missing 'output0' tensor".to_owned()))?;
        let array = output_val.try_extract_array::<f32>().map_err(|err| {
            warn!("failed to extract YOLO26n output0 f32 array: {err}");
            DetectorError::MalformedOutput("output0 is not an f32 tensor".to_owned())
        })?;
        Ok(array.to_owned())
    }
}

/// Letterbox an RGB image onto a 640x640 RGB/255.0 NCHW tensor using Ultralytics
/// rounding and OpenCV-compatible bilinear interpolation (`pad = 114`).
pub fn letterbox_640(image: &RgbImage) -> Result<(Array4<f32>, LetterboxMeta), DetectorError> {
    let (orig_w, orig_h) = image.dimensions();
    let w_i32 = i32::try_from(orig_w).unwrap_or(i32::MAX);
    let h_i32 = i32::try_from(orig_h).unwrap_or(i32::MAX);
    if orig_w == 0 || orig_h == 0 {
        return Err(DetectorError::InvalidDimensions {
            width: w_i32,
            height: h_i32,
        });
    }

    let side = DEFAULT_YOLO_IMGSZ;
    let gain = (f64::from(side) / f64::from(orig_h)).min(f64::from(side) / f64::from(orig_w));
    let new_w = ((f64::from(orig_w) * gain).round_ties_even() as u32).clamp(1, side);
    let new_h = ((f64::from(orig_h) * gain).round_ties_even() as u32).clamp(1, side);
    let dw = (f64::from(side) - f64::from(new_w)) / 2.0;
    let dh = (f64::from(side) - f64::from(new_h)) / 2.0;
    let left = (dw - 0.1).round_ties_even().max(0.0) as u32;
    let top = (dh - 0.1).round_ties_even().max(0.0) as u32;

    let resized_buf;
    let src = if new_w == orig_w && new_h == orig_h {
        image
    } else {
        // ultralytics LetterBox resizes the BGR buffer; cv2 aarch64 output
        // depends on channel order (golden resize_real stage letterbox640).
        resized_buf = resize_linear_rgb_ordered(image, new_w, new_h, ChannelOrder::Bgr)?;
        &resized_buf
    };

    let tensor = fill_letterbox_tensor(src, side as usize, left as usize, top as usize);
    let meta = LetterboxMeta {
        gain,
        gain_x: f64::from(new_w) / f64::from(orig_w),
        gain_y: f64::from(new_h) / f64::from(orig_h),
        pad_x: f64::from(left),
        pad_y: f64::from(top),
        orig_w,
        orig_h,
    };
    Ok((tensor, meta))
}

fn fill_letterbox_tensor(resized: &RgbImage, side: usize, left: usize, top: usize) -> Array4<f32> {
    let pad_norm = f32::from(LETTERBOX_PAD_VALUE) / 255.0;
    let mut tensor = Array4::from_elem((1, 3, side, side), pad_norm);
    let plane = side * side;
    let data = tensor
        .as_slice_mut()
        .expect("newly allocated Array4 is standard-layout contiguous");
    let (rw, rh) = resized.dimensions();
    let raw = resized.as_raw();
    let rw_usize = rw as usize;

    for y in 0..rh as usize {
        let dy = y + top;
        if dy >= side {
            break;
        }
        for x in 0..rw_usize {
            let dx = x + left;
            if dx >= side {
                break;
            }
            let src_idx = (y * rw_usize + x) * 3;
            let dst_idx = dy * side + dx;
            data[dst_idx] = f32::from(raw[src_idx]) / 255.0;
            data[plane + dst_idx] = f32::from(raw[src_idx + 1]) / 255.0;
            data[2 * plane + dst_idx] = f32::from(raw[src_idx + 2]) / 255.0;
        }
    }
    tensor
}

/// Post-process `[1, 4 + C, A]` raw YOLO output: filter by `conf_floor`, run
/// class-agnostic NMS (`IoU > 0.5`, `max_det = 300`), and rescale to original
/// image pixel coordinates clamped to `[0, orig_w] x [0, orig_h]`.
pub fn postprocess_yolo_output(
    output: ArrayViewD<'_, f32>,
    meta: LetterboxMeta,
    conf_floor: f32,
) -> Result<Vec<RawDetection>, DetectorError> {
    let shape = output.shape();
    if shape.len() != 3 || shape[0] != 1 || shape[1] <= 4 || shape[2] == 0 {
        return Err(DetectorError::MalformedOutput(format!(
            "expected [1, >4, >0] tensor, got {shape:?}"
        )));
    }
    let num_classes = shape[1] - 4;
    let num_anchors = shape[2];

    let mut candidates = scan_anchors(&output, num_classes, num_anchors, conf_floor);
    candidates.sort_by(|a, b| b.conf.total_cmp(&a.conf));

    let kept = agnostic_nms(&candidates, YOLO_NMS_IOU_THRESH, YOLO_MAX_DET);
    Ok(rescale_detections(&kept, meta))
}

fn scan_anchors(
    output: &ArrayViewD<'_, f32>,
    num_classes: usize,
    num_anchors: usize,
    conf_floor: f32,
) -> Vec<RawDetection> {
    let mut candidates = Vec::new();
    for a in 0..num_anchors {
        let mut best_cls = 0_usize;
        let mut best_conf = f32::NEG_INFINITY;
        for c in 0..num_classes {
            let score = output[[0, 4 + c, a]];
            if score.is_finite() && score > best_conf {
                best_conf = score;
                best_cls = c;
            }
        }
        if !best_conf.is_finite() || best_conf < conf_floor {
            continue;
        }
        let cx = output[[0, 0, a]];
        let cy = output[[0, 1, a]];
        let bw = output[[0, 2, a]];
        let bh = output[[0, 3, a]];
        if !(cx.is_finite() && cy.is_finite() && bw.is_finite() && bh.is_finite()) {
            continue;
        }
        let half_w = bw * 0.5;
        let half_h = bh * 0.5;
        candidates.push(RawDetection {
            cls: best_cls,
            conf: best_conf,
            xyxy: [cx - half_w, cy - half_h, cx + half_w, cy + half_h],
        });
    }
    candidates
}

fn box_iou_f32(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn agnostic_nms(
    sorted_candidates: &[RawDetection],
    iou_thresh: f32,
    max_det: usize,
) -> Vec<RawDetection> {
    let mut kept: Vec<RawDetection> = Vec::new();
    for &cand in sorted_candidates {
        if kept
            .iter()
            .any(|k| box_iou_f32(&cand.xyxy, &k.xyxy) > iou_thresh)
        {
            continue;
        }
        kept.push(cand);
        if kept.len() >= max_det {
            break;
        }
    }
    kept
}

/// ultralytics 8.4 `ops.scale_boxes`: subtract the pad, then divide x by
/// `gain_x` and y by `gain_y` (each side's rounded resize ratio), then clip.
fn rescale_detections(kept: &[RawDetection], meta: LetterboxMeta) -> Vec<RawDetection> {
    let max_w = f64::from(meta.orig_w);
    let max_h = f64::from(meta.orig_h);
    kept.iter()
        .map(|d| {
            let x1 = ((f64::from(d.xyxy[0]) - meta.pad_x) / meta.gain_x).clamp(0.0, max_w) as f32;
            let y1 = ((f64::from(d.xyxy[1]) - meta.pad_y) / meta.gain_y).clamp(0.0, max_h) as f32;
            let x2 = ((f64::from(d.xyxy[2]) - meta.pad_x) / meta.gain_x).clamp(0.0, max_w) as f32;
            let y2 = ((f64::from(d.xyxy[3]) - meta.pad_y) / meta.gain_y).clamp(0.0, max_h) as f32;
            RawDetection {
                cls: d.cls,
                conf: d.conf,
                xyxy: [x1, y1, x2, y2],
            }
        })
        .collect()
}

static SHARED_DETECTOR: OnceLock<VehicleDetector> = OnceLock::new();

/// Stage 1 YOLO26n vehicle and person detector guarded by a poison-free
/// `parking_lot::Mutex`.
pub struct VehicleDetector {
    backend: Mutex<Box<dyn YoloBackend>>,
}

impl Default for VehicleDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl VehicleDetector {
    /// Construct a detector backed by the lazily verified `yolo26n` ONNX session.
    #[must_use]
    pub fn new() -> Self {
        Self::with_backend(OrtYoloBackend::new())
    }

    /// Construct a detector backed by a custom/mock `YoloBackend`.
    #[must_use]
    pub fn with_backend<B: YoloBackend + 'static>(backend: B) -> Self {
        Self {
            backend: Mutex::new(Box::new(backend)),
        }
    }

    /// Process-wide shared singleton `VehicleDetector`.
    #[must_use]
    pub fn shared() -> &'static Self {
        SHARED_DETECTOR.get_or_init(Self::new)
    }

    /// Pre-warm the backend with a 640x640 zero frame; errors are non-fatal.
    #[must_use]
    pub fn warm_up(&self) -> bool {
        let dummy = make_dummy_frame(DEFAULT_YOLO_IMGSZ, DEFAULT_YOLO_IMGSZ);
        let Ok((tensor, _)) = letterbox_640(&dummy) else {
            return false;
        };
        let mut backend = self.backend.lock();
        backend.run(tensor).is_ok()
    }

    /// Run letterbox preprocessing, ONNX inference, and NMS, returning rescaled
    /// post-NMS detections.
    pub fn detect_raw(&self, image: &RgbImage) -> Result<Vec<RawDetection>, DetectorError> {
        let (tensor, meta) = letterbox_640(image)?;
        let output = {
            let mut backend = self.backend.lock();
            backend.run(tensor)?
        };
        let conf_floor = VEHICLE_CONF_THRESH.min(HUMAN_CONF_THRESH);
        postprocess_yolo_output(output.view(), meta, conf_floor)
    }

    /// Detect vehicles (sorted by descending area with RGB crops) and count humans.
    pub fn detect(&self, image: &RgbImage) -> Result<DetectionResult, DetectorError> {
        let raw = self.detect_raw(image)?;
        let (width, height) = image.dimensions();
        let parsed = parse_detections(&raw, width, height, VEHICLE_CONF_THRESH)?;
        let human_count = count_humans(&raw, HUMAN_CONF_THRESH);
        let vehicles = parsed
            .into_iter()
            .map(|(vehicle_type, bbox)| {
                let crop = crop_imm(
                    image,
                    bbox.x1 as u32,
                    bbox.y1 as u32,
                    (bbox.x2 - bbox.x1) as u32,
                    (bbox.y2 - bbox.y1) as u32,
                )
                .to_image();
                DetectedVehicle {
                    vehicle_type,
                    bbox,
                    crop,
                }
            })
            .collect();
        Ok(DetectionResult {
            vehicles,
            human_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use image::RgbImage;
    use ndarray::{ArrayD, IxDyn};

    use super::{letterbox_640, postprocess_yolo_output};

    /// Top raw anchor (8148, class 7 truck) of `yolo26n.onnx` on the 640x640
    /// letterbox of `tests/images/45.jpg` (672x659), as `cx, cy, w, h, conf`,
    /// printed by Python onnxruntime 1.32 in the oracle image.
    const ANCHOR_45: [f32; 5] = [258.7857, 283.9683, 436.1954, 467.2902, 0.893_098];
    /// `golden/detections.json` `45.jpg` raw `xyxy` (ultralytics 8.4.216 `scale_boxes`).
    const GOLDEN_45_XYXY: [f64; 4] = [42.722_645, 46.511_108, 500.727_325, 536.868_591];
    const TRUCK: usize = 7;
    const ANCHOR_ROUNDING_PX: f64 = 1e-3;

    /// ultralytics rescales x by `new_w / orig_w` and y by `new_h / orig_h`
    /// (640/672 and 628/659 here), not by one uniform letterbox gain.
    #[test]
    fn rescale_uses_per_axis_gain_like_ultralytics_scale_boxes() {
        let (_, meta) = letterbox_640(&RgbImage::new(672, 659)).expect("letterbox");
        let mut output = ArrayD::<f32>::zeros(IxDyn(&[1, 84, 1]));
        for (row, value) in ANCHOR_45[..4].iter().enumerate() {
            output[[0, row, 0]] = *value;
        }
        output[[0, 4 + TRUCK, 0]] = ANCHOR_45[4];

        let detections = postprocess_yolo_output(output.view(), meta, 0.3).expect("postprocess");

        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].cls, TRUCK);
        for (got, want) in detections[0].xyxy.iter().zip(GOLDEN_45_XYXY) {
            assert!(
                (f64::from(*got) - want).abs() < ANCHOR_ROUNDING_PX,
                "xyxy {:?} vs golden {GOLDEN_45_XYXY:?}",
                detections[0].xyxy
            );
        }
    }
}
