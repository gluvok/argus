//! YOLO26n vehicle detector (Task A6).

mod bbox;
pub mod constants;
mod geometry;
mod parser;
mod yolo;

pub use bbox::BoundingBox;
pub use constants::{
    COCO_NUM_CLASSES, DEFAULT_YOLO_IMGSZ, HUMAN_CONF_THRESH, LETTERBOX_PAD_VALUE, MAX_DETECTIONS,
    MIN_CROP_EDGE_PX, MIN_VEHICLE_BOX_AREA_RATIO, PERSON_CLASS_ID, VEHICLE_CONF_THRESH,
    VEHICLE_CONTAINMENT_THRESH, VEHICLE_IOU_THRESH, YOLO_AGNOSTIC_NMS, YOLO_MAX_DET,
    YOLO_NMS_IOU_THRESH,
};
pub use geometry::{box_iou, clamp_box, clamp_box_f32, is_contained};
pub use parser::{RawDetection, VehicleType, count_humans, dedup_vehicles, parse_detections};
pub use yolo::{
    DetectedVehicle, DetectionResult, LetterboxMeta, OrtYoloBackend, VehicleDetector, YoloBackend,
    letterbox_640, postprocess_yolo_output,
};

/// Errors produced by Stage 1 vehicle detection.
#[derive(Debug, thiserror::Error)]
pub enum DetectorError {
    #[error("invalid image dimensions: {width}x{height}")]
    InvalidDimensions { width: i32, height: i32 },
    #[error("image resize failed: {0}")]
    Resize(#[from] crate::imgops::ImgOpsError),
    #[error("model load failed: {0}")]
    Model(#[from] crate::models::ModelError),
    #[error("ONNX inference failed: {0}")]
    Inference(String),
    #[error("malformed YOLO output: {0}")]
    MalformedOutput(String),
}
