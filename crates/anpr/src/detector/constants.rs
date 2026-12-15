//! Object detection, vehicle category, and YOLO tuning constants.

/// COCO class ID for `person`.
pub const PERSON_CLASS_ID: usize = 0;

/// Maximum detections inspected per frame by `parse_detections` and `count_humans`.
pub const MAX_DETECTIONS: usize = 100;

/// Minimum width and height in pixels for a valid vehicle crop.
pub const MIN_CROP_EDGE_PX: i32 = 8;

/// Confidence threshold for keeping vehicle detections (`car`, `truck`, etc.).
pub const VEHICLE_CONF_THRESH: f32 = 0.35;

/// Confidence threshold for counting humans (`person` class 0).
pub const HUMAN_CONF_THRESH: f32 = 0.30;

/// Square input dimension expected by YOLO26n.
pub const DEFAULT_YOLO_IMGSZ: u32 = 640;

/// Whether YOLO NMS runs class-agnostically across all classes.
pub const YOLO_AGNOSTIC_NMS: bool = true;

/// IoU threshold used during YOLO agnostic NMS. Python passes no `iou`, so it
/// gets the ultralytics 8.4.216 predict default of 0.5 (cfg/default.yaml:56).
pub const YOLO_NMS_IOU_THRESH: f32 = 0.5;

/// Maximum detections retained after YOLO NMS.
pub const YOLO_MAX_DET: usize = 300;

/// Minimum fraction of total image area required for a vehicle bounding box.
pub const MIN_VEHICLE_BOX_AREA_RATIO: f64 = 0.01;

/// IoU threshold for cross-class vehicle spatial deduplication.
pub const VEHICLE_IOU_THRESH: f64 = 0.50;

/// Containment ratio threshold for cross-class vehicle spatial deduplication.
pub const VEHICLE_CONTAINMENT_THRESH: f64 = 0.70;

/// Grayscale border fill value used by Ultralytics letterbox padding.
pub const LETTERBOX_PAD_VALUE: u8 = 114;

/// Number of COCO classes in YOLO26n (`[1, 4 + 80, 8400]`).
pub const COCO_NUM_CLASSES: usize = 80;
