//! Integration and golden-oracle tests for `anpr::detector` (Task A6).

use std::collections::BTreeMap;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anpr::detector::{
    BoundingBox, DetectorError, HUMAN_CONF_THRESH, RawDetection, VEHICLE_CONF_THRESH,
    VehicleDetector, VehicleType, YoloBackend, box_iou, clamp_box, clamp_box_f32, count_humans,
    dedup_vehicles, is_contained, parse_detections,
};
use anpr::image_input::load_rgb_path;
use image::RgbImage;
use ndarray::{Array4, ArrayD, IxDyn};
use serde::Deserialize;

const REPO_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const COORD_TOLERANCE_PX: i32 = 2;
/// `3.jpg` and `11.jpg` are byte-identical JPEGs where two overlapping truck
/// anchors sit at ~0.37 conf within 0.0016 of each other; `zune-jpeg` vs
/// `libjpeg-turbo` decode rounding flips their order (see `tests/decode.rs`).
const KNOWN_DECODE_TIE_FLIPS: &[&str] = &["3.jpg", "11.jpg"];

#[derive(Deserialize)]
struct GoldenDoc {
    images: BTreeMap<String, GoldenImage>,
}

#[derive(Deserialize)]
struct GoldenImage {
    width: u32,
    height: u32,
    human_count: usize,
    raw: Vec<GoldenRaw>,
    vehicles: Vec<GoldenVehicle>,
}

#[derive(Deserialize)]
struct GoldenRaw {
    cls: usize,
    conf: f32,
    xyxy: [f32; 4],
}

#[derive(Deserialize)]
struct GoldenVehicle {
    #[serde(rename = "type")]
    vehicle_type: VehicleType,
    #[serde(rename = "box")]
    bbox: [i32; 4],
}

fn load_golden() -> GoldenDoc {
    let path = PathBuf::from(REPO_ROOT).join("crates/anpr/tests/golden/detections.json");
    let raw_json = fs::read_to_string(&path).expect("detections.json readable");
    serde_json::from_str(&raw_json).expect("detections.json valid JSON")
}

fn ensure_repo_cwd() {
    if !Path::new("models").exists() {
        std::env::set_current_dir(Path::new(REPO_ROOT)).expect("set cwd to repo root");
    }
}

fn make_raw_yolo_tensor(
    detections: &[(usize, f32, [f32; 4])],
    img_w: u32,
    img_h: u32,
) -> ArrayD<f32> {
    let mut tensor = ArrayD::<f32>::zeros(IxDyn(&[1, 84, 8400]));
    let gain = (640.0 / f64::from(img_h)).min(640.0 / f64::from(img_w));
    let new_w = (f64::from(img_w) * gain).round_ties_even();
    let new_h = (f64::from(img_h) * gain).round_ties_even();
    let pad_x = ((640.0 - new_w) / 2.0 - 0.1).round_ties_even().max(0.0);
    let pad_y = ((640.0 - new_h) / 2.0 - 0.1).round_ties_even().max(0.0);

    for (idx, &(cls, conf, [x1, y1, x2, y2])) in detections.iter().enumerate() {
        let lx1 = f64::from(x1) * gain + pad_x;
        let ly1 = f64::from(y1) * gain + pad_y;
        let lx2 = f64::from(x2) * gain + pad_x;
        let ly2 = f64::from(y2) * gain + pad_y;
        tensor[[0, 0, idx]] = ((lx1 + lx2) * 0.5) as f32;
        tensor[[0, 1, idx]] = ((ly1 + ly2) * 0.5) as f32;
        tensor[[0, 2, idx]] = (lx2 - lx1) as f32;
        tensor[[0, 3, idx]] = (ly2 - ly1) as f32;
        tensor[[0, 4 + cls, idx]] = conf;
    }
    tensor
}

struct MockYoloBackend {
    output: Result<ArrayD<f32>, String>,
    calls: Arc<AtomicUsize>,
}

impl MockYoloBackend {
    fn returning(output: ArrayD<f32>) -> Self {
        Self {
            output: Ok(output),
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn failing(msg: &str) -> Self {
        Self {
            output: Err(msg.to_owned()),
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl YoloBackend for MockYoloBackend {
    fn run(&mut self, _input: Array4<f32>) -> Result<ArrayD<f32>, DetectorError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match &self.output {
            Ok(arr) => Ok(arr.clone()),
            Err(msg) => Err(DetectorError::Inference(msg.clone())),
        }
    }
}

struct PanicOnceBackend {
    calls: Arc<AtomicUsize>,
    fallback: ArrayD<f32>,
}

impl YoloBackend for PanicOnceBackend {
    fn run(&mut self, _input: Array4<f32>) -> Result<ArrayD<f32>, DetectorError> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            panic!("simulated inference panic under lock");
        }
        Ok(self.fallback.clone())
    }
}

// --- test_vehicle_dedup ports ---

#[test]
fn test_box_iou_identical_and_disjoint() {
    let box1 = BoundingBox::new(0, 0, 100, 100);
    let box2 = BoundingBox::new(0, 0, 100, 100);
    let box3 = BoundingBox::new(200, 200, 300, 300);

    assert!((box_iou(box1, box2) - 1.0).abs() < 1e-12);
    assert!(box_iou(box1, box3).abs() < 1e-12);
}

#[test]
fn test_box_iou_partial_overlap() {
    let box1 = BoundingBox::new(0, 0, 100, 100);
    let box2 = BoundingBox::new(50, 0, 150, 100);
    assert!((box_iou(box1, box2) - (1.0 / 3.0)).abs() < 1e-4);
}

#[test]
fn test_dedup_overlapping_bus_and_truck() {
    let truck = (
        0.76_f32,
        VehicleType::Truck,
        BoundingBox::new(10, 50, 390, 450),
    );
    let bus = (
        0.35_f32,
        VehicleType::Bus,
        BoundingBox::new(8, 52, 388, 448),
    );

    let deduped = dedup_vehicles(vec![truck, bus]);
    assert_eq!(deduped.len(), 1);
    assert_eq!(deduped[0].0, VehicleType::Truck);
    assert_eq!(deduped[0].1, BoundingBox::new(10, 50, 390, 450));
}

#[test]
fn test_dedup_containment_and_area_descending_order() {
    let big = (
        0.60_f32,
        VehicleType::Truck,
        BoundingBox::new(0, 0, 400, 400),
    );
    let inner = (
        0.85_f32,
        VehicleType::Car,
        BoundingBox::new(50, 50, 150, 150),
    );
    let separate_small = (
        0.90_f32,
        VehicleType::Car,
        BoundingBox::new(500, 500, 550, 550),
    );

    // inner is contained >= 0.70 inside big, and inner has higher conf (0.85 > 0.60),
    // so inner is kept and big is suppressed; area-desc puts inner (10000) before separate_small (2500).
    let deduped = dedup_vehicles(vec![big, inner, separate_small]);
    assert_eq!(deduped.len(), 2);
    assert_eq!(deduped[0].1, BoundingBox::new(50, 50, 150, 150));
    assert_eq!(deduped[1].1, BoundingBox::new(500, 500, 550, 550));
}

#[test]
fn test_bounding_box_area_contains_iou() {
    let b = BoundingBox::new(10, 20, 110, 120);
    assert_eq!((b.x1, b.y1, b.x2, b.y2), (10, 20, 110, 120));
    assert_eq!(b.area(), 10_000);

    let inner = BoundingBox::new(20, 30, 80, 90);
    assert!(b.contains(inner, 0.80));
    assert!(!inner.contains(b, 0.80));
    assert!(is_contained(inner, b, 0.80));
    assert!(!is_contained(b, inner, 0.80));

    let identical = BoundingBox::new(10, 20, 110, 120);
    assert!((b.iou(identical) - 1.0).abs() < 1e-12);
    let disjoint = BoundingBox::new(200, 200, 300, 300);
    assert!(b.iou(disjoint).abs() < 1e-12);
}

#[test]
fn test_detect_image_4_trucks_without_bus() {
    ensure_repo_cwd();
    let img =
        load_rgb_path(&PathBuf::from(REPO_ROOT).join("tests/images/4.jpg")).expect("4.jpg decodes");
    let detector = VehicleDetector::new();
    let result = detector.detect(&img).expect("detect 4.jpg");
    let types: Vec<VehicleType> = result.vehicles.iter().map(|v| v.vehicle_type).collect();
    assert_eq!(types, vec![VehicleType::Truck, VehicleType::Truck]);
}

// --- test_human_count ports ---

#[test]
fn test_count_humans_filters_class_and_threshold() {
    let raw = [
        RawDetection {
            cls: 0,
            conf: 0.90,
            xyxy: [0.0; 4],
        },
        RawDetection {
            cls: 0,
            conf: 0.35,
            xyxy: [0.0; 4],
        },
        RawDetection {
            cls: 0,
            conf: 0.34,
            xyxy: [0.0; 4],
        },
        RawDetection {
            cls: 2,
            conf: 0.95,
            xyxy: [0.0; 4],
        },
        RawDetection {
            cls: 7,
            conf: 0.80,
            xyxy: [0.0; 4],
        },
    ];
    assert_eq!(count_humans(&raw, 0.35), 2);
}

#[test]
fn test_count_humans_empty_and_capped() {
    assert_eq!(count_humans(&[], 0.35), 0);
    let many = vec![
        RawDetection {
            cls: 0,
            conf: 0.90,
            xyxy: [0.0; 4],
        };
        150
    ];
    assert_eq!(count_humans(&many, 0.35), 100);
}

#[test]
fn test_detect_counts_person_on_real_image() {
    ensure_repo_cwd();
    let img = load_rgb_path(&PathBuf::from(REPO_ROOT).join("tests/images/43.jpg"))
        .expect("43.jpg decodes");
    let result = VehicleDetector::new().detect(&img).expect("detect 43.jpg");
    assert!(result.human_count >= 1);
}

#[test]
fn test_detect_counts_no_humans_on_empty_scene() {
    ensure_repo_cwd();
    let img =
        load_rgb_path(&PathBuf::from(REPO_ROOT).join("tests/images/4.jpg")).expect("4.jpg decodes");
    let result = VehicleDetector::new().detect(&img).expect("detect 4.jpg");
    assert_eq!(result.human_count, 0);
}

// --- test_services ports (YOLO raw-tensor mocks) ---

#[test]
fn test_yolo_filter_detection_flow() {
    let tensor = make_raw_yolo_tensor(&[(2, 0.85, [10.0, 10.0, 50.0, 50.0])], 160, 160);
    let detector = VehicleDetector::with_backend(MockYoloBackend::returning(tensor));
    let img = RgbImage::new(160, 160);

    let result = detector.detect(&img).expect("detect mock car");
    assert_eq!(result.vehicles.len(), 1);
    assert_eq!(result.vehicles[0].vehicle_type, VehicleType::Car);
    assert_eq!(result.vehicles[0].bbox, BoundingBox::new(10, 10, 50, 50));
    assert_eq!(result.vehicles[0].crop.dimensions(), (40, 40));
    assert_eq!(result.human_count, 0);
}

#[test]
fn test_yolo_detector_human_outside() {
    let tensor = make_raw_yolo_tensor(
        &[
            (0, 0.32, [5.0, 5.0, 15.0, 15.0]),
            (2, 0.90, [20.0, 20.0, 90.0, 90.0]),
        ],
        160,
        160,
    );
    let detector = VehicleDetector::with_backend(MockYoloBackend::returning(tensor));
    let result = detector.detect(&RgbImage::new(160, 160)).expect("detect");

    assert_eq!(result.vehicles.len(), 1);
    assert_eq!(result.vehicles[0].vehicle_type, VehicleType::Car);
    assert_eq!(result.human_count, 1);
}

#[test]
fn test_yolo_detector_no_vehicles() {
    let tensor = ArrayD::<f32>::zeros(IxDyn(&[1, 84, 8400]));
    let detector = VehicleDetector::with_backend(MockYoloBackend::returning(tensor));
    let result = detector.detect(&RgbImage::new(160, 160)).expect("detect");
    assert!(result.vehicles.is_empty());
    assert_eq!(result.human_count, 0);
}

#[test]
fn test_yolo_detector_multiple_vehicles() {
    let tensor = make_raw_yolo_tensor(
        &[
            (2, 0.85, [10.0, 10.0, 50.0, 50.0]),
            (7, 0.90, [60.0, 60.0, 120.0, 120.0]),
        ],
        160,
        160,
    );
    let detector = VehicleDetector::with_backend(MockYoloBackend::returning(tensor));
    let result = detector.detect(&RgbImage::new(160, 160)).expect("detect");

    assert_eq!(result.vehicles.len(), 2);
    assert_eq!(result.vehicles[0].vehicle_type, VehicleType::Truck);
    assert_eq!(result.vehicles[1].vehicle_type, VehicleType::Car);
    assert_eq!(result.human_count, 0);
}

#[test]
fn test_yolo_unclamped_degenerate_box_skipped() {
    let tensor = make_raw_yolo_tensor(&[(2, 0.90, [10.0, 10.0, 12.0, 12.0])], 160, 160);
    let detector = VehicleDetector::with_backend(MockYoloBackend::returning(tensor));
    let result = detector.detect(&RgbImage::new(160, 160)).expect("detect");
    assert!(result.vehicles.is_empty());
}

// --- test_hardening ports ---

#[test]
fn test_out_of_bounds_box_is_clamped() {
    assert_eq!(
        clamp_box([-50, -50, 5000, 5000], 640, 480).expect("valid dims"),
        Some(BoundingBox::new(0, 0, 640, 480))
    );
}

#[test]
fn test_corner_swapped_box_is_repaired() {
    assert_eq!(
        clamp_box([300, 200, 100, 50], 640, 480).expect("valid dims"),
        Some(BoundingBox::new(100, 50, 300, 200))
    );
}

#[test]
fn test_unusable_boxes_are_rejected_not_cropped() {
    assert_eq!(clamp_box([0, 0, 2, 2], 640, 480).unwrap(), None);
    assert_eq!(clamp_box([-100, -100, -10, -10], 640, 480).unwrap(), None);
    assert_eq!(
        clamp_box_f32([f32::NAN, 0.0, 50.0, 50.0], 640, 480).unwrap(),
        None
    );
    assert_eq!(
        clamp_box_f32([0.0, 0.0, f32::INFINITY, 50.0], 640, 480).unwrap(),
        None
    );
}

#[test]
fn test_clamp_rejects_nonsense_image_dimensions() {
    assert!(matches!(
        clamp_box([0, 0, 10, 10], 0, 480),
        Err(DetectorError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        clamp_box([0, 0, 10, 10], 640, -1),
        Err(DetectorError::InvalidDimensions { .. })
    ));
}

#[test]
fn test_parse_detections_bounded_at_100() {
    let mut raws = vec![
        RawDetection {
            cls: 58, // non-vehicle filler
            conf: 0.9,
            xyxy: [0.0, 0.0, 100.0, 100.0],
        };
        100
    ];
    raws.push(RawDetection {
        cls: 2,
        conf: 0.99,
        xyxy: [0.0, 0.0, 200.0, 200.0],
    });
    let parsed = parse_detections(&raws, 640, 480, VEHICLE_CONF_THRESH).unwrap();
    assert!(
        parsed.is_empty(),
        "101st detection must be discarded by bound"
    );
}

#[test]
fn test_malformed_yolo_output_is_rejected() {
    let bad_shapes: &[&[usize]] = &[&[84, 8400], &[2, 84, 8400], &[1, 4, 8400], &[1, 84, 0]];
    for &shape in bad_shapes {
        let tensor = ArrayD::<f32>::zeros(IxDyn(shape));
        let detector = VehicleDetector::with_backend(MockYoloBackend::returning(tensor));
        let err = detector
            .detect(&RgbImage::new(160, 160))
            .expect_err("malformed shape should error");
        assert!(matches!(err, DetectorError::MalformedOutput(_)));
    }
}

#[test]
fn test_vehicle_detector_warmup_and_failure_non_fatal() {
    let ok_tensor = ArrayD::<f32>::zeros(IxDyn(&[1, 84, 8400]));
    let ok_backend = MockYoloBackend::returning(ok_tensor);
    let calls = Arc::clone(&ok_backend.calls);
    let detector = VehicleDetector::with_backend(ok_backend);
    assert!(detector.warm_up());
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let bad_detector = VehicleDetector::with_backend(MockYoloBackend::failing("corrupt model"));
    assert!(!bad_detector.warm_up());
}

#[test]
fn test_zero_dimension_image_rejected() {
    let tensor = ArrayD::<f32>::zeros(IxDyn(&[1, 84, 8400]));
    let detector = VehicleDetector::with_backend(MockYoloBackend::returning(tensor));
    let err = detector
        .detect(&RgbImage::new(0, 100))
        .expect_err("zero width rejected");
    assert!(matches!(err, DetectorError::InvalidDimensions { .. }));
}

#[test]
fn test_vehicle_detector_shared_singleton_is_stable() {
    let first = VehicleDetector::shared();
    let second = VehicleDetector::shared();
    assert!(std::ptr::eq(first, second));
}

#[test]
fn test_parking_lot_mutex_recovers_after_panic_under_lock() {
    let fallback = make_raw_yolo_tensor(&[(2, 0.90, [20.0, 20.0, 100.0, 100.0])], 160, 160);
    let backend = PanicOnceBackend {
        calls: Arc::new(AtomicUsize::new(0)),
        fallback,
    };
    let detector = VehicleDetector::with_backend(backend);
    let img = RgbImage::new(160, 160);

    let first = catch_unwind(AssertUnwindSafe(|| detector.detect(&img)));
    assert!(first.is_err(), "first call must panic inside backend");

    let second = detector
        .detect(&img)
        .expect("parking_lot::Mutex must not poison after panic");
    assert_eq!(second.vehicles.len(), 1);
    assert_eq!(second.vehicles[0].vehicle_type, VehicleType::Car);
}

// --- Golden parse_detections & count_humans exact test over all 57 images ---

#[test]
fn test_parse_and_count_humans_exact_on_all_golden_raw() {
    let golden = load_golden();
    assert_eq!(golden.images.len(), 57);
    for (name, entry) in &golden.images {
        let raws: Vec<RawDetection> = entry
            .raw
            .iter()
            .map(|r| RawDetection {
                cls: r.cls,
                conf: r.conf,
                xyxy: r.xyxy,
            })
            .collect();
        let parsed = parse_detections(&raws, entry.width, entry.height, VEHICLE_CONF_THRESH)
            .expect("parse_detections succeeds");
        let humans = count_humans(&raws, HUMAN_CONF_THRESH);
        assert_eq!(humans, entry.human_count, "human_count mismatch on {name}");

        let got_vehicles: Vec<(VehicleType, [i32; 4])> = parsed
            .into_iter()
            .map(|(vt, b)| (vt, b.as_array()))
            .collect();
        let exp_vehicles: Vec<(VehicleType, [i32; 4])> = entry
            .vehicles
            .iter()
            .map(|v| (v.vehicle_type, v.bbox))
            .collect();
        assert_eq!(got_vehicles, exp_vehicles, "vehicles mismatch on {name}");
    }
}

// --- Real-model 57-image oracle test ---

fn check_image_matches_oracle(
    name: &str,
    detector: &VehicleDetector,
    entry: &GoldenImage,
) -> Option<String> {
    let img_path = PathBuf::from(REPO_ROOT).join("tests/images").join(name);
    let img = load_rgb_path(&img_path).expect("image decodes");
    assert_eq!(img.dimensions(), (entry.width, entry.height), "{name} dims");

    let result = detector.detect(&img).expect("detect succeeds");
    let got_types: Vec<VehicleType> = result.vehicles.iter().map(|v| v.vehicle_type).collect();
    let exp_types: Vec<VehicleType> = entry.vehicles.iter().map(|v| v.vehicle_type).collect();
    let diffs: Vec<[i32; 4]> = result
        .vehicles
        .iter()
        .zip(entry.vehicles.iter())
        .map(|(got, exp)| {
            let a = got.bbox.as_array();
            [
                a[0] - exp.bbox[0],
                a[1] - exp.bbox[1],
                a[2] - exp.bbox[2],
                a[3] - exp.bbox[3],
            ]
        })
        .collect();

    println!(
        "{name}: humans={} (exp={}), vehicles={got_types:?} (exp={exp_types:?}), box_diffs={diffs:?}",
        result.human_count, entry.human_count
    );

    assert_eq!(result.human_count, entry.human_count, "{name} human_count");
    assert_eq!(got_types, exp_types, "{name} vehicle types/count");

    let coord_bad = diffs
        .iter()
        .any(|d| d.iter().any(|&delta| delta.abs() > COORD_TOLERANCE_PX));
    if coord_bad {
        let raw = detector.detect_raw(&img).expect("detect_raw succeeds");
        let got_raw: Vec<_> = raw.iter().map(|r| (r.cls, r.conf, r.xyxy)).collect();
        let exp_raw: Vec<_> = entry.raw.iter().map(|r| (r.cls, r.conf, r.xyxy)).collect();
        return Some(format!(
            "{name}: coord_diff={diffs:?} got_raw={got_raw:?} exp_raw={exp_raw:?}"
        ));
    }
    None
}

#[test]
fn test_real_yolo26n_oracle_all_57_images() {
    ensure_repo_cwd();
    let golden = load_golden();
    assert_eq!(golden.images.len(), 57);
    let detector = VehicleDetector::new();
    assert!(detector.warm_up(), "yolo26n warm_up must succeed");

    let mut coord_outliers = Vec::new();
    for (name, entry) in &golden.images {
        if let Some(msg) = check_image_matches_oracle(name, &detector, entry) {
            println!("KNOWN_DECODE_TIE_FLIP: {msg}");
            assert!(
                KNOWN_DECODE_TIE_FLIPS.contains(&name.as_str()),
                "unexpected oracle mismatch: {msg}"
            );
            coord_outliers.push(name.clone());
        }
    }
    println!(
        "57-image oracle summary: 57/57 classes+count+human_count exact; {}/57 coords within +/-{COORD_TOLERANCE_PX} px (known zune-jpeg tie-flip: {coord_outliers:?})",
        golden.images.len() - coord_outliers.len()
    );
}
