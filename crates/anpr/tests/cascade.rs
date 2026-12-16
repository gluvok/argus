//! Cascade tests (Task A9): ports of `tests/test_pipeline.py`,
//! `tests/test_fast_alpr_cascade.py` (cascade cases) and
//! `tests/test_ocr_strategies.py`, driven by trait mocks, plus the CLAHE
//! single retry, `Config` env parsing, the tier-order invariant and the
//! panic-injection lock tests.

use std::collections::VecDeque;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Once};
use std::thread::{self, ThreadId};
use std::time::Duration;

use anpr::api_types::{PlateResult, RecognitionResponse, ServiceError};
use anpr::config::{Config, ENV_ENABLE_MULTI_VEHICLE_OCR};
use anpr::detector::{
    BoundingBox, DetectedVehicle, DetectionResult, DetectorError, VehicleDetector, VehicleType,
    YoloBackend,
};
use anpr::pipeline::{
    BackendExtractor, FastAlprStrategy, FastAlprTrait, OcrStrategy, Pipeline, PlateExtractor,
    PlateRecognizer, RapidOcrStrategy, RapidOcrTrait, VehicleDetectorTrait, scan_crops_with_engine,
    validate_plate_results,
};
use anpr::rapidocr::{RapidOcrBackend, RapidOcrError, RapidOcrRawResult};
use anpr::spatial::ExtractedPlate;
use image::RgbImage;
use ndarray::{Array4, ArrayD, IxDyn};
use parking_lot::Mutex;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

type Dims = (u32, u32);

const FRAME: Dims = (200, 120);

// --- Mocks -----------------------------------------------------------------

type Trace = Arc<Mutex<Vec<String>>>;

struct MockInner<T> {
    queue: Mutex<VecDeque<Result<T, ServiceError>>>,
    fallback: T,
    dims: Mutex<Vec<Dims>>,
    trace: Option<(Trace, &'static str)>,
}

/// Scripted engine: returns queued results in call order, then `fallback`.
/// Records the dimensions of every image it receives.
struct Mock<T>(Arc<MockInner<T>>);

impl<T> Clone for Mock<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T: Clone + Default> Mock<T> {
    fn always(value: T) -> Self {
        Self(Arc::new(MockInner {
            queue: Mutex::new(VecDeque::new()),
            fallback: value,
            dims: Mutex::new(Vec::new()),
            trace: None,
        }))
    }

    fn empty() -> Self {
        Self::always(T::default())
    }

    fn sequence(items: Vec<Result<T, ServiceError>>) -> Self {
        Self(Arc::new(MockInner {
            queue: Mutex::new(items.into()),
            fallback: T::default(),
            dims: Mutex::new(Vec::new()),
            trace: None,
        }))
    }

    fn traced(items: Vec<Result<T, ServiceError>>, trace: &Trace, role: &'static str) -> Self {
        Self(Arc::new(MockInner {
            queue: Mutex::new(items.into()),
            fallback: T::default(),
            dims: Mutex::new(Vec::new()),
            trace: Some((Arc::clone(trace), role)),
        }))
    }

    fn next(&self, image: &RgbImage) -> Result<T, ServiceError> {
        let dims = image.dimensions();
        self.0.dims.lock().push(dims);
        if let Some((trace, role)) = &self.0.trace {
            trace.lock().push(format!("{role}:{}x{}", dims.0, dims.1));
        }
        self.0
            .queue
            .lock()
            .pop_front()
            .unwrap_or_else(|| Ok(self.0.fallback.clone()))
    }

    fn calls(&self) -> usize {
        self.0.dims.lock().len()
    }

    fn dims(&self) -> Vec<Dims> {
        self.0.dims.lock().clone()
    }
}

impl FastAlprTrait for Mock<Vec<String>> {
    fn run(&self, image: &RgbImage) -> Result<Vec<String>, ServiceError> {
        self.next(image)
    }
}

impl RapidOcrTrait for Mock<Vec<ExtractedPlate>> {
    fn recognize(&self, image: &RgbImage) -> Result<Vec<ExtractedPlate>, ServiceError> {
        self.next(image)
    }
}

impl PlateExtractor for Mock<Vec<ExtractedPlate>> {
    fn extract(&self, image: &RgbImage) -> Result<Vec<ExtractedPlate>, ServiceError> {
        self.next(image)
    }
}

#[derive(Clone)]
struct MockDetector {
    result: DetectionResult,
    calls: Arc<AtomicUsize>,
    delay: Duration,
    trace: Option<Trace>,
}

impl MockDetector {
    fn new(vehicles: Vec<DetectedVehicle>, human_count: usize) -> Self {
        Self {
            result: DetectionResult {
                vehicles,
                human_count,
            },
            calls: Arc::new(AtomicUsize::new(0)),
            delay: Duration::ZERO,
            trace: None,
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl VehicleDetectorTrait for MockDetector {
    fn detect(&self, _image: &RgbImage) -> Result<DetectionResult, ServiceError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(trace) = &self.trace {
            trace.lock().push("detect".to_owned());
        }
        std::thread::sleep(self.delay);
        Ok(self.result.clone())
    }
}

// --- Fixtures ----------------------------------------------------------------

fn frame() -> RgbImage {
    RgbImage::new(FRAME.0, FRAME.1)
}

fn vehicle(kind: VehicleType, bbox: [i32; 4], crop: Dims) -> DetectedVehicle {
    DetectedVehicle {
        vehicle_type: kind,
        bbox: BoundingBox::new(bbox[0], bbox[1], bbox[2], bbox[3]),
        crop: RgbImage::new(crop.0, crop.1),
    }
}

fn ep(plate: &str) -> ExtractedPlate {
    ExtractedPlate {
        plate: plate.to_owned(),
        state: "Test State".to_owned(),
        bbox: Some([5, 5, 25, 15]),
        confidence: 0.9,
        raw_text: plate.to_owned(),
    }
}

fn plates_ok(plates: &[&str]) -> Result<Vec<ExtractedPlate>, ServiceError> {
    Ok(plates.iter().map(|p| ep(p)).collect())
}

fn strings_ok(plates: &[&str]) -> Result<Vec<String>, ServiceError> {
    Ok(plates.iter().map(|p| (*p).to_owned()).collect())
}

fn engine_error(message: &str) -> ServiceError {
    ServiceError::new(message, 500)
}

fn plate_result(plate: &str, vehicle_box: Option<[i32; 4]>) -> PlateResult {
    PlateResult::new(plate, vehicle_box, 0.0)
}

fn build(
    detector: &MockDetector,
    fast: &Mock<Vec<String>>,
    rapid: &Mock<Vec<ExtractedPlate>>,
    multi_vehicle: bool,
) -> Pipeline {
    Pipeline::new(
        detector.clone(),
        fast.clone(),
        rapid.clone(),
        Config::new(multi_vehicle),
    )
}

fn plates(response: &RecognitionResponse) -> Vec<&str> {
    response.results.iter().map(|r| r.plate.as_str()).collect()
}

fn boxes(response: &RecognitionResponse) -> Vec<Option<[i32; 4]>> {
    response.results.iter().map(|r| r.vehicle_box).collect()
}

// --- test_pipeline.py --------------------------------------------------------

#[test]
fn test_recognize_human_and_vehicle() {
    let detector = MockDetector::new(
        vec![vehicle(VehicleType::Car, [10, 10, 90, 90], (80, 80))],
        2,
    );
    let rapid = Mock::always(vec![ep("RJ09GA0165")]);
    let pipeline = build(&detector, &Mock::empty(), &rapid, false);

    let resp = pipeline.recognize_named(&frame(), "car_human.jpg").unwrap();

    assert_eq!(plates(&resp), ["RJ09GA0165"]);
    assert_eq!(boxes(&resp), [Some([10, 10, 90, 90])]);
    assert_eq!(resp.human_count, 2);
}

#[test]
fn test_recognize_no_vehicle_no_plate() {
    let detector = MockDetector::new(vec![], 0);
    let pipeline = build(&detector, &Mock::empty(), &Mock::empty(), false);

    let resp = pipeline.recognize_named(&frame(), "scenery.jpg").unwrap();

    assert!(resp.results.is_empty());
    assert_eq!(resp.human_count, 0);
}

#[test]
fn test_recognize_multiple_vehicles_success() {
    let detector = MockDetector::new(
        vec![
            vehicle(VehicleType::Car, [10, 10, 70, 70], (60, 60)),
            vehicle(VehicleType::Truck, [100, 100, 180, 180], (80, 80)),
        ],
        0,
    );
    let rapid = Mock::sequence(vec![
        plates_ok(&["DL01AB1234"]),
        plates_ok(&["MH12CD5678"]),
        plates_ok(&[]),
    ]);
    let pipeline = build(&detector, &Mock::empty(), &rapid, true);

    let resp = pipeline
        .recognize_named(&frame(), "multi_vehicles.jpg")
        .unwrap();

    assert_eq!(plates(&resp), ["DL01AB1234", "MH12CD5678"]);
    assert_eq!(
        boxes(&resp),
        [Some([10, 10, 70, 70]), Some([100, 100, 180, 180])]
    );
    assert_eq!(rapid.dims(), [(60, 60), (80, 80)]);
}

#[test]
fn test_recognize_vehicle_cropped() {
    let detector = MockDetector::new(
        vec![vehicle(VehicleType::Car, [10, 10, 80, 80], (70, 70))],
        0,
    );
    let rapid = Mock::always(vec![ep("RJ09GA0165")]);
    let pipeline = build(&detector, &Mock::empty(), &rapid, false);

    let resp = pipeline.recognize_named(&frame(), "car.jpg").unwrap();

    // Only the crop is scanned when a plate matches on the vehicle.
    assert_eq!(rapid.calls(), 1);
    assert_eq!(rapid.dims(), [(70, 70)]);
    assert_eq!(resp.results[0].plate, "RJ09GA0165");
}

#[test]
fn test_recognize_no_vehicle_detected_full_frame() {
    let detector = MockDetector::new(vec![], 0);
    let rapid = Mock::always(vec![ep("DL01AB1234")]);
    let pipeline = build(&detector, &Mock::empty(), &rapid, false);

    let resp = pipeline
        .recognize_named(&frame(), "plate_crop.jpg")
        .unwrap();

    assert_eq!(plates(&resp), ["DL01AB1234"]);
    assert_eq!(boxes(&resp), [None]);
    assert_eq!(rapid.dims(), [FRAME]);
}

#[test]
fn test_validate_plate_results() {
    // The Python None / str / non-string-plate inputs are unrepresentable in
    // the typed API; the remaining behavior is empty-plate filtering.
    assert!(validate_plate_results(&[], None).is_empty());

    let results = validate_plate_results(&[ep(""), ep("DL01AB1234")], None);

    assert_eq!(results, [plate_result("DL01AB1234", None)]);
}

#[test]
fn test_ocr_crop_fallback_and_error_handling() {
    let detector = MockDetector::new(
        vec![vehicle(VehicleType::Truck, [0, 0, 50, 50], (50, 50))],
        0,
    );
    let rapid = Mock::sequence(vec![plates_ok(&[]), plates_ok(&["MH12AB1234"])]);
    let pipeline = build(&detector, &Mock::empty(), &rapid, false);

    let resp = pipeline.recognize_named(&frame(), "fallback.jpg").unwrap();

    assert_eq!(rapid.calls(), 2);
    assert_eq!(rapid.dims(), [(50, 50), FRAME]);
    assert_eq!(plates(&resp), ["MH12AB1234"]);

    // OCR raises: the crop and the full frame are both attempted, and the
    // errors are contained.
    let crashing = Mock::always(Vec::new());
    let crashing_err = Mock::sequence(vec![
        Err(engine_error("OCR model crashed")),
        Err(engine_error("OCR model crashed")),
    ]);
    let pipeline = build(&detector, &crashing, &crashing_err, false);

    let resp_err = pipeline.recognize_named(&frame(), "error.jpg").unwrap();

    assert!(resp_err.results.is_empty());
    assert_eq!(crashing_err.calls(), 2);
}

#[test]
fn test_unread_vehicle_plate_is_none() {
    let detector = MockDetector::new(vec![vehicle(VehicleType::Car, [0, 0, 50, 50], (50, 50))], 0);
    let rapid = Mock::empty();
    let pipeline = build(&detector, &Mock::empty(), &rapid, false);

    let resp = pipeline.recognize_named(&frame(), "no_plate.jpg").unwrap();

    assert_eq!(rapid.calls(), 2);
    assert!(resp.results.is_empty());
}

#[test]
fn test_recognize_no_vehicle_detected_multiple_plates_fallback() {
    let detector = MockDetector::new(vec![], 0);
    let rapid = Mock::always(vec![ep("DL01AB1234"), ep("MH12AB1234"), ep("RJ09GA0165")]);
    let pipeline = build(&detector, &Mock::empty(), &rapid, false);

    let resp = pipeline
        .recognize_named(&frame(), "multiple_plates_fallback.jpg")
        .unwrap();

    assert_eq!(plates(&resp), ["DL01AB1234", "MH12AB1234", "RJ09GA0165"]);
}

#[test]
fn test_recognize_single_vehicle_multiple_plates() {
    let detector = MockDetector::new(
        vec![vehicle(VehicleType::Truck, [10, 10, 100, 100], (100, 100))],
        0,
    );
    let rapid = Mock::always(vec![ep("MH12AB1234"), ep("MH12CD5678")]);
    let pipeline = build(&detector, &Mock::empty(), &rapid, false);

    let resp = pipeline
        .recognize_named(&frame(), "truck_multi_plate.jpg")
        .unwrap();

    assert_eq!(plates(&resp), ["MH12AB1234", "MH12CD5678"]);
}

#[test]
fn test_dual_pass_background_vehicle_and_foreground_plate() {
    // The background truck's crop has no plate; the full-frame pass finds one outside it.
    let detector = MockDetector::new(
        vec![vehicle(VehicleType::Truck, [0, 0, 40, 40], (40, 40))],
        0,
    );
    let rapid = Mock::sequence(vec![plates_ok(&[]), plates_ok(&["BP2A4904"])]);
    let pipeline = build(&detector, &Mock::empty(), &rapid, false);

    let resp = pipeline
        .recognize_named(&frame(), "bg_vehicle_fg_plate.jpg")
        .unwrap();

    assert_eq!(plates(&resp), ["BP2A4904"]);
    assert_eq!(boxes(&resp), [None]);
}

#[test]
fn test_recognize_motorcycle_and_bicycle() {
    let detector = MockDetector::new(
        vec![
            vehicle(VehicleType::Motorcycle, [0, 0, 50, 50], (50, 50)),
            vehicle(VehicleType::Bicycle, [50, 50, 100, 100], (50, 50)),
        ],
        0,
    );
    let script = || vec![plates_ok(&["MH14AB1234"]), plates_ok(&[]), plates_ok(&[])];

    // Default: stops after the motorcycle.
    let rapid = Mock::sequence(script());
    let resp = build(&detector, &Mock::empty(), &rapid, false)
        .recognize_named(&frame(), "two_wheelers.jpg")
        .unwrap();
    assert_eq!(plates(&resp), ["MH14AB1234"]);
    assert_eq!(rapid.calls(), 1);

    // Multi-vehicle: the bicycle is scanned too and adds nothing.
    let rapid_all = Mock::sequence(script());
    let resp_all = build(&detector, &Mock::empty(), &rapid_all, true)
        .recognize_named(&frame(), "two_wheelers.jpg")
        .unwrap();
    assert_eq!(plates(&resp_all), ["MH14AB1234"]);
    assert_eq!(rapid_all.calls(), 2);
}

#[test]
fn test_close_up_vehicle_bumper_plate_association() {
    // Close-up (3.jpg): the vehicle box stops above the bumper, so only the full frame sees the plate.
    let detector = MockDetector::new(
        vec![vehicle(VehicleType::Truck, [5, 0, 1270, 534], (1265, 534))],
        0,
    );
    let rapid = Mock::sequence(vec![plates_ok(&[]), plates_ok(&["BP2A4904"])]);
    let big_frame = RgbImage::new(1280, 960);

    let resp = build(&detector, &Mock::empty(), &rapid, false)
        .recognize_named(&big_frame, "3.jpg")
        .unwrap();

    assert_eq!(plates(&resp), ["BP2A4904"]);
    assert_eq!(boxes(&resp), [None]);
    assert_eq!(rapid.dims(), [(1265, 534), (1280, 960)]);
}

#[test]
fn test_vehicles_detected_one_plated_skips_full_frame() {
    let detector = MockDetector::new(
        vec![
            vehicle(VehicleType::Truck, [0, 0, 50, 50], (50, 50)),
            vehicle(VehicleType::Car, [50, 50, 100, 100], (50, 50)),
        ],
        0,
    );
    let script = || vec![plates_ok(&["DL01AB1234"]), plates_ok(&[])];

    // Default: exits after the closest vehicle.
    let rapid = Mock::sequence(script());
    let resp = build(&detector, &Mock::empty(), &rapid, false)
        .recognize_named(&frame(), "two_vehicles.jpg")
        .unwrap();
    assert_eq!(rapid.calls(), 1);
    assert_eq!(plates(&resp), ["DL01AB1234"]);

    // Multi-vehicle: scans both crops, still skips the full frame.
    let rapid_multi = Mock::sequence(script());
    let resp_multi = build(&detector, &Mock::empty(), &rapid_multi, true)
        .recognize_named(&frame(), "two_vehicles.jpg")
        .unwrap();
    assert_eq!(rapid_multi.calls(), 2);
    assert_eq!(rapid_multi.dims(), [(50, 50), (50, 50)]);
    assert_eq!(plates(&resp_multi), ["DL01AB1234"]);
}

#[test]
fn test_closest_vehicle_fallback_to_second_closest() {
    let detector = MockDetector::new(
        vec![
            vehicle(VehicleType::Car, [0, 0, 100, 100], (50, 50)),
            vehicle(VehicleType::Truck, [0, 0, 80, 80], (50, 50)),
            vehicle(VehicleType::Bus, [0, 0, 50, 50], (50, 50)),
        ],
        0,
    );
    // Closest (car): no plate; second (truck): valid plate; third (bus): never called.
    let rapid = Mock::sequence(vec![plates_ok(&[]), plates_ok(&["UP16AB1234"])]);

    let resp = build(&detector, &Mock::empty(), &rapid, false)
        .recognize_named(&frame(), "three_vehicles.jpg")
        .unwrap();

    assert_eq!(rapid.calls(), 2);
    assert_eq!(plates(&resp), ["UP16AB1234"]);
    assert_eq!(boxes(&resp), [Some([0, 0, 80, 80])]);
}

// --- test_fast_alpr_cascade.py (cascade cases) ---------------------------------

#[test]
fn test_cascade_tier1_crop_fast_alpr_early_exit() {
    let mut detector = MockDetector::new(
        vec![vehicle(VehicleType::Car, [10, 10, 50, 50], (40, 40))],
        0,
    );
    detector.delay = Duration::from_millis(15);
    let fast = Mock::sequence(vec![strings_ok(&["RJ09GA0165"])]);
    let rapid = Mock::empty();

    let resp = build(&detector, &fast, &rapid, false)
        .recognize_named(&frame(), "clear_plate.jpg")
        .unwrap();

    assert_eq!(detector.calls(), 1);
    assert_eq!(fast.dims(), [(40, 40)]); // crop only, full frame skipped
    assert_eq!(rapid.calls(), 0);
    assert_eq!(plates(&resp), ["RJ09GA0165"]);
    assert_eq!(boxes(&resp), [Some([10, 10, 50, 50])]);
    assert!(resp.results[0].execution_time_ms >= 15.0);
}

#[test]
fn test_cascade_tier1_multi_vehicle_closest_order_strict_plates() {
    // v1 100x100 (closest, unplated), v2 80x80 (plated), v3 50x50 (plated): exactly 2 results.
    let detector = MockDetector::new(
        vec![
            vehicle(VehicleType::Car, [0, 0, 100, 100], (40, 40)),
            vehicle(VehicleType::Truck, [0, 0, 80, 80], (40, 40)),
            vehicle(VehicleType::Bus, [0, 0, 50, 50], (40, 40)),
        ],
        0,
    );
    let fast = Mock::sequence(vec![
        strings_ok(&[]),
        strings_ok(&["DL01AB1234"]),
        strings_ok(&["HR26CD5678"]),
    ]);

    let resp = build(&detector, &fast, &Mock::empty(), true)
        .recognize_named(&frame(), "three_vehicles.jpg")
        .unwrap();

    assert_eq!(plates(&resp), ["DL01AB1234", "HR26CD5678"]);
    assert_eq!(boxes(&resp), [Some([0, 0, 80, 80]), Some([0, 0, 50, 50])]);
}

#[test]
fn test_cascade_tier2_crop_miss_full_frame_fast_alpr() {
    let detector = MockDetector::new(
        vec![vehicle(VehicleType::Car, [10, 10, 50, 50], (40, 40))],
        0,
    );
    let fast = Mock::sequence(vec![strings_ok(&[]), strings_ok(&["MH12AB1234"])]);

    let resp = build(&detector, &fast, &Mock::empty(), false)
        .recognize_named(&frame(), "distant_vehicle.jpg")
        .unwrap();

    assert_eq!(fast.dims(), [(40, 40), FRAME]);
    assert_eq!(plates(&resp), ["MH12AB1234"]);
    assert_eq!(boxes(&resp), [None]);
}

#[test]
fn test_cascade_tier2_tractor_zero_vehicle_fast_alpr() {
    // Zero vehicles (tractor / non-COCO) falls back to full-frame Fast-ALPR.
    let detector = MockDetector::new(vec![], 0);
    let fast = Mock::sequence(vec![strings_ok(&["PB08EE1234"])]);

    let resp = build(&detector, &fast, &Mock::empty(), false)
        .recognize_named(&frame(), "tractor.jpg")
        .unwrap();

    assert_eq!(fast.dims(), [FRAME]);
    assert_eq!(plates(&resp), ["PB08EE1234"]);
    assert_eq!(boxes(&resp), [None]);
}

#[test]
fn test_cascade_tier3_crop_rapidocr_fallback() {
    let detector = MockDetector::new(
        vec![vehicle(VehicleType::Truck, [10, 10, 50, 50], (40, 40))],
        0,
    );
    let fast = Mock::empty();
    let rapid = Mock::sequence(vec![plates_ok(&["UP14AB9999"])]);

    let resp = build(&detector, &fast, &rapid, false)
        .recognize_named(&frame(), "dirty_plate.jpg")
        .unwrap();

    assert_eq!(fast.dims(), [(40, 40), FRAME]);
    assert_eq!(rapid.dims(), [(40, 40)]); // full-frame RapidOCR skipped
    assert_eq!(plates(&resp), ["UP14AB9999"]);
    assert_eq!(boxes(&resp), [Some([10, 10, 50, 50])]);
}

#[test]
fn test_cascade_tier4_full_frame_rapidocr_fallback() {
    let detector = MockDetector::new(vec![], 0);
    let fast = Mock::empty();
    let rapid = Mock::sequence(vec![plates_ok(&["DL01XY9999"])]);

    let resp = build(&detector, &fast, &rapid, false)
        .recognize_named(&frame(), "full_fallback.jpg")
        .unwrap();

    assert_eq!(fast.dims(), [FRAME]);
    assert_eq!(rapid.dims(), [FRAME]);
    assert_eq!(plates(&resp), ["DL01XY9999"]);
    assert_eq!(boxes(&resp), [None]);
}

#[test]
fn test_cascade_all_tiers_empty_returns_clean_response() {
    let mut detector = MockDetector::new(vec![], 4);
    detector.delay = Duration::from_millis(5);

    let resp = build(&detector, &Mock::empty(), &Mock::empty(), false)
        .recognize_named(&frame(), "empty_road.jpg")
        .unwrap();

    assert!(resp.results.is_empty());
    assert_eq!(resp.human_count, 4);
    assert!(resp.execution_time_ms >= 5.0);
}

/// Log lines captured process-wide, tagged with the emitting thread. A global
/// subscriber (instead of `with_default`) avoids tracing's callsite-interest
/// races between parallel tests; each test reads only its own thread's lines.
static CAPTURED: Mutex<Vec<(ThreadId, String)>> = Mutex::new(Vec::new());
static INSTALL_CAPTURE: Once = Once::new();

struct CaptureSubscriber;

struct MessageVisitor(String);

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }
}

impl Subscriber for CaptureSubscriber {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut visitor = MessageVisitor(String::new());
        event.record(&mut visitor);
        CAPTURED.lock().push((thread::current().id(), visitor.0));
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

/// Run `run` and return the log lines it emitted on the calling thread.
fn capture_logs(run: impl FnOnce()) -> Vec<String> {
    INSTALL_CAPTURE.call_once(|| {
        tracing::subscriber::set_global_default(CaptureSubscriber)
            .expect("no other global tracing subscriber in this test binary");
    });
    let me = thread::current().id();
    let before = CAPTURED.lock().len();
    run();
    CAPTURED.lock()[before..]
        .iter()
        .filter(|(thread_id, _)| *thread_id == me)
        .map(|(_, line)| line.clone())
        .collect()
}

#[test]
fn test_cascade_stage_logging() {
    let detector = MockDetector::new(
        vec![vehicle(VehicleType::Car, [10, 10, 50, 50], (40, 40))],
        0,
    );
    let fast = Mock::sequence(vec![strings_ok(&["RJ09GA0165"])]);
    let pipeline = build(&detector, &fast, &Mock::empty(), false);

    let lines = capture_logs(|| {
        pipeline.recognize_named(&frame(), "log_test.jpg").unwrap();
    });

    for expected in [
        "[pipeline] Starting ANPR for 'log_test.jpg'",
        "[pipeline] Stage 1: Detected 1 vehicle(s), 0 human(s)",
        "[pipeline] Tier 1: Scanning 1 vehicle crop(s) via Fast-ALPR",
        "[pipeline] Tier 1 matched 1 plate(s): ['RJ09GA0165']",
        "[pipeline] Finished ANPR for 'log_test.jpg': 1 plate(s) found",
    ] {
        assert!(
            lines.iter().any(|line| line == expected),
            "missing log line {expected:?} in {lines:?}"
        );
    }
}

#[test]
fn test_log_filename_control_characters_are_neutralized() {
    let detector = MockDetector::new(vec![], 0);
    let pipeline = build(&detector, &Mock::empty(), &Mock::empty(), false);

    let lines = capture_logs(|| {
        pipeline
            .recognize_named(&frame(), "a.jpg\n[pipeline] forged\r\x1b[31m")
            .unwrap();
    });

    assert!(!lines.is_empty());
    assert!(
        lines
            .iter()
            .all(|line| !line.contains(['\n', '\r', '\x1b'])),
        "control characters leaked into logs: {lines:?}"
    );
}

// --- Fast-ALPR error fall-through ---------------------------------------------

#[test]
fn test_fast_alpr_crop_error_falls_through_to_full_frame() {
    let detector = MockDetector::new(
        vec![vehicle(VehicleType::Car, [10, 10, 50, 50], (40, 40))],
        3,
    );
    let fast = Mock::sequence(vec![
        Err(engine_error("Fast-ALPR engine failed")),
        strings_ok(&["MH12AB1234"]),
    ]);

    let resp = build(&detector, &fast, &Mock::empty(), false)
        .recognize_named(&frame(), "crop_error.jpg")
        .unwrap();

    assert_eq!(fast.dims(), [(40, 40), FRAME]);
    assert_eq!(plates(&resp), ["MH12AB1234"]);
    assert_eq!(boxes(&resp), [None]);
    assert_eq!(resp.human_count, 3);
}

#[test]
fn test_fast_alpr_total_failure_falls_through_to_rapidocr_and_keeps_human_count() {
    let detector = MockDetector::new(
        vec![vehicle(VehicleType::Car, [10, 10, 50, 50], (40, 40))],
        5,
    );
    let fast = Mock::sequence(vec![
        Err(engine_error("Fast-ALPR engine failed")),
        Err(engine_error("Fast-ALPR engine failed")),
    ]);
    let rapid = Mock::sequence(vec![plates_ok(&["UP14AB9999"])]);

    let resp = build(&detector, &fast, &rapid, false)
        .recognize_named(&frame(), "fast_down.jpg")
        .unwrap();

    assert_eq!(plates(&resp), ["UP14AB9999"]);
    assert_eq!(boxes(&resp), [Some([10, 10, 50, 50])]);
    assert_eq!(resp.human_count, 5);
}

#[test]
fn test_fast_alpr_error_mid_scan_discards_earlier_vehicle_plates() {
    // Python wraps the whole crop scan: one failing crop loses the plates of
    // the crops scanned before it, and the cascade moves on to tier 2.
    let detector = MockDetector::new(
        vec![
            vehicle(VehicleType::Car, [0, 0, 100, 100], (40, 40)),
            vehicle(VehicleType::Truck, [0, 0, 80, 80], (40, 40)),
        ],
        0,
    );
    let fast = Mock::sequence(vec![
        strings_ok(&["DL01AB1234"]),
        Err(engine_error("Fast-ALPR engine failed")),
        strings_ok(&["HR26CD5678"]),
    ]);

    let resp = build(&detector, &fast, &Mock::empty(), true)
        .recognize_named(&frame(), "mid_scan.jpg")
        .unwrap();

    assert_eq!(plates(&resp), ["HR26CD5678"]);
    assert_eq!(boxes(&resp), [None]);
}

#[test]
fn test_detector_failure_is_an_error_without_running_any_tier() {
    struct FailingDetector;
    impl VehicleDetectorTrait for FailingDetector {
        fn detect(&self, _: &RgbImage) -> Result<DetectionResult, ServiceError> {
            Err(engine_error("An internal server error occurred."))
        }
    }
    let fast = Mock::empty();
    let rapid = Mock::empty();
    let pipeline = Pipeline::new(
        FailingDetector,
        fast.clone(),
        rapid.clone(),
        Config::default(),
    );

    let err = pipeline.recognize(&frame()).unwrap_err();

    assert_eq!(err.status_code, 500);
    assert_eq!(fast.calls() + rapid.calls(), 0);
}

// --- test_ocr_strategies.py ------------------------------------------------------

#[test]
fn test_ocr_strategy_names() {
    let fast = Mock::<Vec<String>>::empty();
    let rapid = Mock::<Vec<ExtractedPlate>>::empty();

    assert_eq!(FastAlprStrategy::new(&fast).name(), "Fast-ALPR");
    assert_eq!(RapidOcrStrategy::new(&rapid).name(), "RapidOCR");
}

/// Strategy double: scripted `scan_vehicle` results (Python `MagicMock` engine).
struct ScriptedStrategy {
    script: Mutex<VecDeque<Result<Vec<PlateResult>, ServiceError>>>,
    calls: AtomicUsize,
}

impl ScriptedStrategy {
    fn new(script: Vec<Result<Vec<PlateResult>, ServiceError>>) -> Self {
        Self {
            script: Mutex::new(script.into()),
            calls: AtomicUsize::new(0),
        }
    }
}

impl OcrStrategy for ScriptedStrategy {
    fn name(&self) -> &'static str {
        "Scripted"
    }
    fn scan_vehicle(&self, _: &DetectedVehicle) -> Result<Vec<PlateResult>, ServiceError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.script.lock().pop_front().expect("script exhausted")
    }
    fn scan_full_frame(&self, _: &RgbImage) -> Result<Vec<PlateResult>, ServiceError> {
        unreachable!("scan_crops never scans the full frame")
    }
}

fn two_vehicles() -> Vec<DetectedVehicle> {
    vec![
        vehicle(VehicleType::Car, [0, 0, 100, 100], (50, 50)),
        vehicle(VehicleType::Truck, [0, 0, 80, 80], (50, 50)),
    ]
}

fn two_plates_script() -> Vec<Result<Vec<PlateResult>, ServiceError>> {
    vec![
        Ok(vec![plate_result("DL01AB1234", Some([0, 0, 100, 100]))]),
        Ok(vec![plate_result("HR26CD5678", Some([0, 0, 80, 80]))]),
    ]
}

#[test]
fn test_strategy_scan_crops_with_mock_engine() {
    let single = ScriptedStrategy::new(two_plates_script());
    let results = scan_crops_with_engine(&single, &two_vehicles(), &Config::new(false)).unwrap();
    assert_eq!(
        results,
        [plate_result("DL01AB1234", Some([0, 0, 100, 100]))]
    );
    assert_eq!(single.calls.load(Ordering::SeqCst), 1);

    let multi = ScriptedStrategy::new(two_plates_script());
    let results = scan_crops_with_engine(&multi, &two_vehicles(), &Config::new(true)).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[1].plate, "HR26CD5678");
    assert_eq!(multi.calls.load(Ordering::SeqCst), 2);
}

#[test]
fn test_scan_crops_trait_method_matches_free_function() {
    let engine = ScriptedStrategy::new(two_plates_script());

    let results = engine
        .scan_crops(&two_vehicles(), &Config::new(true))
        .unwrap();

    assert_eq!(results.len(), 2);
}

#[test]
fn test_scan_crops_dedups_plates_across_vehicles_in_first_seen_order() {
    let engine = ScriptedStrategy::new(vec![
        Ok(vec![
            plate_result("DL01AB1234", Some([0, 0, 100, 100])),
            plate_result("DL01AB1234", Some([0, 0, 100, 100])),
        ]),
        Ok(vec![
            plate_result("DL01AB1234", Some([0, 0, 80, 80])),
            plate_result("HR26CD5678", Some([0, 0, 80, 80])),
        ]),
    ]);

    let results = scan_crops_with_engine(&engine, &two_vehicles(), &Config::new(true)).unwrap();

    assert_eq!(
        results,
        [
            plate_result("DL01AB1234", Some([0, 0, 100, 100])),
            plate_result("HR26CD5678", Some([0, 0, 80, 80])),
        ]
    );
}

#[test]
fn test_scan_crops_propagates_engine_error() {
    let engine = ScriptedStrategy::new(vec![
        Ok(vec![plate_result("DL01AB1234", None)]),
        Err(engine_error("boom")),
    ]);

    let err = scan_crops_with_engine(&engine, &two_vehicles(), &Config::new(true)).unwrap_err();

    assert_eq!(err.message, "boom");
}

#[test]
fn test_fast_alpr_strategy_attaches_vehicle_box_only_to_crops() {
    let fast = Mock::always(vec!["DL01AB1234".to_owned()]);
    let strategy = FastAlprStrategy::new(&fast);
    let v = vehicle(VehicleType::Car, [1, 2, 41, 42], (40, 40));

    let on_crop = strategy.scan_vehicle(&v).unwrap();
    let on_frame = strategy.scan_full_frame(&frame()).unwrap();

    assert_eq!(on_crop, [plate_result("DL01AB1234", Some([1, 2, 41, 42]))]);
    assert_eq!(on_frame, [plate_result("DL01AB1234", None)]);
    assert_eq!(fast.dims(), [(40, 40), FRAME]);
}

#[test]
fn test_strategies_skip_empty_crops_without_calling_the_engine() {
    let fast = Mock::always(vec!["DL01AB1234".to_owned()]);
    let rapid = Mock::always(vec![ep("DL01AB1234")]);
    let empty_crop = vehicle(VehicleType::Car, [0, 0, 0, 0], (0, 0));

    assert!(
        FastAlprStrategy::new(&fast)
            .scan_vehicle(&empty_crop)
            .unwrap()
            .is_empty()
    );
    assert!(
        RapidOcrStrategy::new(&rapid)
            .scan_vehicle(&empty_crop)
            .unwrap()
            .is_empty()
    );
    assert_eq!(fast.calls() + rapid.calls(), 0);
}

#[test]
fn test_rapidocr_strategy_contains_errors_per_crop_and_continues() {
    let rapid = Mock::sequence(vec![
        Err(engine_error("OCR model crashed")),
        plates_ok(&["UP16AB1234"]),
    ]);
    let strategy = RapidOcrStrategy::new(&rapid);

    let results = strategy
        .scan_crops(&two_vehicles(), &Config::new(false))
        .unwrap();

    // The failing first crop yields nothing, so the scan moves on to the second.
    assert_eq!(results, [plate_result("UP16AB1234", Some([0, 0, 80, 80]))]);
    assert_eq!(rapid.calls(), 2);
}

#[test]
fn test_rapidocr_strategy_full_frame_error_yields_empty() {
    let rapid = Mock::sequence(vec![Err(engine_error("OCR model crashed"))]);

    let results = RapidOcrStrategy::new(&rapid)
        .scan_full_frame(&frame())
        .unwrap();

    assert!(results.is_empty());
}

// --- CLAHE single retry --------------------------------------------------------

fn small_gradient() -> RgbImage {
    RgbImage::from_fn(100, 50, |x, y| {
        image::Rgb([(x * 2) as u8, (y * 4) as u8, 90])
    })
}

#[test]
fn test_recognizer_first_pass_hit_skips_clahe_retry() {
    let extractor = Mock::sequence(vec![plates_ok(&["MH12AB1234"])]);
    let recognizer = PlateRecognizer::new(extractor.clone());

    let res = recognizer.recognize(&small_gradient()).unwrap();

    assert_eq!(res, [ep("MH12AB1234")]);
    assert_eq!(extractor.dims(), [(100, 50)]);
}

#[test]
fn test_recognizer_retries_once_on_contrast_enhanced_image() {
    let extractor = Mock::sequence(vec![plates_ok(&[]), plates_ok(&["MH12AB1234"])]);
    let recognizer = PlateRecognizer::new(extractor.clone());

    let res = recognizer.recognize(&small_gradient()).unwrap();

    assert_eq!(res, [ep("MH12AB1234")]);
    // enhance_contrast doubles an image whose short side is under 300 px
    // (scale = min(2.0, 640 / 100)).
    assert_eq!(extractor.dims(), [(100, 50), (200, 100)]);
}

#[test]
fn test_recognizer_never_retries_more_than_once() {
    let extractor = Mock::<Vec<ExtractedPlate>>::empty();
    let recognizer = PlateRecognizer::new(extractor.clone());

    let res = recognizer.recognize(&small_gradient()).unwrap();

    assert!(res.is_empty());
    assert_eq!(extractor.dims(), [(100, 50), (200, 100)]);
}

#[test]
fn test_recognizer_returns_first_pass_result_when_retry_finds_nothing() {
    // Python `retry_contrast(...) or res`: an entry-without-plate first pass is kept.
    let extractor = Mock::sequence(vec![plates_ok(&[""]), plates_ok(&[])]);
    let recognizer = PlateRecognizer::new(extractor.clone());

    let res = recognizer.recognize(&small_gradient()).unwrap();

    assert_eq!(res, [ep("")]);
}

#[test]
fn test_recognizer_retry_error_is_contained() {
    let extractor = Mock::sequence(vec![plates_ok(&[]), Err(engine_error("retry blew up"))]);
    let recognizer = PlateRecognizer::new(extractor.clone());

    let res = recognizer.recognize(&small_gradient()).unwrap();

    assert!(res.is_empty());
    assert_eq!(extractor.calls(), 2);
}

#[test]
fn test_recognizer_first_pass_error_propagates() {
    let extractor = Mock::sequence(vec![Err(engine_error("first pass failed"))]);
    let recognizer = PlateRecognizer::new(extractor.clone());

    let err = recognizer.recognize(&small_gradient()).unwrap_err();

    assert_eq!(err.message, "first pass failed");
    assert_eq!(extractor.calls(), 1);
}

#[test]
fn test_recognizer_skips_retry_when_contrast_enhancement_fails() {
    // A zero-sized image makes `enhance_contrast` fail: no second pass, no abort.
    let extractor = Mock::<Vec<ExtractedPlate>>::empty();
    let recognizer = PlateRecognizer::new(extractor.clone());

    let res = recognizer.recognize(&RgbImage::new(0, 0)).unwrap();

    assert!(res.is_empty());
    assert_eq!(extractor.dims(), [(0, 0)]);
}

// --- Config ----------------------------------------------------------------------

fn flag(value: Option<&str>) -> bool {
    Config::from_lookup(|key| {
        assert_eq!(key, ENV_ENABLE_MULTI_VEHICLE_OCR);
        value.map(str::to_owned)
    })
    .enable_multi_vehicle_ocr
}

#[test]
fn test_config_env_var_name_is_enable_multi_vehicle_ocr() {
    assert_eq!(ENV_ENABLE_MULTI_VEHICLE_OCR, "ENABLE_MULTI_VEHICLE_OCR");
}

#[test]
fn test_config_defaults_to_false() {
    assert!(!flag(None));
    assert!(!Config::default().enable_multi_vehicle_ocr);
}

#[test]
fn test_config_truthy_values_case_insensitive() {
    for value in [
        "1", "true", "TRUE", "True", "yes", "YES", "on", "On", " true ",
    ] {
        assert!(flag(Some(value)), "{value:?} must enable multi-vehicle OCR");
    }
}

#[test]
fn test_config_other_values_are_false() {
    for value in [
        "0", "false", "no", "off", "", "  ", "2", "maybe", "truee", "enabled",
    ] {
        assert!(
            !flag(Some(value)),
            "{value:?} must not enable multi-vehicle OCR"
        );
    }
}

/// pydantic's bool parser also accepts the single letters `t`/`y` (true) and
/// `f`/`n` (false), case-insensitively (pydantic-core `str_as_bool`).
#[test]
fn test_config_pydantic_single_letter_spellings() {
    for value in ["t", "T", "y", "Y", " t "] {
        assert!(flag(Some(value)), "{value:?} must enable multi-vehicle OCR");
    }
    for value in ["f", "F", "n", "N"] {
        assert!(
            !flag(Some(value)),
            "{value:?} must not enable multi-vehicle OCR"
        );
    }
}

/// `f`/`n` are recognized false spellings, so they must not log the
/// "unrecognized value" warning that a typo such as `nope` triggers.
#[test]
fn test_config_single_letter_false_spellings_are_not_warned() {
    for value in ["f", "N"] {
        let lines = capture_logs(|| {
            assert!(!flag(Some(value)));
        });
        assert!(
            !lines.iter().any(|line| line.contains("unrecognized")),
            "{value:?} was reported as unrecognized: {lines:?}"
        );
    }
    let lines = capture_logs(|| {
        assert!(!flag(Some("nope")));
    });
    assert!(
        lines.iter().any(|line| line.contains("unrecognized")),
        "a typo must still be reported: {lines:?}"
    );
}

#[test]
fn test_config_new_sets_flag() {
    assert!(Config::new(true).enable_multi_vehicle_ocr);
    assert!(!Config::new(false).enable_multi_vehicle_ocr);
}

// --- Tier-order invariant ---------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Outcome {
    Miss,
    Hit,
    Fail,
}

const OUTCOMES: [Outcome; 3] = [Outcome::Miss, Outcome::Hit, Outcome::Fail];
const TIER_PLATES: [&str; 4] = ["KA01AB0001", "KA01AB0002", "KA01AB0003", "KA01AB0004"];
const CROP: Dims = (40, 40);
const VEHICLE_BOX: [i32; 4] = [10, 10, 50, 50];

fn fast_step(outcome: Outcome, plate: &str) -> Result<Vec<String>, ServiceError> {
    match outcome {
        Outcome::Miss => strings_ok(&[]),
        Outcome::Hit => strings_ok(&[plate]),
        Outcome::Fail => Err(engine_error("Fast-ALPR engine failed")),
    }
}

fn rapid_step(outcome: Outcome, plate: &str) -> Result<Vec<ExtractedPlate>, ServiceError> {
    match outcome {
        Outcome::Miss => plates_ok(&[]),
        Outcome::Hit => plates_ok(&[plate]),
        Outcome::Fail => Err(engine_error("OCR model crashed")),
    }
}

/// Reference model: tiers in the specified order; a tier is skipped when it
/// needs vehicles and there are none; the first `Hit` ends the cascade.
fn expected_run(has_vehicle: bool, outcomes: [Outcome; 4]) -> (Vec<String>, Option<(usize, bool)>) {
    let tiers = [
        (0_usize, "fast", CROP, true),
        (1, "fast", FRAME, false),
        (2, "rapid", CROP, true),
        (3, "rapid", FRAME, false),
    ];
    let mut trace = vec!["detect".to_owned()];
    for (idx, role, dims, needs_vehicle) in tiers {
        if needs_vehicle && !has_vehicle {
            continue;
        }
        trace.push(format!("{role}:{}x{}", dims.0, dims.1));
        if outcomes[idx] == Outcome::Hit {
            return (trace, Some((idx, needs_vehicle)));
        }
    }
    (trace, None)
}

fn run_scenario(has_vehicle: bool, outcomes: [Outcome; 4]) -> (RecognitionResponse, Vec<String>) {
    let trace: Trace = Arc::new(Mutex::new(Vec::new()));
    let vehicles = if has_vehicle {
        vec![vehicle(VehicleType::Car, VEHICLE_BOX, CROP)]
    } else {
        vec![]
    };
    let mut detector = MockDetector::new(vehicles, 3);
    detector.trace = Some(Arc::clone(&trace));
    let mut fast_steps = Vec::new();
    let mut rapid_steps = Vec::new();
    if has_vehicle {
        fast_steps.push(fast_step(outcomes[0], TIER_PLATES[0]));
        rapid_steps.push(rapid_step(outcomes[2], TIER_PLATES[2]));
    }
    fast_steps.push(fast_step(outcomes[1], TIER_PLATES[1]));
    rapid_steps.push(rapid_step(outcomes[3], TIER_PLATES[3]));
    let fast = Mock::traced(fast_steps, &trace, "fast");
    let rapid = Mock::traced(rapid_steps, &trace, "rapid");

    let resp = build(&detector, &fast, &rapid, false)
        .recognize_named(&frame(), "invariant.jpg")
        .unwrap();
    let recorded = trace.lock().clone();
    (resp, recorded)
}

#[test]
fn test_tier_order_invariant_over_every_outcome_combination() {
    let mut checked = 0;
    for has_vehicle in [false, true] {
        for t1 in OUTCOMES {
            for t2 in OUTCOMES {
                for t3 in OUTCOMES {
                    for t4 in OUTCOMES {
                        let outcomes = [t1, t2, t3, t4];
                        let (resp, trace) = run_scenario(has_vehicle, outcomes);
                        let (want_trace, hit) = expected_run(has_vehicle, outcomes);
                        let label = format!("vehicle={has_vehicle} outcomes={outcomes:?}");

                        assert_eq!(trace, want_trace, "call order for {label}");
                        assert_eq!(resp.human_count, 3, "human_count for {label}");
                        match hit {
                            Some((idx, with_box)) => {
                                assert_eq!(plates(&resp), [TIER_PLATES[idx]], "plate for {label}");
                                let want_box = with_box.then_some(VEHICLE_BOX);
                                assert_eq!(boxes(&resp), [want_box], "box for {label}");
                            }
                            None => assert!(resp.results.is_empty(), "results for {label}"),
                        }
                        checked += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checked, 162);
}

#[test]
fn test_all_entries_share_one_rounded_elapsed_ms() {
    let mut detector = MockDetector::new(
        vec![
            vehicle(VehicleType::Car, [0, 0, 100, 100], (40, 40)),
            vehicle(VehicleType::Truck, [0, 0, 80, 80], (40, 40)),
        ],
        0,
    );
    detector.delay = Duration::from_millis(20);
    let fast = Mock::sequence(vec![
        strings_ok(&["DL01AB1234"]),
        strings_ok(&["HR26CD5678"]),
    ]);

    let resp = build(&detector, &fast, &Mock::empty(), true)
        .recognize_named(&frame(), "elapsed.jpg")
        .unwrap();

    assert_eq!(resp.results.len(), 2);
    assert!(resp.execution_time_ms >= 20.0 && resp.execution_time_ms < 5000.0);
    for r in &resp.results {
        assert!(
            (r.execution_time_ms - resp.execution_time_ms).abs() < f64::EPSILON,
            "entry time {} differs from response time {}",
            r.execution_time_ms,
            resp.execution_time_ms
        );
    }
    let hundredths = resp.execution_time_ms * 100.0;
    assert!(
        (hundredths - hundredths.round()).abs() < 1e-6,
        "2 dp rounding"
    );
}

// --- Panic injection (lock safety) --------------------------------------------------

struct PanicOnceYolo {
    calls: Arc<AtomicUsize>,
    output: ArrayD<f32>,
}

impl YoloBackend for PanicOnceYolo {
    fn run(&mut self, _input: Array4<f32>) -> Result<ArrayD<f32>, DetectorError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            panic!("simulated inference panic under the detector lock");
        }
        Ok(self.output.clone())
    }
}

/// One car (COCO class 2) at conf 0.9 on a 160x160 frame: letterbox gain 4,
/// no padding, so the model-space box is the image box scaled by 4.
fn one_car_yolo_output() -> ArrayD<f32> {
    let mut tensor = ArrayD::<f32>::zeros(IxDyn(&[1, 84, 8400]));
    let (cx, cy, w, h) = (240.0_f32, 240.0, 320.0, 320.0); // image box (20,20)-(100,100) x4
    tensor[[0, 0, 0]] = cx;
    tensor[[0, 1, 0]] = cy;
    tensor[[0, 2, 0]] = w;
    tensor[[0, 3, 0]] = h;
    tensor[[0, 4 + 2, 0]] = 0.9;
    tensor
}

#[test]
fn test_pipeline_recovers_after_panic_in_detector_lock() {
    let detector = VehicleDetector::with_backend(PanicOnceYolo {
        calls: Arc::new(AtomicUsize::new(0)),
        output: one_car_yolo_output(),
    });
    let rapid = Mock::always(vec![ep("MH12AB1234")]);
    let pipeline = Pipeline::new(detector, Mock::empty(), rapid, Config::default());
    let img = RgbImage::new(160, 160);

    let first = catch_unwind(AssertUnwindSafe(|| pipeline.recognize(&img)));
    assert!(first.is_err(), "first call must panic inside the backend");

    let second = pipeline.recognize(&img).expect("lock must not be poisoned");
    assert_eq!(plates(&second), ["MH12AB1234"]);
    assert_eq!(boxes(&second), [Some([20, 20, 100, 100])]);
}

struct PanicOnceRapid {
    calls: AtomicUsize,
}

impl RapidOcrBackend for PanicOnceRapid {
    fn run_raw(&self, _img: &RgbImage) -> Result<RapidOcrRawResult, RapidOcrError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            panic!("simulated RapidOCR panic");
        }
        Ok(RapidOcrRawResult {
            boxes: vec![[[10.0, 10.0], [110.0, 10.0], [110.0, 40.0], [10.0, 40.0]]],
            txts: vec!["MH12AB1234".to_owned()],
            scores: vec![0.95],
        })
    }
}

#[test]
fn test_pipeline_recovers_after_panic_in_rapidocr_engine() {
    let recognizer = PlateRecognizer::new(BackendExtractor(PanicOnceRapid {
        calls: AtomicUsize::new(0),
    }));
    let detector = MockDetector::new(vec![], 0);
    let pipeline = Pipeline::new(detector, Mock::empty(), recognizer, Config::default());

    let first = catch_unwind(AssertUnwindSafe(|| pipeline.recognize(&frame())));
    assert!(first.is_err(), "first call must panic inside the engine");

    let second = pipeline.recognize(&frame()).expect("pipeline still works");
    assert_eq!(plates(&second), ["MH12AB1234"]);
    assert_eq!(boxes(&second), [None]);
}

struct FailingRapid;

impl RapidOcrBackend for FailingRapid {
    fn run_raw(&self, _img: &RgbImage) -> Result<RapidOcrRawResult, RapidOcrError> {
        Err(RapidOcrError::Inference(
            "onnx exploded 0xDEADBEEF".to_owned(),
        ))
    }
}

#[test]
fn test_rapidocr_backend_failure_yields_empty_results() {
    let recognizer = PlateRecognizer::new(BackendExtractor(FailingRapid));
    let pipeline = Pipeline::new(
        MockDetector::new(vec![], 2),
        Mock::empty(),
        recognizer,
        Config::default(),
    );

    let resp = pipeline.recognize(&frame()).unwrap();

    assert!(resp.results.is_empty());
    assert_eq!(resp.human_count, 2);
}

struct FailingYolo;

impl YoloBackend for FailingYolo {
    fn run(&mut self, _input: Array4<f32>) -> Result<ArrayD<f32>, DetectorError> {
        Err(DetectorError::Inference(
            "onnx exploded 0xDEADBEEF".to_owned(),
        ))
    }
}

#[test]
fn test_detector_failure_message_does_not_leak_internals() {
    let pipeline = Pipeline::new(
        VehicleDetector::with_backend(FailingYolo),
        Mock::empty(),
        Mock::empty(),
        Config::default(),
    );

    let err = pipeline.recognize(&RgbImage::new(160, 160)).unwrap_err();

    assert_eq!(err.message, "An internal server error occurred.");
    assert_eq!(err.status_code, 500);
}

// --- Decode-inclusive timing (A9 review) -------------------------------------------

/// Python `recognize_plate_image` starts its clock before decoding, so the
/// reported time includes decode. `recognize_since` takes that earlier start:
/// with instant mocks, the elapsed time can only come from the 120 ms the
/// caller spent before the cascade began.
#[test]
fn test_recognize_since_counts_time_before_the_cascade() {
    let detector = MockDetector::new(vec![], 0);
    let fast = Mock::sequence(vec![strings_ok(&["MH12AB1234"])]);
    let pipeline = build(&detector, &fast, &Mock::empty(), false);
    let start = std::time::Instant::now()
        .checked_sub(Duration::from_millis(120))
        .expect("monotonic clock is past 120 ms");

    let resp = pipeline
        .recognize_since(&frame(), "decode_first.jpg", start)
        .unwrap();

    assert_eq!(plates(&resp), ["MH12AB1234"]);
    assert!(
        resp.execution_time_ms >= 120.0 && resp.execution_time_ms < 5000.0,
        "elapsed {} must include the 120 ms before the cascade",
        resp.execution_time_ms
    );
    assert!((resp.results[0].execution_time_ms - resp.execution_time_ms).abs() < f64::EPSILON);
}

/// `recognize_named` keeps timing from its own call: with instant mocks the
/// cascade takes far less than the 120 ms offset used above.
#[test]
fn test_recognize_named_times_from_its_own_call() {
    let detector = MockDetector::new(vec![], 0);
    let pipeline = build(&detector, &Mock::empty(), &Mock::empty(), false);

    let resp = pipeline.recognize_named(&frame(), "now.jpg").unwrap();

    assert!(resp.execution_time_ms < 120.0, "{}", resp.execution_time_ms);
}
