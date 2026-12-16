//! Fast-ALPR plate detector and CCT OCR (Task A7).

pub mod detector;
pub mod engine;
pub mod ocr;
pub mod padding;

use image::RgbImage;

use crate::api_types::ServiceError;
use crate::image_input::make_dummy_frame;
use crate::plate_rules::resolve_plate_from_text;

pub use detector::{DETECTOR_CONF_THRESH, DETECTOR_INPUT_SIZE, PlateDetection, detect_plates};
pub use engine::{FastAlprEngine, get_fast_alpr_engine};
pub use ocr::{OCR_HEIGHT, OCR_WIDTH, OcrPrediction, assert_ocr_input_uint8, recognize_plate_crop};
pub use padding::{DEFAULT_PAD_X_PCT, DEFAULT_PAD_Y_PCT, compute_padded_box, compute_padded_crop};

/// Full Fast-ALPR detection + OCR record for a single detected plate region.
#[derive(Debug, Clone, PartialEq)]
pub struct FastAlprDetection {
    pub bbox: [i32; 4],
    pub conf: f32,
    pub padded_box: [i32; 4],
    pub ocr: Option<OcrPrediction>,
}

/// Detailed Fast-ALPR scan output matching `fast_alpr.json` scan entries.
#[derive(Debug, Clone, PartialEq)]
pub struct FastAlprScan {
    pub detections: Vec<FastAlprDetection>,
    pub plates: Vec<String>,
}

/// Run Fast-ALPR detection, padding, OCR, sorting, and Indian plate resolution on `img`.
pub fn scan_fast_alpr(img: &RgbImage) -> Result<FastAlprScan, ServiceError> {
    let engine = get_fast_alpr_engine()?;
    let raw_dets = engine.with_detector_session(|sess| detect_plates(sess, img))?;

    let (w, h) = img.dimensions();
    let mut detections = Vec::with_capacity(raw_dets.len());
    let mut scored: Vec<(f32, String)> = Vec::new();

    for det in raw_dets {
        let padded_box = compute_padded_box(w, h, det.bbox, DEFAULT_PAD_X_PCT, DEFAULT_PAD_Y_PCT);
        // Python would raise on the empty crop (cv2.resize of an empty array); a box that lies
        // wholly outside the frame carries no plate, so skip it instead of failing the scan.
        if padded_box[2] <= padded_box[0] || padded_box[3] <= padded_box[1] {
            continue;
        }
        let crop = compute_padded_crop(img, det.bbox, DEFAULT_PAD_X_PCT, DEFAULT_PAD_Y_PCT);
        let ocr = engine.with_ocr_session(|sess| recognize_plate_crop(sess, &crop))?;
        if let Some(ref pred) = ocr {
            scored.push((pred.mean_conf, pred.text.clone()));
        }
        detections.push(FastAlprDetection {
            bbox: det.bbox,
            conf: det.conf,
            padded_box,
            ocr,
        });
    }

    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut plates = Vec::new();
    for (_, raw_text) in scored {
        if let Some(plate) = resolve_plate_from_text(&raw_text)
            && !plates.contains(&plate)
        {
            plates.push(plate);
        }
    }

    Ok(FastAlprScan { detections, plates })
}

/// Run Fast-ALPR on an RGB image and return deduplicated valid Indian plates, sorted by OCR confidence.
pub fn run_fast_alpr(img: &RgbImage) -> Result<Vec<String>, ServiceError> {
    Ok(scan_fast_alpr(img)?.plates)
}

/// Non-fatal warm-up of the Fast-ALPR detector (608x608) and OCR (64x128) models.
#[must_use]
pub fn warm_up() -> bool {
    let Ok(engine) = get_fast_alpr_engine() else {
        tracing::warn!("Fast-ALPR warm-up failed: engine load error");
        return false;
    };
    let det_frame = make_dummy_frame(DETECTOR_INPUT_SIZE, DETECTOR_INPUT_SIZE);
    if engine
        .with_detector_session(|sess| detect_plates(sess, &det_frame))
        .is_err()
    {
        tracing::warn!("Fast-ALPR detector warm-up failed");
        return false;
    }
    let ocr_frame = make_dummy_frame(OCR_HEIGHT, OCR_WIDTH);
    if engine
        .with_ocr_session(|sess| recognize_plate_crop(sess, &ocr_frame))
        .is_err()
    {
        tracing::warn!("Fast-ALPR OCR warm-up failed");
        return false;
    }
    true
}
