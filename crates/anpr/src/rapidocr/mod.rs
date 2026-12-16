//! RapidOCR 3.10.0 det + cls + rec engine (Task A8): a port of
//! `app/services/ocr/rapidocr/{engine,runner}.py` and the RapidOCR pipeline
//! they call (`PP-OCRv6_det_small`, `ch_ppocr_mobile_v2.0_cls_mobile`,
//! `PP-OCRv6_rec_small`). Parameters mirror `tests/golden/models.json`.
//!
//! Like `runner.py`, the RGB image is handed to the models as-is (RapidOCR
//! does not reorder channels for `np.ndarray` input).

pub mod chars;
pub mod clipper;
pub mod cls;
pub mod config;
pub mod det;
pub mod error;
pub mod geometry;
pub mod mask;
pub mod preprocess;
pub mod rec;
pub mod warp;

use std::sync::OnceLock;

use image::{Rgb, RgbImage};
use ndarray::Ix4;
use ort::{inputs, session::Session, value::Tensor};
use parking_lot::Mutex;

use crate::models::load_verified;
use crate::spatial::{OcrToken, RawBox, get_box_geometry};

pub use chars::{
    EXPECTED_CHAR_COUNT, EXPECTED_CHAR_SHA256, ctc_greedy_decode, load_verified_chars,
};
pub use config::{ClsConfig, DetConfig, GlobalConfig, LimitType, RapidOcrConfig, RecConfig};
pub use det::{db_postprocess, det_preprocess, sorted_boxes};
pub use error::RapidOcrError;
pub use geometry::Quad;

const DET_INPUT_NAME: &str = "x";
const DET_OUTPUT_NAME: &str = "fetch_name_0";
const WARMUP_WIDTH: u32 = 128;
const WARMUP_HEIGHT: u32 = 64;
/// `runner.py` sorts tokens by `cy`, placing tokens without a centroid last.
const MISSING_CY: f64 = 9999.0;

static ENGINE: OnceLock<RapidOcrEngine> = OnceLock::new();
static ENGINE_INIT: Mutex<()> = Mutex::new(());

/// RapidOCR output before `OcrToken` conversion (`boxes`, `txts`, `scores`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RapidOcrRawResult {
    pub boxes: Vec<Quad>,
    pub txts: Vec<String>,
    pub scores: Vec<f64>,
}

/// A RapidOCR execution backend (lets tests inject failures and panics).
pub trait RapidOcrBackend: Send + Sync {
    /// Run det + cls + rec on an oriented RGB image.
    fn run_raw(&self, img: &RgbImage) -> Result<RapidOcrRawResult, RapidOcrError>;
}

/// RapidOCR engine over verified ONNX Runtime sessions, each behind a
/// poison-free `parking_lot::Mutex` so a panicking request cannot wedge it.
pub struct RapidOcrEngine {
    det: Mutex<Session>,
    cls: Mutex<Session>,
    rec: Mutex<Session>,
    chars: Vec<String>,
    config: RapidOcrConfig,
}

impl RapidOcrEngine {
    /// Load `rapidocr_det`, `rapidocr_cls` and `rapidocr_rec` through
    /// `models::load_verified` and verify the recognition dictionary.
    pub fn new() -> Result<Self, RapidOcrError> {
        Self::with_config(RapidOcrConfig::default())
    }

    /// Same as [`RapidOcrEngine::new`] with an explicit configuration.
    pub fn with_config(config: RapidOcrConfig) -> Result<Self, RapidOcrError> {
        Ok(Self {
            chars: load_verified_chars()?,
            det: Mutex::new(load_verified("rapidocr_det")?),
            cls: Mutex::new(load_verified("rapidocr_cls")?),
            rec: Mutex::new(load_verified("rapidocr_rec")?),
            config,
        })
    }

    /// Detected quads in `work_img` pixels, in `sorted_boxes` order.
    fn detect(&self, work_img: &RgbImage) -> Result<Vec<Quad>, RapidOcrError> {
        let Some(tensor) = det_preprocess(work_img, &self.config.det)? else {
            return Ok(Vec::new());
        };
        let input = Tensor::from_array(tensor)?;
        let mut session = self.det.lock();
        let outputs = session.run(inputs![DET_INPUT_NAME => input])?;
        let pred = outputs[DET_OUTPUT_NAME]
            .try_extract_array::<f32>()?
            .into_dimensionality::<Ix4>()
            .map_err(|e| RapidOcrError::InvalidShape(format!("det output: {e}")))?;
        let (w, h) = work_img.dimensions();
        Ok(sorted_boxes(&db_postprocess(pred, w, h, &self.config.det)))
    }

    /// Full pipeline: filtered boxes (input-image pixels), texts and scores.
    pub fn run_raw(&self, img: &RgbImage) -> Result<RapidOcrRawResult, RapidOcrError> {
        let (ori_w, ori_h) = img.dimensions();
        if ori_w == 0 || ori_h == 0 {
            return Ok(RapidOcrRawResult::default());
        }
        let global = &self.config.global;
        let scaled = preprocess::preprocess_img(img, global)?;
        let (work, pad_top) = if global.use_vertical_padding {
            preprocess::apply_vertical_padding(&scaled.img, global)?
        } else {
            (scaled.img.clone(), 0)
        };
        let mut boxes = Vec::new();
        let mut crops = Vec::new();
        for quad in self.detect(&work)? {
            if let Some(crop) = warp::get_rotate_crop_image(&work, &quad)? {
                boxes.push(quad);
                crops.push(crop);
            }
        }
        if crops.is_empty() {
            return Ok(RapidOcrRawResult::default());
        }
        if global.use_cls {
            cls::classify_and_rotate(&self.cls, &mut crops, &self.config.cls)?;
        }
        let recognized = rec::recognize_crops(&self.rec, &crops, &self.chars, &self.config.rec)?;
        let mapped = preprocess::map_boxes_to_original(&boxes, pad_top, &scaled, (ori_w, ori_h));
        Ok(filter_raw_output(mapped, recognized, global.text_score))
    }

    /// RapidOCR tokens sorted by `cy`; empty on any error (logged).
    #[must_use]
    pub fn run(&self, img: &RgbImage) -> Vec<OcrToken> {
        run_rapidocr_inference_with(img, self)
    }

    /// Non-fatal warm-up on a black 64x128 frame.
    #[must_use]
    pub fn warm_up(&self) -> bool {
        warm_up_with(self)
    }
}

impl RapidOcrBackend for RapidOcrEngine {
    fn run_raw(&self, img: &RgbImage) -> Result<RapidOcrRawResult, RapidOcrError> {
        Self::run_raw(self, img)
    }
}

/// Drop blank texts (`str.strip()`), then scores below `text_score`.
fn filter_raw_output(
    boxes: Vec<Quad>,
    recognized: Vec<(String, f64)>,
    text_score: f64,
) -> RapidOcrRawResult {
    let mut out = RapidOcrRawResult::default();
    for (quad, (txt, score)) in boxes.into_iter().zip(recognized) {
        if txt.trim().is_empty() || score < text_score {
            continue;
        }
        out.boxes.push(quad);
        out.txts.push(txt);
        out.scores.push(score);
    }
    out
}

/// `runner.py`: one `OcrToken` per text with box geometry, stable-sorted by `cy`.
fn to_sorted_tokens(raw: RapidOcrRawResult) -> Vec<OcrToken> {
    let mut tokens: Vec<OcrToken> = raw
        .boxes
        .iter()
        .zip(raw.txts.into_iter().zip(raw.scores))
        .map(|(quad, (text, score))| {
            let geom = get_box_geometry(Some(RawBox::Poly(quad)));
            OcrToken {
                text,
                score,
                cx: geom.cx,
                cy: geom.cy,
                bbox: geom.bbox,
            }
        })
        .collect();
    tokens.sort_by(|a, b| {
        a.cy.unwrap_or(MISSING_CY)
            .total_cmp(&b.cy.unwrap_or(MISSING_CY))
    });
    tokens
}

/// Process-wide engine (`get_rapidocr_engine`). A failed load is not cached,
/// so the next call retries, like the Python lazy singleton.
pub fn get_rapidocr_engine() -> Result<&'static RapidOcrEngine, RapidOcrError> {
    if let Some(engine) = ENGINE.get() {
        return Ok(engine);
    }
    let _init = ENGINE_INIT.lock();
    if let Some(engine) = ENGINE.get() {
        return Ok(engine);
    }
    let engine = RapidOcrEngine::new()?;
    Ok(ENGINE.get_or_init(|| engine))
}

/// `run_rapidocr_inference` over any backend: tokens sorted by `cy`, or empty
/// (with an error log) when the backend fails.
#[must_use]
pub fn run_rapidocr_inference_with<B: RapidOcrBackend + ?Sized>(
    img: &RgbImage,
    backend: &B,
) -> Vec<OcrToken> {
    match backend.run_raw(img) {
        Ok(raw) => to_sorted_tokens(raw),
        Err(err) => {
            tracing::error!("[ocr/rapidocr] OCR execution failed: {err}");
            Vec::new()
        }
    }
}

/// `run_rapidocr_inference` with the process-wide engine.
#[must_use]
pub fn run_rapidocr_inference(img: &RgbImage) -> Vec<OcrToken> {
    match get_rapidocr_engine() {
        Ok(engine) => run_rapidocr_inference_with(img, engine),
        Err(err) => {
            tracing::error!("[ocr/rapidocr] OCR execution failed: {err}");
            Vec::new()
        }
    }
}

/// Warm-up pass on a black 64x128 frame; failures are logged, never fatal.
#[must_use]
pub fn warm_up_with<B: RapidOcrBackend + ?Sized>(backend: &B) -> bool {
    let dummy = RgbImage::from_pixel(WARMUP_WIDTH, WARMUP_HEIGHT, Rgb([0, 0, 0]));
    match backend.run_raw(&dummy) {
        Ok(_) => true,
        Err(err) => {
            tracing::error!("RapidOCR warmup failed: {err}");
            false
        }
    }
}

/// Warm up the process-wide engine (loading it first).
#[must_use]
pub fn warm_up_rapidocr() -> bool {
    match get_rapidocr_engine() {
        Ok(engine) => warm_up_with(engine),
        Err(err) => {
            tracing::error!("RapidOCR warmup failed: {err}");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::path::Path;

    use super::*;
    use crate::models::load_verified_in;

    const MODELS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");

    fn engine() -> RapidOcrEngine {
        let load = |name| Mutex::new(load_verified_in(Path::new(MODELS_DIR), name).expect(name));
        RapidOcrEngine {
            det: load("rapidocr_det"),
            cls: load("rapidocr_cls"),
            rec: load("rapidocr_rec"),
            chars: load_verified_chars().expect("verified rec chars"),
            config: RapidOcrConfig::default(),
        }
    }

    #[test]
    fn session_locks_stay_usable_after_a_panic_while_held() {
        let engine = engine();
        for (name, lock) in [
            ("det", &engine.det),
            ("cls", &engine.cls),
            ("rec", &engine.rec),
        ] {
            let held = catch_unwind(AssertUnwindSafe(|| {
                let _session = lock.lock();
                panic!("simulated panic while holding the {name} session lock");
            }));
            assert!(held.is_err(), "{name}: the closure must panic");
            assert!(lock.try_lock().is_some(), "{name}: lock still held");
        }
        // Each session still runs: det via warm-up, cls and rec on a grey strip.
        assert!(engine.warm_up(), "det session after the panic");
        let mut crops = vec![RgbImage::from_pixel(160, 48, Rgb([128, 128, 128]))];
        cls::classify_and_rotate(&engine.cls, &mut crops, &engine.config.cls)
            .expect("cls session after the panic");
        let recognized =
            rec::recognize_crops(&engine.rec, &crops, &engine.chars, &engine.config.rec)
                .expect("rec session after the panic");
        assert_eq!(recognized.len(), 1);
    }
}
