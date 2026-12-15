//! Thread-safe Fast-ALPR ONNX engine singleton with separate `parking_lot::Mutex` locks.

use std::sync::OnceLock;

use ort::session::Session;
use parking_lot::Mutex;

use crate::api_types::ServiceError;
use crate::models::load_verified;

use super::ocr::assert_ocr_input_uint8;

const DETECTOR_MODEL_NAME: &str = "fast_alpr_plate_detector";
const OCR_MODEL_NAME: &str = "fast_alpr_plate_ocr";

/// Holds the verified detector and OCR ONNX sessions under separate poison-free locks.
pub struct FastAlprEngine {
    detector: Mutex<Session>,
    ocr: Mutex<Session>,
    ocr_uint8_verified: bool,
}

static ENGINE: OnceLock<FastAlprEngine> = OnceLock::new();
static INIT_LOCK: Mutex<()> = Mutex::new(());

impl FastAlprEngine {
    /// Load both verified Fast-ALPR models and verify the OCR input dtype is `uint8`.
    pub fn load() -> Result<Self, ServiceError> {
        let detector = load_verified(DETECTOR_MODEL_NAME)
            .map_err(|_| ServiceError::new("Fast-ALPR detector model load failed", 500))?;
        let ocr = load_verified(OCR_MODEL_NAME)
            .map_err(|_| ServiceError::new("Fast-ALPR OCR model load failed", 500))?;
        assert_ocr_input_uint8(&ocr)?;
        Ok(Self {
            detector: Mutex::new(detector),
            ocr: Mutex::new(ocr),
            ocr_uint8_verified: true,
        })
    }

    /// Whether the OCR session's `uint8` input dtype was verified at load time.
    #[must_use]
    pub fn ocr_input_is_uint8(&self) -> bool {
        self.ocr_uint8_verified
    }

    /// Acquire the detector session lock, run `f`, and release the lock.
    pub fn with_detector_session<R>(&self, f: impl FnOnce(&mut Session) -> R) -> R {
        let mut guard = self.detector.lock();
        f(&mut guard)
    }

    /// Acquire the OCR session lock, run `f`, and release the lock.
    pub fn with_ocr_session<R>(&self, f: impl FnOnce(&mut Session) -> R) -> R {
        let mut guard = self.ocr.lock();
        f(&mut guard)
    }
}

/// Return the shared `FastAlprEngine` singleton, initializing it once on first use.
pub fn get_fast_alpr_engine() -> Result<&'static FastAlprEngine, ServiceError> {
    if let Some(engine) = ENGINE.get() {
        return Ok(engine);
    }
    let _guard = INIT_LOCK.lock();
    if let Some(engine) = ENGINE.get() {
        return Ok(engine);
    }
    let engine = FastAlprEngine::load()?;
    let _ = ENGINE.set(engine);
    Ok(ENGINE.get().expect("ENGINE initialized under INIT_LOCK"))
}
