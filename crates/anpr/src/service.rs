//! AnprService: semaphore-bounded entry point shared by /recognize and hermes (Task A10).
//!
//! Port of the Python `asyncio.Semaphore(MAX_CONCURRENT_INFERENCES)` around
//! decode + cascade (`api/routes/recognition.py`, `core/lifespan.py`). The
//! decode and the cascade run in `spawn_blocking`; the semaphore permit is
//! moved into that closure, so a caller that stops waiting (timeout, dropped
//! request) never frees a slot while its job is still using memory and CPU.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::api_types::{RecognitionResponse, ServiceError};
use crate::config::Config;
use crate::detector::VehicleDetector;
use crate::image_input::{InvalidImage, decode_image};
use crate::pipeline::{DEFAULT_FILENAME, Pipeline};

/// Concurrent decode + cascade jobs (`constants.MAX_CONCURRENT_INFERENCES`).
pub const MAX_CONCURRENT_INFERENCES: usize = 4;

/// How long an in-process caller (hermes) waits for a recognition.
pub const CALLER_TIMEOUT: Duration = Duration::from_secs(30);

/// One image to recognize: the raw upload bytes and their declared metadata.
#[derive(Debug, Clone, Default)]
pub struct Upload {
    /// Encoded image bytes, decoded inside the semaphore.
    pub bytes: Vec<u8>,
    /// Declared MIME type (allowlisted by `decode_image`); `None` skips the check.
    pub content_type: Option<String>,
    /// Client filename, used only in log lines.
    pub filename: Option<String>,
}

/// Why a recognition produced no response.
#[derive(Debug, thiserror::Error)]
pub enum RecognizeError {
    /// The upload is not an acceptable image (HTTP 400).
    #[error(transparent)]
    InvalidImage(#[from] InvalidImage),
    /// The cascade failed (status carried by the error).
    #[error(transparent)]
    Service(#[from] ServiceError),
    /// The caller's time limit passed; the job may still be running.
    #[error("recognition timed out")]
    Timeout,
    /// The blocking job panicked or could not be scheduled.
    #[error("recognition worker failed")]
    Worker,
}

/// Shared, cheaply cloneable recognition service.
#[derive(Clone)]
pub struct AnprService {
    pipeline: Arc<Pipeline>,
    permits: Arc<Semaphore>,
}

impl AnprService {
    /// Wrap `pipeline` behind a `Semaphore(MAX_CONCURRENT_INFERENCES)`.
    #[must_use]
    pub fn new(pipeline: Pipeline) -> Self {
        Self {
            pipeline: Arc::new(pipeline),
            permits: Arc::new(Semaphore::new(MAX_CONCURRENT_INFERENCES)),
        }
    }

    /// The production cascade configured from the environment.
    #[must_use]
    pub fn production() -> Self {
        Self::new(Pipeline::production(Config::from_env()))
    }

    /// Free inference slots right now.
    #[must_use]
    pub fn available_permits(&self) -> usize {
        self.permits.available_permits()
    }

    /// Decode and recognize `upload`, waiting for a free slot first.
    pub async fn recognize(&self, upload: Upload) -> Result<RecognitionResponse, RecognizeError> {
        let permit = Arc::clone(&self.permits)
            .acquire_owned()
            .await
            .map_err(|_| RecognizeError::Worker)?;
        let pipeline = Arc::clone(&self.pipeline);
        let job = tokio::task::spawn_blocking(move || run_job(&pipeline, upload, permit));
        job.await.unwrap_or_else(|err| {
            tracing::error!(panicked = err.is_panic(), "recognition worker failed");
            Err(RecognizeError::Worker)
        })
    }

    /// [`Self::recognize`] bounded by `limit`. On timeout the blocking job
    /// keeps its permit until it finishes; its late result is dropped.
    pub async fn recognize_within(
        &self,
        upload: Upload,
        limit: Duration,
    ) -> Result<RecognitionResponse, RecognizeError> {
        tokio::time::timeout(limit, self.recognize(upload))
            .await
            .unwrap_or(Err(RecognizeError::Timeout))
    }
}

/// Runs on a blocking thread. `permit` lives exactly as long as this job,
/// including during a panic unwind. Like `recognition.py`, decode happens
/// first and the cascade clock starts after it, so `execution_time_ms`
/// excludes decode.
fn run_job(
    pipeline: &Pipeline,
    upload: Upload,
    permit: OwnedSemaphorePermit,
) -> Result<RecognitionResponse, RecognizeError> {
    let _slot = permit;
    let Upload {
        bytes,
        content_type,
        filename,
    } = upload;
    let image = decode_image(&bytes, content_type.as_deref())?;
    drop(bytes);
    let name = filename
        .as_deref()
        .filter(|name| !name.is_empty())
        .unwrap_or(DEFAULT_FILENAME);
    Ok(pipeline.recognize_named(&image, name)?)
}

/// Outcome of the startup warm-up (`core/lifespan.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmUpReport {
    /// YOLO26n vehicle detector warmed.
    pub detector: bool,
    /// Fast-ALPR and RapidOCR both warmed.
    pub ocr: bool,
}

impl WarmUpReport {
    /// Every engine warmed.
    #[must_use]
    pub const fn all_ok(self) -> bool {
        self.detector && self.ocr
    }
}

/// Warm the production engines (YOLO26n 640x640, Fast-ALPR, RapidOCR 64x128
/// zero frames). Never fails: a broken model only degrades to lazy loading.
#[must_use]
pub fn warm_up_models() -> WarmUpReport {
    warm_up_with(
        || VehicleDetector::shared().warm_up(),
        crate::fast_alpr::warm_up,
        crate::rapidocr::warm_up_rapidocr,
    )
}

/// Run each warm-up step (detector, then Fast-ALPR, then RapidOCR; every step
/// runs even if an earlier one failed or panicked) and log the outcome.
pub fn warm_up_with(
    detector: impl FnOnce() -> bool,
    fast_alpr: impl FnOnce() -> bool,
    rapid_ocr: impl FnOnce() -> bool,
) -> WarmUpReport {
    let detector = guarded("YOLO26n", detector);
    let fast_ok = guarded("Fast-ALPR", fast_alpr);
    let rapid_ok = guarded("RapidOCR", rapid_ocr);
    let report = WarmUpReport {
        detector,
        ocr: fast_ok && rapid_ok,
    };
    if report.all_ok() {
        tracing::info!("AI models initialized, pre-warmed, and verified successfully.");
    } else {
        tracing::warn!(
            "Non-fatal: model warm-up failed (detector={}, ocr={}); continuing",
            report.detector,
            report.ocr
        );
    }
    report
}

/// A panicking warm-up step counts as a failure instead of aborting startup.
fn guarded(engine: &str, step: impl FnOnce() -> bool) -> bool {
    catch_unwind(AssertUnwindSafe(step)).unwrap_or_else(|_| {
        tracing::error!("{engine} warm-up panicked");
        false
    })
}
