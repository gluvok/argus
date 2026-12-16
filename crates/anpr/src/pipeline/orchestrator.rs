//! Vehicle-first 4-tier cascaded fallback (`pipeline/orchestrator.py`).

use std::time::Instant;

use image::RgbImage;

use crate::api_types::{PlateResult, RecognitionResponse, ServiceError, round_ms};
use crate::config::Config;

use super::production::{ProcessFastAlpr, SharedVehicleDetector};
use super::recognizer::{PlateRecognizer, ProcessRapidOcrExtractor};
use super::strategies::{FastAlprStrategy, OcrStrategy, RapidOcrStrategy};
use super::traits::{FastAlprTrait, RapidOcrTrait, VehicleDetectorTrait};

/// Filename used in logs when the caller has none.
pub const DEFAULT_FILENAME: &str = "image.jpg";

/// Longest filename (in chars) copied into a log line.
const MAX_LOGGED_FILENAME_CHARS: usize = 128;

/// The cascade over injected engines.
pub struct Pipeline {
    detector: Box<dyn VehicleDetectorTrait>,
    fast_alpr: Box<dyn FastAlprTrait>,
    rapid_ocr: Box<dyn RapidOcrTrait>,
    config: Config,
}

impl Pipeline {
    /// Wire a pipeline from explicit engines.
    #[must_use]
    pub fn new(
        detector: impl VehicleDetectorTrait + 'static,
        fast_alpr: impl FastAlprTrait + 'static,
        rapid_ocr: impl RapidOcrTrait + 'static,
        config: Config,
    ) -> Self {
        Self {
            detector: Box::new(detector),
            fast_alpr: Box::new(fast_alpr),
            rapid_ocr: Box::new(rapid_ocr),
            config,
        }
    }

    /// Wire the real engines. Models load lazily on first use, like Python.
    #[must_use]
    pub fn production(config: Config) -> Self {
        Self::new(
            SharedVehicleDetector,
            ProcessFastAlpr,
            PlateRecognizer::new(ProcessRapidOcrExtractor),
            config,
        )
    }

    /// Run the cascade on a decoded RGB image.
    pub fn recognize(&self, image: &RgbImage) -> Result<RecognitionResponse, ServiceError> {
        self.recognize_named(image, DEFAULT_FILENAME)
    }

    /// Run the cascade; `filename` only labels log lines.
    pub fn recognize_named(
        &self,
        image: &RgbImage,
        filename: &str,
    ) -> Result<RecognitionResponse, ServiceError> {
        self.recognize_since(image, filename, Instant::now())
    }

    /// Run the cascade, timing from `start` instead of from this call. Python
    /// `recognize_plate_image` starts its clock before decoding the upload, so
    /// callers that decode first pass the instant taken before the decode.
    pub fn recognize_since(
        &self,
        image: &RgbImage,
        filename: &str,
        start: Instant,
    ) -> Result<RecognitionResponse, ServiceError> {
        let name = sanitize_for_log(filename);
        tracing::info!("[pipeline] Starting ANPR for '{name}'");
        let (plates, human_count) = self.execute_cascade(image)?;
        tracing::info!(
            "[pipeline] Finished ANPR for '{name}': {} plate(s) found",
            plates.len()
        );
        Ok(build_response(plates, start, human_count))
    }

    /// Stage 1 detection, then tiers 1 to 4 with an early return on the first hit.
    fn execute_cascade(&self, image: &RgbImage) -> Result<(Vec<PlateResult>, usize), ServiceError> {
        let detection = self.detector.detect(image)?;
        let (vehicles, humans) = (detection.vehicles, detection.human_count);
        tracing::info!(
            "[pipeline] Stage 1: Detected {} vehicle(s), {humans} human(s)",
            vehicles.len()
        );
        let fast = FastAlprStrategy::new(self.fast_alpr.as_ref());
        let rapid = RapidOcrStrategy::new(self.rapid_ocr.as_ref());

        if !vehicles.is_empty() {
            tracing::info!(
                "[pipeline] Tier 1: Scanning {} vehicle crop(s) via Fast-ALPR",
                vehicles.len()
            );
            let scanned = fast_alpr_or_empty(fast.scan_crops(&vehicles, &self.config));
            if let Some(hit) = matched(1, scanned) {
                return Ok((hit, humans));
            }
        }

        tracing::info!("[pipeline] Tier 2: Running Full-Frame Fast-ALPR fallback");
        if let Some(hit) = matched(2, fast_alpr_or_empty(fast.scan_full_frame(image))) {
            return Ok((hit, humans));
        }

        if !vehicles.is_empty() {
            tracing::info!(
                "[pipeline] Tier 3: Scanning {} vehicle crop(s) via RapidOCR",
                vehicles.len()
            );
            if let Some(hit) = matched(3, rapid.scan_crops(&vehicles, &self.config)?) {
                return Ok((hit, humans));
            }
        }

        tracing::info!("[pipeline] Tier 4: Running Full-Frame RapidOCR fallback");
        Ok((rapid.scan_full_frame(image)?, humans))
    }
}

/// A Fast-ALPR tier failure is logged and treated as a miss, so the cascade
/// continues and the response still carries `human_count`.
fn fast_alpr_or_empty(scan: Result<Vec<PlateResult>, ServiceError>) -> Vec<PlateResult> {
    scan.unwrap_or_else(|err| {
        tracing::error!("[pipeline] Fast-ALPR tier failed, falling back: {err}");
        Vec::new()
    })
}

/// Log and return a tier's results, or `None` when the tier found nothing.
fn matched(tier: u8, results: Vec<PlateResult>) -> Option<Vec<PlateResult>> {
    if results.is_empty() {
        return None;
    }
    let listing = results
        .iter()
        .map(|r| format!("'{}'", r.plate))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::info!(
        "[pipeline] Tier {tier} matched {} plate(s): [{listing}]",
        results.len()
    );
    Some(results)
}

/// Stamp one elapsed time (ms, 2 dp) on every entry and on the response.
fn build_response(
    results: Vec<PlateResult>,
    start: Instant,
    human_count: usize,
) -> RecognitionResponse {
    let elapsed = round_ms(start.elapsed().as_secs_f64() * 1000.0);
    let stamped = results
        .into_iter()
        .map(|r| PlateResult::new(r.plate, r.vehicle_box, elapsed))
        .collect();
    RecognitionResponse::new(stamped, human_count, elapsed)
}

/// Make an untrusted filename safe for a single log line: control characters
/// become `?` and the length is capped.
fn sanitize_for_log(raw: &str) -> String {
    raw.chars()
        .take(MAX_LOGGED_FILENAME_CHARS)
        .map(|c| if c.is_control() { '?' } else { c })
        .collect()
}
