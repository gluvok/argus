//! RapidOCR strategy with error containment (`strategies/rapidocr.py`).

use image::RgbImage;

use crate::api_types::{PlateResult, ServiceError};
use crate::detector::DetectedVehicle;

use super::{OcrStrategy, validate_plate_results};
use crate::pipeline::traits::RapidOcrTrait;

/// RapidOCR over vehicle crops and the full frame. Engine errors are logged
/// and yield an empty result, so they never abort the cascade.
pub struct RapidOcrStrategy<'a> {
    engine: &'a dyn RapidOcrTrait,
}

impl<'a> RapidOcrStrategy<'a> {
    /// Wrap `engine`.
    #[must_use]
    pub fn new(engine: &'a dyn RapidOcrTrait) -> Self {
        Self { engine }
    }
}

impl OcrStrategy for RapidOcrStrategy<'_> {
    fn name(&self) -> &'static str {
        "RapidOCR"
    }

    fn scan_vehicle(&self, vehicle: &DetectedVehicle) -> Result<Vec<PlateResult>, ServiceError> {
        if vehicle.crop.width() == 0 || vehicle.crop.height() == 0 {
            return Ok(Vec::new());
        }
        match self.engine.recognize(&vehicle.crop) {
            Ok(raw) => Ok(validate_plate_results(&raw, Some(vehicle.bbox.as_array()))),
            Err(err) => {
                tracing::error!("RapidOCR crop scan failed: {err}");
                Ok(Vec::new())
            }
        }
    }

    fn scan_full_frame(&self, image: &RgbImage) -> Result<Vec<PlateResult>, ServiceError> {
        tracing::info!("Running full-frame RapidOCR fallback");
        match self.engine.recognize(image) {
            Ok(raw) => Ok(validate_plate_results(&raw, None)),
            Err(err) => {
                tracing::error!("Full-frame OCR failed: {err}");
                Ok(Vec::new())
            }
        }
    }
}
