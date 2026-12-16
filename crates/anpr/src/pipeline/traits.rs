//! Engine boundaries of the cascade. Production wires the real engines
//! (`production`), `tests/cascade.rs` wires mocks.

use image::RgbImage;

use crate::api_types::ServiceError;
use crate::detector::DetectionResult;
use crate::spatial::ExtractedPlate;

/// Stage 1: vehicle detection. Vehicles come back sorted by descending box
/// area, each with its RGB crop.
pub trait VehicleDetectorTrait: Send + Sync {
    /// Detect vehicles and count humans in `image`.
    fn detect(&self, image: &RgbImage) -> Result<DetectionResult, ServiceError>;
}

/// Fast-ALPR on one RGB image: valid Indian plates, best OCR confidence first.
pub trait FastAlprTrait: Send + Sync {
    /// Run plate detection and OCR on `image`.
    fn run(&self, image: &RgbImage) -> Result<Vec<String>, ServiceError>;
}

/// RapidOCR plate recognition on one RGB image (Python `PlateRecognizer.recognize`,
/// including the single CLAHE retry).
pub trait RapidOcrTrait: Send + Sync {
    /// Extract validated plates from `image`.
    fn recognize(&self, image: &RgbImage) -> Result<Vec<ExtractedPlate>, ServiceError>;
}
