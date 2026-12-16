//! Adapters from the real engines to the cascade traits.

use image::RgbImage;

use crate::api_types::ServiceError;
use crate::detector::{DetectionResult, VehicleDetector};
use crate::fast_alpr::run_fast_alpr;

use super::traits::{FastAlprTrait, VehicleDetectorTrait};

const DETECTION_FAILED_MESSAGE: &str = "An internal server error occurred.";
const DETECTION_FAILED_STATUS: u16 = 500;

impl VehicleDetectorTrait for VehicleDetector {
    fn detect(&self, image: &RgbImage) -> Result<DetectionResult, ServiceError> {
        Self::detect(self, image).map_err(|err| {
            tracing::error!("[pipeline] Vehicle detection failed: {err}");
            ServiceError::new(DETECTION_FAILED_MESSAGE, DETECTION_FAILED_STATUS)
        })
    }
}

/// Process-wide shared YOLO26n detector (`VehicleDetector::shared`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SharedVehicleDetector;

impl VehicleDetectorTrait for SharedVehicleDetector {
    fn detect(&self, image: &RgbImage) -> Result<DetectionResult, ServiceError> {
        VehicleDetectorTrait::detect(VehicleDetector::shared(), image)
    }
}

/// Process-wide Fast-ALPR engine, loaded on first use.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessFastAlpr;

impl FastAlprTrait for ProcessFastAlpr {
    fn run(&self, image: &RgbImage) -> Result<Vec<String>, ServiceError> {
        run_fast_alpr(image)
    }
}
