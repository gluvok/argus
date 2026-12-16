//! OCR strategies (Fast-ALPR and RapidOCR): port of `app/services/ocr/strategies/`.

mod common;
mod fast_alpr;
mod rapidocr;

use image::RgbImage;

use crate::api_types::{PlateResult, ServiceError};
use crate::config::Config;
use crate::detector::DetectedVehicle;

pub use common::{scan_crops_with_engine, validate_plate_results};
pub use fast_alpr::FastAlprStrategy;
pub use rapidocr::RapidOcrStrategy;

/// One OCR engine applied to vehicle crops and to the full frame.
pub trait OcrStrategy {
    /// Engine label used in logs.
    fn name(&self) -> &'static str;

    /// Scan a single vehicle crop; results carry the vehicle box.
    fn scan_vehicle(&self, vehicle: &DetectedVehicle) -> Result<Vec<PlateResult>, ServiceError>;

    /// Scan vehicle crops in the given (area-descending) order.
    fn scan_crops(
        &self,
        vehicles: &[DetectedVehicle],
        config: &Config,
    ) -> Result<Vec<PlateResult>, ServiceError> {
        scan_crops_with_engine(self, vehicles, config)
    }

    /// Scan the full frame; results carry no vehicle box.
    fn scan_full_frame(&self, image: &RgbImage) -> Result<Vec<PlateResult>, ServiceError>;
}
