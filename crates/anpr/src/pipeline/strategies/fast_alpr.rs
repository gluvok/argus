//! Fast-ALPR strategy (`strategies/fast_alpr.py`).

use image::RgbImage;

use crate::api_types::{PlateResult, ServiceError};
use crate::detector::DetectedVehicle;

use super::OcrStrategy;
use crate::pipeline::traits::FastAlprTrait;

/// Fast-ALPR over vehicle crops and the full frame.
pub struct FastAlprStrategy<'a> {
    engine: &'a dyn FastAlprTrait,
}

impl<'a> FastAlprStrategy<'a> {
    /// Wrap `engine`.
    #[must_use]
    pub fn new(engine: &'a dyn FastAlprTrait) -> Self {
        Self { engine }
    }
}

fn to_results(plates: Vec<String>, vehicle_box: Option<[i32; 4]>) -> Vec<PlateResult> {
    plates
        .into_iter()
        .map(|plate| PlateResult::new(plate, vehicle_box, 0.0))
        .collect()
}

impl OcrStrategy for FastAlprStrategy<'_> {
    fn name(&self) -> &'static str {
        "Fast-ALPR"
    }

    fn scan_vehicle(&self, vehicle: &DetectedVehicle) -> Result<Vec<PlateResult>, ServiceError> {
        if vehicle.crop.width() == 0 || vehicle.crop.height() == 0 {
            return Ok(Vec::new());
        }
        let plates = self.engine.run(&vehicle.crop)?;
        Ok(to_results(plates, Some(vehicle.bbox.as_array())))
    }

    fn scan_full_frame(&self, image: &RgbImage) -> Result<Vec<PlateResult>, ServiceError> {
        Ok(to_results(self.engine.run(image)?, None))
    }
}
