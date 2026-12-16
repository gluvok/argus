//! Shared crop scanning and result validation (`strategies/common.py`).

use std::collections::HashSet;

use crate::api_types::{PlateResult, ServiceError};
use crate::config::Config;
use crate::detector::DetectedVehicle;
use crate::spatial::ExtractedPlate;

use super::OcrStrategy;

/// Convert extractor output into `PlateResult`s, dropping entries without a
/// plate. `vehicle_box` is attached to every kept entry.
#[must_use]
pub fn validate_plate_results(
    raw: &[ExtractedPlate],
    vehicle_box: Option<[i32; 4]>,
) -> Vec<PlateResult> {
    raw.iter()
        .filter(|item| !item.plate.is_empty())
        .map(|item| PlateResult::new(item.plate.as_str(), vehicle_box, 0.0))
        .collect()
}

/// Scan vehicle crops in the given order, deduplicating plates across
/// vehicles (first seen wins) and stopping after the first vehicle that
/// yields a plate unless `config.enable_multi_vehicle_ocr` is set.
///
/// An engine error aborts the whole scan, like the Python exception does.
pub fn scan_crops_with_engine<S: OcrStrategy + ?Sized>(
    engine: &S,
    vehicles: &[DetectedVehicle],
    config: &Config,
) -> Result<Vec<PlateResult>, ServiceError> {
    let mut results: Vec<PlateResult> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for vehicle in vehicles {
        for result in engine.scan_vehicle(vehicle)? {
            if !result.plate.is_empty() && seen.insert(result.plate.clone()) {
                results.push(result);
            }
        }
        if !results.is_empty() && !config.enable_multi_vehicle_ocr {
            break;
        }
    }
    Ok(results)
}
