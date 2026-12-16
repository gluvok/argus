//! Four-tier recognition cascade (Task A9): port of
//! `app/services/pipeline/orchestrator.py`, `app/services/ocr/recognizer.py`
//! and `app/services/ocr/strategies/`.
//!
//! Tier order, each stage returning early on a hit:
//! 1. Fast-ALPR on vehicle crops,
//! 2. Fast-ALPR on the full frame,
//! 3. RapidOCR (+ one CLAHE retry) on vehicle crops,
//! 4. RapidOCR (+ one CLAHE retry) on the full frame.

pub mod orchestrator;
pub mod production;
pub mod recognizer;
pub mod strategies;
pub mod traits;

pub use orchestrator::{DEFAULT_FILENAME, Pipeline};
pub use production::{ProcessFastAlpr, SharedVehicleDetector};
pub use recognizer::{BackendExtractor, PlateExtractor, PlateRecognizer, ProcessRapidOcrExtractor};
pub use strategies::{
    FastAlprStrategy, OcrStrategy, RapidOcrStrategy, scan_crops_with_engine, validate_plate_results,
};
pub use traits::{FastAlprTrait, RapidOcrTrait, VehicleDetectorTrait};
