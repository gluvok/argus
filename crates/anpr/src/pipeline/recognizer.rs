//! RapidOCR plate recognizer with one CLAHE retry (`recognizer.py`,
//! `spatial/enhancer.py::retry_contrast`).

use image::RgbImage;

use crate::api_types::ServiceError;
use crate::imgops::enhance_contrast;
use crate::rapidocr::{RapidOcrBackend, run_rapidocr_inference, run_rapidocr_inference_with};
use crate::spatial::{ExtractedPlate, extract_plates_from_tokens};

use super::traits::RapidOcrTrait;

/// One OCR + spatial extraction pass over a single image
/// (Python `extract_plates`).
pub trait PlateExtractor: Send + Sync {
    /// Extract validated plates from `image`.
    fn extract(&self, image: &RgbImage) -> Result<Vec<ExtractedPlate>, ServiceError>;
}

/// Extraction over an explicit RapidOCR backend. Backend failures are logged
/// by the engine layer and yield no tokens.
pub struct BackendExtractor<B>(pub B);

impl<B: RapidOcrBackend> PlateExtractor for BackendExtractor<B> {
    fn extract(&self, image: &RgbImage) -> Result<Vec<ExtractedPlate>, ServiceError> {
        Ok(extract_plates_from_tokens(&run_rapidocr_inference_with(
            image, &self.0,
        )))
    }
}

/// Extraction over the lazily loaded process-wide RapidOCR engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessRapidOcrExtractor;

impl PlateExtractor for ProcessRapidOcrExtractor {
    fn extract(&self, image: &RgbImage) -> Result<Vec<ExtractedPlate>, ServiceError> {
        Ok(extract_plates_from_tokens(&run_rapidocr_inference(image)))
    }
}

/// `PlateRecognizer`: extract plates, and when the first pass finds none,
/// retry exactly once on a CLAHE-enhanced copy of the image.
pub struct PlateRecognizer<E> {
    extractor: E,
}

impl<E: PlateExtractor> PlateRecognizer<E> {
    /// Wrap `extractor`.
    #[must_use]
    pub const fn new(extractor: E) -> Self {
        Self { extractor }
    }

    /// Contrast-enhanced second pass; `None` when enhancement or extraction
    /// fails or still finds no plate.
    fn retry_contrast(&self, image: &RgbImage) -> Option<Vec<ExtractedPlate>> {
        let enhanced = match enhance_contrast(image) {
            Ok(enhanced) => enhanced,
            Err(err) => {
                tracing::debug!("Contrast fallback skipped: {err}");
                return None;
            }
        };
        match self.extractor.extract(&enhanced) {
            Ok(plates) if plates.iter().any(|p| !p.plate.is_empty()) => Some(plates),
            Ok(_) => None,
            Err(err) => {
                tracing::debug!("Contrast fallback skipped: {err}");
                None
            }
        }
    }
}

impl<E: PlateExtractor> RapidOcrTrait for PlateRecognizer<E> {
    fn recognize(&self, image: &RgbImage) -> Result<Vec<ExtractedPlate>, ServiceError> {
        let first_pass = self.extractor.extract(image)?;
        if first_pass.iter().any(|p| !p.plate.is_empty()) {
            return Ok(first_pass);
        }
        Ok(self.retry_contrast(image).unwrap_or(first_pass))
    }
}
