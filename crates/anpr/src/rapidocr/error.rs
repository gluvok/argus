//! Error types for the RapidOCR engine.

use crate::imgops::ImgOpsError;
use crate::models::ModelError;

/// Failures produced during RapidOCR initialization or inference.
#[derive(Debug, thiserror::Error)]
pub enum RapidOcrError {
    #[error("verified model load failed: {0}")]
    Model(#[from] ModelError),
    #[error("ONNX Runtime inference failed: {0}")]
    Ort(#[from] ort::Error),
    #[error("image preprocessing failed: {0}")]
    ImgOps(#[from] ImgOpsError),
    #[error("invalid character dictionary: {0}")]
    InvalidDict(String),
    #[error("unexpected tensor shape: {0}")]
    InvalidShape(String),
    #[error("inference error: {0}")]
    Inference(String),
}
