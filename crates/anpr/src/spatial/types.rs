//! Core data types for spatial OCR token analysis and candidate extraction.

use serde::{Deserialize, Serialize};

/// Axis-aligned bounding box `[x1, y1, x2, y2]` in image pixels.
pub type BBox = [i32; 4];

/// Normalized OCR text token with optional centroid and bounding box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrToken {
    pub text: String,
    pub score: f64,
    pub cx: Option<f64>,
    pub cy: Option<f64>,
    #[serde(rename = "box")]
    pub bbox: Option<BBox>,
}

/// Validated license plate candidate output matching Python `extract_plates`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedPlate {
    pub plate: String,
    pub state: String,
    #[serde(rename = "box")]
    pub bbox: Option<BBox>,
    pub confidence: f64,
    pub raw_text: String,
}

/// Internal candidate before sorting and spatial NMS suppression.
#[derive(Debug, Clone, PartialEq)]
pub struct PlateCandidate {
    pub y_pos: f64,
    pub rank: usize,
    pub info: ExtractedPlate,
    pub confidence: f64,
    pub bbox: Option<BBox>,
}

/// Two-token spatial pairing sorted by Euclidean centroid distance.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialPair {
    pub dist: f64,
    pub text: String,
    pub y_mean: f64,
    pub tokens: Vec<OcrToken>,
}

/// Extracted centroid `(cx, cy)` and integer bounding box `[x1, y1, x2, y2]`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BoxGeometry {
    pub cx: Option<f64>,
    pub cy: Option<f64>,
    pub bbox: Option<BBox>,
}

/// Raw OCR box representation: either `[x1, y1, x2, y2]` or polygon `[[x, y], ...]`.
#[derive(Debug, Clone, Copy)]
pub enum RawBox<'a> {
    Rect(&'a [f64]),
    Poly(&'a [[f64; 2]]),
}
