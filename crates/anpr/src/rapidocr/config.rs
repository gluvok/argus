//! RapidOCR 3.10.0 parameters matching `crates/anpr/tests/golden/models.json`.

/// Resize bound mode for DBNet detection preprocessing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitType {
    Min,
    Max,
}

/// Global preprocessing and filtering thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlobalConfig {
    pub max_side_len: u32,
    pub min_side_len: u32,
    pub min_height: u32,
    pub width_height_ratio: f64,
    pub text_score: f64,
    pub use_cls: bool,
    pub use_preprocess_img: bool,
    pub use_vertical_padding: bool,
}

impl Default for GlobalConfig {
    fn default() -> Self {
        Self {
            max_side_len: 2000,
            min_side_len: 30,
            min_height: 30,
            width_height_ratio: 8.0,
            text_score: 0.5,
            use_cls: true,
            use_preprocess_img: true,
            use_vertical_padding: true,
        }
    }
}

/// DBNet text detector parameters (`PP-OCRv6_det_small.onnx`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetConfig {
    pub limit_side_len: u32,
    pub limit_type: LimitType,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub thresh: f32,
    pub box_thresh: f64,
    pub max_candidates: usize,
    pub unclip_ratio: f64,
    pub use_dilation: bool,
    pub min_size: f64,
}

impl Default for DetConfig {
    fn default() -> Self {
        Self {
            limit_side_len: 736,
            limit_type: LimitType::Min,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            thresh: 0.3,
            box_thresh: 0.5,
            max_candidates: 1000,
            unclip_ratio: 1.6,
            use_dilation: true,
            min_size: 3.0,
        }
    }
}

/// Orientation classifier parameters (`ch_ppocr_mobile_v2.0_cls_mobile.onnx`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClsConfig {
    pub batch_num: usize,
    pub img_height: u32,
    pub img_width: u32,
    pub thresh: f64,
}

impl Default for ClsConfig {
    fn default() -> Self {
        Self {
            batch_num: 6,
            img_height: 48,
            img_width: 192,
            thresh: 0.9,
        }
    }
}

/// CRNN text recognizer parameters (`PP-OCRv6_rec_small.onnx`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecConfig {
    pub batch_num: usize,
    pub img_height: u32,
    pub img_width: u32,
}

impl Default for RecConfig {
    fn default() -> Self {
        Self {
            batch_num: 6,
            img_height: 48,
            img_width: 320,
        }
    }
}

/// Combined RapidOCR 3.10.0 pipeline configuration.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RapidOcrConfig {
    pub global: GlobalConfig,
    pub det: DetConfig,
    pub cls: ClsConfig,
    pub rec: RecConfig,
}
