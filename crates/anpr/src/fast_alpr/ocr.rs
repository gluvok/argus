//! Fast-ALPR CCT-XS-v2-global license plate OCR engine.

use image::RgbImage;
use ndarray::Array4;
use ort::{
    inputs,
    session::Session,
    value::{Tensor, TensorElementType, ValueType},
};

use crate::api_types::ServiceError;
use crate::imgops::resize_linear_rgb;
use crate::plate_rules::resolve_plate_from_text;

/// OCR model input width.
pub const OCR_WIDTH: u32 = 128;
/// OCR model input height.
pub const OCR_HEIGHT: u32 = 64;
/// Number of character slots predicted by CCT-XS-v2-global.
pub const OCR_SLOTS: usize = 10;
/// Number of alphabet classes (`0-9`, `A-Z`, `_`).
pub const OCR_CLASSES: usize = 37;
const OCR_ALPHABET: &[u8; OCR_CLASSES] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_";

/// Per-crop OCR output matching `fast_alpr.json` (`ocr` entry).
#[derive(Debug, Clone, PartialEq)]
pub struct OcrPrediction {
    pub text: String,
    pub char_confs: [f32; OCR_SLOTS],
    pub mean_conf: f32,
    pub resolved: Option<String>,
}

/// Assert at load time that the CCT OCR ONNX session expects `uint8` tensor input.
pub fn assert_ocr_input_uint8(session: &Session) -> Result<(), ServiceError> {
    let first = session
        .inputs()
        .first()
        .ok_or_else(|| ServiceError::new("Fast-ALPR OCR model has no inputs", 500))?;
    match first.dtype() {
        ValueType::Tensor {
            ty: TensorElementType::Uint8,
            ..
        } => Ok(()),
        _ => Err(ServiceError::new(
            "Fast-ALPR OCR model input dtype must be uint8",
            500,
        )),
    }
}

/// Build the `u8[1, 64, 128, 3]` NHWC input tensor from an `RgbImage` crop.
pub fn preprocess_ocr_crop(crop: &RgbImage) -> Result<Array4<u8>, ServiceError> {
    if crop.width() == 0 || crop.height() == 0 {
        return Err(ServiceError::new("Fast-ALPR OCR received empty crop", 500));
    }
    let resized = resize_linear_rgb(crop, OCR_WIDTH, OCR_HEIGHT)
        .map_err(|_| ServiceError::new("Fast-ALPR OCR resize failed", 500))?;
    let h = OCR_HEIGHT as usize;
    let w = OCR_WIDTH as usize;
    Array4::from_shape_vec((1, h, w, 3), resized.into_raw())
        .map_err(|_| ServiceError::new("Fast-ALPR OCR tensor shape failed", 500))
}

fn decode_plate_logits(
    plate: ndarray::ArrayViewD<'_, f32>,
) -> Result<Option<OcrPrediction>, ServiceError> {
    if plate.shape() != [1, OCR_SLOTS, OCR_CLASSES] {
        return Err(ServiceError::new(
            "Fast-ALPR OCR output shape mismatch",
            500,
        ));
    }
    let mut raw = String::with_capacity(OCR_SLOTS);
    let mut char_confs = [0.0_f32; OCR_SLOTS];
    for slot in 0..OCR_SLOTS {
        let mut best_idx = 0_usize;
        let mut best_prob = f32::NEG_INFINITY;
        for cls in 0..OCR_CLASSES {
            let p = plate[[0, slot, cls]];
            if p > best_prob {
                best_prob = p;
                best_idx = cls;
            }
        }
        raw.push(char::from(OCR_ALPHABET[best_idx]));
        char_confs[slot] = best_prob;
    }

    // `fast_plate_ocr` only right-strips the pad char; interior and leading `_` survive.
    let text = raw.trim_end_matches('_').to_string();
    if text.is_empty() {
        return Ok(None);
    }
    let mean_conf =
        (char_confs.iter().map(|&c| f64::from(c)).sum::<f64>() / OCR_SLOTS as f64) as f32;
    let resolved = resolve_plate_from_text(&text);
    Ok(Some(OcrPrediction {
        text,
        char_confs,
        mean_conf,
        resolved,
    }))
}

/// Run CCT-XS-v2-global OCR on a padded plate crop.
pub fn recognize_plate_crop(
    session: &mut Session,
    crop: &RgbImage,
) -> Result<Option<OcrPrediction>, ServiceError> {
    let tensor_arr = preprocess_ocr_crop(crop)?;
    let input = Tensor::from_array(tensor_arr)
        .map_err(|_| ServiceError::new("Fast-ALPR OCR tensor creation failed", 500))?;
    let outputs = session
        .run(inputs!["input" => input])
        .map_err(|_| ServiceError::new("Fast-ALPR OCR inference failed", 500))?;
    let plate = outputs
        .get("plate")
        .ok_or_else(|| ServiceError::new("Fast-ALPR OCR output missing", 500))?
        .try_extract_array::<f32>()
        .map_err(|_| ServiceError::new("Fast-ALPR OCR output extraction failed", 500))?;
    decode_plate_logits(plate)
}

#[cfg(test)]
mod tests {
    use ndarray::ArrayD;

    use super::*;

    /// Build `[1, 10, 37]` logits whose per-slot argmax is the given alphabet indices at `0.9`.
    fn logits(picks: [usize; OCR_SLOTS]) -> ArrayD<f32> {
        let mut a = ArrayD::<f32>::zeros(vec![1, OCR_SLOTS, OCR_CLASSES]);
        for (slot, &cls) in picks.iter().enumerate() {
            a[[0, slot, cls]] = 0.9;
        }
        a
    }

    const PAD: usize = 36; // '_'

    #[test]
    fn strips_only_trailing_pad_and_keeps_interior_pad() {
        // "AB_1" + 6 pad slots: interior '_' survives, trailing ones are removed.
        let l = logits([10, 11, PAD, 1, PAD, PAD, PAD, PAD, PAD, PAD]);
        let pred = decode_plate_logits(l.view())
            .expect("decode")
            .expect("some");
        assert_eq!(pred.text, "AB_1");
    }

    #[test]
    fn keeps_leading_pad() {
        let l = logits([PAD, 10, 11, PAD, PAD, PAD, PAD, PAD, PAD, PAD]);
        let pred = decode_plate_logits(l.view())
            .expect("decode")
            .expect("some");
        assert_eq!(pred.text, "_AB");
    }

    #[test]
    fn mean_conf_averages_all_ten_slots() {
        let l = logits([10, 11, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD]);
        let pred = decode_plate_logits(l.view())
            .expect("decode")
            .expect("some");
        assert!((pred.mean_conf - 0.9).abs() < 1e-6);
        assert!(pred.char_confs.iter().all(|&c| (c - 0.9).abs() < 1e-6));
    }

    #[test]
    fn all_pad_prediction_is_none() {
        let l = logits([PAD; OCR_SLOTS]);
        assert!(decode_plate_logits(l.view()).expect("decode").is_none());
    }

    #[test]
    fn wrong_output_shape_is_an_error() {
        let a = ArrayD::<f32>::zeros(vec![1, OCR_SLOTS, OCR_CLASSES - 1]);
        let err = decode_plate_logits(a.view()).expect_err("shape mismatch");
        assert_eq!(err.status_code, 500);
    }

    #[test]
    fn resolved_uses_plate_rules() {
        let idx = |c: char| {
            OCR_ALPHABET
                .iter()
                .position(|&b| b == c as u8)
                .expect("in alphabet")
        };
        let picks: Vec<usize> = "MH12AB1234".chars().map(idx).collect();
        let l = logits(picks.try_into().expect("ten slots"));
        let pred = decode_plate_logits(l.view())
            .expect("decode")
            .expect("some");
        assert_eq!(pred.text, "MH12AB1234");
        assert_eq!(pred.resolved.as_deref(), Some("MH12AB1234"));
    }
}
