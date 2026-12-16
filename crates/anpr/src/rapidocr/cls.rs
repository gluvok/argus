//! Text orientation classifier (`ch_ppocr_mobile_v2.0_cls_mobile.onnx`).

use image::{RgbImage, imageops};
use ndarray::{Array4, Ix2};
use ort::{inputs, session::Session, value::Tensor};
use parking_lot::Mutex;

use super::config::ClsConfig;
use super::error::RapidOcrError;
use super::preprocess::{resize_norm_into, sort_indices_by_aspect};

const CLS_INPUT_NAME: &str = "x";
const CLS_OUTPUT_NAME: &str = "save_infer_model/scale_0.tmp_1";
/// `label_list = ["0", "180"]`.
const CLS_LABELS: usize = 2;

/// Classify crop orientations in batches and rotate crops predicted as 180 deg.
pub fn classify_and_rotate(
    session: &Mutex<Session>,
    crops: &mut [RgbImage],
    cfg: &ClsConfig,
) -> Result<(), RapidOcrError> {
    if crops.is_empty() {
        return Ok(());
    }
    let indices = sort_indices_by_aspect(crops);
    let batch_size = cfg.batch_num.max(1);
    for chunk in indices.chunks(batch_size) {
        let mut tensor = Array4::<f32>::zeros((
            chunk.len(),
            3,
            cfg.img_height as usize,
            cfg.img_width as usize,
        ));
        for (b, &idx) in chunk.iter().enumerate() {
            resize_norm_into(&crops[idx], cfg.img_height, cfg.img_width, &mut tensor, b)?;
        }
        let input = Tensor::from_array(tensor)?;
        let probs: Vec<[f32; 2]> = {
            let mut guard = session.lock();
            let outputs = guard.run(inputs![CLS_INPUT_NAME => input])?;
            let view = outputs[CLS_OUTPUT_NAME]
                .try_extract_array::<f32>()?
                .into_dimensionality::<Ix2>()
                .map_err(|e| RapidOcrError::InvalidShape(format!("cls output: {e}")))?;
            if view.dim() != (chunk.len(), CLS_LABELS) {
                return Err(RapidOcrError::InvalidShape(format!(
                    "cls output {:?}",
                    view.shape()
                )));
            }
            (0..chunk.len())
                .map(|b| [view[[b, 0]], view[[b, 1]]])
                .collect()
        };
        // argmax picks label "0" on ties; rotate only for a confident "180".
        for (&idx, [p0, p1]) in chunk.iter().zip(probs) {
            if p1 > p0 && f64::from(p1) > cfg.thresh {
                crops[idx] = imageops::rotate180(&crops[idx]);
            }
        }
    }
    Ok(())
}
