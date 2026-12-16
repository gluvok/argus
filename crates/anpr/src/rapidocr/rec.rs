//! CRNN text recognition (`PP-OCRv6_rec_small.onnx`).

use image::RgbImage;
use ndarray::{Array4, Ix3};
use ort::{inputs, session::Session, value::Tensor};
use parking_lot::Mutex;

use super::chars::ctc_greedy_decode;
use super::config::RecConfig;
use super::error::RapidOcrError;
use super::preprocess::{checked_dims, resize_norm_into, sort_indices_by_aspect};

const REC_INPUT_NAME: &str = "x";
const REC_OUTPUT_NAME: &str = "fetch_name_0";

/// Batch tensor width, `InvalidShape` when the batch tensor would exceed
/// [`MAX_STAGE_PIXELS`](super::preprocess::MAX_STAGE_PIXELS).
fn batch_target_width(
    crops: &[RgbImage],
    chunk: &[usize],
    cfg: &RecConfig,
) -> Result<u32, RapidOcrError> {
    let max_wh = chunk
        .iter()
        .map(|&i| f64::from(crops[i].width()) / f64::from(crops[i].height()))
        .fold(
            f64::from(cfg.img_width) / f64::from(cfg.img_height),
            f64::max,
        );
    let width = (f64::from(cfg.img_height) * max_wh) as u64;
    let batch = chunk.len() as u64;
    Ok(checked_dims("rec batch", width, cfg.img_height.into(), batch)?.0)
}

/// Recognize cropped text regions in aspect-sorted batches using CTC greedy decoding.
pub fn recognize_crops(
    session: &Mutex<Session>,
    crops: &[RgbImage],
    chars: &[String],
    cfg: &RecConfig,
) -> Result<Vec<(String, f64)>, RapidOcrError> {
    if crops.is_empty() {
        return Ok(Vec::new());
    }
    let indices = sort_indices_by_aspect(crops);
    let mut results = vec![(String::new(), 0.0_f64); crops.len()];
    let batch_size = cfg.batch_num.max(1);
    for chunk in indices.chunks(batch_size) {
        let batch_w = batch_target_width(crops, chunk, cfg)?;
        let mut tensor =
            Array4::<f32>::zeros((chunk.len(), 3, cfg.img_height as usize, batch_w as usize));
        for (b, &idx) in chunk.iter().enumerate() {
            resize_norm_into(&crops[idx], cfg.img_height, batch_w, &mut tensor, b)?;
        }
        let input = Tensor::from_array(tensor)?;
        let decoded = {
            let mut guard = session.lock();
            let outputs = guard.run(inputs![REC_INPUT_NAME => input])?;
            let view = outputs[REC_OUTPUT_NAME]
                .try_extract_array::<f32>()?
                .into_dimensionality::<Ix3>()
                .map_err(|e| RapidOcrError::InvalidShape(format!("rec output: {e}")))?;
            let shape = view.shape();
            if shape[0] != chunk.len() || shape[2] != chars.len() {
                return Err(RapidOcrError::InvalidShape(format!("rec output {shape:?}")));
            }
            ctc_greedy_decode(view, chars)
        };
        for (&idx, res) in chunk.iter().zip(decoded) {
            results[idx] = res;
        }
    }
    Ok(results)
}
