//! PP-OCRv6 character dictionary verification and CTC greedy decoding.

use ndarray::{ArrayView3, s};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::error::RapidOcrError;

/// Expected number of entries in `rec_chars.json`.
pub const EXPECTED_CHAR_COUNT: usize = 18_710;

/// Expected SHA-256 of `"\n".join(chars)` matching `models.json`.
pub const EXPECTED_CHAR_SHA256: &str =
    "f179d406aa6862abef950c1881ecc70b67a09728578ae0f8a37cdab1bf0b4634";

/// The PP-OCRv6 recognition dictionary the production decoder indexes into,
/// recorded from the Python service (`models.json` holds its count and sha256).
const EMBEDDED_REC_CHARS: &str = include_str!("rec_chars.json");

#[derive(Deserialize)]
struct RecCharsDoc {
    chars: Vec<String>,
    count: usize,
    sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Parse and verify the embedded RapidOCR recognition character table.
pub fn load_verified_chars() -> Result<Vec<String>, RapidOcrError> {
    let doc: RecCharsDoc = serde_json::from_str(EMBEDDED_REC_CHARS)
        .map_err(|e| RapidOcrError::InvalidDict(format!("parse error: {e}")))?;
    if doc.chars.len() != EXPECTED_CHAR_COUNT || doc.count != EXPECTED_CHAR_COUNT {
        return Err(RapidOcrError::InvalidDict(format!(
            "char count {} != {EXPECTED_CHAR_COUNT}",
            doc.chars.len()
        )));
    }
    let digest = sha256_hex(doc.chars.join("\n").as_bytes());
    if digest != EXPECTED_CHAR_SHA256 || doc.sha256 != EXPECTED_CHAR_SHA256 {
        return Err(RapidOcrError::InvalidDict(
            "char dictionary sha256 mismatch".to_owned(),
        ));
    }
    Ok(doc.chars)
}

/// `round(x, 5)` / `np.round(x, 5)` (round half to even at 5 decimals).
fn round_5dp(val: f64) -> f64 {
    (val * 100_000.0).round_ties_even() / 100_000.0
}

fn decode_row(row: ndarray::ArrayView2<'_, f32>, chars: &[String]) -> (String, f64) {
    let mut text = String::new();
    let mut conf_sum = 0.0_f64;
    let mut conf_count = 0usize;
    let mut prev_idx: Option<usize> = None;

    for t in 0..row.nrows() {
        let step = row.slice(s![t, ..]);
        let (best_idx, best_prob) =
            step.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |best, (i, &p)| {
                    if p > best.1 { (i, p) } else { best }
                });
        if best_idx != 0 && prev_idx != Some(best_idx) {
            if let Some(ch) = chars.get(best_idx) {
                text.push_str(ch);
            }
            conf_sum += round_5dp(f64::from(best_prob));
            conf_count += 1;
        }
        prev_idx = Some(best_idx);
    }

    let score = if conf_count == 0 {
        0.0
    } else {
        round_5dp(conf_sum / conf_count as f64)
    };
    (text, score)
}

/// Perform CTC greedy decoding on `(batch, timesteps, num_classes)` probabilities.
#[must_use]
pub fn ctc_greedy_decode(preds: ArrayView3<'_, f32>, chars: &[String]) -> Vec<(String, f64)> {
    (0..preds.shape()[0])
        .map(|b| decode_row(preds.slice(s![b, .., ..]), chars))
        .collect()
}
