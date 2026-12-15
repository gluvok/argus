//! Token filtering, cleaning, and text normalization
//! (Python `app/services/ocr/spatial/tokens.py`).

use std::collections::HashSet;

use crate::plate_rules::{alnum_upper, is_decal_word};

use super::types::OcrToken;

const MIN_TOKEN_SCORE: f64 = 0.20;

/// Filter low-confidence tokens and decals, returning clean tokens and summary.
#[must_use]
pub fn clean_and_filter_tokens(raw_items: &[OcrToken]) -> (Vec<OcrToken>, String) {
    let mut clean_tokens = Vec::new();
    let mut raw_text_parts = Vec::new();
    let mut seen = HashSet::new();

    for tok in raw_items {
        if tok.text.is_empty() || tok.score < MIN_TOKEN_SCORE {
            continue;
        }
        raw_text_parts.push(tok.text.trim());
        let chunks = std::iter::once(tok.text.as_str()).chain(tok.text.split_whitespace());
        for chunk in chunks {
            let cleaned = alnum_upper(chunk);
            if cleaned.len() >= 2 && !is_decal_word(&cleaned) && seen.insert(cleaned.clone()) {
                clean_tokens.push(OcrToken {
                    text: cleaned,
                    score: tok.score,
                    cx: tok.cx,
                    cy: tok.cy,
                    bbox: tok.bbox,
                });
            }
        }
    }

    (clean_tokens, raw_text_parts.join(" "))
}
