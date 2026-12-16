//! Candidate plate collection, pairing evaluation, and ranking
//! (Python `app/services/ocr/spatial/candidates.py`).

use std::collections::HashSet;

use crate::plate_rules::{PlateInfo, normalize_candidate_strings, parse_plate_info};

use super::clustering::compute_token_bounds;
use super::types::{ExtractedPlate, OcrToken, PlateCandidate, SpatialPair};

/// Round a finite float using Python-compatible exact-binary64 decimal rounding.
pub(crate) fn round_dp(value: f64, decimals: usize) -> f64 {
    if !value.is_finite() {
        return value;
    }
    let parsed: f64 = format!("{value:.decimals$}").parse().unwrap_or(value);
    if parsed == 0.0 { 0.0 } else { parsed }
}

fn eval_text<F>(
    text: &str,
    toks: &[OcrToken],
    y_pos: f64,
    raw_summary: &str,
    parse_fn: &mut F,
    seen: &mut HashSet<String>,
    candidates: &mut Vec<PlateCandidate>,
) where
    F: FnMut(&str) -> Option<PlateInfo>,
{
    let conf = if toks.is_empty() {
        0.0
    } else {
        let sum: f64 = toks.iter().map(|t| t.score).sum();
        round_dp(sum / toks.len() as f64, 4)
    };
    let bbox = compute_token_bounds(toks);

    for (rank, cand) in normalize_candidate_strings(text).into_iter().enumerate() {
        let Some(parsed) = parse_fn(&cand) else {
            continue;
        };
        if !seen.insert(parsed.plate.clone()) {
            continue;
        }
        let info = ExtractedPlate {
            plate: parsed.plate,
            state: parsed.state,
            bbox,
            confidence: conf,
            raw_text: raw_summary.to_owned(),
        };
        candidates.push(PlateCandidate {
            y_pos,
            rank,
            info,
            confidence: conf,
            bbox,
        });
    }
}

/// Evaluate single tokens, horizontal line merges, stacked lines, and spatial pairs
/// using the default `parse_plate_info` validator.
#[must_use]
pub fn collect_candidates(
    clean_tokens: &[OcrToken],
    lines: &[Vec<OcrToken>],
    pairs: &[SpatialPair],
    raw_summary: &str,
) -> Vec<PlateCandidate> {
    collect_candidates_with(clean_tokens, lines, pairs, raw_summary, parse_plate_info)
}

/// Evaluate single tokens, horizontal line merges, stacked lines, and spatial pairs
/// with a custom plate parser callback.
#[must_use]
pub fn collect_candidates_with<F>(
    clean_tokens: &[OcrToken],
    lines: &[Vec<OcrToken>],
    pairs: &[SpatialPair],
    raw_summary: &str,
    mut parse_fn: F,
) -> Vec<PlateCandidate>
where
    F: FnMut(&str) -> Option<PlateInfo>,
{
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();

    for tok in clean_tokens {
        eval_text(
            &tok.text,
            std::slice::from_ref(tok),
            tok.cy.unwrap_or(0.0),
            raw_summary,
            &mut parse_fn,
            &mut seen,
            &mut candidates,
        );
    }

    for line in lines {
        if line.len() > 1 {
            let joined: String = line.iter().map(|t| t.text.as_str()).collect();
            let y = line.first().and_then(|t| t.cy).unwrap_or(0.0);
            eval_text(
                &joined,
                line,
                y,
                raw_summary,
                &mut parse_fn,
                &mut seen,
                &mut candidates,
            );
        }
    }

    for pair in lines.windows(2) {
        let mut combined_toks = Vec::with_capacity(pair[0].len() + pair[1].len());
        combined_toks.extend_from_slice(&pair[0]);
        combined_toks.extend_from_slice(&pair[1]);
        let joined: String = combined_toks.iter().map(|t| t.text.as_str()).collect();
        let y = pair[0].first().and_then(|t| t.cy).unwrap_or(0.0);
        eval_text(
            &joined,
            &combined_toks,
            y,
            raw_summary,
            &mut parse_fn,
            &mut seen,
            &mut candidates,
        );
    }

    for pair in pairs {
        eval_text(
            &pair.text,
            &pair.tokens,
            pair.y_mean,
            raw_summary,
            &mut parse_fn,
            &mut seen,
            &mut candidates,
        );
    }

    candidates
}
