//! Construct 2-line spatial candidate pairings sorted by Euclidean centroid distance
//! (Python `app/services/ocr/spatial/pairing.py`).

use std::cmp::Ordering;

use super::types::{OcrToken, SpatialPair};

const MAX_PAIR_WINDOW: usize = 6;
const MAX_PAIR_DIST_PX: f64 = 150.0;
const MAX_PAIR_DX_PX: f64 = 90.0;
const REVERSE_PAIR_DY_THRESHOLD: f64 = 10.0;
const REVERSE_PAIR_DIST_OFFSET: f64 = 0.1;

/// Match Python `a or b or 0.0` where `0.0` is falsy.
fn cy_or_fallback(a: Option<f64>, b: Option<f64>) -> f64 {
    a.filter(|&v| v != 0.0)
        .or_else(|| b.filter(|&v| v != 0.0))
        .unwrap_or(0.0)
}

/// Construct 2-line spatial candidate pairings sorted by Euclidean centroid distance.
#[must_use]
pub fn build_spatial_pairs(clean_tokens: &[OcrToken]) -> Vec<SpatialPair> {
    let mut pairs = Vec::new();
    let n = clean_tokens.len();

    for (i, tok_a) in clean_tokens.iter().enumerate() {
        let end = (i + MAX_PAIR_WINDOW).min(n);
        for (offset, tok_b) in clean_tokens[(i + 1)..end].iter().enumerate() {
            let (dist, y_mean, top_tok, bot_tok) = match (tok_a.cx, tok_a.cy, tok_b.cx, tok_b.cy) {
                (Some(ax), Some(ay), Some(bx), Some(by)) => {
                    let d = (ax - bx).hypot(ay - by);
                    if d > MAX_PAIR_DIST_PX || (ax - bx).abs() > MAX_PAIR_DX_PX {
                        continue;
                    }
                    let (top, bot) = if ay <= by {
                        (tok_a, tok_b)
                    } else {
                        (tok_b, tok_a)
                    };
                    (d, (ay + by) / 2.0, top, bot)
                }
                _ => (
                    ((offset + 1) * 100) as f64,
                    cy_or_fallback(tok_a.cy, tok_b.cy),
                    tok_a,
                    tok_b,
                ),
            };

            pairs.push(SpatialPair {
                dist,
                text: format!("{}{}", top_tok.text, bot_tok.text),
                y_mean,
                tokens: vec![top_tok.clone(), bot_tok.clone()],
            });

            let dy = (tok_a.cy.unwrap_or(0.0) - tok_b.cy.unwrap_or(0.0)).abs();
            if dy < REVERSE_PAIR_DY_THRESHOLD {
                pairs.push(SpatialPair {
                    dist: dist + REVERSE_PAIR_DIST_OFFSET,
                    text: format!("{}{}", bot_tok.text, top_tok.text),
                    y_mean,
                    tokens: vec![bot_tok.clone(), top_tok.clone()],
                });
            }
        }
    }

    pairs.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
    pairs
}
