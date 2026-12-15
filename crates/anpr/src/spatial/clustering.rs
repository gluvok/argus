//! 2D token line clustering and bounding box computation
//! (Python `app/services/ocr/spatial/clustering.py`).

use std::cmp::Ordering;

use super::types::{BBox, OcrToken};

const MIN_VERTICAL_OVERLAP_RATIO: f64 = 0.4;
const MAX_CENTROID_DY_PX: f64 = 8.0;
const MISSING_CY_FALLBACK: f64 = 9999.0;

fn cmp_opt_f64(a: Option<f64>, b: Option<f64>, fallback: f64) -> Ordering {
    let va = a.unwrap_or(fallback);
    let vb = b.unwrap_or(fallback);
    va.partial_cmp(&vb).unwrap_or(Ordering::Equal)
}

/// Check if two tokens share the same horizontal text line via box overlap or centroid.
#[must_use]
pub fn is_same_horizontal_line(t1: &OcrToken, t2: &OcrToken) -> bool {
    if let (Some(b1), Some(b2)) = (t1.bbox, t2.bbox) {
        let overlap = (i64::from(b1[3].min(b2[3])) - i64::from(b1[1].max(b2[1]))).max(0);
        let h1 = (i64::from(b1[3]) - i64::from(b1[1])).max(1);
        let h2 = (i64::from(b2[3]) - i64::from(b2[1])).max(1);
        return (overlap as f64 / h1.min(h2) as f64) >= MIN_VERTICAL_OVERLAP_RATIO;
    }
    if let (Some(cy1), Some(cy2)) = (t1.cy, t2.cy) {
        return (cy1 - cy2).abs() <= MAX_CENTROID_DY_PX;
    }
    false
}

/// Group tokens sharing similar vertical Y coordinates into horizontal lines.
#[must_use]
pub fn cluster_horizontal_lines(tokens: &[OcrToken]) -> Vec<Vec<OcrToken>> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let mut sorted_y = tokens.to_vec();
    sorted_y.sort_by(|a, b| cmp_opt_f64(a.cy, b.cy, MISSING_CY_FALLBACK));

    let mut lines: Vec<Vec<OcrToken>> = Vec::new();
    for tok in sorted_y {
        if let Some(line) = lines
            .iter_mut()
            .find(|line| is_same_horizontal_line(&line[0], &tok))
        {
            line.push(tok);
        } else {
            lines.push(vec![tok]);
        }
    }
    for line in &mut lines {
        line.sort_by(|a, b| cmp_opt_f64(a.cx, b.cx, 0.0));
    }
    lines
}

/// Compute the enclosing `[x1, y1, x2, y2]` bounding box across a set of tokens.
#[must_use]
pub fn compute_token_bounds(tokens: &[OcrToken]) -> Option<BBox> {
    let mut iter = tokens.iter().filter_map(|t| t.bbox);
    let mut acc = iter.next()?;
    for b in iter {
        acc[0] = acc[0].min(b[0]);
        acc[1] = acc[1].min(b[1]);
        acc[2] = acc[2].max(b[2]);
        acc[3] = acc[3].max(b[3]);
    }
    Some(acc)
}
