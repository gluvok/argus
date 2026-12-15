//! Spatial Non-Maximum Suppression (NMS) for license plate candidates
//! (Python `app/services/ocr/spatial/suppression.py` and `detector/{box,geometry}.py`).

use super::types::{BBox, PlateCandidate};

const MAX_OVERLAP_IOU: f64 = 0.15;
const CONTAINMENT_THRESHOLD: f64 = 0.60;

fn intersection_area(a: BBox, b: BBox) -> i64 {
    let iw = i64::from(a[2].min(b[2])) - i64::from(a[0].max(b[0]));
    let ih = i64::from(a[3].min(b[3])) - i64::from(a[1].max(b[1]));
    if iw > 0 && ih > 0 { iw * ih } else { 0 }
}

fn non_neg_area(b: BBox) -> i64 {
    i64::from((b[2] - b[0]).max(0)) * i64::from((b[3] - b[1]).max(0))
}

/// Compute Intersection-over-Union (IoU) between two `[x1, y1, x2, y2]` boxes.
#[must_use]
pub fn box_iou(a: BBox, b: BBox) -> f64 {
    let inter = intersection_area(a, b);
    if inter == 0 {
        return 0.0;
    }
    let union = non_neg_area(a) + non_neg_area(b) - inter;
    inter as f64 / union.max(1) as f64
}

/// Check if `inner` box is predominantly contained within `outer` box.
#[must_use]
pub fn is_contained(inner: BBox, outer: BBox, threshold: f64) -> bool {
    let inter = intersection_area(outer, inner);
    if inter == 0 {
        return false;
    }
    let inner_area =
        (i64::from(inner[2]) - i64::from(inner[0])) * (i64::from(inner[3]) - i64::from(inner[1]));
    (inter as f64 / inner_area.max(1) as f64) >= threshold
}

fn is_candidate_overlapping(cand: &PlateCandidate, sel: &PlateCandidate) -> bool {
    if !cand.info.plate.is_empty() && cand.info.plate == sel.info.plate {
        return true;
    }
    match (cand.bbox, sel.bbox) {
        (Some(cb), Some(sb)) => {
            box_iou(cb, sb) > MAX_OVERLAP_IOU
                || is_contained(cb, sb, CONTAINMENT_THRESHOLD)
                || is_contained(sb, cb, CONTAINMENT_THRESHOLD)
        }
        _ => false,
    }
}

/// Select non-overlapping plate candidates using greedy Spatial NMS.
#[must_use]
pub fn suppress_overlapping_candidates(candidates: &[PlateCandidate]) -> Vec<PlateCandidate> {
    let mut selected: Vec<PlateCandidate> = Vec::new();
    for cand in candidates {
        if !selected
            .iter()
            .any(|sel| is_candidate_overlapping(cand, sel))
        {
            selected.push(cand.clone());
        }
    }
    selected
}
