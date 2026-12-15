//! Spatial pairing of RapidOCR tokens into plate candidates (Task A5),
//! matching Python `app/services/ocr/spatial/` and `app/services/ocr/extractor.py`.

pub mod candidates;
pub mod clustering;
pub mod geometry;
pub mod pairing;
pub mod suppression;
pub mod tokens;
pub mod types;

use std::cmp::Ordering;

use crate::plate_rules::{PlateInfo, parse_plate_info};

pub use candidates::{collect_candidates, collect_candidates_with};
pub use clustering::{cluster_horizontal_lines, compute_token_bounds, is_same_horizontal_line};
pub use geometry::{get_box_centroid, get_box_geometry};
pub use pairing::build_spatial_pairs;
pub use suppression::{box_iou, is_contained, suppress_overlapping_candidates};
pub use tokens::clean_and_filter_tokens;
pub use types::{BBox, BoxGeometry, ExtractedPlate, OcrToken, PlateCandidate, RawBox, SpatialPair};

fn cmp_candidate_desc(a: &PlateCandidate, b: &PlateCandidate) -> Ordering {
    let conf_a = candidates::round_dp(a.confidence, 2);
    let conf_b = candidates::round_dp(b.confidence, 2);
    conf_b
        .partial_cmp(&conf_a)
        .unwrap_or(Ordering::Equal)
        .then_with(|| b.info.plate.len().cmp(&a.info.plate.len()))
        .then_with(|| a.rank.cmp(&b.rank))
        .then_with(|| b.y_pos.partial_cmp(&a.y_pos).unwrap_or(Ordering::Equal))
}

/// Extract, rank, and suppress Indian license plates from raw RapidOCR tokens.
#[must_use]
pub fn extract_plates_from_tokens(raw_items: &[OcrToken]) -> Vec<ExtractedPlate> {
    extract_plates_from_tokens_with(raw_items, parse_plate_info)
}

/// Extract, rank, and suppress license plates using a custom plate parser callback.
#[must_use]
pub fn extract_plates_from_tokens_with<F>(
    raw_items: &[OcrToken],
    parse_fn: F,
) -> Vec<ExtractedPlate>
where
    F: FnMut(&str) -> Option<PlateInfo>,
{
    if raw_items.is_empty() {
        return Vec::new();
    }
    let (clean_tokens, raw_summary) = clean_and_filter_tokens(raw_items);
    let lines = cluster_horizontal_lines(&clean_tokens);
    let pairs = build_spatial_pairs(&clean_tokens);
    let mut candidates =
        collect_candidates_with(&clean_tokens, &lines, &pairs, &raw_summary, parse_fn);
    candidates.sort_by(cmp_candidate_desc);
    suppress_overlapping_candidates(&candidates)
        .into_iter()
        .map(|cand| cand.info)
        .collect()
}
