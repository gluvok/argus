//! Raw OCR text to plate: decal filter, candidate expansion, validation
//! (Python `resolver.py`).

use super::expander::normalize_candidate_strings;
use super::filters::is_decal_word;
use super::parser::parse_plate_info;

/// True if the text is neither a commercial decal nor a phone number.
#[must_use]
pub fn is_non_decal(candidate: &str) -> bool {
    !is_decal_word(candidate)
}

/// First candidate of the raw text that validates as an Indian plate.
#[must_use]
pub fn resolve_plate_from_text(raw_text: &str) -> Option<String> {
    if raw_text.is_empty() || !is_non_decal(raw_text) {
        return None;
    }
    normalize_candidate_strings(raw_text)
        .iter()
        .filter_map(|cand| parse_plate_info(cand))
        .map(|info| info.plate)
        .find(|plate| !plate.is_empty())
}
