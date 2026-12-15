//! Validate candidate plate strings against the Indian regex and resolve the
//! State/UT (Python `parser.py`).

use super::char_maps::{alnum_upper, slice};
use super::corrections::prefix_correction;
use super::decals::strip_hsrp_prefix;
use super::states::{indian_plate_regex, state_name};

/// A validated plate and its State/UT name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlateInfo {
    pub plate: String,
    pub state: String,
}

const UNKNOWN_STATE: &str = "Unknown State";

/// True if the candidate starts with an official State/UT code (any case).
#[must_use]
pub fn is_valid_state_prefix(candidate: &str) -> bool {
    let mut chars = candidate.chars();
    let (Some(a), Some(b)) = (chars.next(), chars.next()) else {
        return false;
    };
    let head: String = [a, b].iter().collect::<String>().to_uppercase();
    state_name(&head).is_some()
}

/// True if the whole candidate matches the Indian State Series syntax.
#[must_use]
pub fn is_valid_plate_format(candidate: &str) -> bool {
    indian_plate_regex().is_match(candidate)
}

/// Apply a known 2-character state-prefix misread fix when the result is valid.
fn corrected_prefix(cleaned: &str) -> Option<String> {
    let repl = prefix_correction(slice(cleaned, 0, 2))?;
    let fixed = format!("{repl}{}", slice(cleaned, 2, cleaned.len()));
    (is_valid_state_prefix(&fixed) && is_valid_plate_format(&fixed)).then_some(fixed)
}

/// Validate a candidate plate string and resolve its State/UT.
#[must_use]
pub fn parse_plate_info(raw_plate: &str) -> Option<PlateInfo> {
    let mut cleaned = alnum_upper(raw_plate);
    if cleaned.is_empty() {
        return None;
    }
    if let Some(stripped) = strip_hsrp_prefix(&cleaned) {
        cleaned = stripped.to_owned();
    }
    if let Some(fixed) = corrected_prefix(&cleaned) {
        cleaned = fixed;
    }
    if !is_valid_state_prefix(&cleaned) {
        return None;
    }
    let caps = indian_plate_regex().captures(&cleaned)?;
    let code = caps
        .get(1)
        .or_else(|| caps.get(4))
        .map_or("", |m| m.as_str());
    let state = state_name(&code.to_uppercase()).unwrap_or(UNKNOWN_STATE);
    Some(PlateInfo {
        plate: cleaned,
        state: state.to_owned(),
    })
}
