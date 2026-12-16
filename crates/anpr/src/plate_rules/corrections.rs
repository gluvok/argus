//! OCR visual misread corrections for 2-character state prefixes
//! (Python `corrections.py`). Order is the Python dict order and matters.

pub const STATE_PREFIX_CORRECTIONS: [(&str, &str); 39] = [
    ("W8", "WB"),
    ("RT", "RJ"),
    ("R3", "RJ"),
    ("D1", "DL"),
    ("D7", "DL"),
    ("H8", "HR"),
    ("0D", "OD"),
    ("0R", "OR"),
    ("00", "OD"),
    ("0L", "DL"),
    ("K1", "KL"),
    ("T1", "TN"),
    ("A1", "AP"),
    ("VB", "WB"),
    ("NB", "WB"),
    ("2B", "WB"),
    ("MB", "WB"),
    ("38", "JH"),
    ("28", "JH"),
    ("M4", "MH"),
    ("C6", "CG"),
    ("K4", "KA"),
    ("P8", "PB"),
    ("G1", "GJ"),
    ("T5", "TS"),
    ("7S", "TS"),
    ("7G", "TG"),
    ("TC", "TG"),
    ("OL", "DL"),
    ("QL", "DL"),
    ("1L", "DL"),
    ("RA", "KA"),
    ("NP", "MP"),
    ("M0", "MP"),
    ("PJ", "RJ"),
    ("0P", "UP"),
    ("OP", "UP"),
    ("7N", "TN"),
    ("1N", "TN"),
];

/// Corrected prefix for an exact 2-character misread, if any.
#[must_use]
pub fn prefix_correction(prefix: &str) -> Option<&'static str> {
    STATE_PREFIX_CORRECTIONS
        .iter()
        .find(|(from, _)| *from == prefix)
        .map(|(_, to)| *to)
}
