//! Character substitution helpers and OCR confusion maps (Python `char_maps.py`).

/// Letters OCR misreads for digits.
pub const CHAR_TO_DIGIT: [(char, char); 13] = [
    ('O', '0'),
    ('D', '0'),
    ('Q', '0'),
    ('I', '1'),
    ('L', '1'),
    ('H', '1'),
    ('Z', '2'),
    ('A', '4'),
    ('S', '5'),
    ('E', '6'),
    ('G', '6'),
    ('T', '7'),
    ('B', '8'),
];

/// Digits OCR misreads for letters.
pub const DIGIT_TO_CHAR: [(char, char); 9] = [
    ('0', 'O'),
    ('1', 'I'),
    ('2', 'Z'),
    ('3', 'J'),
    ('4', 'A'),
    ('5', 'S'),
    ('6', 'G'),
    ('7', 'T'),
    ('8', 'B'),
];

/// Whole-series fixes that win over the per-character map.
pub const SERIES_CORRECTIONS: [(&str, &str); 2] = [("G3", "GJ"), ("D3", "DJ")];

/// Drop everything but ASCII letters and digits, then uppercase the rest.
#[must_use]
pub fn alnum_upper(text: &str) -> String {
    text.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

/// Substitute each character found in `mapping`; others pass through.
#[must_use]
pub fn apply_char_map(text: &str, mapping: &[(char, char)]) -> String {
    text.chars()
        .map(|c| {
            mapping
                .iter()
                .find(|(from, _)| *from == c)
                .map_or(c, |(_, to)| *to)
        })
        .collect()
}

/// Replacement for a whole series string, if `SERIES_CORRECTIONS` has one.
#[must_use]
pub fn series_correction(series: &str) -> Option<&'static str> {
    SERIES_CORRECTIONS
        .iter()
        .find(|(from, _)| *from == series)
        .map(|(_, to)| *to)
}

/// Python-style `s[start:end]` for non-negative bounds: clamps to the length
/// and yields "" for a bad range or a split inside a multi-byte character.
pub(crate) fn slice(s: &str, start: usize, end: usize) -> &str {
    let end = end.min(s.len());
    let start = start.min(end);
    s.get(start..end).unwrap_or("")
}
