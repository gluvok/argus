//! Commercial vehicle decal and driver contact phone filtering (Python `filters.py`).

use std::sync::LazyLock;

use regex::Regex;

use super::decals::{COMMERCIAL_DECAL_SUBSTRINGS, NON_PLATE_WORDS};

/// Python `re.match(r"^(?:MOB|...)?([6-9]\d{9})$", text)`: `$` also matches
/// before one trailing newline, `\d` is Unicode-aware.
static CONTACT_PREFIX_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\A(?:MOB|MOBILE|PH|PHONE|TEL|CALL|CONTACT)?[6-9]\d{9}\n?\z")
        .expect("constant phone regex compiles")
});

/// True when the text is a 10-digit Indian mobile number, optionally prefixed.
#[must_use]
pub fn is_phone_number(text: &str) -> bool {
    CONTACT_PREFIX_PATTERN.is_match(text)
}

/// True when the text is a painted decal, badge or phone number.
#[must_use]
pub fn is_decal_word(word: &str) -> bool {
    NON_PLATE_WORDS.contains(&word)
        || is_phone_number(word)
        || COMMERCIAL_DECAL_SUBSTRINGS.iter().any(|w| word.contains(w))
}
