//! Indian state/UT codes and the official vehicle registration regex
//! (Python `states.py`).

use std::sync::LazyLock;

use regex::Regex;

/// Code to state name, in the Python dict's insertion order.
pub const STATE_CODES: [(&str, &str); 41] = [
    ("AN", "Andaman and Nicobar Islands"),
    ("AP", "Andhra Pradesh"),
    ("AR", "Arunachal Pradesh"),
    ("AS", "Assam"),
    ("BR", "Bihar"),
    ("CG", "Chhattisgarh"),
    ("CH", "Chandigarh"),
    ("DD", "Daman and Diu"),
    ("DL", "Delhi"),
    ("DN", "Dadra and Nagar Haveli"),
    ("GA", "Goa"),
    ("GJ", "Gujarat"),
    ("HP", "Himachal Pradesh"),
    ("HR", "Haryana"),
    ("JH", "Jharkhand"),
    ("JK", "Jammu and Kashmir"),
    ("KA", "Karnataka"),
    ("KL", "Kerala"),
    ("LA", "Ladakh"),
    ("LD", "Lakshadweep"),
    ("MH", "Maharashtra"),
    ("ML", "Meghalaya"),
    ("MN", "Manipur"),
    ("MP", "Madhya Pradesh"),
    ("MZ", "Mizoram"),
    ("NL", "Nagaland"),
    ("OD", "Odisha"),
    ("OR", "Odisha"),
    ("PB", "Punjab"),
    ("PY", "Puducherry"),
    ("RJ", "Rajasthan"),
    ("SK", "Sikkim"),
    ("TN", "Tamil Nadu"),
    ("TR", "Tripura"),
    ("TS", "Telangana"),
    ("TG", "Telangana"),
    ("UK", "Uttarakhand"),
    ("UA", "Uttarakhand"),
    ("UP", "Uttar Pradesh"),
    ("WB", "West Bengal"),
    ("BP", "Police / Government Series"),
];

/// State name for an exact (case-sensitive) code.
#[must_use]
pub fn state_name(code: &str) -> Option<&'static str> {
    STATE_CODES
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, name)| *name)
}

/// Separator between plate parts: Python `\s` (which also covers the
/// ASCII separators U+001C..U+001F that Rust's `\s` omits), `.` or `-`.
const SEP: &str = r"[\s\x1c-\x1f.-]?";

fn plate_pattern() -> String {
    let prefixes = STATE_CODES
        .iter()
        .map(|(c, _)| *c)
        .collect::<Vec<_>>()
        .join("|");
    let district_full = r"(?:0[1-9]|[1-9]\d|[1-9])";
    let district_old = r"(?:0[1-9]|[1-9]\d)";
    let series = r"([A-HJ-NP-Za-hj-np-z]{1,3})";
    format!(
        r"(?i)\A(?:({prefixes}){SEP}{district_full}{SEP}{series}{SEP}(\d{{4}})|({prefixes}){SEP}{district_old}{SEP}(\d{{4}}))\z"
    )
}

static INDIAN_PLATE_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    // The pattern is assembled from constants, so it always compiles.
    Regex::new(&plate_pattern()).expect("constant plate regex compiles")
});

/// Full-string plate matcher. Group 1 or 4 is the state code.
#[must_use]
pub fn indian_plate_regex() -> &'static Regex {
    &INDIAN_PLATE_REGEX
}
