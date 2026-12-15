//! Decal blacklists and HSRP national prefixes (Python `decals.py`).

pub const NON_PLATE_WORDS: [&str; 59] = [
    "GOOD",
    "GOODS",
    "LUCK",
    "CARRIER",
    "SPEED",
    "TATA",
    "ASHOK",
    "LEYLAND",
    "EICHER",
    "INDIAN",
    "NATIONAL",
    "PERMIT",
    "DIESEL",
    "STOP",
    "HORN",
    "PLEASE",
    "FAST",
    "SUPER",
    "INDIA",
    "IND",
    "ROAD",
    "LINES",
    "TRANSPORT",
    "MOTORS",
    "SUPREME",
    "CEMENT",
    "COACH",
    "AIR",
    "BRAKE",
    "ALL",
    "STATE",
    "40KM",
    "PUBLIC",
    "AUTO",
    "SAFETY",
    "FIRST",
    "FASTAG",
    "PASSING",
    "CAPACITY",
    "TARE",
    "GROSS",
    "OK",
    "WAIT",
    "SIDE",
    "JAI",
    "MATA",
    "SHREE",
    "CNG",
    "PETROL",
    "BHARATBENZ",
    "MAHINDRA",
    "VOLVO",
    "SCANIA",
    "POWER",
    "CABLE",
    "CABLES",
    "WIRE",
    "LOGISTICS",
    "ROADWAYS",
];

pub const COMMERCIAL_DECAL_SUBSTRINGS: [&str; 6] = [
    "CARRIER",
    "LEYLAND",
    "TRANSPORT",
    "NATIONALPERMIT",
    "FASTAG",
    "DIESEL",
];

pub const HSRP_PREFIXES: [&str; 4] = ["IND", "1ND", "IN0", "IIND"];

/// Text without its HSRP 'IND' badge prefix, or `None` when it has none (or
/// fewer than five characters follow the badge).
#[must_use]
pub fn strip_hsrp_prefix(text: &str) -> Option<&str> {
    let len = text.chars().count();
    HSRP_PREFIXES
        .iter()
        .find(|pfx| text.starts_with(**pfx) && len >= pfx.len() + 5)
        .map(|pfx| &text[pfx.len()..])
}
