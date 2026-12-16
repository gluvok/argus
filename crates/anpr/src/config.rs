//! ANPR configuration flags (Task A9): port of `app/core/config.py`.

/// Environment variable that enables scanning every detected vehicle crop.
pub const ENV_ENABLE_MULTI_VEHICLE_OCR: &str = "ENABLE_MULTI_VEHICLE_OCR";

/// Runtime configuration of the recognition cascade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Config {
    /// Scan every vehicle crop instead of stopping after the first vehicle
    /// that yields a plate (`ENABLE_MULTI_VEHICLE_OCR`, default `false`).
    pub enable_multi_vehicle_ocr: bool,
}

impl Config {
    /// Explicit constructor, mainly for tests.
    #[must_use]
    pub const fn new(enable_multi_vehicle_ocr: bool) -> Self {
        Self {
            enable_multi_vehicle_ocr,
        }
    }

    /// Read the configuration from the process environment.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Read the configuration through `lookup` (an environment lookup that
    /// tests can replace without mutating the process environment).
    #[must_use]
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(lookup: F) -> Self {
        let enable_multi_vehicle_ocr = match lookup(ENV_ENABLE_MULTI_VEHICLE_OCR) {
            Some(raw) => parse_flag(&raw),
            None => false,
        };
        Self {
            enable_multi_vehicle_ocr,
        }
    }
}

/// pydantic's bool spellings (pydantic-core `str_as_bool`).
const TRUTHY: [&str; 6] = ["1", "t", "true", "y", "yes", "on"];
const FALSY: [&str; 7] = ["", "0", "f", "false", "n", "no", "off"];

/// `1|t|true|y|yes|on` (case-insensitive, surrounding whitespace ignored)
/// enable the flag. Anything else disables it; an unrecognized value is logged so a
/// typo does not silently change behavior.
fn parse_flag(raw: &str) -> bool {
    let value = raw.trim().to_ascii_lowercase();
    if TRUTHY.contains(&value.as_str()) {
        return true;
    }
    if !FALSY.contains(&value.as_str()) {
        tracing::warn!(
            "{ENV_ENABLE_MULTI_VEHICLE_OCR} has an unrecognized value; treating it as false"
        );
    }
    false
}
