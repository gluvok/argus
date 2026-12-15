//! Indian plate normalisation and validation rules (Task A2): a byte-exact
//! port of Python `app/services/plate_rules/`. Spatial extraction, Fast-ALPR
//! and the cascade call these functions, so any divergence from the Python
//! result changes final plates. The recorded corpus in
//! `tests/golden/plate_rules_corpus.json` is the oracle.

pub mod char_maps;
pub mod corrections;
pub mod decals;
pub mod expander;
pub mod filters;
pub mod normalizers;
pub mod parser;
pub mod resolver;
pub mod states;

pub use char_maps::alnum_upper;
pub use expander::normalize_candidate_strings;
pub use filters::{is_decal_word, is_phone_number};
pub use parser::{PlateInfo, is_valid_plate_format, is_valid_state_prefix, parse_plate_info};
pub use resolver::{is_non_decal, resolve_plate_from_text};
pub use states::{STATE_CODES, indian_plate_regex, state_name};
