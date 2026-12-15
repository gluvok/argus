//! Candidate string permutations using positional rules (Python `expander.py`).
//! The order of the returned list is part of the contract: callers take the
//! first candidate that validates.

use super::char_maps::{alnum_upper, slice};
use super::corrections::{STATE_PREFIX_CORRECTIONS, prefix_correction};
use super::decals::strip_hsrp_prefix;
use super::normalizers::{
    normalize_8_char, normalize_9_char, normalize_10_char, normalize_11_char,
};
use super::states::state_name;

fn normalizer_for(len: usize) -> Option<fn(&str, &str) -> Vec<String>> {
    match len {
        11 => Some(normalize_11_char),
        10 => Some(normalize_10_char),
        9 => Some(normalize_9_char),
        8 => Some(normalize_8_char),
        _ => None,
    }
}

fn expand(cand: &str, results: &mut Vec<String>) {
    let head = slice(cand, 0, 2);
    let st = prefix_correction(head).unwrap_or(head);
    let Some(norm) = normalizer_for(cand.len()) else {
        return;
    };
    for item in norm(cand, st) {
        if !results.contains(&item) {
            results.push(item);
        }
    }
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// Candidates that drop a leading stray character before the state code or a
/// stray letter before a plate-shaped tail.
fn push_prefix_trims(cleaned: &str, cands: &mut Vec<String>) {
    let b = cleaned.as_bytes();
    if matches!(b.len(), 10 | 11)
        && b[0].is_ascii_alphabetic()
        && all_digits(slice(cleaned, 1, 3))
        && b[3].is_ascii_alphabetic()
    {
        cands.push(slice(cleaned, 1, cleaned.len()).to_owned());
    }
    for pos in [1, 2] {
        let code = slice(cleaned, pos, pos + 2);
        if pos + 2 < b.len() && state_name(code).is_some() && b[pos + 2].is_ascii_digit() {
            cands.push(slice(cleaned, pos, cleaned.len()).to_owned());
        }
    }
}

/// Over-long candidates: keep 2 (then 1) trailing series letters.
fn push_series_trims(cands: &mut Vec<String>) {
    for base in cands.clone() {
        let len = base.len();
        let middle = slice(&base, 4, len.saturating_sub(4));
        let tail = slice(&base, len.saturating_sub(4), len);
        let plate_shaped = len > 10
            && state_name(slice(&base, 0, 2)).is_some()
            && all_digits(slice(&base, 2, 4))
            && all_digits(tail)
            && middle.len() > 2;
        if !plate_shaped {
            continue;
        }
        for slen in [2, 1] {
            let series = slice(middle, middle.len() - slen, middle.len());
            cands.push(format!("{}{series}{tail}", slice(&base, 0, 4)));
        }
    }
}

/// Add a prefix-corrected copy of every candidate that starts with a known
/// misread, one correction rule at a time in table order.
fn push_prefix_corrections(cands: &mut Vec<String>) {
    for (pfx, repl) in STATE_PREFIX_CORRECTIONS {
        for base in cands.clone() {
            if let Some(rest) = base.strip_prefix(pfx) {
                cands.push(format!("{repl}{rest}"));
            }
        }
    }
}

/// Normalized plate candidate variants for raw OCR text, in priority order.
#[must_use]
pub fn normalize_candidate_strings(raw_str: &str) -> Vec<String> {
    let cleaned = alnum_upper(raw_str);
    if cleaned.len() < 5 {
        return Vec::new();
    }
    let mut cands = vec![cleaned.clone()];
    if let Some(stripped) = strip_hsrp_prefix(&cleaned) {
        cands.push(stripped.to_owned());
    }
    push_prefix_trims(&cleaned, &mut cands);
    push_series_trims(&mut cands);
    push_prefix_corrections(&mut cands);
    let mut res = cands.clone();
    for cand in &cands {
        expand(cand, &mut res);
    }
    res
}
