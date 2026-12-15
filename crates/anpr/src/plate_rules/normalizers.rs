//! Length-specific positional character substitution (Python `normalizers.py`).

use super::char_maps::{CHAR_TO_DIGIT, DIGIT_TO_CHAR, apply_char_map, series_correction, slice};

/// Half-open `[start, end)` byte range of one plate part.
type Span = (usize, usize);

/// Replace the MoRTH-prohibited series letters 'I' to 'J' and 'O' to 'D'.
#[must_use]
pub fn sanitize_series(ser: &str) -> String {
    ser.replace('I', "J").replace('O', "D")
}

fn part(cand: &str, span: Span, map: &[(char, char)]) -> String {
    apply_char_map(slice(cand, span.0, span.1), map)
}

/// `SS DD <series> NNNN`, plus variants for a misread leading '0' and
/// prohibited series letters.
fn normalize_full(cand: &str, st: &str, series_len: usize) -> Vec<String> {
    let end = 4 + series_len;
    let d = part(cand, (2, 4), &CHAR_TO_DIGIT);
    let series_raw = slice(cand, 4, end);
    let s = series_correction(series_raw)
        .map_or_else(|| apply_char_map(series_raw, &DIGIT_TO_CHAR), str::to_owned);
    let n = part(cand, (end, end + 4), &CHAR_TO_DIGIT);
    let mut res = vec![format!("{st}{d}{s}{n}")];
    if let Some(rest) = d.strip_prefix('4') {
        res.push(format!("{st}0{rest}{s}{n}"));
    }
    if s.contains('I') || s.contains('O') {
        res.push(format!("{st}{d}{}{n}", sanitize_series(&s)));
    }
    res
}

/// 11-character plate with a 3-letter series: `SS DD AAA NNNN`.
#[must_use]
pub fn normalize_11_char(cand: &str, st: &str) -> Vec<String> {
    normalize_full(cand, st, 3)
}

/// Standard 10-character plate: `SS DD AA NNNN`.
#[must_use]
pub fn normalize_10_char(cand: &str, st: &str) -> Vec<String> {
    normalize_full(cand, st, 2)
}

/// One variant per (district, series, number) split.
fn assemble(cand: &str, st: &str, splits: &[(Span, Span, Span)]) -> Vec<String> {
    splits
        .iter()
        .map(|&(d, s, n)| {
            let (dd, ss, nn) = (
                part(cand, d, &CHAR_TO_DIGIT),
                part(cand, s, &DIGIT_TO_CHAR),
                part(cand, n, &CHAR_TO_DIGIT),
            );
            format!("{st}{dd}{ss}{nn}")
        })
        .collect()
}

/// 9-character plate permutations.
#[must_use]
pub fn normalize_9_char(cand: &str, st: &str) -> Vec<String> {
    let mut res = assemble(
        cand,
        st,
        &[
            ((2, 4), (4, 5), (5, 9)),
            ((2, 3), (3, 5), (5, 9)),
            ((2, 4), (4, 6), (6, 9)),
        ],
    );
    for v in res.clone() {
        let series = slice(&v, 4, 6);
        if v.len() == 9 && (series.contains('I') || series.contains('O')) {
            res.push(format!(
                "{}{}{}",
                slice(&v, 0, 4),
                sanitize_series(series),
                slice(&v, 6, v.len())
            ));
        }
    }
    res
}

/// Older 8-character plate permutations.
#[must_use]
pub fn normalize_8_char(cand: &str, st: &str) -> Vec<String> {
    let mut res = assemble(
        cand,
        st,
        &[
            ((2, 3), (3, 4), (4, 8)),
            ((2, 4), (4, 5), (5, 8)),
            ((2, 3), (3, 5), (5, 8)),
        ],
    );
    let no_series = format!(
        "{st}{}{}",
        part(cand, (2, 4), &CHAR_TO_DIGIT),
        part(cand, (4, 8), &CHAR_TO_DIGIT)
    );
    res.push(no_series);
    res
}
