//! Tests for `anpr::plate_rules`: ports of the Python plate-rule tests
//! (`test_plate_regex.py`, `test_plate_specs.py`, `test_indian_anpr_enhancements.py`,
//! `test_enhancements_v2.py` plate-rule parts, `test_services.py` normalize cases)
//! plus the corpus oracle recorded from the Python service. Every expected value
//! is a literal from the Python tests or a recorded Python result, never
//! recomputed by the code under test.

use anpr::plate_rules::{
    PlateInfo, STATE_CODES, alnum_upper, is_decal_word, is_non_decal, is_phone_number,
    is_valid_plate_format, is_valid_state_prefix, normalize_candidate_strings,
    normalizers::{normalize_8_char, normalize_9_char},
    parse_plate_info, resolve_plate_from_text, state_name,
};
use serde_json::Value;

fn info(plate: &str, state: &str) -> Option<PlateInfo> {
    Some(PlateInfo {
        plate: plate.to_owned(),
        state: state.to_owned(),
    })
}

fn has(cands: &[String], wanted: &str) -> bool {
    cands.iter().any(|c| c == wanted)
}

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

// ---- test_plate_regex.py ---------------------------------------------------

const NON_PLATE_STRINGS: [&str; 16] = [
    "GOODYEAR2024",
    "ASHOKLEYLAND2820",
    "CHASSIS445566",
    "SRTRANSPORT2011",
    "INSURANCEUPTO2026",
    "ALAMYDBP2A4904ALAMYIMAGEIDCRE1JFWWWALAMYCOM",
    "SPEED40KMLUCK",
    "TATA2518DIESEL",
    "OD00S5554",
    "MHABI1065",
    "ARSS2557",
    "22BH1234AA",
    "228H1234AA",
    "XX99YY9999",
    "^21D123456A",
    "77CD01",
];

const REAL_PLATES: [&str; 11] = [
    "RJ09GA0165",
    "MH12AB1234",
    "RJ43GA2012",
    "NL02K7556",
    "OR02BU3389",
    "KA25B3155",
    "DL1CX2744",
    "GJ7UU1804",
    "BP2A4904",
    "BP1A2453",
    "TN5ASS3555",
];

#[test]
fn non_plate_text_is_rejected() {
    for text in NON_PLATE_STRINGS {
        assert_eq!(
            parse_plate_info(text),
            None,
            "{text:?} was accepted as a plate"
        );
    }
}

#[test]
fn real_plates_still_parse() {
    for plate in REAL_PLATES {
        let parsed = parse_plate_info(plate).unwrap_or_else(|| panic!("{plate:?} must parse"));
        assert_eq!(parsed.plate, plate);
        assert!(!parsed.state.is_empty(), "{plate:?} has an empty state");
    }
}

#[test]
fn bp_series_is_valid() {
    assert_eq!(state_name("BP"), Some("Police / Government Series"));
    assert!(is_valid_plate_format("BP2A4904"));
    assert!(is_valid_plate_format("BP1A2453"));
}

#[test]
fn non_allowed_weighbridge_plates_rejected() {
    assert_eq!(state_name("BH"), None);
    assert!(!is_valid_plate_format("22BH1234AA"));
    assert_eq!(parse_plate_info("22BH1234AA"), None);
    assert_eq!(parse_plate_info("^21D123456A"), None);
    assert_eq!(parse_plate_info("77CD01"), None);
}

#[test]
fn parse_returns_none_rather_than_unvalidated_text() {
    assert_eq!(parse_plate_info("HORNOKPLEASE"), None);
    assert_eq!(parse_plate_info(""), None);
    assert_eq!(parse_plate_info("XX"), None);
    assert_eq!(parse_plate_info("---###$$$"), None);
}

#[test]
fn w8_to_wb_correction_survives() {
    assert_eq!(
        parse_plate_info("W812AB1234"),
        info("WB12AB1234", "West Bengal")
    );
}

#[test]
fn plate_shaped_substring_is_not_a_plate() {
    // The Python guard bans INDIAN_PLATE_REGEX.search(); here the same
    // regression shows as a full-string requirement.
    assert!(!is_valid_plate_format("XXMH12AB1234XX"));
    assert!(!is_valid_plate_format("MH12AB1234 "));
    assert!(!is_valid_plate_format("MH12 AB1234\n"));
}

// ---- test_plate_specs.py ---------------------------------------------------

#[test]
fn non_decal_classification() {
    assert!(is_non_decal("MH12AB1234"));
    assert!(!is_non_decal("GOODS CARRIER"));
    assert!(!is_non_decal("9876543210"));
}

#[test]
fn valid_state_prefix() {
    assert!(is_valid_state_prefix("DL01AB1234"));
    assert!(is_valid_state_prefix("RJ09GA0165"));
    assert!(!is_valid_state_prefix("ZZ01AB1234"));
    assert!(!is_valid_state_prefix("A"));
}

#[test]
fn valid_plate_format() {
    assert!(is_valid_plate_format("DL01AB1234"));
    assert!(is_valid_plate_format("RJ09GA0165"));
    assert!(!is_valid_plate_format("INVALID123"));
}

// ---- test_indian_anpr_enhancements.py --------------------------------------

#[test]
fn tg_telangana_state_code() {
    assert_eq!(state_name("TG"), Some("Telangana"));
    assert_eq!(
        parse_plate_info("TG09AB1234"),
        info("TG09AB1234", "Telangana")
    );
}

#[test]
fn eleven_character_plate_normalization() {
    assert!(has(
        &normalize_candidate_strings("DLO1CAA1238"),
        "DL01CAA1238"
    ));
    assert_eq!(
        parse_plate_info("DL01CAA1234"),
        info("DL01CAA1234", "Delhi")
    );
    assert_eq!(
        parse_plate_info("MH02CRB1234"),
        info("MH02CRB1234", "Maharashtra")
    );
}

#[test]
fn hsrp_ind_prefix_stripping() {
    assert!(has(
        &normalize_candidate_strings("INDMH12AB1234"),
        "MH12AB1234"
    ));
    assert_eq!(
        parse_plate_info("INDMH12AB1234"),
        info("MH12AB1234", "Maharashtra")
    );
}

#[test]
fn phone_number_filtering() {
    assert!(is_phone_number("9414378858"));
    assert!(is_phone_number("9845214173"));
    assert!(is_decal_word("9414378858"));
    assert!(is_decal_word("FASTAG"));
    assert!(is_decal_word("PASSING"));
    assert!(is_decal_word("IND"));
}

#[test]
fn military_diplomatic_and_vintage_plates() {
    assert_eq!(parse_plate_info("21D123456A"), None);
    assert_eq!(parse_plate_info("^21D123456A"), None);
    assert_eq!(parse_plate_info("77CD01"), None);
    assert_eq!(parse_plate_info("01UN12"), None);
    assert_eq!(parse_plate_info("DL011234"), info("DL011234", "Delhi"));
}

#[test]
fn hsrp_misread_and_phone_contact_prefixes() {
    assert!(is_phone_number("MOB9414378858"));
    assert!(is_phone_number("PH9845214173"));
    assert!(is_phone_number("CALL9845214173"));
    assert!(!is_phone_number("DL01AB1234"));

    assert!(has(
        &normalize_candidate_strings("1NDMH12AB1234"),
        "MH12AB1234"
    ));
    assert!(has(
        &normalize_candidate_strings("IN0DL01A1234"),
        "DL01A1234"
    ));
    assert!(has(
        &normalize_candidate_strings("A21D123456A"),
        "21D123456A"
    ));
    assert!(has(
        &normalize_candidate_strings("DL01CIA1234"),
        "DL01CJA1234"
    ));
}

#[test]
fn digit_confusion_e_to_six_mapping() {
    assert!(has(&normalize_candidate_strings("HRE9D4793"), "HR69D4793"));
    assert_eq!(parse_plate_info("HR69D4793"), info("HR69D4793", "Haryana"));
}

// ---- test_enhancements_v2.py -----------------------------------------------

#[test]
fn expanded_9_and_8_char_normalizations() {
    let res_9 = normalize_9_char("RJ09GA165", "RJ");
    assert!(res_9.iter().any(|c| c.contains("RJ09GA165")));
    let res_9_series = normalize_9_char("RJ09IA165", "RJ");
    assert!(res_9_series.iter().any(|c| c.contains("JA")));
    let res_8 = normalize_8_char("DL1CX274", "DL");
    assert!(res_8.iter().any(|c| c.contains("DL1CX274")));
    assert!(has(&normalize_candidate_strings("RJ09GA165"), "RJ09GA165"));
}

#[test]
fn parse_plate_info_corrects_state_prefix() {
    let cases = [
        ("0D01AB1234", "OD01AB1234", "Odisha"),
        ("7G01AB1234", "TG01AB1234", "Telangana"),
        ("TC01AB1234", "TG01AB1234", "Telangana"),
    ];
    for (raw, plate, state) in cases {
        assert_eq!(parse_plate_info(raw), info(plate, state), "raw {raw:?}");
    }
}

// ---- test_services.py ------------------------------------------------------

#[test]
fn normalize_candidate_strings_corrects_state_prefix() {
    assert!(has(
        &normalize_candidate_strings("W812AB1234"),
        "WB12AB1234"
    ));
    assert!(has(
        &normalize_candidate_strings("RT14G34976"),
        "RJ14GJ4976"
    ));
    assert!(has(
        &normalize_candidate_strings("RJ09GA0165"),
        "RJ09GA0165"
    ));
}

// ---- Python-recorded edge cases (hand-picked, values from the Python run) --

#[test]
fn tables_have_python_sizes() {
    assert_eq!(STATE_CODES.len(), 41);
    assert_eq!(state_name("OR"), Some("Odisha"));
    assert_eq!(state_name("UA"), Some("Uttarakhand"));
}

#[test]
fn phone_regex_follows_python_dollar_and_digit_semantics() {
    assert!(
        is_phone_number("9845214173\n"),
        "one trailing newline is allowed"
    );
    assert!(!is_phone_number("9845214173\n\n"));
    assert!(!is_phone_number("9845214173 "));
    assert!(!is_phone_number("MOB 9845214173"));
    assert!(!is_phone_number("contact9845214173"));
    assert!(is_phone_number("CONTACT9845214173\n"));
    assert!(is_phone_number("MOBILE9845214173"));
    assert!(is_phone_number("PHONE9845214173"));
    // Python \d is Unicode-aware after the first ASCII [6-9] digit.
    assert!(is_phone_number("9\u{0668}\u{0665}452141\u{0667}"));
    assert!(!is_phone_number(
        "9\u{0668}\u{0665}452141\u{0667}\u{0663}\u{0661}"
    ));
    assert!(!is_phone_number("\u{0669}845214173"));
}

#[test]
fn plate_regex_follows_python_class_semantics() {
    for ok in [
        "MH 12 AB 1234",
        "MH-12-AB-1234",
        "MH.12.AB.1234",
        "mh12ab1234",
        "MH12\u{1c}AB1234",
        "MH12\u{a0}AB1234",
        "MH12\u{2003}AB1234",
        "MH12AB\u{0661}\u{0662}\u{0663}\u{0664}",
        "DL011234",
        "DL 01 1234",
        "MH12A1234",
        "MH12ABQ1234",
    ] {
        assert!(is_valid_plate_format(ok), "{ok:?} must be valid");
    }
    for bad in [
        "MH0AB1234",
        "MH00AB1234",
        "MH12ABCD1234",
        "MH12ABI1234",
        "MH12ABO1234",
        "MH\u{0967}\u{0968}AB1234",
    ] {
        assert!(!is_valid_plate_format(bad), "{bad:?} must be invalid");
    }
}

#[test]
fn state_prefix_uses_unicode_uppercase() {
    assert!(
        is_valid_state_prefix("A\u{17f}"),
        "long s uppercases to S: AS"
    );
    assert!(is_valid_state_prefix("as"));
    assert!(
        !is_valid_state_prefix("\u{df}a"),
        "sharp s uppercases to SS"
    );
    assert!(!is_valid_state_prefix("M"));
}

#[test]
fn recorded_candidate_lists_keep_python_order() {
    assert_eq!(
        normalize_candidate_strings("1NDMH12AB1234"),
        strs(&["1NDMH12AB1234", "MH12AB1234", "TNDMH12AB1234"])
    );
    assert_eq!(
        normalize_candidate_strings("DL01CIA1234"),
        strs(&[
            "DL01CIA1234",
            "DL01IA1234",
            "DL01A1234",
            "DL01CJA1234",
            "DL01JA1234",
            "DL0IA1234",
            "DL01AI234",
            "DL01AJ234",
        ])
    );
    assert_eq!(normalize_candidate_strings("IND12"), strs(&["IND12"]));
    assert_eq!(normalize_candidate_strings("G3"), Vec::<String>::new());
}

#[test]
fn resolve_plate_from_text_filters_then_resolves() {
    assert_eq!(
        resolve_plate_from_text("MH 12 AB 1234"),
        Some("MH12AB1234".to_owned())
    );
    assert_eq!(
        resolve_plate_from_text("RT14G34976"),
        Some("RJ14GJ4976".to_owned())
    );
    assert_eq!(resolve_plate_from_text("9845214173"), None);
    assert_eq!(resolve_plate_from_text("MH12AB1234 CARRIER"), None);
    assert_eq!(resolve_plate_from_text(""), None);
    assert_eq!(parse_plate_info("DL01AB1234 "), info("DL01AB1234", "Delhi"));
}

#[test]
fn alnum_upper_keeps_ascii_only() {
    assert_eq!(alnum_upper("dl 01-ab\u{b7}1234"), "DL01AB1234");
    assert_eq!(alnum_upper("C\u{56fd}DU"), "CDU");
    assert_eq!(alnum_upper("\u{ff21}\u{ff22}"), "");
}

// ---- corpus oracle -----------------------------------------------------------

const CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/golden/plate_rules_corpus.json"
);
const CORPUS_ROWS: usize = 6802;

fn want_info(v: &Value) -> Option<PlateInfo> {
    if v.is_null() {
        return None;
    }
    info(v["plate"].as_str()?, v["state"].as_str()?)
}

fn want_strings(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|s| s.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

/// Names of every field of `row` that Rust computes differently from Python.
fn row_mismatches(row: &Value) -> Vec<String> {
    let input = row["input"].as_str().unwrap_or_default();
    let alnum = alnum_upper(input);
    let mut bad = Vec::new();
    let mut check = |field: &str, ok: bool, got: String| {
        if !ok {
            bad.push(format!("{field}: rust={got} python={}", row[field]));
        }
    };
    let got_alnum = row["alnum_upper"].as_str() == Some(alnum.as_str());
    check("alnum_upper", got_alnum, format!("{alnum:?}"));
    let parsed = parse_plate_info(input);
    check(
        "parse_plate_info",
        parsed == want_info(&row["parse_plate_info"]),
        format!("{parsed:?}"),
    );
    let cands = normalize_candidate_strings(input);
    let cands_ok = cands == want_strings(&row["normalize_candidate_strings"]);
    check(
        "normalize_candidate_strings",
        cands_ok,
        format!("{cands:?}"),
    );
    let resolved = resolve_plate_from_text(input);
    let resolved_ok = resolved.as_deref() == row["resolve_plate_from_text"].as_str();
    check(
        "resolve_plate_from_text",
        resolved_ok,
        format!("{resolved:?}"),
    );
    for (field, got) in [
        ("is_decal_word", is_decal_word(input)),
        ("is_decal_word_alnum", is_decal_word(&alnum)),
        ("is_phone_number", is_phone_number(input)),
        ("is_phone_number_alnum", is_phone_number(&alnum)),
    ] {
        check(field, row[field].as_bool() == Some(got), got.to_string());
    }
    bad
}

#[test]
fn corpus_oracle_matches_python_on_every_row_and_field() {
    let text = std::fs::read_to_string(CORPUS).expect("read plate_rules_corpus.json");
    let doc: Value = serde_json::from_str(&text).expect("parse plate_rules_corpus.json");
    let rows = doc["rows"].as_array().expect("rows array");
    assert_eq!(rows.len(), CORPUS_ROWS, "corpus row count changed");

    let mut mismatched = 0usize;
    for row in rows {
        let bad = row_mismatches(row);
        if !bad.is_empty() {
            mismatched += 1;
            eprintln!("MISMATCH input={:?} source={}", row["input"], row["source"]);
            for line in bad {
                eprintln!("    {line}");
            }
        }
    }
    let matched = rows.len() - mismatched;
    println!("plate_rules corpus: {matched}/{} rows matched", rows.len());
    assert_eq!(
        matched,
        rows.len(),
        "{mismatched} corpus rows differ from Python"
    );
}
