//! Tests for `anpr::spatial`: ports of `tests/test_ocr.py` spatial/geometry/
//! clustering/pairing/candidate/suppression/extract cases plus the golden
//! oracle check across every entry in `tests/golden/rapidocr.json`.

use anpr::plate_rules::PlateInfo;
use anpr::spatial::{
    BoxGeometry, ExtractedPlate, OcrToken, PlateCandidate, RawBox, box_iou, build_spatial_pairs,
    clean_and_filter_tokens, cluster_horizontal_lines, collect_candidates_with,
    compute_token_bounds, extract_plates_from_tokens, get_box_centroid, get_box_geometry,
    is_contained, is_same_horizontal_line, suppress_overlapping_candidates,
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

fn tok(text: &str, score: f64, bbox: [i32; 4]) -> OcrToken {
    let cx = f64::from(bbox[0] + bbox[2]) / 2.0;
    let cy = f64::from(bbox[1] + bbox[3]) / 2.0;
    OcrToken {
        text: text.to_owned(),
        score,
        cx: Some(cx),
        cy: Some(cy),
        bbox: Some(bbox),
    }
}

fn tok_xy(text: &str, score: f64, cx: Option<f64>, cy: Option<f64>) -> OcrToken {
    OcrToken {
        text: text.to_owned(),
        score,
        cx,
        cy,
        bbox: None,
    }
}

fn cand(
    plate: &str,
    state: &str,
    confidence: f64,
    bbox: [i32; 4],
    y_pos: f64,
    rank: usize,
) -> PlateCandidate {
    PlateCandidate {
        y_pos,
        rank,
        info: ExtractedPlate {
            plate: plate.to_owned(),
            state: state.to_owned(),
            bbox: Some(bbox),
            confidence,
            raw_text: plate.to_owned(),
        },
        confidence,
        bbox: Some(bbox),
    }
}

// ---- ported tests from tests/test_ocr.py ----------------------------------

#[test]
fn single_token_exact_plate_match() {
    let tokens = vec![tok("RJ09GA0165", 0.95, [0, 0, 100, 30])];
    let result = extract_plates_from_tokens(&tokens);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].plate, "RJ09GA0165");
    assert_eq!(result[0].state, "Rajasthan");
    assert_eq!(result[0].bbox, Some([0, 0, 100, 30]));
    assert!((result[0].confidence - 0.95).abs() < 1e-9);
    assert_eq!(result[0].raw_text, "RJ09GA0165");
}

#[test]
fn two_line_spatial_pairing() {
    let tokens = vec![
        tok("RJ09", 0.90, [0, 0, 40, 20]),
        tok("GA0165", 0.92, [0, 22, 60, 42]),
    ];
    let result = extract_plates_from_tokens(&tokens);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].plate, "RJ09GA0165");
    assert_eq!(result[0].state, "Rajasthan");
    assert_eq!(result[0].bbox, Some([0, 0, 60, 42]));
}

#[test]
fn decal_words_filtered_no_false_match() {
    let tokens = vec![
        tok("ASHOK LEYLAND", 0.90, [0, 0, 100, 20]),
        tok("TRANSPORT", 0.90, [0, 22, 100, 42]),
    ];
    let (clean, summary) = clean_and_filter_tokens(&tokens);
    assert!(clean.is_empty());
    assert_eq!(summary, "ASHOK LEYLAND TRANSPORT");
    assert!(extract_plates_from_tokens(&tokens).is_empty());
}

#[test]
fn no_ocr_tokens_returns_empty() {
    assert!(extract_plates_from_tokens(&[]).is_empty());
}

#[test]
fn low_confidence_token_discarded() {
    let tokens = vec![tok("RJ09GA0165", 0.05, [0, 0, 100, 30])];
    let (clean, summary) = clean_and_filter_tokens(&tokens);
    assert!(clean.is_empty());
    assert_eq!(summary, "");
    assert!(extract_plates_from_tokens(&tokens).is_empty());
}

#[test]
fn get_box_centroid_and_geometry_cases() {
    let poly = [[10.0, 20.0], [50.0, 20.0], [50.0, 40.0], [10.0, 40.0]];
    assert_eq!(
        get_box_centroid(Some(RawBox::Poly(&poly))),
        (Some(30.0), Some(30.0))
    );
    assert_eq!(
        get_box_geometry(Some(RawBox::Poly(&poly))),
        BoxGeometry {
            cx: Some(30.0),
            cy: Some(30.0),
            bbox: Some([10, 20, 50, 40]),
        }
    );

    let rect = [10.0, 20.0, 50.0, 40.0];
    assert_eq!(
        get_box_centroid(Some(RawBox::Rect(&rect))),
        (Some(30.0), Some(30.0))
    );
    assert_eq!(
        get_box_geometry(Some(RawBox::Rect(&rect))),
        BoxGeometry {
            cx: Some(30.0),
            cy: Some(30.0),
            bbox: Some([10, 20, 50, 40]),
        }
    );

    // Truncates floats toward zero and computes rect centroid from truncated ints.
    let rect_frac = [10.9, 20.9, 50.9, 40.9];
    assert_eq!(
        get_box_geometry(Some(RawBox::Rect(&rect_frac))),
        BoxGeometry {
            cx: Some(30.0),
            cy: Some(30.0),
            bbox: Some([10, 20, 50, 40]),
        }
    );

    // Invalid inputs return None.
    assert_eq!(get_box_centroid(None), (None, None));
    assert_eq!(
        get_box_centroid(Some(RawBox::Rect(&[1.0, 2.0, 3.0]))),
        (None, None)
    );
    assert_eq!(
        get_box_geometry(Some(RawBox::Rect(&[f64::NAN, 0.0, 10.0, 20.0]))),
        BoxGeometry::default()
    );
    let bad_poly = [[f64::INFINITY, 0.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    assert_eq!(
        get_box_geometry(Some(RawBox::Poly(&bad_poly))),
        BoxGeometry::default()
    );
    let short_poly = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    assert_eq!(
        get_box_geometry(Some(RawBox::Poly(&short_poly))),
        BoxGeometry::default()
    );
}

#[test]
fn geometry_and_clustering_edge_cases() {
    let t1 = tok_xy("MH", 0.9, Some(10.0), Some(20.0));
    let t2 = tok_xy("12", 0.9, Some(40.0), Some(22.0));
    assert!(is_same_horizontal_line(&t1, &t2));

    let t3 = tok_xy("99", 0.9, Some(40.0), Some(50.0));
    assert!(!is_same_horizontal_line(&t1, &t3));

    let t4 = tok_xy("00", 0.9, Some(40.0), None);
    assert!(!is_same_horizontal_line(&t1, &t4));

    let tok_a = tok_xy("MH12", 0.9, None, None);
    let tok_b = tok_xy("AB1234", 0.9, None, None);
    let pairs = build_spatial_pairs(&[tok_a.clone(), tok_b.clone()]);
    assert_eq!(pairs.len(), 2);
    assert_eq!(pairs[0].text, "MH12AB1234");
    assert_eq!(pairs[1].text, "AB1234MH12");

    assert_eq!(compute_token_bounds(&[tok_a, tok_b]), None);

    let tok_valid = tok("MH12AB1234", 0.95, [0, 0, 10, 10]);
    let rejected =
        collect_candidates_with(&[tok_valid], &[], &[], "MH12AB1234", |_| None::<PlateInfo>);
    assert!(rejected.is_empty());
}

#[test]
fn extract_multiple_distinct_plates() {
    let tokens = vec![
        tok("RJ09GA0165", 0.95, [0, 0, 100, 30]),
        tok("DL01AB1234", 0.92, [200, 200, 300, 230]),
    ];
    let results = extract_plates_from_tokens(&tokens);
    assert_eq!(results.len(), 2);
    let plates: Vec<&str> = results.iter().map(|r| r.plate.as_str()).collect();
    assert_eq!(plates, vec!["RJ09GA0165", "DL01AB1234"]);
}

#[test]
fn suppress_overlapping_candidates_cases() {
    let cand1 = cand("RJ09GA0165", "Rajasthan", 0.95, [0, 0, 100, 30], 10.0, 0);
    let cand2 = cand("RJ09GA0168", "Rajasthan", 0.80, [5, 2, 98, 28], 12.0, 1);
    let cand3 = cand("DL01AB1234", "Delhi", 0.90, [200, 200, 300, 230], 200.0, 0);
    let cand4 = cand(
        "RJ09GA0165",
        "Rajasthan",
        0.85,
        [400, 400, 500, 430],
        400.0,
        0,
    );

    let selected = suppress_overlapping_candidates(&[cand1, cand2, cand3, cand4]);
    assert_eq!(selected.len(), 2);
    let plates: Vec<&str> = selected.iter().map(|c| c.info.plate.as_str()).collect();
    assert_eq!(plates, vec!["RJ09GA0165", "DL01AB1234"]);
}

#[test]
fn clustering_line_grouping_and_iou_helpers() {
    let tokens = vec![
        tok("1234", 0.9, [80, 10, 140, 30]),
        tok("MH12", 0.9, [10, 11, 50, 31]),
        tok("AB", 0.9, [52, 12, 78, 32]),
        tok("CD5678", 0.9, [10, 50, 90, 70]),
    ];
    let lines = cluster_horizontal_lines(&tokens);
    assert_eq!(lines.len(), 2);
    let line0: Vec<&str> = lines[0].iter().map(|t| t.text.as_str()).collect();
    assert_eq!(line0, vec!["MH12", "AB", "1234"]);

    assert!((box_iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1.0).abs() < 1e-9);
    assert_eq!(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0);
    assert!(is_contained([2, 2, 8, 8], [0, 0, 10, 10], 0.60));
    assert!(!is_contained([0, 0, 10, 10], [2, 2, 8, 8], 0.60));
}

// ---- golden oracle: crates/anpr/tests/golden/rapidocr.json ------------------

#[derive(Deserialize)]
struct GoldenRapidOcr {
    images: BTreeMap<String, GoldenImage>,
}

#[derive(Deserialize)]
struct GoldenImage {
    full: GoldenEntry,
    vehicles: Vec<GoldenEntry>,
}

#[derive(Deserialize)]
struct GoldenRaw {
    boxes: Vec<Vec<[f64; 2]>>,
    txts: Vec<String>,
    scores: Vec<f64>,
}

#[derive(Deserialize)]
struct GoldenEntry {
    raw: GoldenRaw,
    tokens: Vec<OcrToken>,
    extract: Vec<ExtractedPlate>,
    retry: Option<Box<GoldenRetry>>,
}

#[derive(Deserialize)]
struct GoldenRetry {
    raw: GoldenRaw,
    tokens: Vec<OcrToken>,
    extract: Vec<ExtractedPlate>,
}

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
        .join("rapidocr.json")
}

fn rebuild_tokens_from_raw(entry_id: &str, raw: &GoldenRaw, tokens: &[OcrToken]) -> Vec<OcrToken> {
    let mut rebuilt: Vec<OcrToken> = raw
        .txts
        .iter()
        .zip(&raw.scores)
        .enumerate()
        .map(|(idx, (text, &score))| {
            let geom = raw
                .boxes
                .get(idx)
                .map_or_else(BoxGeometry::default, |poly| {
                    get_box_geometry(Some(RawBox::Poly(poly)))
                });
            OcrToken {
                text: text.clone(),
                score,
                cx: geom.cx,
                cy: geom.cy,
                bbox: geom.bbox,
            }
        })
        .collect();
    rebuilt.sort_by(|a, b| {
        a.cy.unwrap_or(9999.0)
            .partial_cmp(&b.cy.unwrap_or(9999.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    assert_eq!(
        rebuilt.len(),
        tokens.len(),
        "{entry_id} rebuilt token count"
    );
    for (i, (r, g)) in rebuilt.iter().zip(tokens).enumerate() {
        assert_eq!(r.text, g.text, "{entry_id} token[{i}].text");
        assert_eq!(r.bbox, g.bbox, "{entry_id} token[{i}].bbox");
        assert!(
            (r.cx.unwrap() - g.cx.unwrap()).abs() < 1e-5,
            "{entry_id} token[{i}].cx"
        );
        assert!(
            (r.cy.unwrap() - g.cy.unwrap()).abs() < 1e-5,
            "{entry_id} token[{i}].cy"
        );
    }
    rebuilt
}

fn check_entry(
    entry_id: &str,
    raw: &GoldenRaw,
    tokens: &[OcrToken],
    expected: &[ExtractedPlate],
    failures: &mut Vec<String>,
) {
    let actual = extract_plates_from_tokens(tokens);
    if actual != expected {
        failures.push(format!(
            "{entry_id} (from tokens):\n  expected: {expected:?}\n  actual:   {actual:?}"
        ));
    }
    let rebuilt = rebuild_tokens_from_raw(entry_id, raw, tokens);
    let from_raw = extract_plates_from_tokens(&rebuilt);
    if from_raw != expected {
        failures.push(format!(
            "{entry_id} (from raw):\n  expected: {expected:?}\n  actual:   {from_raw:?}"
        ));
    }
}

#[test]
fn sort_tie_breakers_and_reverse_pairing() {
    // Adjacent tokens with |dcy| < 10.0 emit both forward and reverse pairs.
    let t1 = tok("GA0165", 0.90, [10, 10, 60, 30]);
    let t2 = tok("RJ09", 0.92, [65, 12, 100, 32]);
    let pairs = build_spatial_pairs(&[t1.clone(), t2.clone()]);
    assert_eq!(pairs.len(), 2);
    assert_eq!(pairs[0].text, "GA0165RJ09");
    assert_eq!(pairs[1].text, "RJ09GA0165");
    assert!((pairs[1].dist - (pairs[0].dist + 0.1)).abs() < 1e-9);

    // Reverse pair resolves valid plate when forward order does not.
    let extracted = extract_plates_from_tokens(&[t1, t2]);
    assert_eq!(extracted.len(), 1);
    assert_eq!(extracted[0].plate, "RJ09GA0165");

    // Larger y_pos wins when rounded confidence (2 dp), length, and rank tie.
    let top = tok("RJ09GA0165", 0.951, [10, 10, 110, 30]);
    let bottom = tok("DL01AB1234", 0.954, [10, 200, 110, 220]);
    let ranked = extract_plates_from_tokens(&[top, bottom]);
    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].plate, "DL01AB1234");
    assert_eq!(ranked[1].plate, "RJ09GA0165");
}

#[test]
fn golden_rapidocr_extract_matches_python() {
    let raw = fs::read_to_string(golden_path()).expect("read tests/golden/rapidocr.json");
    let oracle: GoldenRapidOcr = serde_json::from_str(&raw).expect("parse rapidocr.json");
    assert_eq!(oracle.images.len(), 57, "expected 57 oracle images");

    let mut total_entries = 0usize;
    let mut failures = Vec::new();
    for (img_name, img) in &oracle.images {
        total_entries += 1;
        check_entry(
            &format!("{img_name}/full"),
            &img.full.raw,
            &img.full.tokens,
            &img.full.extract,
            &mut failures,
        );
        if let Some(retry) = &img.full.retry {
            total_entries += 1;
            check_entry(
                &format!("{img_name}/full/retry"),
                &retry.raw,
                &retry.tokens,
                &retry.extract,
                &mut failures,
            );
        }
        for (idx, veh) in img.vehicles.iter().enumerate() {
            total_entries += 1;
            check_entry(
                &format!("{img_name}/vehicle[{idx}]"),
                &veh.raw,
                &veh.tokens,
                &veh.extract,
                &mut failures,
            );
            if let Some(retry) = &veh.retry {
                total_entries += 1;
                check_entry(
                    &format!("{img_name}/vehicle[{idx}]/retry"),
                    &retry.raw,
                    &retry.tokens,
                    &retry.extract,
                    &mut failures,
                );
            }
        }
    }

    for msg in &failures {
        eprintln!("{msg}");
    }
    assert!(
        failures.is_empty(),
        "{} / {total_entries} rapidocr golden entries mismatched",
        failures.len()
    );
    eprintln!("rapidocr golden oracle: {total_entries} / {total_entries} entries matched 100%");
}
