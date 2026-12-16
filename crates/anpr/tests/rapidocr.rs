//! Tests for `anpr::rapidocr` (Task A8). Expected values are literals taken
//! from RapidOCR 3.10.0 / OpenCV 5.1 / pyclipper 1.4 run in Python, or from
//! `tests/golden/{models,rapidocr,rapidocr_ort}.json`; the recognition dictionary
//! (`src/rapidocr/rec_chars.json`) is checked against the count and sha256 in
//! `models.json`.

use std::collections::BTreeMap;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anpr::image_input::load_rgb_path;
use anpr::imgops::enhance_contrast;
use anpr::models::load_verified;
use anpr::rapidocr::{
    EXPECTED_CHAR_COUNT, LimitType, Quad, RapidOcrBackend, RapidOcrConfig, RapidOcrEngine,
    RapidOcrError, RapidOcrRawResult, clipper, ctc_greedy_decode, db_postprocess, det_preprocess,
    geometry, load_verified_chars, mask, preprocess, rec, run_rapidocr_inference_with,
    sorted_boxes, warm_up_with, warp,
};
use anpr::spatial::OcrToken;
use image::{Rgb, RgbImage, imageops::crop_imm};
use ndarray::{Array3, Array4, s};
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const REPO_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const GOLDEN_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden");
const BOX_TOLERANCE_PX: i32 = 3;
const SCORE_TOLERANCE: f64 = 0.03;
/// Share of the 127 inputs whose text list (and boxes and scores) must match
/// the ONNX Runtime golden.
const MIN_MATCH_RATE: f64 = 0.95;
/// 57 frames + 59 vehicle crops + 11 contrast-enhanced retries.
const GOLDEN_INPUTS: usize = 127;

fn models_json_rapidocr() -> Value {
    let raw = fs::read_to_string(format!("{GOLDEN_DIR}/models.json")).expect("read models.json");
    let doc: Value = serde_json::from_str(&raw).expect("parse models.json");
    doc["rapidocr"].clone()
}

#[test]
fn config_defaults_equal_golden_models_json() {
    let r = models_json_rapidocr();
    let cfg = RapidOcrConfig::default();
    let c = &r["config"];
    let (g, d, cls, rec) = (&c["Global"], &c["Det"], &c["Cls"], &c["Rec"]);
    assert_eq!(c["use_cls"], json!(cfg.global.use_cls));
    assert_eq!(g["max_side_len"], json!(cfg.global.max_side_len));
    assert_eq!(g["min_side_len"], json!(cfg.global.min_side_len));
    assert_eq!(g["min_height"], json!(cfg.global.min_height));
    assert_eq!(
        g["width_height_ratio"].as_f64(),
        Some(cfg.global.width_height_ratio)
    );
    assert_eq!(g["text_score"].as_f64(), Some(cfg.global.text_score));
    assert_eq!(
        g["use_preprocess_img"],
        json!(cfg.global.use_preprocess_img)
    );
    assert_eq!(
        g["use_vertical_padding"],
        json!(cfg.global.use_vertical_padding)
    );
    assert_eq!(d["limit_side_len"], json!(cfg.det.limit_side_len));
    assert_eq!(
        (d["limit_type"].as_str(), cfg.det.limit_type),
        (Some("min"), LimitType::Min)
    );
    assert_eq!(d["thresh"].as_f64().map(|v| v as f32), Some(cfg.det.thresh));
    assert_eq!(d["box_thresh"].as_f64(), Some(cfg.det.box_thresh));
    assert_eq!(d["max_candidates"], json!(cfg.det.max_candidates));
    assert_eq!(d["unclip_ratio"].as_f64(), Some(cfg.det.unclip_ratio));
    assert_eq!(d["use_dilation"], json!(cfg.det.use_dilation));
    assert_eq!(d["score_mode"], "fast");
    for i in 0..3 {
        assert_eq!(d["mean"][i].as_f64(), Some(f64::from(cfg.det.mean[i])));
        assert_eq!(d["std"][i].as_f64(), Some(f64::from(cfg.det.std[i])));
    }
    assert_eq!(cls["cls_batch_num"], json!(cfg.cls.batch_num));
    assert_eq!(
        cls["cls_image_shape"],
        json!([3, cfg.cls.img_height, cfg.cls.img_width])
    );
    assert_eq!(cls["cls_thresh"].as_f64(), Some(cfg.cls.thresh));
    assert_eq!(cls["label_list"], json!(["0", "180"]));
    assert_eq!(rec["rec_batch_num"], json!(cfg.rec.batch_num));
    assert_eq!(
        rec["rec_img_shape"],
        json!([3, cfg.rec.img_height, cfg.rec.img_width])
    );
}

#[test]
fn verified_char_dict_matches_golden_count_and_sha256() {
    let r = models_json_rapidocr();
    let chars = load_verified_chars().expect("load verified rapidocr char list");
    assert_eq!(chars.len(), EXPECTED_CHAR_COUNT);
    assert_eq!(r["rec_character_count"], json!(chars.len()));
    assert_eq!(chars[0], "blank");
    assert_eq!(chars[chars.len() - 1], " ");
    let digest: String = Sha256::digest(chars.join("\n").as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(r["rec_character_sha256"], json!(digest));
}

#[test]
fn ctc_greedy_decode_collapses_repeats_skips_blank_and_rounds_mean() {
    let chars: Vec<String> = ["blank", "A", "B", "1"].map(String::from).to_vec();
    // argmax sequence A A blank A B 1 1 -> "AAB1", kept confidences .9 .95 .85 .9
    let mut logits = Array3::<f32>::zeros((2, 7, 4));
    let seq = [
        (1, 0.9_f32),
        (1, 0.8),
        (0, 0.99),
        (1, 0.95),
        (2, 0.85),
        (3, 0.9),
        (3, 0.7),
    ];
    for (t, &(cls, prob)) in seq.iter().enumerate() {
        logits[[0, t, cls]] = prob;
        logits[[1, t, 0]] = 1.0;
    }
    let decoded = ctc_greedy_decode(logits.view(), &chars);
    assert_eq!(decoded[0].0, "AAB1");
    assert!(
        (decoded[0].1 - 0.9).abs() < 1e-9,
        "mean of rounded confs is 0.9, got {}",
        decoded[0].1
    );
    assert_eq!(decoded[1], (String::new(), 0.0));
}

#[test]
fn clipper_round_offset_matches_pyclipper() {
    let quad = [[3.7, 2.2], [40.9, 5.1], [39.2, 21.8], [2.4, 18.6]];
    let mut got = clipper::offset_round_closed(&quad, 4.3);
    got.sort_unstable();
    let expected: Vec<[i64; 2]> = vec![
        [-2, 18],
        [-1, 2],
        [-1, 21],
        [0, -1],
        [2, 22],
        [3, -2],
        [39, 25],
        [40, 1],
        [42, 24],
        [43, 2],
        [43, 21],
        [44, 5],
    ];
    assert_eq!(got, expected);
}

#[test]
fn fill_poly_matches_cv2_fillpoly() {
    let m = mask::fill_poly(&[[1, 1], [9, 2], [8, 8], [2, 7]], 12, 10);
    let rows: Vec<String> = m
        .data
        .chunks(m.width)
        .map(|r| r.iter().map(|&on| if on { '1' } else { '0' }).collect())
        .collect();
    let expected = [
        "000000000000",
        "011111000000",
        "011111111100",
        "011111111100",
        "011111111100",
        "001111111000",
        "001111111000",
        "001111111000",
        "000000111000",
        "000000000000",
    ];
    assert_eq!(rows, expected);
}

#[test]
fn min_area_rect_orders_corners_like_get_mini_boxes() {
    let pts = [
        [10.0, 20.0],
        [70.0, 8.0],
        [72.0, 18.0],
        [12.0, 30.0],
        [40.0, 19.0],
    ];
    let (quad, sside) = geometry::mini_box(&pts).expect("non-degenerate");
    assert!(
        (sside - 2.0_f64.hypot(10.0)).abs() < 1e-9,
        "short side {sside}"
    );
    assert_eq!(
        quad,
        [[10.0, 20.0], [70.0, 8.0], [72.0, 18.0], [12.0, 30.0]]
    );
    assert!(geometry::mini_box(&[[1.0, 1.0], [5.0, 5.0], [9.0, 9.0]]).is_none());
}

#[test]
fn db_postprocess_matches_rapidocr_on_synthetic_maps() {
    let mut pred = Array4::<f32>::zeros((1, 1, 96, 160));
    pred.slice_mut(s![0, 0, 20..38, 16..76]).fill(0.95);
    pred.slice_mut(s![0, 0, 22..40, 90..140]).fill(0.92);
    pred.slice_mut(s![0, 0, 60..72, 30..33]).fill(0.99);
    let boxes = sorted_boxes(&db_postprocess(pred.view(), 320, 192, &Default::default()));
    let expected: Vec<Quad> = vec![
        [[10.0, 18.0], [174.0, 18.0], [174.0, 98.0], [10.0, 98.0]],
        [[158.0, 22.0], [302.0, 22.0], [302.0, 102.0], [158.0, 102.0]],
        [[56.0, 116.0], [70.0, 116.0], [70.0, 148.0], [56.0, 148.0]],
    ];
    assert_eq!(boxes, expected);

    // Same quad cv2.fillPoly painted in Python (fill_poly is checked above).
    let mut rotated = Array4::<f32>::zeros((1, 1, 64, 96));
    let blob = mask::fill_poly(&[[10, 20], [70, 8], [74, 24], [14, 36]], 96, 64);
    for (i, _) in blob.data.iter().enumerate().filter(|(_, on)| **on) {
        rotated[[0, 0, i / 96, i % 96]] = 0.9;
    }
    let boxes = db_postprocess(rotated.view(), 96, 64, &Default::default());
    assert_eq!(
        boxes,
        vec![[[0.0, 10.0], [80.0, 0.0], [88.0, 34.0], [3.0, 50.0]]]
    );
}

#[test]
fn sorted_boxes_groups_lines_within_10px_then_left_to_right() {
    let b = |x: f64, y: f64| [[x, y], [x + 5.0, y], [x + 5.0, y + 5.0], [x, y + 5.0]];
    let sorted = sorted_boxes(&[b(50.0, 30.0), b(10.0, 39.0), b(30.0, 5.0), b(5.0, 12.0)]);
    let top_left: Vec<[f64; 2]> = sorted.iter().map(|q| q[0]).collect();
    assert_eq!(
        top_left,
        vec![[5.0, 12.0], [30.0, 5.0], [10.0, 39.0], [50.0, 30.0]]
    );
}

fn gradient_image() -> RgbImage {
    RgbImage::from_fn(30, 20, |x, y| {
        Rgb([
            ((x * 8) % 256) as u8,
            ((y * 12) % 256) as u8,
            ((x * y) % 256) as u8,
        ])
    })
}

#[test]
fn rotate_crop_matches_cv2_warp_perspective() {
    let img = gradient_image();
    let quad = [[4.0, 3.0], [20.0, 5.0], [19.0, 13.0], [3.0, 11.0]];
    let crop = warp::get_rotate_crop_image(&img, &quad)
        .expect("within budget")
        .expect("crop");
    assert_eq!(crop.dimensions(), (16, 8));
    // cv2 5.1.0 aarch64 output, channels 0 (8x) and 2 (x*y), rows 0 and 7.
    let expected: [(usize, u32, [u8; 16]); 4] = [
        (
            0,
            0,
            [
                32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152,
            ],
        ),
        (
            0,
            7,
            [
                25, 33, 41, 49, 57, 65, 73, 81, 89, 98, 105, 113, 122, 129, 138, 145,
            ],
        ),
        (
            2,
            0,
            [
                12, 16, 20, 24, 28, 32, 37, 42, 48, 54, 60, 66, 72, 78, 85, 92,
            ],
        ),
        (
            2,
            7,
            [
                32, 42, 53, 64, 75, 87, 98, 110, 123, 136, 149, 162, 174, 188, 201, 215,
            ],
        ),
    ];
    for (c, y, row) in expected {
        let got: Vec<u8> = (0..16).map(|x| crop.get_pixel(x, y)[c]).collect();
        assert_eq!(got, row, "channel {c} row {y}");
    }
    // A 6 x 14 box is at least 1.5x taller than wide: rotated 90 degrees CCW.
    let tall_quad = [[4.0, 3.0], [10.0, 3.0], [10.0, 17.0], [4.0, 17.0]];
    let tall = warp::get_rotate_crop_image(&img, &tall_quad)
        .expect("within budget")
        .expect("crop");
    assert_eq!(tall.dimensions(), (14, 6));
    let expected: Vec<u8> = (0..14).map(|i| 36 + 12 * i).collect();
    for y in 0..6 {
        let row: Vec<u8> = (0..14).map(|x| tall.get_pixel(x, y)[1]).collect();
        assert_eq!(row, expected, "row {y}");
    }
}

fn assert_over_budget(stage: &str, width: u64, height: u64, batch: u64) {
    let got = preprocess::checked_dims(stage, width, height, batch);
    assert!(
        matches!(got, Err(RapidOcrError::InvalidShape(_))),
        "{stage} {batch}x{width}x{height} must exceed the pixel budget, got {got:?}"
    );
}

/// 2000 x 1 upload: `increase_min_side` x30 gives 60000 x 32, vertical padding
/// `(60000 / 8) * 2` rows gives 60000 x 15000, det (short side >= 736) 60000 x 15008.
#[test]
fn pixel_budget_rejects_2000x1_upload_stage_targets() {
    assert_over_budget("vertical padding", 60_000, 15_000, 1);
    assert_over_budget("det resize", 60_000, 15_008, 1);
}

/// 2000 x 3 upload: x10 gives 20000 x 32, padding 20000 x 5000, det 20000 x 4992.
/// 1 x 2000 (tall, never padded): 32 x 60000, det x23 gives 736 x 1380000.
#[test]
fn pixel_budget_rejects_2000x3_and_tall_upload_stage_targets() {
    assert_over_budget("vertical padding", 20_000, 5_000, 1);
    assert_over_budget("det resize", 20_000, 4_992, 1);
    assert_over_budget("det resize", 736, 1_380_000, 1);
    // Rec batch of six crops whose widest is 60000 x 4: width 48 * 15000.
    assert_over_budget("rec batch", 720_000, 48, 6);
}

#[test]
fn pixel_budget_admits_legit_worst_case_up_to_exactly_8_mpx() {
    // Largest legit work image: max_side_len 2000 square, det leaves it as is.
    assert_eq!(
        preprocess::checked_dims("det resize", 2000, 2000, 1).ok(),
        Some((2000, 2000))
    );
    assert_eq!(
        preprocess::checked_dims("det resize", 4000, 2000, 1).ok(),
        Some((4000, 2000))
    );
    // 6 x 48 x 27777 = 7,999,776 px fits; one column more is 8,000,064.
    assert_eq!(
        preprocess::checked_dims("rec batch", 27_777, 48, 6).ok(),
        Some((27_777, 48))
    );
    assert_over_budget("rec batch", 27_778, 48, 6);
    assert_over_budget("det resize", 8_000_001, 1, 1);
    assert_over_budget("det resize", u64::MAX, u64::MAX, u64::MAX);
    assert_over_budget("det resize", 0, 1 << 33, 1);
}

fn is_over_budget<T>(result: &Result<T, RapidOcrError>) -> bool {
    matches!(result, Err(RapidOcrError::InvalidShape(_)))
}

/// Each stage refuses its over-budget target before allocating it; the only
/// images allocated here are the inputs (at most 60000 x 32).
#[test]
fn extreme_aspect_stages_fail_before_allocating() {
    let cfg = RapidOcrConfig::default();
    for (w, h, scaled_w) in [(2000, 1, 60_000), (2000, 3, 20_000)] {
        let scaled = preprocess::preprocess_img(&RgbImage::new(w, h), &cfg.global)
            .expect("preprocess target is 1.92 Mpx at most");
        assert_eq!(scaled.img.dimensions(), (scaled_w, 32), "{w}x{h}");
        let padded = preprocess::apply_vertical_padding(&scaled.img, &cfg.global);
        assert!(is_over_budget(&padded), "{w}x{h} vertical padding");
    }
    let tall = det_preprocess(&RgbImage::new(32, 60_000), &cfg.det);
    assert!(is_over_budget(&tall), "32x60000 det resize");
    let quad = [[0.0, 0.0], [4000.0, 0.0], [4000.0, 2001.0], [0.0, 2001.0]];
    let crop = warp::get_rotate_crop_image(&gradient_image(), &quad);
    assert!(is_over_budget(&crop), "4000x2001 crop");
}

#[test]
fn legit_worst_case_stages_stay_within_budget() {
    let cfg = RapidOcrConfig::default();
    // 2000 x 30 strip is wide: (250 * 2 - 30) / 2 = 235 black rows each side.
    let (padded, pad) = preprocess::apply_vertical_padding(&RgbImage::new(2000, 30), &cfg.global)
        .expect("2000x500 is within budget");
    assert_eq!((padded.dimensions(), pad), ((2000, 500), 235));
    // max_side_len square: short side >= 736 so no upscale, 2000 rounds to 1984.
    let tensor = det_preprocess(&RgbImage::new(2000, 2000), &cfg.det)
        .expect("1984x1984 is within budget")
        .expect("non-empty target");
    assert_eq!(tensor.shape(), &[1, 3, 1984, 1984]);
}

#[test]
fn rec_batch_over_budget_fails_before_building_the_tensor() {
    std::env::set_current_dir(PathBuf::from(REPO_ROOT)).expect("cwd = repo root (models/)");
    let session = Mutex::new(load_verified("rapidocr_rec").expect("verified rec model"));
    let chars = load_verified_chars().expect("verified rec chars");
    let cfg = RapidOcrConfig::default().rec;
    // 60000 x 4 crop: 1 x 48 x (48 * 15000) = 34,560,000 px.
    let crops = [RgbImage::new(60_000, 4)];
    let result = rec::recognize_crops(&session, &crops, &chars, &cfg);
    assert!(is_over_budget(&result), "{result:?}");
}

/// The 2000 x 1 / 2000 x 3 / 1 x 2000 uploads would need 2.7 GB to 12 GB
/// buffers; the engine reports `InvalidShape` and `run` returns no tokens.
#[test]
fn engine_returns_no_tokens_for_over_budget_extreme_aspect_uploads() {
    std::env::set_current_dir(PathBuf::from(REPO_ROOT)).expect("cwd = repo root (models/)");
    let engine = RapidOcrEngine::new().expect("load verified RapidOCR sessions");
    for (w, h) in [(2000, 1), (2000, 3), (1, 2000)] {
        let img = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
        let raw = engine.run_raw(&img);
        assert!(is_over_budget(&raw), "{w}x{h}: {raw:?}");
        assert!(engine.run(&img).is_empty(), "{w}x{h}");
    }
    let legit = engine.run_raw(&RgbImage::new(2000, 2000));
    assert_eq!(
        legit.ok(),
        Some(RapidOcrRawResult::default()),
        "blank 2000x2000"
    );
}

struct FailingBackend;

impl RapidOcrBackend for FailingBackend {
    fn run_raw(&self, _img: &RgbImage) -> Result<RapidOcrRawResult, RapidOcrError> {
        Err(RapidOcrError::Inference("simulated engine failure".into()))
    }
}

/// Panics on its first call while holding a `parking_lot::Mutex`, the lock
/// type the engine wraps each ONNX Runtime session in.
struct PanicOnceBackend {
    panicked: AtomicBool,
    session: Mutex<Vec<String>>,
}

impl RapidOcrBackend for PanicOnceBackend {
    fn run_raw(&self, _img: &RgbImage) -> Result<RapidOcrRawResult, RapidOcrError> {
        let mut guard = self.session.lock();
        assert!(
            self.panicked.swap(true, Ordering::SeqCst),
            "simulated panic inside engine lock"
        );
        guard.push("recovered".to_owned());
        Ok(RapidOcrRawResult {
            boxes: vec![[[10.0, 20.0], [110.0, 22.0], [110.0, 50.0], [10.0, 48.0]]],
            txts: vec!["MH12AB1234".to_owned()],
            scores: vec![0.97],
        })
    }
}

#[test]
fn engine_error_returns_empty_and_warmup_is_non_fatal() {
    let img = RgbImage::from_pixel(128, 64, Rgb([0, 0, 0]));
    assert!(run_rapidocr_inference_with(&img, &FailingBackend).is_empty());
    assert!(!warm_up_with(&FailingBackend));
}

#[test]
fn lock_is_usable_after_a_panic_inside_the_engine() {
    let backend = PanicOnceBackend {
        panicked: AtomicBool::new(false),
        session: Mutex::new(Vec::new()),
    };
    let img = RgbImage::from_pixel(128, 64, Rgb([128, 128, 128]));
    let first = catch_unwind(AssertUnwindSafe(|| {
        run_rapidocr_inference_with(&img, &backend)
    }));
    assert!(first.is_err(), "first call must panic");
    let tokens = run_rapidocr_inference_with(&img, &backend);
    assert_eq!(tokens.len(), 1);
    assert_eq!(tokens[0].text, "MH12AB1234");
    assert_eq!(tokens[0].bbox, Some([10, 20, 110, 50]));
    assert_eq!((tokens[0].cx, tokens[0].cy), (Some(60.0), Some(35.0)));
    assert_eq!(*backend.session.lock(), vec!["recovered".to_owned()]);
}

#[derive(Deserialize)]
struct GoldenRapidOcr {
    images: BTreeMap<String, GoldenImage>,
}

#[derive(Deserialize)]
struct GoldenImage {
    full: GoldenInput,
    vehicles: Vec<GoldenInput>,
}

#[derive(Deserialize)]
struct GoldenInput {
    #[serde(rename = "box")]
    crop_box: Option<[u32; 4]>,
    tokens: Vec<OcrToken>,
    retry: Option<GoldenRetry>,
}

#[derive(Deserialize)]
struct GoldenRetry {
    tokens: Vec<OcrToken>,
}

#[derive(Default)]
struct Stats {
    inputs: usize,
    text_ok: usize,
    full_ok: usize,
    misses: Vec<String>,
}

fn texts(tokens: &[OcrToken]) -> Vec<&str> {
    tokens.iter().map(|t| t.text.as_str()).collect()
}

fn token_within_tolerance(a: &OcrToken, e: &OcrToken) -> bool {
    let box_ok = match (a.bbox, e.bbox) {
        (Some(ab), Some(eb)) => ab
            .iter()
            .zip(eb)
            .all(|(x, y)| (x - y).abs() <= BOX_TOLERANCE_PX),
        (ab, eb) => ab == eb,
    };
    box_ok && (a.score - e.score).abs() <= SCORE_TOLERANCE
}

/// Compares one input: text list first, then boxes (+-3 px) and scores (+-0.03).
fn check_input(label: &str, actual: &[OcrToken], expected: &[OcrToken], stats: &mut Stats) {
    stats.inputs += 1;
    if texts(actual) != texts(expected) {
        stats.misses.push(format!(
            "{label}: text\n  expected {:?}\n  actual   {:?}",
            texts(expected),
            texts(actual)
        ));
        return;
    }
    stats.text_ok += 1;
    if let Some((a, e)) = actual
        .iter()
        .zip(expected)
        .find(|(a, e)| !token_within_tolerance(a, e))
    {
        stats.misses.push(format!(
            "{label}: token {:?} box {:?} (expected {:?}) score {:.5} (expected {:.5})",
            a.text, a.bbox, e.bbox, a.score, e.score
        ));
        return;
    }
    stats.full_ok += 1;
}

/// Engine output per input label (`N.jpg/full`, `N.jpg/vehicle[i]`, `.../retry`),
/// in golden order.
type Outputs = Vec<(String, Vec<OcrToken>)>;

/// One golden input: label, expected tokens, expected retry tokens if any.
type ExpectedInput<'a> = (String, &'a [OcrToken], Option<&'a [OcrToken]>);

fn load_golden(file: &str) -> GoldenRapidOcr {
    let raw = fs::read_to_string(format!("{GOLDEN_DIR}/{file}")).expect("read golden");
    let oracle: GoldenRapidOcr = serde_json::from_str(&raw).expect("parse golden");
    assert_eq!(oracle.images.len(), 57, "{file}");
    oracle
}

/// `(label, image, expected input)` for every input of `oracle`, retries included.
fn golden_inputs(oracle: &GoldenRapidOcr) -> Vec<ExpectedInput<'_>> {
    let mut out = Vec::new();
    for (name, entry) in &oracle.images {
        let all = std::iter::once((format!("{name}/full"), &entry.full)).chain(
            entry
                .vehicles
                .iter()
                .enumerate()
                .map(|(i, v)| (format!("{name}/vehicle[{i}]"), v)),
        );
        for (label, input) in all {
            let retry = input.retry.as_ref().map(|r| r.tokens.as_slice());
            out.push((label, input.tokens.as_slice(), retry));
        }
    }
    out
}

fn input_image(label: &str, oracle: &GoldenRapidOcr) -> RgbImage {
    let (name, which) = label.split_once('/').expect("label");
    let img = load_rgb_path(&PathBuf::from(REPO_ROOT).join("tests/images").join(name))
        .expect("load image");
    let Some(idx) = which
        .strip_prefix("vehicle[")
        .and_then(|r| r.strip_suffix(']'))
    else {
        return img;
    };
    let veh = &oracle.images[name].vehicles[idx.parse::<usize>().expect("vehicle index")];
    let [x1, y1, x2, y2] = veh.crop_box.expect("vehicle crop box");
    crop_imm(&img, x1, y1, x2 - x1, y2 - y1).to_image()
}

/// Runs the engine on every input of `oracle` (and its contrast retry).
fn run_engine(engine: &RapidOcrEngine, oracle: &GoldenRapidOcr) -> Outputs {
    let mut out = Outputs::new();
    for (label, _, retry) in golden_inputs(oracle) {
        let img = input_image(&label, oracle);
        out.push((label.clone(), engine.run(&img)));
        if retry.is_some() {
            let enhanced = enhance_contrast(&img).expect("enhance_contrast");
            out.push((format!("{label}/retry"), engine.run(&enhanced)));
        }
    }
    out
}

fn compare(outputs: &Outputs, oracle: &GoldenRapidOcr) -> Stats {
    let actual: BTreeMap<&str, &[OcrToken]> = outputs
        .iter()
        .map(|(l, t)| (l.as_str(), t.as_slice()))
        .collect();
    let mut stats = Stats::default();
    for (label, tokens, retry) in golden_inputs(oracle) {
        let expected = std::iter::once((label.clone(), tokens))
            .chain(retry.map(|r| (format!("{label}/retry"), r)));
        for (l, exp) in expected {
            let got = actual.get(l.as_str()).copied().unwrap_or_default();
            check_input(&l, got, exp, &mut stats);
        }
    }
    stats
}

fn report(name: &str, stats: &Stats) -> (f64, f64) {
    for miss in &stats.misses {
        println!("MISS[{name}] {miss}");
    }
    let rate = |n: usize| n as f64 / stats.inputs as f64;
    println!(
        "RapidOCR vs {name}: {} inputs; text lists exact {} ({:.2}%); text + box +-{BOX_TOLERANCE_PX}px + score +-{SCORE_TOLERANCE} {} ({:.2}%)",
        stats.inputs,
        stats.text_ok,
        rate(stats.text_ok) * 100.0,
        stats.full_ok,
        rate(stats.full_ok) * 100.0,
    );
    (rate(stats.text_ok), rate(stats.full_ok))
}

/// Judged against the ONNX Runtime f32 golden (`rapidocr_ort.json`): same
/// models and params as production, but reachable from `ort`. Production
/// (`rapidocr.json`, OpenVINO fp16 on ARM) is compared for the record only.
#[test]
fn golden_rapidocr_oracle_parity() {
    std::env::set_current_dir(PathBuf::from(REPO_ROOT)).expect("cwd = repo root (models/)");
    let engine = RapidOcrEngine::new().expect("load verified RapidOCR sessions");
    assert!(engine.warm_up(), "warm-up on a 64x128 frame must succeed");
    let ort_golden = load_golden("rapidocr_ort.json");
    let outputs = run_engine(&engine, &ort_golden);
    assert_eq!(outputs.len(), GOLDEN_INPUTS);

    let production = compare(&outputs, &load_golden("rapidocr.json"));
    report("rapidocr.json (OpenVINO fp16, not asserted)", &production);
    let ort = compare(&outputs, &ort_golden);
    let (text_rate, full_rate) = report("rapidocr_ort.json", &ort);
    assert_eq!(ort.inputs, GOLDEN_INPUTS);
    assert!(
        text_rate >= MIN_MATCH_RATE,
        "text lists exact below {MIN_MATCH_RATE}"
    );
    assert!(
        full_rate >= MIN_MATCH_RATE,
        "box/score tolerance below {MIN_MATCH_RATE}"
    );
}
