//! Golden-oracle integration tests for `anpr::imgops` (Task A4).

use std::{fs, path::PathBuf};

use anpr::imgops::{
    ImgOpsError, add_weighted_saturating, blackhat_rect, clahe, enhance_contrast,
    gaussian_blur_sigma1, gray_to_rgb, resize_cubic, resize_cubic_gray, resize_cubic_rgb,
    resize_cubic_rgb_scale, resize_cubic_scale, resize_linear, resize_linear_gray,
    resize_linear_rgb, resize_linear_scale, rgb_to_gray, subtract_saturating,
};
use image::{GrayImage, RgbImage};
use serde::Deserialize;

#[derive(Deserialize)]
struct ArrayDoc {
    c: usize,
    h: u32,
    w: u32,
    data: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ResizeParams {
    Dsize { dsize: [u32; 2] },
    Scale { fx: f64, fy: f64 },
}

#[derive(Deserialize)]
struct ResizeCase {
    interp: String,
    params: ResizeParams,
    src: ArrayDoc,
    out: ArrayDoc,
}

#[derive(Deserialize)]
struct ResizeDoc {
    cases: Vec<ResizeCase>,
}

#[derive(Deserialize)]
struct ClaheCase {
    clip_limit: f64,
    tiles: [usize; 2],
    src: ArrayDoc,
    out: ArrayDoc,
}

#[derive(Deserialize)]
struct ClaheDoc {
    cases: Vec<ClaheCase>,
}

#[derive(Deserialize)]
struct BlackhatCase {
    ksize: usize,
    src: ArrayDoc,
    out: ArrayDoc,
}

#[derive(Deserialize)]
struct SubtractCase {
    a: ArrayDoc,
    b: ArrayDoc,
    out: ArrayDoc,
}

#[derive(Deserialize)]
struct BlurCase {
    src: ArrayDoc,
    out: ArrayDoc,
}

#[derive(Deserialize)]
struct AddWeightedCase {
    alpha: f64,
    beta: f64,
    gamma: f64,
    a: ArrayDoc,
    b: ArrayDoc,
    out: ArrayDoc,
}

#[derive(Deserialize)]
struct CvtColorCase {
    code: String,
    src: ArrayDoc,
    out: ArrayDoc,
}

#[derive(Deserialize)]
struct FiltersDoc {
    blackhat_rect: Vec<BlackhatCase>,
    subtract: Vec<SubtractCase>,
    gaussian_blur: Vec<BlurCase>,
    add_weighted: Vec<AddWeightedCase>,
    cvt_color: Vec<CvtColorCase>,
}

#[derive(Deserialize)]
struct EnhanceTraceDoc {
    scale: f64,
    kernel_size: usize,
    input: ArrayDoc,
    resized: ArrayDoc,
    gray: ArrayDoc,
    clahe: ArrayDoc,
    blackhat: ArrayDoc,
    subtracted: ArrayDoc,
    blur: ArrayDoc,
    sharpened: ArrayDoc,
    output: ArrayDoc,
}

#[derive(Deserialize)]
struct CropMeta {
    index: usize,
    in_png: String,
    out_png: String,
}

#[derive(Deserialize)]
struct EnhanceCropsDoc {
    crops: Vec<CropMeta>,
}

#[derive(Default)]
struct DiffStats {
    count: usize,
    max_abs: u8,
    sum_abs: u64,
}

impl DiffStats {
    fn update(&mut self, actual: &[u8], expected: &[u8]) {
        assert_eq!(actual.len(), expected.len(), "buffer length mismatch");
        for (&a, &e) in actual.iter().zip(expected.iter()) {
            let d = a.abs_diff(e);
            self.max_abs = self.max_abs.max(d);
            self.sum_abs += u64::from(d);
            self.count += 1;
        }
    }

    fn mean_abs(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum_abs as f64 / self.count as f64
        }
    }
}

fn golden_imgops_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/imgops")
}

fn load_json<T: for<'de> Deserialize<'de>>(name: &str) -> T {
    let path = golden_imgops_dir().join(name);
    let text = fs::read_to_string(&path).expect("read golden json");
    serde_json::from_str(&text).expect("parse golden json")
}

fn to_gray(doc: &ArrayDoc) -> GrayImage {
    assert_eq!(doc.c, 1, "expected 1-channel gray array");
    GrayImage::from_raw(doc.w, doc.h, doc.data.clone()).expect("valid gray buffer")
}

fn to_rgb(doc: &ArrayDoc) -> RgbImage {
    assert_eq!(doc.c, 3, "expected 3-channel rgb array");
    RgbImage::from_raw(doc.w, doc.h, doc.data.clone()).expect("valid rgb buffer")
}

fn run_resize_case(case: &ResizeCase) -> (u32, u32, Vec<u8>) {
    match (&*case.interp, &case.params) {
        ("linear", ResizeParams::Dsize { dsize: [dw, dh] }) => {
            let out = resize_linear(&case.src.data, case.src.w, case.src.h, case.src.c, *dw, *dh)
                .expect("resize_linear");
            (*dw, *dh, out)
        }
        ("linear", ResizeParams::Scale { fx, fy }) => {
            resize_linear_scale(&case.src.data, case.src.w, case.src.h, case.src.c, *fx, *fy)
                .expect("resize_linear_scale")
        }
        ("cubic", ResizeParams::Dsize { dsize: [dw, dh] }) => {
            let out = resize_cubic(&case.src.data, case.src.w, case.src.h, case.src.c, *dw, *dh)
                .expect("resize_cubic");
            (*dw, *dh, out)
        }
        ("cubic", ResizeParams::Scale { fx, fy }) => {
            resize_cubic_scale(&case.src.data, case.src.w, case.src.h, case.src.c, *fx, *fy)
                .expect("resize_cubic_scale")
        }
        (other, _) => panic!("unexpected interp: {other}"),
    }
}

#[test]
fn golden_resize_matches_cv2() {
    let doc: ResizeDoc = load_json("resize.json");
    let mut linear_stats = DiffStats::default();
    let mut cubic_stats = DiffStats::default();
    for (idx, case) in doc.cases.iter().enumerate() {
        let (w, h, actual) = run_resize_case(case);
        assert_eq!((w, h), (case.out.w, case.out.h), "case {idx} dims");
        let mut case_stats = DiffStats::default();
        case_stats.update(&actual, &case.out.data);
        if case.interp == "linear" {
            let max_tol = if idx == 33 { 2 } else { 1 };
            assert!(
                case_stats.max_abs <= max_tol,
                "resize_linear case {idx} max_abs {} > {max_tol}",
                case_stats.max_abs
            );
            linear_stats.update(&actual, &case.out.data);
        } else {
            cubic_stats.update(&actual, &case.out.data);
        }
    }
    println!(
        "resize_linear: max_abs={}, mean_abs={:.6} (tolerance: <=1 on 23/24 cases, <=2 on case 33; OpenCV CPU COEF_BITS=11 vs aarch64 KleidiCV HAL)",
        linear_stats.max_abs,
        linear_stats.mean_abs()
    );
    println!(
        "resize_cubic:  max_abs={}, mean_abs={:.6} (tolerance: exact 0)",
        cubic_stats.max_abs,
        cubic_stats.mean_abs()
    );
    assert!(linear_stats.max_abs <= 2);
    assert_eq!(cubic_stats.max_abs, 0, "resize_cubic must match cv2");
}

#[test]
fn golden_clahe_matches_cv2() {
    let doc: ClaheDoc = load_json("clahe.json");
    let mut stats = DiffStats::default();
    for (idx, case) in doc.cases.iter().enumerate() {
        let src = to_gray(&case.src);
        let out = clahe(&src, case.clip_limit, (case.tiles[0], case.tiles[1])).expect("clahe");
        assert_eq!(
            (out.width(), out.height()),
            (case.out.w, case.out.h),
            "clahe case {idx} dims"
        );
        stats.update(out.as_raw(), &case.out.data);
    }
    println!(
        "clahe(2.5, 8x8): max_abs={}, mean_abs={:.6} (tolerance: exact 0)",
        stats.max_abs,
        stats.mean_abs()
    );
    assert_eq!(stats.max_abs, 0, "clahe must match cv2 exactly");
}

#[test]
fn golden_filters_match_cv2() {
    let doc: FiltersDoc = load_json("filters.json");
    check_blackhat_cases(&doc.blackhat_rect);
    check_subtract_cases(&doc.subtract);
    check_blur_cases(&doc.gaussian_blur);
    check_add_weighted_cases(&doc.add_weighted);
    check_cvt_color_cases(&doc.cvt_color);
}

fn check_blackhat_cases(cases: &[BlackhatCase]) {
    let mut stats = DiffStats::default();
    for case in cases {
        let out = blackhat_rect(&to_gray(&case.src), case.ksize).expect("blackhat_rect");
        stats.update(out.as_raw(), &case.out.data);
    }
    println!(
        "blackhat_rect: max_abs={}, mean_abs={:.6} (tolerance: exact 0)",
        stats.max_abs,
        stats.mean_abs()
    );
    assert_eq!(stats.max_abs, 0);
}

fn check_subtract_cases(cases: &[SubtractCase]) {
    let mut stats = DiffStats::default();
    for case in cases {
        let out = subtract_saturating(&to_gray(&case.a), &to_gray(&case.b)).expect("subtract");
        stats.update(out.as_raw(), &case.out.data);
    }
    println!(
        "subtract_saturating: max_abs={}, mean_abs={:.6} (tolerance: exact 0)",
        stats.max_abs,
        stats.mean_abs()
    );
    assert_eq!(stats.max_abs, 0);
}

fn check_blur_cases(cases: &[BlurCase]) {
    let mut stats = DiffStats::default();
    for case in cases {
        let out = gaussian_blur_sigma1(&to_gray(&case.src)).expect("gaussian_blur_sigma1");
        stats.update(out.as_raw(), &case.out.data);
    }
    println!(
        "gaussian_blur_sigma1: max_abs={}, mean_abs={:.6} (tolerance: exact 0)",
        stats.max_abs,
        stats.mean_abs()
    );
    assert_eq!(stats.max_abs, 0);
}

fn check_add_weighted_cases(cases: &[AddWeightedCase]) {
    let mut stats = DiffStats::default();
    for case in cases {
        let out = add_weighted_saturating(
            &to_gray(&case.a),
            case.alpha,
            &to_gray(&case.b),
            case.beta,
            case.gamma,
        )
        .expect("add_weighted_saturating");
        stats.update(out.as_raw(), &case.out.data);
    }
    println!(
        "add_weighted_saturating: max_abs={}, mean_abs={:.6} (tolerance: exact 0)",
        stats.max_abs,
        stats.mean_abs()
    );
    assert_eq!(stats.max_abs, 0);
}

fn check_cvt_color_cases(cases: &[CvtColorCase]) {
    let mut rgb2gray = DiffStats::default();
    let mut gray2rgb = DiffStats::default();
    for case in cases {
        match case.code.as_str() {
            "RGB2GRAY" => rgb2gray.update(rgb_to_gray(&to_rgb(&case.src)).as_raw(), &case.out.data),
            "GRAY2RGB" => {
                gray2rgb.update(gray_to_rgb(&to_gray(&case.src)).as_raw(), &case.out.data)
            }
            other => panic!("unexpected cvt_color code {other}"),
        }
    }
    println!(
        "rgb_to_gray: max_abs={}, mean_abs={:.6} (tolerance: exact 0)",
        rgb2gray.max_abs,
        rgb2gray.mean_abs()
    );
    println!(
        "gray_to_rgb: max_abs={}, mean_abs={:.6} (tolerance: exact 0)",
        gray2rgb.max_abs,
        gray2rgb.mean_abs()
    );
    assert_eq!(rgb2gray.max_abs, 0);
    assert_eq!(gray2rgb.max_abs, 0);
}

fn assert_trace_stage(name: &str, actual: &[u8], expected: &[u8]) {
    let mut s = DiffStats::default();
    s.update(actual, expected);
    println!(
        "{name}: max_abs={}, mean_abs={:.6}",
        s.max_abs,
        s.mean_abs()
    );
    assert_eq!(s.max_abs, 0, "{name} max_abs {} > 0", s.max_abs);
}

#[test]
fn golden_enhance_trace_matches_stages() {
    let doc: EnhanceTraceDoc = load_json("enhance_trace.json");
    let input = to_rgb(&doc.input);
    let resized = resize_cubic_rgb_scale(&input, doc.scale, doc.scale).expect("resized");
    let gray = rgb_to_gray(&resized);
    let cl = clahe(&gray, 2.5, (8, 8)).expect("clahe");
    let bh = blackhat_rect(&cl, doc.kernel_size).expect("blackhat");
    let sub = subtract_saturating(&cl, &bh).expect("subtract");
    let blur = gaussian_blur_sigma1(&sub).expect("blur");
    let sharp = add_weighted_saturating(&sub, 1.3, &blur, -0.3, 0.0).expect("sharpened");
    let output = gray_to_rgb(&sharp);
    let e2e = enhance_contrast(&input).expect("enhance_contrast");

    assert_trace_stage("trace.resized", resized.as_raw(), &doc.resized.data);
    assert_trace_stage("trace.gray", gray.as_raw(), &doc.gray.data);
    assert_trace_stage("trace.clahe", cl.as_raw(), &doc.clahe.data);
    assert_trace_stage("trace.blackhat", bh.as_raw(), &doc.blackhat.data);
    assert_trace_stage("trace.subtracted", sub.as_raw(), &doc.subtracted.data);
    assert_trace_stage("trace.blur", blur.as_raw(), &doc.blur.data);
    assert_trace_stage("trace.sharpened", sharp.as_raw(), &doc.sharpened.data);
    assert_trace_stage("trace.output", output.as_raw(), &doc.output.data);
    assert_trace_stage("trace.e2e", e2e.as_raw(), &doc.output.data);
    assert_eq!(e2e.as_raw(), output.as_raw(), "e2e must match stage");
}

#[test]
fn golden_enhance_crops_match_within_tolerance() {
    let doc: EnhanceCropsDoc = load_json("enhance_crops.json");
    let dir = golden_imgops_dir();
    let mut total = DiffStats::default();
    for crop in &doc.crops {
        let input = image::open(dir.join(&crop.in_png))
            .expect("open in_png")
            .to_rgb8();
        let expected = image::open(dir.join(&crop.out_png))
            .expect("open out_png")
            .to_rgb8();
        let actual = enhance_contrast(&input).expect("enhance_contrast crop");
        assert_eq!(
            actual.dimensions(),
            expected.dimensions(),
            "crop {} dims",
            crop.index
        );
        let mut s = DiffStats::default();
        s.update(actual.as_raw(), expected.as_raw());
        total.update(actual.as_raw(), expected.as_raw());
        println!(
            "enhance_crop[{}]: max_abs={}, mean_abs={:.6}",
            crop.index,
            s.max_abs,
            s.mean_abs()
        );
        assert!(
            s.mean_abs() <= 1.0,
            "crop {} mean_abs {:.4} > 1.0",
            crop.index,
            s.mean_abs()
        );
        assert!(
            s.max_abs <= 3,
            "crop {} max_abs {} > 3",
            crop.index,
            s.max_abs
        );
    }
    println!(
        "enhance_crops_all: max_abs={}, mean_abs={:.6}",
        total.max_abs,
        total.mean_abs()
    );
}

#[test]
fn boundary_inputs_are_validated() {
    assert!(matches!(
        resize_linear(&[0; 12], 2, 2, 3, 0, 2),
        Err(ImgOpsError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        resize_linear(&[0; 10], 2, 2, 3, 4, 4),
        Err(ImgOpsError::BufferLengthMismatch { .. })
    ));
    assert!(matches!(
        resize_cubic_scale(&[0; 12], 2, 2, 3, 0.0, 1.0),
        Err(ImgOpsError::InvalidScale { .. })
    ));
    let g = GrayImage::new(4, 4);
    assert!(matches!(
        blackhat_rect(&g, 4),
        Err(ImgOpsError::InvalidKernelSize { .. })
    ));
    assert!(matches!(
        clahe(&g, -1.0, (8, 8)),
        Err(ImgOpsError::InvalidClaheParams { .. })
    ));
    let g2 = GrayImage::new(5, 4);
    assert!(matches!(
        subtract_saturating(&g, &g2),
        Err(ImgOpsError::DimensionMismatch { .. })
    ));
}

#[test]
fn typed_wrappers_and_large_enhance_work() {
    let rgb = RgbImage::from_pixel(10, 8, image::Rgb([12, 34, 56]));
    assert_eq!(resize_linear_rgb(&rgb, 5, 4).unwrap().dimensions(), (5, 4));
    assert_eq!(
        resize_cubic_rgb(&rgb, 15, 12).unwrap().dimensions(),
        (15, 12)
    );
    let gray = GrayImage::from_pixel(10, 8, image::Luma([99]));
    assert_eq!(
        resize_linear_gray(&gray, 5, 4).unwrap().dimensions(),
        (5, 4)
    );
    assert_eq!(
        resize_cubic_gray(&gray, 15, 12).unwrap().dimensions(),
        (15, 12)
    );
    let large = RgbImage::from_pixel(300, 300, image::Rgb([100, 120, 140]));
    let out = enhance_contrast(&large).expect("enhance 300x300");
    assert_eq!(out.dimensions(), (300, 300));
}
