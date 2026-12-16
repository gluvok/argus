//! Golden-oracle integration tests for `anpr::imgops` (Tasks A4, X3).

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::PathBuf,
};

use anpr::image_input::decode_image;
use anpr::imgops::{ChannelOrder, resize_linear_rgb_ordered, swap_rb};
use anpr::imgops::{
    ImgOpsError, add_weighted_saturating, blackhat_rect, clahe, enhance_contrast,
    gaussian_blur_sigma1, gray_to_rgb, resize_cubic, resize_cubic_gray, resize_cubic_rgb,
    resize_cubic_rgb_scale, resize_cubic_scale, resize_linear, resize_linear_gray,
    resize_linear_rgb, resize_linear_scale, rgb_to_gray, subtract_saturating,
};
use image::{GrayImage, RgbImage};
use serde::Deserialize;
use sha2::{Digest, Sha256};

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
        assert_eq!(
            case_stats.max_abs, 0,
            "resize_{} case {idx} max_abs {}",
            case.interp, case_stats.max_abs
        );
        if case.interp == "linear" {
            linear_stats.update(&actual, &case.out.data);
        } else {
            cubic_stats.update(&actual, &case.out.data);
        }
    }
    println!(
        "resize_linear: max_abs={}, mean_abs={:.6} (tolerance: exact 0)",
        linear_stats.max_abs,
        linear_stats.mean_abs()
    );
    println!(
        "resize_cubic:  max_abs={}, mean_abs={:.6} (tolerance: exact 0)",
        cubic_stats.max_abs,
        cubic_stats.mean_abs()
    );
    assert_eq!(linear_stats.max_abs, 0, "resize_linear must match cv2");
    assert_eq!(cubic_stats.max_abs, 0, "resize_cubic must match cv2");
}

#[derive(Deserialize)]
struct RealStage {
    order: String,
}

#[derive(Deserialize)]
struct RealSource {
    id: String,
    image: String,
    region: [u32; 4],
    size: [u32; 2],
    rgb_sha256: String,
    green_sha256: String,
}

#[derive(Deserialize)]
struct RealCase {
    stage: String,
    src: String,
    ch: usize,
    interp: String,
    dsize: [u32; 2],
    out_sha256: String,
    fx: Option<String>,
}

#[derive(Deserialize)]
struct ResizeRealDoc {
    stages: BTreeMap<String, RealStage>,
    sources: Vec<RealSource>,
    cases: Vec<RealCase>,
}

/// One replayed source region: its pixels in RGB order and its G plane.
struct RealPixels {
    w: u32,
    h: u32,
    rgb: Vec<u8>,
    green: Vec<u8>,
}

const RESIZE_REAL_CASES: usize = 3032;

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// Decodes `tests/images/<name>` the way production does (Pillow-identical, EXIF applied).
fn decode_corpus_image(name: &str) -> RgbImage {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/images")
        .join(name);
    let bytes = fs::read(path).expect("read corpus image");
    decode_image(&bytes, None).expect("decode corpus image")
}

/// Cuts every source region and checks it against the recorded `rgb_sha256` / `green_sha256`.
fn real_sources(doc: &ResizeRealDoc) -> HashMap<String, RealPixels> {
    let mut frames: HashMap<String, RgbImage> = HashMap::new();
    let mut out = HashMap::new();
    for s in &doc.sources {
        let frame = frames
            .entry(s.image.clone())
            .or_insert_with(|| decode_corpus_image(&s.image));
        let [x1, y1, x2, y2] = s.region;
        let crop = image::imageops::crop_imm(frame, x1, y1, x2 - x1, y2 - y1).to_image();
        assert_eq!([crop.width(), crop.height()], s.size, "{} size", s.id);
        let rgb = crop.into_raw();
        let green: Vec<u8> = rgb.as_chunks::<3>().0.iter().map(|p| p[1]).collect();
        assert_eq!(sha256_hex(&rgb), s.rgb_sha256, "{} rgb_sha256", s.id);
        assert_eq!(sha256_hex(&green), s.green_sha256, "{} green_sha256", s.id);
        let [w, h] = s.size;
        out.insert(s.id.clone(), RealPixels { w, h, rgb, green });
    }
    out
}

/// Replays one case exactly as the recorder called cv2; returns whether the sha256 matches.
fn replay_real_case(doc: &ResizeRealDoc, px: &RealPixels, case: &RealCase) -> bool {
    let order = &doc.stages[&case.stage].order;
    let src = match (case.ch, order.as_str()) {
        (1, _) => px.green.clone(),
        (3, "rgb") => px.rgb.clone(),
        (3, "bgr") => swap_rb(&px.rgb),
        other => panic!("unexpected channels/order {other:?}"),
    };
    let [dw, dh] = case.dsize;
    let out = match (case.interp.as_str(), &case.fx) {
        ("linear", None) => resize_linear(&src, px.w, px.h, case.ch, dw, dh),
        ("cubic", None) => resize_cubic(&src, px.w, px.h, case.ch, dw, dh),
        (interp, Some(fx)) => {
            let fx: f64 = fx.parse().expect("fx repr");
            let scaled = if interp == "linear" {
                resize_linear_scale(&src, px.w, px.h, case.ch, fx, fx)
            } else {
                resize_cubic_scale(&src, px.w, px.h, case.ch, fx, fx)
            };
            scaled.map(|(w, h, data)| {
                assert_eq!([w, h], case.dsize, "fx dsize");
                data
            })
        }
        (other, _) => panic!("unexpected interp {other}"),
    }
    .expect("resize");
    sha256_hex(&out) == case.out_sha256
}

type StageKey = (String, usize, String);

/// Replays every case on all cores; returns per (stage, channels, interp) `(matched, total)`.
fn replay_all_real(
    doc: &ResizeRealDoc,
    pixels: &HashMap<String, RealPixels>,
) -> BTreeMap<StageKey, (usize, usize)> {
    let results = par_map(&doc.cases, |c| {
        let key = (c.stage.clone(), c.ch, c.interp.clone());
        (key, replay_real_case(doc, &pixels[&c.src], c))
    });
    let mut table: BTreeMap<StageKey, (usize, usize)> = BTreeMap::new();
    for (key, ok) in results {
        let entry = table.entry(key).or_default();
        entry.0 += usize::from(ok);
        entry.1 += 1;
    }
    table
}

#[test]
fn golden_resize_real_matches_cv2_bit_exact() {
    let doc: ResizeRealDoc = load_json("resize_real.json");
    assert_eq!(doc.cases.len(), RESIZE_REAL_CASES);
    let pixels = real_sources(&doc);
    let table = replay_all_real(&doc, &pixels);
    println!("resize_real stage            ch interp  matched/total");
    for ((stage, ch, interp), (ok, total)) in &table {
        println!("resize_real {stage:<16} {ch}  {interp:<6}  {ok}/{total}");
    }
    let matched: usize = table.values().map(|v| v.0).sum();
    let total: usize = table.values().map(|v| v.1).sum();
    println!("resize_real all: {matched}/{total} out_sha256 exact");
    assert_eq!(total, RESIZE_REAL_CASES);
    assert_eq!(matched, RESIZE_REAL_CASES, "resize_real sha256 mismatches");
}

/// Runs `f` over `items` on all cores, keeping the input order.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = items.len().div_ceil(workers).max(1);
    std::thread::scope(|scope| {
        let f = &f;
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|part| scope.spawn(move || part.iter().map(f).collect::<Vec<_>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("worker"))
            .collect()
    })
}

/// `resize_linear_rgb_ordered(.., Bgr)` reproduces the letterboxes cv2 computed on the BGR
/// buffer (YOLO 640, Fast-ALPR 608). Resizing the RGB buffer as stored misses some of them:
/// cv2 5.1 aarch64 (KleidiCV) is lane-order dependent, so BGR callers must ask for `Bgr`.
#[test]
fn golden_letterbox_linear_needs_bgr_order() {
    let doc: ResizeRealDoc = load_json("resize_real.json");
    let pixels = real_sources(&doc);
    let cases: Vec<&RealCase> = doc
        .cases
        .iter()
        .filter(|c| c.stage.starts_with("letterbox") && c.ch == 3 && c.interp == "linear")
        .collect();
    assert_eq!(cases.len(), 57 + 115);
    let hits = par_map(&cases, |case| {
        let px = &pixels[&case.src];
        let rgb = RgbImage::from_raw(px.w, px.h, px.rgb.clone()).expect("rgb source");
        let [dw, dh] = case.dsize;
        [ChannelOrder::Bgr, ChannelOrder::Rgb].map(|order| {
            let out = resize_linear_rgb_ordered(&rgb, dw, dh, order).expect("ordered resize");
            assert_eq!(out.dimensions(), (dw, dh));
            sha256_hex(&swap_rb(out.as_raw())) == case.out_sha256
        })
    });
    let bgr_ok = hits.iter().filter(|h| h[0]).count();
    let rgb_ok = hits.iter().filter(|h| h[1]).count();
    println!(
        "letterbox640+608 linear 3ch: Bgr order {bgr_ok}/{n} exact, Rgb order {rgb_ok}/{n} exact",
        n = cases.len()
    );
    assert_eq!(
        bgr_ok,
        cases.len(),
        "Bgr order must match cv2 on the BGR buffer"
    );
    assert!(
        rgb_ok < cases.len(),
        "RGB order must miss some BGR letterboxes"
    );
}

/// `cv2.resize(src, None, fx=0.5, fy=0.5)` and the same call with the resulting `dsize`, hashed
/// from cv2 5.1 aarch64 single-thread in the oracle image. Odd sides make the fx form reach
/// OpenCV's INTER_AREA 2x2 kernel (clipped edge blocks round `sum / count` half to even) when
/// KleidiCV declines; the dsize form is a plain linear resize. Sources follow
/// `(37x + 101y + 59c + 7xy) mod 256`. Columns: w, h, ch, cv2 dsize, fx sha256, dsize sha256.
/// `(w, h, channels, cv2 dsize, fx sha256, dsize sha256)`.
type HalfScaleCase = (u32, u32, usize, (u32, u32), &'static str, &'static str);

const HALF_SCALE_CASES: [HalfScaleCase; 10] = [
    (
        15,
        7,
        1,
        (8, 4),
        "23c5a666097aa1556fbb8352ec334b0a7e98f3436b6a06a6d13239071785e95f",
        "afbad4b0bd1ba2e364bd5ec75d5f5be72c3a273b55353eeeb307b524f93752f3",
    ),
    (
        7,
        15,
        1,
        (4, 8),
        "85e597780b39179b03b677e05b1e0c90d5ffa3c1a9ade606452bb81ea5940623",
        "d39412385817936d46dcd63bdfc0a4bb4837d282c35b77cc9960ad9f0647635f",
    ),
    (
        11,
        48,
        1,
        (6, 24),
        "adc780c4085968da50e033fa71203bea5dc19812e2e39a2c7504ddfefed2b5f1",
        "6581c70932aab2be98b4005f67d97ee10d00f81e6d3f127073729659ee80ff73",
    ),
    (
        100,
        3,
        1,
        (50, 2),
        "b1ddc44170a8ddbf9849fdc57cdeee350595d3383a0886410b89fd3ff4915c5b",
        "b1ddc44170a8ddbf9849fdc57cdeee350595d3383a0886410b89fd3ff4915c5b",
    ),
    (
        3,
        3,
        1,
        (2, 2),
        "a2eff19fc90318e2ca78675587d99f8dd3dfcf297419c0bb9bae753de95b6d4d",
        "0e7886915e7fb5d86921e9132c24b9b6d57b0e8f805924b2027869e2dbc3d874",
    ),
    (
        101,
        49,
        1,
        (50, 24),
        "76c3d4b9e94c7a5d2d848f2ac7a4bb6669a6f05ac31ac13549e38212bd8132d5",
        "76c3d4b9e94c7a5d2d848f2ac7a4bb6669a6f05ac31ac13549e38212bd8132d5",
    ),
    (
        15,
        7,
        3,
        (8, 4),
        "d8dcc47d36f094509d5ffe0b020d312e0e8d45a4e767aa215476a814cd974463",
        "d8dcc47d36f094509d5ffe0b020d312e0e8d45a4e767aa215476a814cd974463",
    ),
    (
        4,
        15,
        3,
        (2, 8),
        "88921ec905a68dfdbd47e81ff28eabaf47f703649bc2089761f40cf691c7e032",
        "73eed66dd2601cb1b2c0da37661fae2268c9e5259979fa1ae4031a5ef034af1b",
    ),
    (
        3,
        100,
        3,
        (2, 50),
        "49d5a34289b8e32a109af9f5b2f23f5607868d28310fd38e1db4da9573bf07b2",
        "c0083d0d94a97577bf33b818e823c75ad87df80c47e8d63dfa2cb2598e492cc8",
    ),
    (
        101,
        49,
        3,
        (50, 24),
        "0f2033a16103943428a5efd1599620257f2d4f43858022ed70575f14d4fd8672",
        "0f2033a16103943428a5efd1599620257f2d4f43858022ed70575f14d4fd8672",
    ),
];

fn pattern_image(w: u32, h: u32, ch: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w as usize * h as usize * ch);
    for y in 0..h as usize {
        for x in 0..w as usize {
            for c in 0..ch {
                out.push(((37 * x + 101 * y + 59 * c + 7 * x * y) % 256) as u8);
            }
        }
    }
    out
}

#[test]
fn cv2_half_scale_odd_sides_match_fx_and_dsize_forms() {
    for (w, h, ch, (dw, dh), fx_sha, dsize_sha) in HALF_SCALE_CASES {
        let src = pattern_image(w, h, ch);
        let (sw, sh, by_fx) = resize_linear_scale(&src, w, h, ch, 0.5, 0.5).expect("fx resize");
        assert_eq!((sw, sh), (dw, dh), "{w}x{h}x{ch} fx dsize");
        assert_eq!(sha256_hex(&by_fx), fx_sha, "{w}x{h}x{ch} fx=0.5");
        let by_dsize = resize_linear(&src, w, h, ch, dw, dh).expect("dsize resize");
        assert_eq!(sha256_hex(&by_dsize), dsize_sha, "{w}x{h}x{ch} dsize");
    }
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
