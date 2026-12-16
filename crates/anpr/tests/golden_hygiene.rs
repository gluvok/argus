//! Hygiene of `tests/golden/`: the recorded oracles stay small, complete, and
//! free of real secrets. B0 adds Hermes goldens under its own crate and reuses
//! the same allow-lists.

use std::{
    fs,
    path::{Path, PathBuf},
};

use regex::Regex;

const GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden");
const MAX_TOTAL_BYTES: u64 = 6_000_000;
const RECOGNIZE_COUNT: usize = 57;
const TEXT_EXTENSIONS: [&str; 3] = ["json", "md", "txt"];
const REQUIRED_FILES: [&str; 16] = [
    "README.md",
    "decode.json",
    "detections.json",
    "fast_alpr.json",
    "rapidocr.json",
    "rapidocr_ort.json",
    "plate_rules_corpus.json",
    "models.json",
    "rapidocr_rec_chars.json",
    "fixtures/exif6.jpg",
    "fixtures/exif6.json",
    "imgops/resize.json",
    "imgops/resize_real.json",
    "imgops/clahe.json",
    "imgops/filters.json",
    "imgops/enhance_crops.json",
];

/// Values that may follow a secret-looking key because they are documented test
/// fixtures, never real credentials (Hermes `conftest` env, hotspot defaults).
const ALLOWED_VALUES: [&str; 6] = [
    "",
    "null",
    "test-device-key",
    "test-superadmin-pass",
    "test-hotspot-pass",
    "hermes",
];

/// Credential-bearing assignments: `KEY: "value"` / `KEY=value`, any casing.
const KEY_PATTERN: &str = r#"(?i)\b(device_key|superadmin_pass|hotspot_pass|password|passwd|passphrase|psk|secret|api[_-]?key|x-api-key|x-admin-secret|auth_token|ssid|wifi_ssid)\b"?\s*[:=]\s*"?([^",\s}\]]*)"#;
/// Token shapes that are credentials regardless of the key next to them.
const TOKEN_PATTERN: &str = r"AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----";
/// `scheme://user:password@host` userinfo.
const USERINFO_PATTERN: &str = r#"[a-z][a-z0-9+.-]*://[^/\s:@"]+:[^/\s@"]+@"#;

fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("golden dir is readable") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            walk(&path, found);
        } else {
            found.push(path);
        }
    }
}

fn golden_files() -> Vec<PathBuf> {
    let mut found = Vec::new();
    walk(Path::new(GOLDEN), &mut found);
    found.sort();
    found
}

/// Findings (as short descriptions) for one text; empty when it is clean.
fn scan_text(text: &str) -> Vec<String> {
    let key = Regex::new(KEY_PATTERN).expect("key pattern");
    let token = Regex::new(TOKEN_PATTERN).expect("token pattern");
    let userinfo = Regex::new(USERINFO_PATTERN).expect("userinfo pattern");
    let mut findings = Vec::new();
    for caps in key.captures_iter(text) {
        let value = caps.get(2).map_or("", |m| m.as_str());
        if !ALLOWED_VALUES.contains(&value) {
            findings.push(format!("{} assigned a non-test value", &caps[1]));
        }
    }
    if let Some(hit) = token.find(text) {
        findings.push(format!("credential-shaped token at byte {}", hit.start()));
    }
    if let Some(hit) = userinfo.find(text) {
        findings.push(format!(
            "URL with embedded credentials at byte {}",
            hit.start()
        ));
    }
    findings
}

fn is_text_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| TEXT_EXTENSIONS.contains(&ext))
}

#[test]
fn golden_dir_stays_within_the_size_budget() {
    let files = golden_files();
    assert!(!files.is_empty(), "no golden files under {GOLDEN}");
    let total: u64 = files
        .iter()
        .map(|path| fs::metadata(path).expect("file metadata").len())
        .sum();
    assert!(
        total <= MAX_TOTAL_BYTES,
        "golden dir is {total} bytes, budget is {MAX_TOTAL_BYTES}"
    );
}

#[test]
fn golden_dir_is_complete() {
    let root = Path::new(GOLDEN);
    for required in REQUIRED_FILES {
        assert!(
            root.join(required).is_file(),
            "missing golden file {required}"
        );
    }
    let recognize: Vec<_> = fs::read_dir(root.join("recognize"))
        .expect("recognize dir")
        .map(|entry| entry.expect("dir entry").file_name())
        .collect();
    assert_eq!(recognize.len(), RECOGNIZE_COUNT, "recognize/ file count");
    for n in 1..=RECOGNIZE_COUNT {
        assert!(
            root.join(format!("recognize/{n}.json")).is_file(),
            "missing recognize/{n}.json"
        );
    }
}

#[test]
fn golden_text_has_no_real_secrets() {
    let mut scanned = 0;
    for path in golden_files().iter().filter(|path| is_text_file(path)) {
        let text = fs::read_to_string(path).expect("golden text is UTF-8");
        let findings = scan_text(&text);
        assert!(findings.is_empty(), "{}: {findings:?}", path.display());
        scanned += 1;
    }
    assert!(
        scanned > RECOGNIZE_COUNT,
        "scanned only {scanned} text files"
    );
}

#[test]
fn scanner_flags_planted_secrets_and_accepts_test_values() {
    let planted = [
        r#"{"DEVICE_KEY": "k9f3-real-device-key"}"#,
        "password=hunter2",
        r#"{"wifi_ssid": "HomeNetwork-5G"}"#,
        r#""x-api-key": "abcdef123456""#,
        "rtsp://admin:s3cret@10.0.0.5/stream",
        "AKIAABCDEFGHIJKLMNOP",
        "-----BEGIN RSA PRIVATE KEY-----",
    ];
    for text in planted {
        assert!(!scan_text(text).is_empty(), "scanner missed: {text}");
    }
    let clean = [
        r#"{"DEVICE_KEY": "test-device-key", "ssid": "hermes", "tokens": []}"#,
        r#"{"sha256": "0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6"}"#,
        "https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/x.onnx",
    ];
    for text in clean {
        assert!(scan_text(text).is_empty(), "scanner flagged: {text}");
    }
}
