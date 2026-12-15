use std::{fs, path::Path};

use super::{ManifestError, ModelError, load_verified_in, manifest::Manifest};

const REPO_MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/yolo26n.onnx");
const EMBEDDED_MANIFEST: &str = include_str!("../../../../models/manifest.toml");
const MODEL_NAME: &str = "yolo26n";
const MODEL_FILE: &str = "yolo26n.onnx";

fn copy_model_into(dir: &Path) -> Vec<u8> {
    let bytes = fs::read(REPO_MODEL).expect("committed model is readable");
    fs::write(dir.join(MODEL_FILE), &bytes).expect("temp copy written");
    bytes
}

#[test]
fn intact_copy_loads_and_exposes_images_input() {
    let dir = tempfile::tempdir().expect("temp dir");
    copy_model_into(dir.path());

    let session = load_verified_in(dir.path(), MODEL_NAME).expect("verified model loads");

    let inputs: Vec<&str> = session.inputs().iter().map(|input| input.name()).collect();
    assert_eq!(inputs, ["images"]);
}

#[test]
fn tampered_copy_is_rejected_with_hash_mismatch() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut bytes = copy_model_into(dir.path());
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x01;
    fs::write(dir.path().join(MODEL_FILE), &bytes).expect("tampered copy written");

    let result = load_verified_in(dir.path(), MODEL_NAME);

    assert!(
        matches!(&result, Err(ModelError::HashMismatch { name }) if name == MODEL_NAME),
        "expected HashMismatch, got {result:?}"
    );
}

#[test]
fn unknown_model_name_is_rejected_before_any_file_access() {
    let dir = tempfile::tempdir().expect("temp dir");
    copy_model_into(dir.path());

    let result = load_verified_in(dir.path(), "not-in-manifest");

    assert!(
        matches!(&result, Err(ModelError::UnknownModel(name)) if name == "not-in-manifest"),
        "expected UnknownModel, got {result:?}"
    );
}

#[test]
fn missing_model_file_is_a_typed_read_error() {
    let dir = tempfile::tempdir().expect("temp dir");

    let result = load_verified_in(dir.path(), MODEL_NAME);

    assert!(
        matches!(
            &result,
            Err(ModelError::Read { kind, .. }) if *kind == std::io::ErrorKind::NotFound
        ),
        "expected Read(NotFound), got {result:?}"
    );
}

/// Checked on the raw TOML, independently of the loader's own validator.
#[test]
fn every_manifest_url_is_https_or_empty_and_every_sha256_is_64_hex() {
    let table: toml::Table = toml::from_str(EMBEDDED_MANIFEST).expect("manifest is TOML");
    let mut checked = 0;
    for section in ["model", "upstream"] {
        let entries = table.get(section).and_then(toml::Value::as_array);
        for entry in entries.into_iter().flatten() {
            let url = entry.get("url").and_then(toml::Value::as_str).expect("url");
            let sha = entry
                .get("sha256")
                .and_then(toml::Value::as_str)
                .expect("sha256");
            assert!(
                url.is_empty() || url.starts_with("https://"),
                "{section}: {url}"
            );
            assert_eq!(sha.len(), 64, "{section}: {sha}");
            assert!(
                sha.bytes().all(|b| b.is_ascii_hexdigit()),
                "{section}: {sha}"
            );
            checked += 1;
        }
    }
    assert!(
        checked >= 2,
        "expected model + upstream entries, checked {checked}"
    );
    assert!(Manifest::embedded().is_ok());
}

#[test]
fn manifest_validator_rejects_http_bad_hash_path_and_duplicates() {
    let sha = "a".repeat(64);
    let entry = |name: &str, file: &str, url: &str, sha256: &str| {
        format!(
            "[[model]]\nname = \"{name}\"\nfile = \"{file}\"\nurl = \"{url}\"\nsha256 = \"{sha256}\"\n"
        )
    };
    let cases = [
        (
            entry("m", "m.onnx", "http://x/m.onnx", &sha),
            ManifestError::InsecureUrl("m".into()),
        ),
        (
            entry("m", "m.onnx", "", "abc"),
            ManifestError::BadSha256("m".into()),
        ),
        (
            entry("m", "../m.onnx", "", &sha),
            ManifestError::BadFileName("m".into()),
        ),
        (
            entry("m", "/etc/m.onnx", "", &sha),
            ManifestError::BadFileName("m".into()),
        ),
        (
            entry("m", "a.onnx", "", &sha) + &entry("m", "b.onnx", "", &sha),
            ManifestError::DuplicateName("m".into()),
        ),
        ("[[model]]\nname = 1\n".to_owned(), ManifestError::Syntax),
    ];
    for (text, expected) in cases {
        assert_eq!(Manifest::parse(&text).err(), Some(expected), "{text}");
    }
    assert!(Manifest::parse(&entry("m", "m.onnx", "https://x/m.onnx", &sha)).is_ok());
}
