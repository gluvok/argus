//! Source-level guard: ONNX Runtime sessions are built only by
//! `anpr::models::load_verified`, from verified bytes.

use std::{
    fs,
    path::{Path, PathBuf},
};

const CRATES_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
const LOADER: &str = "anpr/src/models/mod.rs";

/// Needles are split so this file does not match itself.
const FORBIDDEN_EVERYWHERE: [&str; 2] = [
    concat!("commit_from", "_file"),
    concat!("commit_from", "_url"),
];
const LOADER_ONLY: [&str; 2] = [
    concat!("Session::", "builder"),
    concat!("commit_from", "_memory"),
];

fn rust_sources(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("crates dir is readable") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            rust_sources(&path, found);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            found.push(path);
        }
    }
}

fn relative(path: &Path) -> String {
    let crates = Path::new(CRATES_DIR).canonicalize().expect("crates dir");
    let path = path.canonicalize().expect("source path");
    path.strip_prefix(&crates)
        .expect("source under crates/")
        .to_string_lossy()
        .replace('\\', "/")
}

#[test]
fn sessions_are_built_only_from_verified_bytes_in_the_loader() {
    let mut sources = Vec::new();
    rust_sources(Path::new(CRATES_DIR), &mut sources);
    assert!(
        sources.len() > 10,
        "scan found only {} files",
        sources.len()
    );

    let mut loader_hits = 0;
    for path in &sources {
        let text = fs::read_to_string(path).expect("source is UTF-8");
        let name = relative(path);
        for needle in FORBIDDEN_EVERYWHERE {
            assert!(!text.contains(needle), "{name} uses {needle}");
        }
        for needle in LOADER_ONLY {
            if text.contains(needle) {
                assert_eq!(name, LOADER, "{needle} outside the verified loader");
                loader_hits += 1;
            }
        }
    }
    assert_eq!(
        loader_hits,
        LOADER_ONLY.len(),
        "loader no longer found by the scan"
    );
}
