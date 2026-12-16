//! Verified model loading (Task 0.2). This module is the ONLY place that
//! builds an ONNX Runtime `Session`.
//!
//! A model is looked up by name in the embedded `models/manifest.toml`, read
//! from `ARGUS_MODELS_DIR` (default `models`), checked against the manifest
//! sha256, and the session is built from those verified bytes, never from a
//! path (so the file cannot be swapped between check and load).

mod manifest;
#[cfg(test)]
mod tests;

use std::{
    fs::File,
    io::{self, Read},
    path::{Path, PathBuf},
};

use ort::{environment::Environment, session::Session};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};

use manifest::Manifest;
pub use manifest::ManifestError;

pub const MODELS_DIR_ENV: &str = "ARGUS_MODELS_DIR";
pub const DEFAULT_MODELS_DIR: &str = "models";
/// Upper bound on a model file; the read stops here, so memory is bounded.
pub const MAX_MODEL_BYTES: u64 = 256 * 1024 * 1024;
/// Longest model name echoed back in an error.
const MAX_NAME_IN_ERROR: usize = 64;

/// ONNX Runtime allows one environment per process; it is built once here.
static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error("model `{0}` is not in the manifest")]
    UnknownModel(String),
    #[error("model file for `{name}` could not be read ({kind})")]
    Read { name: String, kind: io::ErrorKind },
    #[error("model file for `{name}` exceeds {MAX_MODEL_BYTES} bytes")]
    TooLarge { name: String },
    #[error("model file for `{name}` does not match its manifest sha256")]
    HashMismatch { name: String },
    #[error("ONNX Runtime could not initialise")]
    Environment(#[source] ort::Error),
    #[error("ONNX Runtime rejected model `{name}`")]
    Session {
        name: String,
        #[source]
        source: ort::Error,
    },
}

/// Builds (once) and returns the process-wide ONNX Runtime environment.
pub fn init_runtime() -> Result<Environment, ModelError> {
    let mut slot = ENVIRONMENT.lock();
    if let Some(environment) = slot.as_ref() {
        return Ok(environment.clone());
    }
    let environment = ort::init().build().map_err(ModelError::Environment)?;
    *slot = Some(environment.clone());
    Ok(environment)
}

/// `ARGUS_MODELS_DIR` if set and non-empty, else `models`.
#[must_use]
pub fn models_dir() -> PathBuf {
    std::env::var_os(MODELS_DIR_ENV)
        .filter(|dir| !dir.is_empty())
        .map_or_else(|| PathBuf::from(DEFAULT_MODELS_DIR), PathBuf::from)
}

/// The only session constructor: manifest lookup, sha256 check, then build
/// from the verified bytes.
pub fn load_verified(name: &str) -> Result<Session, ModelError> {
    load_verified_in(&models_dir(), name)
}

pub(crate) fn load_verified_in(dir: &Path, name: &str) -> Result<Session, ModelError> {
    let manifest = Manifest::embedded()?;
    let entry = manifest
        .model(name)
        .ok_or_else(|| ModelError::UnknownModel(clip(name)))?;
    let bytes = read_bounded(&dir.join(&entry.file), name)?;
    if sha256_hex(&bytes) != entry.sha256.to_ascii_lowercase() {
        return Err(ModelError::HashMismatch { name: clip(name) });
    }
    let environment = init_runtime()?;
    Session::builder(&environment)
        .and_then(|mut builder| builder.commit_from_memory(&bytes))
        .map_err(|source| ModelError::Session {
            name: clip(name),
            source,
        })
}

fn read_bounded(path: &Path, name: &str) -> Result<Vec<u8>, ModelError> {
    let read_error = |error: io::Error| ModelError::Read {
        name: clip(name),
        kind: error.kind(),
    };
    let file = File::open(path).map_err(read_error)?;
    let mut bytes = Vec::new();
    file.take(MAX_MODEL_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(read_error)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_MODEL_BYTES {
        return Err(ModelError::TooLarge { name: clip(name) });
    }
    Ok(bytes)
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn clip(name: &str) -> String {
    name.chars().take(MAX_NAME_IN_ERROR).collect()
}
