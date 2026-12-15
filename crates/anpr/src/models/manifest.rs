//! `models/manifest.toml`, embedded at compile time and validated on parse.

use std::path::{Component, Path};

use serde::Deserialize;

/// The manifest as committed; a model swap needs a rebuild, so the hash list
/// cannot be edited on the device.
const EMBEDDED: &str = include_str!("../../../../models/manifest.toml");
const SHA256_HEX_LEN: usize = 64;
const HTTPS_PREFIX: &str = "https://";

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ManifestError {
    #[error("model manifest is not valid TOML for the expected schema")]
    Syntax,
    #[error("manifest entry `{0}` has a non-https url")]
    InsecureUrl(String),
    #[error("manifest entry `{0}` has a sha256 that is not 64 hex digits")]
    BadSha256(String),
    #[error("manifest entry `{0}` has a file that is not a plain file name")]
    BadFileName(String),
    #[error("manifest lists model `{0}` more than once")]
    DuplicateName(String),
}

#[derive(Debug, Deserialize)]
pub(crate) struct ModelEntry {
    pub(crate) name: String,
    pub(crate) file: String,
    pub(crate) url: String,
    pub(crate) sha256: String,
}

#[derive(Debug, Deserialize)]
struct UpstreamEntry {
    name: String,
    url: String,
    sha256: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct Manifest {
    #[serde(default)]
    model: Vec<ModelEntry>,
    #[serde(default)]
    upstream: Vec<UpstreamEntry>,
}

impl Manifest {
    pub(crate) fn embedded() -> Result<Self, ManifestError> {
        Self::parse(EMBEDDED)
    }

    pub(crate) fn parse(text: &str) -> Result<Self, ManifestError> {
        let manifest: Self = toml::from_str(text).map_err(|_| ManifestError::Syntax)?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub(crate) fn model(&self, name: &str) -> Option<&ModelEntry> {
        self.model.iter().find(|entry| entry.name == name)
    }

    fn validate(&self) -> Result<(), ManifestError> {
        for (index, entry) in self.model.iter().enumerate() {
            check_url(&entry.name, &entry.url)?;
            check_sha256(&entry.name, &entry.sha256)?;
            check_file_name(&entry.name, &entry.file)?;
            if self.model[..index]
                .iter()
                .any(|seen| seen.name == entry.name)
            {
                return Err(ManifestError::DuplicateName(entry.name.clone()));
            }
        }
        for entry in &self.upstream {
            check_url(&entry.name, &entry.url)?;
            check_sha256(&entry.name, &entry.sha256)?;
        }
        Ok(())
    }
}

fn check_url(name: &str, url: &str) -> Result<(), ManifestError> {
    if url.is_empty() || url.starts_with(HTTPS_PREFIX) {
        Ok(())
    } else {
        Err(ManifestError::InsecureUrl(name.to_owned()))
    }
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == SHA256_HEX_LEN && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn check_sha256(name: &str, sha256: &str) -> Result<(), ManifestError> {
    if is_sha256_hex(sha256) {
        Ok(())
    } else {
        Err(ManifestError::BadSha256(name.to_owned()))
    }
}

/// Only a single normal path component: no `..`, no directories, no absolute
/// paths, so a manifest entry can never point outside the models directory.
fn check_file_name(name: &str, file: &str) -> Result<(), ManifestError> {
    let mut components = Path::new(file).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(ManifestError::BadFileName(name.to_owned())),
    }
}
