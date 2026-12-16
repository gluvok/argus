//! Bounded multipart reading for `/recognize`: only the `file` part is kept;
//! other parts are discarded under a part-count and part-size cap.

use axum::extract::multipart::{Field, Multipart, MultipartError, MultipartRejection};
use axum::http::header::{CONTENT_LENGTH, CONTENT_TYPE};
use axum::http::{HeaderMap, StatusCode};

use super::{MAX_MULTIPART_FIELDS, MAX_TEXT_FIELD_BYTES, MAX_UPLOAD_BYTES};
use crate::service::Upload;

/// The only form field the endpoint reads (`File(...)` parameter name).
const FILE_FIELD: &str = "file";

/// Why the upload could not be read; mapped to a response in `responses`.
#[derive(Debug)]
pub(crate) enum UploadError {
    /// No `file` part (FastAPI `missing`).
    Missing,
    /// `file` was sent as a text part; carries its (size-capped) value.
    NotAFile(String),
    /// The body passed `MAX_UPLOAD_BYTES`.
    TooLarge,
    /// More than `MAX_MULTIPART_FIELDS` parts.
    TooManyFields,
    /// A text part passed `MAX_TEXT_FIELD_BYTES`.
    PartTooLarge,
    /// Unparseable multipart body; carries the client-facing detail.
    Malformed(&'static str),
}

/// Starlette's message when the multipart content type has no boundary.
const MISSING_BOUNDARY: &str = "Missing boundary in multipart.";
/// FastAPI's message for any other body parsing failure.
pub(crate) const PARSE_ERROR: &str = "There was an error parsing the body";

enum FilePart {
    Text(String),
    File(Upload),
}

/// `Content-Length` above the cap: rejected before reading any body byte.
pub(crate) fn declared_length_exceeds_cap(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
        .is_some_and(|length| length > MAX_UPLOAD_BYTES as u64)
}

fn is_form_data(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .trim_start()
                .to_ascii_lowercase()
                .starts_with("multipart/form-data")
        })
}

/// Read the parts in order. Like Starlette's form multi-dict read by FastAPI,
/// the last `file` part wins.
pub(crate) async fn read_upload(
    multipart: Result<Multipart, MultipartRejection>,
    headers: &HeaderMap,
) -> Result<Upload, UploadError> {
    let mut multipart = multipart.map_err(|_| {
        if is_form_data(headers) {
            UploadError::Malformed(MISSING_BOUNDARY)
        } else {
            UploadError::Missing
        }
    })?;
    let mut target = None;
    let mut parts = 0_usize;
    while let Some(field) = multipart.next_field().await.map_err(classify)? {
        parts += 1;
        if parts > MAX_MULTIPART_FIELDS {
            return Err(UploadError::TooManyFields);
        }
        let is_target = field.name() == Some(FILE_FIELD);
        target = match (is_target, field.file_name().is_some()) {
            (true, true) => Some(FilePart::File(read_file(field).await?)),
            (true, false) => Some(FilePart::Text(read_text(field).await?)),
            (false, true) => {
                drain(field).await?;
                target
            }
            (false, false) => {
                read_text(field).await?;
                target
            }
        };
    }
    match target {
        None => Err(UploadError::Missing),
        Some(FilePart::Text(value)) => Err(UploadError::NotAFile(value)),
        Some(FilePart::File(upload)) => Ok(upload),
    }
}

/// Buffer the `file` part. The body limit already bounds it; the explicit
/// check keeps the bound local.
async fn read_file(mut field: Field<'_>) -> Result<Upload, UploadError> {
    let content_type = field
        .headers()
        .get(CONTENT_TYPE)
        .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
    let filename = field.file_name().map(str::to_owned);
    let mut bytes = Vec::new();
    while let Some(chunk) = field.chunk().await.map_err(classify)? {
        if bytes.len() + chunk.len() > MAX_UPLOAD_BYTES {
            return Err(UploadError::TooLarge);
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(Upload {
        bytes,
        content_type,
        filename,
    })
}

async fn read_text(mut field: Field<'_>) -> Result<String, UploadError> {
    let mut bytes = Vec::new();
    while let Some(chunk) = field.chunk().await.map_err(classify)? {
        if bytes.len() + chunk.len() > MAX_TEXT_FIELD_BYTES {
            return Err(UploadError::PartTooLarge);
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Consume another file part without keeping it.
async fn drain(mut field: Field<'_>) -> Result<(), UploadError> {
    while field.chunk().await.map_err(classify)?.is_some() {}
    Ok(())
}

fn classify(err: MultipartError) -> UploadError {
    if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return UploadError::TooLarge;
    }
    tracing::debug!(error = %err, "multipart body rejected");
    UploadError::Malformed(PARSE_ERROR)
}
