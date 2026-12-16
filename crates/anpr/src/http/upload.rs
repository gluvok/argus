//! Bounded form reading for `/recognize`: only the `file` part is kept;
//! other parts are discarded under a part-count and part-size cap. A
//! urlencoded body can only carry text, so its `file` value is reported the
//! way FastAPI reports a text `file` part.

use axum::Form;
use axum::body::Body;
use axum::extract::multipart::{Field, Multipart, MultipartError, MultipartRejection};
use axum::extract::{FromRequest, RawForm, Request};
use axum::http::header::{CONTENT_LENGTH, CONTENT_TYPE};
use axum::http::{HeaderMap, StatusCode};

use super::{
    MAX_ECHOED_CONTENT_TYPE_CHARS, MAX_MULTIPART_FIELDS, MAX_TEXT_FIELD_BYTES, MAX_UPLOAD_BYTES,
};
use crate::image_input::ALLOWED_IMAGE_MIME_TYPES;
use crate::service::Upload;

/// The only form field the endpoint reads (`File(...)` parameter name).
const FILE_FIELD: &str = "file";
/// Raw bytes one urlencoded `name=value` field may take before it is decoded:
/// a value that decodes to at most `MAX_TEXT_FIELD_BYTES` takes at most three
/// raw bytes per decoded byte (`%XX`), and the name gets one more
/// `MAX_TEXT_FIELD_BYTES`.
const MAX_URLENCODED_FIELD_BYTES: usize = 4 * MAX_TEXT_FIELD_BYTES;
/// Accepted by `decode_image` next to `ALLOWED_IMAGE_MIME_TYPES`.
const OCTET_STREAM: &str = "application/octet-stream";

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

fn has_media_type(headers: &HeaderMap, media_type: &str) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .trim_start()
                .to_ascii_lowercase()
                .starts_with(media_type)
        })
}

/// Read the `file` field from a multipart or urlencoded body (FastAPI reads
/// both for a `File(...)` parameter); any other body has no `file` field.
pub(crate) async fn read_request(request: Request) -> Result<Upload, UploadError> {
    let headers = request.headers();
    if has_media_type(headers, "application/x-www-form-urlencoded") {
        return read_urlencoded(request).await;
    }
    let form_data = has_media_type(headers, "multipart/form-data");
    read_multipart(Multipart::from_request(request, &()).await, form_data).await
}

/// Urlencoded values are always text: the last `file` value is reported as
/// not a file, under the same field caps as multipart. The body is read once
/// (capped by `DefaultBodyLimit`), its fields are counted and sized before
/// any is decoded, and only then is the same buffer decoded.
async fn read_urlencoded(request: Request) -> Result<Upload, UploadError> {
    let (parts, body) = request.into_parts();
    let RawForm(bytes) = RawForm::from_request(Request::from_parts(parts.clone(), body), &())
        .await
        .map_err(|rejection| form_error(rejection.status()))?;
    check_urlencoded_fields(&bytes)?;
    let request = Request::from_parts(parts, Body::from(bytes));
    let Form(pairs) = Form::<Vec<(String, String)>>::from_request(request, &())
        .await
        .map_err(|rejection| form_error(rejection.status()))?;
    if pairs
        .iter()
        .any(|(_, value)| value.len() > MAX_TEXT_FIELD_BYTES)
    {
        return Err(UploadError::PartTooLarge);
    }
    match pairs.into_iter().rev().find(|(name, _)| name == FILE_FIELD) {
        Some((_, value)) => Err(UploadError::NotAFile(value)),
        None => Err(UploadError::Missing),
    }
}

fn form_error(status: StatusCode) -> UploadError {
    if status == StatusCode::PAYLOAD_TOO_LARGE {
        UploadError::TooLarge
    } else {
        UploadError::Malformed(PARSE_ERROR)
    }
}

/// Field caps on the raw body, without allocating: fields are the non-empty
/// `&`-separated segments, as `form_urlencoded::parse` splits them. A field
/// longer than `MAX_URLENCODED_FIELD_BYTES` cannot decode to an accepted one.
fn check_urlencoded_fields(body: &[u8]) -> Result<(), UploadError> {
    let fields = body
        .split(|&byte| byte == b'&')
        .filter(|field| !field.is_empty());
    for (index, field) in fields.enumerate() {
        if index >= MAX_MULTIPART_FIELDS {
            return Err(UploadError::TooManyFields);
        }
        if field.len() > MAX_URLENCODED_FIELD_BYTES {
            return Err(UploadError::PartTooLarge);
        }
    }
    Ok(())
}

/// Read the parts in order. Like Starlette's form multi-dict read by FastAPI,
/// the last `file` part wins.
async fn read_multipart(
    multipart: Result<Multipart, MultipartRejection>,
    form_data: bool,
) -> Result<Upload, UploadError> {
    let mut multipart = multipart.map_err(|_| {
        if form_data {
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
        .map(|value| declared_content_type(value.as_bytes()));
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

/// The declared part type. A supported one is kept whole, so `decode_image`
/// validates the full value. An unsupported one is echoed in the
/// "Unsupported content type" error, so only its first
/// `MAX_ECHOED_CONTENT_TYPE_CHARS` chars are kept ("..." marks a cut). The cut
/// value is still unsupported: it either keeps the `;` that ends the media
/// type, or its media type now ends in "...".
fn declared_content_type(raw: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw);
    if text.chars().count() <= MAX_ECHOED_CONTENT_TYPE_CHARS || is_supported_type(&text) {
        return text.into_owned();
    }
    let mut kept: String = text.chars().take(MAX_ECHOED_CONTENT_TYPE_CHARS).collect();
    kept.push_str("...");
    kept
}

/// `decode_image`'s rule (`transformer.py`): the media type before the first
/// `;`, trimmed and lowercased, must be allowed.
fn is_supported_type(content_type: &str) -> bool {
    let media_type = content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    media_type == OCTET_STREAM || ALLOWED_IMAGE_MIME_TYPES.contains(&media_type.as_str())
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
