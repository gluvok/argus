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

/// The `Content-Length` the client declared, when it is a plain number.
fn declared_length(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
}

/// `Content-Length` above the cap: rejected before reading any body byte.
pub(crate) fn declared_length_exceeds_cap(headers: &HeaderMap) -> bool {
    declared_length(headers).is_some_and(|length| length > MAX_UPLOAD_BYTES as u64)
}

/// Bytes to reserve up front for the `file` part: the declared `Content-Length`
/// (the whole body, so an upper bound on the part), but never more than
/// `MAX_UPLOAD_BYTES`. A larger declared value is not trusted, and a body with
/// no `Content-Length` (chunked) reserves nothing.
fn declared_capacity(headers: &HeaderMap) -> usize {
    declared_length(headers).map_or(0, |length| {
        usize::try_from(length.min(MAX_UPLOAD_BYTES as u64)).unwrap_or(MAX_UPLOAD_BYTES)
    })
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
    let capacity = declared_capacity(headers);
    let multipart = Multipart::from_request(request, &()).await;
    read_multipart(multipart, form_data, capacity).await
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
    file_capacity: usize,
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
            (true, true) => Some(FilePart::File(read_file(field, file_capacity).await?)),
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

/// Buffer the `file` part into a buffer reserved with `capacity` bytes. The
/// body limit already bounds it; the explicit check keeps the bound local.
async fn read_file(mut field: Field<'_>, capacity: usize) -> Result<Upload, UploadError> {
    let content_type = field
        .headers()
        .get(CONTENT_TYPE)
        .map(|value| declared_content_type(value.as_bytes()));
    let filename = field.file_name().map(str::to_owned);
    let mut bytes = Vec::with_capacity(capacity);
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

#[cfg(test)]
mod tests {
    use axum::http::HeaderValue;

    use super::*;

    fn headers_with_length(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            CONTENT_LENGTH,
            HeaderValue::from_str(value).expect("header"),
        );
        headers
    }

    #[test]
    fn declared_capacity_follows_content_length_up_to_the_cap() {
        let cases = [
            ("0", 0),
            ("1000", 1000),
            (&MAX_UPLOAD_BYTES.to_string(), MAX_UPLOAD_BYTES),
            (&(MAX_UPLOAD_BYTES + 1).to_string(), MAX_UPLOAD_BYTES),
            ("999999999999", MAX_UPLOAD_BYTES),
            ("18446744073709551615", MAX_UPLOAD_BYTES),
            (" 1000 ", 1000),
        ];
        for (declared, expected) in cases {
            assert_eq!(
                declared_capacity(&headers_with_length(declared)),
                expected,
                "Content-Length {declared:?}"
            );
        }
    }

    #[test]
    fn declared_capacity_is_zero_without_a_usable_content_length() {
        let none = HeaderMap::new();
        assert_eq!(declared_capacity(&none), 0, "no header (chunked)");
        for garbage in ["", "abc", "-5", "1.5", "99999999999999999999999"] {
            assert_eq!(
                declared_capacity(&headers_with_length(garbage)),
                0,
                "Content-Length {garbage:?}"
            );
        }
    }

    const BOUNDARY: &str = "unit-boundary";

    fn multipart_body(file: &[u8]) -> Vec<u8> {
        let mut body = format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; \
             filename=\"a.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n"
        )
        .into_bytes();
        body.extend_from_slice(file);
        body.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
        body
    }

    fn post(body: Vec<u8>, content_length: Option<usize>) -> Request {
        let mut builder = Request::builder().method("POST").uri("/recognize").header(
            CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        );
        if let Some(length) = content_length {
            builder = builder.header(CONTENT_LENGTH, length);
        }
        builder.body(Body::from(body)).expect("request")
    }

    #[tokio::test]
    async fn the_file_buffer_is_reserved_from_the_declared_length() {
        let file = vec![7_u8; 1000];
        let body = multipart_body(&file);
        let declared = body.len();

        let upload = read_request(post(body, Some(declared)))
            .await
            .expect("upload");

        assert_eq!(upload.bytes, file);
        assert_eq!(upload.bytes.capacity(), declared);
    }

    #[tokio::test]
    async fn a_declared_length_over_the_cap_is_never_reserved() {
        let file = vec![7_u8; 1000];
        let lie = 1024 * 1024 * 1024;

        let upload = read_request(post(multipart_body(&file), Some(lie)))
            .await
            .expect("upload");

        assert_eq!(upload.bytes, file);
        assert_eq!(upload.bytes.capacity(), MAX_UPLOAD_BYTES);
    }

    #[tokio::test]
    async fn a_body_without_content_length_reserves_nothing_up_front() {
        let file = vec![7_u8; 1000];

        let upload = read_request(post(multipart_body(&file), None))
            .await
            .expect("upload");

        assert_eq!(upload.bytes, file);
        assert!(
            upload.bytes.capacity() < MAX_UPLOAD_BYTES,
            "capacity {}",
            upload.bytes.capacity()
        );
    }
}
