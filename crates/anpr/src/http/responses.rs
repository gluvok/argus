//! Error bodies (`app/api/errors.py`): `ApiError` for application errors,
//! Starlette's `{"detail": ...}` for routing and body-parsing errors.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use serde_json::json;

use super::upload::UploadError;
use super::{MAX_MULTIPART_FIELDS, MAX_TEXT_FIELD_BYTES};
use crate::api_types::ApiError;
use crate::service::RecognizeError;

const TOO_LARGE_MESSAGE: &str = "Request body exceeds the maximum upload size of 20 MiB.";
const TOO_LARGE_TYPE: &str = "PayloadTooLarge";
const BUSY_MESSAGE: &str = "Too many uploads are in progress. Try again shortly.";
const BUSY_TYPE: &str = "ServiceUnavailable";
const READ_TIMEOUT_MESSAGE: &str = "Timed out waiting for the request body.";
const READ_TIMEOUT_TYPE: &str = "RequestTimeout";
/// FastAPI's message for a text value given to an `UploadFile` parameter.
const NOT_A_FILE_MSG: &str = "Value error, Expected UploadFile, received: <class 'str'>";

#[derive(Serialize)]
struct Detail<'a> {
    detail: &'a str,
}

fn detail(status: StatusCode, message: &str) -> Response {
    (status, Json(Detail { detail: message })).into_response()
}

pub(crate) fn api_error(err: &ApiError) -> Response {
    let status = StatusCode::from_u16(err.status_code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(err)).into_response()
}

fn internal_server_error() -> Response {
    api_error(&ApiError::internal_server_error())
}

/// Unknown path: Starlette `{"detail":"Not Found"}`.
pub(crate) async fn not_found() -> Response {
    detail(StatusCode::NOT_FOUND, "Not Found")
}

/// Known path, wrong method: Starlette `{"detail":"Method Not Allowed"}`.
pub(crate) async fn method_not_allowed() -> Response {
    detail(StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed")
}

pub(crate) fn payload_too_large() -> Response {
    api_error(&ApiError::new(413, TOO_LARGE_MESSAGE, TOO_LARGE_TYPE, None))
}

/// Every body slot is taken (`MAX_CONCURRENT_BODIES`): the client may retry.
pub(crate) fn too_many_uploads() -> Response {
    api_error(&ApiError::new(503, BUSY_MESSAGE, BUSY_TYPE, None))
}

/// The body was not complete within `BODY_READ_TIMEOUT`.
pub(crate) fn body_read_timeout() -> Response {
    api_error(&ApiError::new(
        408,
        READ_TIMEOUT_MESSAGE,
        READ_TIMEOUT_TYPE,
        None,
    ))
}

pub(crate) fn upload_error(err: UploadError) -> Response {
    match err {
        UploadError::Missing => api_error(&ApiError::validation_error(json!([{
            "type": "missing",
            "loc": ["body", "file"],
            "msg": "Field required",
            "input": null
        }]))),
        UploadError::NotAFile(value) => api_error(&ApiError::validation_error(json!([{
            "type": "value_error",
            "loc": ["body", "file"],
            "msg": NOT_A_FILE_MSG,
            "input": value,
            "ctx": {"error": {}}
        }]))),
        UploadError::TooLarge => payload_too_large(),
        UploadError::TooManyFields => detail(
            StatusCode::BAD_REQUEST,
            &format!("Too many fields. Maximum number of fields is {MAX_MULTIPART_FIELDS}."),
        ),
        // Starlette's `max_part_size` message, in its `int(size / 1024)` KB form.
        UploadError::PartTooLarge => detail(
            StatusCode::BAD_REQUEST,
            &format!(
                "Part exceeded maximum size of {}KB.",
                MAX_TEXT_FIELD_BYTES / 1024
            ),
        ),
        UploadError::Malformed(message) => detail(StatusCode::BAD_REQUEST, message),
    }
}

/// Invalid images keep their sanitized message. A cascade error with a 5xx
/// status is an internal failure (Python: a non-`ANPRServiceError` exception
/// reaching the generic handler), so its text never reaches the client.
pub(crate) fn recognize_error(err: &RecognizeError) -> Response {
    match err {
        RecognizeError::InvalidImage(invalid) => api_error(&ApiError::from(invalid)),
        RecognizeError::Service(service) if service.status_code < 500 => {
            api_error(&ApiError::from(service))
        }
        RecognizeError::Service(service) => {
            tracing::error!(
                status = service.status_code,
                "recognition failed: {service}"
            );
            internal_server_error()
        }
        RecognizeError::Timeout | RecognizeError::Worker => internal_server_error(),
    }
}
