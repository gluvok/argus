//! Public HTTP contract types and the ApiError shape (Task A3).

use serde::{Deserialize, Serialize, Serializer};
use time::format_description::FormatItem;
use time::macros::format_description;
use time::{OffsetDateTime, UtcOffset};

use crate::image_input::InvalidImage;

const UTC_MICROS_Z: &[FormatItem<'_>] =
    format_description!("[year]-[month]-[day]T[hour]:[minute]:[second].[subsecond digits:6]Z");

/// Round a duration in milliseconds to 2 decimal places, normalizing `-0.0` and
/// non-finite values to `0.0`.
#[must_use]
pub fn round_ms(ms: f64) -> f64 {
    if !ms.is_finite() {
        return 0.0;
    }
    let rounded = (ms * 100.0).round() / 100.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

fn serialize_rounded_ms<S: Serializer>(val: &f64, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_f64(round_ms(*val))
}

/// Format an `OffsetDateTime` as a UTC ISO-8601 string with microsecond precision
/// and a trailing `Z` (matching Pydantic's `datetime` JSON output).
#[must_use]
pub fn format_utc_timestamp(dt: OffsetDateTime) -> String {
    dt.to_offset(UtcOffset::UTC)
        .format(UTC_MICROS_Z)
        .unwrap_or_else(|_| "1970-01-01T00:00:00.000000Z".to_owned())
}

/// Single recognized license plate result in `RecognitionResponse`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlateResult {
    pub plate: String,
    #[serde(default)]
    pub vehicle_box: Option<[i32; 4]>,
    #[serde(default, serialize_with = "serialize_rounded_ms")]
    pub execution_time_ms: f64,
}

impl PlateResult {
    /// Construct a `PlateResult` with `execution_time_ms` rounded to 2 decimal places.
    #[must_use]
    pub fn new(
        plate: impl Into<String>,
        vehicle_box: Option<[i32; 4]>,
        execution_time_ms: f64,
    ) -> Self {
        Self {
            plate: plate.into(),
            vehicle_box,
            execution_time_ms: round_ms(execution_time_ms),
        }
    }
}

/// Response body returned by `POST /recognize`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecognitionResponse {
    #[serde(default)]
    pub results: Vec<PlateResult>,
    #[serde(default)]
    pub human_count: usize,
    #[serde(serialize_with = "serialize_rounded_ms")]
    pub execution_time_ms: f64,
}

impl RecognitionResponse {
    /// Construct a `RecognitionResponse` with `execution_time_ms` rounded to 2 decimal places.
    #[must_use]
    pub fn new(results: Vec<PlateResult>, human_count: usize, execution_time_ms: f64) -> Self {
        Self {
            results,
            human_count,
            execution_time_ms: round_ms(execution_time_ms),
        }
    }
}

/// Base service error matching Python `app.core.exceptions.ANPRServiceError`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct ServiceError {
    pub message: String,
    pub status_code: u16,
}

impl ServiceError {
    /// Construct a service error with an explicit HTTP status code.
    #[must_use]
    pub fn new(message: impl Into<String>, status_code: u16) -> Self {
        Self {
            message: message.into(),
            status_code,
        }
    }
}

/// Standardized JSON error payload matching Python `APIErrorResponse` field order
/// (`success`, `status_code`, `message`, `error_type`, `details`, `timestamp`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApiError {
    pub success: bool,
    pub status_code: u16,
    pub message: String,
    pub error_type: String,
    pub details: Option<serde_json::Value>,
    pub timestamp: String,
}

impl ApiError {
    /// Construct an `ApiError` stamped at the current UTC time with microsecond `Z` format.
    #[must_use]
    pub fn new(
        status_code: u16,
        message: impl Into<String>,
        error_type: impl Into<String>,
        details: Option<serde_json::Value>,
    ) -> Self {
        Self::with_timestamp(
            status_code,
            message,
            error_type,
            details,
            OffsetDateTime::now_utc(),
        )
    }

    /// Construct an `ApiError` with an explicit timestamp.
    #[must_use]
    pub fn with_timestamp(
        status_code: u16,
        message: impl Into<String>,
        error_type: impl Into<String>,
        details: Option<serde_json::Value>,
        timestamp: OffsetDateTime,
    ) -> Self {
        Self {
            success: false,
            status_code,
            message: message.into(),
            error_type: error_type.into(),
            details,
            timestamp: format_utc_timestamp(timestamp),
        }
    }

    /// Construct the 422 validation error response matching `app/api/errors.py`.
    #[must_use]
    pub fn validation_error(details: serde_json::Value) -> Self {
        Self::new(
            422,
            "Request validation error.",
            "RequestValidationError",
            Some(details),
        )
    }

    /// Construct the 500 internal error response matching `app/api/errors.py`.
    #[must_use]
    pub fn internal_server_error() -> Self {
        Self::new(
            500,
            "An internal server error occurred.",
            "InternalServerError",
            None,
        )
    }
}

impl From<&InvalidImage> for ApiError {
    fn from(err: &InvalidImage) -> Self {
        Self::new(err.status_code(), err.message(), err.error_type(), None)
    }
}

impl From<&ServiceError> for ApiError {
    fn from(err: &ServiceError) -> Self {
        Self::new(err.status_code, &err.message, "ANPRServiceError", None)
    }
}
