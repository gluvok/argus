//! Error type for invalid or unsupported image uploads and decodes.

/// Raised when an uploaded or loaded image fails validation, format sniffing,
/// pixel-budget bounds, or decoding. Maps to HTTP 400 (`InvalidImageError`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct InvalidImage {
    message: String,
}

impl InvalidImage {
    /// Create a new `InvalidImage` error with a client-safe message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Client-facing error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// HTTP status code matching Python `InvalidImageError`.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        400
    }

    /// Error type name matching Python `InvalidImageError.__name__`.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        "InvalidImageError"
    }
}

impl Default for InvalidImage {
    fn default() -> Self {
        Self::new("Invalid or unsupported image file")
    }
}
