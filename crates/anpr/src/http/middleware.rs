//! CORS and request timing (`app/core/middleware.py`). Logs carry the method,
//! path, status and duration only: never headers, query strings or bodies.

use std::time::{Duration, Instant};

use axum::extract::Request;
use axum::http::{HeaderName, HeaderValue, Method};
use axum::middleware::Next;
use axum::response::Response;
use tower_http::cors::{AllowHeaders, Any, CorsLayer};

use super::PROCESS_TIME_HEADER;

/// Starlette `CORSMiddleware` with `allow_methods=["*"]` answers preflights
/// with this list.
const CORS_METHODS: [&str; 8] = [
    "DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT", "QUERY",
];
/// Starlette's preflight `Access-Control-Max-Age`.
const CORS_MAX_AGE: Duration = Duration::from_secs(600);
/// Longest path (in chars) copied into a log line.
const MAX_LOGGED_PATH_CHARS: usize = 256;

/// `allow_origins=["*"]`, no credentials, every method, requested headers mirrored.
pub(crate) fn cors() -> CorsLayer {
    let methods: Vec<Method> = CORS_METHODS
        .iter()
        .filter_map(|method| Method::from_bytes(method.as_bytes()).ok())
        .collect();
    CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(methods)
        .allow_headers(AllowHeaders::mirror_request())
        .max_age(CORS_MAX_AGE)
}

/// Outermost layer: logs the request and stamps `X-Process-Time-Ms` on every
/// response, preflights and errors included.
pub(crate) async fn timing(request: Request, next: Next) -> Response {
    let start = Instant::now();
    let method = request.method().clone();
    let path: String = request
        .uri()
        .path()
        .chars()
        .take(MAX_LOGGED_PATH_CHARS)
        .collect();
    tracing::info!("Incoming request: {method} {path}");
    let mut response = next.run(request).await;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    if let Ok(value) = HeaderValue::from_str(&format!("{elapsed_ms:.2}")) {
        response
            .headers_mut()
            .insert(HeaderName::from_static(PROCESS_TIME_HEADER), value);
    }
    tracing::info!(
        "Completed request: {method} {path} -> {} ({elapsed_ms:.2}ms)",
        response.status().as_u16()
    );
    response
}
