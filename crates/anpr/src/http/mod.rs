//! HTTP routes: /recognize, /, /health (Task A10).
//!
//! Port of `app/server.py`, `app/api/routes/{info,recognition}.py`,
//! `app/api/errors.py` and `app/core/middleware.py`, plus the Security
//! revision 1 limits: a 20 MiB body cap (Content-Length and streamed), a cap
//! on multipart fields, and no header logging.

mod middleware;
mod responses;
mod upload;

use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use axum::extract::multipart::{Multipart, MultipartRejection};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;

use crate::service::AnprService;

/// Loopback only (`constants.SERVER_HOST`/`SERVER_PORT`): never another interface.
pub const BIND_ADDR: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8000);
/// `constants.PROJECT_NAME`.
pub const SERVICE_NAME: &str = "Argus ANPR Microservice";
/// `constants.VERSION` when the package metadata is absent.
pub const VERSION: &str = "dev";
/// `constants.DOCS_URL`, reported by `GET /`.
pub const DOCS_URL: &str = "/docs";
/// Largest accepted `/recognize` request body, multipart framing included.
pub const MAX_UPLOAD_BYTES: usize = 20 * 1024 * 1024;
/// Most multipart parts read from one request (the `file` part included).
pub const MAX_MULTIPART_FIELDS: usize = 16;
/// Largest non-file multipart part.
pub const MAX_TEXT_FIELD_BYTES: usize = 64 * 1024;
/// Response header carrying the request duration in ms (2 decimals).
pub const PROCESS_TIME_HEADER: &str = "x-process-time-ms";

#[derive(Serialize)]
struct ServiceInfo {
    name: &'static str,
    version: &'static str,
    status: &'static str,
    docs: &'static str,
}

#[derive(Serialize)]
struct Health {
    status: &'static str,
    service: &'static str,
    version: &'static str,
}

/// The `:8000` ANPR router with CORS, timing and the 404/405 bodies.
pub fn router(service: AnprService) -> Router {
    let recognize_route = post(recognize).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES));
    Router::new()
        .route("/", get(root))
        .route("/health", get(health))
        .route("/recognize", recognize_route)
        .fallback(responses::not_found)
        .method_not_allowed_fallback(responses::method_not_allowed)
        .with_state(service)
        .layer(middleware::cors())
        .layer(axum::middleware::from_fn(middleware::timing))
}

async fn root() -> Json<ServiceInfo> {
    Json(ServiceInfo {
        name: SERVICE_NAME,
        version: VERSION,
        status: "running",
        docs: DOCS_URL,
    })
}

async fn health() -> Json<Health> {
    Json(Health {
        status: "healthy",
        service: SERVICE_NAME,
        version: VERSION,
    })
}

/// `POST /recognize`: the declared length is checked before any body byte is
/// read; the multipart stream is then capped by `DefaultBodyLimit`.
async fn recognize(
    State(service): State<AnprService>,
    headers: HeaderMap,
    multipart: Result<Multipart, MultipartRejection>,
) -> Response {
    if upload::declared_length_exceeds_cap(&headers) {
        return responses::payload_too_large();
    }
    let upload = match upload::read_upload(multipart, &headers).await {
        Ok(upload) => upload,
        Err(err) => return responses::upload_error(err),
    };
    match service.recognize(upload).await {
        Ok(body) => Json(body).into_response(),
        Err(err) => responses::recognize_error(&err),
    }
}
