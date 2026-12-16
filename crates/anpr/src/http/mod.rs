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
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use tokio::sync::Semaphore;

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
/// Largest non-file multipart part (and urlencoded value).
pub const MAX_TEXT_FIELD_BYTES: usize = 64 * 1024;
/// Longest part `Content-Type` (in chars) kept, and so echoed in an error.
pub const MAX_ECHOED_CONTENT_TYPE_CHARS: usize = 128;
/// Most `/recognize` bodies held in memory at once, from the first body byte
/// read until the response is ready. Each can hold up to `MAX_UPLOAD_BYTES`,
/// and a stalled client never finishes sending, so without a bound a few
/// hundred slow connections exhaust the Pi's RAM before the 4-way inference
/// semaphore is ever reached. 8 bodies cap that at 160 MiB while still leaving
/// room to queue behind the 4 inference slots.
pub const MAX_CONCURRENT_BODIES: usize = 8;
/// Longest a client may take to send one `/recognize` body. A body that is
/// still incomplete after this is answered with 408 and its slot freed.
pub const BODY_READ_TIMEOUT: Duration = Duration::from_secs(60);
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

/// What the handlers share: the recognition service and the upload bounds.
#[derive(Clone)]
struct HttpState {
    service: AnprService,
    /// One permit per `/recognize` body in flight (see [`MAX_CONCURRENT_BODIES`]).
    body_slots: Arc<Semaphore>,
    body_read_timeout: Duration,
}

/// The `:8000` ANPR router with CORS, timing and the 404/405 bodies.
pub fn router(service: AnprService) -> Router {
    router_with_body_limits(service, MAX_CONCURRENT_BODIES, BODY_READ_TIMEOUT)
}

/// [`router`] with its body limits given, so a test can use a few slots and a
/// short timeout instead of waiting out [`BODY_READ_TIMEOUT`].
pub fn router_with_body_limits(
    service: AnprService,
    max_bodies: usize,
    read_timeout: Duration,
) -> Router {
    let state = HttpState {
        service,
        body_slots: Arc::new(Semaphore::new(max_bodies)),
        body_read_timeout: read_timeout,
    };
    let recognize_route = post(recognize).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES));
    Router::new()
        .route("/", get(root))
        .route("/health", get(health))
        .route("/recognize", recognize_route)
        .fallback(responses::not_found)
        .method_not_allowed_fallback(responses::method_not_allowed)
        .with_state(state)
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
/// read; the body stream is then capped by `DefaultBodyLimit`. A body slot is
/// taken before the first body byte is read and kept until the response is
/// ready (so a queued upload counts too); no free slot is a 503 at once, and a
/// body not complete within `body_read_timeout` is a 408.
async fn recognize(State(state): State<HttpState>, request: Request) -> Response {
    if upload::declared_length_exceeds_cap(request.headers()) {
        return responses::payload_too_large();
    }
    let Ok(_body_slot) = Arc::clone(&state.body_slots).try_acquire_owned() else {
        return responses::too_many_uploads();
    };
    let read = tokio::time::timeout(state.body_read_timeout, upload::read_request(request));
    let upload = match read.await {
        Ok(Ok(upload)) => upload,
        Ok(Err(err)) => return responses::upload_error(err),
        Err(_elapsed) => return responses::body_read_timeout(),
    };
    match state.service.recognize(upload).await {
        Ok(body) => Json(body).into_response(),
        Err(err) => responses::recognize_error(&err),
    }
}
