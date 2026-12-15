//! Argus binary. Skeleton (Task 0.2): logging, panic hook, model warm-up and
//! `GET /health` on 127.0.0.1:8000. Tasks A10/B10 replace the routing and wiring.

use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr},
    panic::PanicHookInfo,
    process::ExitCode,
};

use axum::{Json, Router, http::HeaderName, routing::get};
use serde::Serialize;
use tower_http::sensitive_headers::SetSensitiveHeadersLayer;
use tracing::{error, info, warn};
use tracing_subscriber::{EnvFilter, filter::Directive};

/// Loopback only: the service is never exposed on another interface.
const BIND_ADDR: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8000);
const SERVICE_NAME: &str = "Argus ANPR Microservice";
const VERSION: &str = "dev";
const WARM_UP_MODEL: &str = "yolo26n";
/// ONNX Runtime logs every graph transform at info; RUST_LOG can raise it.
const DEFAULT_LOG_FILTER: &str = "info,ort=warn";
/// Header values are redacted (`Sensitive`) wherever a header map is
/// formatted. No layer logs request or response headers.
const SENSITIVE_HEADERS: [&str; 3] = ["x-admin-secret", "x-api-key", "authorization"];
/// HTTP/TLS internals can log header details at debug/trace; always capped,
/// whatever RUST_LOG asks for.
const CAPPED_TARGETS: [&str; 5] = [
    "hyper=warn",
    "hyper_util=warn",
    "h2=warn",
    "reqwest=warn",
    "tower_http=warn",
];
/// Debug builds only: forces a panic after warm-up so the secret-leak test
/// can exercise the panic hook. Compiled out of release builds.
#[cfg(debug_assertions)]
const DEBUG_PANIC_ENV: &str = "ARGUS_DEBUG_PANIC";

#[derive(Serialize)]
struct Health {
    status: &'static str,
    service: &'static str,
    version: &'static str,
}

async fn health() -> Json<Health> {
    Json(Health {
        status: "healthy",
        service: SERVICE_NAME,
        version: VERSION,
    })
}

fn router() -> Router {
    let sensitive = SENSITIVE_HEADERS.map(HeaderName::from_static);
    Router::new()
        .route("/health", get(health))
        .layer(SetSensitiveHeadersLayer::new(sensitive))
}

fn init_logging() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(DEFAULT_LOG_FILTER));
    let filter = CAPPED_TARGETS
        .iter()
        .filter_map(|target| target.parse::<Directive>().ok())
        .fold(filter, EnvFilter::add_directive);
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();
}

/// Logs only where the panic happened and its message: no backtrace, no
/// environment, no captured state.
fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info: &PanicHookInfo<'_>| {
        let location = info.location().map_or_else(
            || "unknown".to_owned(),
            |l| format!("{}:{}", l.file(), l.line()),
        );
        let payload = info.payload();
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("non-string panic payload");
        error!(%location, message, "panic");
    }));
}

/// Non-fatal, as in Python: the server starts even if a model fails to load.
async fn warm_up() {
    match tokio::task::spawn_blocking(|| anpr::models::load_verified(WARM_UP_MODEL)).await {
        Ok(Ok(_session)) => info!(model = WARM_UP_MODEL, "model warm-up succeeded"),
        Ok(Err(err)) => {
            warn!(model = WARM_UP_MODEL, error = %err, "model warm-up failed; continuing")
        }
        Err(err) => {
            error!(model = WARM_UP_MODEL, error = %err, "model warm-up task failed; continuing")
        }
    }
}

#[cfg(debug_assertions)]
fn debug_panic_if_requested() {
    if std::env::var_os(DEBUG_PANIC_ENV).is_some() {
        panic!("debug panic requested via {DEBUG_PANIC_ENV}");
    }
}

async fn shutdown_signal() {
    let interrupt = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            error!(error = %err, "cannot listen for Ctrl-C");
            std::future::pending::<()>().await;
        }
    };
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(err) => {
                error!(error = %err, "cannot listen for SIGTERM");
                std::future::pending::<()>().await;
            }
        }
    };
    tokio::select! {
        () = interrupt => info!("interrupt received; shutting down"),
        () = terminate => info!("SIGTERM received; shutting down"),
    }
}

async fn serve() -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(BIND_ADDR).await?;
    info!(addr = %BIND_ADDR, "listening");
    axum::serve(listener, router())
        .with_graceful_shutdown(shutdown_signal())
        .await
}

#[tokio::main]
async fn main() -> ExitCode {
    init_logging();
    install_panic_hook();
    warm_up().await;
    #[cfg(debug_assertions)]
    debug_panic_if_requested();
    match serve().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            error!(error = %err, "server failed");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn health_body_matches_the_python_contract_byte_for_byte() {
        let Json(body) = health().await;
        let json = serde_json::to_string(&body).expect("serialises");
        assert_eq!(
            json,
            r#"{"status":"healthy","service":"Argus ANPR Microservice","version":"dev"}"#
        );
    }

    #[test]
    fn binds_loopback_port_8000_only() {
        assert!(BIND_ADDR.ip().is_loopback());
        assert_eq!(BIND_ADDR.port(), 8000);
    }

    #[test]
    fn capped_log_targets_all_parse() {
        for target in CAPPED_TARGETS {
            assert!(target.parse::<Directive>().is_ok(), "{target}");
        }
    }
}
