//! Argus binary: logging, panic hook, non-fatal model warm-up and the ANPR
//! service (`GET /`, `GET /health`, `POST /recognize`) on 127.0.0.1:8000
//! (Task A10). B10 adds the hermes wiring and the console/captive listeners.

use std::{panic::PanicHookInfo, process::ExitCode};

use anpr::http::{BIND_ADDR, SERVICE_NAME, VERSION};
use anpr::service::{AnprService, warm_up_models};
use axum::{Router, http::HeaderName};
use tower_http::sensitive_headers::SetSensitiveHeadersLayer;
use tracing::{error, info};
use tracing_subscriber::{EnvFilter, filter::Directive};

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

/// Layers every listener shares: header values marked sensitive (redacted
/// wherever a header map is formatted).
fn with_common_layers(router: Router) -> Router {
    let sensitive = SENSITIVE_HEADERS.map(HeaderName::from_static);
    router.layer(SetSensitiveHeadersLayer::new(sensitive))
}

/// The `:8000` ANPR listener. It carries no `/api/*` routes; console and
/// captive listeners get their own routers (B10/C1/C4), never this one.
fn router(service: AnprService) -> Router {
    with_common_layers(anpr::http::router(service))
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

/// Non-fatal, as in Python's lifespan: the server starts even if a model
/// fails to load; `warm_up_models` logs which engines failed.
async fn warm_up() {
    info!("Starting {SERVICE_NAME} v{VERSION}...");
    if let Err(err) = tokio::task::spawn_blocking(warm_up_models).await {
        error!(error = %err, "model warm-up failed: task did not finish; continuing");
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

async fn serve(service: AnprService) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(BIND_ADDR).await?;
    info!(addr = %BIND_ADDR, "listening");
    axum::serve(listener, router(service))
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
    match serve(AnprService::production()).await {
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

    use std::net::{Ipv4Addr, SocketAddr};

    use anpr::config::Config;
    use anpr::pipeline::Pipeline;

    const ORIGIN: &str = "http://x.example";

    async fn spawn(router: Router) -> SocketAddr {
        let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move { axum::serve(listener, router).await.expect("serve") });
        addr
    }

    /// Stand-ins for the console (:8080) and captive (:80) routers until
    /// B10/C1/C4 land: they share only the common layers.
    fn stub_router() -> Router {
        with_common_layers(Router::new())
    }

    fn anpr_router() -> Router {
        router(AnprService::new(Pipeline::production(Config::new(false))))
    }

    async fn send(addr: SocketAddr, method: reqwest::Method, path: &str) -> reqwest::Response {
        reqwest::Client::new()
            .request(method, format!("http://{addr}{path}"))
            .header("Origin", ORIGIN)
            .send()
            .await
            .expect("request")
    }

    #[test]
    fn binds_loopback_port_8000_only() {
        assert!(BIND_ADDR.ip().is_loopback());
        assert!(!BIND_ADDR.ip().is_unspecified());
        assert_eq!(BIND_ADDR.port(), 8000);
    }

    #[tokio::test]
    async fn recognize_is_absent_from_the_console_and_captive_stubs() {
        for stub in [spawn(stub_router()).await, spawn(stub_router()).await] {
            let recognize = send(stub, reqwest::Method::POST, "/recognize").await;
            assert_eq!(recognize.status(), 404);
            assert!(
                recognize
                    .headers()
                    .get("access-control-allow-origin")
                    .is_none(),
                "CORS leaked onto a non-ANPR listener"
            );
        }
    }

    #[tokio::test]
    async fn api_routes_are_absent_from_the_anpr_listener() {
        let addr = spawn(anpr_router()).await;

        let api = send(addr, reqwest::Method::GET, "/api/status").await;
        let health = send(addr, reqwest::Method::GET, "/health").await;

        assert_eq!(api.status(), 404);
        assert_eq!(
            api.headers()
                .get("access-control-allow-origin")
                .map(|v| v.as_bytes()),
            Some(&b"*"[..])
        );
        assert_eq!(api.text().await.expect("body"), r#"{"detail":"Not Found"}"#);
        assert_eq!(
            health.text().await.expect("body"),
            r#"{"status":"healthy","service":"Argus ANPR Microservice","version":"dev"}"#
        );
    }

    #[test]
    fn capped_log_targets_all_parse() {
        for target in CAPPED_TARGETS {
            assert!(target.parse::<Directive>().is_ok(), "{target}");
        }
    }
}
