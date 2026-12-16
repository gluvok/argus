//! HTTP service tests (Task A10): ports of `tests/test_api_root.py`,
//! `tests/test_api_recognition.py`, `tests/test_concurrency_stress.py` and the
//! warm-up cases of `tests/test_hardening.py`, plus the Security revision 1
//! cases (upload cap, multipart field caps, permit held across the caller
//! timeout, panic isolation, 404/405 bodies, router isolation, bind guard), the
//! body slots and body read timeout, and an execution time that excludes decode.
//!
//! Expected bodies are literals recorded from the Python service (FastAPI
//! 0.165, Starlette 1.10) in the oracle image, not values recomputed by the
//! code under test. Requests go over a real TCP socket with a minimal HTTP/1.1
//! client so Content-Length and chunked framing are under the test's control.

use std::io::Cursor;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Once};
use std::time::{Duration, Instant};

use anpr::api_types::ServiceError;
use anpr::config::Config;
use anpr::detector::{DetectionResult, DetectorError, VehicleDetector, YoloBackend};
use anpr::http::{
    self, BIND_ADDR, BODY_READ_TIMEOUT, MAX_CONCURRENT_BODIES, MAX_MULTIPART_FIELDS,
    MAX_TEXT_FIELD_BYTES, MAX_UPLOAD_BYTES,
};
use anpr::image_input::{decode_image, make_dummy_frame};
use anpr::pipeline::{FastAlprTrait, Pipeline, RapidOcrTrait, VehicleDetectorTrait};
use anpr::service::{
    AnprService, MAX_CONCURRENT_INFERENCES, RecognizeError, Upload, WarmUpReport, warm_up_with,
};
use anpr::spatial::ExtractedPlate;
use image::{ImageFormat, Rgb, RgbImage};
use ndarray::{Array4, ArrayD, IxDyn};
use parking_lot::{Condvar, Mutex};
use regex::Regex;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

const REPO_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const BOUNDARY: &str = "argus-test-boundary-7d1e";
const IO_TIMEOUT: Duration = Duration::from_secs(300);
const POLL: Duration = Duration::from_millis(10);

const HEALTH_BODY: &str =
    r#"{"status":"healthy","service":"Argus ANPR Microservice","version":"dev"}"#;
const ROOT_BODY: &str =
    r#"{"name":"Argus ANPR Microservice","version":"dev","status":"running","docs":"/docs"}"#;
const ALLOWED_TYPES: &str = "Allowed types: image/jpeg, image/png, image/webp, image/bmp.";
const INTERNAL_MESSAGE: &str = "An internal server error occurred.";
/// The standard 43-byte 1x1 GIF89a.
const GIF_1X1: &[u8] = &[
    0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x01, 0x00, 0x01, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xFF, 0xFF, 0xFF, 0x21, 0xF9, 0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x2C, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x02, 0x44, 0x01, 0x00, 0x3B,
];

// --- Minimal HTTP/1.1 client ----------------------------------------------------

struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Reply {
    fn parse(raw: &[u8]) -> Self {
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap_or_else(|| {
                panic!("no header terminator in {:?}", String::from_utf8_lossy(raw))
            });
        let head = String::from_utf8_lossy(&raw[..split]).into_owned();
        let mut lines = head.split("\r\n");
        let status_line = lines.next().expect("status line");
        let status = status_line
            .split(' ')
            .nth(1)
            .and_then(|code| code.parse().ok())
            .expect("status code");
        let headers: Vec<(String, String)> = lines
            .filter_map(|line| line.split_once(':'))
            .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_owned()))
            .collect();
        let rest = &raw[split + 4..];
        let chunked = headers
            .iter()
            .any(|(n, v)| n == "transfer-encoding" && v.eq_ignore_ascii_case("chunked"));
        let body = if chunked {
            dechunk(rest)
        } else {
            rest.to_vec()
        };
        Self {
            status,
            headers,
            body,
        }
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|err| panic!("body is not JSON ({err}): {}", self.text()))
    }
}

fn dechunk(mut rest: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(eol) = rest.windows(2).position(|w| w == b"\r\n") {
        let size_text = String::from_utf8_lossy(&rest[..eol]).into_owned();
        let size = usize::from_str_radix(size_text.split(';').next().unwrap_or("").trim(), 16)
            .expect("chunk size");
        if size == 0 {
            break;
        }
        let start = eol + 2;
        out.extend_from_slice(&rest[start..start + size]);
        rest = &rest[start + size + 2..];
    }
    out
}

async fn read_reply(mut stream: impl AsyncRead + Unpin) -> Reply {
    let mut raw = Vec::new();
    // A reset after the reply (unread request bytes) must not hide the reply
    // bytes already received: they stay in `raw` whatever the result.
    let _ = stream.read_to_end(&mut raw).await;
    Reply::parse(&raw)
}

async fn exchange(addr: SocketAddr, request: Vec<u8>) -> Reply {
    tokio::time::timeout(IO_TIMEOUT, async move {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(&request).await.expect("write request");
        read_reply(stream).await
    })
    .await
    .expect("reply within the I/O timeout")
}

fn request(method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n");
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    if !body.is_empty() || method == "POST" {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("\r\n");
    let mut raw = head.into_bytes();
    raw.extend_from_slice(body);
    raw
}

async fn get(addr: SocketAddr, path: &str) -> Reply {
    exchange(addr, request("GET", path, &[], &[])).await
}

// --- Multipart builder ------------------------------------------------------------

struct Part {
    name: String,
    filename: Option<String>,
    content_type: Option<String>,
    data: Vec<u8>,
}

fn file_part(name: &str, filename: &str, content_type: &str, data: Vec<u8>) -> Part {
    Part {
        name: name.to_owned(),
        filename: Some(filename.to_owned()),
        content_type: Some(content_type.to_owned()),
        data,
    }
}

fn text_part(name: &str, value: &str) -> Part {
    Part {
        name: name.to_owned(),
        filename: None,
        content_type: None,
        data: value.as_bytes().to_vec(),
    }
}

fn part_head(part: &Part) -> Vec<u8> {
    let mut head = format!(
        "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{}\"",
        part.name
    );
    if let Some(filename) = &part.filename {
        head.push_str(&format!("; filename=\"{filename}\""));
    }
    head.push_str("\r\n");
    if let Some(content_type) = &part.content_type {
        head.push_str(&format!("Content-Type: {content_type}\r\n"));
    }
    head.push_str("\r\n");
    head.into_bytes()
}

fn multipart(parts: &[Part]) -> Vec<u8> {
    let mut body = Vec::new();
    for part in parts {
        body.extend(part_head(part));
        body.extend_from_slice(&part.data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend(format!("--{BOUNDARY}--\r\n").into_bytes());
    body
}

fn form_content_type() -> String {
    format!("multipart/form-data; boundary={BOUNDARY}")
}

async fn post_parts(addr: SocketAddr, parts: &[Part]) -> Reply {
    let content_type = form_content_type();
    let body = multipart(parts);
    exchange(
        addr,
        request(
            "POST",
            "/recognize",
            &[("Content-Type", &content_type)],
            &body,
        ),
    )
    .await
}

async fn post_file(addr: SocketAddr, filename: &str, content_type: &str, data: Vec<u8>) -> Reply {
    post_parts(addr, &[file_part("file", filename, content_type, data)]).await
}

// --- Fixtures -----------------------------------------------------------------------

fn encode(image: &RgbImage, format: ImageFormat) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    image.write_to(&mut buf, format).expect("encode fixture");
    buf.into_inner()
}

/// `tests/helpers.py::create_test_jpeg` equivalent.
fn jpeg(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    encode(
        &RgbImage::from_pixel(width, height, Rgb(rgb)),
        ImageFormat::Jpeg,
    )
}

fn png(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    encode(
        &RgbImage::from_pixel(width, height, Rgb(rgb)),
        ImageFormat::Png,
    )
}

/// `conftest.sample_image_bytes`: 100x100 red JPEG.
fn sample_jpeg() -> Vec<u8> {
    jpeg(100, 100, [255, 0, 0])
}

fn repo_file(relative: &str) -> Vec<u8> {
    std::fs::read(format!("{REPO_ROOT}/{relative}")).expect("read repo file")
}

// --- Mock engines -------------------------------------------------------------------

#[derive(Clone, Copy)]
struct NoPlates;

impl FastAlprTrait for NoPlates {
    fn run(&self, _image: &RgbImage) -> Result<Vec<String>, ServiceError> {
        Ok(Vec::new())
    }
}

impl RapidOcrTrait for NoPlates {
    fn recognize(&self, _image: &RgbImage) -> Result<Vec<ExtractedPlate>, ServiceError> {
        Ok(Vec::new())
    }
}

/// One-shot gate: `detect` blocks until the test opens it.
#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    opened: Condvar,
    entered: AtomicUsize,
}

impl Gate {
    fn wait(&self) {
        self.entered.fetch_add(1, Ordering::SeqCst);
        let mut open = self.open.lock();
        while !*open {
            self.opened.wait(&mut open);
        }
    }

    fn release(&self) {
        *self.open.lock() = true;
        self.opened.notify_all();
    }
}

/// Tracks how many `detect` calls run at the same time.
#[derive(Default)]
struct Tracker {
    active: AtomicUsize,
    peak: AtomicUsize,
}

enum Behavior {
    Empty,
    Humans(usize),
    Panic,
    Fail(ServiceError),
    Gate(Arc<Gate>),
    Track(Arc<Tracker>),
    Stamp(Arc<Mutex<Option<Instant>>>),
}

struct ScriptedDetector(Behavior);

impl VehicleDetectorTrait for ScriptedDetector {
    fn detect(&self, _image: &RgbImage) -> Result<DetectionResult, ServiceError> {
        let mut result = DetectionResult::default();
        match &self.0 {
            Behavior::Empty => {}
            Behavior::Humans(count) => result.human_count = *count,
            Behavior::Panic => panic!("simulated engine panic inside the blocking task"),
            Behavior::Fail(err) => return Err(err.clone()),
            Behavior::Gate(gate) => gate.wait(),
            Behavior::Track(tracker) => {
                let now = tracker.active.fetch_add(1, Ordering::SeqCst) + 1;
                tracker.peak.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(150));
                tracker.active.fetch_sub(1, Ordering::SeqCst);
            }
            Behavior::Stamp(slot) => *slot.lock() = Some(Instant::now()),
        }
        Ok(result)
    }
}

fn mock_service(behavior: Behavior) -> AnprService {
    AnprService::new(Pipeline::new(
        ScriptedDetector(behavior),
        NoPlates,
        NoPlates,
        Config::new(false),
    ))
}

static REPO_CWD: Once = Once::new();

/// Real engines. Model paths resolve against `models/` from the repo root
/// (the default `ARGUS_MODELS_DIR`), as in the other model-backed tests.
fn production_service() -> AnprService {
    REPO_CWD.call_once(|| {
        std::env::set_current_dir(REPO_ROOT).expect("set cwd to repo root");
    });
    AnprService::new(Pipeline::production(Config::new(false)))
}

/// Mirrors cascade.rs `FailingYolo`: an engine error carrying internal text.
struct FailingYolo;

impl YoloBackend for FailingYolo {
    fn run(&mut self, _input: Array4<f32>) -> Result<ArrayD<f32>, DetectorError> {
        Err(DetectorError::Inference(
            "onnx exploded 0xDEADBEEF".to_owned(),
        ))
    }
}

struct CountingYolo(Arc<AtomicUsize>);

impl YoloBackend for CountingYolo {
    fn run(&mut self, _input: Array4<f32>) -> Result<ArrayD<f32>, DetectorError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(ArrayD::zeros(IxDyn(&[1, 84, 8400])))
    }
}

async fn serve(service: AnprService) -> SocketAddr {
    serve_router(http::router(service)).await
}

/// [`serve`] with the body limits a test needs (a few slots, a short timeout).
async fn serve_with_limits(
    service: AnprService,
    max_bodies: usize,
    read_timeout: Duration,
) -> SocketAddr {
    serve_router(http::router_with_body_limits(
        service,
        max_bodies,
        read_timeout,
    ))
    .await
}

async fn serve_router(router: axum::Router) -> SocketAddr {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve");
    });
    addr
}

fn upload(bytes: Vec<u8>, content_type: &str, filename: &str) -> Upload {
    Upload {
        bytes,
        content_type: Some(content_type.to_owned()),
        filename: Some(filename.to_owned()),
    }
}

async fn wait_for(what: &str, condition: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(POLL).await;
    }
}

// --- Log capture ----------------------------------------------------------------------

static CAPTURED: Mutex<Vec<(Level, String)>> = Mutex::new(Vec::new());
static INSTALL_CAPTURE: Once = Once::new();

struct CaptureSubscriber;

struct LineVisitor(String);

impl Visit for LineVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0.insert_str(0, &format!("{value:?}"));
        } else {
            self.0.push_str(&format!(" {}={value:?}", field.name()));
        }
    }
}

impl Subscriber for CaptureSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        *metadata.level() <= Level::INFO
    }
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut visitor = LineVisitor(String::new());
        event.record(&mut visitor);
        CAPTURED.lock().push((*event.metadata().level(), visitor.0));
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

/// Install the process-wide capture (server tasks log on runtime threads).
fn install_capture() {
    INSTALL_CAPTURE.call_once(|| {
        tracing::subscriber::set_global_default(CaptureSubscriber)
            .expect("no other global tracing subscriber in this test binary");
    });
}

fn captured_since(mark: usize) -> Vec<(Level, String)> {
    CAPTURED.lock()[mark..].to_vec()
}

fn capture_mark() -> usize {
    install_capture();
    CAPTURED.lock().len()
}

// --- Assertion helpers ------------------------------------------------------------------

/// Every key of Python `APIErrorResponse`, in order, with a UTC µs `Z` stamp.
fn assert_api_error(reply: &Reply, status: u16, message: &str, error_type: &str, details: &Value) {
    assert_eq!(reply.status, status, "body: {}", reply.text());
    assert_eq!(reply.header("content-type"), Some("application/json"));
    let body = reply.json();
    let text = reply.text();
    let mut keys = Vec::new();
    let mut rest = text.as_str();
    // Top-level keys on the wire, in order (`serde_json::Value` sorts them).
    for key in [
        "success",
        "status_code",
        "message",
        "error_type",
        "details",
        "timestamp",
    ] {
        let needle = format!("\"{key}\":");
        let at = rest
            .find(&needle)
            .unwrap_or_else(|| panic!("{key} missing or out of order: {text}"));
        keys.push(key);
        rest = &rest[at + needle.len()..];
    }
    assert!(
        text.starts_with(r#"{"success":false,"status_code":"#),
        "{text}"
    );
    assert_eq!(body.as_object().expect("object").len(), keys.len());
    assert_eq!(body["success"], json!(false));
    assert_eq!(body["status_code"], json!(status));
    assert_eq!(body["message"], json!(message));
    assert_eq!(body["error_type"], json!(error_type));
    assert_eq!(&body["details"], details);
    let stamp = Regex::new(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$").expect("regex");
    let timestamp = body["timestamp"].as_str().expect("timestamp string");
    assert!(stamp.is_match(timestamp), "timestamp {timestamp:?}");
}

fn assert_process_time(reply: &Reply) {
    let raw = reply
        .header("x-process-time-ms")
        .unwrap_or_else(|| panic!("missing X-Process-Time-Ms on {}", reply.status));
    assert!(
        Regex::new(r"^\d+\.\d{2}$").expect("regex").is_match(raw),
        "X-Process-Time-Ms {raw:?} is not formatted with 2 decimals"
    );
    assert!(raw.parse::<f64>().expect("float") >= 0.0);
}

fn missing_file_details() -> Value {
    json!([{"type": "missing", "loc": ["body", "file"], "msg": "Field required", "input": null}])
}

// --- test_api_root.py ----------------------------------------------------------------------

#[tokio::test]
async fn test_health_endpoint() {
    let addr = serve(mock_service(Behavior::Empty)).await;

    let reply = get(addr, "/health").await;

    assert_eq!(reply.status, 200);
    assert_eq!(reply.header("content-type"), Some("application/json"));
    assert_eq!(reply.text(), HEALTH_BODY);
}

#[tokio::test]
async fn test_root_endpoint() {
    let addr = serve(mock_service(Behavior::Empty)).await;

    let reply = get(addr, "/").await;

    assert_eq!(reply.status, 200);
    assert_eq!(reply.text(), ROOT_BODY);
}

#[tokio::test]
async fn test_process_time_header_on_every_response() {
    let addr = serve(mock_service(Behavior::Empty)).await;

    let ok = get(addr, "/").await;
    let not_found = get(addr, "/nope").await;
    let invalid = post_parts(addr, &[]).await;

    assert_eq!(
        (ok.status, not_found.status, invalid.status),
        (200, 404, 422)
    );
    for reply in [&ok, &not_found, &invalid] {
        assert_process_time(reply);
    }
}

#[tokio::test]
async fn test_request_logging_without_headers() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let mark = capture_mark();
    let secret = "SENTINEL-api-key-5e0a11";

    let reply = exchange(
        addr,
        request(
            "GET",
            "/logging-probe-health",
            &[
                ("X-Api-Key", secret),
                ("Authorization", &format!("Bearer {secret}")),
            ],
            &[],
        ),
    )
    .await;

    assert_eq!(reply.status, 404);
    let lines = captured_since(mark);
    let has = |needle: &str| lines.iter().any(|(_, line)| line.contains(needle));
    assert!(
        has("Incoming request: GET /logging-probe-health"),
        "{lines:?}"
    );
    assert!(
        has("Completed request: GET /logging-probe-health -> 404"),
        "{lines:?}"
    );
    assert!(
        !has("SENTINEL"),
        "a header value reached the logs: {lines:?}"
    );
}

#[test]
fn test_lifespan_warmup_warning() {
    let mark = capture_mark();

    let report = warm_up_with(|| false, || true, || true);

    assert_eq!(
        report,
        WarmUpReport {
            detector: false,
            ocr: true
        }
    );
    let lines: Vec<_> = captured_since(mark)
        .into_iter()
        .filter(|(_, line)| line.contains("warm-up"))
        .collect();
    assert!(
        lines
            .iter()
            .any(|(level, line)| *level == Level::WARN && line.contains("model warm-up failed")),
        "{lines:?}"
    );
    assert!(!lines.iter().any(|(_, line)| line.contains("successfully")));
}

#[tokio::test]
async fn test_exception_handlers() {
    let validation = serve(mock_service(Behavior::Empty)).await;
    let generic = serve(mock_service(Behavior::Panic)).await;

    let invalid = post_parts(validation, &[]).await;
    let crashed = post_file(generic, "a.jpg", "image/jpeg", sample_jpeg()).await;

    assert_api_error(
        &invalid,
        422,
        "Request validation error.",
        "RequestValidationError",
        &missing_file_details(),
    );
    assert_api_error(
        &crashed,
        500,
        INTERNAL_MESSAGE,
        "InternalServerError",
        &Value::Null,
    );
}

// --- test_api_recognition.py ------------------------------------------------------------------

#[tokio::test]
async fn test_recognize_empty_file() {
    let addr = serve(mock_service(Behavior::Empty)).await;

    let reply = post_file(addr, "empty.jpg", "image/jpeg", Vec::new()).await;

    assert_api_error(
        &reply,
        400,
        "Uploaded image file is empty.",
        "InvalidImageError",
        &Value::Null,
    );
}

#[tokio::test]
async fn test_recognize_text_field_instead_of_file_is_422() {
    let addr = serve(mock_service(Behavior::Empty)).await;

    let reply = post_parts(addr, &[text_part("file", "not-a-file")]).await;

    let details = json!([{
        "type": "value_error",
        "loc": ["body", "file"],
        "msg": "Value error, Expected UploadFile, received: <class 'str'>",
        "input": "not-a-file",
        "ctx": {"error": {}}
    }]);
    assert_api_error(
        &reply,
        422,
        "Request validation error.",
        "RequestValidationError",
        &details,
    );
}

#[tokio::test]
async fn test_recognize_missing_file_field_is_422() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let other = file_part("other", "a.jpg", "image/jpeg", sample_jpeg());

    let wrong_name = post_parts(addr, &[other]).await;
    let no_body = exchange(addr, request("POST", "/recognize", &[], &[])).await;
    let json_body = exchange(
        addr,
        request(
            "POST",
            "/recognize",
            &[("Content-Type", "application/json")],
            br#"{"a":1}"#,
        ),
    )
    .await;

    for reply in [&wrong_name, &no_body, &json_body] {
        assert_api_error(
            reply,
            422,
            "Request validation error.",
            "RequestValidationError",
            &missing_file_details(),
        );
    }
}

#[tokio::test]
async fn test_recognize_invalid_image_bytes() {
    let addr = serve(mock_service(Behavior::Empty)).await;

    let reply = post_file(
        addr,
        "corrupt.jpg",
        "image/jpeg",
        b"not-a-valid-image-stream".to_vec(),
    )
    .await;

    assert_api_error(
        &reply,
        400,
        "Uploaded file is not a valid image.",
        "InvalidImageError",
        &Value::Null,
    );
    assert!(!reply.text().contains("0x"));
}

#[tokio::test]
async fn test_recognize_sample_image() {
    let addr = serve(production_service()).await;

    let reply = post_file(addr, "test.jpg", "image/jpeg", sample_jpeg()).await;

    assert_eq!(reply.status, 200, "{}", reply.text());
    let body = reply.json();
    assert_eq!(body["results"], json!([]));
    assert_eq!(body["human_count"], json!(0));
    assert!(body["execution_time_ms"].as_f64().expect("float") >= 0.0);
}

#[tokio::test]
async fn test_recognize_real_image_matches_python_golden() {
    let addr = serve(production_service()).await;
    let golden: Value =
        serde_json::from_slice(&repo_file("crates/anpr/tests/golden/recognize/1.json"))
            .expect("golden JSON");

    let reply = post_file(addr, "1.jpg", "image/jpeg", repo_file("tests/images/1.jpg")).await;

    assert_eq!(reply.status, 200, "{}", reply.text());
    let body = reply.json();
    assert_eq!(body["human_count"], golden["human_count"]);
    let results = body["results"].as_array().expect("results");
    let expected = golden["results"].as_array().expect("golden results");
    assert_eq!(results.len(), expected.len(), "{body}");
    let elapsed = body["execution_time_ms"].as_f64().expect("float");
    for (got, want) in results.iter().zip(expected) {
        assert_eq!(got["plate"], want["plate"]);
        for (g, w) in got["vehicle_box"]
            .as_array()
            .expect("box")
            .iter()
            .zip(want["vehicle_box"].as_array().expect("golden box"))
        {
            let (g, w) = (g.as_i64().expect("int"), w.as_i64().expect("int"));
            assert!((g - w).abs() <= 4, "box {got} vs golden {want}");
        }
        assert!(got["execution_time_ms"].as_f64().expect("float") > 0.0);
        assert_eq!(got["execution_time_ms"].as_f64(), Some(elapsed));
    }
}

#[tokio::test]
async fn test_recognize_rejects_unsupported_content_type() {
    let addr = serve(mock_service(Behavior::Empty)).await;

    let reply = post_file(addr, "notes.txt", "text/plain", b"just some text".to_vec()).await;

    let message = format!("Unsupported content type 'text/plain'. {ALLOWED_TYPES}");
    assert_api_error(&reply, 400, &message, "InvalidImageError", &Value::Null);
}

#[tokio::test]
async fn test_recognize_rejects_spoofed_mime_type() {
    let addr = serve(mock_service(Behavior::Empty)).await;

    let reply = post_file(addr, "fake.jpg", "image/jpeg", b"not-a-real-jpeg".to_vec()).await;

    assert_eq!(reply.status, 400);
    assert_eq!(reply.json()["success"], json!(false));
    assert_eq!(reply.json()["error_type"], json!("InvalidImageError"));
}

#[tokio::test]
async fn test_recognize_rejects_unsupported_image_format() {
    let addr = serve(mock_service(Behavior::Empty)).await;

    let declared_gif = post_file(addr, "animated.gif", "image/gif", GIF_1X1.to_vec()).await;
    let sniffed_gif = post_file(addr, "animated.jpg", "image/jpeg", GIF_1X1.to_vec()).await;

    let declared = format!("Unsupported content type 'image/gif'. {ALLOWED_TYPES}");
    assert_api_error(
        &declared_gif,
        400,
        &declared,
        "InvalidImageError",
        &Value::Null,
    );
    assert_api_error(
        &sniffed_gif,
        400,
        "Unsupported image format 'GIF'. Allowed formats: BMP, JPEG, MPO, PNG, WEBP.",
        "InvalidImageError",
        &Value::Null,
    );
}

#[tokio::test]
async fn test_recognize_accepts_valid_png() {
    let addr = serve(production_service()).await;

    let reply = post_file(addr, "test.png", "image/png", png(100, 100, [0, 255, 0])).await;

    assert_eq!(reply.status, 200, "{}", reply.text());
    let body = reply.json();
    assert!(body["results"].is_array());
    assert!(body["execution_time_ms"].as_f64().expect("float") >= 0.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_recognize_decodes_upload_inside_semaphore() {
    let gate = Arc::new(Gate::default());
    let service = mock_service(Behavior::Gate(Arc::clone(&gate)));
    let addr = serve(service.clone()).await;

    let pending = tokio::spawn(post_file(addr, "a.jpg", "image/jpeg", sample_jpeg()));
    wait_for("the request to reach the cascade", || {
        gate.entered.load(Ordering::SeqCst) == 1
    })
    .await;
    let held = service.available_permits();
    gate.release();
    let reply = pending.await.expect("request task");

    assert_eq!(held, MAX_CONCURRENT_INFERENCES - 1);
    assert_eq!(reply.status, 200);
    wait_for("the permit to return", || {
        service.available_permits() == MAX_CONCURRENT_INFERENCES
    })
    .await;
}

// --- test_concurrency_stress.py --------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_concurrent_inference_thread_safety() {
    // This test is about the engines under 10 simultaneous requests, so every
    // request must get a body slot; admission (the production 8 slots) has its
    // own tests below.
    let addr = serve_with_limits(production_service(), 10, BODY_READ_TIMEOUT).await;
    let frame = jpeg(640, 480, [200, 200, 200]);

    let tasks: Vec<_> = (0..10)
        .map(|i| {
            let frame = frame.clone();
            tokio::spawn(
                async move { post_file(addr, &format!("{i}.jpg"), "image/jpeg", frame).await },
            )
        })
        .collect();

    for task in tasks {
        let reply = task.await.expect("request task");
        assert_eq!(reply.status, 200, "{}", reply.text());
        let body = reply.json();
        assert_eq!(body["results"], json!([]));
        assert!(body["execution_time_ms"].as_f64().expect("float") >= 0.0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_at_most_four_inferences_run_at_once() {
    let tracker = Arc::new(Tracker::default());
    let addr = serve(mock_service(Behavior::Track(Arc::clone(&tracker)))).await;

    let tasks: Vec<_> = (0..8)
        .map(|_| tokio::spawn(post_file(addr, "a.jpg", "image/jpeg", sample_jpeg())))
        .collect();
    for task in tasks {
        assert_eq!(task.await.expect("request task").status, 200);
    }

    assert_eq!(
        tracker.peak.load(Ordering::SeqCst),
        MAX_CONCURRENT_INFERENCES
    );
}

// --- test_hardening.py warm-up cases --------------------------------------------------------

#[test]
fn test_vehicle_detector_warmup() {
    let calls = Arc::new(AtomicUsize::new(0));
    let detector = VehicleDetector::with_backend(CountingYolo(Arc::clone(&calls)));

    assert!(detector.warm_up());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn test_make_dummy_frame() {
    let frame = make_dummy_frame(64, 128);

    assert_eq!(frame.dimensions(), (128, 64));
    assert_eq!(frame.as_raw().len(), 64 * 128 * 3);
    assert!(frame.as_raw().iter().all(|&byte| byte == 0));
}

#[test]
fn test_ocr_engines_warmup() {
    let fast = AtomicUsize::new(0);
    let rapid = AtomicUsize::new(0);
    let mark = capture_mark();

    let report = warm_up_with(
        || true,
        || fast.fetch_add(1, Ordering::SeqCst) == 0,
        || rapid.fetch_add(1, Ordering::SeqCst) == 0,
    );

    assert_eq!(
        report,
        WarmUpReport {
            detector: true,
            ocr: true
        }
    );
    assert_eq!((fast.into_inner(), rapid.into_inner()), (1, 1));
    assert!(
        captured_since(mark)
            .iter()
            .any(|(_, line)| line.contains("pre-warmed, and verified successfully"))
    );
}

#[test]
fn test_ocr_warmup_failure_is_non_fatal() {
    let rapid = AtomicUsize::new(0);

    let report = warm_up_with(
        || true,
        || panic!("corrupt model"),
        || rapid.fetch_add(1, Ordering::SeqCst) == 0,
    );

    assert_eq!(
        report,
        WarmUpReport {
            detector: true,
            ocr: false
        }
    );
    assert_eq!(
        rapid.into_inner(),
        1,
        "RapidOCR still warms after Fast-ALPR fails"
    );
}

#[tokio::test]
async fn test_failed_warm_up_still_serves_health() {
    let report = tokio::task::spawn_blocking(|| warm_up_with(|| false, || false, || false))
        .await
        .expect("warm-up never panics");
    let addr = serve(mock_service(Behavior::Empty)).await;

    let reply = get(addr, "/health").await;

    assert!(!report.all_ok());
    assert_eq!(reply.status, 200);
    assert_eq!(reply.text(), HEALTH_BODY);
}

// --- Upload cap (Security revision 1) -----------------------------------------------------

fn too_large_message() -> String {
    "Request body exceeds the maximum upload size of 20 MiB.".to_owned()
}

#[tokio::test]
async fn test_content_length_over_cap_is_413_without_reading_the_body() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let content_type = form_content_type();
    let declared = (MAX_UPLOAD_BYTES + 1).to_string();
    let head = format!(
        "POST /recognize HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
         Content-Type: {content_type}\r\nContent-Length: {declared}\r\n\r\n"
    );

    // Only the head is sent: a 413 proves the cap is checked before any read.
    let reply = exchange(addr, head.into_bytes()).await;

    assert_api_error(
        &reply,
        413,
        &too_large_message(),
        "PayloadTooLarge",
        &Value::Null,
    );
    assert_process_time(&reply);
}

#[tokio::test]
async fn test_body_exactly_at_cap_is_accepted_for_parsing() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let mut part = file_part("file", "big.jpg", "image/jpeg", Vec::new());
    let overhead = multipart(&[file_part("file", "big.jpg", "image/jpeg", Vec::new())]).len();
    part.data = vec![0_u8; MAX_UPLOAD_BYTES - overhead];
    let body = multipart(&[part]);
    assert_eq!(body.len(), MAX_UPLOAD_BYTES);

    let content_type = form_content_type();
    let reply = exchange(
        addr,
        request(
            "POST",
            "/recognize",
            &[("Content-Type", &content_type)],
            &body,
        ),
    )
    .await;

    assert_api_error(
        &reply,
        400,
        "Uploaded file is not a valid image.",
        "InvalidImageError",
        &Value::Null,
    );
}

async fn write_chunk(
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    data: &[u8],
) -> std::io::Result<()> {
    writer
        .write_all(format!("{:x}\r\n", data.len()).as_bytes())
        .await?;
    writer.write_all(data).await?;
    writer.write_all(b"\r\n").await
}

/// Streams exactly `MAX_UPLOAD_BYTES + 1` body bytes in chunked framing and
/// never sends the terminating chunk, so the server can only answer by
/// enforcing the cap on the stream itself.
async fn stream_over_cap(
    mut writer: tokio::net::tcp::OwnedWriteHalf,
) -> tokio::net::tcp::OwnedWriteHalf {
    let content_type = form_content_type();
    let head = format!(
        "POST /recognize HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
         Content-Type: {content_type}\r\nTransfer-Encoding: chunked\r\n\r\n"
    );
    let preamble = part_head(&file_part("file", "big.jpg", "image/jpeg", Vec::new()));
    let block = vec![0_u8; 1 << 20];
    let mut sent = preamble.len();
    let mut result = writer.write_all(head.as_bytes()).await;
    if result.is_ok() {
        result = write_chunk(&mut writer, &preamble).await;
    }
    while result.is_ok() && sent <= MAX_UPLOAD_BYTES {
        let n = block.len().min(MAX_UPLOAD_BYTES + 1 - sent);
        result = write_chunk(&mut writer, &block[..n]).await;
        sent += n;
    }
    writer
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_chunked_body_over_cap_is_413() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let stream = TcpStream::connect(addr).await.expect("connect");
    let (reader, writer) = stream.into_split();

    // The write half stays open (no FIN) until the reply has been read.
    let writer_task = tokio::spawn(stream_over_cap(writer));
    let reply = tokio::time::timeout(IO_TIMEOUT, read_reply(reader))
        .await
        .expect("reply within the I/O timeout");
    drop(writer_task.await.expect("writer task"));

    assert_api_error(
        &reply,
        413,
        &too_large_message(),
        "PayloadTooLarge",
        &Value::Null,
    );
}

// --- Body slots and read timeout ---------------------------------------------------------

const BUSY_MESSAGE: &str = "Too many uploads are in progress. Try again shortly.";
const READ_TIMEOUT_MESSAGE: &str = "Timed out waiting for the request body.";

/// Opens a connection, sends the head of a multipart upload that promises
/// 1000 more bytes than it ever sends, and part of the body. The server keeps
/// reading until the returned stream is dropped or the read timeout passes.
async fn open_stalled_upload(addr: SocketAddr) -> TcpStream {
    let body = multipart(&[file_part("file", "a.jpg", "image/jpeg", sample_jpeg())]);
    let content_type = form_content_type();
    let head = format!(
        "POST /recognize HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
         Content-Type: {content_type}\r\nContent-Length: {}\r\n\r\n",
        body.len() + 1000
    );
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream.write_all(head.as_bytes()).await.expect("write head");
    stream
        .write_all(&body[..body.len() / 2])
        .await
        .expect("write half of the body");
    stream
}

/// A request with no `file` part: 422 when it gets a body slot, 503 when none
/// is free. It is retried until the wanted outcome shows, since the server
/// takes a slot only once it has read a stalled upload's head.
async fn probe_until(addr: SocketAddr, busy: bool) -> Reply {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let reply = post_parts(addr, &[]).await;
        if (reply.status == 503) == busy {
            return reply;
        }
        assert!(
            Instant::now() < deadline,
            "never saw busy={busy}; last reply {}: {}",
            reply.status,
            reply.text()
        );
        tokio::time::sleep(POLL).await;
    }
}

#[test]
fn test_body_limit_constants() {
    assert_eq!(MAX_CONCURRENT_BODIES, 8);
    assert_eq!(BODY_READ_TIMEOUT, Duration::from_secs(60));
}

#[tokio::test]
async fn test_ninth_concurrent_stalled_upload_is_503_while_eight_are_in_flight() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let mut stalled = Vec::new();
    for _ in 0..MAX_CONCURRENT_BODIES {
        stalled.push(open_stalled_upload(addr).await);
    }

    let reply = probe_until(addr, true).await;

    assert_api_error(
        &reply,
        503,
        BUSY_MESSAGE,
        "ServiceUnavailable",
        &Value::Null,
    );
    assert_process_time(&reply);
    assert_eq!(stalled.len(), MAX_CONCURRENT_BODIES);
}

#[tokio::test]
async fn test_content_length_precheck_still_wins_when_every_slot_is_taken() {
    let addr = serve_with_limits(mock_service(Behavior::Empty), 1, BODY_READ_TIMEOUT).await;
    let _stalled = open_stalled_upload(addr).await;
    probe_until(addr, true).await;
    let content_type = form_content_type();
    let head = format!(
        "POST /recognize HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
         Content-Type: {content_type}\r\nContent-Length: {}\r\n\r\n",
        MAX_UPLOAD_BYTES + 1
    );

    let reply = exchange(addr, head.into_bytes()).await;

    assert_api_error(
        &reply,
        413,
        &too_large_message(),
        "PayloadTooLarge",
        &Value::Null,
    );
}

#[tokio::test]
async fn test_body_slot_is_released_after_success_and_after_each_error() {
    // One slot: any request that kept it would make the next one a 503.
    let addr = serve_with_limits(mock_service(Behavior::Empty), 1, BODY_READ_TIMEOUT).await;

    let completed = post_file(addr, "a.jpg", "image/jpeg", sample_jpeg()).await;
    let missing_file = post_parts(addr, &[]).await;
    let invalid_image = post_file(addr, "a.jpg", "image/jpeg", b"not an image".to_vec()).await;
    let unsupported_type = post_file(addr, "a.gif", "image/gif", GIF_1X1.to_vec()).await;
    let after_all = post_file(addr, "a.jpg", "image/jpeg", sample_jpeg()).await;

    assert_eq!(
        [
            completed.status,
            missing_file.status,
            invalid_image.status,
            unsupported_type.status,
            after_all.status
        ],
        [200, 422, 400, 400, 200]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_body_slot_is_held_while_the_upload_is_being_recognized() {
    let gate = Arc::new(Gate::default());
    let service = mock_service(Behavior::Gate(Arc::clone(&gate)));
    let addr = serve_with_limits(service, 1, BODY_READ_TIMEOUT).await;
    let pending = tokio::spawn(post_file(addr, "a.jpg", "image/jpeg", sample_jpeg()));
    wait_for("the request to reach the cascade", || {
        gate.entered.load(Ordering::SeqCst) == 1
    })
    .await;

    // The body is fully read, but the request still owns the only slot.
    let while_running = post_parts(addr, &[]).await;
    gate.release();
    let finished = pending.await.expect("request task");
    let after = post_parts(addr, &[]).await;

    assert_api_error(
        &while_running,
        503,
        BUSY_MESSAGE,
        "ServiceUnavailable",
        &Value::Null,
    );
    assert_eq!(finished.status, 200, "{}", finished.text());
    assert_eq!(after.status, 422, "{}", after.text());
}

#[tokio::test]
async fn test_body_slot_is_released_when_the_client_drops_the_connection() {
    let addr = serve_with_limits(mock_service(Behavior::Empty), 1, BODY_READ_TIMEOUT).await;
    let stalled = open_stalled_upload(addr).await;
    probe_until(addr, true).await;

    drop(stalled);

    let reply = probe_until(addr, false).await;
    assert_eq!(reply.status, 422, "{}", reply.text());
}

#[tokio::test]
async fn test_stalled_body_is_408_after_the_read_timeout_and_frees_its_slot() {
    let timeout = Duration::from_millis(300);
    let addr = serve_with_limits(mock_service(Behavior::Empty), 1, timeout).await;
    let started = Instant::now();
    let stalled = open_stalled_upload(addr).await;

    let reply = tokio::time::timeout(IO_TIMEOUT, read_reply(stalled))
        .await
        .expect("reply within the I/O timeout");

    assert!(
        started.elapsed() >= timeout,
        "answered after {:?}, before the {timeout:?} limit",
        started.elapsed()
    );
    assert_api_error(
        &reply,
        408,
        READ_TIMEOUT_MESSAGE,
        "RequestTimeout",
        &Value::Null,
    );
    assert_process_time(&reply);
    let after = post_parts(addr, &[]).await;
    assert_eq!(after.status, 422, "{}", after.text());
}

// --- Multipart field caps ------------------------------------------------------------------

#[tokio::test]
async fn test_extra_fields_under_the_caps_are_discarded() {
    let addr = serve(mock_service(Behavior::Humans(2))).await;
    let parts = [
        text_part("note", "ignored"),
        file_part("other", "x.bin", "application/octet-stream", vec![7; 4096]),
        file_part("file", "a.jpg", "image/jpeg", sample_jpeg()),
    ];

    let reply = post_parts(addr, &parts).await;

    assert_eq!(reply.status, 200, "{}", reply.text());
    assert_eq!(reply.json()["human_count"], json!(2));
}

#[tokio::test]
async fn test_too_many_fields_is_rejected() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let mut parts: Vec<Part> = (0..MAX_MULTIPART_FIELDS)
        .map(|i| text_part(&format!("extra{i}"), "x"))
        .collect();
    parts.push(file_part("file", "a.jpg", "image/jpeg", sample_jpeg()));

    let reply = post_parts(addr, &parts).await;

    assert_eq!(reply.status, 400);
    assert_eq!(
        reply.text(),
        r#"{"detail":"Too many fields. Maximum number of fields is 16."}"#
    );
}

#[tokio::test]
async fn test_oversized_text_field_is_rejected() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let big = "a".repeat(MAX_TEXT_FIELD_BYTES + 1);
    let parts = [
        text_part("note", &big),
        file_part("file", "a.jpg", "image/jpeg", sample_jpeg()),
    ];

    let reply = post_parts(addr, &parts).await;

    assert_eq!(reply.status, 400);
    assert_eq!(
        reply.text(),
        r#"{"detail":"Part exceeded maximum size of 64KB."}"#
    );
}

/// Starlette's form is a multi-dict and FastAPI reads the last `file` value.
#[tokio::test]
async fn test_last_file_part_wins() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let parts = [
        file_part("file", "a.jpg", "image/jpeg", sample_jpeg()),
        file_part("file", "e.jpg", "image/jpeg", Vec::new()),
    ];

    let reply = post_parts(addr, &parts).await;

    assert_api_error(
        &reply,
        400,
        "Uploaded image file is empty.",
        "InvalidImageError",
        &Value::Null,
    );
}

#[tokio::test]
async fn test_malformed_multipart_is_400() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let content_type = form_content_type();
    let truncated = format!(
        "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.jpg\"\r\n\r\nabc"
    );

    let reply = exchange(
        addr,
        request(
            "POST",
            "/recognize",
            &[("Content-Type", &content_type)],
            truncated.as_bytes(),
        ),
    )
    .await;

    assert_eq!(reply.status, 400);
    assert_eq!(
        reply.text(),
        r#"{"detail":"There was an error parsing the body"}"#
    );
}

// --- Semaphore permit across the caller timeout ----------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_permit_is_held_until_the_blocking_task_ends_after_a_timeout() {
    let gate = Arc::new(Gate::default());
    let service = mock_service(Behavior::Gate(Arc::clone(&gate)));

    let outcome = service
        .recognize_within(
            upload(sample_jpeg(), "image/jpeg", "a.jpg"),
            Duration::from_millis(100),
        )
        .await;

    assert!(
        matches!(outcome, Err(RecognizeError::Timeout)),
        "{outcome:?}"
    );
    assert_eq!(gate.entered.load(Ordering::SeqCst), 1);
    // The caller gave up, but the blocking job is still running: its slot stays taken.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(service.available_permits(), MAX_CONCURRENT_INFERENCES - 1);

    gate.release();
    wait_for("the abandoned job to release its permit", || {
        service.available_permits() == MAX_CONCURRENT_INFERENCES
    })
    .await;
}

// --- Panic and engine failures --------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_engine_panic_is_500_and_the_service_keeps_serving() {
    let service = mock_service(Behavior::Panic);
    let addr = serve(service.clone()).await;

    let crashed = post_file(addr, "a.jpg", "image/jpeg", sample_jpeg()).await;
    let health = get(addr, "/health").await;

    assert_api_error(
        &crashed,
        500,
        INTERNAL_MESSAGE,
        "InternalServerError",
        &Value::Null,
    );
    assert!(!crashed.text().contains("simulated"), "panic text leaked");
    assert_process_time(&crashed);
    assert_eq!(health.status, 200);
    wait_for("the panicked job to release its permit", || {
        service.available_permits() == MAX_CONCURRENT_INFERENCES
    })
    .await;
}

#[tokio::test]
async fn test_detector_failure_is_internal_server_error() {
    let service = AnprService::new(Pipeline::new(
        VehicleDetector::with_backend(FailingYolo),
        NoPlates,
        NoPlates,
        Config::new(false),
    ));
    let addr = serve(service).await;

    let reply = post_file(addr, "a.jpg", "image/jpeg", sample_jpeg()).await;

    assert_api_error(
        &reply,
        500,
        INTERNAL_MESSAGE,
        "InternalServerError",
        &Value::Null,
    );
    assert!(!reply.text().contains("DEADBEEF"));
}

#[tokio::test]
async fn test_service_error_mapping_by_status() {
    let internal = ServiceError::new("engine detail 0xBAD", 503);
    let client = ServiceError::new("Plate service rejected the request.", 409);
    let internal_addr = serve(mock_service(Behavior::Fail(internal))).await;
    let client_addr = serve(mock_service(Behavior::Fail(client))).await;

    let hidden = post_file(internal_addr, "a.jpg", "image/jpeg", sample_jpeg()).await;
    let shown = post_file(client_addr, "a.jpg", "image/jpeg", sample_jpeg()).await;

    assert_api_error(
        &hidden,
        500,
        INTERNAL_MESSAGE,
        "InternalServerError",
        &Value::Null,
    );
    assert_api_error(
        &shown,
        409,
        "Plate service rejected the request.",
        "ANPRServiceError",
        &Value::Null,
    );
}

// --- 404 / 405, CORS, router isolation, bind guard ---------------------------------------------

#[tokio::test]
async fn test_not_found_and_method_not_allowed_bodies() {
    let addr = serve(mock_service(Behavior::Empty)).await;

    let not_found = get(addr, "/api/status").await;
    let wrong_method = get(addr, "/recognize").await;
    let put_root = exchange(addr, request("PUT", "/", &[], &[])).await;

    assert_eq!(not_found.status, 404);
    assert_eq!(not_found.text(), r#"{"detail":"Not Found"}"#);
    assert_eq!(not_found.header("content-type"), Some("application/json"));
    for reply in [&wrong_method, &put_root] {
        assert_eq!(reply.status, 405);
        assert_eq!(reply.text(), r#"{"detail":"Method Not Allowed"}"#);
        assert_process_time(reply);
    }
    assert_eq!(wrong_method.header("allow"), Some("POST"));
    assert!(
        put_root
            .header("allow")
            .is_some_and(|allow| allow.contains("GET"))
    );
}

#[tokio::test]
async fn test_cors_allows_any_origin_without_credentials() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let origin = [("Origin", "http://x.example")];
    let preflight_headers = [
        ("Origin", "http://x.example"),
        ("Access-Control-Request-Method", "POST"),
        ("Access-Control-Request-Headers", "x-foo"),
    ];

    let simple = exchange(addr, request("GET", "/health", &origin, &[])).await;
    let preflight = exchange(
        addr,
        request("OPTIONS", "/recognize", &preflight_headers, &[]),
    )
    .await;

    assert_eq!(simple.status, 200);
    assert_eq!(simple.header("access-control-allow-origin"), Some("*"));
    assert_eq!(preflight.status, 200);
    assert_eq!(preflight.header("access-control-allow-origin"), Some("*"));
    assert_eq!(
        preflight.header("access-control-allow-headers"),
        Some("x-foo")
    );
    assert_eq!(preflight.header("access-control-max-age"), Some("600"));
    let methods = preflight
        .header("access-control-allow-methods")
        .expect("methods");
    assert!(
        methods.contains("POST") && methods.contains("GET"),
        "{methods}"
    );
    for reply in [&simple, &preflight] {
        assert!(reply.header("access-control-allow-credentials").is_none());
        assert_process_time(reply);
    }
}

#[test]
fn test_bind_address_is_loopback_port_8000() {
    assert_eq!(
        BIND_ADDR,
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8000)
    );
    assert!(!BIND_ADDR.ip().is_unspecified());
}

// --- Timing excludes decode (Python route parity) -------------------------------------------

/// A 2400x1600 gradient PNG: cheap to send, measurably slow to decode.
fn slow_png() -> Vec<u8> {
    let image = RgbImage::from_fn(2400, 1600, |x, y| {
        Rgb([(x % 251) as u8, (y % 241) as u8, ((x + y) % 239) as u8])
    });
    encode(&image, ImageFormat::Png)
}

/// `recognition.py` decodes first and hands the decoded image to
/// `recognize_plate_image`, whose clock starts after that decode (loading an
/// already-decoded image is a no-op), so `/recognize` reports cascade time only.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_execution_time_excludes_decode() {
    let bytes = slow_png();
    let decode_started = Instant::now();
    decode_image(&bytes, Some("image/png")).expect("fixture decodes");
    let decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
    assert!(
        decode_ms > 20.0,
        "fixture decode too fast to tell apart: {decode_ms} ms"
    );
    let stamp = Arc::new(Mutex::new(None));
    let service = mock_service(Behavior::Stamp(Arc::clone(&stamp)));

    let response = service
        .recognize(upload(bytes, "image/png", "slow.png"))
        .await
        .expect("recognize");
    let after_detect = stamp.lock().expect("detector ran").elapsed();

    // The clock starts just before detection, so the reported time can exceed
    // the time measured from detection only by a log call, never by a decode.
    let after_detect_ms = after_detect.as_secs_f64() * 1000.0;
    assert!(
        response.execution_time_ms < after_detect_ms + 5.0,
        "execution_time_ms {} includes decode (cascade took {after_detect_ms} ms, decode about {decode_ms} ms)",
        response.execution_time_ms
    );
}

// --- application/x-www-form-urlencoded bodies -------------------------------------------------

fn urlencoded(body: &[u8]) -> Vec<u8> {
    request(
        "POST",
        "/recognize",
        &[("Content-Type", "application/x-www-form-urlencoded")],
        body,
    )
}

fn not_a_file_details(input: &str) -> Value {
    json!([{
        "type": "value_error",
        "loc": ["body", "file"],
        "msg": "Value error, Expected UploadFile, received: <class 'str'>",
        "input": input,
        "ctx": {"error": {}}
    }])
}

/// The exact request of Python `test_recognize_text_field_instead_of_file_is_422`
/// (httpx `data={"file": "not-a-file"}`); expected bodies recorded from FastAPI.
#[tokio::test]
async fn test_urlencoded_text_file_field_is_422() {
    let addr = serve(mock_service(Behavior::Empty)).await;

    let single = exchange(addr, urlencoded(b"file=not-a-file")).await;
    let repeated = exchange(addr, urlencoded(b"file=first&file=second&note=x")).await;
    let absent = exchange(addr, urlencoded(b"note=x")).await;

    let message = "Request validation error.";
    let kind = "RequestValidationError";
    assert_api_error(
        &single,
        422,
        message,
        kind,
        &not_a_file_details("not-a-file"),
    );
    assert_api_error(&repeated, 422, message, kind, &not_a_file_details("second"));
    assert_api_error(&absent, 422, message, kind, &missing_file_details());
}

#[tokio::test]
async fn test_urlencoded_value_over_the_text_cap_is_rejected() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let mut body = b"file=".to_vec();
    body.extend(vec![b'a'; MAX_TEXT_FIELD_BYTES + 1]);

    let reply = exchange(addr, urlencoded(&body)).await;

    assert_eq!(reply.status, 400);
    assert_eq!(
        reply.text(),
        r#"{"detail":"Part exceeded maximum size of 64KB."}"#
    );
}

const TOO_MANY_FIELDS_BODY: &str =
    r#"{"detail":"Too many fields. Maximum number of fields is 16."}"#;
const PART_TOO_LARGE_BODY: &str = r#"{"detail":"Part exceeded maximum size of 64KB."}"#;
/// A body refused at its 17th field is answered well within this, however
/// many more fields follow.
const FAST_REJECT: Duration = Duration::from_secs(3);

/// `form_urlencoded::parse` skips empty `&` segments, so they are not fields:
/// 16 fields among empty segments are read, a 17th is refused.
#[tokio::test]
async fn test_urlencoded_field_cap_counts_non_empty_segments() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let sixteen = format!(
        "&&{}&&file=last&&",
        "note=x&".repeat(MAX_MULTIPART_FIELDS - 1)
    );
    let seventeen = format!("{}file=last", "note=x&".repeat(MAX_MULTIPART_FIELDS));

    let read = exchange(addr, urlencoded(sixteen.as_bytes())).await;
    let refused = exchange(addr, urlencoded(seventeen.as_bytes())).await;

    assert_api_error(
        &read,
        422,
        "Request validation error.",
        "RequestValidationError",
        &not_a_file_details("last"),
    );
    assert_eq!(refused.status, 400);
    assert_eq!(refused.text(), TOO_MANY_FIELDS_BODY);
}

/// Each `=` between `&` is an empty field: a full-size body of them (about ten
/// million fields) is refused at the 17th, before any field is decoded.
#[tokio::test]
async fn test_urlencoded_flood_of_empty_fields_is_refused_before_decoding() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let body = b"=&".repeat(MAX_UPLOAD_BYTES / 2);
    assert_eq!(body.len(), MAX_UPLOAD_BYTES);
    let request = urlencoded(&body);

    let started = Instant::now();
    let reply = exchange(addr, request).await;
    let elapsed = started.elapsed();

    assert_eq!(reply.status, 400);
    assert_eq!(reply.text(), TOO_MANY_FIELDS_BODY);
    assert!(elapsed < FAST_REJECT, "refused after {elapsed:?}");
}

/// A field longer than any accepted field can be raw (a 64 KiB value as
/// `%XX` triples plus a name allowance) is refused before it is decoded,
/// whether the long part is the value or the name.
#[tokio::test]
async fn test_urlencoded_oversized_raw_field_is_refused_before_decoding() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let mut body = b"file=x&".to_vec();
    body.extend(vec![b'n'; 16 * MAX_TEXT_FIELD_BYTES]);

    let reply = exchange(addr, urlencoded(&body)).await;

    assert_eq!(reply.status, 400);
    assert_eq!(reply.text(), PART_TOO_LARGE_BODY);
}

/// The text cap applies to the decoded value: 64 KiB sent as `%XX` triples
/// (three raw bytes each) is read; one decoded byte more is refused.
#[tokio::test]
async fn test_urlencoded_text_cap_applies_to_the_decoded_value() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let at_cap = format!("file={}", "%41".repeat(MAX_TEXT_FIELD_BYTES));
    let over_cap = format!("file={}", "%41".repeat(MAX_TEXT_FIELD_BYTES + 1));

    let read = exchange(addr, urlencoded(at_cap.as_bytes())).await;
    let refused = exchange(addr, urlencoded(over_cap.as_bytes())).await;

    assert_api_error(
        &read,
        422,
        "Request validation error.",
        "RequestValidationError",
        &not_a_file_details(&"A".repeat(MAX_TEXT_FIELD_BYTES)),
    );
    assert_eq!(refused.status, 400);
    assert_eq!(refused.text(), PART_TOO_LARGE_BODY);
}

/// Empty segments are not fields, so a full-size body of them passes the field
/// caps; decoding it still runs under the 20 MiB upload cap (not axum's 2 MiB
/// default).
#[tokio::test]
async fn test_urlencoded_full_size_body_of_empty_segments_is_decoded() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let mut body = b"file=x".to_vec();
    body.resize(MAX_UPLOAD_BYTES, b'&');

    let reply = exchange(addr, urlencoded(&body)).await;

    assert_api_error(
        &reply,
        422,
        "Request validation error.",
        "RequestValidationError",
        &not_a_file_details("x"),
    );
}

// --- Echoed part Content-Type is capped -----------------------------------------------------

#[tokio::test]
async fn test_long_part_content_type_is_truncated_in_the_error() {
    let addr = serve(mock_service(Behavior::Empty)).await;
    let declared = format!("image/{}", "x".repeat(5000));

    let reply = post_file(addr, "a.jpg", &declared, sample_jpeg()).await;

    // 128 chars kept ("image/" + 122 x), then "...".
    let echoed = format!("image/{}...", "x".repeat(122));
    let message = format!("Unsupported content type '{echoed}'. {ALLOWED_TYPES}");
    assert_api_error(&reply, 400, &message, "InvalidImageError", &Value::Null);
    assert!(
        reply.body.len() < 600,
        "{} bytes reflected",
        reply.body.len()
    );
}

#[tokio::test]
async fn test_long_content_type_parameters_still_validate() {
    let addr = serve(mock_service(Behavior::Humans(1))).await;
    let declared = format!("image/jpeg; note={}", "p".repeat(5000));

    let reply = post_file(addr, "a.jpg", &declared, sample_jpeg()).await;

    assert_eq!(reply.status, 200, "{}", reply.text());
    assert_eq!(reply.json()["human_count"], json!(1));
}

/// Python validates `split(";")[0].strip()` of the whole declared value, so
/// padding past the echo cap keeps a supported type supported; an
/// unsupported padded type is still echoed cut.
#[tokio::test]
async fn test_padded_content_type_is_validated_whole_and_echoed_cut() {
    let addr = serve(mock_service(Behavior::Humans(1))).await;
    let padding = " ".repeat(200);
    let supported = format!("image/jpeg{padding}; charset=binary");
    let unsupported = format!("text/plain{padding}; charset=binary");

    let accepted = post_file(addr, "a.jpg", &supported, sample_jpeg()).await;
    let refused = post_file(addr, "a.jpg", &unsupported, sample_jpeg()).await;

    assert_eq!(accepted.status, 200, "{}", accepted.text());
    assert_eq!(accepted.json()["human_count"], json!(1));
    // 128 chars kept ("text/plain" + 118 spaces), then "...".
    let echoed = format!("text/plain{}...", " ".repeat(118));
    let message = format!("Unsupported content type '{echoed}'. {ALLOWED_TYPES}");
    assert_api_error(&refused, 400, &message, "InvalidImageError", &Value::Null);
}
