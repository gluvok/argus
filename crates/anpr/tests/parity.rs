//! `/recognize` parity gate (Task A11).
//!
//! POSTs `tests/images/1.jpg`..`57.jpg` through the real `anpr::http` router
//! backed by the real `AnprService` (real ONNX models) over a loopback socket
//! and compares every 200 body with the Python oracle in
//! `golden/recognize/{N}.json`: the plate list exactly, `human_count` exactly
//! and each `vehicle_box` coordinate within +/-4 px. A 57-row table is
//! printed. Every mismatch must be listed in `golden/known_diffs.json` (image,
//! field, expected and got must all match) and that file may hold at most 3
//! entries; any other mismatch fails the test. Expected values come from the
//! golden files only.

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Once;
use std::time::Duration;

use anpr::config::Config;
use anpr::http;
use anpr::pipeline::Pipeline;
use anpr::service::AnprService;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const REPO_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const IMAGE_COUNT: usize = 57;
const BOX_TOLERANCE_PX: i64 = 4;
const MAX_KNOWN_DIFFS: usize = 3;
const BOUNDARY: &str = "argus-parity-boundary-5c2a";
const IO_TIMEOUT: Duration = Duration::from_secs(300);
/// `box_max_diff` when one side has a box and the other `null` (or a
/// different coordinate count): never within tolerance.
const BOX_SHAPE_MISMATCH: i64 = i64::MAX;

static REPO_CWD: Once = Once::new();

// --- Loopback HTTP/1.1 client ---------------------------------------------------

fn multipart_body(filename: &str, data: &[u8]) -> Vec<u8> {
    let head = format!(
        "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; \
         filename=\"{filename}\"\r\nContent-Type: image/jpeg\r\n\r\n"
    );
    let mut body = head.into_bytes();
    body.extend_from_slice(data);
    body.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
    body
}

fn dechunk(mut rest: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let line_end = rest
            .windows(2)
            .position(|w| w == b"\r\n")
            .expect("chunk size line");
        let size_text = String::from_utf8_lossy(&rest[..line_end]);
        let size = usize::from_str_radix(size_text.trim(), 16).expect("hex chunk size");
        if size == 0 {
            return out;
        }
        let start = line_end + 2;
        out.extend_from_slice(&rest[start..start + size]);
        rest = &rest[start + size + 2..];
    }
}

/// Splits a raw `Connection: close` reply into its status and body.
fn parse_reply(raw: &[u8]) -> (u16, Vec<u8>) {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("header terminator");
    let head = String::from_utf8_lossy(&raw[..split]).to_ascii_lowercase();
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .expect("status code");
    let rest = &raw[split + 4..];
    let body = if head.contains("transfer-encoding: chunked") {
        dechunk(rest)
    } else {
        rest.to_vec()
    };
    (status, body)
}

async fn post_image(addr: SocketAddr, filename: &str, data: &[u8]) -> (u16, Vec<u8>) {
    let body = multipart_body(filename, data);
    let mut request = format!(
        "POST /recognize HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\
         Content-Type: multipart/form-data; boundary={BOUNDARY}\r\n\
         Content-Length: {}\r\n\r\n",
        body.len()
    )
    .into_bytes();
    request.extend_from_slice(&body);
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream.write_all(&request).await.expect("send request");
    let mut raw = Vec::new();
    tokio::time::timeout(IO_TIMEOUT, stream.read_to_end(&mut raw))
        .await
        .expect("reply within timeout")
        .expect("read reply");
    parse_reply(&raw)
}

/// Real engines; model paths resolve against `models/` from the repo root.
async fn serve_production() -> SocketAddr {
    REPO_CWD.call_once(|| {
        std::env::set_current_dir(REPO_ROOT).expect("set cwd to repo root");
    });
    let service = AnprService::new(Pipeline::production(Config::new(false)));
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, http::router(service))
            .await
            .expect("serve");
    });
    addr
}

fn repo_file(relative: &str) -> Vec<u8> {
    let path = format!("{REPO_ROOT}/{relative}");
    std::fs::read(&path).unwrap_or_else(|err| panic!("read {path}: {err}"))
}

fn repo_json(relative: &str) -> Value {
    serde_json::from_slice(&repo_file(relative))
        .unwrap_or_else(|err| panic!("{relative} is not JSON: {err}"))
}

// --- Comparison -----------------------------------------------------------------

/// One `/recognize` body reduced to the compared fields.
struct Outcome {
    plates: Vec<String>,
    humans: i64,
    boxes: Vec<Option<Vec<i64>>>,
}

impl Outcome {
    fn from_body(body: &Value) -> Self {
        let results = body["results"].as_array().expect("results array");
        let plates = results
            .iter()
            .map(|r| r["plate"].as_str().expect("plate string").to_owned())
            .collect();
        let boxes = results
            .iter()
            .map(|r| {
                r["vehicle_box"].as_array().map(|coords| {
                    coords
                        .iter()
                        .map(|c| c.as_i64().expect("integer box coordinate"))
                        .collect()
                })
            })
            .collect();
        Self {
            plates,
            humans: body["human_count"].as_i64().expect("integer human_count"),
            boxes,
        }
    }
}

/// A field that differs from the golden: (field, expected, got).
type Diff = (&'static str, Value, Value);

/// Largest coordinate difference over paired boxes; `None` if no box pairs.
/// A null/non-null or length disagreement counts as `BOX_SHAPE_MISMATCH`.
fn box_max_diff(expected: &Outcome, got: &Outcome) -> Option<i64> {
    let mut max = None;
    for (want, have) in expected.boxes.iter().zip(&got.boxes) {
        let diff = match (want, have) {
            (None, None) => continue,
            (Some(w), Some(h)) if w.len() == h.len() => w
                .iter()
                .zip(h)
                .map(|(a, b)| (a - b).abs())
                .max()
                .unwrap_or(0),
            _ => BOX_SHAPE_MISMATCH,
        };
        max = Some(max.map_or(diff, |m: i64| m.max(diff)));
    }
    max
}

fn compare(expected: &Outcome, got: &Outcome) -> Vec<Diff> {
    let mut diffs = Vec::new();
    if expected.plates != got.plates {
        diffs.push((
            "plates",
            expected.plates.clone().into(),
            got.plates.clone().into(),
        ));
    }
    if expected.humans != got.humans {
        diffs.push(("human_count", expected.humans.into(), got.humans.into()));
    }
    let boxes_off = expected.boxes.len() == got.boxes.len()
        && box_max_diff(expected, got).is_some_and(|d| d > BOX_TOLERANCE_PX);
    if boxes_off {
        let json = |o: &Outcome| serde_json::to_value(&o.boxes).expect("boxes to JSON");
        diffs.push(("vehicle_box", json(expected), json(got)));
    }
    diffs
}

fn is_known(known: &[Value], image: &str, diff: &Diff) -> bool {
    known.iter().any(|entry| {
        entry["image"] == image
            && entry["field"] == diff.0
            && entry["expected"] == diff.1
            && entry["got"] == diff.2
    })
}

fn load_known_diffs() -> Vec<Value> {
    let known = repo_json("crates/anpr/tests/golden/known_diffs.json")["diffs"]
        .as_array()
        .expect("known_diffs.json has a diffs array")
        .clone();
    for entry in &known {
        for key in [
            "image",
            "field",
            "expected",
            "got",
            "root_cause",
            "evidence",
        ] {
            assert!(!entry[key].is_null(), "known diff {entry} lacks {key}");
        }
    }
    assert!(
        known.len() <= MAX_KNOWN_DIFFS,
        "known_diffs.json lists {} diffs; at most {MAX_KNOWN_DIFFS} allowed",
        known.len()
    );
    known
}

// --- Gate -----------------------------------------------------------------------

struct Row {
    image: String,
    expected: Outcome,
    got: Outcome,
    box_diff: Option<i64>,
    status: &'static str,
}

fn print_table(rows: &[Row]) {
    println!(
        "image | expected_plates | got_plates | expected_humans | got_humans | box_max_diff | status"
    );
    for row in rows {
        let box_diff = match row.box_diff {
            None => "-".to_owned(),
            Some(BOX_SHAPE_MISMATCH) => "null-vs-box".to_owned(),
            Some(d) => d.to_string(),
        };
        println!(
            "{} | {:?} | {:?} | {} | {} | {} | {}",
            row.image,
            row.expected.plates,
            row.got.plates,
            row.expected.humans,
            row.got.humans,
            box_diff,
            row.status
        );
    }
}

async fn run_image(addr: SocketAddr, n: usize, known: &[Value], unlisted: &mut Vec<String>) -> Row {
    let image = format!("{n}.jpg");
    let expected = Outcome::from_body(&repo_json(&format!(
        "crates/anpr/tests/golden/recognize/{n}.json"
    )));
    let (status, body) =
        post_image(addr, &image, &repo_file(&format!("tests/images/{image}"))).await;
    assert_eq!(status, 200, "{image}: {}", String::from_utf8_lossy(&body));
    let got = Outcome::from_body(&serde_json::from_slice(&body).expect("reply JSON"));
    let diffs = compare(&expected, &got);
    let status =
        if diffs.is_empty() {
            "ok"
        } else if diffs.iter().all(|d| is_known(known, &image, d)) {
            "KNOWN"
        } else {
            unlisted.extend(diffs.iter().filter(|d| !is_known(known, &image, d)).map(
                |(field, want, have)| format!("{image} {field}: expected {want}, got {have}"),
            ));
            "MISMATCH"
        };
    Row {
        box_diff: box_max_diff(&expected, &got),
        image,
        expected,
        got,
        status,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recognize_matches_python_on_all_57_images() {
    let known = load_known_diffs();
    let addr = serve_production().await;
    let mut unlisted = Vec::new();
    let mut rows = Vec::with_capacity(IMAGE_COUNT);
    for n in 1..=IMAGE_COUNT {
        rows.push(run_image(addr, n, &known, &mut unlisted).await);
    }
    print_table(&rows);
    let mismatched = rows.iter().filter(|r| r.status != "ok").count();
    println!("mismatched images: {mismatched} (known: {})", known.len());
    assert!(
        unlisted.is_empty(),
        "{} unlisted mismatch(es):\n{}",
        unlisted.len(),
        unlisted.join("\n")
    );
}
