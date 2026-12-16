//! Runs the real binary with sentinel secrets in its environment, drives an
//! error path (unreadable models dir) and a panic, and asserts no sentinel
//! reaches stdout or stderr. B/C tasks extend `SECRETS` as they add secrets.

use std::{
    io::Read,
    process::{Child, Command, Output, Stdio},
    time::{Duration, Instant},
};

const SECRETS: [(&str, &str); 5] = [
    ("DEVICE_KEY", "SENTINEL-device-key-4f1c9a"),
    ("SUPERADMIN_PASS", "SENTINEL-superadmin-8be27d"),
    ("HERMES_HOTSPOT_PASS", "SENTINEL-hotspot-31d6f0"),
    ("HERMES_WIFI_PASSWORD", "SENTINEL-wifi-c07a55"),
    ("CAMERA_RTSP_URL", "rtsp://u:SENTINELpw@h"),
];
/// Distinctive fragments that must not appear even partially.
const FRAGMENTS: [&str; 2] = ["SENTINEL", "SENTINELpw"];
const RUN_TIMEOUT: Duration = Duration::from_secs(60);
const POLL: Duration = Duration::from_millis(50);

/// Drains a pipe on its own thread so a chatty child never blocks on a full pipe.
fn drain(mut pipe: impl Read + Send + 'static) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        pipe.read_to_end(&mut bytes).expect("read child pipe");
        bytes
    })
}

fn wait_with_timeout(mut child: Child) -> Output {
    let stdout = drain(child.stdout.take().expect("stdout"));
    let stderr = drain(child.stderr.take().expect("stderr"));
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll child") {
            break status;
        }
        if started.elapsed() > RUN_TIMEOUT {
            child.kill().expect("kill hung child");
            panic!("binary did not exit within {RUN_TIMEOUT:?}");
        }
        std::thread::sleep(POLL);
    };
    Output {
        status,
        stdout: stdout.join().expect("stdout reader"),
        stderr: stderr.join().expect("stderr reader"),
    }
}

#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "the forced-panic hook exists only in debug builds"
)]
fn error_and_panic_paths_print_no_secret() {
    let missing_models = tempfile::tempdir().expect("temp dir");
    let child = Command::new(env!("CARGO_BIN_EXE_argus"))
        .env_clear()
        .envs(SECRETS)
        .env("ARGUS_MODELS_DIR", missing_models.path().join("absent"))
        .env("ARGUS_DEBUG_PANIC", "1")
        .env("RUST_LOG", "trace")
        .env("RUST_BACKTRACE", "full")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn argus");
    let output = wait_with_timeout(child);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    // Both paths really ran, so the absence checks below are meaningful.
    assert!(
        !output.status.success(),
        "binary should exit via the forced panic"
    );
    assert!(
        stderr.contains("model warm-up failed"),
        "error path not hit:\n{stderr}"
    );
    assert!(
        stderr.contains("debug panic requested"),
        "panic hook not hit:\n{stderr}"
    );

    for (name, value) in SECRETS {
        assert!(
            !stdout.contains(value) && !stderr.contains(value),
            "{name} leaked"
        );
    }
    for fragment in FRAGMENTS {
        assert!(
            !stdout.contains(fragment) && !stderr.contains(fragment),
            "{fragment} leaked"
        );
    }
}
