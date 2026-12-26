# Argus ANPR — Interface Specification & Integration Contract

| | |
|---|---|
| Service | Argus ANPR Microservice (`pyproject.toml` `name = "argus"`, `version = "0.1.0"`) |
| Source of truth | `app/` — derived from code at `main` `286e9c2`, 2026-12-26 |
| Consumers | Hermes (runs on the same Pi host), Janus |
| Transport | HTTP/1.1 REST, JSON responses, `multipart/form-data` request |
| Bind | `127.0.0.1:8000` — loopback only, consumers must be on the same host |
| Auth | None. Isolation relies entirely on the loopback bind. |

---

## 1. Endpoints

### 1.1 `POST /recognize`

Source: `app/api/routes/recognition.py`.

**Request** — `multipart/form-data`, exactly one required field:

| Field | Type | Constraint |
|---|---|---|
| `file` | file part | Non-empty byte stream; format sniffed by Pillow ∈ {`JPEG`, `PNG`, `WEBP`, `BMP`} |

Part `Content-Type` (parameters after `;` ignored) must be one of `image/jpeg`, `image/jpg`, `image/pjpeg`, `image/png`, `image/x-png`, `image/webp`, `image/bmp`, `image/x-ms-bmp`, **or** `application/octet-stream` (accepted so raw-byte clients work). Missing content type is also accepted. The authoritative check is the byte sniff, not the header.

Not supported (despite being common ANPR inputs): base64/JSON bodies, URLs, RTSP/camera stream parameters, multiple files per request, query parameters. A caller holding a camera frame must encode it (e.g. JPEG) and upload it as `file`.

EXIF orientation is applied before inference. The filename is only used for logging.

**Response `200 OK`** — `RecognitionResponse` (`app/schemas.py`):

```json
{
  "results": [
    { "plate": "RJ09GA0165", "vehicle_box": [10, 10, 50, 50], "execution_time_ms": 31.42, "matches_format": true }
  ],
  "human_count": 1,
  "execution_time_ms": 31.42
}
```

| Field | Type | Semantics |
|---|---|---|
| `results` | `PlateResult[]` | De-duplicated plates. **Empty list = no plate found; still `200`.** |
| `results[].plate` | `string` | Normalised Indian registration: uppercase `[A-Z0-9]`, no spaces/dashes, HSRP `IND` prefix stripped. Matches a pattern in §3.4 with a known state code, unless `matches_format` is `false`. |
| `results[].matches_format` | `bool` | `true` for a valid Indian plate. `false`: a plate was detected but its text matches no known format, and `plate` holds that text as read (`[A-Z0-9]`, 5+ characters). **Never treat it as a registration number.** Only sent when no valid plate was found, so it is always the single result. |
| `results[].vehicle_box` | `[x1, y1, x2, y2]` int, or `null` | Vehicle bounding box in original-image pixel coords (post-EXIF-rotation). `null` when only a full-frame tier (2, 4 or 6) read the plate; a full-frame read that corrects a vehicle's plate keeps that vehicle's box. A plate seen in a larger vehicle's crop gets the box of the smaller vehicle it lies on. |
| `results[].execution_time_ms` | `float` | Currently always equal to the top-level value (overwritten in `pipeline/orchestrator.py`). Not a per-plate timing. |
| `human_count` | `int` | People (COCO `person`, confidence ≥ `HUMAN_CONF_THRESH` 0.30) anywhere in the frame, from the same YOLO pass as vehicle detection. Includes a driver visible through the windscreen and anyone beyond the platform. `0` when none. Independent of which tier read the plate and of `ENABLE_MULTI_VEHICLE_OCR`. |
| `execution_time_ms` | `float` | Wall time of `recognize_plate_image` (the cascade), 2 dp. Excludes upload read, validation + decode, and semaphore queueing. |

Not in the response: per-plate confidence, plate bounding box, state name, which tier matched, raw OCR text. A consumer needing them requires a schema change in Argus.

**Ordering.** Tier 1/3: vehicle order (largest box area first), then engine-candidate order within a vehicle. Tier 2: Fast-ALPR candidates, least doubtful first, then by weakest-character confidence. Tier 4: RapidOCR candidate rank (§3.3). With the default `ENABLE_MULTI_VEHICLE_OCR=false`, crop tiers return plates from **only the first vehicle that yields one** — for a weighbridge with one vehicle, `results[0]` is the answer.

**Response header** on every response except a 500 `InternalServerError`: `X-Process-Time-Ms: <float>` — full middleware round-trip including queueing.

### 1.2 `GET /health`

Static. `{"status": "healthy", "service": "Argus ANPR Microservice", "version": "dev"}` (see §1.3 for why `version` is `"dev"`). **Does not check that models loaded** — a model that fails to warm up at startup is logged at `ERROR` and the service still reports healthy. Liveness only; use one `POST /recognize` on a known image as a readiness probe.

### 1.3 `GET /`

`{"name": "Argus ANPR Microservice", "version": "dev", "status": "running", "docs": "/docs"}`. `version` comes from installed package metadata (`importlib.metadata.version("argus")`), falling back to `"dev"`. Because `pyproject.toml` has no `[build-system]`, `uv sync` does not install `argus` as a distribution, so in practice (dev and Pi) the value is `"dev"`, not the `0.1.0` in `pyproject.toml`. Don't use it for compatibility checks.

### 1.4 Docs

OpenAPI UI `/docs`, ReDoc `/redoc`, schema `/openapi.json` (FastAPI default).

### 1.5 CORS

`allow_origins=["*"]`, all methods/headers, `allow_credentials=False`. Only relevant to browser callers on the same host.

---

## 2. Error contract

Source: `app/api/errors.py`, `app/core/exceptions.py`. Every Argus-handled error returns `APIErrorResponse`:

```json
{
  "success": false,
  "status_code": 400,
  "message": "Uploaded image file is empty.",
  "error_type": "InvalidImageError",
  "details": null,
  "timestamp": "2026-11-21T10:00:00.000000Z"
}
```

| HTTP | `error_type` | Raised when | Retry? |
|---|---|---|---|
| 400 | `InvalidImageError` | disallowed `Content-Type`; empty body; Pillow format not JPEG/PNG/WEBP/BMP (multi-picture JPEGs, which Pillow reports as MPO, are accepted); bytes not decodable; more than `MAX_IMAGE_PIXELS` (25 million) pixels, checked before decoding; more than `MAX_UPLOAD_BYTES` (30 MB), checked before the file is read into memory | No — fix input |
| 422 | `RequestValidationError` | `file` part missing / malformed multipart; `details` = FastAPI `exc.errors()` list | No |
| 500 | `ContractViolation` | internal `require`/`ensure` invariant failed; `details` = violation message string | Maybe once |
| 500 | `InternalServerError` | any other unhandled exception (for example a YOLO failure in Stage 1). **A Fast-ALPR failure in tier 1 or 2 is not a 500:** it is logged at `ERROR` and the cascade falls back to RapidOCR, so the `200` still carries `human_count` | Yes, with backoff |
| 500 | `ANPRServiceError` | base domain error (raised internally when Fast-ALPR fails, but caught and logged there, so it doesn't reach the client today) | Yes |
| 404 / 405 | — | unknown route / wrong method: Starlette default body `{"detail": "..."}`, **not** `APIErrorResponse` | No |

Validation order for `/recognize`: file size (at once, without waiting for a slot) → content-type → empty → format sniff → full decode, all but the first in `decode_image` in a worker thread while holding a semaphore slot, so at most `MAX_CONCURRENT_INFERENCES` uploads are decoded at once. Any other invalid upload therefore waits for a slot before it gets its 400.

Starlette first writes an upload of more than 1 MB to a temporary file, whatever its size; Argus reads it into memory only if it is at most 30 MB, and only once it has a slot.

---

## 3. ANPR pipeline

### 3.1 Sequence

```mermaid
sequenceDiagram
    autonumber
    participant C as Client (Hermes / Janus)
    participant MW as Middleware (CORS, timing)
    participant R as POST /recognize
    participant V as image_processing
    participant S as Semaphore(4)
    participant O as pipeline.orchestrator
    participant D as VehicleDetector (YOLO26n / OpenVINO)
    participant F as Fast-ALPR (ONNX Runtime)
    participant Q as RapidOCR (OpenVINO) + spatial
    participant P as plate_rules

    C->>MW: multipart file
    MW->>R: request
    R->>S: acquire
    R->>V: asyncify(decode_image)(bytes, content_type)
    V-->>R: RGB PIL (EXIF-transposed), or 400 on failure
    R->>O: asyncify(recognize_plate_image) (worker thread)
    O->>D: detect(img) conf≥0.35, imgsz 640
    D-->>O: vehicles sorted by box area desc
    alt vehicles found
        O->>F: Tier 1 · scan_crops(vehicles)
        F->>P: best_plate_read(raw)
        P-->>F: PlateRead(plate, doubt) | None
        F-->>O: PlateResult[] (vehicle_box set)
    end
    opt no clean read (doubt 0) yet
        O->>F: Tier 2 · scan_full_frame(img)
        F->>P: best_plate_read
        F-->>O: PlateResult[] (vehicle_box null)
    end
    opt still no clean read and vehicles found
        O->>Q: Tier 3 · scan_crops(vehicles)
        Q->>P: best_plate_read
        Q-->>O: PlateResult[] (vehicle_box set)
    end
    opt still no clean read
        O->>Q: Tier 4 · scan_full_frame(img)
        Q-->>O: PlateResult[] (vehicle_box null) or []
    end
    opt still no clean read
        O->>Q: Tiers 5, 6 · RapidOCR on the enlarged plate box
        Q-->>O: PlateResult[]
    end
    Note over O: no clean read in any tier → least doubtful one of the leading vehicle, else the raw plate text
    O-->>R: RecognitionResponse (execution_time_ms)
    R->>S: release
    R-->>MW: 200 JSON
    MW-->>C: + X-Process-Time-Ms
```

### 3.2 Stage 1 — vehicle detection (`app/services/detector/`)

- Model: `YOLO("yolo26n_openvino_model")`, resolved **relative to the process CWD** (`/app` in the container). COCO export, `imgsz=640`, `agnostic_nms=True`.
- Classes kept: `1 bicycle`, `2 car`, `3 motorcycle`, `5 bus`, `6 train` (counted as a truck: YOLO takes some long or box-shaped trucks for a train), `7 truck`. Anything else (tractors, carts) yields zero vehicles, which is why full-frame tiers exist.
- Filters: `conf ≥ VEHICLE_CONF_THRESH (0.35)`; box area ≥ `MIN_VEHICLE_BOX_AREA_RATIO (0.01)` of the frame; both edges ≥ `MIN_CROP_EDGE_PX (8)` after clamping; at most `MAX_DETECTIONS (100)` raw detections considered.
- Dedup: greedy by confidence, drop if IoU > `VEHICLE_IOU_THRESH (0.40)`. A small box inside a large one is kept: it is another vehicle in front of the truck. Output sorted by area desc ("closest first").
- People: class `0 person` is counted (not cropped or deduplicated) with `conf ≥ HUMAN_CONF_THRESH (0.30)` and no area or edge filter, giving `human_count`. The model is called with `conf = min(VEHICLE_CONF_THRESH, HUMAN_CONF_THRESH)`, so lowering either threshold takes effect (Ultralytics' own default floor is 0.25).
- Each vehicle carries a PIL crop of its box. Inference is serialised by a class-level `threading.Lock`.

### 3.3 Stage 2 — plate engines

| Tier | Engine | Input | Specifics | README latency* |
|---|---|---|---|---|
| 1 | Fast-ALPR | each vehicle crop | plate detector `yolo-v9-s-608-license-plate-end2end` (conf 0.25) → each plate box padded by max(10 px, 15%) horizontally / max(5 px, 10%) vertically → OCR `cct-xs-v2-global-model` → each text through `best_plate_read` (§3.4); +1 doubt if any character scores < `FAST_ALPR_CLEAN_CONF` (0.80) or the series contains an N or the state is `NL` (often a misread M); least doubtful first | ~30–50 ms |
| 2 | Fast-ALPR | full frame (BGR) | same as tier 1; `vehicle_box=null` | ~30–50 ms |
| 3 | RapidOCR | each vehicle crop | see below; plate box translated crop→frame internally | ~120–180 ms |
| 4 | RapidOCR | full frame | same; `vehicle_box=null` | ~220–280 ms |
| 5 | RapidOCR | plate box in each vehicle crop | that vehicle's most certain box from the Fast-ALPR detector, padded 25%, enlarged to at least 320 px wide (`fast_alpr/plate_box.py`) | not measured |
| 6 | RapidOCR | plate box in the full frame | same; `vehicle_box=null` | not measured |

\* Figures from `README.md`, not re-measured for this spec. Measure with `uv run python test_direct.py` (writes `benchmark_report.md`). **A tier ends the cascade only with a clean read (doubt 0) of the largest vehicle** (in multi-vehicle mode, of every other vehicle with a visible plate too). A plate that both engines read identically is clean, whatever its doubt was, unless a longer read of the same plate is known (both may see it cut off). Between two reads that differ only in M and N, the M wins: both engines misread M as N, never the reverse. Doubtful reads are kept while later tiers run; if none is clean, the least doubtful one is returned; ties go to the longer plate, then to RapidOCR. **Tiers never swap vehicles** (`pipeline/merge.py`): reads are kept per `vehicle_box`, the largest vehicle with a read leads, and a full-frame read can replace a vehicle's plate only when it is within 2 edits of it. So a doubtful plate on the truck is not replaced by a clean plate in the background. Tiers are cumulative: a frame that falls through to tier 4 costs roughly the sum of all tiers plus detection.

**A plate belongs to the smallest detected vehicle it lies on** (at least 90% of the plate box; `owner_box` in `strategies/common.py`): a truck's crop also shows the car parked in front of it. If only one of the two is detected, the plate can still be taken for the wrong vehicle's.

Fast-ALPR ONNX providers: everything `onnxruntime.get_available_providers()` reports except `CoreMLExecutionProvider`. Fast-ALPR output below the 0.80 character confidence is not discarded, only treated as doubtful.

**RapidOCR flow** (`app/services/ocr/extractor.py`, `spatial/`), Det/Cls/Rec all on OpenVINO with `inference_num_threads=4`, under one global lock:
1. RapidOCR drops text it scores below 0.5. Strip the rest to `[A-Z0-9]`; drop chunks < 2 chars, decal words, phone numbers. A text with spaces also yields its words as *pieces*. The same text at two places counts twice, but is never joined to itself.
2. Cluster into lines: vertical box overlap ≥ 0.4 of the shorter box.
3. Candidate strings from: each token; each multi-token line (whole texts only); each adjacent line pair (two-row plates), also with the lower line inserted after the first token (`MH14 / GN` beside a tall `9239`); spatial pairs with the next 5 different texts, with centroid distance ≤ 150 px and |Δcx| ≤ 90 px (or the taller text's height on close-ups, if that is more), never two tokens from the same OCR box.
4. Each string is expanded (§3.4); the least doubtful permutation that is a valid plate becomes a candidate with confidence = mean token score. Each piece used adds 2 doubt; candidates above `MAX_DOUBT` are dropped. After that, a text scoring < `RAPIDOCR_CLEAN_CONF` (0.80) adds 1, capped at `MAX_DOUBT`, so a low score alone never drops a read.
5. Rank by least doubt, then `(round(conf, 2), y_pos)` desc, then greedy NMS: drop if equal to a selected plate, doubtful and within 2 edits of one, IoU > 0.15, or ≥60% containment. With `ENABLE_MULTI_VEHICLE_OCR=false` the pipeline also drops clean near-copies (≤2 edits): one truck often carries its number twice.
6. If nothing is read cleanly: one retry on a contrast-enhanced image — upscale ≤2× if short side < 300 px, CLAHE (clip 2.5, 8×8), black-hat subtraction, unsharp mask.

Engine errors are logged and count as no plate, per vehicle crop, so the other crops and tiers still run (§2).

**Unmatched text:** if no tier gives a valid plate, `PlateBoxEngine.read_unmatched` returns the Fast-ALPR text on the most certain plate box (largest vehicle first, then the full frame) with `matches_format=false`. Other text in the frame, such as slogans or the camera overlay, is never returned.

### 3.4 Plate validation (`app/services/plate_rules/`)

- **Regex** (`states.py`): `STATE (0[1-9]|[1-9]\d|[1-9]) SERIES{1-3 letters, no I/O} N{2-4}` or the older `STATE DD NNNN`. Matched on text that is already stripped to `[A-Z0-9]`.
- **State codes:** 41 entries, including legacy aliases (`OR`→Odisha, `UA`→Uttarakhand), both Telangana codes (`TS`, `TG`), and `BP` (Police / Government Series).
- **Trade certificates** (`TRADE_PLATE_REGEX`): `STATE DD [A-Z]? TC [A-Z]? N{2-4} [A-Z]{0-2}`, e.g. `MH14TCD204`, `TN19TC91`, `MH14TC206AN`. Matched before the standard layouts and returned as read: only the state code is ever corrected.
- **Extra letter** (`EXTRA_LETTER_PLATE_REGEX`): `STATE [A-Z] NNN [A-Z] NNNN`, e.g. `GJW-1-15-A-1138`. Matched exactly as read, with 1 doubt.
- **Expansion** (`expander.py`, `normalizers.py`): strip HSRP prefixes `IND`, `1ND`, `IN0`, `IIND`, `IN`, `ND` and a `TEMP` marking (every way of reading the badge is tried: `INDL01…` is `IN` + `DL01…`); try dropping one leading noise char, or a fifth trailing digit `1` (the plate border) from an 11+ char text; apply the two-char state-prefix OCR fixes (e.g. `W8`→`WB`, `R3`→`RJ`, `0D`→`OD`); then fit every layout of the same length (1–2 district digits, 1–3 series letters, 2–4 number digits) with positional maps — letters→digits in district/number slots (`O/D/Q→0`, `I/L/H→1`, `Z→2`, `A→4`, `S→5`, `E/G→6`, `T→7`, `B→8`), digits→letters in the series slot (`3→J`), series `I→J`, `O→D` (MoRTH-prohibited letters).
- **Doubt** (`resolver.py`): 2 per character changed from the OCR text, +1 for a number shorter than 4 digits, no series, or letters behind a trade certificate's number (+3 for a short number after a 3-letter series, except on trade certificates), +1 for a one-digit district in a state that zero-pads. 0 is a clean read; above `MAX_DOUBT` (2) the read is dropped. Internal only, never in the response.
- **Rejects:** word blacklist (`TATA`, `GOODS`, `NATIONAL`, `PERMIT`…), substrings (`CARRIER`, `LEYLAND`, `TRANSPORT`, `NATIONALPERMIT`, `FASTAG`, `DIESEL`), and 10-digit Indian mobile numbers (optional `MOB/PH/TEL/CALL/CONTACT` prefix).

Not supported: BH-series (`22BH1234AA`), diplomatic, and non-Indian formats: they come back as raw text with `matches_format=false`.

### 3.5 State per request

`received → validated (or 400) → queued on semaphore → decoding (or 400) → detected(n vehicles) → T1 → [T2] → [T3] → [T4] → [T5] → [T6] → [unmatched text] → responded`, where each bracketed tier runs only if no earlier tier yielded a clean read (§3.3) of the largest vehicle (in multi-vehicle mode, of every other vehicle with a visible plate too). There is no request-to-request state: no DB, no result cache, no cross-frame tracking. The same image always takes the same path.

---

## 4. Concurrency & capacity

- `MAX_CONCURRENT_INFERENCES = 4`: one process-wide `asyncio.Semaphore`. Excess requests wait (no 429, no Argus-side timeout). Consumers should set their own client timeout and avoid deep queues; one in-flight request per camera trigger is the intended pattern.
- Work runs in AnyIO worker threads (`asyncer.asyncify`). YOLO and RapidOCR are each serialised by a lock, so parallel requests mainly overlap on decode and Fast-ALPR.
- Single uvicorn worker (`fastapi run`, no `--workers`). Models are lazy singletons, warmed at startup (`app/services/warmup.py`): YOLO and Fast-ALPR on a blank frame, RapidOCR on one with text, because it loads its recognition models only once it has found some.

---

## 5. Configuration

| Name | Source | Default | Effect |
|---|---|---|---|
| `ENABLE_MULTI_VEHICLE_OCR` | env or `.env` in CWD (`pydantic-settings`, `extra="ignore"`) | `false` | `true` → crop tiers scan every vehicle, and the cascade goes on until each one has a clean read, instead of stopping at the first vehicle with a hit. It doesn't go on just for a vehicle, other than the largest, on which the Fast-ALPR detector saw no plate. One whose plate is visible but unreadable costs all six tiers; vehicles that have a clean read are not scanned again. A plate read only on the full frame is returned only if no vehicle has a read |
| `YOLO_CONFIG_DIR` | set by `app/core/constants.py` at import | `<CWD>/.cache/ultralytics` | isolates Ultralytics settings |

Everything else (thresholds, limits) is a code constant, mostly in `app/core/constants.py` (some sit in the module that uses them, e.g. `app/services/detector/constants.py`), and requires a redeploy. On the Pi, set the flag with an `Environment=` line under `[Container]` in `/etc/containers/systemd/argus.container.d/local.conf`, then `daemon-reload` and restart.

---

## 6. Edge deployment (Raspberry Pi 5)

Argus ships as an arm64 container image, `ghcr.io/gluvok/argus`, that Podman (5.0 or newer) runs as a rootful systemd service on the Pi. Setup commands are in the [README](../README.md#deploying-to-the-raspberry-pi-5).

**Image** (`Dockerfile`): Python 3.14 slim, runtime dependencies only (CPU-only `torch`), `app/` and `yolo26n_openvino_model/`; RapidOCR's models come with its package. It runs from `/app`.

**Fast-ALPR models are not in the image.** The container downloads them (about 30 MB) at its first start and keeps them in the Podman volume `argus-models`, because each restart creates a fresh container. If the download fails, `/health` stays `healthy` and `/recognize` answers from the RapidOCR tiers only, logging a Fast-ALPR `ERROR`, until they can be downloaded. After a failed download, one request a minute tries again and waits for it; the others go straight on to RapidOCR. A connection that stalls for 30 seconds counts as failed. If a download was cut off half-way (the connection was closed, or the power failed), the model doesn't load; Argus then deletes both models' files, and the next try downloads them again. Any other error leaves the files alone. At startup the server doesn't answer until the download has ended or failed.

**Publishing** (`.github/workflows/ci.yml`, job `image`): once lint, types and tests pass, the image is built on `ubuntu-26.04-arm` and pushed as `latest` and as the full commit SHA. This runs only on `main` (on a push or a manual run). Runs on `main` go one after another, so an older commit can't replace a newer `latest` by finishing later; if several commits wait, GitHub builds only the last of them. Re-running an old build moves `latest` back to that commit.

**Service** (`deploy/argus.container`, a Podman Quadlet unit in `/etc/containers/systemd/`): systemd generates `argus.service` from it. The app listens on `0.0.0.0` inside the container's own network, and `PublishPort=127.0.0.1:8000:8000` keeps it loopback-only on the host (guarded by `tests/test_deploy.py`). `Restart=always`, `RestartSec=5`.

**Updates**: `podman-auto-update.timer` checks GHCR daily around midnight, pulls `latest` if it changed, and restarts the service. `Notify=healthy` means the unit counts as started only once `/health` answers; if it doesn't, Podman rolls back to the previous image. `/health` is static, so this catches a service that doesn't start, not one that reads plates badly. The replaced image doesn't pile up: Podman's own update service prunes untagged images after every run.

Operations (standard systemd, not wrapped by Argus): `systemctl status argus`, `journalctl -u argus -f`. Log lines are loguru: `Incoming request …`, `[pipeline] Tier N …`, `Completed request … (x ms)`.

---

## 7. Integration checklist for Hermes / Janus

1. Call `http://127.0.0.1:8000/recognize` from the same host; Argus is unreachable off-box by design.
2. Send one JPEG of at most 30 MB and 25 megapixels as multipart field `file` with `Content-Type: image/jpeg` (or `application/octet-stream`).
3. Treat `200` + `results: []` as "no plate read", and a result with `matches_format: false` as "plate seen but not recognised" (show the text to a person; never open the gate on it). Both are business outcomes, not failures. Use `results[0].plate` as the primary read.
4. Retry only on 5xx (and connection errors while systemd restarts the unit, ~5 s). Never retry 400/422.
5. Branch on `error_type`, not on `message` text.
6. Don't rely on `/health` for model readiness.
7. `human_count == 0` means no person was detected in the frame. A driver visible in the cab counts as 1, so "nobody on the scale" is `0` only if drivers step out. Detection can miss people (occlusion, low light): treat a non-zero count as a reliable alert, not `0` as a guarantee.
8. Any change to `PlateResult` / `RecognitionResponse` in `app/schemas.py` is a breaking contract change — update this spec and both consumers together.
