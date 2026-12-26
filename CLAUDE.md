# Argus — Developer & Agent Guide

ANPR (Indian number plate) microservice for weighbridge gatekeeping. One FastAPI process, CPU-only inference, deployed as an arm64 container (`ghcr.io/gluvok/argus`) that Podman runs on a Raspberry Pi 5, published on `127.0.0.1:8000`. Behavioural rules for agents live in [AGENTS.md](AGENTS.md) (think first, surgical diffs, verification loop) — they apply here too. The integration contract for Hermes/Janus lives in [docs/argus-spec.md](docs/argus-spec.md).

## Stack (only what shapes the code)

| Concern | Choice | Where |
|---|---|---|
| Runtime | Python `>=3.14` (`.python-version` = `3.14+gil`: uv would otherwise pick a managed 3.14t, which cv2/openvino can't run on), `uv` | `pyproject.toml`, `uv.lock` |
| HTTP | `fastapi[standard]`; entrypoint `app.server:app` via `[tool.fastapi]` | `app/server.py` |
| Vehicle detector | `ultralytics` YOLO26n, OpenVINO IR export, COCO classes | `yolo26n_openvino_model/` (git-tracked) |
| Plate engine (primary) | `fast-alpr[onnx]` on `onnxruntime`: `yolo-v9-s-608-license-plate-end2end` + `cct-xs-v2-global-model` | `app/services/ocr/fast_alpr/` |
| Plate engine (fallback) | `rapidocr` with Det/Cls/Rec on OpenVINO, 4 threads | `app/services/ocr/rapidocr/` |
| Config | `pydantic-settings`, reads `.env` from CWD; one flag: `ENABLE_MULTI_VEHICLE_OCR` (default `false`) | `app/core/config.py`, `.env.example` |
| Tunables | Plain module constants (thresholds, limits) — not env-driven | `app/core/constants.py` |
| Logging | `loguru` re-exported as `app.core.logging.logger` | |
| Dev tooling | `ruff` (adds `T20` no-print, `FAST`), `ty`, `pytest` + `pytest-cov` | `[dependency-groups].dev` |

## Commands

```bash
uv sync                                   # install runtime + dev groups
uv run fastapi dev                        # hot-reload dev server, docs at http://localhost:8000/docs
uv run fastapi run --host 127.0.0.1       # prod-mode locally
uv run pytest tests/ -v                   # full suite (loads real models; slow first run)
uv run ruff check --fix && uv run ty check && uv run pytest   # required loop before commit/push (AGENTS.md §5)
uv run python test_direct.py              # accuracy/latency benchmark over tests/images → benchmark_report.md
podman build -t argus .                    # build the production image locally
git config core.hooksPath .githooks       # enable .githooks/pre-push (ruff → ty → pytest)
```

## Layout

```
app/server.py              create_app(): lifespan → middleware → exception handlers → routes
app/api/routes/            info.py (GET /, GET /health), recognition.py (POST /recognize)
app/api/errors.py          exception → APIErrorResponse mapping
app/api/dependencies.py    process-wide asyncio.Semaphore(MAX_CONCURRENT_INFERENCES=4)
app/core/                  constants, config, exceptions, contracts (require/ensure), lifespan, middleware
app/schemas.py             internal dataclasses (OCRToken, PlateCandidate, DetectedVehicle) + API models
app/services/image_processing/  upload validation + single-pass decode (transformer.py), path/bytes/PIL → RGB (loader.py)
app/services/detector/     Stage 1: YOLO26 vehicle detection, clamp/dedup/sort
app/services/ocr/          Stage 2: strategies/ (FastALPROCREngine, RapidOCREngine, PlateBoxEngine), spatial/ (RapidOCR token pairing)
app/services/pipeline/     orchestrator.py = the 6-tier cascade + response building; merge.py combines tiers per vehicle
app/services/plate_rules/  Indian plate normalisation + validation (expander, normalizers, resolver, states, filters)
app/services/warmup.py     warm_up_models(): runs every model once at startup
Dockerfile, .dockerignore  production image (Fast-ALPR models download at the first container start)
deploy/argus.container     Podman Quadlet unit for the Pi
```

## Request path in one breath

`POST /recognize` → size check (`MAX_UPLOAD_BYTES`) → semaphore → `file.read()` → `asyncify(decode_image)` (MIME + format check, EXIF-oriented RGB, one decode) → `asyncify(recognize_plate_image)` in a worker thread → `_execute_cascade` → `_build_response`.

Cascade (`app/services/pipeline/orchestrator.py`), each tier runs only if no earlier tier gave a *clean* read (`doubt == 0`) of the largest vehicle; without one, the least doubtful read of the leading (largest readable) vehicle wins. `merge.py` keeps reads per `vehicle_box`, so a background vehicle's clean plate can't replace the main vehicle's doubtful one. A plate both engines read is certain (doubt 0), and between reads that differ only in M/N the M wins:
1. Fast-ALPR on vehicle crops (largest box first) — `vehicle_box` set.
2. Fast-ALPR on the full frame — `vehicle_box = null`.
3. RapidOCR + spatial pairing on vehicle crops (with CLAHE contrast retry) — `vehicle_box` set.
4. RapidOCR on the full frame — `vehicle_box = null`.
5. RapidOCR on the enlarged plate box (found by the Fast-ALPR detector) in each vehicle crop — `vehicle_box` set.
6. The same on the full frame — `vehicle_box = null`.

If no tier gives a valid plate, the text on the detected plate box is returned as read with `matches_format = false` (`PlateBoxEngine.read_unmatched`).

Crop scans stop at the first vehicle that yields a plate. With `ENABLE_MULTI_VEHICLE_OCR=true` they scan every vehicle, and the cascade goes on until each one has a clean read, except vehicles other than the largest on which the Fast-ALPR detector saw no plate of their own (`_plateless` in `orchestrator.py`); vehicles that have one are not scanned again, and later tiers don't change their plate (`CascadeReads.settled`). A plate read only on the full frame is returned only if no vehicle has a read. A plate found in a crop goes to the smallest detected vehicle it lies on (`owner_box` in `strategies/common.py`), because a truck's crop also shows the car in front of it. For the same reason a vehicle box inside a larger one is kept: only boxes with IoU > 0.4 count as the same vehicle (`detector/parser.py`).

## Conventions & invariants

- **Model singletons are lazy, double-checked-locked class/module globals** (`VehicleDetector._model`, `_alpr_instance`, `_rapidocr_instance`). YOLO and RapidOCR inference also run under a `threading.Lock`; Fast-ALPR inference is unlocked. Its models are downloaded on first use: after a failed load, one request a minute tries again and the others go on without it (`fast_alpr/engine.py`). A model file that doesn't load is deleted, so that the next try downloads it again; on the Pi they are kept in the volume `argus-models`. Concurrency is bounded only by the semaphore — don't remove it.
- **Patch points for tests:** patch methods on the classes (`app.services.pipeline.VehicleDetector.detect`, `FastALPROCREngine.scan_crops` / `scan_full_frame`), `PlateRecognizer` where the RapidOCR strategy looks it up (`app.services.ocr.strategies.rapidocr.PlateRecognizer`), and `get_rapidocr_engine` at `app.services.ocr.recognizer`. `VehicleDetector.get_model` goes through `app.services.detector.YOLO`.
- **Errors:** raise `InvalidImageError` (400) / `ANPRServiceError` (500) from services; use `require`/`ensure` for invariants (→ 500 `ContractViolation`). All tiers log engine errors and fall through to the next tier (Fast-ALPR: `run_fast_alpr` and `plate_box.py` wrap engine errors in `ANPRServiceError`, which `or_empty` in `strategies/common.py` catches per crop; RapidOCR: in its strategy), so the response still carries `human_count`; a broken Fast-ALPR shows up as `ERROR` log lines and slower RapidOCR-only reads, not a 500.
- **Warm-up failures are non-fatal** (`app/core/lifespan.py`): the server starts and `/health` still says `healthy` even if a model failed to load. `/health` is static.
- **Doubt** (`plate_rules/resolver.py`): how far a plate is from the OCR text (2 per changed character, +1 for unusual layouts such as a 2–3 digit number, +1 for text either engine scored below 0.80, or for Fast-ALPR an N in the series or the state `NL`; being unsure never pushes a read past `MAX_DOUBT`). Reads above `MAX_DOUBT` are dropped. `PlateResult.doubt` is `exclude=True`: internal, not in the API.
- **Trade certificate (TC) plates** match `TRADE_PLATE_REGEX` and are returned as read; never run the positional letter/digit maps on them.
- **No-plate is success:** `200` with `"results": []`, when no plate box was detected either, or its text could not be read or can't be a plate (under 5 characters, not mixed letters and digits, or a decal word/phone number). `matches_format = false` marks raw text that is not a valid plate: consumers must check it.
- **`human_count`** is counted from the Stage 1 YOLO pass (COCO class 0, `HUMAN_CONF_THRESH`), whole frame, every request, regardless of tier; `count_humans` in `app/services/detector/parser.py`.
- `constants.VERSION` reports `"dev"` at runtime: there's no `[build-system]`, so `uv sync` never installs `argus` as a distribution for `importlib.metadata` to find.
- `app/core/constants.py` sets `YOLO_CONFIG_DIR=.cache/ultralytics` at import time (keeps Ultralytics settings out of the home directory). Importing it has side effects, and it must be imported before `ultralytics` (see the `isort: skip` imports in `app/services/detector/`; guarded by `test_ultralytics_config_dir_is_isolated`).
- Plate output is always uppercase alphanumerics, no separators (e.g. `RJ09GA0165`).
- Small files, one responsibility each; files mostly <100 lines. Prefer extending the existing module over adding layers.
- Commits: conventional (`fix:`, `test:`, `refactor:`, `feat:`); branches like `fix/<topic>`, `test/<topic>-<issue#>`; PRs into `main`.

## Testing

- `tests/test_*.py`, fixtures in `tests/conftest.py` (`client` = `TestClient(app)`, synthetic JPEG/PNG bytes; forces `ENABLE_MULTI_VEHICLE_OCR=False` per test).
- Real-image fixtures: tracked `tests/images/1.jpg` … `46.jpg`; higher numbers are local-only, with labels in the `*_labels.csv` beside them.
- `tests/test_deploy.py` guards that the Quadlet unit publishes on loopback only and tracks the GHCR image.
- Coverage source is `app` (`uv run pytest --cov`).

## Deployment (summary — details in the spec)

CI (`.github/workflows/ci.yml`, job `image`) builds the arm64 image after the tests pass and pushes `ghcr.io/gluvok/argus` (`latest` + the commit SHA). It runs on `main` only. On the Pi, `deploy/argus.container` runs it under systemd and `podman-auto-update.timer` pulls a new `latest` daily, rolling back if `/health` never answers. Linux uses CPU-only `torch` wheels via `[tool.uv.sources]`; without that the image would pull in CUDA.

## Where to look

| I want to… | Go to |
|---|---|
| Change a threshold / limit | `app/core/constants.py` (+ `app/services/detector/constants.py`) |
| Add an endpoint | `app/api/routes/` + register in `app/api/router.py` |
| Change response shape | `app/schemas.py` (`PlateResult`, `RecognitionResponse`) — breaking for Hermes/Janus, update the spec |
| Change tier order / fallback rules | `app/services/pipeline/orchestrator.py`, `merge.py` |
| Fix a misread state code / char confusion | `app/services/plate_rules/corrections.py`, `char_maps.py` |
| Filter a new decal word | `app/services/plate_rules/decals.py` |
| Change the image / deployment | `Dockerfile`, `.github/workflows/ci.yml`, `deploy/argus.container` + `tests/test_deploy.py` |
