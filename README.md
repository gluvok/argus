# Argus — ANPR Microservice

Reads Indian vehicle number plates from an uploaded image for weighbridge gatekeeping. Runs as a FastAPI service on a Raspberry Pi 5, CPU-only, listening on `127.0.0.1:8000`.

- **Consumers:** Hermes (same Pi) and Janus. Their integration contract is [docs/argus-spec.md](docs/argus-spec.md).
- **Contributing / AI agents:** see [CLAUDE.md](CLAUDE.md) and [AGENTS.md](AGENTS.md).

---

## How it works

Each image goes through Stage 1 **vehicle detection** with YOLO26n (OpenVINO, `yolo26n_openvino_model/`). Vehicles are sorted largest-first, then Stage 2 **plate reading** runs a 6-tier cascade. Each tier runs only if no earlier tier read the largest vehicle's plate cleanly, or any plate if no vehicle was detected (a plate both engines read counts as certain); if none does, the least doubtful read of the largest readable vehicle is returned. A later tier can correct that vehicle's plate but never swap in another vehicle's:

| Tier | Engine | Input | `vehicle_box` | Approx. latency* |
|---|---|---|---|---|
| 1 | Fast-ALPR (YOLOv9-s plate detector + CCT-XS OCR, ONNX Runtime) | vehicle crops | set | ~30–50 ms |
| 2 | Fast-ALPR | full frame (covers non-COCO vehicles such as tractors) | `null` | ~30–50 ms |
| 3 | RapidOCR (OpenVINO) + 2D spatial token pairing + contrast retry | vehicle crops | set | ~120–180 ms |
| 4 | RapidOCR | full frame | `null` | ~220–280 ms |
| 5 | RapidOCR on the enlarged plate box | vehicle crops | set | not measured on the Pi |
| 6 | RapidOCR on the enlarged plate box | full frame | `null` | not measured on the Pi |

Every candidate is normalised and validated against Indian registration rules (state codes, OCR-confusion fixes, HSRP `IND` prefix, decal and phone-number filters) in `app/services/plate_rules/`. Numbers may have 2–4 digits. A read is *clean* when no character had to be changed, the plate has a full 4-digit number, and Fast-ALPR was sure of every character; plates that need more than one change are dropped rather than guessed. Trade certificate plates (`MH14TCD204`) have their own pattern and are returned as read.

\* Historical figures. Measure on your hardware with `uv run python test_direct.py`.

---

## Local development

**Prerequisites:** [uv](https://docs.astral.sh/uv/) and Python 3.14 with the GIL (`.python-version` = `3.14+gil`; free-threaded 3.14t is not supported). On first run, Fast-ALPR downloads its plate models to `~/.cache/open-image-models/` and `~/.cache/fast-plate-ocr/`, so you need internet once.

```bash
uv sync                                  # install runtime + dev dependencies
uv run fastapi dev                       # hot-reload server → http://localhost:8000/docs
uv run fastapi run --host 127.0.0.1      # production mode locally
```

### Configuration

Optional `.env` in the working directory (see `.env.example`):

| Variable | Default | Effect |
|---|---|---|
| `ENABLE_MULTI_VEHICLE_OCR` | `false` | `true` returns plates from every vehicle in the frame instead of stopping at the first vehicle with a match. Slower: further tiers run while a vehicle with a visible plate is still unread |

Thresholds are code constants in `app/core/constants.py`. Set host and port on the `fastapi` command line.

### Checks (run before every push)

```bash
uv run ruff check --fix
uv run ty check
uv run pytest tests/ -v
```

`git config core.hooksPath .githooks` enables a pre-push hook that runs the same three. CI (`.github/workflows/ci.yml`) runs them on every PR to `main`.

---

## API

### `POST /recognize`

Multipart upload with one field, `file`: JPEG, PNG, WebP or BMP.

```bash
curl -X POST "http://127.0.0.1:8000/recognize" \
  -H "Accept: application/json" \
  -F "file=@tests/images/1.jpg"
```

`200 OK`:

```json
{
  "results": [
    { "plate": "RJ09GA0165", "vehicle_box": [10, 10, 50, 50], "execution_time_ms": 31.42, "matches_format": true }
  ],
  "human_count": 1,
  "execution_time_ms": 31.42
}
```

- `plate`: uppercase, no separators.
- `vehicle_box`: `[x1, y1, x2, y2]` in image pixels, or `null` when the plate came from a full-frame tier.
- `matches_format`: `false` when the text on the plate matches no known Indian format. `plate` is then the raw text, not a registration number: check this before acting on it.
- `human_count`: people detected anywhere in the frame (a visible driver counts), `0` when none.
- **No plate found still returns `200` with `"results": []`.**
- Every response except a 500 `InternalServerError` carries an `X-Process-Time-Ms` header.

Errors use one JSON shape: `success`, `status_code`, `message`, `error_type`, `details`, `timestamp`.

| Status | `error_type` | Cause |
|---|---|---|
| 400 | `InvalidImageError` | wrong content type, empty file, unsupported or corrupt image, more than 25 megapixels or 30 MB |
| 422 | `RequestValidationError` | missing `file` field |
| 500 | `InternalServerError` / `ContractViolation` | engine or internal failure |

### `GET /health` and `GET /`

```bash
curl http://127.0.0.1:8000/health
# {"status":"healthy","service":"Argus ANPR Microservice","version":"dev"}
```

`/health` is static. It doesn't confirm that the models loaded, so use a real `/recognize` call as a readiness check. `version` reports `"dev"` because the project isn't installed as a package.

`GET /` returns name, version, status and a link to `/docs`.

---

## Deploying to the Raspberry Pi 5

Every green build of `main` publishes an arm64 image to `ghcr.io/gluvok/argus`. The Pi runs it with Podman (5.0 or newer) as a systemd service, and Podman updates it from there.

GitHub creates the package as private. After the first publish, make it public once under the gluvok organisation's **Packages → argus → Package settings → Change visibility**, so the Pi can pull without logging in.

One-time setup on the Pi:

```bash
sudo podman pull ghcr.io/gluvok/argus:latest          # check that the Pi can reach the image first

# Only if Argus was installed by the old deploy.py: its unit would override this one.
# Settings in /opt/argus/.env are not read any more; see "Settings on the Pi" below.
sudo systemctl disable --now argus && sudo rm /etc/systemd/system/argus.service

sudo mkdir -p /etc/containers/systemd
sudo curl -fsSL -o /etc/containers/systemd/argus.container \
  https://raw.githubusercontent.com/gluvok/argus/main/deploy/argus.container
sudo systemctl daemon-reload
sudo systemctl start argus                            # also starts on every boot from now on
sudo systemctl enable --now podman-auto-update.timer  # checks for a new image daily, around midnight
```

An update restarts the service. If the new version doesn't answer `/health`, Podman goes back to the previous image. Changes to `argus.container` itself are not picked up automatically: download it again, then run `sudo systemctl daemon-reload && sudo systemctl restart argus`.

```bash
sudo podman auto-update      # update now instead of waiting for the timer
systemctl status argus
journalctl -u argus -f
```

**Settings on the Pi** go in `/etc/containers/systemd/argus.container.d/local.conf`, which survives re-downloading the unit. Apply them with the same `daemon-reload` and `restart`.

```ini
[Container]
Environment=ENABLE_MULTI_VEHICLE_OCR=true
# Stay on one version instead of following latest (full commit SHA):
# Image=ghcr.io/gluvok/argus:<commit-sha>
```

Full details are in [docs/argus-spec.md §6](docs/argus-spec.md#6-edge-deployment-raspberry-pi-5).

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `/recognize` is slow (RapidOCR latency) and the log shows `Fast-ALPR failed` | Fast-ALPR models failed to download at the first start. Later starts use the downloaded files (on the Pi, in the Podman volume `argus-models`) | Restore the internet connection. Argus tries again about once a minute, when a request comes in, and replaces a file whose download was cut off |
| `matches_format: false` on a clear plate | Plate format not supported (e.g. BH-series) or misread; `plate` holds the raw text | Check the `[pipeline] Tier N` log lines; adjust `app/services/plate_rules/` |
| `200` with `results: []` on a clear plate | The plate detector found no plate, or the text was filtered as a decal | Check the `[pipeline] Tier N` log lines; adjust `app/services/plate_rules/` |
| Requests queue up under load | Only 4 inferences run at once (`MAX_CONCURRENT_INFERENCES`) | Send one request per camera trigger; set a client timeout |
| Can't reach the service from another machine | Bound to loopback by design | Call it from the same host |
