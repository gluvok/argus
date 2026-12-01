# Human Count Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `/recognize` responses carry `human_count`, the number of people YOLO sees in the frame.

**Architecture:** The Stage 1 YOLO pass already returns COCO class 0 (`person`). A new parser function counts those detections; the detector puts the count on `DetectionResult`; the orchestrator copies it onto `RecognitionResponse`.

**Tech Stack:** Python 3.14, FastAPI, Pydantic v2, ultralytics YOLO26n (OpenVINO), pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-01-human-count-design.md`

## Global Constraints

- Field: `human_count: int`, default `0`, top level of `RecognitionResponse`, always present.
- Constant: `HUMAN_CONF_THRESH = 0.35` in `app/core/constants.py`. Person class id: `0`.
- No box-area filter for people. `MAX_DETECTIONS` (100) cap still applies.
- No existing response field changes. No extra model or inference pass.
- Verification loop before every commit: `uv run ruff check --fix && uv run ty check && uv run pytest` (AGENTS.md §5). Conventional commits.
- Do not stage `skills-lock.json`, `.agents/skills/find-skills/` or `.claude/` (the user's uncommitted skill install).

## Review Focus

1. **A detection with confidence exactly 0.35** — counts (`>=`, same as vehicles). Test in Task 1.
2. **No boxes at all / YOLO returns `boxes=None`** — `human_count == 0`, no exception. Test in Task 2.
3. **Plate found in tier 1 (early return)** — the count is still in the response, not only when all tiers run. Test in Task 3.
4. **More than 100 raw detections** — only the capped detections are counted, matching vehicles. Test in Task 1.
5. **Mocks of `detect` that build `DetectionResult(vehicles=...)` without a count** — still work, response says `0`. Covered by the existing 27 pipeline tests passing unchanged in Task 3.

---

### Task 1: Count people in the parser

**Files:**
- Modify: `app/core/constants.py` (after `VEHICLE_CONF_THRESH`)
- Modify: `app/services/detector/constants.py`
- Modify: `app/services/detector/parser.py`
- Test: `tests/test_vehicle_dedup.py`

**Interfaces:**
- Produces: `count_humans(cls_ids: np.ndarray, confs: np.ndarray, conf_thresh: float) -> int` in `app/services/detector/parser.py`; `PERSON_CLASS_ID = 0` in `app/services/detector/constants.py`; `HUMAN_CONF_THRESH = 0.35` in `app/core/constants.py`.

- [ ] **Step 1: Write the failing tests** in `tests/test_vehicle_dedup.py`

```python
def test_count_humans_filters_class_and_threshold():
    from app.services.detector.parser import count_humans
    cls_ids = np.array([0, 0, 0, 2, 7])
    confs = np.array([0.90, 0.35, 0.34, 0.95, 0.80])
    assert count_humans(cls_ids, confs, 0.35) == 2  # 0.35 counts, 0.34 does not, vehicles ignored

def test_count_humans_empty_and_capped():
    from app.services.detector.parser import count_humans
    assert count_humans(np.array([]), np.array([]), 0.35) == 0
    assert count_humans(np.zeros(150), np.full(150, 0.9), 0.35) == 100  # MAX_DETECTIONS cap
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_vehicle_dedup.py -k count_humans -v` — Expected: FAIL, `ImportError: cannot import name 'count_humans'`.

- [ ] **Step 3: Implement `count_humans`** and add the two constants. Apply `bounded(..., dc.MAX_DETECTIONS, "detections")` to the zipped pairs, the same way `parse_detections` does, then count `int(cls) == PERSON_CLASS_ID and conf >= conf_thresh`.

- [ ] **Step 4: Run to verify they pass** — same command, Expected: PASS.

- [ ] **Step 5: Run the loop and commit**

```bash
git add app/core/constants.py app/services/detector/constants.py app/services/detector/parser.py tests/test_vehicle_dedup.py
git commit -m "feat(detector): count person detections"
```

### Task 2: Detector reports the count

**Files:**
- Modify: `app/schemas.py` (`DetectionResult`)
- Modify: `app/services/detector/detector.py` (`_run_detection`, `detect`)
- Test: `tests/test_services.py`

**Interfaces:**
- Consumes: `count_humans` and `HUMAN_CONF_THRESH` from Task 1.
- Produces: `DetectionResult.human_count: int = 0`; `VehicleDetector._run_detection(img, v_conf) -> tuple[list[tuple[str, BoundingBox]], int]`; `VehicleDetector.detect(...)` returns `DetectionResult(vehicles=..., human_count=...)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_services.py`
  - Extend `test_yolo_detector_human_outside` (classes `[0, 2]`, confs `[0.85, 0.90]`): add `assert res.human_count == 1`.
  - Extend `test_yolo_empty_boxes` (`boxes = None`): add `assert res.human_count == 0`.
  - Extend `test_yolo_detector_multiple_vehicles` (classes `[2, 7]`): add `assert res.human_count == 0`.

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_services.py -v` — Expected: FAIL, `AttributeError: 'DetectionResult' object has no attribute 'human_count'`.

- [ ] **Step 3: Implement.** Add the dataclass field. In `_run_detection`, return `([], 0)` on the existing empty-boxes early return; otherwise return `(parse_detections(...), count_humans(c_ids, confs, constants.HUMAN_CONF_THRESH))`. Update `detect` to unpack both.

- [ ] **Step 4: Run to verify they pass** — same command, Expected: PASS.

- [ ] **Step 5: Run the loop and commit**

```bash
git add app/schemas.py app/services/detector/detector.py tests/test_services.py
git commit -m "feat(detector): return human count with detections"
```

### Task 3: Response carries `human_count`, docs updated

**Files:**
- Modify: `app/schemas.py` (`RecognitionResponse`)
- Modify: `app/services/pipeline/orchestrator.py` (`_execute_cascade`, `_build_response`, `recognize_plate_image`)
- Modify: `docs/argus-spec.md` (§1.1 example + field table, client checklist §7), `README.md` (response example and field notes), `CLAUDE.md` (request path / invariants)
- Test: `tests/test_pipeline.py`, `tests/test_api_recognition.py`, `tests/test_schemas.py`

**Interfaces:**
- Consumes: `DetectionResult.human_count` from Task 2.
- Produces: `RecognitionResponse.human_count: int = Field(default=0, description="Number of people detected in the frame")`; `_execute_cascade(prepared_img, filename) -> tuple[list[PlateResult], int]`; `_build_response(results, start_time, human_count: int) -> RecognitionResponse`.

- [ ] **Step 1: Write the failing tests**
  - `tests/test_pipeline.py::test_human_count_present_on_tier1_hit`: mock `detect` → `DetectionResult(vehicles=[car], human_count=2)`, mock `FastALPROCREngine.scan_crops` → `[PlateResult(plate="RJ09GA0165", vehicle_box=(10, 10, 90, 90))]`; assert `resp.human_count == 2` and `resp.results[0].plate == "RJ09GA0165"`.
  - `tests/test_pipeline.py::test_human_count_present_when_no_plate`: `DetectionResult(vehicles=[], human_count=1)`, both full-frame scans return `[]`; assert `resp.results == []` and `resp.human_count == 1`.
  - `tests/test_api_recognition.py::test_recognize_sample_image`: add `assert response.json()["human_count"] == 0`.
  - `tests/test_schemas.py::test_recognition_response_valid`: add `assert RecognitionResponse(execution_time_ms=1.0).human_count == 0`.

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_pipeline.py tests/test_api_recognition.py tests/test_schemas.py -v` — Expected: FAIL on the four new/extended assertions.

- [ ] **Step 3: Implement.** Add the response field (place it between `results` and `execution_time_ms`). `_execute_cascade` takes `detection.human_count` and returns it alongside every tier's result (all four return points). `recognize_plate_image` passes it to `_build_response`. Log it in the existing "Stage 1: Detected N vehicle(s)" line.

- [ ] **Step 4: Run to verify they pass** — same command, Expected: PASS; then full `uv run pytest`, Expected: all pass with no edits to the 27 existing `detect` mocks.

- [ ] **Step 5: Update docs.** Spec §1.1: add `"human_count": 1` to the example and a table row: `human_count | int | People (COCO person, conf ≥ 0.35) anywhere in the frame, including a driver visible through the windscreen. 0 when none. Independent of plate tiers.` Client checklist: "`human_count == 0` means no person detected; a visible driver counts as 1." Same example update in `README.md`; one line in `CLAUDE.md` invariants.

- [ ] **Step 6: Run the loop and commit**

```bash
git add app/schemas.py app/services/pipeline/orchestrator.py tests/test_pipeline.py tests/test_api_recognition.py tests/test_schemas.py docs/argus-spec.md README.md CLAUDE.md
git commit -m "feat(api): return human_count in /recognize responses"
```

### Task 4: Verify against real images

- [ ] **Step 1:** OpenAPI diff against `origin/main`: the only change is `human_count` (integer, default 0) in `RecognitionResponse`.
- [ ] **Step 2:** In-process `TestClient` run over all `tests/images/*.jpg`: plates identical to `origin/main` for every image; list each image's `human_count`, and spot-check two non-zero and two zero images by eye.
- [ ] **Step 3:** Report latency: median `execution_time_ms` over the set, before and after (expected unchanged within noise).
