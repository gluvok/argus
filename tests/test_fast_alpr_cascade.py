"""Tests for the cascaded vehicle-first ANPR fallback pipeline."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.core.config import settings
from app.services.ocr.fast_alpr import compute_padded_crop
from app.services.pipeline.orchestrator import recognize_plate_image
from app.services.plate_rules import PlateRead, best_plate_read
from tests.helpers import TRUCK, detection, run_cascade


def test_fast_alpr_padding_expansion():
    """Verify compute_padded_crop correctly applies 15% X and 10% Y margin expansion."""
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    bbox = MagicMock(x1=20, y1=20, x2=60, y2=40)
    crop = compute_padded_crop(dummy_img, bbox, pad_x_pct=0.15, pad_y_pct=0.10)
    assert crop.shape[0] == 30
    assert crop.shape[1] == 60


PLATE = ("RJ09GA0165", 0)


@pytest.mark.parametrize(
    ("tiers", "vehicles", "result", "used"),
    [
        ({1: {TRUCK: [PLATE]}}, (TRUCK,), [("RJ09GA0165", TRUCK)], [1]),
        # Only the full frame shows a plate: keep looking for the truck's own one.
        ({2: {None: [PLATE]}}, (TRUCK,), [("RJ09GA0165", None)], [1, 2, 3, 4, 5, 6]),
        ({2: {None: [PLATE]}}, (), [("RJ09GA0165", None)], [2]),  # a tractor, say, is no vehicle to YOLO
        ({3: {TRUCK: [PLATE]}}, (TRUCK,), [("RJ09GA0165", TRUCK)], [1, 2, 3]),
        ({4: {None: [PLATE]}}, (), [("RJ09GA0165", None)], [2, 4]),
        ({}, (), [], [2, 4, 6]),
    ],
)
def test_cascade_runs_only_the_tiers_it_needs(sample_image_bytes, tiers, vehicles, result, used):
    response, scanned = run_cascade(tiers, sample_image_bytes, vehicles=vehicles)
    assert ([(r.plate, r.vehicle_box) for r in response.results], [tier for tier, _ in scanned]) == (result, used)
    assert response.execution_time_ms > 0


@patch("app.services.ocr.strategies.PlateBoxEngine.scan_vehicle", new=lambda *_: [])
@patch("app.services.ocr.strategies.RapidOCREngine.scan_vehicle", new=lambda *_: [])
@patch("app.services.ocr.strategies.fast_alpr.run_fast_alpr")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_cascade_tier1_multi_vehicle_closest_order_strict_plates(
    mock_yolo, mock_run_fast_alpr, sample_image_bytes
):
    """Tier 1: 3 vehicles (v1 unplated, v2 plated, v3 plated) returns exactly 2 results."""
    mock_yolo.return_value = detection((0, 0, 100, 100), (0, 0, 80, 80), (0, 0, 50, 50))

    # Side effect for v1 (closest), v2 (second closest), v3 (third closest)
    mock_run_fast_alpr.side_effect = [
        [],  # v1 crop: unplated
        [PlateRead("DL01AB1234", 0)],  # v2 crop: plated
        [PlateRead("HR26CD5678", 0)],  # v3 crop: plated
        [],  # full frame, still looking for v1's plate
    ]

    with patch.object(settings, "ENABLE_MULTI_VEHICLE_OCR", True):
        resp = recognize_plate_image(sample_image_bytes, filename="three_vehicles.jpg")

    assert len(resp.results) == 2
    assert resp.results[0].plate == "DL01AB1234"
    assert resp.results[0].vehicle_box == (0, 0, 80, 80)
    assert resp.results[1].plate == "HR26CD5678"
    assert resp.results[1].vehicle_box == (0, 0, 50, 50)


def test_plate_resolver_preserves_valid_gt_series():
    """Verify that legitimate series like GT in RJ14GT4976 are not mutated to GJ."""
    read = best_plate_read("RJ14GT4976")
    assert read is not None and read.plate == "RJ14GT4976"


def test_plate_resolver_corrects_g3_digit_misread():
    """Verify that digit-in-series OCR error G3 and prefix RT are corrected to RJ14GJ4976."""
    read = best_plate_read("RT14G34976")
    assert read is not None and read.plate == "RJ14GJ4976"


def test_plate_resolver_filters_decals_and_phones():
    """Verify that commercial decal words and driver phone numbers are rejected."""
    assert best_plate_read("FASTAG") is None
    assert best_plate_read("GOODSCARRIER") is None
    assert best_plate_read("9414378858") is None
    assert best_plate_read("PASSING") is None


def test_cascade_stage_logging(sample_image_bytes, logs):
    """Verify that stage and tier logging are emitted with [pipeline] prefix."""
    run_cascade({1: {TRUCK: [PLATE]}}, sample_image_bytes, vehicles=(TRUCK,))
    for line in (
        "[pipeline] Starting ANPR for 'image.jpg'",
        "[pipeline] Stage 1: Detected 1 vehicle(s)",
        "[pipeline] Tier 1: Fast-ALPR on the vehicle crops",
        "[pipeline] Tier 1 matched 1 plate(s): ['RJ09GA0165']",
        "[pipeline] Finished ANPR for 'image.jpg': 1 plate(s) found",
    ):
        assert any(line in logged for logged in logs), line


def test_fast_alpr_providers_exclude_coreml():
    """Verify _resolve_onnx_providers filters out CoreMLExecutionProvider to prevent dynamic shape failures."""
    from app.services.ocr.fast_alpr.engine import _resolve_onnx_providers

    with patch(
        "onnxruntime.get_available_providers",
        return_value=["CoreMLExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"],
    ):
        providers = _resolve_onnx_providers()
        assert "CoreMLExecutionProvider" not in providers
        assert providers == ["AzureExecutionProvider", "CPUExecutionProvider"]

    with patch(
        "onnxruntime.get_available_providers",
        return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ):
        providers = _resolve_onnx_providers()
        assert providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_fast_alpr_blank_frame_no_coreml_error():
    """Verify Fast-ALPR inference on an empty image handles zero detections cleanly."""
    from app.services.ocr.fast_alpr.runner import run_fast_alpr

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    plates = run_fast_alpr(blank)
    assert plates == []


def test_fast_alpr_reads_say_where_the_plate_is():
    from open_image_models import BoundingBox

    from app.services.ocr.fast_alpr.runner import run_fast_alpr

    found = MagicMock(bounding_box=BoundingBox(20, 30, 60, 40))
    engine = MagicMock()
    engine.detector.predict.return_value = [found]
    engine.ocr.predict.return_value = MagicMock(text="RJ09GA0165", confidence=[0.99] * 10)
    with patch("app.services.ocr.fast_alpr.runner.get_fast_alpr_engine", return_value=engine):
        reads = run_fast_alpr(np.zeros((100, 100, 3), dtype=np.uint8))
    assert [(r.plate, r.box) for r in reads] == [("RJ09GA0165", (20, 30, 60, 40))]
