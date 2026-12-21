"""Tests for the 4-tier cascaded vehicle-first ANPR fallback pipeline."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from app.core.config import settings
from app.core.logging import logger
from app.schemas import DetectedVehicle, DetectionResult, PlateResult
from app.services.ocr.fast_alpr import compute_padded_crop
from app.services.pipeline.orchestrator import recognize_plate_image


def test_fast_alpr_padding_expansion():
    """Verify compute_padded_crop correctly applies 15% X and 10% Y margin expansion."""
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    bbox = MagicMock(x1=20, y1=20, x2=60, y2=40)
    crop = compute_padded_crop(dummy_img, bbox, pad_x_pct=0.15, pad_y_pct=0.10)
    assert crop.shape[0] == 30
    assert crop.shape[1] == 60


@patch("app.services.ocr.strategies.FastALPROCREngine.scan_full_frame")
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_crops")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_cascade_tier1_crop_fast_alpr_early_exit(
    mock_yolo, mock_fast_crop, mock_fast_ff, sample_image_bytes
):
    """Tier 1: Vehicle detected and crop Fast-ALPR finds plate; full-frame is skipped."""
    mock_yolo.return_value = DetectionResult(
        vehicles=[DetectedVehicle(vehicle_type="car", box=(10, 10, 50, 50), crop=Image.new("RGB", (40, 40)))]
    )
    mock_fast_crop.return_value = [PlateResult(plate="RJ09GA0165", vehicle_box=(10, 10, 50, 50))]

    resp = recognize_plate_image(sample_image_bytes, filename="clear_plate.jpg")

    assert mock_yolo.call_count == 1
    assert mock_fast_crop.call_count == 1
    assert mock_fast_ff.call_count == 0
    assert len(resp.results) == 1
    assert resp.results[0].plate == "RJ09GA0165"
    assert resp.results[0].vehicle_box == (10, 10, 50, 50)
    assert resp.results[0].execution_time_ms > 0


@patch("app.services.ocr.fast_alpr.runner.run_fast_alpr")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_cascade_tier1_multi_vehicle_closest_order_strict_plates(
    mock_yolo, mock_run_fast_alpr, sample_image_bytes
):
    """Tier 1: 3 vehicles (v1 unplated, v2 plated, v3 plated) returns exactly 2 results."""
    dummy_crop = Image.new("RGB", (40, 40))
    # v1: 100x100 (area 10000 - closest), v2: 80x80 (area 6400), v3: 50x50 (area 2500)
    v1 = DetectedVehicle(vehicle_type="car", box=(0, 0, 100, 100), crop=dummy_crop)
    v2 = DetectedVehicle(vehicle_type="truck", box=(0, 0, 80, 80), crop=dummy_crop)
    v3 = DetectedVehicle(vehicle_type="bus", box=(0, 0, 50, 50), crop=dummy_crop)
    mock_yolo.return_value = DetectionResult(vehicles=[v1, v2, v3])

    # Side effect for v1 (closest), v2 (second closest), v3 (third closest)
    mock_run_fast_alpr.side_effect = [
        [],  # v1 crop: unplated
        ["DL01AB1234"],  # v2 crop: plated
        ["HR26CD5678"],  # v3 crop: plated
    ]

    with patch.object(settings, "ENABLE_MULTI_VEHICLE_OCR", True):
        resp = recognize_plate_image(sample_image_bytes, filename="three_vehicles.jpg")

    assert len(resp.results) == 2
    assert resp.results[0].plate == "DL01AB1234"
    assert resp.results[0].vehicle_box == (0, 0, 80, 80)
    assert resp.results[1].plate == "HR26CD5678"
    assert resp.results[1].vehicle_box == (0, 0, 50, 50)


@patch("app.services.ocr.strategies.FastALPROCREngine.scan_full_frame")
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_crops")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_cascade_tier2_crop_miss_full_frame_fast_alpr(
    mock_yolo, mock_fast_crop, mock_fast_ff, sample_image_bytes
):
    """Tier 2: Crop Fast-ALPR misses, full-frame Fast-ALPR succeeds."""
    mock_yolo.return_value = DetectionResult(
        vehicles=[DetectedVehicle(vehicle_type="car", box=(10, 10, 50, 50), crop=Image.new("RGB", (40, 40)))]
    )
    mock_fast_crop.return_value = []
    mock_fast_ff.return_value = [PlateResult(plate="MH12AB1234", vehicle_box=None)]

    resp = recognize_plate_image(sample_image_bytes, filename="distant_vehicle.jpg")

    assert mock_fast_crop.call_count == 1
    assert mock_fast_ff.call_count == 1
    assert len(resp.results) == 1
    assert resp.results[0].plate == "MH12AB1234"
    assert resp.results[0].vehicle_box is None


@patch("app.services.ocr.strategies.FastALPROCREngine.scan_full_frame")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_cascade_tier2_tractor_zero_vehicle_fast_alpr(
    mock_yolo, mock_fast_ff, sample_image_bytes
):
    """Tier 2: Zero vehicles detected (tractor/non-COCO) falls back to full-frame Fast-ALPR."""
    mock_yolo.return_value = DetectionResult(vehicles=[])
    mock_fast_ff.return_value = [PlateResult(plate="PB08EE1234", vehicle_box=None)]

    resp = recognize_plate_image(sample_image_bytes, filename="tractor.jpg")

    assert mock_fast_ff.call_count == 1
    assert len(resp.results) == 1
    assert resp.results[0].plate == "PB08EE1234"
    assert resp.results[0].vehicle_box is None


@patch("app.services.ocr.strategies.RapidOCREngine.scan_full_frame")
@patch("app.services.ocr.strategies.RapidOCREngine.scan_crops")
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_full_frame")
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_crops")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_cascade_tier3_crop_rapidocr_fallback(
    mock_yolo, mock_fast_crop, mock_fast_ff, mock_rapid_crop, mock_rapid_ff, sample_image_bytes
):
    """Tier 3: Fast-ALPR fails on crop and full frame; crop RapidOCR succeeds with vehicle_box."""
    mock_yolo.return_value = DetectionResult(
        vehicles=[DetectedVehicle(vehicle_type="truck", box=(10, 10, 50, 50), crop=Image.new("RGB", (40, 40)))]
    )
    mock_fast_crop.return_value = []
    mock_fast_ff.return_value = []
    mock_rapid_crop.return_value = [PlateResult(plate="UP14AB9999", vehicle_box=(10, 10, 50, 50))]

    resp = recognize_plate_image(sample_image_bytes, filename="dirty_plate.jpg")

    assert mock_fast_crop.call_count == 1
    assert mock_fast_ff.call_count == 1
    assert mock_rapid_crop.call_count == 1
    assert mock_rapid_ff.call_count == 0
    assert len(resp.results) == 1
    assert resp.results[0].plate == "UP14AB9999"
    assert resp.results[0].vehicle_box == (10, 10, 50, 50)


@patch("app.services.ocr.strategies.RapidOCREngine.scan_full_frame")
@patch("app.services.ocr.strategies.RapidOCREngine.scan_crops")
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_full_frame")
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_crops")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_cascade_tier4_full_frame_rapidocr_fallback(
    mock_yolo, mock_fast_crop, mock_fast_ff, mock_rapid_crop, mock_rapid_ff, sample_image_bytes
):
    """Tier 4: All crop passes and full-frame Fast-ALPR fail; full-frame RapidOCR succeeds."""
    mock_yolo.return_value = DetectionResult(vehicles=[])
    mock_fast_ff.return_value = []
    mock_rapid_ff.return_value = [PlateResult(plate="DL01XY9999", vehicle_box=None)]

    resp = recognize_plate_image(sample_image_bytes, filename="full_fallback.jpg")

    assert mock_fast_ff.call_count == 1
    assert mock_rapid_ff.call_count == 1
    assert len(resp.results) == 1
    assert resp.results[0].plate == "DL01XY9999"
    assert resp.results[0].vehicle_box is None


@patch("app.services.ocr.strategies.RapidOCREngine.scan_full_frame")
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_full_frame")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_cascade_all_tiers_empty_returns_clean_response(
    mock_yolo, mock_fast_ff, mock_rapid_ff, sample_image_bytes
):
    """When all tiers produce no valid plates, thin response has results=[]."""
    mock_yolo.return_value = DetectionResult(vehicles=[])
    mock_fast_ff.return_value = []
    mock_rapid_ff.return_value = []

    resp = recognize_plate_image(sample_image_bytes, filename="empty_road.jpg")

    assert resp.results == []
    assert resp.execution_time_ms > 0


def test_plate_resolver_preserves_valid_gt_series():
    """Verify that legitimate series like GT in RJ14GT4976 are not mutated to GJ."""
    from app.services.plate_rules import resolve_plate_from_text

    assert resolve_plate_from_text("RJ14GT4976") == "RJ14GT4976"


def test_plate_resolver_corrects_g3_digit_misread():
    """Verify that digit-in-series OCR error G3 and prefix RT are corrected to RJ14GJ4976."""
    from app.services.plate_rules import resolve_plate_from_text

    assert resolve_plate_from_text("RT14G34976") == "RJ14GJ4976"


def test_plate_resolver_filters_decals_and_phones():
    """Verify that commercial decal words and driver phone numbers are rejected."""
    from app.services.plate_rules import resolve_plate_from_text

    assert resolve_plate_from_text("FASTAG") is None
    assert resolve_plate_from_text("GOODSCARRIER") is None
    assert resolve_plate_from_text("9414378858") is None
    assert resolve_plate_from_text("PASSING") is None


@patch("app.services.ocr.strategies.FastALPROCREngine.scan_full_frame")
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_crops")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_cascade_stage_logging(mock_yolo, mock_fast_crop, mock_fast_ff, sample_image_bytes):
    """Verify that stage and tier logging are emitted with [pipeline] prefix."""
    mock_yolo.return_value = DetectionResult(
        vehicles=[DetectedVehicle(vehicle_type="car", box=(10, 10, 50, 50), crop=Image.new("RGB", (40, 40)))]
    )
    mock_fast_crop.return_value = [PlateResult(plate="RJ09GA0165", vehicle_box=(10, 10, 50, 50))]

    captured: list[str] = []
    sink_id = logger.add(captured.append, format="{message}")
    try:
        recognize_plate_image(sample_image_bytes, filename="log_test.jpg")
        assert any("[pipeline] Starting ANPR for 'log_test.jpg'" in msg for msg in captured)
        assert any("[pipeline] Stage 1: Detected 1 vehicle(s)" in msg for msg in captured)
        assert any("[pipeline] Tier 1: Scanning 1 vehicle crop(s) via Fast-ALPR" in msg for msg in captured)
        assert any("[pipeline] Tier 1 matched 1 plate(s): ['RJ09GA0165']" in msg for msg in captured)
        assert any("[pipeline] Finished ANPR for 'log_test.jpg': 1 plate(s) found" in msg for msg in captured)
    finally:
        logger.remove(sink_id)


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




@pytest.mark.parametrize(
    ("text", "conf", "expected"),
    [
        # Values from tests/images: a full 10-char read is never gated, only averaged over its characters
        ("UP24AT4598", [1.0] * 9 + [0.30], 0.93),
        # 17.jpg: a confident 9-char read (confident pad slot = nothing dropped) is kept
        ("HR6957084", [1.0, 1.0, 0.99, 1.0, 0.99, 1.0, 1.0, 0.93, 0.98, 1.0], 0.9878),
        # 18.jpg: an exact, already-valid read is kept even with one weak character
        ("HR69F7084", [0.36, 1.0, 1.0, 1.0, 0.97, 1.0, 1.0, 1.0, 0.94, 1.0], 0.9189),
        # 53.jpg: valid as read, but the series letter (A misread as R) is weak: dropped
        ("DL1MR0230", [1.0, 1.0, 1.0, 1.0, 0.41, 1.0, 1.0, 1.0, 1.0, 1.0], None),
        # 33.jpg: 'HR58D358' dropped its last digit, and the first pad slot (0.47) says so
        ("HR58D358", [1.0] * 7 + [0.99, 0.47, 1.0], None),
        # 44.jpg: weak characters throughout a short read
        ("UPB1DT259", [0.84, 0.28, 0.31, 0.36, 0.35, 0.27, 0.43, 0.64, 0.34, 0.85], None),
    ],
)
def test_fast_alpr_short_reads_gated_on_weakest_character(text, conf, expected):
    from app.services.ocr.fast_alpr.runner import _calc_conf

    got = _calc_conf(SimpleNamespace(text=text, confidence=conf))
    assert got == expected if expected is None else got == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize(
    ("fa_raw", "rec", "expected"),
    [
        ("HR6957084", "HR69F7084", "HR69F7084"),  # 17.jpg: RapidOCR fixes a misread Fast-ALPR would repair wrongly
        ("HR58D358", "DHR58D3586", "HR58D3586"),  # 33.jpg: stray characters around the plate are fine
        ("D41LAE1928", "DLILAE1928", None),  # 45.jpg: RapidOCR's read only becomes a plate after repair
        ("RE8948733", "HR89A8733", None),  # 25.jpg: three edits apart, the engines read different text
        ("HR69", "HR69F7084", None),  # too short to cross-check
    ],
)
def test_cross_check_accepts_only_agreeing_verbatim_reads(fa_raw, rec, expected):
    from app.services.ocr.fast_alpr.crosscheck import cross_check

    img = np.zeros((100, 300, 3), dtype=np.uint8)
    bbox = SimpleNamespace(x1=50, y1=30, x2=250, y2=70)
    with patch("app.services.ocr.fast_alpr.crosscheck.run_rapidocr_rec_only", return_value=rec):
        assert cross_check(img, bbox, fa_raw) == expected
