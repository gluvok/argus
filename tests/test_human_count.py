"""Tests for the person count taken from the Stage 1 YOLO pass."""

from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from app.core.exceptions import ANPRServiceError
from app.core.logging import logger
from app.schemas import DetectedVehicle, DetectionResult, PlateResult
from app.services.detector import VehicleDetector
from app.services.detector.parser import count_humans
from app.services.ocr.fast_alpr.runner import run_fast_alpr
from app.services.pipeline import recognize_plate_image


def test_count_humans_filters_class_and_threshold():
    cls_ids = np.array([0, 0, 0, 2, 7])
    confs = np.array([0.90, 0.35, 0.34, 0.95, 0.80])
    assert count_humans(cls_ids, confs, 0.35) == 2  # 0.35 counts, 0.34 does not, vehicles ignored


def test_count_humans_empty_and_capped():
    assert count_humans(np.array([]), np.array([]), 0.35) == 0
    assert count_humans(np.zeros(150), np.full(150, 0.9), 0.35) == 100  # MAX_DETECTIONS cap


def test_count_humans_does_not_repeat_cap_warning():
    """parse_detections already warns when detections exceed the cap; counting must not warn again."""
    captured: list[str] = []
    sink_id = logger.add(lambda msg: captured.append(str(msg)), level="WARNING")
    try:
        count_humans(np.zeros(150), np.full(150, 0.9), 0.35)
    finally:
        logger.remove(sink_id)
    assert captured == []


def test_detect_counts_person_on_real_image():
    """Plumbing check on a person the model scores far above the threshold (about 0.86).

    Threshold calibration (a cab driver at about 0.32 in tests/images/19.jpg) is recorded next to
    HUMAN_CONF_THRESH, not asserted here: that score sits too close to the threshold to be stable.
    """
    result = VehicleDetector().detect("tests/images/43.jpg")
    assert result.human_count >= 1


def test_detect_counts_no_humans_on_empty_scene():
    result = VehicleDetector().detect("tests/images/4.jpg")
    assert result.human_count == 0


@patch("app.services.ocr.strategies.RapidOCREngine.scan_full_frame", return_value=[])
@patch("app.services.ocr.strategies.RapidOCREngine.scan_crops", return_value=[])
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_full_frame", side_effect=ANPRServiceError("Fast-ALPR engine failed"))
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_crops", side_effect=ANPRServiceError("Fast-ALPR engine failed"))
@patch("app.services.pipeline.VehicleDetector.detect")
def test_human_count_survives_fast_alpr_failure(mock_detect, _crops, _full, _rapid_crops, _rapid_full, sample_image_bytes):
    car = DetectedVehicle(vehicle_type="car", box=(10, 10, 90, 90), crop=Image.new("RGB", (80, 80)))
    mock_detect.return_value = DetectionResult(vehicles=[car], human_count=2)

    resp = recognize_plate_image(sample_image_bytes, filename="alpr_down.jpg")
    assert resp.human_count == 2
    assert resp.results == []
    assert _rapid_crops.called and _rapid_full.called


def test_fast_alpr_engine_errors_become_service_errors():
    """Engine failures of any type (onnxruntime's derive from Exception) surface as ANPRServiceError."""

    class EngineError(Exception):
        pass

    with (
        patch("app.services.ocr.fast_alpr.runner.get_fast_alpr_engine", side_effect=EngineError("no such file")),
        pytest.raises(ANPRServiceError, match="Fast-ALPR engine failed"),
    ):
        run_fast_alpr(np.zeros((32, 32, 3), dtype=np.uint8))


def test_fast_alpr_preprocessing_error_is_wrapped():
    """A frame cv2 can't convert must fail as ANPRServiceError so the orchestrator falls through to RapidOCR."""
    with pytest.raises(ANPRServiceError, match="Fast-ALPR engine failed"):
        run_fast_alpr(np.zeros((32, 32, 2), dtype=np.uint8))


@patch("app.services.ocr.strategies.FastALPROCREngine.scan_crops")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_human_count_present_on_tier1_hit(mock_detect, mock_scan_crops, sample_image_bytes):
    car = DetectedVehicle(vehicle_type="car", box=(10, 10, 90, 90), crop=Image.new("RGB", (80, 80)))
    mock_detect.return_value = DetectionResult(vehicles=[car], human_count=2)
    mock_scan_crops.return_value = [PlateResult(plate="RJ09GA0165", vehicle_box=(10, 10, 90, 90))]

    resp = recognize_plate_image(sample_image_bytes, filename="tier1.jpg")
    assert resp.results[0].plate == "RJ09GA0165"
    assert resp.human_count == 2


@patch("app.services.ocr.strategies.RapidOCREngine.scan_full_frame", return_value=[])
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_full_frame", return_value=[])
@patch("app.services.pipeline.VehicleDetector.detect")
def test_human_count_present_when_no_plate(mock_detect, _fast, _rapid, sample_image_bytes):
    mock_detect.return_value = DetectionResult(vehicles=[], human_count=1)

    resp = recognize_plate_image(sample_image_bytes, filename="nobody_plate.jpg")
    assert resp.results == []
    assert resp.human_count == 1
