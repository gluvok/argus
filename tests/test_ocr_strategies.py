"""Tests for OCR strategies and generic crop scanning."""

from unittest.mock import MagicMock, patch

from PIL import Image

from app.schemas import DetectedVehicle, PlateResult
from app.services.ocr.strategies import (
    FastALPROCREngine,
    RapidOCREngine,
    scan_crops_with_engine,
)


def test_ocr_strategy_names():
    """Verify concrete strategies expose expected names."""
    assert FastALPROCREngine().name == "Fast-ALPR"
    assert RapidOCREngine().name == "RapidOCR"


def test_strategy_scan_crops_with_mock_engine():
    """Verify generic crop scanner loops over vehicles and respects early exit."""
    mock_engine = MagicMock()
    v1 = DetectedVehicle(vehicle_type="car", box=(0, 0, 100, 100), crop=Image.new("RGB", (50, 50)))
    v2 = DetectedVehicle(vehicle_type="truck", box=(0, 0, 80, 80), crop=Image.new("RGB", (50, 50)))

    mock_engine.scan_vehicle.side_effect = [
        [PlateResult(plate="DL01AB1234", vehicle_box=(0, 0, 100, 100))],
        [PlateResult(plate="HR26CD5678", vehicle_box=(0, 0, 80, 80))],
    ]

    with patch("app.core.config.settings.ENABLE_MULTI_VEHICLE_OCR", False):
        results = scan_crops_with_engine(mock_engine, [v1, v2])
        assert len(results) == 1
        assert results[0].plate == "DL01AB1234"
        assert mock_engine.scan_vehicle.call_count == 1

    mock_engine.reset_mock()
    mock_engine.scan_vehicle.side_effect = [
        [PlateResult(plate="DL01AB1234", vehicle_box=(0, 0, 100, 100))],
        [PlateResult(plate="HR26CD5678", vehicle_box=(0, 0, 80, 80))],
    ]
    with patch("app.core.config.settings.ENABLE_MULTI_VEHICLE_OCR", True):
        results = scan_crops_with_engine(mock_engine, [v1, v2])
        assert len(results) == 2
        assert mock_engine.scan_vehicle.call_count == 2
