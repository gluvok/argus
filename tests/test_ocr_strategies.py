"""Tests for OCR strategies and generic crop scanning."""

from unittest.mock import MagicMock, patch

from app.core.exceptions import ANPRServiceError
from app.services.ocr.strategies import (
    FastALPROCREngine,
    RapidOCREngine,
    scan_crops_with_engine,
)
from app.services.plate_rules import PlateRead
from tests.helpers import detection


def test_ocr_strategy_names():
    """Verify concrete strategies expose expected names."""
    assert FastALPROCREngine().name == "Fast-ALPR"
    assert RapidOCREngine().name == "RapidOCR"


def test_strategy_scan_crops_with_mock_engine():
    """Verify generic crop scanner loops over vehicles and respects early exit."""
    mock_engine = MagicMock()
    vehicles = detection((0, 0, 100, 100), (0, 0, 80, 80)).vehicles

    mock_engine.scan_vehicle.side_effect = [
        [PlateRead("DL01AB1234", 0)],
        [PlateRead("HR26CD5678", 0)],
    ]

    with patch("app.core.config.settings.ENABLE_MULTI_VEHICLE_OCR", False):
        results = scan_crops_with_engine(mock_engine, vehicles)
        assert len(results) == 1
        assert results[0].plate == "DL01AB1234"
        assert mock_engine.scan_vehicle.call_count == 1

    mock_engine.reset_mock()
    mock_engine.scan_vehicle.side_effect = [
        [PlateRead("DL01AB1234", 0)],
        [PlateRead("HR26CD5678", 0)],
    ]
    with patch("app.core.config.settings.ENABLE_MULTI_VEHICLE_OCR", True):
        results = scan_crops_with_engine(mock_engine, vehicles)
        assert len(results) == 2
        assert mock_engine.scan_vehicle.call_count == 2


def test_failure_on_one_crop_keeps_the_other_crops(logs):
    engine = MagicMock()
    engine.scan_vehicle.side_effect = [[PlateRead("DL01AB1234", 0)], ANPRServiceError("engine failed"), [PlateRead("HR26CD5678", 0)]]
    vehicles = detection((0, 0, 100, 100), (200, 0, 280, 80), (300, 0, 350, 50)).vehicles

    with patch("app.core.config.settings.ENABLE_MULTI_VEHICLE_OCR", True):
        results = scan_crops_with_engine(engine, vehicles)
    assert [(r.plate, r.vehicle_box) for r in results] == [("DL01AB1234", (0, 0, 100, 100)), ("HR26CD5678", (300, 0, 350, 50))]
    assert any(line.startswith("ERROR") and "engine failed" in line for line in logs)
