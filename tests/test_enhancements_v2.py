"""Tests for box containment, cab-occupant counting, 8/9-char normalisation, state-prefix fixes, and CLAHE bounds."""

from unittest.mock import patch

import pytest
from PIL import Image

from app.services.detector import VehicleDetector
from app.services.detector.box import BoundingBox
from app.services.ocr.spatial import enhance_contrast
from app.services.plate_rules import (
    PlateRead,
    best_plate_read,
    normalize_candidate_strings,
)
from app.services.plate_rules.normalizers import normalize_layouts
from tests.helpers import yolo_model


def test_is_contained_geometric_evaluations():
    # Inner box fully inside outer box
    outer = BoundingBox(10, 10, 100, 100)
    assert outer.contains((30, 30, 50, 50), 0.80) is True

    # Inner box partially overlapping (around 25% overlap)
    assert outer.contains((5, 5, 25, 25), 0.80) is False

    # Non-overlapping boxes
    assert outer.contains((150, 150, 200, 200), 0.80) is False

    # Degenerate zero-area boxes
    assert outer.contains((10, 10, 10, 10), 0.80) is False


@patch("app.services.detector.VehicleDetector.get_model")
def test_cab_occupant_counted_as_human_not_vehicle(mock_get_model, sample_image_bytes):
    """A person inside the truck box counts toward human_count and never becomes a vehicle."""
    mock_get_model.return_value = yolo_model([0, 7], [0.85, 0.90], [[30, 30, 50, 50], [10, 10, 90, 90]])

    res = VehicleDetector().detect(sample_image_bytes)

    assert [v.vehicle_type for v in res.vehicles] == ["truck"]
    assert res.human_count == 1


def test_expanded_9_and_8_char_normalizations():
    # 9-char plate with 3-digit registration number: RJ 09 GA 165
    res_9 = normalize_layouts("RJ09GA165", "RJ")
    assert any("RJ09GA165" in cand for cand in res_9)

    # 9-char plate with series 'I' misread: RJ 09 IA 165 -> RJ 09 JA 165
    res_9_series = normalize_layouts("RJ09IA165", "RJ")
    assert any("JA" in cand for cand in res_9_series)

    # 8-char plate with single-digit district and 3-digit number: DL 1 CX 274
    res_8 = normalize_layouts("DL1CX274", "DL")
    assert any("DL1CX274" in cand for cand in res_8)

    # Full candidate normalization pipeline for 9-char plate
    all_cands = normalize_candidate_strings("RJ09GA165")
    assert "RJ09GA165" in all_cands


@pytest.mark.parametrize(
    ("raw", "plate"),
    [("0D01AB1234", "OD01AB1234"), ("7G01AB1234", "TG01AB1234"), ("TC01AB1234", "TG01AB1234")],
)
def test_misread_state_code_is_corrected(raw, plate):
    assert best_plate_read(raw) == PlateRead(plate, 2)


def test_bounded_clahe_contrast_enhancement():
    # Small image (100x100) -> scaled up, bounded by 640
    small_img = Image.new("RGB", (100, 100), color="gray")
    enhanced_small = enhance_contrast(small_img)
    assert enhanced_small.width > 100
    assert enhanced_small.width <= 640

    # Large image (500x500) -> min edge >= 300, not scaled up
    large_img = Image.new("RGB", (500, 500), color="gray")
    enhanced_large = enhance_contrast(large_img)
    assert enhanced_large.size == (500, 500)
