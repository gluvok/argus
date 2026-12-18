"""Tests for box containment, cab-occupant counting, 8/9-char normalisation, state-prefix fixes, and CLAHE bounds."""

from unittest.mock import patch

import pytest
from PIL import Image

from app.services.detector import VehicleDetector
from app.services.detector.geometry import is_contained
from app.services.ocr.spatial import enhance_contrast
from app.services.plate_rules import (
    parse_plate_info,
    resolve_plate_from_text,
)
from app.services.plate_rules.normalizers import normalize_8_char, normalize_9_char
from tests.helpers import yolo_model


def test_is_contained_geometric_evaluations():
    # Inner box fully inside outer box
    inner = (30, 30, 50, 50)
    outer = (10, 10, 100, 100)
    assert is_contained(inner, outer, threshold=0.80) is True

    # Inner box partially overlapping (around 25% overlap)
    partial_inner = (5, 5, 25, 25)
    assert is_contained(partial_inner, outer, threshold=0.80) is False

    # Non-overlapping boxes
    disjoint_inner = (150, 150, 200, 200)
    assert is_contained(disjoint_inner, outer, threshold=0.80) is False

    # Degenerate zero-area boxes
    zero_box = (10, 10, 10, 10)
    assert is_contained(zero_box, outer, threshold=0.80) is False


@patch("app.services.detector.VehicleDetector.get_model")
def test_cab_occupant_counted_as_human_not_vehicle(mock_get_model, sample_image_bytes):
    """A person inside the truck box counts toward human_count and never becomes a vehicle."""
    mock_get_model.return_value = yolo_model([0, 7], [0.85, 0.90], [[30, 30, 50, 50], [10, 10, 90, 90]])

    res = VehicleDetector().detect(sample_image_bytes)

    assert [v.vehicle_type for v in res.vehicles] == ["truck"]
    assert res.human_count == 1


def test_expanded_9_and_8_char_normalizations():
    # 9-char plate with 3-digit registration number: RJ 09 GA 165
    res_9 = normalize_9_char("RJ09GA165", "RJ")
    assert any("RJ09GA165" in cand for cand in res_9)

    # 9-char plate with series 'I' misread: RJ 09 IA 165 -> RJ 09 JA 165
    res_9_series = normalize_9_char("RJ09IA165", "RJ")
    assert any("JA" in cand for cand in res_9_series)

    # 8-char plate with single-digit district and 3-digit number: DL 1 CX 274
    res_8 = normalize_8_char("DL1CX274", "DL")
    assert any("DL1CX274" in cand for cand in res_8)

    # A 10-char plate that lost a digit is dropped, not repaired into an invented plate
    for raw in ("RJ09GA165", "UP81DT259", "INDUP81DB259", "XRJ14GB123", "0R14GB123"):
        assert resolve_plate_from_text(raw) is None, raw


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("DL1LAE1928", "DL1LAE1928"),  # verbatim read is untouched
        ("UP24AT4S98", "UP24AT4598"),  # one real glyph confusion in the number is still fixed
        ("UP81DTA591", None),  # A is a series letter, not a misread 4: fall through to another tier
        ("HR69TENAADD", None),  # was a spurious HR69TEN4400 inventing a whole number
        ("KA1AB1234", None),  # series letter shifted into the district must not become KA14B1234
    ],
)
def test_number_block_only_maps_real_glyph_confusions(raw, expected):
    assert resolve_plate_from_text(raw) == expected


@pytest.mark.parametrize(
    ("raw", "plate", "state"),
    [("0D01AB1234", "OD01AB1234", "Odisha"), ("7G01AB1234", "TG01AB1234", "Telangana"), ("TC01AB1234", "TG01AB1234", "Telangana")],
)
def test_parse_plate_info_corrects_state_prefix(raw, plate, state):
    assert parse_plate_info(raw) == {"plate": plate, "state": state}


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
