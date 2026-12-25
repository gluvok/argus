"""Dedicated coverage for PlateRecognizer OCR-token parsing and plate extraction logic."""

from unittest.mock import patch

from PIL import Image

from app.schemas import PlateCandidate
from app.services.ocr import PlateRecognizer
from app.services.ocr.spatial import get_box_geometry, suppress_overlapping_candidates
from app.services.ocr.strategies import RapidOCREngine
from app.services.plate_rules import PlateRead
from tests.helpers import rapidocr_engine, rapidocr_plates


def test_single_token_exact_plate_match():
    assert rapidocr_plates(["RJ09GA0165"], [0.95], [[0, 0, 100, 30]]) == [PlateRead("RJ09GA0165", 0)]


def test_two_line_spatial_pairing():
    """Plate split across two OCR lines: state+district on one line, series+serial directly below it."""
    results = rapidocr_plates(["RJ09", "GA0165"], [0.90, 0.92], [[0, 0, 40, 20], [0, 22, 60, 42]])
    assert results[0].plate == "RJ09GA0165"


def test_decal_words_filtered_no_false_match():
    assert rapidocr_plates(["ASHOK LEYLAND", "TRANSPORT"], [0.90, 0.90], [[0, 0, 100, 20], [0, 22, 100, 42]]) == []


def test_no_ocr_tokens_returns_empty():
    assert rapidocr_plates([], [], []) == []


def test_get_box_geometry():
    polygon = [[10.0, 20.0], [50.0, 20.0], [50.0, 40.0], [10.0, 40.0]]
    assert get_box_geometry(polygon) == (30.0, 30.0, (10, 20, 50, 40))
    assert get_box_geometry([10.0, 20.0, 50.0, 40.0]) == (30.0, 30.0, (10, 20, 50, 40))


def test_engine_failure_counts_as_no_plate():
    with patch("app.services.ocr.recognizer.get_rapidocr_engine", side_effect=Exception("OpenVINOError derives from it")):
        assert RapidOCREngine().scan_full_frame(Image.new("RGB", (50, 50))) == []


def test_failing_contrast_retry_keeps_the_doubtful_first_read():
    first = rapidocr_engine(["KL54H369"], [0.99], [[0, 0, 120, 30]])
    with patch("app.services.ocr.recognizer.get_rapidocr_engine", side_effect=[first, Exception("OpenVINO")]):
        assert PlateRecognizer().recognize(Image.new("RGB", (100, 100))) == [PlateRead("KL54H369", 1)]


@patch("app.services.ocr.PlateRecognizer._extract_plates_from_image_array")
def test_recognize_two_pass_enhancement_success(mock_extract, sample_image_bytes):
    mock_extract.side_effect = [[], [PlateRead("RJ09GA0165", 0)]]
    assert PlateRecognizer().recognize(sample_image_bytes) == [PlateRead("RJ09GA0165", 0)]
    assert mock_extract.call_count == 2


@patch("app.services.ocr.spatial.enhancer.enhance_contrast", side_effect=RuntimeError("Contrast filter error"))
@patch("app.services.ocr.PlateRecognizer._extract_plates_from_image_array", return_value=[])
def test_recognize_two_pass_enhancement_error_handled(_extract, _enhance, sample_image_bytes):
    assert PlateRecognizer().recognize(sample_image_bytes) == []


@patch("app.services.ocr.PlateRecognizer._extract_plates_from_image_array")
def test_recognize_returns_empty_when_both_passes_miss(mock_extract, sample_image_bytes):
    mock_extract.side_effect = [[], []]
    assert PlateRecognizer().recognize(sample_image_bytes) == []
    assert mock_extract.call_count == 2


def test_extract_multiple_distinct_plates():
    results = rapidocr_plates(["RJ09GA0165", "DL01AB1234"], [0.95, 0.92], [[0, 0, 100, 30], [200, 200, 300, 230]])
    assert {r.plate for r in results} == {"RJ09GA0165", "DL01AB1234"}


def test_suppress_overlapping_candidates():
    candidates = [
        PlateCandidate("RJ09GA0165", 0, 0.95, 10.0, (0, 0, 100, 30)),
        PlateCandidate("RJ09GA0168", 1, 0.80, 12.0, (5, 2, 98, 28)),  # a doubtful second read of the same box
        PlateCandidate("DL01AB1234", 0, 0.90, 200.0, (200, 200, 300, 230)),
        PlateCandidate("RJ09GA0165", 0, 0.85, 400.0, (400, 400, 500, 430)),  # the number painted twice
    ]
    assert [c.plate for c in suppress_overlapping_candidates(candidates)] == ["RJ09GA0165", "DL01AB1234"]
