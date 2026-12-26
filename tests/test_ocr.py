"""Dedicated coverage for PlateRecognizer OCR-token parsing and plate extraction logic."""

from unittest.mock import patch

import pytest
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


def _boxes(*corners):
    """One OCR box of 60 x 20 pixels per top left corner."""
    return [[x, y, x + 60, y + 20] for x, y in corners]


def test_two_row_plate_is_read_when_its_first_row_is_also_painted_elsewhere():
    texts, boxes = ["MH14", "WELCOME", "MH14", "GN9239"], _boxes((500, 10), (500, 200), (100, 500), (100, 525))
    assert rapidocr_plates(texts, [0.9] * 4, boxes) == [PlateRead("MH14GN9239", 0)]


def test_two_row_plate_is_read_between_repeated_wording():
    """'BLOW HORN' on both sides, between the plate's rows, must not keep them apart."""
    texts = ["MH14", *["BLOW HORN"] * 6, "GN9239"]
    boxes = _boxes((500, 500), *((x, 512) for x in (0, 100, 200, 800, 900, 1000)), (500, 525))
    assert rapidocr_plates(texts, [0.9] * 8, boxes) == [PlateRead("MH14GN9239", 0)]


@pytest.mark.parametrize(
    ("texts", "scores", "corners", "plate", "box"),
    [
        (["MH14", "MH14", "GN9239"], [0.9] * 3, [(100, 600), (900, 600), (100, 627)], "MH14GN9239", (100, 600, 160, 647)),
        (["MH12", "AB1234", "MH12"], [0.9, 0.9, 0.6], [(0, 0), (100, 0), (700, 0)], "MH12AB1234", (0, 0, 160, 20)),
        (["AB1234", "MH12", "AB1234"], [0.9] * 3, [(0, 0), (700, 0), (800, 0)], "MH12AB1234", (700, 0, 860, 20)),
        (["MH12", "AB1234"] * 2, [0.9, 0.6, 0.9, 0.9], [(0, 0), (120, 0), (800, 0), (920, 0)], "MH12AB1234", (800, 0, 980, 20)),
    ],
)
def test_plate_is_built_from_the_nearest_copy_of_a_repeated_text(texts, scores, corners, plate, box):
    """The far copy would stretch the plate's box over the truck, and a low score there would make the plate doubtful."""
    read = rapidocr_plates(texts, scores, _boxes(*corners))[0]
    assert (read, read.box) == (PlateRead(plate, 0), box)


def test_weight_marking_far_below_is_not_taken_for_the_second_row():
    texts = ["HR55", "T1234", "BLOW HORN", "MOB 98765 43210", "U/W 9500"]
    reads = rapidocr_plates(texts, [0.95] * 5, _boxes(*((100, 100 + 26 * i) for i in range(5))))
    assert reads[0] == PlateRead("HR55T1234", 0)


def test_plate_painted_twice_counts_with_its_better_score():
    assert rapidocr_plates(["MH14GN9239"] * 2, [0.6, 0.99], _boxes((500, 10), (100, 500))) == [PlateRead("MH14GN9239", 0)]


def test_same_text_twice_is_not_joined_into_a_plate():
    """'HR38' painted on both doors is not the plate HR38HR38."""
    assert rapidocr_plates(["HR38", "HR38"], [0.9, 0.9], _boxes((0, 0), (0, 25))) == []


def test_repeated_text_on_the_plates_line_does_not_spoil_it():
    assert rapidocr_plates(["MH12", "MH12", "AB1234"], [0.9] * 3, _boxes((0, 0), (300, 0), (500, 0))) == [PlateRead("MH12AB1234", 0)]


def test_reads_say_where_the_plate_is():
    texts, boxes = ["MH14", "GN9239"], _boxes((100, 50), (110, 72))
    assert rapidocr_plates(texts, [0.9, 0.9], boxes)[0].box == (100, 50, 170, 92)


def test_position_found_in_the_enlarged_contrast_retry_fits_the_original_image():
    nothing, enlarged = rapidocr_engine([], [], []), rapidocr_engine(["RJ09GA0165"], [0.95], [[20, 40, 160, 80]])
    with patch("app.services.ocr.recognizer.get_rapidocr_engine", side_effect=[nothing, enlarged]):
        reads = PlateRecognizer().recognize(Image.new("RGB", (100, 100)))  # enlarged to 200 x 200
    assert [r.box for r in reads] == [(10, 20, 80, 40)]
