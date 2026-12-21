"""Dedicated coverage for PlateRecognizer OCR-token parsing and plate extraction logic."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.schemas import PlateCandidate
from app.services.image_processing import load_rgb
from app.services.ocr import OCRToken, PlateRecognizer
from app.services.ocr.rapidocr import run_rapidocr_inference, run_rapidocr_rec_only
from app.services.ocr.spatial import (
    build_spatial_pairs,
    collect_candidates,
    compute_token_bounds,
    get_box_centroid,
    get_box_geometry,
    is_same_horizontal_line,
    suppress_overlapping_candidates,
)
from tests.helpers import rapidocr_engine


@patch("app.services.ocr.recognizer.get_rapidocr_engine")
def test_single_token_exact_plate_match(mock_get_engine, sample_image_bytes):
    mock_get_engine.return_value = rapidocr_engine(
        txts=["RJ09GA0165"],
        scores=[0.95],
        boxes=[[0, 0, 100, 30]],
    )
    recognizer = PlateRecognizer()
    result = recognizer._extract_plates_from_image_array(load_rgb(sample_image_bytes))

    assert result[0]["plate"] == "RJ09GA0165"
    assert result[0]["state"] == "Rajasthan"


@patch("app.services.ocr.recognizer.get_rapidocr_engine")
def test_two_line_spatial_pairing(mock_get_engine, sample_image_bytes):
    # Plate split across two OCR lines, e.g. state+district on one line,
    # series+serial directly below it.
    mock_get_engine.return_value = rapidocr_engine(
        txts=["RJ09", "GA0165"],
        scores=[0.90, 0.92],
        boxes=[[0, 0, 40, 20], [0, 22, 60, 42]],
    )
    recognizer = PlateRecognizer()
    result = recognizer._extract_plates_from_image_array(load_rgb(sample_image_bytes))

    assert result[0]["plate"] == "RJ09GA0165"


@patch("app.services.ocr.recognizer.get_rapidocr_engine")
def test_decal_words_filtered_no_false_match(mock_get_engine, sample_image_bytes):
    mock_get_engine.return_value = rapidocr_engine(
        txts=["ASHOK LEYLAND", "TRANSPORT"],
        scores=[0.90, 0.90],
        boxes=[[0, 0, 100, 20], [0, 22, 100, 42]],
    )
    recognizer = PlateRecognizer()
    result = recognizer._extract_plates_from_image_array(load_rgb(sample_image_bytes))

    assert result == []


@patch("app.services.ocr.recognizer.get_rapidocr_engine")
def test_no_ocr_tokens_returns_empty(mock_get_engine, sample_image_bytes):
    mock_get_engine.return_value = rapidocr_engine(txts=[], scores=[], boxes=[])
    recognizer = PlateRecognizer()
    result = recognizer._extract_plates_from_image_array(load_rgb(sample_image_bytes))

    assert result == []


@patch("app.services.ocr.recognizer.get_rapidocr_engine")
def test_low_confidence_token_discarded(mock_get_engine, sample_image_bytes):
    mock_get_engine.return_value = rapidocr_engine(
        txts=["RJ09GA0165"],
        scores=[0.05],  # below the 0.20 score floor
        boxes=[[0, 0, 100, 30]],
    )
    recognizer = PlateRecognizer()
    result = recognizer._extract_plates_from_image_array(load_rgb(sample_image_bytes))

    assert result == []


def test_get_box_centroid_and_geometry():
    # 4-point polygon
    poly = [[10.0, 20.0], [50.0, 20.0], [50.0, 40.0], [10.0, 40.0]]
    cx, cy = get_box_centroid(poly)
    assert cx == 30.0
    assert cy == 30.0

    # 4-element box
    box4 = [10.0, 20.0, 50.0, 40.0]
    cx4, cy4 = get_box_centroid(box4)
    assert cx4 == 30.0
    assert cy4 == 30.0

    # Invalid box
    assert get_box_centroid(None) == (None, None)
    assert get_box_centroid(["a", "b", "c", "d"]) == (None, None)


def test_recognizer_parse_plate_info_delegation():
    recognizer = PlateRecognizer()
    assert recognizer.parse_plate_info("MH12AB1234") == {"plate": "MH12AB1234", "state": "Maharashtra"}


@patch("app.services.ocr.rapidocr.runner.get_rapidocr_engine")
def test_ocr_inference_engine_exception(mock_get_engine, sample_image_bytes):
    mock_get_engine.side_effect = RuntimeError("Engine init crashed")
    tokens = run_rapidocr_inference(load_rgb(sample_image_bytes))
    assert tokens == []


@patch("app.services.ocr.PlateRecognizer._extract_plates_from_image_array")
def test_recognize_two_pass_enhancement_success(mock_extract, sample_image_bytes):
    mock_extract.side_effect = [
        [],
        [{"plate": "RJ09GA0165", "state": "Rajasthan"}],
    ]
    recognizer = PlateRecognizer()
    result = recognizer.recognize(sample_image_bytes)
    assert result[0]["plate"] == "RJ09GA0165"
    assert mock_extract.call_count == 2


@patch("app.services.ocr.spatial.enhancer.enhance_contrast")
@patch("app.services.ocr.PlateRecognizer._extract_plates_from_image_array")
def test_recognize_two_pass_enhancement_error_handled(mock_extract, mock_enhance, sample_image_bytes):
    mock_extract.return_value = []
    mock_enhance.side_effect = RuntimeError("Contrast filter error")

    recognizer = PlateRecognizer()
    result = recognizer.recognize(sample_image_bytes)
    assert result == []


def test_ocr_geometry_and_clustering_edge_cases():
    # Invalid nested box geometry -> raises TypeError/ValueError internally and caught
    cx, cy, box = get_box_geometry(
        [["not_a_number", "bad"], [0, 0], [1, 1], [2, 2]]
    )
    assert cx is None and cy is None and box is None

    # is_same_horizontal_line when box is None but cy is available
    t1 = OCRToken(text="MH", score=0.9, cx=10.0, cy=20.0, box=None)
    t2 = OCRToken(text="12", score=0.9, cx=40.0, cy=22.0, box=None)
    assert is_same_horizontal_line(t1, t2) is True

    t3 = OCRToken(text="99", score=0.9, cx=40.0, cy=50.0, box=None)
    assert is_same_horizontal_line(t1, t3) is False

    t4 = OCRToken(text="00", score=0.9, cx=40.0, cy=None, box=None)
    assert is_same_horizontal_line(t1, t4) is False

    # build_spatial_pairs when cx/cy are None
    tok_a = OCRToken(text="MH12", score=0.9, cx=None, cy=None, box=None)
    tok_b = OCRToken(text="AB1234", score=0.9, cx=None, cy=None, box=None)
    pairs = build_spatial_pairs([tok_a, tok_b])
    assert len(pairs) == 2

    # compute_token_bounds with no valid boxes
    assert compute_token_bounds([tok_a, tok_b]) is None

    # collect_candidates when the parser rejects every candidate
    tok_valid = OCRToken(text="MH12AB1234", score=0.95, cx=10.0, cy=10.0, box=(0, 0, 10, 10))
    assert collect_candidates([tok_valid], [], [], "MH12AB1234", lambda _: None) == []


@patch("app.services.ocr.PlateRecognizer._extract_plates_from_image_array")
def test_recognize_returns_empty_when_both_passes_miss(mock_extract, sample_image_bytes):
    mock_extract.side_effect = [[], []]
    assert PlateRecognizer().recognize(sample_image_bytes) == []
    assert mock_extract.call_count == 2


@patch("app.services.ocr.recognizer.get_rapidocr_engine")
def test_extract_multiple_distinct_plates(mock_get_engine, sample_image_bytes):
    mock_get_engine.return_value = rapidocr_engine(
        txts=["RJ09GA0165", "DL01AB1234"],
        scores=[0.95, 0.92],
        boxes=[[0, 0, 100, 30], [200, 200, 300, 230]],
    )
    recognizer = PlateRecognizer()
    results = recognizer._extract_plates_from_image_array(load_rgb(sample_image_bytes))

    assert len(results) == 2
    plates = [r["plate"] for r in results]
    assert "RJ09GA0165" in plates
    assert "DL01AB1234" in plates


def test_suppress_overlapping_candidates():
    cand1 = PlateCandidate(
        y_pos=10.0,
        rank=0,
        info={"plate": "RJ09GA0165", "state": "Rajasthan"},
        confidence=0.95,
        box=(0, 0, 100, 30),
    )
    cand2 = PlateCandidate(
        y_pos=12.0,
        rank=1,
        info={"plate": "RJ09GA0168", "state": "Rajasthan"},
        confidence=0.80,
        box=(5, 2, 98, 28),
    )
    cand3 = PlateCandidate(
        y_pos=200.0,
        rank=0,
        info={"plate": "DL01AB1234", "state": "Delhi"},
        confidence=0.90,
        box=(200, 200, 300, 230),
    )
    cand4 = PlateCandidate(
        y_pos=400.0,
        rank=0,
        info={"plate": "RJ09GA0165", "state": "Rajasthan"},
        confidence=0.85,
        box=(400, 400, 500, 430),
    )

    selected = suppress_overlapping_candidates([cand1, cand2, cand3, cand4])
    assert len(selected) == 2
    assert [c.info["plate"] for c in selected] == ["RJ09GA0165", "DL01AB1234"]


def test_rec_only_cross_check_does_not_switch_off_detection_for_later_calls():
    """RapidOCR keeps per-call stage flags on the shared engine; full OCR must still detect after a rec-only call."""
    calls = []

    def engine(img, **flags):
        calls.append(flags)
        return SimpleNamespace(txts=("HR69", "F7084"), scores=(0.9, 0.9), boxes=None)

    run_rapidocr_rec_only(np.zeros((80, 100, 3), dtype=np.uint8), two_line=True, engine_getter=lambda: engine)
    run_rapidocr_inference(Image.new("RGB", (100, 80)), engine_getter=lambda: engine)
    assert [c["use_det"] for c in calls] == [False, False, True]  # two rows of a two-line crop, then full OCR
    assert all(c["use_rec"] for c in calls)


def test_rec_only_engine_failure_returns_empty_text():
    """rapidocr wraps OpenVINO failures in its own Exception subclass; the cross-check must not lose Fast-ALPR's tier."""

    class OpenVINOError(Exception):
        pass

    def engine(img, **flags):
        raise OpenVINOError("infer failed")

    assert run_rapidocr_rec_only(np.zeros((40, 200, 3), dtype=np.uint8), engine_getter=lambda: engine) == ""
    assert run_rapidocr_rec_only(np.zeros((1, 200, 3), dtype=np.uint8), True, engine_getter=lambda: engine) == ""
