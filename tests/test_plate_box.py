"""The last resort: read only the detected plate, enlarged, and failing that return its text as it is."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from app.core.exceptions import ANPRServiceError
from app.schemas import PlateResult
from app.services.ocr.fast_alpr.plate_box import (
    crop_plate,
    find_plate_box,
    read_plate_text,
)
from app.services.ocr.strategies import PlateBoxEngine
from app.services.pipeline import recognize_plate_image
from tests.helpers import detection

ENGINE = "app.services.ocr.fast_alpr.plate_box.get_fast_alpr_engine"
BLANK = Image.new("RGB", (60, 50))


def _alpr(text, boxes=((10, 10, 50, 30, 0.9),)):
    """A Fast-ALPR stand-in that finds the given (x1, y1, x2, y2, confidence) boxes and reads the same text in each."""
    found = [
        SimpleNamespace(bounding_box=SimpleNamespace(x1=a, y1=b, x2=c, y2=d), confidence=conf) for a, b, c, d, conf in boxes
    ]
    return SimpleNamespace(
        detector=SimpleNamespace(predict=lambda _: found),
        ocr=SimpleNamespace(predict=lambda _: SimpleNamespace(text=text, confidence=[0.9])),
    )


def _recognize(image_bytes, vehicles=()):
    """Run the pipeline with no valid plate anywhere."""
    strategies = "app.services.ocr.strategies"
    with (
        patch(f"{strategies}.FastALPROCREngine.scan_crops", return_value=[]),
        patch(f"{strategies}.FastALPROCREngine.scan_full_frame", return_value=[]),
        patch(f"{strategies}.rapidocr.PlateRecognizer.recognize", return_value=[]),
        patch("app.services.pipeline.VehicleDetector.detect", return_value=detection(*vehicles, human_count=1)),
    ):
        return recognize_plate_image(image_bytes)


def test_plate_box_is_the_most_certain_one():
    with patch(ENGINE, return_value=_alpr("", ((0, 0, 30, 10, 0.3), (100, 60, 140, 80, 0.9)))):
        box = find_plate_box(BLANK)
    assert box is not None and box.x1 == 100


def test_plate_box_is_none_without_a_plate():
    with patch(ENGINE, return_value=_alpr("", ())):
        assert find_plate_box(BLANK) is None


def test_rapidocr_gets_the_enlarged_plate_in_its_true_colours():
    """An RGB array handed to RapidOCR is taken for BGR: red and blue were swapped."""
    img = Image.new("RGB", (200, 100), "black")
    img.paste((255, 0, 0), (100, 60, 140, 80))
    with (
        patch(ENGINE, return_value=_alpr("", ((100, 60, 140, 80, 0.9),))),
        patch("app.services.ocr.recognizer.PlateRecognizer._extract_plates_from_image_array", return_value=[]) as extract,
    ):
        PlateBoxEngine().scan_full_frame(img)
    seen = extract.call_args_list[0].args[0]
    assert seen.width == 320
    assert seen.getpixel((seen.width // 2, seen.height // 2)) == (255, 0, 0)


def test_plate_box_outside_the_image_is_an_engine_error():
    with pytest.raises(ANPRServiceError):
        crop_plate(BLANK, SimpleNamespace(x1=200, y1=200, x2=240, y2=220))


@pytest.mark.parametrize(
    ("text", "expected"),
    [("HP-SX_4000", "HPSX4000"), ("", ""), ("B78H", ""), ("9414378858", ""), ("919414378858", ""), ("HORNPLEASE", "")],
)
def test_read_plate_text_skips_what_cannot_be_a_plate(text, expected):
    with patch(ENGINE, return_value=_alpr(text)):
        assert read_plate_text(BLANK, SimpleNamespace(x1=10, y1=10, x2=50, y2=30)) == expected


def test_text_that_matches_no_format_is_returned_and_marked(sample_image_bytes):
    """A German plate, for example; it used to come back as 'no plate'."""
    with patch(ENGINE, return_value=_alpr("HPSX4000")):
        resp = _recognize(sample_image_bytes)
    assert [(r.plate, r.matches_format, r.vehicle_box) for r in resp.results] == [("HPSX4000", False, None)]


def test_unmatched_text_keeps_its_vehicle(sample_image_bytes):
    with patch(ENGINE, return_value=_alpr("0816ET02")):
        resp = _recognize(sample_image_bytes, [(0, 0, 50, 50)])
    assert [(r.plate, r.matches_format, r.vehicle_box) for r in resp.results] == [("0816ET02", False, (0, 0, 50, 50))]


def test_no_plate_on_the_image_is_still_an_empty_list(sample_image_bytes):
    """Other text in the frame (camera overlay, slogans) is not a plate."""
    with patch(ENGINE, return_value=_alpr("", ())):
        assert _recognize(sample_image_bytes).results == []


def test_engine_failure_leaves_an_empty_list(sample_image_bytes):
    with patch(ENGINE, side_effect=RuntimeError("onnx")):
        resp = _recognize(sample_image_bytes)
        assert (resp.results, resp.human_count) == ([], 1)
        with pytest.raises(ANPRServiceError):
            find_plate_box(BLANK)


def test_plate_box_tiers_reuse_what_the_first_two_tiers_detected(sample_image_bytes):
    """The detector takes hundreds of milliseconds on the Pi, so it looks at the crop and at the frame once each."""
    engine = _alpr("0816ET02")
    engine.detector.predict = MagicMock(side_effect=engine.detector.predict)
    with (
        patch(ENGINE, return_value=engine),
        patch("app.services.ocr.fast_alpr.runner.get_fast_alpr_engine", return_value=engine),
        patch("app.services.ocr.strategies.rapidocr.PlateRecognizer.recognize", return_value=[]),
        patch("app.services.pipeline.VehicleDetector.detect", return_value=detection((0, 0, 50, 50))),
    ):
        resp = recognize_plate_image(sample_image_bytes)
    assert [(r.plate, r.vehicle_box) for r in resp.results] == [("0816ET02", (0, 0, 50, 50))]
    assert engine.detector.predict.call_count == 2


def test_matched_plates_say_so_in_the_api():
    assert PlateResult(plate="KL38F5008").model_dump()["matches_format"] is True
