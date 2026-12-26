"""Plate reads must not contain characters the OCR never saw (each case is raw engine text from a real photo)."""

from types import SimpleNamespace
from unittest.mock import patch

import cv2
import pytest

from app.schemas import DetectionResult, OCRToken, PlateResult
from app.services.ocr.fast_alpr.runner import scored_read
from app.services.ocr.spatial import build_spatial_pairs, clean_and_filter_tokens
from app.services.pipeline import recognize_plate_image
from app.services.plate_rules import MAX_DOUBT, PlateRead, best_plate_read
from tests.helpers import TRUCK, rapidocr_plates, run_cascade

LINE_1, LINE_2 = [0, 0, 120, 30], [0, 34, 120, 64]


@pytest.mark.parametrize(
    "plate",
    [
        "RJ27TC0530", "MH14TCD204", "TN19TC91", "MH14TC206AN", "MH20TC189B", "MH14TCF300",
        "MH14TC947", "GJ17TC214", "DL14CTC0153",
    ],
)
def test_trade_certificate_plate_is_never_rewritten(plate):
    """TC numbers have their own layout: no letter/digit substitution may touch them."""
    read = best_plate_read(plate)
    assert read in (PlateRead(plate, 0), PlateRead(plate, 1))


@pytest.mark.parametrize("plate", ["KL54H369", "KL53E964", "KL7BZ99", "KL01CC50", "MH02AJ344", "MH20BQ20"])
def test_two_and_three_digit_numbers_are_valid(plate):
    assert best_plate_read(plate) == PlateRead(plate, 1)  # valid, but checked against the other engine


@pytest.mark.parametrize(
    ("raw", "plate"),
    [
        ("DLILAT5251", "DL1LAT5251"),  # was DL11AT5251: only the 2-digit district layout was tried
        ("RJ436A2012", "RJ43GA2012"),
        ("HR69F7084", "HR69F7084"),
        ("MH47Y1124", "MH47Y1124"),
        ("UR81ET6626", "UP81ET6626"),
        ("UP14ETG320", "UP14ET6320"),
        ("UP14E76320", "UP14ET6320"),  # not UP14E7632: a full-length read beats dropping a digit
        ("UP11CF78621", "UP11CF7862"),  # plate border read as a trailing 1
        ("DL10CA81234", "DL10CAB1234"),  # only a 1 can be a border: this is a misread B, not a fifth digit
        ("INMH12AB1234", "MH12AB1234"),  # half-read HSRP "IND" badge
        ("NDMH12AB1234", "MH12AB1234"),
        ("INDDL01AB1234", "DL01AB1234"),
        ("INDL01AB1234", "DL01AB1234"),  # badge and plate share the D: it used to go with the badge
        ("NDL3CAB1234", "DL3CAB1234"),
        ("NDN09AB1234", "DN09AB1234"),
        ("INDD101AB1234", "DL01AB1234"),  # D1 is a misread DL, not DD
        ("INDLA02AB1234", "LA02AB1234"),
        ("IN0D02AB1234", "OD02AB1234"),  # the badge read as IN, then a 0 for the O: not DD02
        ("IN0L01AB1234", "DL01AB1234"),
        ("INDLMH12AB1234", "MH12AB1234"),  # the L is a stray mark, not half of DL
    ],
)
def test_fewest_changes_wins(raw, plate):
    read = best_plate_read(raw)
    assert read is not None and read.plate == plate
    assert read.doubt <= MAX_DOUBT


def test_truncated_read_is_doubtful_not_repaired():
    """'UP15JT614' lost its last digit; it used to come back as the 'valid' plate UP15J7614."""
    assert best_plate_read("UP15JT614") == PlateRead("UP15JT614", 1)


def test_token_is_not_paired_with_its_own_pieces():
    tokens = clean_and_filter_tokens([OCRToken("KL 06 H 5834", 0.99, 60.0, 15.0, (0, 0, 120, 30))])
    assert build_spatial_pairs(tokens) == []


@pytest.mark.parametrize(
    ("texts", "boxes", "plate"),
    [
        (["KL 06 H 5834"], [LINE_1], "KL06H5834"),  # was KL06HSB3406
        (["MH 47 Y 1124"], [LINE_1], "MH47Y1124"),  # was MH47YJJ2447
        (["TN 19 (TC).91"], [LINE_1], "TN19TC91"),  # was TN19TC9119
        (["MH-14-TCD-204"], [LINE_1], "MH14TCD204"),  # was MH14TC0204
        (["KL 7 BZ 99"], [LINE_1], "KL7BZ99"),  # was KL7BZ9999
        (["UP 38", "BT1115"], [LINE_1, LINE_2], "UP38BT1115"),  # was UP8T1115
        (["MK.20.TC.0530"], [LINE_1], "MH20TC0530"),  # MK is no state: M/H look alike
        (["MH14", "9239", "GN"], [[0, 0, 40, 18], [60, 4, 120, 36], [5, 22, 35, 40]], "MH14GN9239"),  # was MH149239
        (["HR99 EX (TEMP)", "6037"], [LINE_1, LINE_2], "HR99EX6037"),  # was HR99MP6037
        (["UP.14", "E7.6320"], [LINE_1, LINE_2], "UP14ET6320"),
        (["DLILA", "T-5251"], [LINE_1, LINE_2], "DL1LAT5251"),  # was DL11AT5251
    ],
)
def test_rapidocr_text_is_returned_without_extra_characters(texts, boxes, plate):
    results = rapidocr_plates(txts=texts, scores=[0.99] * len(texts), boxes=boxes)
    assert [r.plate for r in results] == [plate]


def test_second_misread_of_the_same_plate_is_dropped():
    """tests/images/19.jpg: the number is painted twice and the second copy was read as HR6S / F.7084."""
    results = rapidocr_plates(
        txts=["HR69F7084", "HR6S", "F.7084"],
        scores=[1.0, 0.87, 0.83],
        boxes=[[0, 0, 120, 30], [0, 300, 60, 320], [0, 322, 60, 342]],
    )
    assert [r.plate for r in results] == ["HR69F7084"]


def test_plate_with_an_extra_letter_after_the_state_is_returned_as_read():
    """Seen on a car as GJW-1-15-A-1138."""
    assert best_plate_read("GJW-1-15-A-1138") == PlateRead("GJW115A1138", 1)
    assert best_plate_read("GJW115A118") is None  # one digit short: never repaired


def test_weak_rapidocr_text_is_doubtful():
    """tests/images/37.jpg: 4286 was read as 4886 with a score of 0.76; the contrast retry reads it correctly."""
    results = rapidocr_plates(txts=["HR-63G", "4886"], scores=[0.98, 0.76], boxes=[LINE_1, LINE_2])
    assert results == [PlateRead("HR63G4886", 1)]


def test_two_line_plate_is_joined_in_a_close_up():
    """A motorcycle plate filling the photo: tall, slightly tilted lines whose centres are further apart than on a normal photo."""
    results = rapidocr_plates(
        txts=["KL38F", "5008"], scores=[1.0, 1.0], boxes=[[513, 305, 1351, 483], [472, 403, 1345, 698]]
    )
    assert [r.plate for r in results] == ["KL38F5008"]


@pytest.mark.parametrize(("text", "doubt"), [("KA51NJ8156", 1), ("KA51MJ8156", 0), ("TN42R2697", 0)])
def test_fast_alpr_n_in_the_series_is_checked_with_rapidocr(text, doubt):
    scored = scored_read(SimpleNamespace(text=text, confidence=[0.99] * len(text)))
    assert scored == (PlateRead(text, doubt), 0.99)


def test_repaired_read_is_kept_when_the_engine_was_also_unsure():
    """'UP14ETG320' with a weak character: the right plate used to be dropped and its raw text returned instead."""
    assert scored_read(SimpleNamespace(text="UP14ETG320", confidence=[0.63] * 10)) == (PlateRead("UP14ET6320", MAX_DOUBT), 0.63)
    assert scored_read(SimpleNamespace(text="UPT6E", confidence=[0.99] * 5)) is None


def test_word_near_a_trade_plate_is_not_its_suffix():
    results = rapidocr_plates(txts=["MH14TC947", "OM"], scores=[0.95, 0.99], boxes=[LINE_1, LINE_2])
    assert [r.plate for r in results] == ["MH14TC947"]


def test_two_vehicles_in_one_image_are_both_returned():
    results = rapidocr_plates(
        txts=["MH12AB1234", "MH12AB1235", "KL54H369"], scores=[0.99, 0.98, 0.97],
        boxes=[LINE_1, [600, 0, 720, 30], [0, 300, 120, 330]],
    )
    assert [r.plate for r in results] == ["MH12AB1234", "MH12AB1235", "KL54H369"]


@pytest.mark.parametrize("error", [cv2.error("bad image"), ImportError("rapidocr"), Exception("OpenVINOError derives from it")])
def test_rapidocr_crash_does_not_lose_the_fast_alpr_read(sample_image_bytes, error):
    """RapidOCR now also runs to check a doubtful read, so its failure must not turn that read into a 500."""
    with (
        patch("app.services.pipeline.VehicleDetector.detect", return_value=DetectionResult(human_count=2)),
        patch("app.services.ocr.strategies.FastALPROCREngine.scan_full_frame", return_value=[PlateResult(plate="KL54H369", doubt=1)]),
        patch("app.services.ocr.strategies.rapidocr.PlateRecognizer.recognize", side_effect=error),
    ):
        resp = recognize_plate_image(sample_image_bytes)
    assert ([r.plate for r in resp.results], resp.human_count) == (["KL54H369"], 2)


@pytest.mark.parametrize(
    ("tiers", "plate", "used"),
    [
        ({1: {TRUCK: [("UP15JT6148", 0)]}}, "UP15JT6148", [1]),
        ({1: {TRUCK: [("UP15JT614", 1)]}, 3: {TRUCK: [("UP15JT6148", 0)]}}, "UP15JT6148", [1, 2, 3]),  # clean replaces doubtful
        ({1: {TRUCK: [("MH02AJ34", 1)]}, 3: {TRUCK: [("MH02AJ344", 1)]}}, "MH02AJ344", [1, 2, 3, 4, 5, 6]),  # longer wins
        ({1: {TRUCK: [("KL01AU585", 1)]}}, "KL01AU585", [1, 2, 3, 4, 5, 6]),  # nothing better: keep the doubtful read
    ],
)
def test_cascade_stops_only_at_a_clean_read(sample_image_bytes, tiers, plate, used):
    response, scanned = run_cascade(tiers, sample_image_bytes, vehicles=(TRUCK,))
    ran = [tier for tier, _ in scanned]
    assert ([r.plate for r in response.results], ran) == ([plate], used)


def test_doubt_is_not_part_of_the_api(client):
    assert "doubt" not in PlateResult(plate="KL01AU585", doubt=1).model_dump()
    assert "doubt" not in client.get("/openapi.json").json()["components"]["schemas"]["PlateResult"]["properties"]
