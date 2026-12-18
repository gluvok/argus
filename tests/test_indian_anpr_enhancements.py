"""Tests for Indian plate rules: TG, 11-char series, HSRP prefixes, phone/decal filters, and 2-line plates."""

from unittest.mock import patch

from app.schemas import OCRToken
from app.services.image_processing import load_rgb
from app.services.ocr import PlateRecognizer
from app.services.ocr.spatial import collect_candidates
from app.services.plate_rules import (
    is_decal_word,
    is_phone_number,
    normalize_candidate_strings,
    parse_plate_info,
)
from app.services.plate_rules.states import STATE_CODES
from tests.helpers import rapidocr_engine


def test_tg_telangana_state_code():
    assert STATE_CODES["TG"] == "Telangana"
    assert parse_plate_info("TG09AB1234") == {"plate": "TG09AB1234", "state": "Telangana"}


def test_11_character_plate_normalization():
    # DL 01 CAA 1234 (11 chars) with OCR errors: 'O' in district, '8' in number
    raw = "DLO1CAA1238"
    normalized = normalize_candidate_strings(raw)
    assert "DL01CAA1238" in normalized

    assert parse_plate_info("DL01CAA1234") == {"plate": "DL01CAA1234", "state": "Delhi"}
    assert parse_plate_info("MH02CRB1234") == {"plate": "MH02CRB1234", "state": "Maharashtra"}


def test_hsrp_ind_prefix_stripping():
    raw = "INDMH12AB1234"
    normalized = normalize_candidate_strings(raw)
    assert "MH12AB1234" in normalized

    assert parse_plate_info(raw) == {"plate": "MH12AB1234", "state": "Maharashtra"}


def test_phone_number_filtering():
    assert is_phone_number("9414378858") is True
    assert is_phone_number("9845214173") is True
    assert is_decal_word("9414378858") is True
    assert is_decal_word("FASTAG") is True
    assert is_decal_word("PASSING") is True
    assert is_decal_word("IND") is True


@patch("app.services.ocr.recognizer.get_rapidocr_engine")
def test_multi_token_2_line_plate_reconstruction(mock_get_engine, sample_image_bytes):
    """Plate split into 4 tokens across 2 lines (RJ 09 / GA 0165) must be reconstructed."""
    # Line 1: 'RJ' (box: x=10..30, y=10..25) and '09' (box: x=35..55, y=10..25)
    # Line 2: 'GA' (box: x=10..30, y=30..45) and '0165' (box: x=35..75, y=30..45)
    mock_get_engine.return_value = rapidocr_engine(
        txts=["RJ", "09", "GA", "0165"],
        scores=[0.95, 0.96, 0.98, 0.97],
        boxes=[
            [[10.0, 10.0], [30.0, 10.0], [30.0, 25.0], [10.0, 25.0]],
            [[35.0, 10.0], [55.0, 10.0], [55.0, 25.0], [35.0, 25.0]],
            [[10.0, 30.0], [30.0, 30.0], [30.0, 45.0], [10.0, 45.0]],
            [[35.0, 30.0], [75.0, 30.0], [75.0, 45.0], [35.0, 45.0]],
        ],
    )
    recognizer = PlateRecognizer()
    results = recognizer._extract_plates_from_image_array(load_rgb(sample_image_bytes))

    assert len(results) == 1
    assert results[0]["plate"] == "RJ09GA0165"
    assert results[0]["state"] == "Rajasthan"
    assert results[0]["confidence"] > 0.90
    assert results[0]["box"] == (10, 10, 75, 45)


def test_military_diplomatic_and_vintage_plates():
    # Military plate rejected for commercial weighment
    assert parse_plate_info("21D123456A") is None
    assert parse_plate_info("^21D123456A") is None

    # Diplomatic plates (CD, UN) rejected for commercial weighment
    assert parse_plate_info("77CD01") is None
    assert parse_plate_info("01UN12") is None

    # No-series plates are not a commercial format: dropped, as they mostly came from misreads
    assert parse_plate_info("DL011234") is None


def test_hsrp_misread_and_phone_contact_prefixes():
    # Phone number with prefixes
    assert is_phone_number("MOB9414378858") is True
    assert is_phone_number("PH9845214173") is True
    assert is_phone_number("CALL9845214173") is True
    assert is_phone_number("DL01AB1234") is False

    # HSRP misread prefixes stripped
    cands_1nd = normalize_candidate_strings("1NDMH12AB1234")
    assert "MH12AB1234" in cands_1nd

    cands_in0 = normalize_candidate_strings("IN0DL01A1234")
    assert "DL01A1234" in cands_in0

    # Military OCR arrow marker stripped
    cands_mil = normalize_candidate_strings("A21D123456A")
    assert "21D123456A" in cands_mil

    # MoRTH series letters I/O replacement
    cands_morth_11 = normalize_candidate_strings("DL01CIA1234")
    assert "DL01CJA1234" in cands_morth_11


def test_candidate_ranking_prioritizes_bumper():
    """Candidate sorting puts the lower bumper plate ahead of a rooftop decal."""
    # Two tokens with same rank & confidence: roof decal (y=100) vs bumper plate (y=800)
    tok_roof = OCRToken(text="RJ09GA0165", score=0.95, cx=50.0, cy=100.0, box=(40, 90, 60, 110))
    tok_bumper = OCRToken(text="MH12AB1234", score=0.95, cx=50.0, cy=800.0, box=(40, 790, 60, 810))

    candidates = collect_candidates([tok_roof, tok_bumper], [], [], "summary")
    assert len(candidates) >= 2
    candidates.sort(key=lambda c: (-c.rank, c.confidence, c.y_pos), reverse=True)
    # Bumper candidate (y=800) must be sorted ahead of roof candidate (y=100)
    assert candidates[0].info["plate"] == "MH12AB1234"


@patch("app.services.ocr.recognizer.get_rapidocr_engine")
def test_commercial_bus_raw_text_extracts_hr69d4793_over_antil(mock_get_engine, sample_image_bytes):
    """Real 2-line plate HR69 / D4793 must be selected over coerced body decals like ANTIL."""
    mock_get_engine.return_value = rapidocr_engine(
        txts=["POLYCORE WIRE & CABLES", "ANTIL", "mahindra", "auD", "HR69", "D4793", "SPEED"],
        scores=[0.90, 0.88, 0.85, 0.70, 0.95, 0.94, 0.92],
        boxes=[
            [[10.0, 20.0], [250.0, 20.0], [250.0, 45.0], [10.0, 45.0]],
            [[50.0, 80.0], [140.0, 80.0], [140.0, 105.0], [50.0, 105.0]],
            [[160.0, 80.0], [240.0, 80.0], [240.0, 105.0], [160.0, 105.0]],
            [[250.0, 80.0], [290.0, 80.0], [290.0, 105.0], [250.0, 105.0]],
            [[120.0, 150.0], [180.0, 150.0], [180.0, 175.0], [120.0, 175.0]],
            [[110.0, 180.0], [190.0, 180.0], [190.0, 205.0], [110.0, 205.0]],
            [[10.0, 230.0], [70.0, 230.0], [70.0, 255.0], [10.0, 255.0]],
        ],
    )
    recognizer = PlateRecognizer()
    results = recognizer._extract_plates_from_image_array(load_rgb(sample_image_bytes))

    assert len(results) >= 1
    assert results[0]["plate"] == "HR69D4793"
    assert results[0]["state"] == "Haryana"


def test_digit_confusion_e_to_six_mapping():
    """'E' in a district digit position is corrected to '6'."""
    assert "HR69D4793" in normalize_candidate_strings("HRE9D4793")
    assert parse_plate_info("HR69D4793") == {"plate": "HR69D4793", "state": "Haryana"}
