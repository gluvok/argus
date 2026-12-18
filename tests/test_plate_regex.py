"""
Regression tests for plate validation.

These exist because the pipeline previously used INDIAN_PLATE_REGEX.search(),
which matches a plate-shaped SUBSTRING anywhere in an OCR line. Text lifted off
a truck at a weighbridge routinely contains such substrings, so the service
returned brand names and chassis numbers as licence plates with a confident
SUCCESS status.

The false positives below are not hypothetical. "GOODYEAR2024" was reported as
plate "ODYEAR2024"; the stock-photo watermark in eval_report.json was reported
as "BP2A4904" (a Bhutan plate) with state "Bharat / Police / Custom Series".

If a future change reintroduces .search() anywhere in the validation path, these
tests fail.
"""

import pytest

from app.services.ocr import PlateRecognizer
from app.services.plate_rules.states import INDIAN_PLATE_REGEX, STATE_CODES


@pytest.fixture
def recognizer():
    return PlateRecognizer()


# Strings that plausibly appear on or near an Indian commercial vehicle.
# Every one of these was accepted as a licence plate before this fix.
NON_PLATE_STRINGS = [
    "GOODYEAR2024",  # tyre sidewall -> "ODYEAR2024"
    "ASHOKLEYLAND2820",  # cab badge     -> "LAND2820"
    "CHASSIS445566",  # stencilled ID -> "CHASSIS4455"
    "SRTRANSPORT2011",  # operator name -> "ANSPORT2011"
    "INSURANCEUPTO2026",  # sticker       -> "UPTO2026"
    "ALAMYDBP2A4904ALAMYIMAGEIDCRE1JFWWWALAMYCOM",  # raw unisolated watermark text
    "SPEED40KMLUCK",  # decal words
    "TATA2518DIESEL",  # model badge
    "OD00S5554",  # 00 is not valid district
    "MHABI1065",  # letter in district position
    "ARSS2557",  # letter in district position
    "22BH1234AA",  # Bharat series prohibited on commercial trucks
    "228H1234AA",  # Bharat series with its B misread as 8
    "XX99YY9999",  # unknown state code
    "^21D123456A",  # Military series not allowed for commercial weighment
    "77CD01",  # Diplomatic corps not allowed for commercial weighment
    "BP2A4904",  # Bhutan plate (the alamy watermark image), not an Indian state series
    "GJ7UU1804",  # 1-digit district outside Delhi: a truncated misread
    "HR5B0358",  # was the misread of HR58D3586 on tests/images/33.jpg
    "HR398733",  # no-series form: was a spurious extra plate on tests/images/25.jpg
]

# Strings that must still be accepted. Regressions here mean the fix was too strict.
REAL_PLATES = [
    "RJ09GA0165",
    "MH12AB1234",
    "RJ43GA2012",
    "NL02K7556",
    "OR02BU3389",
    "KA25B3155",
    "DL1CX2744",
    "DL1LAE1928",  # Delhi: 1-digit district, 3-letter series
    "DL11AE1928",  # Delhi: 2-digit district
    "MH02CRB1234",  # 3-letter series
    "TN05ASS3555",
]


@pytest.mark.parametrize("text", NON_PLATE_STRINGS)
def test_non_plate_text_is_rejected(recognizer, text):
    assert recognizer.parse_plate_info(text) is None, (
        f"{text!r} was accepted as a plate. A plate-shaped substring is not a plate."
    )


@pytest.mark.parametrize("plate", REAL_PLATES)
def test_real_plates_still_parse(recognizer, plate):
    info = recognizer.parse_plate_info(plate)
    assert info is not None, f"{plate!r} is a valid plate and must still parse"
    assert info["plate"] == plate
    assert info["state"] not in (None, "")


def test_non_allowed_weighbridge_plates_rejected(recognizer):
    """BH (Bharat series), police/Bhutan BP, Military, and Diplomatic plates are rejected for weighbridges."""
    assert "BH" not in STATE_CODES
    assert "BP" not in STATE_CODES
    assert INDIAN_PLATE_REGEX.fullmatch("22BH1234AA") is None
    assert recognizer.parse_plate_info("22BH1234AA") is None
    assert recognizer.parse_plate_info("^21D123456A") is None
    assert recognizer.parse_plate_info("77CD01") is None


def test_parse_returns_none_rather_than_unvalidated_text(recognizer):
    """
    parse_plate_info previously fell through to returning the raw OCR string as
    'plate' with a state guessed from its first two characters, so a function
    named 'parse_plate_info' had a path that validated nothing.
    """
    assert recognizer.parse_plate_info("HORNOKPLEASE") is None
    assert recognizer.parse_plate_info("") is None
    assert recognizer.parse_plate_info("XX") is None
    assert recognizer.parse_plate_info("---###$$$") is None


def test_w8_to_wb_correction_survives(recognizer):
    """A known OCR confusion (W8 -> WB) is corrected before validation."""
    info = recognizer.parse_plate_info("W812AB1234")
    assert info is not None
    assert info["plate"] == "WB12AB1234"
    assert info["state"] == "West Bengal"


def test_validation_path_uses_fullmatch_not_search():
    """
    Guard against the specific regression this whole file exists to prevent.
    """
    import inspect

    from app.services import ocr, plate_rules

    for module in (ocr, plate_rules):
        source = inspect.getsource(module)
        assert "INDIAN_PLATE_REGEX.search(" not in source, (
            f"{module.__name__} uses INDIAN_PLATE_REGEX.search(). Use .fullmatch() — "
            "substring matching is how brand names become licence plates."
        )
