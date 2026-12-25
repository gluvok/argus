"""
Regression tests for plate validation.

These exist because the pipeline previously used INDIAN_PLATE_REGEX.search(),
which matches a plate-shaped SUBSTRING anywhere in an OCR line. Text lifted off
a truck at a weighbridge routinely contains such substrings, so the service
returned brand names and chassis numbers as licence plates with a confident
SUCCESS status.

The false positives below are not hypothetical. "GOODYEAR2024" was reported as
plate "ODYEAR2024"; the stock-photo watermark in eval_report.json was reported
as "BP2A4904" with state "Bharat / Police / Custom Series".

If a future change reintroduces .search() in is_valid_plate, these tests fail.
"""

import pytest

from app.services.plate_rules import PlateRead, best_plate_read, is_valid_plate
from app.services.plate_rules.states import INDIAN_PLATE_REGEX, STATE_CODES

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
    "GJ7UU1804",  # Single-digit district code
    "BP2A4904",  # BP series single-digit district
    "BP1A2453",  # BP series single-digit district
    "TN5ASS3555",  # Single-digit district code
]


@pytest.mark.parametrize("text", NON_PLATE_STRINGS)
def test_non_plate_text_is_rejected(text):
    assert not is_valid_plate(text), f"{text!r} was accepted as a plate. A plate-shaped substring is not a plate."


@pytest.mark.parametrize("plate", REAL_PLATES)
def test_real_plates_still_parse(plate):
    assert is_valid_plate(plate), f"{plate!r} is a valid plate and must still parse"


def test_bp_series_is_valid():
    """BP (Police / Government Series) is recognized with 1-digit district."""
    assert "BP" in STATE_CODES
    assert INDIAN_PLATE_REGEX.fullmatch("BP2A4904") is not None
    assert INDIAN_PLATE_REGEX.fullmatch("BP1A2453") is not None


def test_non_allowed_weighbridge_plates_rejected():
    """BH (Bharat series) plates are rejected for weighbridges; NON_PLATE_STRINGS covers military and diplomatic ones."""
    assert "BH" not in STATE_CODES
    assert INDIAN_PLATE_REGEX.fullmatch("22BH1234AA") is None


@pytest.mark.parametrize("text", ["HORNOKPLEASE", "", "XX", "---###$$$", None])
def test_text_without_a_plate_gives_none(text):
    assert best_plate_read(text) is None


def test_w8_to_wb_correction_survives():
    """A known OCR confusion (W8 -> WB) is corrected before validation."""
    assert best_plate_read("W812AB1234") == PlateRead("WB12AB1234", 2)
