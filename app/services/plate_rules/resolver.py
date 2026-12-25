"""Pick the plate that explains raw OCR text with the fewest invented characters."""

import re
from dataclasses import dataclass

from app.services.plate_rules.distance import edit_distance
from app.services.plate_rules.expander import (
    clean_plate_text,
    normalize_candidate_strings,
)
from app.services.plate_rules.filters import is_decal_word
from app.services.plate_rules.states import (
    EXTRA_LETTER_PLATE_REGEX,
    ONE_DIGIT_DISTRICT_STATES,
    TRADE_PLATE_REGEX,
    is_valid_plate,
)

# One changed character, or two unusual-layout penalties. Beyond this only 1 read in 9 was right on tests/images: report no
# plate rather than a mostly invented one.
MAX_DOUBT = 2

_FULL_NUMBER = re.compile(r"[A-Z]\d{4}$")
_LONG_SERIES = re.compile(r"\d[A-Z]{3}\d+$")
_ONE_DIGIT_DISTRICT = re.compile(r"[A-Z]{2}\d[A-Z]")


@dataclass(slots=True, frozen=True)
class PlateRead:
    """A valid plate and how far it is from what the OCR saw; 0 means read exactly, in a common layout."""

    plate: str
    doubt: int


def plate_doubt(raw_text: str, plate: str) -> int:
    """Score a plate against its OCR text: 2 per changed character, plus a penalty for layouts that usually mean a misread."""
    doubt = 2 * edit_distance(clean_plate_text(raw_text), plate)
    if not _FULL_NUMBER.search(plate):
        # A real 2-3 digit number, or a 4-digit one with its end cut off. After 3 series letters, a digit read as a letter.
        doubt += 3 if _LONG_SERIES.search(plate) and not TRADE_PLATE_REGEX.fullmatch(plate) else 1
    if _ONE_DIGIT_DISTRICT.match(plate) and plate[:2] not in ONE_DIGIT_DISTRICT_STATES:
        doubt += 1
    if EXTRA_LETTER_PLATE_REGEX.fullmatch(plate):
        doubt += 1
    return doubt


def best_plate_read(raw_text: str | None) -> PlateRead | None:
    """Filter decals, correct common OCR confusions, and return the valid plate closest to the text."""
    if not raw_text or is_decal_word(raw_text):
        return None
    plates = [cand for cand in normalize_candidate_strings(raw_text) if is_valid_plate(cand)]
    return min((PlateRead(p, plate_doubt(raw_text, p)) for p in plates), key=lambda r: r.doubt, default=None)
