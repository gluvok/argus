"""Generate candidate plate strings from raw OCR text."""

from app.services.plate_rules.char_maps import alnum_upper
from app.services.plate_rules.corrections import STATE_PREFIX_CORRECTIONS
from app.services.plate_rules.decals import strip_hsrp_prefix
from app.services.plate_rules.normalizers import normalize_layouts
from app.services.plate_rules.states import STATE_CODES, TRADE_PLATE_REGEX


def clean_plate_text(raw_str: str) -> str:
    """Keep the plate characters only: no separators, 'IND' badge, or '(TEMP)' marking of temporary registrations."""
    cleaned = alnum_upper(raw_str).replace("TEMP", "")
    return strip_hsrp_prefix(cleaned) or cleaned


def normalize_candidate_strings(raw_str: str) -> list[str]:
    """Return the text itself plus every variant that positional character rules can make of it."""
    cleaned = clean_plate_text(raw_str)
    if len(cleaned) < 5:
        return []
    bases = [cleaned]
    if cleaned[1:3] in STATE_CODES and cleaned[3].isdigit():
        bases.append(cleaned[1:])  # one stray character in front of the plate
    if len(cleaned) > 10 and cleaned[-5:].isdigit() and cleaned[-1] == "1":
        bases.insert(0, cleaned[:-1])  # a full plate plus its border, read as a trailing 1
    res: list[str] = []
    for base in bases:
        res.append(base)
        state = STATE_PREFIX_CORRECTIONS.get(base[:2], base[:2])
        if TRADE_PLATE_REGEX.fullmatch(trade := state + base[2:]):
            return [trade]  # trade certificates have no fixed letter/digit positions to correct against
        res.extend(normalize_layouts(base, state))
    return list(dict.fromkeys(res))
