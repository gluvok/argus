"""Generate candidate plate strings from raw OCR text."""

from app.services.plate_rules.char_maps import alnum_upper
from app.services.plate_rules.corrections import STATE_PREFIX_CORRECTIONS
from app.services.plate_rules.decals import cut_hsrp_badge
from app.services.plate_rules.normalizers import normalize_layouts
from app.services.plate_rules.states import STATE_CODES, TRADE_PLATE_REGEX


def plate_texts(raw_str: str) -> list[str]:
    """Return the text without separators and '(TEMP)' marking, first with every possible 'IND' badge cut off, then as it is.

    Where the badge ends is not always clear: 'INDL01...' is IN + DL01, 'INDMH12...' is IND + MH12.
    """
    cleaned = alnum_upper(raw_str).replace("TEMP", "")
    return [*cut_hsrp_badge(cleaned), cleaned]


def normalize_candidate_strings(raw_str: str) -> list[str]:
    """Return the text itself plus every variant that positional character rules can make of it."""
    bases: list[str] = []
    for text in plate_texts(raw_str):
        if len(text) > 10 and text[-5:].isdigit() and text[-1] == "1":
            bases.append(text[:-1])  # a full plate plus its border, read as a trailing 1
        bases.append(text)
        if text[1:3] in STATE_CODES and text[3:4].isdigit():
            bases.append(text[1:])  # one stray character in front of the plate
    res: list[str] = []
    for base in bases:
        res.append(base)
        state = STATE_PREFIX_CORRECTIONS.get(base[:2], base[:2])
        if TRADE_PLATE_REGEX.fullmatch(trade := state + base[2:]):
            return [trade]  # trade certificates have no fixed letter/digit positions to correct against
        res.extend(normalize_layouts(base, state))
    return list(dict.fromkeys(res))
