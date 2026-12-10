"""Validate candidate plate strings against Indian regex and resolve State/UT."""

from typing import Any

from app.services.plate_rules.char_maps import alnum_upper
from app.services.plate_rules.corrections import STATE_PREFIX_CORRECTIONS
from app.services.plate_rules.decals import strip_hsrp_prefix
from app.services.plate_rules.states import INDIAN_PLATE_REGEX, STATE_CODES


def is_valid_state_prefix(candidate: str) -> bool:
    """Return True if candidate starts with an official Indian State/UT code."""
    return len(candidate) >= 2 and candidate[:2].upper() in STATE_CODES


def is_valid_plate_format(candidate: str) -> bool:
    """Return True if candidate matches standard Indian State Series syntax."""
    return bool(INDIAN_PLATE_REGEX.fullmatch(candidate))


def parse_plate_info(raw_plate: str | None) -> dict[str, Any] | None:
    """Validate candidate plate string against Indian plate regex and resolve State/UT."""
    if not raw_plate:
        return None
    cleaned = alnum_upper(str(raw_plate))
    if not cleaned:
        return None
    cleaned = strip_hsrp_prefix(cleaned) or cleaned

    prefix_2 = cleaned[:2]
    if prefix_2 in STATE_PREFIX_CORRECTIONS:
        fixed = STATE_PREFIX_CORRECTIONS[prefix_2] + cleaned[2:]
        if is_valid_state_prefix(fixed) and INDIAN_PLATE_REGEX.fullmatch(fixed):
            cleaned = fixed

    if not is_valid_state_prefix(cleaned):
        return None

    match = INDIAN_PLATE_REGEX.fullmatch(cleaned)
    if not match:
        return None

    code = match.group(1) or match.group(4)
    state_name = STATE_CODES.get(code.upper(), "Unknown State") if code else "Unknown State"
    return {"plate": cleaned, "state": state_name}
