"""Indian vehicle registration number normalization, validation, and domain heuristics."""

from app.services.plate_rules.char_maps import alnum_upper
from app.services.plate_rules.expander import normalize_candidate_strings
from app.services.plate_rules.filters import is_decal_word, is_phone_number
from app.services.plate_rules.normalizers import (
    normalize_8_char as _normalize_8_char,
)
from app.services.plate_rules.normalizers import (
    normalize_9_char as _normalize_9_char,
)
from app.services.plate_rules.parser import (
    is_valid_plate_format,
    is_valid_state_prefix,
    parse_plate_info,
)
from app.services.plate_rules.resolver import is_non_decal, resolve_plate_from_text

__all__ = [
    "_normalize_8_char",
    "_normalize_9_char",
    "alnum_upper",
    "is_decal_word",
    "is_non_decal",
    "is_phone_number",
    "is_valid_plate_format",
    "is_valid_state_prefix",
    "normalize_candidate_strings",
    "parse_plate_info",
    "resolve_plate_from_text",
]
