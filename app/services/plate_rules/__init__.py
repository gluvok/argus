"""Indian vehicle registration number normalization, validation, and domain heuristics."""

from app.services.plate_rules.char_maps import alnum_upper
from app.services.plate_rules.expander import normalize_candidate_strings
from app.services.plate_rules.filters import is_decal_word, is_phone_number
from app.services.plate_rules.parser import (
    is_valid_plate_format,
    is_valid_state_prefix,
    parse_plate_info,
)
from app.services.plate_rules.resolver import is_non_decal, resolve_plate_from_text
from app.services.plate_rules.similarity import edit_distance, is_near_duplicate

__all__ = [
    "alnum_upper",
    "edit_distance",
    "is_decal_word",
    "is_near_duplicate",
    "is_non_decal",
    "is_phone_number",
    "is_valid_plate_format",
    "is_valid_state_prefix",
    "normalize_candidate_strings",
    "parse_plate_info",
    "resolve_plate_from_text",
]
