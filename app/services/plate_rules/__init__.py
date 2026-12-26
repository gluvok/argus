"""Indian vehicle registration number normalization, validation, and domain heuristics."""

from app.services.plate_rules.char_maps import alnum_upper
from app.services.plate_rules.distance import edit_distance, is_repeat, is_same_plate
from app.services.plate_rules.expander import normalize_candidate_strings
from app.services.plate_rules.filters import is_decal_word, is_phone_number
from app.services.plate_rules.resolver import (
    MAX_DOUBT,
    PlateRead,
    best_plate_read,
    plate_doubt,
)
from app.services.plate_rules.states import is_valid_plate

__all__ = [
    "MAX_DOUBT",
    "PlateRead",
    "alnum_upper",
    "best_plate_read",
    "edit_distance",
    "is_decal_word",
    "is_phone_number",
    "is_repeat",
    "is_same_plate",
    "is_valid_plate",
    "normalize_candidate_strings",
    "plate_doubt",
]
