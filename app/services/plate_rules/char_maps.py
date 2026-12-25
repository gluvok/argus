"""Character substitution helpers and OCR confusion maps for plate normalization."""

import re

_NON_ALNUM = re.compile(r"[^A-Za-z0-9]")

CHAR_TO_DIGIT: dict[str, str] = {
    "O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "H": "1",
    "Z": "2", "A": "4", "S": "5", "E": "6", "G": "6", "T": "7", "B": "8",
}

# Plate series never use I or O, so those become the letters they are misread for.
SERIES_LETTERS: dict[str, str] = {
    "0": "D", "O": "D", "1": "J", "I": "J", "2": "Z", "3": "J",
    "4": "A", "5": "S", "6": "G", "7": "T", "8": "B",
}


def alnum_upper(text: str) -> str:
    """Drop everything but ASCII letters and digits, and uppercase the rest."""
    return _NON_ALNUM.sub("", text).upper()


def apply_char_map(text: str, mapping: dict[str, str]) -> str:
    """Substitute characters in a string based on a substitution mapping dictionary."""
    return "".join(mapping.get(c, c) for c in text)
