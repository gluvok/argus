"""Indian state/UT codes and official vehicle registration regex patterns."""

import re

STATE_CODES: dict[str, str] = {
    "AN": "Andaman and Nicobar Islands", "AP": "Andhra Pradesh", "AR": "Arunachal Pradesh",
    "AS": "Assam", "BR": "Bihar", "CG": "Chhattisgarh", "CH": "Chandigarh",
    "DD": "Daman and Diu", "DL": "Delhi", "DN": "Dadra and Nagar Haveli", "GA": "Goa",
    "GJ": "Gujarat", "HP": "Himachal Pradesh", "HR": "Haryana", "JH": "Jharkhand",
    "JK": "Jammu and Kashmir", "KA": "Karnataka", "KL": "Kerala", "LA": "Ladakh",
    "LD": "Lakshadweep", "MH": "Maharashtra", "ML": "Meghalaya", "MN": "Manipur",
    "MP": "Madhya Pradesh", "MZ": "Mizoram", "NL": "Nagaland", "OD": "Odisha",
    "OR": "Odisha", "PB": "Punjab", "PY": "Puducherry", "RJ": "Rajasthan",
    "SK": "Sikkim", "TN": "Tamil Nadu", "TR": "Tripura", "TS": "Telangana",
    "TG": "Telangana", "UK": "Uttarakhand", "UA": "Uttarakhand", "UP": "Uttar Pradesh",
    "WB": "West Bengal", "BP": "Police / Government Series",
}

# States that write districts 1-9 without a leading zero; anywhere else a lone digit is usually half of a two-digit code.
ONE_DIGIT_DISTRICT_STATES: frozenset[str] = frozenset({"DL", "GJ", "KL", "TN", "BP"})

STATE_PREFIX_PATTERN = "|".join(STATE_CODES)

INDIAN_PLATE_REGEX: re.Pattern[str] = re.compile(
    rf"(?:{STATE_PREFIX_PATTERN})"
    r"(?:(?:0[1-9]|[1-9]\d?)[A-HJ-NP-Z]{1,3}\d{2,4}"
    r"|(?:0[1-9]|[1-9]\d)\d{4})"  # vintage plates without a series
)

# Trade certificates (dealer / test-drive plates): SS DD TC NNNN, with an optional letter on either side of "TC" and up to
# two behind the number, e.g. MH14TCD204, DL14CTC0153, MH14TC206AN. Matched as read, never normalised.
TRADE_PLATE_REGEX: re.Pattern[str] = re.compile(
    rf"(?:{STATE_PREFIX_PATTERN})(?:0[1-9]|[1-9]\d)[A-Z]?TC[A-Z]?\d{{2,4}}[A-Z]{{0,2}}"
)

# One extra letter behind the state code, as in GJW-1-15-A-1138. Matched as read, never normalised.
EXTRA_LETTER_PLATE_REGEX: re.Pattern[str] = re.compile(rf"(?:{STATE_PREFIX_PATTERN})[A-Z]\d{{3}}[A-Z]\d{{4}}")


def is_valid_plate(text: str) -> bool:
    """Return True if clean text (uppercase, no separators) is a whole Indian plate; never searches inside longer text."""
    return any(rx.fullmatch(text) for rx in (INDIAN_PLATE_REGEX, TRADE_PLATE_REGEX, EXTRA_LETTER_PLATE_REGEX))
