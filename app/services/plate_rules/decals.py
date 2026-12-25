"""Decal blacklists and HSRP national prefix definitions for filtering."""

NON_PLATE_WORDS: frozenset[str] = frozenset(
    {
        "GOOD", "GOODS", "LUCK", "CARRIER", "SPEED", "TATA", "ASHOK",
        "LEYLAND", "EICHER", "INDIAN", "NATIONAL", "PERMIT", "DIESEL",
        "STOP", "HORN", "PLEASE", "FAST", "SUPER", "INDIA", "IND",
        "ROAD", "LINES", "TRANSPORT", "MOTORS", "SUPREME", "CEMENT",
        "COACH", "AIR", "BRAKE", "ALL", "STATE", "40KM", "PUBLIC",
        "AUTO", "SAFETY", "FIRST", "FASTAG", "PASSING", "CAPACITY",
        "TARE", "GROSS", "OK", "WAIT", "SIDE", "JAI", "MATA", "SHREE",
        "CNG", "PETROL", "BHARATBENZ", "MAHINDRA", "VOLVO", "SCANIA",
        "POWER", "CABLE", "CABLES", "WIRE", "LOGISTICS", "ROADWAYS",
        "TEMP", "786",
    }
)

COMMERCIAL_DECAL_SUBSTRINGS: tuple[str, ...] = (
    "CARRIER", "LEYLAND", "TRANSPORT", "NATIONALPERMIT", "FASTAG", "DIESEL",
)

HSRP_PREFIXES: tuple[str, ...] = ("IND", "1ND", "IN0", "IIND", "IN", "ND")


def strip_hsrp_prefix(text: str) -> str | None:
    """Return text without its HSRP 'IND' badge prefix, or None when it has none (or nothing plate-length follows)."""
    for pfx in HSRP_PREFIXES:
        if text.startswith(pfx) and len(text) >= len(pfx) + 5:
            return text[len(pfx) :]
    return None
