"""Decal blacklists and HSRP national prefix definitions for filtering."""

# Dropped only as whole words: a plate could contain them (AIR, OK, CNG).
NON_PLATE_WORDS: frozenset[str] = frozenset(
    {
        "GOOD", "GOODS", "LUCK", "SPEED", "TATA", "ASHOK",
        "EICHER", "INDIAN", "NATIONAL", "PERMIT",
        "STOP", "HORN", "PLEASE", "FAST", "SUPER", "INDIA", "IND",
        "ROAD", "LINES", "MOTORS", "SUPREME", "CEMENT",
        "COACH", "AIR", "BRAKE", "ALL", "STATE", "40KM", "PUBLIC",
        "AUTO", "SAFETY", "FIRST", "PASSING", "CAPACITY",
        "TARE", "GROSS", "OK", "WAIT", "SIDE", "JAI", "MATA", "SHREE",
        "CNG", "PETROL", "BHARATBENZ", "MAHINDRA", "VOLVO", "SCANIA",
        "POWER", "CABLE", "CABLES", "WIRE", "LOGISTICS", "ROADWAYS",
        "TEMP", "786",
    }
)

# Dropped wherever they occur: no plate can contain them.
COMMERCIAL_DECAL_SUBSTRINGS: tuple[str, ...] = (
    "CARRIER", "LEYLAND", "TRANSPORT", "NATIONALPERMIT", "FASTAG", "DIESEL",
)

HSRP_PREFIXES: tuple[str, ...] = ("IND", "1ND", "IN0", "IIND", "IN", "ND")


def cut_hsrp_badge(text: str) -> list[str]:
    """Return what may follow the HSRP 'IND' badge, one text per way of reading the badge; empty without one."""
    return [text[len(pfx) :] for pfx in HSRP_PREFIXES if text.startswith(pfx)]
