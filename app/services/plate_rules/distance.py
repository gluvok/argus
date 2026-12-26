"""Edit distance between OCR text and plate strings."""

# Trucks carry their number several times; reads this close are one plate, not two vehicles.
_SAME_PLATE_EDITS = 2


def edit_distance(a: str, b: str) -> int:
    """Count the single-character inserts, deletes and substitutions that turn a into b."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        row = [i]
        for j, cb in enumerate(b, start=1):
            row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = row
    return prev[-1]


def is_same_plate(a: str, b: str) -> bool:
    """Return True if two reads are so close that one is a misread of the other."""
    return edit_distance(a, b) <= _SAME_PLATE_EDITS


def is_repeat(plate: str, doubt: int, kept: str) -> bool:
    """Return True if a read repeats a plate already kept; a clean near-copy may be a second truck."""
    return is_same_plate(plate, kept) if doubt else plate == kept
