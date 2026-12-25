"""Positional character substitution over every legal layout of a standard Indian plate."""

from app.services.plate_rules import char_maps as cm

# (district digits, series letters, number digits), most common first: that order breaks ties between equal reads.
_LAYOUTS: tuple[tuple[int, int, int], ...] = (
    *((d, s, n) for n in (4, 3, 2) for s in (2, 1, 3) for d in (2, 1)),
    (2, 0, 4),
)


def normalize_layouts(cand: str, state: str) -> list[str]:
    """Fit the text after the state code into each layout of the same length, fixing letter/digit confusions by position."""
    res: list[str] = []
    for d_len, s_len, n_len in _LAYOUTS:
        if 2 + d_len + s_len + n_len != len(cand):
            continue
        end = 2 + d_len + s_len
        district = cm.apply_char_map(cand[2 : 2 + d_len], cm.CHAR_TO_DIGIT)
        series = cm.apply_char_map(cand[2 + d_len : end], cm.SERIES_LETTERS)
        number = cm.apply_char_map(cand[end:], cm.CHAR_TO_DIGIT)
        res.append(state + district + series + number)
    return res
