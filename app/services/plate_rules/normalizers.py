"""Length-specific positional character substitution normalizers for Indian plates."""

from app.services.plate_rules import char_maps as cm


def sanitize_series(ser: str) -> str:
    """Replace MoRTH-prohibited letters 'I'->'J' and 'O'->'D' in plate series."""
    return ser.replace("I", "J").replace("O", "D")


def number_block(raw: str) -> str | None:
    """Map glyph confusions in the plate number to digits; None when two or more letters would need inventing."""
    if sum(c.isalpha() for c in raw) >= 2:
        return None
    return cm.apply_char_map(raw, cm.NUMBER_TO_DIGIT)


def _normalize_full(cand: str, st: str, series_len: int) -> list[str]:
    """Normalize SS DD <series> NNNN, plus variants for a misread leading '0' and prohibited series letters."""
    end = 4 + series_len
    d = cm.apply_char_map(cand[2:4], cm.CHAR_TO_DIGIT)
    s = cm.SERIES_CORRECTIONS.get(cand[4:end], cm.apply_char_map(cand[4:end], cm.DIGIT_TO_CHAR))
    n = number_block(cand[end : end + 4])
    if n is None:
        return []
    res = [st + d + s + n]
    if d.startswith("4"):
        res.append(st + "0" + d[1:] + s + n)
    if "I" in s or "O" in s:
        res.append(st + d + sanitize_series(s) + n)
    return res


def normalize_11_char(cand: str, st: str) -> list[str]:
    """Normalize 11-character plate with 3-letter series: SS DD AAA NNNN."""
    return _normalize_full(cand, st, 3)


def normalize_10_char(cand: str, st: str) -> list[str]:
    """Normalize standard 10-character plate: SS DD AA NNNN."""
    return _normalize_full(cand, st, 2)


def _variants(st: str, cfgs: list[tuple[str, str, str]]) -> list[str]:
    """Build SS + district + series + number for each (district, series, number) split, skipping invented numbers.

    These splits guess where the district ends, so its second character gets only real glyph confusions: a
    series letter shifted into it (KA1AB1234) must not become a digit (KA14B1234), while HRE9 -> HR69 still is.
    """
    res = []
    for d, s, n in cfgs:
        num = number_block(n)
        if num is not None:
            dist = cm.apply_char_map(d[:1], cm.CHAR_TO_DIGIT) + cm.apply_char_map(d[1:], cm.NUMBER_TO_DIGIT)
            res.append(st + dist + cm.apply_char_map(s, cm.DIGIT_TO_CHAR) + num)
    return res


def normalize_9_char(cand: str, st: str) -> list[str]:
    """Normalize 9-character plate permutations."""
    res = _variants(st, [(cand[2:4], cand[4:5], cand[5:9]), (cand[2:3], cand[3:5], cand[5:9]), (cand[2:4], cand[4:6], cand[6:9])])
    for v in list(res):
        if len(v) == 9 and ("I" in v[4:6] or "O" in v[4:6]):
            res.append(v[:4] + sanitize_series(v[4:6]) + v[6:])
    return res


def normalize_8_char(cand: str, st: str) -> list[str]:
    """Normalize older 8-character plate permutations."""
    return _variants(st, [(cand[2:3], cand[3:4], cand[4:8]), (cand[2:4], cand[4:5], cand[5:8]), (cand[2:3], cand[3:5], cand[5:8])])
