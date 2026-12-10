"""Length-specific positional character substitution normalizers for Indian plates."""

from app.services.plate_rules import char_maps as cm


def sanitize_series(ser: str) -> str:
    """Replace MoRTH-prohibited letters 'I'->'J' and 'O'->'D' in plate series."""
    return ser.replace("I", "J").replace("O", "D")


def _normalize_full(cand: str, st: str, series_len: int) -> list[str]:
    """Normalize SS DD <series> NNNN, plus variants for a misread leading '0' and prohibited series letters."""
    end = 4 + series_len
    d = cm.apply_char_map(cand[2:4], cm.CHAR_TO_DIGIT)
    s = cm.SERIES_CORRECTIONS.get(cand[4:end], cm.apply_char_map(cand[4:end], cm.DIGIT_TO_CHAR))
    n = cm.apply_char_map(cand[end : end + 4], cm.CHAR_TO_DIGIT)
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


def normalize_9_char(cand: str, st: str) -> list[str]:
    """Normalize 9-character plate permutations."""
    cfgs = [
        (cand[2:4], cm.CHAR_TO_DIGIT, cand[4:5], cm.DIGIT_TO_CHAR, cand[5:9], cm.CHAR_TO_DIGIT),
        (cand[2:3], cm.CHAR_TO_DIGIT, cand[3:5], cm.DIGIT_TO_CHAR, cand[5:9], cm.CHAR_TO_DIGIT),
        (cand[2:4], cm.CHAR_TO_DIGIT, cand[4:6], cm.DIGIT_TO_CHAR, cand[6:9], cm.CHAR_TO_DIGIT),
    ]
    res = [st + cm.apply_char_map(d, dm) + cm.apply_char_map(s, sm) + cm.apply_char_map(n, nm) for d, dm, s, sm, n, nm in cfgs]
    for v in list(res):
        if len(v) == 9 and ("I" in v[4:6] or "O" in v[4:6]):
            res.append(v[:4] + sanitize_series(v[4:6]) + v[6:])
    return res


def normalize_8_char(cand: str, st: str) -> list[str]:
    """Normalize older 8-character plate permutations."""
    cfgs = [
        (cand[2:3], cm.CHAR_TO_DIGIT, cand[3:4], cm.DIGIT_TO_CHAR, cand[4:8], cm.CHAR_TO_DIGIT),
        (cand[2:4], cm.CHAR_TO_DIGIT, cand[4:5], cm.DIGIT_TO_CHAR, cand[5:8], cm.CHAR_TO_DIGIT),
        (cand[2:3], cm.CHAR_TO_DIGIT, cand[3:5], cm.DIGIT_TO_CHAR, cand[5:8], cm.CHAR_TO_DIGIT),
    ]
    res = [st + cm.apply_char_map(d, dm) + cm.apply_char_map(s, sm) + cm.apply_char_map(n, nm) for d, dm, s, sm, n, nm in cfgs]
    res.append(st + cm.apply_char_map(cand[2:4], cm.CHAR_TO_DIGIT) + cm.apply_char_map(cand[4:8], cm.CHAR_TO_DIGIT))
    return res
