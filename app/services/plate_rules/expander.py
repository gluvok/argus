"""Generate candidate string permutations using positional rules for Indian plates."""

import re

from app.services.plate_rules.char_maps import alnum_upper
from app.services.plate_rules.corrections import STATE_PREFIX_CORRECTIONS
from app.services.plate_rules.decals import strip_hsrp_prefix
from app.services.plate_rules.normalizers import (
    normalize_8_char,
    normalize_9_char,
    normalize_10_char,
    normalize_11_char,
)
from app.services.plate_rules.states import STATE_CODES

# A 10-char plate that lost its last digit (UP81DT259): repairing it can only invent a plate.
_TRUNCATED = re.compile(r"[A-Z]{2}\d{1,2}[A-Z]{2}\d{3}")
_NORM_BY_LEN = ((11, normalize_11_char), (10, normalize_10_char), (9, normalize_9_char), (8, normalize_8_char))


def _expand(cand: str, results: list[str]) -> None:
    st = STATE_PREFIX_CORRECTIONS.get(cand[:2], cand[:2])
    if _TRUNCATED.fullmatch(st + cand[2:]):
        return
    gen: list[str] = []
    for t_len, norm in _NORM_BY_LEN:
        if len(cand) == t_len:
            gen.extend(norm(cand, st))
            break
    for item in gen:
        if item not in results:
            results.append(item)


def normalize_candidate_strings(raw_str: str) -> list[str]:
    """Generate normalized plate candidate variants using positional character rules."""
    cleaned = alnum_upper(raw_str)
    if len(cleaned) < 5:
        return []
    cands = [cleaned]
    if stripped := strip_hsrp_prefix(cleaned):
        cands.append(stripped)
    if len(cleaned) in (10, 11) and cleaned[0].isalpha() and cleaned[1:3].isdigit() and cleaned[3].isalpha():
        cands.append(cleaned[1:])
    for pos in (1, 2):
        if pos + 2 < len(cleaned) and cleaned[pos : pos + 2] in STATE_CODES and cleaned[pos + 2].isdigit():
            cands.append(cleaned[pos:])
    for base in list(cands):
        if len(base) > 10 and base[:2] in STATE_CODES and base[2:4].isdigit() and base[-4:].isdigit() and len(base[4:-4]) > 2:
            for slen in (2, 1):
                cands.append(base[:4] + base[4:-4][-slen:] + base[-4:])
    for pfx, repl in STATE_PREFIX_CORRECTIONS.items():
        for base in list(cands):
            if base.startswith(pfx):
                cands.append(repl + base[len(pfx) :])
    res = list(cands)
    for cand in cands:
        _expand(cand, res)
    return res
