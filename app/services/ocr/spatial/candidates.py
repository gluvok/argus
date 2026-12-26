"""Candidate plate collection, pairing evaluation, and ranking."""

from itertools import pairwise

from app.core.constants import RAPIDOCR_CLEAN_CONF
from app.schemas import Box, OCRToken, PlateCandidate
from app.services.ocr.spatial.clustering import compute_token_bounds
from app.services.plate_rules import MAX_DOUBT, best_plate_read
from app.services.plate_rules.states import TRADE_PLATE_REGEX

# Using one word of a longer text ignores the rest of what was read there: as bad as changing a character.
_PIECE_DOUBT = 2


def _runs_without_repeats(toks: list[OCRToken]) -> list[list[OCRToken]]:
    """Return every run of neighbours that holds each text once: "HR38" painted twice is not the plate HR38HR38."""
    n = len({t.text for t in toks})
    runs = [toks[i : i + n] for i in range(len(toks) - n + 1)]
    return [run for run in runs if len({t.text for t in run}) == n]


def _size(box: Box) -> int:
    return box[2] - box[0] + box[3] - box[1]


def collect_candidates(
    clean_tokens: list[OCRToken],
    lines: list[list[OCRToken]],
    pairs: list[tuple[float, list[OCRToken]]],
) -> list[PlateCandidate]:
    """Evaluate single tokens, horizontal line merges, stacked lines, and spatial pairs."""
    best: dict[str, PlateCandidate] = {}

    def _eval(toks: list[OCRToken], y: float) -> None:
        if len(toks) > 1 and any(TRADE_PLATE_REGEX.fullmatch(t.text) for t in toks):
            return  # already complete: its optional suffix letters would swallow any short word nearby
        if not (read := best_plate_read("".join(t.text for t in toks))):
            return
        doubt = read.doubt + sum(_PIECE_DOUBT for t in toks if t.is_piece)
        if doubt > MAX_DOUBT:
            return
        doubt = min(MAX_DOUBT, doubt + (min(t.score for t in toks) < RAPIDOCR_CLEAN_CONF))
        conf = round(sum(t.score for t in toks) / len(toks), 4)
        box, known = compute_token_bounds(toks), best.get(read.plate)
        if known and (known.doubt, -known.confidence, _size(known.box)) <= (doubt, -conf, _size(box)):
            return
        best[read.plate] = PlateCandidate(read.plate, doubt, conf, y, box)

    for tok in clean_tokens:
        _eval([tok], tok.cy)
    for line in lines:
        for run in _runs_without_repeats(line):
            _eval(run, run[0].cy)
    for upper, lower in pairwise(lines):
        # Second order: state+district over series on the left, one tall number to the right of both ("MH14 / GN | 9239").
        for toks in (upper + lower, upper[:1] + lower + upper[1:]):
            for run in _runs_without_repeats(toks):
                _eval(run, upper[0].cy)
    for y, toks in pairs:
        for run in _runs_without_repeats(toks):
            _eval(run, y)
    return list(best.values())
