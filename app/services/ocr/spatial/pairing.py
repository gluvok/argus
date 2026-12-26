"""Pair neighbouring texts that may be the two rows of one plate."""

import math

from app.schemas import OCRToken

# Further apart, a plate's first row would pair with a weight or model marking. Repeated wording counts once.
_MAX_TEXTS_AHEAD = 5


def build_spatial_pairs(clean_tokens: list[OCRToken]) -> list[tuple[float, list[OCRToken]]]:
    """Pair tokens (sorted top to bottom) that lie close together: the pair's mean y and its tokens in reading order."""
    pairs: list[tuple[float, list[OCRToken]]] = []
    for i, a in enumerate(clean_tokens):
        known, between = {t.text for t in clean_tokens[: i + 1]}, set()
        for b in clean_tokens[i + 1 :]:
            between |= {b.text} - known
            if len(between) > _MAX_TEXTS_AHEAD:
                break
            if a.box == b.box:
                continue  # two views of one OCR text: joining them would repeat characters
            dist = math.hypot(a.cx - b.cx, a.cy - b.cy)
            height = max(t.box[3] - t.box[1] for t in (a, b))
            if dist > max(150.0, height) or abs(a.cx - b.cx) > max(90.0, height):
                continue
            y_mean = (a.cy + b.cy) / 2.0
            pairs.append((y_mean, [a, b]))
            if b.cy - a.cy < 10.0:
                pairs.append((y_mean, [b, a]))
    return pairs
