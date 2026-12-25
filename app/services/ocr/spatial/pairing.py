"""Construct 2-line spatial candidate pairings sorted by Euclidean centroid distance."""

import math

from app.schemas import OCRToken


def build_spatial_pairs(clean_tokens: list[OCRToken]) -> list[tuple[float, list[OCRToken]]]:
    """Pair tokens that lie close together, nearest first: the pair's mean y and its tokens in reading order."""
    pairs: list[tuple[float, float, list[OCRToken]]] = []
    for i, a in enumerate(clean_tokens):
        for b in clean_tokens[i + 1 : i + 6]:
            if a.box == b.box:
                continue  # two views of one OCR text: joining them would repeat characters
            dist = math.hypot(a.cx - b.cx, a.cy - b.cy)
            height = max(t.box[3] - t.box[1] for t in (a, b))
            if dist > max(150.0, height) or abs(a.cx - b.cx) > max(90.0, height):
                continue
            y_mean = (a.cy + b.cy) / 2.0
            top, bottom = (a, b) if a.cy <= b.cy else (b, a)
            pairs.append((dist, y_mean, [top, bottom]))
            if abs(a.cy - b.cy) < 10.0:
                pairs.append((dist + 0.1, y_mean, [bottom, top]))
    pairs.sort(key=lambda p: p[0])
    return [(y_mean, tokens) for _, y_mean, tokens in pairs]
