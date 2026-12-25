"""2D token line clustering and bounding box computation."""

from app.schemas import OCRToken


def is_same_horizontal_line(t1: OCRToken, t2: OCRToken) -> bool:
    """Check if two tokens overlap vertically by at least 40% of the lower one's height."""
    overlap = max(0, min(t1.box[3], t2.box[3]) - max(t1.box[1], t2.box[1]))
    return overlap / min(max(1, t1.box[3] - t1.box[1]), max(1, t2.box[3] - t2.box[1])) >= 0.4


def cluster_horizontal_lines(tokens: list[OCRToken]) -> list[list[OCRToken]]:
    """Group tokens into text lines, top to bottom, each ordered left to right."""
    lines: list[list[OCRToken]] = []
    for tok in sorted(tokens, key=lambda t: t.cy):
        line = next((ln for ln in lines if is_same_horizontal_line(ln[0], tok)), None)
        if line is None:
            lines.append([tok])
        else:
            line.append(tok)
    for line in lines:
        line.sort(key=lambda t: t.cx)
    return lines


def compute_token_bounds(tokens: list[OCRToken]) -> tuple[int, int, int, int]:
    """Compute the enclosing (x1, y1, x2, y2) bounding box across a set of tokens."""
    x1s, y1s, x2s, y2s = zip(*(t.box for t in tokens), strict=True)
    return min(x1s), min(y1s), max(x2s), max(y2s)
