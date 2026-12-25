"""Bounding box coordinate clamping."""

from collections.abc import Iterable

from app.services.detector.box import BoundingBox
from app.services.detector.constants import MIN_CROP_EDGE_PX


def clamp_box(box: Iterable[float], width: int, height: int) -> BoundingBox | None:
    """Clamp an (x1, y1, x2, y2) box to whole pixels of the image; None if what is left is too small to crop."""
    x1, y1, x2, y2 = (int(v) for v in box)
    x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
    y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
    if x2 - x1 < MIN_CROP_EDGE_PX or y2 - y1 < MIN_CROP_EDGE_PX:
        return None
    return BoundingBox(x1, y1, x2, y2)
