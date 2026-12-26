"""Geometry parsing for OCR bounding boxes."""

from typing import Any

import numpy as np

from app.schemas import Box


def get_box_geometry(box: Any) -> tuple[float, float, Box]:
    """Return the centre and the enclosing (x1, y1, x2, y2) of a RapidOCR polygon or of two corners."""
    points = np.asarray(box, dtype=float).reshape(-1, 2)
    (cx, cy), (x1, y1), (x2, y2) = points.mean(axis=0), points.min(axis=0), points.max(axis=0)
    return float(cx), float(cy), (int(x1), int(y1), int(x2), int(y2))
