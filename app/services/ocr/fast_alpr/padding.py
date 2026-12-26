"""Margin expansion utility to prevent edge character truncation."""

from typing import Any

import numpy as np

from app.schemas import Box


def padded_box(w: int, h: int, bbox: Any, pad_x_pct: float = 0.15, pad_y_pct: float = 0.10) -> Box:
    """Expand a plate's box to capture edge characters, without leaving the image."""
    box_w = bbox.x2 - bbox.x1
    box_h = bbox.y2 - bbox.y1

    px = max(10, int(box_w * pad_x_pct))
    py = max(5, int(box_h * pad_y_pct))

    return max(0, bbox.x1 - px), max(0, bbox.y1 - py), min(w, bbox.x2 + px), min(h, bbox.y2 + py)


def compute_padded_crop(img: np.ndarray, bbox: Any, pad_x_pct: float = 0.15, pad_y_pct: float = 0.10) -> np.ndarray:
    """Cut the plate out with a margin."""
    x1, y1, x2, y2 = padded_box(img.shape[1], img.shape[0], bbox, pad_x_pct, pad_y_pct)
    return img[y1:y2, x1:x2]
