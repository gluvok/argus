"""Re-read a Fast-ALPR plate crop with RapidOCR when Fast-ALPR's own read needs repairing to be a plate."""

from typing import Any

import cv2
import numpy as np

from app.core.constants import CROSS_CHECK_MAX_EDITS, TWO_LINE_MAX_ASPECT
from app.services.ocr.fast_alpr.padding import compute_padded_crop
from app.services.ocr.rapidocr import run_rapidocr_rec_only
from app.services.plate_rules import (
    alnum_upper,
    edit_distance,
    is_valid_plate_format,
    resolve_plate_from_text,
)

_MIN_READ_LEN = 7


def needs_repair(raw: str) -> bool:
    """True when a raw read is not already a valid plate as it stands."""
    return not is_valid_plate_format(alnum_upper(raw))


def cross_check(img_bgr: np.ndarray, bbox: Any, raw: str) -> str | None:
    """The plate RapidOCR reads verbatim on the same crop, when its read is within CROSS_CHECK_MAX_EDITS of Fast-ALPR's.

    17.jpg: Fast-ALPR reads 'HR6957084' (repaired to the wrong HR69S7084); RapidOCR reads HR69F7084, one edit away.
    Stray characters around the plate are fine (33.jpg 'DHR58D3586'), but a plate RapidOCR's read only becomes
    after its own repairs is not (45.jpg 'DLILAE1928' -> DL11AE1928): then neither engine read the plate.
    """
    fa = alnum_upper(raw)
    if len(fa) < _MIN_READ_LEN:
        return None
    crop = compute_padded_crop(img_bgr, bbox, pad_x_pct=0.05, pad_y_pct=0.05)
    # Judge two-line from the detector's box: the padded crop of a small single-line plate can look square.
    two_line = (bbox.x2 - bbox.x1) <= TWO_LINE_MAX_ASPECT * (bbox.y2 - bbox.y1)
    rec = alnum_upper(run_rapidocr_rec_only(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), two_line))
    plate = resolve_plate_from_text(rec) if rec else None
    if plate and plate in rec and edit_distance(fa, rec) <= CROSS_CHECK_MAX_EDITS:
        return plate
    return None
