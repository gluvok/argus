"""Execute Fast-ALPR on full frames and vehicle crops with Indian plate validation."""

import re
from dataclasses import replace
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.core.constants import FAST_ALPR_CLEAN_CONF
from app.core.exceptions import ANPRServiceError
from app.services.ocr.fast_alpr.engine import Detections, get_fast_alpr_engine
from app.services.ocr.fast_alpr.padding import compute_padded_crop
from app.services.plate_rules import (
    MAX_DOUBT,
    PlateRead,
    best_plate_read,
    is_repeat,
)

_MAYBE_M = re.compile(r"NL|[A-Z]{2}\d{1,2}[A-Z]*N")  # NL may be ML


def _weakest_char_conf(ocr_res: Any) -> float:
    """Return the lowest confidence among the characters read (the engine also scores the empty slots after them)."""
    if isinstance(ocr_res.confidence, list):
        return min(ocr_res.confidence[: len(ocr_res.text)], default=0.0)
    return float(ocr_res.confidence or 0.0)


def scored_read(ocr_res: Any) -> tuple[PlateRead, float] | None:
    """Turn one OCR result into a plate with its doubt and weakest character confidence; None if it changes too much of the text."""
    if not ocr_res or not (read := best_plate_read(ocr_res.text)) or read.doubt > MAX_DOUBT:
        return None
    conf = _weakest_char_conf(ocr_res)
    # This engine can be 99% sure of an N that is really an M, so an N in the series is never taken on trust.
    doubt = read.doubt + (conf < FAST_ALPR_CLEAN_CONF or bool(_MAYBE_M.match(read.plate)))
    return PlateRead(read.plate, min(doubt, MAX_DOUBT)), conf  # being unsure of a good repair is no reason to drop it


def _distinct_reads(scored: list[tuple[PlateRead, float]]) -> list[PlateRead]:
    """Sort reads best first; drop repeats."""
    kept: list[PlateRead] = []
    for read, _ in sorted(scored, key=lambda s: (s[0].doubt, -s[1])):
        if not any(is_repeat(read.plate, read.doubt, k.plate) for k in kept):
            kept.append(read)
    return kept


def run_fast_alpr(img: Image.Image | np.ndarray, detections: Detections | None = None) -> list[PlateRead]:
    """Run Fast-ALPR on an RGB image/crop and return the valid Indian plates, least doubtful first."""
    scored: list[tuple[PlateRead, float]] = []
    try:
        img_bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        alpr = get_fast_alpr_engine()
        found = alpr.detector.predict(img_bgr) or []
        if detections is not None:
            detections[id(img)] = found
        for det in found:
            box = det.bounding_box
            if scored_text := scored_read(alpr.ocr.predict(compute_padded_crop(img_bgr, box))):
                read, conf = scored_text
                scored.append((replace(read, box=box.xyxy), conf))
    except Exception as exc:  # onnxruntime errors derive from Exception directly
        raise ANPRServiceError(f"Fast-ALPR engine failed: {exc}") from exc
    return _distinct_reads(scored)
