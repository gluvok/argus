"""Execute Fast-ALPR on full frames and vehicle crops with Indian plate validation."""

import statistics
from typing import Any

import cv2
import numpy as np

from app.core.constants import FAST_ALPR_MIN_CHAR_CONF
from app.core.exceptions import ANPRServiceError
from app.schemas import PlateResult
from app.services.image_processing import ImageInput, load_rgb
from app.services.ocr.fast_alpr.crosscheck import cross_check, needs_repair
from app.services.ocr.fast_alpr.engine import get_fast_alpr_engine
from app.services.ocr.fast_alpr.padding import compute_padded_crop
from app.services.plate_rules import (
    alnum_upper,
    is_valid_plate_format,
    resolve_plate_from_text,
)


def _text_conf(ocr_res: Any) -> float:
    """Mean confidence over the read's characters, not the pad slots."""
    conf = ocr_res.confidence
    if not isinstance(conf, list):
        return float(conf or 0.0)
    n = len(ocr_res.text)
    return statistics.mean(conf[:n]) if conf and n else 0.0


def _calc_conf(ocr_res: Any) -> float | None:
    """Mean confidence over the read's characters (not the pad slots); None when a short read has a weak character.

    A read shorter than 10 chars is dropped, letting a later tier try, when one of its characters or the first
    pad slot (a dropped character) is under FAST_ALPR_MIN_CHAR_CONF. For a read that is already a valid plate
    the two state letters are exempt, since they are checked against the state list anyway (18.jpg reads
    HR69F7084 with H at 0.36; 53.jpg reads DL1MR0230 with R at 0.41).
    """
    conf = ocr_res.confidence
    if not isinstance(conf, list):
        return float(conf or 0.0)
    n = len(ocr_res.text)
    if not conf or not n:
        return 0.0
    first = 2 if is_valid_plate_format(alnum_upper(ocr_res.text)) else 0
    if n < 10 and min(conf[first : n + 1]) < FAST_ALPR_MIN_CHAR_CONF:
        return None
    return _text_conf(ocr_res)


def run_fast_alpr(img_rgb: np.ndarray) -> list[str]:
    """Run Fast-ALPR on an RGB image/crop, sort by confidence, validate Indian plates."""
    candidates: list[tuple[float, str]] = []
    try:
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        alpr = get_fast_alpr_engine()
        for det in alpr.detector.predict(img_bgr) or []:
            crop = compute_padded_crop(img_bgr, det.bounding_box)
            ocr_res = alpr.ocr.predict(crop)
            if not (ocr_res and ocr_res.text):
                continue
            if needs_repair(ocr_res.text) and (agreed := cross_check(img_bgr, det.bounding_box, ocr_res.text)):
                candidates.append((_text_conf(ocr_res), agreed))
            elif (conf := _calc_conf(ocr_res)) is not None:
                candidates.append((conf, ocr_res.text))
    except Exception as exc:  # onnxruntime errors derive from Exception directly
        raise ANPRServiceError(f"Fast-ALPR engine failed: {exc}") from exc
    candidates.sort(key=lambda x: x[0], reverse=True)
    valid_plates: list[str] = []
    for _, raw_text in candidates:
        if (p := resolve_plate_from_text(raw_text)) and p not in valid_plates:
            valid_plates.append(p)
    return valid_plates


def run_fast_alpr_pipeline(image_input: ImageInput) -> list[PlateResult]:
    """Run Fast-ALPR directly on full input image (vehicle_box=None)."""
    img_rgb = np.array(load_rgb(image_input))
    return [PlateResult(plate=p, vehicle_box=None) for p in run_fast_alpr(img_rgb)]


def run_fast_alpr_on_vehicle(vehicle: Any) -> list[PlateResult]:
    """Run Fast-ALPR on a single vehicle crop, returning PlateResult with vehicle_box."""
    if getattr(vehicle, "crop", None) is None:
        return []
    return [PlateResult(plate=p, vehicle_box=vehicle.box) for p in run_fast_alpr(np.array(vehicle.crop))]
