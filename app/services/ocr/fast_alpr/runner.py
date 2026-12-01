"""Execute Fast-ALPR on full frames and vehicle crops with Indian plate validation."""

import statistics
from typing import Any

import cv2
import numpy as np

from app.core.exceptions import ANPRServiceError
from app.schemas import PlateResult
from app.services.image_processing import ImageInput, load_rgb
from app.services.ocr.fast_alpr.engine import get_fast_alpr_engine
from app.services.ocr.fast_alpr.padding import compute_padded_crop
from app.services.plate_rules import resolve_plate_from_text


def _calc_conf(ocr_res: Any) -> float:
    if not ocr_res or not ocr_res.confidence:
        return 0.0
    if isinstance(ocr_res.confidence, list):
        return statistics.mean(ocr_res.confidence) if ocr_res.confidence else 0.0
    return float(ocr_res.confidence)


def run_fast_alpr(img_bgr: np.ndarray) -> list[str]:
    """Run Fast-ALPR on a BGR image/crop, sort by confidence, validate Indian plates."""
    candidates: list[tuple[float, str]] = []
    try:
        alpr = get_fast_alpr_engine()
        for det in alpr.detector.predict(img_bgr) or []:
            crop = compute_padded_crop(img_bgr, det.bounding_box)
            ocr_res = alpr.ocr.predict(crop)
            if ocr_res and ocr_res.text:
                candidates.append((_calc_conf(ocr_res), ocr_res.text))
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
    pil_img = load_rgb(image_input)
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return [PlateResult(plate=p, vehicle_box=None) for p in run_fast_alpr(img_bgr)]


def run_fast_alpr_on_vehicle(vehicle: Any) -> list[PlateResult]:
    """Run Fast-ALPR on a single vehicle crop, returning PlateResult with vehicle_box."""
    if getattr(vehicle, "crop", None) is None:
        return []
    crop_bgr = cv2.cvtColor(np.array(vehicle.crop), cv2.COLOR_RGB2BGR)
    return [PlateResult(plate=p, vehicle_box=vehicle.box) for p in run_fast_alpr(crop_bgr)]
