"""Find the plate itself with the Fast-ALPR detector, to read it enlarged or return its text as it is."""

from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.core.exceptions import ANPRServiceError
from app.services.ocr.fast_alpr.engine import Detections, get_fast_alpr_engine
from app.services.ocr.fast_alpr.padding import padded_box
from app.services.plate_rules import alnum_upper, is_decal_word

_MIN_CROP_WIDTH = 320  # RapidOCR misses characters on smaller plates
_CROP_PADDING = 0.25
_MIN_TEXT_LENGTH = 5  # shorter than any plate


def find_plate_boxes(img: Image.Image, detections: Detections | None = None) -> list[Any]:
    """Return the boxes of the plates in the image, most certain first; reuse what an earlier tier detected."""
    try:
        found = (detections or {}).get(id(img))
        if found is None:
            found = get_fast_alpr_engine().detector.predict(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
    except Exception as exc:  # onnxruntime errors derive from Exception directly
        raise ANPRServiceError(f"Plate detection failed: {exc}") from exc
    return [d.bounding_box for d in sorted(found or [], key=lambda d: d.confidence, reverse=True)]


def crop_plate(img: Image.Image, box: Any) -> Image.Image:
    """Cut the plate out with a wide margin, enlarged if it is small."""
    x1, y1, x2, y2 = padded_box(*img.size, box, _CROP_PADDING, _CROP_PADDING)
    if x1 >= x2 or y1 >= y2:
        raise ANPRServiceError("Plate box lies outside the image")
    crop = img.crop((x1, y1, x2, y2))
    scale = max(1.0, _MIN_CROP_WIDTH / crop.width)
    return crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.BICUBIC)


def read_plate_text(img: Image.Image, box: Any) -> str:
    """Return the letters and digits in the plate box exactly as read; empty when that can't be a plate."""
    try:
        plate = np.asarray(img.crop(padded_box(*img.size, box)))
        ocr_res = get_fast_alpr_engine().ocr.predict(cv2.cvtColor(plate, cv2.COLOR_RGB2BGR))
    except Exception as exc:  # onnxruntime errors derive from Exception directly
        raise ANPRServiceError(f"Plate text reading failed: {exc}") from exc
    text = alnum_upper(ocr_res.text) if ocr_res and ocr_res.text else ""
    # Plates always mix letters and digits; slogans and phone numbers do not.
    mixed = any(c.isalpha() for c in text) and any(c.isdigit() for c in text)
    return text if len(text) >= _MIN_TEXT_LENGTH and mixed and not is_decal_word(text) else ""
