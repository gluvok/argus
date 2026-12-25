"""Execute RapidOCR inference and extract raw bounding tokens."""

import threading
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from app.schemas import OCRToken
from app.services.ocr.spatial.geometry import get_box_geometry

_rapid_lock = threading.Lock()


def run_rapidocr_inference(img_pil: Image.Image, engine: Callable[[np.ndarray], Any]) -> list[OCRToken]:
    """Execute RapidOCR engine and return bounding tokens sorted vertically."""
    with _rapid_lock:
        res = engine(np.array(img_pil))
    if not res.txts:
        return []
    tokens = [
        OCRToken(str(text), float(score), *get_box_geometry(box))
        for text, score, box in zip(res.txts, res.scores, res.boxes, strict=True)
    ]
    tokens.sort(key=lambda t: t.cy)
    return tokens
