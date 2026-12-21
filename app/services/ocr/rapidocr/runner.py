"""Execute RapidOCR inference and extract raw bounding tokens."""

import threading
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from app.core.constants import TWO_LINE_MAX_ASPECT
from app.core.logging import logger
from app.schemas import OCRToken
from app.services.ocr.rapidocr.engine import get_rapidocr_engine
from app.services.ocr.spatial.geometry import get_box_geometry

_rapid_lock = threading.Lock()
# RapidOCR stores per-call stage flags on the shared engine, so every call names all three (under _rapid_lock).
_FULL_OCR = {"use_det": True, "use_cls": True, "use_rec": True}
_REC_ONLY = {"use_det": False, "use_cls": False, "use_rec": True}


def run_rapidocr_inference(img_pil: Image.Image, engine_getter: Callable[[], Any] | None = None) -> list[OCRToken]:
    """Execute RapidOCR engine and return bounding tokens sorted vertically."""
    try:
        eng = (engine_getter or get_rapidocr_engine)()
        with _rapid_lock:
            res = eng(np.array(img_pil), **_FULL_OCR)
        txts = getattr(res, "txts", None) if res else None
        scores = getattr(res, "scores", None) if res else None
        if not txts or not scores:
            return []
        boxes = getattr(res, "boxes", None)
        tokens: list[OCRToken] = []
        for idx, (t, s) in enumerate(zip(txts, scores, strict=False)):
            raw_b = boxes[idx] if (boxes is not None and idx < len(boxes)) else None
            cx, cy, bbox = get_box_geometry(raw_b)
            tokens.append(OCRToken(text=str(t), score=float(s), cx=cx, cy=cy, box=bbox))
        tokens.sort(key=lambda x: x.cy if x.cy is not None else 9999.0)
        return tokens
    except (RuntimeError, ValueError, TypeError, IndexError, AttributeError, OSError) as e:
        logger.error(f"[ocr/rapidocr] OCR execution failed: {e}")
        return []


def run_rapidocr_rec_only(img_rgb: np.ndarray, engine_getter: Callable[[], Any] | None = None) -> str:
    """Recognise the text of an already-cropped plate (no detection); a two-line plate is read row by row.

    Returns "" on any engine error so a caller cross-checking another engine keeps its own read.
    """
    h, w = img_rgb.shape[:2]
    if not h or not w:
        return ""
    overlap = h // 10
    rows = [img_rgb] if w / h > TWO_LINE_MAX_ASPECT else [img_rgb[: h // 2 + overlap], img_rgb[h // 2 - overlap :]]
    try:
        eng = (engine_getter or get_rapidocr_engine)()
        texts = []
        for row in rows:
            with _rapid_lock:
                res = eng(np.ascontiguousarray(row), **_REC_ONLY)
            txts = getattr(res, "txts", None) or ()
            texts.append(str(txts[0]) if txts else "")
        return "".join(texts)
    except (RuntimeError, ValueError, TypeError, IndexError, AttributeError, OSError) as e:
        logger.error(f"[ocr/rapidocr] rec-only cross-check failed: {e}")
        return ""
