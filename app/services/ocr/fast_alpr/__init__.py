"""Fast-ALPR engine and execution runner package."""

from app.services.ocr.fast_alpr.engine import Detections, get_fast_alpr_engine
from app.services.ocr.fast_alpr.padding import compute_padded_crop
from app.services.ocr.fast_alpr.runner import run_fast_alpr

__all__ = [
    "Detections",
    "compute_padded_crop",
    "get_fast_alpr_engine",
    "run_fast_alpr",
]
