"""OCR strategy implementations (Fast-ALPR, RapidOCR, and RapidOCR on the enlarged plate)."""

from app.services.ocr.strategies.common import scan_crops_with_engine
from app.services.ocr.strategies.fast_alpr import FastALPROCREngine
from app.services.ocr.strategies.plate_box import PlateBoxEngine
from app.services.ocr.strategies.rapidocr import RapidOCREngine

__all__ = [
    "FastALPROCREngine",
    "PlateBoxEngine",
    "RapidOCREngine",
    "scan_crops_with_engine",
]
