"""OCR strategy implementations (Fast-ALPR and RapidOCR)."""

from app.services.ocr.strategies.common import scan_crops_with_engine
from app.services.ocr.strategies.fast_alpr import FastALPROCREngine
from app.services.ocr.strategies.rapidocr import RapidOCREngine

__all__ = ["FastALPROCREngine", "RapidOCREngine", "scan_crops_with_engine"]
