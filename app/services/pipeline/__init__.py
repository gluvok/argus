"""End-to-End 4-Tier Cascaded ANPR Pipeline Orchestrator."""

from app.services.detector import VehicleDetector
from app.services.ocr.strategies.common import validate_plate_results
from app.services.pipeline.helpers import _resolve_bytes
from app.services.pipeline.orchestrator import recognize_plate_image

__all__ = [
    "VehicleDetector",
    "_resolve_bytes",
    "recognize_plate_image",
    "validate_plate_results",
]
