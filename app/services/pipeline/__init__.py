"""Cascaded ANPR pipeline."""

from app.services.detector import VehicleDetector
from app.services.pipeline.orchestrator import recognize_plate_image

__all__ = [
    "VehicleDetector",
    "recognize_plate_image",
]
