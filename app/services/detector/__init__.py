"""Stage 1: YOLO26 Vehicle Detection and Cropper."""

from app.services.detector.detector import VehicleDetector  # isort: skip  (must precede ultralytics)
from ultralytics import YOLO

__all__ = ["YOLO", "VehicleDetector"]
