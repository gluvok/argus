"""RapidOCR strategy implementation with lazy contrast retry and error handling."""

from app.core.exceptions import ANPRServiceError
from app.core.logging import logger
from app.schemas import DetectedVehicle, PlateResult
from app.services.image_processing import ImageInput
from app.services.ocr.recognizer import PlateRecognizer
from app.services.ocr.strategies.common import (
    scan_crops_with_engine,
    validate_plate_results,
)

_OCR_ERRORS = (ANPRServiceError, ValueError, RuntimeError, OSError, KeyError, AttributeError)


class RapidOCREngine:
    """Strategy wrapping RapidOCR execution on vehicle crops and full frames."""

    name: str = "RapidOCR"

    def __init__(self, recognizer: PlateRecognizer | None = None) -> None:
        self.recognizer = recognizer

    def _rec(self) -> PlateRecognizer:
        return self.recognizer if self.recognizer is not None else PlateRecognizer()

    def scan_vehicle(self, vehicle: DetectedVehicle) -> list[PlateResult]:
        """Scan a single vehicle crop with RapidOCR."""
        if vehicle.crop is None:
            return []
        try:
            raw = self._rec().recognize(vehicle.crop)
            return validate_plate_results(raw, vehicle_box=vehicle.box)
        except _OCR_ERRORS as exc:
            logger.error(f"RapidOCR crop scan failed: {exc}")
            return []

    def scan_crops(self, vehicles: list[DetectedVehicle]) -> list[PlateResult]:
        """Scan multiple vehicle crops in proximity order."""
        return scan_crops_with_engine(self, vehicles)

    def scan_full_frame(self, image: ImageInput, filename: str = "image.jpg") -> list[PlateResult]:
        """Execute full-frame RapidOCR fallback."""
        logger.info(f"Running full-frame RapidOCR fallback on '{filename}'")
        try:
            raw = self._rec().recognize(image)
            return validate_plate_results(raw)
        except _OCR_ERRORS as exc:
            logger.error(f"Full-frame OCR failed on '{filename}': {exc}")
            return []
