"""Fast-ALPR OCR strategy implementation."""

from PIL import Image

from app.schemas import DetectedVehicle, PlateResult
from app.services.ocr.fast_alpr import Detections, run_fast_alpr
from app.services.ocr.strategies.common import scan_crops_with_engine, to_results


class FastALPROCREngine:
    """Strategy wrapping Fast-ALPR execution on vehicle crops and full frames."""

    name: str = "Fast-ALPR"

    def __init__(self, detections: Detections | None = None) -> None:
        self._detections = detections

    def scan_vehicle(self, vehicle: DetectedVehicle) -> list[PlateResult]:
        """Scan a single vehicle crop with Fast-ALPR."""
        return to_results(run_fast_alpr(vehicle.crop, self._detections), vehicle.box)

    def scan_crops(self, vehicles: list[DetectedVehicle]) -> list[PlateResult]:
        """Scan multiple vehicle crops, largest vehicle first."""
        return scan_crops_with_engine(self, vehicles)

    def scan_full_frame(self, image: Image.Image) -> list[PlateResult]:
        """Execute full-frame Fast-ALPR fallback."""
        return to_results(run_fast_alpr(image, self._detections))
