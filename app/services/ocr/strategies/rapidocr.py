"""RapidOCR strategy implementation with lazy contrast retry and error handling."""

from PIL import Image

from app.core.logging import logger
from app.schemas import DetectedVehicle, PlateResult
from app.services.ocr.recognizer import PlateRecognizer
from app.services.ocr.strategies.common import scan_crops_with_engine, to_results


class RapidOCREngine:
    """Strategy wrapping RapidOCR execution on vehicle crops and full frames."""

    name: str = "RapidOCR"

    def _read(self, image: Image.Image, vehicle_box: tuple[int, int, int, int] | None = None) -> list[PlateResult]:
        """Read one image; an engine failure is logged and counts as no plate, so the remaining crops and tiers still run."""
        try:
            return to_results(PlateRecognizer().recognize(image), vehicle_box)
        except Exception as exc:  # noqa: BLE001  OpenVINO errors derive from Exception directly
            logger.error(f"RapidOCR failed: {exc}")
            return []

    def scan_vehicle(self, vehicle: DetectedVehicle) -> list[PlateResult]:
        """Scan a single vehicle crop with RapidOCR."""
        return self._read(vehicle.crop, vehicle.box)

    def scan_crops(self, vehicles: list[DetectedVehicle]) -> list[PlateResult]:
        """Scan multiple vehicle crops, largest vehicle first."""
        return scan_crops_with_engine(self, vehicles)

    def scan_full_frame(self, image: Image.Image) -> list[PlateResult]:
        """Execute full-frame RapidOCR fallback."""
        return self._read(image)
