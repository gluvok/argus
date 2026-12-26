"""RapidOCR strategy implementation with lazy contrast retry and error handling."""

from PIL import Image

from app.core.logging import logger
from app.services.ocr.recognizer import PlateRecognizer
from app.services.ocr.strategies.common import PlateEngine
from app.services.plate_rules import PlateRead


class RapidOCREngine(PlateEngine):
    """Strategy wrapping RapidOCR execution on vehicle crops and full frames."""

    name = "RapidOCR"

    def read(self, image: Image.Image) -> list[PlateRead]:
        """Read one image; an engine failure is logged and counts as no plate, so the remaining crops and tiers still run."""
        try:
            return PlateRecognizer().recognize(image)
        except Exception as exc:  # noqa: BLE001  OpenVINO errors derive from Exception directly
            logger.error(f"RapidOCR failed: {exc}")
            return []
