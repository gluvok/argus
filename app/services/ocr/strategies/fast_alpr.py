"""Fast-ALPR OCR strategy implementation."""

from PIL import Image

from app.services.ocr.fast_alpr import Detections, run_fast_alpr
from app.services.ocr.strategies.common import PlateEngine
from app.services.plate_rules import PlateRead


class FastALPROCREngine(PlateEngine):
    """Strategy wrapping Fast-ALPR execution on vehicle crops and full frames."""

    name = "Fast-ALPR"

    def __init__(self, detections: Detections | None = None) -> None:
        self._detections = detections

    def read(self, image: Image.Image) -> list[PlateRead]:
        """Read one image; the plates found in it are kept for the later tiers."""
        return run_fast_alpr(image, self._detections)
