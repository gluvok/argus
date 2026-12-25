"""Stage 2: License Plate Text Recognition (OCR) and Spatial Candidate Selection."""

from PIL import Image

from app.core.contracts import require
from app.services.image_processing import ImageInput, load_rgb
from app.services.ocr.extractor import extract_plates
from app.services.ocr.rapidocr import get_rapidocr_engine
from app.services.ocr.spatial import retry_contrast
from app.services.plate_rules import PlateRead


class PlateRecognizer:
    """RapidOCR (OpenVINO) with 2D spatial layout candidate pairing."""

    def _extract_plates_from_image_array(self, img: Image.Image) -> list[PlateRead]:
        return extract_plates(img, get_rapidocr_engine())

    def recognize(self, image_input: ImageInput) -> list[PlateRead]:
        """Read the plates in an image, trying again with more contrast unless the leading one is certain."""
        require(image_input is not None, "recognize() called with no image")
        img = load_rgb(image_input)
        reads = self._extract_plates_from_image_array(img)
        if reads and not reads[0].doubt:
            return reads
        enhanced = retry_contrast(self._extract_plates_from_image_array, img)
        return min((r for r in (reads, enhanced) if r), key=lambda r: r[0].doubt, default=[])
