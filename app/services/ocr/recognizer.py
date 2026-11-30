"""Stage 2: License Plate Text Recognition (OCR) and Spatial Candidate Selection."""

from typing import Any

from PIL import Image

from app.core.contracts import require
from app.schemas import OCRToken, PlateCandidate
from app.services.image_processing import ImageInput, load_rgb
from app.services.ocr.extractor import extract_plates
from app.services.ocr.rapidocr import get_rapidocr_engine
from app.services.ocr.spatial import collect_candidates, retry_contrast
from app.services.plate_rules import parse_plate_info as _parse_plate_info


class PlateRecognizer:
    """ANPR Engine using RapidOCR ONNX Runtime with 2D spatial layout candidate pairing."""

    @staticmethod
    def parse_plate_info(raw_plate: str | None) -> dict[str, Any] | None:
        return _parse_plate_info(raw_plate)

    def _collect_candidates(self, toks: list[OCRToken], l: list[list[OCRToken]], p: list[Any], s: str) -> list[PlateCandidate]:
        return collect_candidates(toks, l, p, s, self.parse_plate_info)

    def _extract_plates_from_image_array(self, img: Image.Image) -> list[dict[str, Any]]:
        return extract_plates(img, get_rapidocr_engine, self.parse_plate_info)

    def recognize(self, image_input: ImageInput) -> list[dict[str, Any]]:
        require(image_input is not None, "recognize() called with no image")
        img = load_rgb(image_input)
        res = self._extract_plates_from_image_array(img)
        if any(r.get("plate") for r in res):
            return res
        return retry_contrast(self, img) or res
