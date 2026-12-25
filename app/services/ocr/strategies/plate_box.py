"""Last-resort strategy: RapidOCR on the detected plate alone, enlarged; or the plate's text as it is."""

from dataclasses import replace
from typing import Any

from PIL import Image

from app.schemas import DetectedVehicle, PlateResult
from app.services.ocr.fast_alpr import Detections
from app.services.ocr.fast_alpr.plate_box import (
    crop_plate,
    find_plate_box,
    read_plate_text,
)
from app.services.ocr.strategies.common import scan_crops_with_engine
from app.services.ocr.strategies.rapidocr import RapidOCREngine


class PlateBoxEngine:
    """Strategy wrapping RapidOCR on the enlarged plate; use one instance per request, it remembers the plates it found."""

    name: str = RapidOCREngine.name  # a second read by the same engine, not an independent opinion

    def __init__(self, detections: Detections | None = None) -> None:
        self._detections = detections
        self._found: list[tuple[Image.Image, Any, tuple[int, int, int, int] | None]] = []  # image, plate box, vehicle box

    def _plate(self, img: Image.Image, vehicle_box: tuple[int, int, int, int] | None) -> Image.Image | None:
        """Find, remember and enlarge the plate in one image."""
        if (box := find_plate_box(img, self._detections)) is None:
            return None
        self._found.append((img, box, vehicle_box))
        return crop_plate(img, box)

    def scan_vehicle(self, vehicle: DetectedVehicle) -> list[PlateResult]:
        """Read the plate found in a vehicle crop."""
        if (plate := self._plate(vehicle.crop, vehicle.box)) is None:
            return []
        return RapidOCREngine().scan_vehicle(replace(vehicle, crop=plate))

    def scan_crops(self, vehicles: list[DetectedVehicle]) -> list[PlateResult]:
        """Scan multiple vehicle crops, largest vehicle first."""
        return scan_crops_with_engine(self, vehicles)

    def scan_full_frame(self, image: Image.Image) -> list[PlateResult]:
        """Read the plate found in the full frame."""
        plate = self._plate(image, None)
        return [] if plate is None else RapidOCREngine().scan_full_frame(plate)

    def read_unmatched(self) -> list[PlateResult]:
        """Return the text of a plate that matches no known format, from the largest vehicle that showed one."""
        for img, box, vehicle_box in self._found:
            if text := read_plate_text(img, box):
                return [PlateResult(plate=text, vehicle_box=vehicle_box, matches_format=False)]
        return []
