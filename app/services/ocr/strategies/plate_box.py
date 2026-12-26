"""Last-resort strategy: RapidOCR on the detected plate alone, enlarged; or the plate's text as it is."""

from collections.abc import Collection
from dataclasses import replace
from typing import Any

from PIL import Image

from app.schemas import Box, DetectedVehicle, PlateResult
from app.services.ocr.fast_alpr import Detections
from app.services.ocr.fast_alpr.plate_box import (
    crop_plate,
    find_plate_boxes,
    read_plate_text,
)
from app.services.ocr.strategies.common import (
    PlateEngine,
    or_empty,
    owner_box,
)
from app.services.ocr.strategies.rapidocr import RapidOCREngine
from app.services.plate_rules import PlateRead


class PlateBoxEngine(PlateEngine):
    """Strategy wrapping RapidOCR on the enlarged plate; use one instance per request, it remembers the plates it found."""

    name = RapidOCREngine.name  # a second read by the same engine, not an independent opinion

    def __init__(self, detections: Detections | None = None) -> None:
        self._detections = detections
        self._vehicle_boxes: list[Box] = []
        self._found: list[tuple[Image.Image, Any, Box | None]] = []  # image, plate box, vehicle box

    def read(self, image: Image.Image, vehicle_box: Box | None = None) -> list[PlateRead]:
        """Read the most certain plate in one image, enlarged, and remember it; in a crop, only a plate of that vehicle."""
        for box in find_plate_boxes(image, self._detections):
            where = box.xyxy
            if vehicle_box is None or owner_box(where, vehicle_box, self._vehicle_boxes) == vehicle_box:
                self._found.append((image, box, vehicle_box))
                return [replace(r, box=where) for r in RapidOCREngine().read(crop_plate(image, box))]
        return []

    def scan_vehicle(self, vehicle: DetectedVehicle) -> list[PlateRead]:
        """Read the plate found in a vehicle crop."""
        return self.read(vehicle.crop, vehicle.box)

    def scan_crops(self, vehicles: list[DetectedVehicle], settled: Collection[Box] = ()) -> list[PlateResult]:
        """Scan multiple vehicle crops, largest vehicle first."""
        self._vehicle_boxes = [v.box for v in vehicles]
        return super().scan_crops(vehicles, settled)

    def _unmatched(self, img: Image.Image, box: Any, vehicle_box: Box | None) -> list[PlateResult]:
        text = read_plate_text(img, box)
        return [PlateResult(plate=text, vehicle_box=vehicle_box, matches_format=False)] if text else []

    def read_unmatched(self) -> list[PlateResult]:
        """Return the text of a plate that matches no known format, from the largest vehicle that showed one."""
        return next((r for found in self._found if (r := or_empty(self._unmatched, *found))), [])
