"""Shared crop scanning and result building for OCR strategies."""

from collections.abc import Callable, Collection
from typing import Any

from PIL import Image

from app.core.config import settings
from app.core.exceptions import ANPRServiceError
from app.core.logging import logger
from app.schemas import Box, DetectedVehicle, PlateResult
from app.services.detector.box import BoundingBox
from app.services.plate_rules import PlateRead


def or_empty[T](scan: Callable[..., list[T]], *args: Any) -> list[T]:
    """Run a scan; if Fast-ALPR fails in it, log that and go on, so that the other crops and tiers still run."""
    try:
        return scan(*args)
    except ANPRServiceError as exc:
        logger.error(f"[pipeline] Fast-ALPR failed, falling back: {exc}")
        return []


def owner_box(plate: Box | None, crop: Box, vehicle_boxes: list[Box]) -> Box:
    """Return the smallest vehicle that a plate found in a vehicle's crop lies on: a truck's crop shows the car in front too."""
    if plate is None:
        return crop
    x, y = crop[:2]
    in_frame = (plate[0] + x, plate[1] + y, plate[2] + x, plate[3] + y)
    boxes = [BoundingBox(*b) for b in vehicle_boxes]
    return min((b for b in boxes if b.contains(in_frame, 0.9)), key=lambda b: b.area, default=crop)


def to_results(reads: list[PlateRead]) -> list[PlateResult]:
    """Turn an engine's full-frame reads into results that belong to no vehicle."""
    return [PlateResult(plate=r.plate, doubt=r.doubt) for r in reads]


def scan_crops_with_engine(engine: Any, vehicles: list[DetectedVehicle], settled: Collection[Box] = ()) -> list[PlateResult]:
    """Scan vehicle crops, largest first, up to the first vehicle with a plate (all in multi-vehicle mode); skip settled ones."""
    boxes = [v.box for v in vehicles]
    results: list[PlateResult] = []
    for v in vehicles:
        if v.box in settled:
            continue
        found = [
            PlateResult(plate=r.plate, doubt=r.doubt, vehicle_box=owner_box(r.box, v.box, boxes))
            for r in or_empty(engine.scan_vehicle, v)
        ]
        results.extend(found)
        if not settings.ENABLE_MULTI_VEHICLE_OCR and any(r.vehicle_box == v.box for r in found):
            break
    return results


class PlateEngine:
    """What the strategies share: each of them only says how it reads one image."""

    name: str

    def read(self, image: Image.Image) -> list[PlateRead]:
        """Return the plates in one image, best first."""
        raise NotImplementedError

    def scan_vehicle(self, vehicle: DetectedVehicle) -> list[PlateRead]:
        """Read a single vehicle crop."""
        return self.read(vehicle.crop)

    def scan_crops(self, vehicles: list[DetectedVehicle], settled: Collection[Box] = ()) -> list[PlateResult]:
        """Scan multiple vehicle crops, largest vehicle first."""
        return scan_crops_with_engine(self, vehicles, settled)

    def scan_full_frame(self, image: Image.Image) -> list[PlateResult]:
        """Read the full frame."""
        return to_results(self.read(image))
