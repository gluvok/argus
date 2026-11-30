"""Shared crop-scanning and result validation helpers for OCR strategies."""

from typing import Any

from pydantic import ValidationError

from app.core.config import settings
from app.schemas import DetectedVehicle, PlateResult


def validate_plate_results(
    raw_results: Any,
    vehicle_box: tuple[int, int, int, int] | None = None,
) -> list[PlateResult]:
    """Validate and convert raw dictionary outputs into PlateResult Pydantic schemas."""
    if not isinstance(raw_results, list):
        return []
    validated: list[PlateResult] = []
    for item in raw_results:
        if isinstance(item, dict) and item.get("plate"):
            entry = dict(item)
            if vehicle_box is not None:
                entry.setdefault("vehicle_box", vehicle_box)
            try:
                validated.append(PlateResult.model_validate(entry))
            except ValidationError:
                continue
    return validated


def scan_crops_with_engine(engine: Any, vehicles: list[DetectedVehicle]) -> list[PlateResult]:
    """Scan vehicle crops in proximity order using the provided engine."""
    results: list[PlateResult] = []
    seen: set[str] = set()
    for v in vehicles:
        for p in engine.scan_vehicle(v):
            if p.plate and p.plate not in seen:
                seen.add(p.plate)
                results.append(p)
        if results and not settings.ENABLE_MULTI_VEHICLE_OCR:
            break
    return results
