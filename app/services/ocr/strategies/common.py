"""Shared crop scanning and result building for OCR strategies."""

from typing import Any

from app.core.config import settings
from app.schemas import DetectedVehicle, PlateResult
from app.services.plate_rules import PlateRead


def to_results(reads: list[PlateRead], vehicle_box: tuple[int, int, int, int] | None = None) -> list[PlateResult]:
    """Turn an engine's reads into results for one vehicle, or for the full frame (vehicle_box=None)."""
    return [PlateResult(plate=r.plate, vehicle_box=vehicle_box, doubt=r.doubt) for r in reads]


def scan_crops_with_engine(engine: Any, vehicles: list[DetectedVehicle]) -> list[PlateResult]:
    """Scan vehicle crops, largest vehicle first, using the provided engine."""
    results: list[PlateResult] = []
    seen: set[str] = set()
    for v in vehicles:
        for p in engine.scan_vehicle(v):
            if p.plate not in seen:
                seen.add(p.plate)
                results.append(p)
        if results and not settings.ENABLE_MULTI_VEHICLE_OCR:
            break
    return results
