"""ANPR Pipeline Orchestrator: vehicle-first cascaded fallback."""

import time
from collections.abc import Callable
from typing import Any

from PIL import Image

from app.core.exceptions import ANPRServiceError
from app.core.logging import logger
from app.schemas import PlateResult, RecognitionResponse
from app.services.detector import VehicleDetector
from app.services.image_processing import ImageInput, load_rgb
from app.services.ocr.fast_alpr import Detections
from app.services.ocr.strategies import (
    FastALPROCREngine,
    PlateBoxEngine,
    RapidOCREngine,
)
from app.services.pipeline.merge import CascadeReads


def _build_response(results: list[PlateResult], start_time: float, human_count: int) -> RecognitionResponse:
    """Assemble RecognitionResponse containing plate results with execution latency."""
    elapsed = round((time.perf_counter() - start_time) * 1000, 2)
    for r in results:
        r.execution_time_ms = elapsed
    return RecognitionResponse(results=results, human_count=human_count, execution_time_ms=elapsed)


def _or_empty(scan: Callable[..., list[PlateResult]], *args: Any) -> list[PlateResult]:
    """Run a scan; if Fast-ALPR fails in it, log that and go on so the response still carries human_count."""
    try:
        return scan(*args)
    except ANPRServiceError as exc:
        logger.error(f"[pipeline] Fast-ALPR failed, falling back: {exc}")
        return []


def _execute_cascade(prepared_img: Image.Image) -> tuple[list[PlateResult], int]:
    """Run the tiers until the leading vehicle's plate is certain; otherwise return its least doubtful read."""
    detection = VehicleDetector().detect(prepared_img)
    vehicles, humans = detection.vehicles, detection.human_count
    logger.info(f"[pipeline] Stage 1: Detected {len(vehicles)} vehicle(s), {humans} human(s)")

    detections: Detections = {}
    fast_alpr, rapid_ocr, plate_box = FastALPROCREngine(detections), RapidOCREngine(), PlateBoxEngine(detections)
    crops = f"{len(vehicles)} vehicle crop(s)"
    tiers: list[tuple[str, str, Callable[..., list[PlateResult]], Any]] = [
        (fast_alpr.name, f"Fast-ALPR on {crops}", fast_alpr.scan_crops, vehicles),
        (fast_alpr.name, "Fast-ALPR on the full frame", fast_alpr.scan_full_frame, prepared_img),
        (rapid_ocr.name, f"RapidOCR on {crops}", rapid_ocr.scan_crops, vehicles),
        (rapid_ocr.name, "RapidOCR on the full frame", rapid_ocr.scan_full_frame, prepared_img),
        (plate_box.name, f"RapidOCR on the plate in {crops}", plate_box.scan_crops, vehicles),
        (plate_box.name, "RapidOCR on the plate in the full frame", plate_box.scan_full_frame, prepared_img),
    ]
    reads = CascadeReads([v.box for v in vehicles])
    for tier, (engine, label, scan, target) in enumerate(tiers, start=1):
        if target is vehicles and not vehicles:
            continue
        logger.info(f"[pipeline] Tier {tier}: {label}")
        if not (results := _or_empty(scan, target)):
            continue
        logger.info(f"[pipeline] Tier {tier} matched {len(results)} plate(s): {[r.plate for r in results]} (doubt {results[0].doubt})")
        reads.add(engine, results)
        best = reads.best()
        # A clean plate on another vehicle doesn't settle it: the largest one may still be readable by a later tier.
        if best[0].doubt == 0 and (not vehicles or best[0].vehicle_box == vehicles[0].box):
            return best, humans
    return reads.best() or _or_empty(plate_box.read_unmatched), humans


def recognize_plate_image(image_input: ImageInput, filename: str | None = None) -> RecognitionResponse:
    """Process image through the cascaded ANPR pipeline."""
    start_time = time.perf_counter()
    fn = filename or (image_input if isinstance(image_input, str) else "image.jpg")
    logger.info(f"[pipeline] Starting ANPR for '{fn}'")
    plates, humans = _execute_cascade(load_rgb(image_input))
    logger.info(f"[pipeline] Finished ANPR for '{fn}': {len(plates)} plate(s) found")
    return _build_response(plates, start_time, humans)
