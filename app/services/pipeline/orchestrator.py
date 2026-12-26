"""ANPR Pipeline Orchestrator: vehicle-first cascaded fallback."""

import time

from PIL import Image

from app.core.logging import logger
from app.schemas import Box, DetectedVehicle, PlateResult, RecognitionResponse
from app.services.detector import VehicleDetector
from app.services.image_processing import ImageInput, load_rgb
from app.services.ocr.fast_alpr import Detections
from app.services.ocr.strategies import (
    FastALPROCREngine,
    PlateBoxEngine,
    RapidOCREngine,
    or_empty,
    owner_box,
)
from app.services.pipeline.merge import CascadeReads


def _build_response(results: list[PlateResult], start_time: float, human_count: int) -> RecognitionResponse:
    """Assemble RecognitionResponse containing plate results with execution latency."""
    elapsed = round((time.perf_counter() - start_time) * 1000, 2)
    for r in results:
        r.execution_time_ms = elapsed
    return RecognitionResponse(results=results, human_count=human_count, execution_time_ms=elapsed)


def _plateless(vehicles: list[DetectedVehicle], detections: Detections) -> set[Box]:
    """Return the vehicles on which the plate detector saw no plate: multi-vehicle mode runs no further tier just for them.

    It misses some plates, so the largest vehicle, the one on the scale, is never among them.
    """
    boxes = [v.box for v in vehicles]
    seen = {owner_box(d.bounding_box.xyxy, v.box, boxes) for v in vehicles for d in detections.get(id(v.crop), [])}
    return {v.box for v in vehicles[1:] if id(v.crop) in detections and v.box not in seen}


def _execute_cascade(prepared_img: Image.Image) -> tuple[list[PlateResult], int]:
    """Run the tiers until the plates looked for are certain; otherwise return the least doubtful reads."""
    detection = VehicleDetector().detect(prepared_img)
    vehicles, humans = detection.vehicles, detection.human_count
    logger.info(f"[pipeline] Stage 1: Detected {len(vehicles)} vehicle(s), {humans} human(s)")

    detections: Detections = {}
    fast_alpr, rapid_ocr, plate_box = FastALPROCREngine(detections), RapidOCREngine(), PlateBoxEngine(detections)
    tiers = [
        (fast_alpr, "Fast-ALPR on the vehicle crops", True),
        (fast_alpr, "Fast-ALPR on the full frame", False),
        (rapid_ocr, "RapidOCR on the vehicle crops", True),
        (rapid_ocr, "RapidOCR on the full frame", False),
        (plate_box, "RapidOCR on the plate in the vehicle crops", True),
        (plate_box, "RapidOCR on the plate in the full frame", False),
    ]
    reads = CascadeReads([v.box for v in vehicles])
    for tier, (engine, label, on_crops) in enumerate(tiers, start=1):
        if on_crops and not vehicles:
            continue
        logger.info(f"[pipeline] Tier {tier}: {label}")
        if on_crops:
            results = or_empty(engine.scan_crops, vehicles, reads.settled())
        else:
            results = or_empty(engine.scan_full_frame, prepared_img)
        if not results:
            continue
        logger.info(f"[pipeline] Tier {tier} matched {len(results)} plate(s): {[r.plate for r in results]} (doubt {results[0].doubt})")
        reads.add(engine.name, results)
        if reads.is_complete(_plateless(vehicles, detections)):
            break
    return reads.best() or plate_box.read_unmatched(), humans


def recognize_plate_image(image_input: ImageInput, filename: str | None = None) -> RecognitionResponse:
    """Process image through the cascaded ANPR pipeline."""
    start_time = time.perf_counter()
    fn = filename or (image_input if isinstance(image_input, str) else "image.jpg")
    logger.info(f"[pipeline] Starting ANPR for '{fn}'")
    plates, humans = _execute_cascade(load_rgb(image_input))
    logger.info(f"[pipeline] Finished ANPR for '{fn}': {len(plates)} plate(s) found")
    return _build_response(plates, start_time, humans)
