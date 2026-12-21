"""ANPR Pipeline Orchestrator: vehicle-first 4-tier cascaded fallback."""

import time
from collections.abc import Callable
from typing import Any

from PIL import Image

from app.core.exceptions import ANPRServiceError
from app.core.logging import logger
from app.schemas import PlateResult, RecognitionResponse
from app.services.detector import VehicleDetector
from app.services.detector.constants import RAPIDOCR_SKIP_VEHICLE_TYPES
from app.services.image_processing import decode_image, load_rgb
from app.services.ocr.strategies import FastALPROCREngine, RapidOCREngine
from app.services.pipeline.helpers import _resolve_bytes, merge_near_duplicates


def _build_response(results: list[PlateResult], start_time: float, human_count: int) -> RecognitionResponse:
    """Assemble RecognitionResponse containing plate results with execution latency."""
    elapsed = round((time.perf_counter() - start_time) * 1000, 2)
    results = merge_near_duplicates(results)
    for r in results:
        r.execution_time_ms = elapsed
    return RecognitionResponse(results=results, human_count=human_count, execution_time_ms=elapsed)


def _fast_alpr_or_empty(scan: Callable[..., list[PlateResult]], *args: Any) -> list[PlateResult]:
    """Run a Fast-ALPR tier; on engine failure log it and fall through so the response still carries human_count."""
    try:
        return scan(*args)
    except ANPRServiceError as exc:
        logger.error(f"[pipeline] Fast-ALPR tier failed, falling back: {exc}")
        return []


def _execute_cascade(prepared_img: Image.Image, filename: str) -> tuple[list[PlateResult], int]:
    """Execute cascaded ANPR with vehicle detection and 4-tier fallbacks."""
    detection = VehicleDetector().detect(prepared_img)
    vehicles, humans = detection.vehicles, detection.human_count
    logger.info(f"[pipeline] Stage 1: Detected {len(vehicles)} vehicle(s), {humans} human(s)")

    fast_alpr = FastALPROCREngine()
    if vehicles:
        logger.info(f"[pipeline] Tier 1: Scanning {len(vehicles)} vehicle crop(s) via Fast-ALPR")
        if results := _fast_alpr_or_empty(fast_alpr.scan_crops, vehicles):
            logger.info(f"[pipeline] Tier 1 matched {len(results)} plate(s): {[r.plate for r in results]}")
            return results, humans

    logger.info("[pipeline] Tier 2: Running Full-Frame Fast-ALPR fallback")
    if plates := _fast_alpr_or_empty(fast_alpr.scan_full_frame, prepared_img):
        logger.info(f"[pipeline] Tier 2 matched {len(plates)} plate(s): {[r.plate for r in plates]}")
        return plates, humans

    rapid_ocr = RapidOCREngine()
    if rapid_vehicles := [v for v in vehicles if v.vehicle_type not in RAPIDOCR_SKIP_VEHICLE_TYPES]:
        logger.info(f"[pipeline] Tier 3: Scanning {len(rapid_vehicles)} vehicle crop(s) via RapidOCR")
        if results := rapid_ocr.scan_crops(rapid_vehicles):
            logger.info(f"[pipeline] Tier 3 matched {len(results)} plate(s): {[r.plate for r in results]}")
            return results, humans

    logger.info("[pipeline] Tier 4: Running Full-Frame RapidOCR fallback")
    return rapid_ocr.scan_full_frame(prepared_img, filename), humans


def recognize_plate_image(image_input: str | bytes | Image.Image, filename: str | None = None) -> RecognitionResponse:
    """Process image through the 4-tier cascaded ANPR pipeline."""
    start_time = time.perf_counter()
    fn = filename or (image_input if isinstance(image_input, str) else "image.jpg")
    logger.info(f"[pipeline] Starting ANPR for '{fn}'")
    prepared_img = load_rgb(image_input) if isinstance(image_input, Image.Image) else decode_image(_resolve_bytes(image_input))
    plates, humans = _execute_cascade(prepared_img, fn)
    logger.info(f"[pipeline] Finished ANPR for '{fn}': {len(plates)} plate(s) found")
    return _build_response(plates, start_time, humans)
