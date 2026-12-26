"""Builders shared by several test modules (import these; conftest only holds fixtures).

Import app modules inside the functions: conftest imports this file before it has set the environment.
"""

import io
from contextlib import ExitStack
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from app.schemas import Box, DetectionResult, RecognitionResponse
    from app.services.plate_rules import PlateRead

TRUCK: Box = (0, 0, 600, 500)
CAR: Box = (650, 0, 800, 200)


def create_test_jpeg(width: int, height: int, color: tuple[int, int, int] = (100, 100, 100)) -> bytes:
    """Encode a solid-colour RGB JPEG."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def yolo_model(cls: list[int], conf: list[float], xyxy: list[list[int]]) -> MagicMock:
    """A stand-in for the Ultralytics model whose single result holds the given boxes."""
    from app.core import constants  # noqa: F401  # isort: skip  (sets YOLO_CONFIG_DIR, must precede ultralytics)
    from ultralytics.engine.results import Boxes

    rows = np.array([[*b, c, k] for b, c, k in zip(xyxy, conf, cls, strict=True)], dtype=float).reshape(-1, 6)
    return MagicMock(return_value=[SimpleNamespace(boxes=Boxes(rows, (100, 100)))])


def rapidocr_engine(txts: list[str], scores: list[float], boxes: Any) -> MagicMock:
    """A stand-in RapidOCR engine returning one fixed result."""
    engine = MagicMock()
    engine.return_value = SimpleNamespace(txts=txts, scores=scores, boxes=boxes)
    return engine


def rapidocr_plates(txts: list[str], scores: list[float], boxes: Any) -> list[PlateRead]:
    """The plates PlateRecognizer extracts when RapidOCR returns exactly this text."""
    from app.services.ocr import PlateRecognizer

    with patch("app.services.ocr.recognizer.get_rapidocr_engine", return_value=rapidocr_engine(txts, scores, boxes)):
        return PlateRecognizer()._extract_plates_from_image_array(Image.new("RGB", (100, 100)))


def detection(*boxes: Box, human_count: int = 0) -> DetectionResult:
    """A Stage 1 result with one blank crop per vehicle box, in the given order."""
    from app.schemas import DetectedVehicle, DetectionResult

    vehicles = [DetectedVehicle("truck", b, Image.new("RGB", (b[2] - b[0], b[3] - b[1]))) for b in boxes]
    return DetectionResult(vehicles=vehicles, human_count=human_count)


def run_cascade(
    tiers: dict[int, dict[Any, list[tuple]]],
    image_bytes: bytes,
    *,
    multi: bool = False,
    vehicles: tuple[Box, ...] = (TRUCK, CAR),
    seen: dict[Box, list[Box]] | None = None,
) -> tuple[RecognitionResponse, list[tuple[int, Box | None]]]:
    """Run the cascade on fixed reads, without any model; return the response and every (tier, vehicle box) that was scanned.

    tiers maps tier -> {vehicle box, or None for the full frame: [(plate, doubt)]}; a third item is the plate's box in the
    vehicle's crop. List the largest vehicle first, as the detector does. seen: the boxes of the plates that the
    plate detector finds in a vehicle's crop; unknown for the vehicles left out.
    """
    from app.core.config import settings
    from app.schemas import PlateResult
    from app.services.pipeline import recognize_plate_image
    from app.services.plate_rules import PlateRead

    used: list[tuple[int, Box | None]] = []

    def scan(tier: int, box: Box) -> list[PlateRead]:
        used.append((tier, box))
        return [PlateRead(*read) for read in tiers.get(tier, {}).get(box, [])]

    def scan_fast(engine: Any, vehicle: Any) -> list[PlateRead]:
        if seen and vehicle.box in seen:
            engine._detections[id(vehicle.crop)] = [SimpleNamespace(bounding_box=SimpleNamespace(xyxy=b)) for b in seen[vehicle.box]]
        return scan(1, vehicle.box)

    def scan_frame(tier: int) -> list[PlateResult]:
        used.append((tier, None))
        return [PlateResult(plate=p, doubt=d) for p, d in tiers.get(tier, {}).get(None, [])]

    fast, rapid, plate_box = (f"app.services.ocr.strategies.{n}" for n in ("FastALPROCREngine", "RapidOCREngine", "PlateBoxEngine"))
    with ExitStack() as stack:
        for ctx in (
            patch.object(settings, "ENABLE_MULTI_VEHICLE_OCR", multi),
            patch("app.services.pipeline.VehicleDetector.detect", return_value=detection(*vehicles)),
            patch(f"{fast}.scan_vehicle", autospec=True, side_effect=scan_fast),
            patch(f"{fast}.scan_full_frame", side_effect=lambda *_: scan_frame(2)),
            patch(f"{rapid}.scan_vehicle", side_effect=lambda v: scan(3, v.box)),
            patch(f"{rapid}.scan_full_frame", side_effect=lambda *_: scan_frame(4)),
            patch(f"{plate_box}.scan_vehicle", side_effect=lambda v: scan(5, v.box)),
            patch(f"{plate_box}.scan_full_frame", side_effect=lambda *_: scan_frame(6)),
        ):
            stack.enter_context(ctx)
        return recognize_plate_image(image_bytes), used
