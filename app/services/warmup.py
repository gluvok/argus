"""Load and pre-warm every model at startup."""

from collections.abc import Callable

import cv2

from app.core.logging import logger
from app.services.detector import VehicleDetector
from app.services.image_processing import make_dummy_frame
from app.services.ocr.fast_alpr import get_fast_alpr_engine
from app.services.ocr.rapidocr import get_rapidocr_engine


def _warm_up(name: str, run: Callable[[], object]) -> bool:
    """Run one model once on a synthetic frame."""
    try:
        run()
    except Exception as exc:  # noqa: BLE001  onnxruntime errors derive from Exception; warm-up must never stop startup
        logger.error(f"{name} warm-up failed: {exc}")
        return False
    return True


def warm_up_models() -> bool:
    """Warm up all models, even if one fails; return True if all of them work."""
    blank = make_dummy_frame(64, 128)
    text = make_dummy_frame(128, 512)  # RapidOCR loads its recognition models only once it has found some text
    cv2.putText(text, "MH12AB1234", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    return all(
        [
            _warm_up("YOLO", VehicleDetector.warm_up),
            _warm_up("Fast-ALPR", lambda: get_fast_alpr_engine().predict(blank)),
            _warm_up("RapidOCR", lambda: get_rapidocr_engine()(text)),
        ]
    )
