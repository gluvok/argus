"""Fast-ALPR Model Singleton Engine."""

import shutil
import socket
import threading
import time
from typing import Any

import yaml
from fast_alpr import ALPR
from fast_plate_ocr.inference.hub import MODEL_CACHE_DIR as OCR_CACHE_DIR
from onnxruntime.capi.onnxruntime_pybind11_state import (  # ty: ignore[import-not-found]  (compiled, without type stubs)
    InvalidArgument,
    InvalidProtobuf,
)
from open_image_models import create_detector
from open_image_models.detection.core.hub import MODEL_CACHE_DIR as DETECTOR_CACHE_DIR

from app.core.exceptions import ANPRServiceError
from app.core.logging import logger

_DETECTOR_MODEL = "yolo-v9-s-608-license-plate-end2end"
_OCR_MODEL = "cct-xs-v2-global-model"
_MODEL_FOLDERS = (DETECTOR_CACHE_DIR / _DETECTOR_MODEL, OCR_CACHE_DIR / _OCR_MODEL)

# What an empty, cut-off or zeroed model file raises, then the same for the OCR model's YAML config.
_BROKEN_FILE_ERRORS = (InvalidArgument, InvalidProtobuf, yaml.YAMLError, TypeError)

# Plates the detector found, by id() of the image. One dict per request, so that later tiers don't detect them again.
type Detections = dict[int, list[Any]]

# The models are downloaded on first use. The libraries set no timeout, so a stalled connection would hang for good.
_DOWNLOAD_TIMEOUT_S = 30.0
_RETRY_AFTER_S = 60.0

_alpr_instance: Any = None
_retry_at: float | None = None  # set once a load has failed
_lock = threading.Lock()


def _resolve_onnx_providers() -> list[str]:
    """Return available ONNX execution providers excluding CoreML."""
    import onnxruntime as ort

    return [p for p in ort.get_available_providers() if p != "CoreMLExecutionProvider"]


def _load() -> Any:
    """Load both models, downloading them if they are not there yet."""
    logger.info("Initializing Fast-ALPR ONNX models...")
    providers = _resolve_onnx_providers()
    previous = socket.getdefaulttimeout()
    socket.setdefaulttimeout(_DOWNLOAD_TIMEOUT_S)
    try:
        # Built here and not by ALPR(detector_model=...), which still uses a deprecated class.
        detector: Any = create_detector(_DETECTOR_MODEL, conf_thresh=0.25, providers=providers)
        return ALPR(detector=detector, ocr_model=_OCR_MODEL, ocr_providers=providers)
    except _BROKEN_FILE_ERRORS:
        # A power cut during a download leaves half a file, and the libraries never replace it: start over at the next try.
        for folder in _MODEL_FOLDERS:
            shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        socket.setdefaulttimeout(previous)


def get_fast_alpr_engine() -> Any:
    """Return the Fast-ALPR singleton. After a failed load, one request a minute tries again and the others fail at once."""
    global _alpr_instance, _retry_at
    if _alpr_instance is not None:
        return _alpr_instance
    if not _lock.acquire(blocking=_retry_at is None):  # everyone waits for the first load, nobody for a retry
        raise ANPRServiceError("models not loaded, another request is trying again")
    try:
        if _alpr_instance is None:
            if _retry_at is not None and time.monotonic() < _retry_at:
                raise ANPRServiceError("models not loaded, waiting before the next try")
            try:
                _alpr_instance = _load()
            except Exception:
                _retry_at = time.monotonic() + _RETRY_AFTER_S
                raise
        return _alpr_instance
    finally:
        _lock.release()
