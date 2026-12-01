"""Stage 1: YOLO26 Vehicle Detection and Crop Extraction."""

import threading

import numpy as np
from PIL import Image

from app.core import constants  # isort: skip  (sets YOLO_CONFIG_DIR, must precede ultralytics)
from ultralytics import YOLO

from app.core.contracts import ensure, require
from app.schemas import DetectedVehicle, DetectionResult
from app.services.detector.geometry import BoundingBox
from app.services.detector.parser import count_humans, parse_detections
from app.services.image_processing import ImageInput, load_rgb, make_dummy_frame


class VehicleDetector:
    """Stage 1: YOLO26 Vehicle Detection."""

    _model: YOLO | None = None
    _lock = threading.Lock()

    @classmethod
    def get_model(cls) -> YOLO:
        if cls._model is None:
            with cls._lock:
                if cls._model is None:
                    import app.services.detector as yf

                    cls._model = yf.YOLO(constants.YOLO_MODEL_NAME)
        ensure(cls._model is not None, "YOLO model failed to initialise")
        return cls._model

    @classmethod
    def warm_up(cls) -> bool:
        """Pre-warm detector with dummy input to force backend graph compilation."""
        try:
            dummy = make_dummy_frame(constants.DEFAULT_YOLO_IMGSZ, constants.DEFAULT_YOLO_IMGSZ)
            model = cls.get_model()
            with cls._lock:
                model(dummy, imgsz=constants.DEFAULT_YOLO_IMGSZ, verbose=False)
            return True
        except (RuntimeError, ValueError, OSError, AttributeError, ImportError):
            return False

    def _run_detection(self, img: Image.Image, v_conf: float) -> tuple[list[tuple[str, BoundingBox]], int]:
        require(img is not None, "_run_detection called with no image")
        model = self.get_model()
        with self._lock:
            # Ultralytics drops boxes below its own conf floor (default 0.25) before we see them.
            conf_floor = min(constants.VEHICLE_CONF_THRESH, constants.HUMAN_CONF_THRESH)
            res = next(iter(model(img, imgsz=constants.DEFAULT_YOLO_IMGSZ, conf=conf_floor, agnostic_nms=constants.YOLO_AGNOSTIC_NMS, verbose=False)))
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0 or not hasattr(boxes, "cls"):
            return [], 0
        c_ids = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)
        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
        xyxy = (boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)) if getattr(boxes, "xyxy", None) is not None else None
        vehicles = parse_detections(c_ids, confs, xyxy, img.width, img.height, v_conf)
        return vehicles, count_humans(c_ids, confs, constants.HUMAN_CONF_THRESH)

    def detect(self, image_input: ImageInput) -> DetectionResult:
        pil_img = load_rgb(image_input)
        vehicles, human_count = self._run_detection(pil_img, constants.VEHICLE_CONF_THRESH)
        return DetectionResult(
            vehicles=[DetectedVehicle(vt, b, pil_img.crop(b), b) for vt, b in vehicles],
            human_count=human_count,
        )
