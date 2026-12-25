"""Stage 1: YOLO26 Vehicle Detection and Crop Extraction."""

import threading
from typing import Any

from app.core import constants  # isort: skip  (sets YOLO_CONFIG_DIR, must precede ultralytics)
from ultralytics import YOLO

from app.schemas import DetectedVehicle, DetectionResult
from app.services.detector.constants import MAX_DETECTIONS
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
        return cls._model

    @classmethod
    def warm_up(cls) -> None:
        """Pre-warm detector with dummy input to force backend graph compilation."""
        dummy = make_dummy_frame(constants.DEFAULT_YOLO_IMGSZ, constants.DEFAULT_YOLO_IMGSZ)
        model = cls.get_model()
        with cls._lock:
            model(dummy, imgsz=constants.DEFAULT_YOLO_IMGSZ, verbose=False)

    def detect(self, image_input: ImageInput) -> DetectionResult:
        """Find the vehicles, largest first, with their crops, and count the people."""
        img = load_rgb(image_input)
        model = self.get_model()
        with self._lock:
            results: Any = model(
                img,
                imgsz=constants.DEFAULT_YOLO_IMGSZ,
                # Ultralytics drops boxes below its own conf floor (default 0.25) before we see them.
                conf=min(constants.VEHICLE_CONF_THRESH, constants.HUMAN_CONF_THRESH),
                max_det=MAX_DETECTIONS,
                agnostic_nms=constants.YOLO_AGNOSTIC_NMS,
                verbose=False,
            )
        boxes = results[0].boxes.numpy()
        vehicles = parse_detections(boxes.cls, boxes.conf, boxes.xyxy, img.width, img.height, constants.VEHICLE_CONF_THRESH)
        return DetectionResult(
            vehicles=[DetectedVehicle(vt, b, img.crop(b)) for vt, b in vehicles],
            human_count=count_humans(boxes.cls, boxes.conf, constants.HUMAN_CONF_THRESH),
        )
