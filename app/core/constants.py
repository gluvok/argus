"""System tuning parameters, server defaults, and operational thresholds."""

import os
from importlib.metadata import PackageNotFoundError, version

try:
    VERSION = version("argus")
except PackageNotFoundError:
    VERSION = "dev"

PROJECT_NAME = "Argus ANPR Microservice"
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000
DOCS_URL = "/docs"
REDOC_URL = "/redoc"
CORS_ORIGINS: list[str] = ["*"]
CORS_ALLOW_CREDENTIALS = False
CORS_ALLOW_METHODS: list[str] = ["*"]
CORS_ALLOW_HEADERS: list[str] = ["*"]

# YOLO Detection & Tuning
YOLO_MODEL_NAME = "yolo26n_openvino_model"
YOLO_CONFIG_DIR = ".cache/ultralytics"
VEHICLE_CONF_THRESH = 0.35
# Lower than vehicles: a missed person on the scale is worse than a false alarm (drivers in cabs score ~0.32).
HUMAN_CONF_THRESH = 0.30
DEFAULT_YOLO_IMGSZ = 640
YOLO_AGNOSTIC_NMS = True

# Fast-ALPR reads shorter than a full plate are dropped when any character scores below this (see runner._calc_conf).
FAST_ALPR_MIN_CHAR_CONF = 0.5
# A Fast-ALPR read that needs repair is re-read by RapidOCR on the same plate crop; that read is used only within
# this many edits of the Fast-ALPR one (a wider gap means the two engines read different text).
CROSS_CHECK_MAX_EDITS = 2
# Plate crops narrower than this width:height are treated as two-line and read row by row.
TWO_LINE_MAX_ASPECT = 2.5

# Spatial Geometry Filtering
MIN_VEHICLE_BOX_AREA_RATIO = 0.01
VEHICLE_IOU_THRESH = 0.50

# Concurrency & Engine Settings
MAX_CONCURRENT_INFERENCES = 4
OPENVINO_NUM_THREADS = 4

# Ultralytics reads this once, when it is first imported: this module must be imported before it.
_yolo_dir = os.path.abspath(YOLO_CONFIG_DIR)
os.makedirs(_yolo_dir, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = _yolo_dir
