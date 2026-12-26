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

# Spatial Geometry Filtering
MIN_VEHICLE_BOX_AREA_RATIO = 0.01
VEHICLE_IOU_THRESH = 0.40  # on tests/images, two boxes around one truck reach 0.43, different vehicles at most 0.34

# Fast-ALPR is right 98% of the time when every character scores at least this, and about 75% below it
# (measured on tests/images): anything less is checked against RapidOCR.
FAST_ALPR_CLEAN_CONF = 0.80
RAPIDOCR_CLEAN_CONF = 0.80  # same idea, for each line of text RapidOCR used

# Uploads: room for a 24-megapixel phone photo. Decoded, that is 75 MB, and several requests hold copies of theirs at once.
MAX_IMAGE_PIXELS = 25_000_000
MAX_UPLOAD_BYTES = 30_000_000  # several times the size of a JPEG from any such camera

# Concurrency & Engine Settings
MAX_CONCURRENT_INFERENCES = 4
OPENVINO_NUM_THREADS = 4

# Ultralytics reads this once, when it is first imported: this module must be imported before it.
_yolo_dir = os.path.abspath(YOLO_CONFIG_DIR)
os.makedirs(_yolo_dir, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = _yolo_dir
