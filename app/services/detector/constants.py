"""Object detection and vehicle category constants for YOLO inference."""

# Commercial vehicles only: two-wheelers are out of scope. Cars stay because COCO often labels pickups/LCVs as car.
# YOLO labels close-up truck fronts "train" (tests/images 30, 31, 33, 37, 48 at 0.40-0.86).
VEHICLE_CLASS_NAMES: dict[int, str] = {
    2: "car",
    5: "bus",
    6: "train",
    7: "truck",
}

# Crops RapidOCR does not scan in tier 3: on a "train" box it misreads (48.jpg RJ11ZGC1682) what tier 4 reads right.
RAPIDOCR_SKIP_VEHICLE_TYPES: frozenset[str] = frozenset({"train"})

PERSON_CLASS_ID = 0

MAX_DETECTIONS = 100
MIN_CROP_EDGE_PX = 8
