"""Tests for cross-class vehicle spatial deduplication and duplicate plate suppression."""

from app.services.detector import VehicleDetector
from app.services.detector.box import BoundingBox
from app.services.detector.geometry import box_iou
from app.services.detector.parser import _dedup_vehicles


def test_box_iou_identical_and_disjoint():
    box1 = (0, 0, 100, 100)
    box2 = (0, 0, 100, 100)
    box3 = (200, 200, 300, 300)

    assert box_iou(box1, box2) == 1.0
    assert box_iou(box1, box3) == 0.0


def test_box_iou_partial_overlap():
    box1 = (0, 0, 100, 100)
    box2 = (50, 0, 150, 100)
    # Intersection: 50 * 100 = 5000, Union: 10000 + 10000 - 5000 = 15000 -> 1/3
    assert abs(box_iou(box1, box2) - (1.0 / 3.0)) < 1e-4


def test_dedup_overlapping_bus_and_truck():
    truck = (0.76, "truck", BoundingBox(10, 50, 390, 450))
    bus = (0.35, "bus", BoundingBox(8, 52, 388, 448))

    deduped = _dedup_vehicles([truck, bus])
    assert len(deduped) == 1
    assert deduped[0][0] == "truck"
    assert deduped[0][1] == (10, 50, 390, 450)


def test_detect_image_4_trucks_without_bus():
    detector = VehicleDetector()
    result = detector.detect("tests/images/4.jpg")

    # Image 4 has two trucks side by side on scale; bus duplicates must be suppressed
    assert len(result.vehicles) == 2
    types = [v.vehicle_type for v in result.vehicles]
    assert types == ["truck", "truck"]


def test_bounding_box_area_contains_iou():
    box = BoundingBox(10, 20, 110, 120)
    assert box.x1 == 10 and box.y1 == 20
    assert box.x2 == 110 and box.y2 == 120
    assert box.area == 10000

    inner = BoundingBox(20, 30, 80, 90)
    assert box.contains(inner, 0.80) is True
    assert inner.contains(box, 0.80) is False

    identical = BoundingBox(10, 20, 110, 120)
    assert box.iou(identical) == 1.0
    disjoint = BoundingBox(200, 200, 300, 300)
    assert box.iou(disjoint) == 0.0


def test_commercial_vehicle_classes_only():
    """Two-wheelers are dropped; YOLO's 'train' (close-up truck fronts) is kept as a vehicle."""
    import numpy as np

    from app.services.detector.parser import parse_detections

    cls_ids = np.array([1, 3, 6])  # bicycle, motorcycle, train
    confs = np.array([0.9, 0.9, 0.8])
    xyxy = np.array([[0, 0, 100, 100], [200, 0, 300, 100], [0, 200, 400, 600]])
    vehicles = parse_detections(cls_ids, confs, xyxy, 640, 640, 0.35)
    assert [t for t, _ in vehicles] == ["train"]
