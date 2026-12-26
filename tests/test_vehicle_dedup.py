"""Tests for cross-class vehicle spatial deduplication and duplicate plate suppression."""

from unittest.mock import patch

from PIL import Image

from app.services.detector import VehicleDetector
from app.services.detector.box import BoundingBox
from app.services.detector.parser import _dedup_vehicles
from tests.helpers import yolo_model


def test_box_iou_partial_overlap():
    box1 = BoundingBox(0, 0, 100, 100)
    box2 = BoundingBox(50, 0, 150, 100)
    # Intersection: 50 * 100 = 5000, Union: 10000 + 10000 - 5000 = 15000 -> 1/3
    assert abs(box1.iou(box2) - (1.0 / 3.0)) < 1e-4


def test_dedup_overlapping_bus_and_truck():
    truck = (0.76, "truck", BoundingBox(10, 50, 390, 450))
    bus = (0.35, "bus", BoundingBox(8, 52, 388, 448))

    deduped = _dedup_vehicles([truck, bus])
    assert len(deduped) == 1
    assert deduped[0][0] == "truck"
    assert deduped[0][1] == (10, 50, 390, 450)


def test_a_smaller_vehicle_in_front_hides_neither_itself_nor_the_truck():
    """Whichever of the two is more certain: the truck is the one on the scale, and the car keeps its own plate."""
    truck, car = BoundingBox(300, 50, 1500, 1000), BoundingBox(900, 700, 1100, 990)
    for truck_conf, car_conf in ((0.85, 0.90), (0.90, 0.85)):
        kept = _dedup_vehicles([(truck_conf, "truck", truck), (car_conf, "car", car)])
        assert kept == [("truck", truck), ("car", car)]


def test_second_box_around_the_same_truck_is_dropped():
    """547.jpg: the wider box also covers trucks parked behind, so a plate on one of those could replace the right one."""
    wide, tight = BoundingBox(116, 0, 1181, 513), BoundingBox(679, 0, 1213, 478)
    assert _dedup_vehicles([(0.70, "truck", wide), (0.43, "truck", tight)]) == [("truck", wide)]


def test_a_truck_taken_for_a_train_is_a_vehicle():
    """YOLO labels some long or box-shaped trucks as a train, and no train crosses a weighbridge."""
    with patch.object(VehicleDetector, "get_model", return_value=yolo_model([6], [0.6], [[10, 10, 90, 90]])):
        result = VehicleDetector().detect(Image.new("RGB", (100, 100)))
    assert [(v.vehicle_type, v.box) for v in result.vehicles] == [("truck", (10, 10, 90, 90))]


def test_detect_image_4_trucks_without_bus():
    detector = VehicleDetector()
    result = detector.detect("tests/images/4.jpg")

    # Image 4 has two trucks side by side on scale; bus duplicates must be suppressed
    assert len(result.vehicles) == 2
    types = [v.vehicle_type for v in result.vehicles]
    assert types == ["truck", "truck"]


def test_bounding_box_area_contains_iou():
    box = BoundingBox(10, 20, 110, 120)
    assert box.area == 10000

    inner = BoundingBox(20, 30, 80, 90)
    assert box.contains(inner, 0.80) is True
    assert inner.contains(box, 0.80) is False

    identical = BoundingBox(10, 20, 110, 120)
    assert box.iou(identical) == 1.0
    disjoint = BoundingBox(200, 200, 300, 300)
    assert box.iou(disjoint) == 0.0
