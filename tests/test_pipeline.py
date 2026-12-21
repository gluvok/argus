from typing import Any, cast
from unittest.mock import patch

import pytest
from PIL import Image

from app.core.config import settings
from app.core.exceptions import ANPRServiceError, InvalidImageError
from app.schemas import DetectedVehicle, DetectionResult, PlateResult
from app.services.pipeline import recognize_plate_image, validate_plate_results
from app.services.pipeline.helpers import _resolve_bytes


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_human_and_vehicle(mock_yolo, mock_ocr_cls, sample_image_bytes):
    dummy_crop = Image.new("RGB", (80, 80))
    mock_yolo.return_value = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="car",
                box=(10, 10, 90, 90),
                crop=dummy_crop,
            )
        ],
    )
    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.return_value = [{"plate": "RJ09GA0165", "state": "Rajasthan"}]

    response = recognize_plate_image(sample_image_bytes, filename="car_human.jpg")
    assert len(response.results) == 1
    assert response.results[0].plate == "RJ09GA0165"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_no_vehicle_no_plate(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = DetectionResult(
        vehicles=[],
    )
    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.return_value = []

    response = recognize_plate_image(sample_image_bytes, filename="scenery.jpg")
    assert response.results == []


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_multiple_vehicles_success(mock_yolo, mock_ocr_cls, sample_image_bytes):
    crop_car = Image.new("RGB", (60, 60))
    crop_truck = Image.new("RGB", (80, 80))
    mock_yolo.return_value = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="car",
                box=(10, 10, 70, 70),
                crop=crop_car,
            ),
            DetectedVehicle(
                vehicle_type="truck",
                box=(100, 100, 180, 180),
                crop=crop_truck,
            ),
        ],
    )

    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.side_effect = [
        [{"plate": "DL01AB1234", "state": "Delhi", "box": (5, 5, 25, 15)}],
        [{"plate": "MH12CD5678", "state": "Maharashtra", "box": (10, 10, 40, 25)}],
        [],
    ]

    with patch.object(settings, "ENABLE_MULTI_VEHICLE_OCR", True):
        response = recognize_plate_image(sample_image_bytes, filename="multi_vehicles.jpg")
        assert len(response.results) == 2
        assert response.results[0].plate == "DL01AB1234"
        assert response.results[1].plate == "MH12CD5678"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_vehicle_cropped(mock_yolo, mock_ocr_cls, sample_image_bytes):
    dummy_crop = Image.new("RGB", (70, 70))
    mock_yolo.return_value = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="car",
                box=(10, 10, 80, 80),
                crop=dummy_crop,
            )
        ],
    )

    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.return_value = [{"plate": "RJ09GA0165", "state": "Rajasthan"}]

    # Only crop OCR executed when plate matches on vehicle
    response = recognize_plate_image(sample_image_bytes, filename="car.jpg")
    assert mock_ocr.recognize.call_count == 1
    crop_call_img = mock_ocr.recognize.call_args_list[0][0][0]
    assert isinstance(crop_call_img, Image.Image)
    assert crop_call_img.size == (70, 70)
    assert response.results[0].plate == "RJ09GA0165"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_no_vehicle_detected_full_frame(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = DetectionResult(
        vehicles=[],
    )

    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.return_value = [{"plate": "DL01AB1234", "state": "Delhi"}]

    response = recognize_plate_image(sample_image_bytes, filename="plate_crop.jpg")
    assert len(response.results) == 1
    assert response.results[0].plate == "DL01AB1234"


def test_resolve_bytes_paths_and_errors(tmp_path, sample_image_bytes):
    valid_file = tmp_path / "valid.jpg"
    valid_file.write_bytes(sample_image_bytes)
    assert _resolve_bytes(str(valid_file)) == sample_image_bytes

    with pytest.raises(InvalidImageError, match="Failed to read image file"):
        _resolve_bytes(str(tmp_path / "does_not_exist.jpg"))

    with pytest.raises(InvalidImageError, match="Unsupported image input type"):
        _resolve_bytes(cast(Any, 12345))


def test_validate_plate_results():
    assert validate_plate_results(None) == []
    assert validate_plate_results("invalid") == []

    results = validate_plate_results([{"plate": 123}, {"plate": "DL01AB1234", "state": "Delhi"}])
    assert len(results) == 1
    assert results[0].plate == "DL01AB1234"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_ocr_crop_fallback_and_error_handling(mock_yolo, mock_ocr_cls, sample_image_bytes):
    dummy_crop = Image.new("RGB", (50, 50))
    detection = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="truck",
                box=(0, 0, 50, 50),
                crop=dummy_crop,
            )
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.side_effect = [
        [],
        [{"plate": "MH12AB1234", "state": "Maharashtra"}],
    ]

    resp = recognize_plate_image(sample_image_bytes, filename="fallback.jpg")
    assert mock_ocr.recognize.call_count == 2
    assert resp.results[0].plate == "MH12AB1234"

    # OCR raises ANPRServiceError
    mock_ocr.recognize.side_effect = ANPRServiceError("OCR model crashed")
    resp_err = recognize_plate_image(sample_image_bytes, filename="error.jpg")
    assert resp_err.results == []


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_unread_vehicle_plate_is_none(mock_yolo, mock_ocr_cls, sample_image_bytes):
    dummy_crop = Image.new("RGB", (50, 50))
    detection = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="car",
                box=(0, 0, 50, 50),
                crop=dummy_crop,
            )
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.return_value = []

    resp = recognize_plate_image(sample_image_bytes, filename="no_plate.jpg")
    assert mock_ocr.recognize.call_count == 2
    assert resp.results == []


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_no_vehicle_detected_multiple_plates_fallback(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = DetectionResult(
        vehicles=[],
    )

    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.return_value = [
        {"plate": "DL01AB1234", "state": "Delhi", "box": (10, 10, 50, 30)},
        {"plate": "MH12AB1234", "state": "Maharashtra", "box": (100, 100, 150, 130)},
        {"plate": "RJ09GA0165", "state": "Rajasthan", "box": (200, 200, 260, 230)},
    ]

    response = recognize_plate_image(sample_image_bytes, filename="multiple_plates_fallback.jpg")
    assert len(response.results) == 3
    assert [r.plate for r in response.results] == ["DL01AB1234", "MH12AB1234", "RJ09GA0165"]


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_single_vehicle_multiple_plates(mock_yolo, mock_ocr_cls, sample_image_bytes):
    dummy_crop = Image.new("RGB", (100, 100))
    detection = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="truck",
                box=(10, 10, 100, 100),
                crop=dummy_crop,
            )
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.return_value = [
        {"plate": "MH12AB1234", "state": "Maharashtra", "box": (5, 5, 45, 25)},
        {"plate": "MH12CD5678", "state": "Maharashtra", "box": (5, 50, 45, 70)},
    ]

    resp = recognize_plate_image(sample_image_bytes, filename="truck_multi_plate.jpg")
    assert len(resp.results) == 2
    assert [r.plate for r in resp.results] == ["MH12AB1234", "MH12CD5678"]


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_dual_pass_background_vehicle_and_foreground_plate(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """The background truck's crop has no plate; the full-frame pass finds one outside it."""
    dummy_crop = Image.new("RGB", (40, 40))
    detection = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="truck",
                box=(0, 0, 40, 40),
                crop=dummy_crop,
            )
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.side_effect = [
        [],  # Crop OCR: no plate found on truck
        [{"plate": "RJ43GA2012", "state": None, "box": (60, 60, 95, 80)}],  # Full frame: plate outside
    ]

    resp = recognize_plate_image(sample_image_bytes, filename="bg_vehicle_fg_plate.jpg")
    assert len(resp.results) == 1
    assert resp.results[0].plate == "RJ43GA2012"
    assert resp.results[0].vehicle_box is None


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_rapidocr_crop_tier_with_two_vehicles(mock_yolo, mock_ocr_cls, sample_image_bytes):
    crop_bus = Image.new("RGB", (50, 50))
    crop_car = Image.new("RGB", (50, 50))
    detection = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="bus",
                box=(0, 0, 50, 50),
                crop=crop_bus,
            ),
            DetectedVehicle(
                vehicle_type="car",
                box=(50, 50, 100, 100),
                crop=crop_car,
            ),
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.side_effect = [
        [{"plate": "MH14AB1234", "state": "Maharashtra", "box": (5, 5, 35, 25)}],
        [],
        [],
    ]

    resp = recognize_plate_image(sample_image_bytes, filename="two_vehicles.jpg")
    assert len(resp.results) == 1
    assert resp.results[0].plate == "MH14AB1234"

    mock_ocr.recognize.side_effect = [
        [{"plate": "MH14AB1234", "state": "Maharashtra", "box": (5, 5, 35, 25)}],
        [],
        [],
    ]
    with patch.object(settings, "ENABLE_MULTI_VEHICLE_OCR", True):
        resp_all = recognize_plate_image(sample_image_bytes, filename="two_vehicles.jpg")
        assert len(resp_all.results) == 1
        assert resp_all.results[0].plate == "MH14AB1234"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_close_up_vehicle_bumper_plate_association(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """Close-up truck: the vehicle box stops above the bumper, so only the full frame sees the plate."""
    dummy_crop = Image.new("RGB", (1265, 534))
    detection = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="truck",
                box=(5, 0, 1270, 534),
                crop=dummy_crop,
            )
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.side_effect = [
        [],  # Pass A: Crop OCR terminates at y=534, bumper not in crop
        [
            {
                "plate": "RJ43GA2012",
                "state": "Rajasthan",
                "box": (471, 728, 840, 816),
            }
        ],  # Pass B: Full-frame OCR finds bumper plate
    ]

    resp = recognize_plate_image(sample_image_bytes, filename="close_up.jpg")
    assert len(resp.results) == 1
    assert resp.results[0].plate == "RJ43GA2012"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_vehicles_detected_one_plated_skips_full_frame(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """When multiple vehicles are detected and at least one has a plate, full-frame OCR is skipped."""
    dummy_crop = Image.new("RGB", (50, 50))
    mock_yolo.return_value = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="truck",
                box=(0, 0, 50, 50),
                crop=dummy_crop,
            ),
            DetectedVehicle(
                vehicle_type="car",
                box=(50, 50, 100, 100),
                crop=dummy_crop,
            ),
        ],
    )
    mock_ocr = mock_ocr_cls.return_value
    # Call 1 (truck crop): plate found; Call 2 (car crop): no plate found
    mock_ocr.recognize.side_effect = [
        [{"plate": "DL01AB1234", "state": "Delhi", "box": (5, 5, 45, 25)}],
        [],
    ]

    # Default ENABLE_MULTI_VEHICLE_OCR=False: early exits after closest vehicle (call_count=1)
    resp = recognize_plate_image(sample_image_bytes, filename="two_vehicles.jpg")
    assert mock_ocr.recognize.call_count == 1
    assert len(resp.results) == 1
    assert resp.results[0].plate == "DL01AB1234"

    # Multi-vehicle OCR: scans both vehicle crops (call_count=2), skips full frame
    mock_ocr.reset_mock()
    mock_ocr.recognize.side_effect = [
        [{"plate": "DL01AB1234", "state": "Delhi", "box": (5, 5, 45, 25)}],
        [],
    ]
    with patch.object(settings, "ENABLE_MULTI_VEHICLE_OCR", True):
        resp_multi = recognize_plate_image(sample_image_bytes, filename="two_vehicles.jpg")
        assert mock_ocr.recognize.call_count == 2
        assert len(resp_multi.results) == 1


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_closest_vehicle_fallback_to_second_closest(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """When closest vehicle has no plate, fall through to next closest vehicle and skip third."""
    dummy_crop = Image.new("RGB", (50, 50))
    mock_yolo.return_value = DetectionResult(
        vehicles=[
            DetectedVehicle(vehicle_type="car", box=(0, 0, 100, 100), crop=dummy_crop),
            DetectedVehicle(vehicle_type="truck", box=(0, 0, 80, 80), crop=dummy_crop),
            DetectedVehicle(vehicle_type="bus", box=(0, 0, 50, 50), crop=dummy_crop),
        ],
    )
    mock_ocr = mock_ocr_cls.return_value
    # Closest (car): no plate; Second closest (truck): valid plate; Third (bus): should NOT be called
    mock_ocr.recognize.side_effect = [
        [],
        [{"plate": "UP16AB1234", "state": "Uttar Pradesh", "box": (5, 5, 45, 25)}],
    ]

    resp = recognize_plate_image(sample_image_bytes, filename="three_vehicles.jpg")
    assert mock_ocr.recognize.call_count == 2
    assert len(resp.results) == 1
    assert resp.results[0].plate == "UP16AB1234"


@pytest.mark.parametrize(
    ("plates", "expected"),
    [
        (["HR39G8733", "HR89G8733"], ["HR39G8733"]),  # 25.jpg: painted copy read with 3->8
        (["HR63D4286", "HR63G4886"], ["HR63D4286"]),  # 41.jpg
        (["DL1MA0230", "DL1HA0230"], ["DL1MA0230"]),  # 53.jpg
        (["RJ43GA2012", "RJ43GA2013"], ["RJ43GA2012", "RJ43GA2013"]),  # fleet trucks: only the number differs
        (["HR39G8733", "UP39G8733"], ["HR39G8733", "UP39G8733"]),  # different states
    ],
)
def test_near_duplicate_plates_from_one_frame_are_merged(plates, expected):
    from app.services.pipeline.helpers import merge_near_duplicates

    results = [PlateResult(plate=p) for p in plates]
    assert [r.plate for r in merge_near_duplicates(results)] == expected


def test_near_duplicates_on_different_vehicles_are_kept():
    from app.services.pipeline.helpers import merge_near_duplicates

    results = [PlateResult(plate="HR39G8733", vehicle_box=(0, 0, 10, 10)), PlateResult(plate="HR89G8733", vehicle_box=(20, 0, 30, 10))]
    assert len(merge_near_duplicates(results)) == 2


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_rapidocr_crop_tier_skips_train_boxes(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """Tier 3 does not read 'train' crops (48.jpg: RJ11ZGC1682); tier 4's full frame reads the plate."""
    mock_yolo.return_value = DetectionResult(
        vehicles=[DetectedVehicle(vehicle_type="train", box=(0, 0, 40, 40), crop=Image.new("RGB", (40, 40)))],
    )
    mock_ocr_cls.return_value.recognize.side_effect = [[{"plate": "RJ11GC1682", "box": (1, 1, 5, 5)}]]
    with (
        patch("app.services.pipeline.orchestrator.FastALPROCREngine.scan_crops", return_value=[]),
        patch("app.services.pipeline.orchestrator.FastALPROCREngine.scan_full_frame", return_value=[]),
    ):
        resp = recognize_plate_image(sample_image_bytes, filename="48.jpg")
    assert [r.plate for r in resp.results] == ["RJ11GC1682"]
    assert resp.results[0].vehicle_box is None  # came from the full frame, the only RapidOCR call
    assert mock_ocr_cls.return_value.recognize.call_count == 1
