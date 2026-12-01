from unittest.mock import MagicMock, patch

from PIL import Image

from app.core.config import settings
from app.schemas import DetectedVehicle, DetectionResult
from app.services.pipeline import recognize_plate_image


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
                crop_box=(10, 10, 90, 90),
            )
        ],
    )
    mock_ocr = MagicMock()
    mock_ocr.recognize.return_value = [{"plate": "RJ09GA0165", "state": "Rajasthan"}]
    mock_ocr_cls.return_value = mock_ocr

    response = recognize_plate_image(sample_image_bytes, filename="car_human.jpg")
    assert len(response.results) == 1
    assert response.results[0].plate == "RJ09GA0165"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_no_vehicle_no_plate(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = DetectionResult(
        vehicles=[],
    )
    mock_ocr = MagicMock()
    mock_ocr.recognize.return_value = []
    mock_ocr_cls.return_value = mock_ocr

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
                crop_box=(10, 10, 70, 70),
            ),
            DetectedVehicle(
                vehicle_type="truck",
                box=(100, 100, 180, 180),
                crop=crop_truck,
                crop_box=(100, 100, 180, 180),
            ),
        ],
    )

    mock_ocr = MagicMock()
    mock_ocr.recognize.side_effect = [
        [{"plate": "DL01AB1234", "state": "Delhi", "box": (5, 5, 25, 15)}],
        [{"plate": "MH12CD5678", "state": "Maharashtra", "box": (10, 10, 40, 25)}],
        [],
    ]
    mock_ocr_cls.return_value = mock_ocr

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
                crop_box=(10, 10, 80, 80),
            )
        ],
    )

    mock_ocr = MagicMock()
    mock_ocr.recognize.return_value = [{"plate": "RJ09GA0165", "state": "Rajasthan"}]
    mock_ocr_cls.return_value = mock_ocr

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

    mock_ocr = MagicMock()
    mock_ocr.recognize.return_value = [{"plate": "DL01AB1234", "state": "Delhi"}]
    mock_ocr_cls.return_value = mock_ocr

    response = recognize_plate_image(sample_image_bytes, filename="plate_crop.jpg")
    assert len(response.results) == 1
    assert response.results[0].plate == "DL01AB1234"


def test_resolve_bytes_paths_and_errors(tmp_path, sample_image_bytes):
    import pytest

    from app.core.exceptions import InvalidImageError
    from app.services.pipeline import _resolve_bytes

    valid_file = tmp_path / "valid.jpg"
    valid_file.write_bytes(sample_image_bytes)
    assert _resolve_bytes(str(valid_file)) == sample_image_bytes

    with pytest.raises(InvalidImageError, match="Failed to read image file"):
        _resolve_bytes(str(tmp_path / "does_not_exist.jpg"))

    from typing import Any, cast

    with pytest.raises(InvalidImageError, match="Unsupported image input type"):
        _resolve_bytes(cast(Any, 12345))


def test_validate_plate_results():
    from app.services.pipeline import validate_plate_results

    assert validate_plate_results(None) == []
    assert validate_plate_results("invalid") == []

    results = validate_plate_results([{"plate": 123}, {"plate": "DL01AB1234", "state": "Delhi"}])
    assert len(results) == 1
    assert results[0].plate == "DL01AB1234"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_ocr_crop_fallback_and_error_handling(mock_yolo, mock_ocr_cls, sample_image_bytes):
    from app.core.exceptions import ANPRServiceError

    dummy_crop = Image.new("RGB", (50, 50))
    detection = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="truck",
                box=(0, 0, 50, 50),
                crop=dummy_crop,
                crop_box=(0, 0, 50, 50),
            )
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = MagicMock()
    mock_ocr.recognize.side_effect = [
        [],
        [{"plate": "MH12AB1234", "state": "Maharashtra"}],
    ]
    mock_ocr_cls.return_value = mock_ocr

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
                crop_box=(0, 0, 50, 50),
            )
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = MagicMock()
    mock_ocr.recognize.return_value = []
    mock_ocr_cls.return_value = mock_ocr

    resp = recognize_plate_image(sample_image_bytes, filename="no_plate.jpg")
    assert mock_ocr.recognize.call_count == 2
    assert resp.results == []


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_no_vehicle_detected_multiple_plates_fallback(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = DetectionResult(
        vehicles=[],
    )

    mock_ocr = MagicMock()
    mock_ocr.recognize.return_value = [
        {"plate": "DL01AB1234", "state": "Delhi", "box": (10, 10, 50, 30)},
        {"plate": "MH12AB1234", "state": "Maharashtra", "box": (100, 100, 150, 130)},
        {"plate": "RJ09GA0165", "state": "Rajasthan", "box": (200, 200, 260, 230)},
    ]
    mock_ocr_cls.return_value = mock_ocr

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
                crop_box=(10, 10, 100, 100),
            )
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = MagicMock()
    mock_ocr.recognize.return_value = [
        {"plate": "MH12AB1234", "state": "Maharashtra", "box": (5, 5, 45, 25)},
        {"plate": "MH12CD5678", "state": "Maharashtra", "box": (5, 50, 45, 70)},
    ]
    mock_ocr_cls.return_value = mock_ocr

    resp = recognize_plate_image(sample_image_bytes, filename="truck_multi_plate.jpg")
    assert len(resp.results) == 2
    assert [r.plate for r in resp.results] == ["MH12AB1234", "MH12CD5678"]


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_dual_pass_background_vehicle_and_foreground_plate(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """Test where background truck has no plate, but full-frame finds a plate outside."""
    dummy_crop = Image.new("RGB", (40, 40))
    detection = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="truck",
                box=(0, 0, 40, 40),
                crop=dummy_crop,
                crop_box=(0, 0, 40, 40),
            )
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = MagicMock()
    mock_ocr.recognize.side_effect = [
        [],  # Crop OCR: no plate found on truck
        [{"plate": "BP2A4904", "state": None, "box": (60, 60, 95, 80)}],  # Full frame: plate outside
    ]
    mock_ocr_cls.return_value = mock_ocr

    resp = recognize_plate_image(sample_image_bytes, filename="bg_vehicle_fg_plate.jpg")
    assert len(resp.results) == 1
    # Plate outside vehicle has vehicle_type=None
    assert resp.results[0].plate == "BP2A4904"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_motorcycle_and_bicycle(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """Test detection and recognition support for motorcycle and bicycle."""
    crop_moto = Image.new("RGB", (50, 50))
    crop_bike = Image.new("RGB", (50, 50))
    detection = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="motorcycle",
                box=(0, 0, 50, 50),
                crop=crop_moto,
                crop_box=(0, 0, 50, 50),
            ),
            DetectedVehicle(
                vehicle_type="bicycle",
                box=(50, 50, 100, 100),
                crop=crop_bike,
                crop_box=(50, 50, 100, 100),
            ),
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = MagicMock()
    mock_ocr.recognize.side_effect = [
        [{"plate": "MH14AB1234", "state": "Maharashtra", "box": (5, 5, 35, 25)}],
        [],
        [],
    ]
    mock_ocr_cls.return_value = mock_ocr

    resp = recognize_plate_image(sample_image_bytes, filename="two_wheelers.jpg")
    assert len(resp.results) == 1
    assert resp.results[0].plate == "MH14AB1234"

    mock_ocr.recognize.side_effect = [
        [{"plate": "MH14AB1234", "state": "Maharashtra", "box": (5, 5, 35, 25)}],
        [],
        [],
    ]
    with patch.object(settings, "ENABLE_MULTI_VEHICLE_OCR", True):
        resp_all = recognize_plate_image(sample_image_bytes, filename="two_wheelers.jpg")
        assert len(resp_all.results) == 1
        assert resp_all.results[0].plate == "MH14AB1234" 


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_close_up_vehicle_bumper_plate_association(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """Test close-up vehicle (3.jpg scenario) where box cuts off above bumper but plate aligns in column."""
    dummy_crop = Image.new("RGB", (1265, 534))
    detection = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="truck",
                box=(5, 0, 1270, 534),
                crop=dummy_crop,
                crop_box=(5, 0, 1270, 534),
            )
        ],
    )
    mock_yolo.return_value = detection

    mock_ocr = MagicMock()
    mock_ocr.recognize.side_effect = [
        [],  # Pass A: Crop OCR terminates at y=534, bumper not in crop
        [
            {
                "plate": "BP2A4904",
                "state": "Police / Government Series",
                "box": (471, 728, 840, 816),
            }
        ],  # Pass B: Full-frame OCR finds bumper plate
    ]
    mock_ocr_cls.return_value = mock_ocr

    resp = recognize_plate_image(sample_image_bytes, filename="3.jpg")
    assert len(resp.results) == 1
    assert resp.results[0].plate == "BP2A4904"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_full_frame_ocr_disabled_skips_secondary_pass(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """When crop OCR succeeds, secondary full-frame pass is skipped."""
    dummy_crop = Image.new("RGB", (40, 40))
    mock_yolo.return_value = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="car",
                box=(0, 0, 40, 40),
                crop=dummy_crop,
                crop_box=(0, 0, 40, 40),
            )
        ],
    )
    mock_ocr = MagicMock()
    mock_ocr.recognize.return_value = [{"plate": "KA01AB1234", "state": "Karnataka", "box": (5, 5, 35, 25)}]
    mock_ocr_cls.return_value = mock_ocr

    resp = recognize_plate_image(sample_image_bytes, filename="single_car.jpg")
    assert mock_ocr.recognize.call_count == 1
    assert len(resp.results) == 1
    assert resp.results[0].plate == "KA01AB1234"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_full_frame_ocr_disabled_still_runs_zero_vehicle_fallback(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """When 0 vehicles are detected, fallback full-frame OCR still runs."""
    mock_yolo.return_value = DetectionResult(
        vehicles=[],
    )
    mock_ocr = MagicMock()
    mock_ocr.recognize.return_value = [{"plate": "KA01AB1234", "state": "Karnataka", "box": (5, 5, 35, 25)}]
    mock_ocr_cls.return_value = mock_ocr

    resp = recognize_plate_image(sample_image_bytes, filename="bumper_only.jpg")
    assert mock_ocr.recognize.call_count == 1
    assert len(resp.results) == 1
    assert resp.results[0].plate == "KA01AB1234"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_vehicles_detected_none_plated_triggers_full_frame_fallback(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """When vehicles are detected and none have plates on crop, full-frame OCR fallback triggers."""
    dummy_crop = Image.new("RGB", (60, 60))
    mock_yolo.return_value = DetectionResult(
        vehicles=[
            DetectedVehicle(
                vehicle_type="truck",
                box=(10, 10, 80, 80),
                crop=dummy_crop,
                crop_box=(10, 10, 80, 80),
            )
        ],
    )
    mock_ocr = MagicMock()
    # Call 1 (crop): no plate found; Call 2 (full-frame fallback): plate found
    mock_ocr.recognize.side_effect = [
        [],
        [{"plate": "DL01AB1234", "state": "Delhi", "box": (20, 20, 70, 40)}],
    ]
    mock_ocr_cls.return_value = mock_ocr

    resp = recognize_plate_image(sample_image_bytes, filename="truck_fallback.jpg")
    assert mock_ocr.recognize.call_count == 2
    assert len(resp.results) == 1
    assert resp.results[0].plate == "DL01AB1234"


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
                crop_box=(0, 0, 50, 50),
            ),
            DetectedVehicle(
                vehicle_type="car",
                box=(50, 50, 100, 100),
                crop=dummy_crop,
                crop_box=(50, 50, 100, 100),
            ),
        ],
    )
    mock_ocr = MagicMock()
    # Call 1 (truck crop): plate found; Call 2 (car crop): no plate found
    mock_ocr.recognize.side_effect = [
        [{"plate": "DL01AB1234", "state": "Delhi", "box": (5, 5, 45, 25)}],
        [],
    ]
    mock_ocr_cls.return_value = mock_ocr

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
            DetectedVehicle(vehicle_type="car", box=(0, 0, 100, 100), crop=dummy_crop, crop_box=(0, 0, 100, 100)),
            DetectedVehicle(vehicle_type="truck", box=(0, 0, 80, 80), crop=dummy_crop, crop_box=(0, 0, 80, 80)),
            DetectedVehicle(vehicle_type="bus", box=(0, 0, 50, 50), crop=dummy_crop, crop_box=(0, 0, 50, 50)),
        ],
    )
    mock_ocr = MagicMock()
    # Closest (car): no plate; Second closest (truck): valid plate; Third (bus): should NOT be called
    mock_ocr.recognize.side_effect = [
        [],
        [{"plate": "UP16AB1234", "state": "Uttar Pradesh", "box": (5, 5, 45, 25)}],
    ]
    mock_ocr_cls.return_value = mock_ocr

    resp = recognize_plate_image(sample_image_bytes, filename="three_vehicles.jpg")
    assert mock_ocr.recognize.call_count == 2
    assert len(resp.results) == 1
    assert resp.results[0].plate == "UP16AB1234"


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_unplated_vehicle_returns_empty_results(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """Verify that unplated vehicles produce empty results list."""
    crop = Image.new("RGB", (30, 30))
    mock_yolo.return_value = DetectionResult(
        vehicles=[
            DetectedVehicle(vehicle_type="bus", box=(0, 0, 30, 30), crop=crop, crop_box=(0, 0, 30, 30)),
        ],
    )
    mock_ocr = MagicMock()
    mock_ocr.recognize.return_value = []
    mock_ocr_cls.return_value = mock_ocr

    resp = recognize_plate_image(sample_image_bytes, filename="bus.jpg")
    assert resp.results == []


@patch("app.services.ocr.strategies.FastALPROCREngine.scan_crops")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_human_count_present_on_tier1_hit(mock_detect, mock_scan_crops, sample_image_bytes):
    from app.schemas import PlateResult

    car = DetectedVehicle(vehicle_type="car", box=(10, 10, 90, 90), crop=Image.new("RGB", (80, 80)), crop_box=(10, 10, 90, 90))
    mock_detect.return_value = DetectionResult(vehicles=[car], human_count=2)
    mock_scan_crops.return_value = [PlateResult(plate="RJ09GA0165", vehicle_box=(10, 10, 90, 90))]

    resp = recognize_plate_image(sample_image_bytes, filename="tier1.jpg")
    assert resp.results[0].plate == "RJ09GA0165"
    assert resp.human_count == 2


@patch("app.services.ocr.strategies.RapidOCREngine.scan_full_frame", return_value=[])
@patch("app.services.ocr.strategies.FastALPROCREngine.scan_full_frame", return_value=[])
@patch("app.services.pipeline.VehicleDetector.detect")
def test_human_count_present_when_no_plate(mock_detect, _fast, _rapid, sample_image_bytes):
    mock_detect.return_value = DetectionResult(vehicles=[], human_count=1)

    resp = recognize_plate_image(sample_image_bytes, filename="nobody_plate.jpg")
    assert resp.results == []
    assert resp.human_count == 1

