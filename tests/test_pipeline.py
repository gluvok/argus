from unittest.mock import patch

from PIL import Image

from app.core.config import settings
from app.core.exceptions import ANPRServiceError
from app.services.pipeline import recognize_plate_image
from app.services.plate_rules import PlateRead
from tests.helpers import detection


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_human_and_vehicle(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = detection((10, 10, 90, 90))
    mock_ocr_cls.return_value.recognize.return_value = [PlateRead("RJ09GA0165", 0)]

    response = recognize_plate_image(sample_image_bytes, filename="car_human.jpg")
    assert [r.plate for r in response.results] == ["RJ09GA0165"]


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_no_vehicle_no_plate(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = detection()
    mock_ocr_cls.return_value.recognize.return_value = []

    response = recognize_plate_image(sample_image_bytes, filename="scenery.jpg")
    assert response.results == []


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_multiple_vehicles_success(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = detection((10, 10, 70, 70), (100, 100, 180, 180))
    mock_ocr_cls.return_value.recognize.side_effect = [[PlateRead("DL01AB1234", 0)], [PlateRead("MH12CD5678", 0)], []]

    with patch.object(settings, "ENABLE_MULTI_VEHICLE_OCR", True):
        response = recognize_plate_image(sample_image_bytes, filename="multi_vehicles.jpg")
    assert [r.plate for r in response.results] == ["DL01AB1234", "MH12CD5678"]


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_vehicle_cropped(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = detection((10, 10, 80, 80))
    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.return_value = [PlateRead("RJ09GA0165", 0)]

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
    mock_yolo.return_value = detection()
    mock_ocr_cls.return_value.recognize.return_value = [PlateRead("DL01AB1234", 0)]

    response = recognize_plate_image(sample_image_bytes, filename="plate_crop.jpg")
    assert [r.plate for r in response.results] == ["DL01AB1234"]


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_rapidocr_error_leaves_an_empty_list(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = detection((0, 0, 50, 50))
    mock_ocr_cls.return_value.recognize.side_effect = ANPRServiceError("OCR model crashed")

    assert recognize_plate_image(sample_image_bytes, filename="error.jpg").results == []


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_unread_vehicle_plate_is_none(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = detection((0, 0, 50, 50))
    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.return_value = []

    resp = recognize_plate_image(sample_image_bytes, filename="no_plate.jpg")
    assert mock_ocr.recognize.call_count == 2
    assert resp.results == []


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_no_vehicle_detected_multiple_plates_fallback(mock_yolo, mock_ocr_cls, sample_image_bytes):
    plates = ["DL01AB1234", "MH12AB1234", "RJ09GA0165"]
    mock_yolo.return_value = detection()
    mock_ocr_cls.return_value.recognize.return_value = [PlateRead(p, 0) for p in plates]

    response = recognize_plate_image(sample_image_bytes, filename="multiple_plates_fallback.jpg")
    assert [r.plate for r in response.results] == plates


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_recognize_single_vehicle_multiple_plates(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = detection((10, 10, 100, 100))
    mock_ocr_cls.return_value.recognize.return_value = [PlateRead("MH12AB1234", 0), PlateRead("MH12CD5678", 0)]

    resp = recognize_plate_image(sample_image_bytes, filename="truck_multi_plate.jpg")
    assert [r.plate for r in resp.results] == ["MH12AB1234", "MH12CD5678"]


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_dual_pass_background_vehicle_and_foreground_plate(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """The truck's crop has no plate (in a close-up the box can stop above the bumper); the full frame shows one outside it."""
    mock_yolo.return_value = detection((0, 0, 40, 40))
    mock_ocr_cls.return_value.recognize.side_effect = [[], [PlateRead("BP2A4904", 0)]]

    resp = recognize_plate_image(sample_image_bytes, filename="bg_vehicle_fg_plate.jpg")
    assert [(r.plate, r.vehicle_box) for r in resp.results] == [("BP2A4904", None)]


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_second_vehicle_without_a_plate_adds_nothing(mock_yolo, mock_ocr_cls, sample_image_bytes):
    mock_yolo.return_value = detection((0, 0, 50, 50), (50, 50, 100, 100))
    for multi in (False, True):
        mock_ocr_cls.return_value.recognize.side_effect = [[PlateRead("MH14AB1234", 0)], [], []]
        with patch.object(settings, "ENABLE_MULTI_VEHICLE_OCR", multi):
            resp = recognize_plate_image(sample_image_bytes, filename="two_wheelers.jpg")
        assert [r.plate for r in resp.results] == ["MH14AB1234"]


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_vehicles_detected_one_plated_skips_full_frame(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """When multiple vehicles are detected and at least one has a plate, full-frame OCR is skipped."""
    mock_yolo.return_value = detection((0, 0, 50, 50), (50, 50, 100, 100))
    mock_ocr = mock_ocr_cls.return_value
    # By default the scan stops at the first vehicle with a plate; multi-vehicle mode scans both crops.
    for multi, calls in ((False, 1), (True, 2)):
        mock_ocr.reset_mock()
        mock_ocr.recognize.side_effect = [[PlateRead("DL01AB1234", 0)], []]
        with patch.object(settings, "ENABLE_MULTI_VEHICLE_OCR", multi):
            resp = recognize_plate_image(sample_image_bytes, filename="two_vehicles.jpg")
        assert mock_ocr.recognize.call_count == calls
        assert [r.plate for r in resp.results] == ["DL01AB1234"]


@patch("app.services.ocr.strategies.rapidocr.PlateRecognizer")
@patch("app.services.pipeline.VehicleDetector.detect")
def test_closest_vehicle_fallback_to_second_closest(mock_yolo, mock_ocr_cls, sample_image_bytes):
    """When closest vehicle has no plate, fall through to next closest vehicle and skip third."""
    mock_yolo.return_value = detection((0, 0, 100, 100), (0, 0, 80, 80), (0, 0, 50, 50))
    mock_ocr = mock_ocr_cls.return_value
    mock_ocr.recognize.side_effect = [[], [PlateRead("UP16AB1234", 0)], []]  # the last one is the full frame

    resp = recognize_plate_image(sample_image_bytes, filename="three_vehicles.jpg")
    assert [c.args[0].size for c in mock_ocr.recognize.call_args_list] == [(100, 100), (80, 80), (100, 100)]
    assert [r.plate for r in resp.results] == ["UP16AB1234"]
