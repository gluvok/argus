from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from app.core import constants
from app.core.exceptions import InvalidImageError
from app.services.detector import VehicleDetector
from app.services.image_processing import decode_image, load_rgb
from app.services.plate_rules import normalize_candidate_strings
from tests.helpers import yolo_model


@patch("app.services.detector.VehicleDetector.get_model")
def test_yolo_filter_detection_flow(mock_get_model, sample_image_bytes):
    mock_get_model.return_value = yolo_model([2], [0.85], [[10, 10, 50, 50]])

    result = VehicleDetector().detect(sample_image_bytes)
    assert len(result.vehicles) == 1
    assert result.vehicles[0].vehicle_type == "car"
    assert result.vehicles[0].box == (10, 10, 50, 50)
    assert result.vehicles[0].crop is not None


@patch("app.services.detector.VehicleDetector.get_model")
def test_yolo_detector_human_outside(mock_get_model, sample_image_bytes):
    mock_get_model.return_value = mock_model = yolo_model([0, 2], [0.85, 0.90], [[5, 5, 15, 15], [20, 20, 90, 90]])

    res = VehicleDetector().detect(sample_image_bytes)
    assert len(res.vehicles) == 1
    assert res.human_count == 1
    # The model's own confidence floor must not sit above either threshold.
    assert mock_model.call_args.kwargs["conf"] == min(constants.VEHICLE_CONF_THRESH, constants.HUMAN_CONF_THRESH)


@patch("app.services.detector.VehicleDetector.get_model")
def test_yolo_detector_no_vehicles(mock_get_model, sample_image_bytes):
    mock_get_model.return_value = yolo_model([], [], [])

    res = VehicleDetector().detect(sample_image_bytes)
    assert len(res.vehicles) == 0


@patch("app.services.detector.VehicleDetector.get_model")
def test_yolo_detector_multiple_vehicles(mock_get_model, sample_image_bytes):
    mock_get_model.return_value = yolo_model([2, 7], [0.85, 0.90], [[10, 10, 50, 50], [50, 50, 90, 90]])

    res = VehicleDetector().detect(sample_image_bytes)
    assert len(res.vehicles) == 2
    assert {v.vehicle_type for v in res.vehicles} == {"car", "truck"}
    assert res.human_count == 0


def test_normalize_candidate_strings_corrects_state_prefix():
    assert "WB12AB1234" in normalize_candidate_strings("W812AB1234")
    assert "RJ14GJ4976" in normalize_candidate_strings("RT14G34976")
    assert "RJ09GA0165" in normalize_candidate_strings("RJ09GA0165")


@patch("app.services.detector.VehicleDetector.get_model")
def test_yolo_empty_boxes(mock_get_model, sample_image_bytes):
    mock_get_model.return_value = MagicMock(return_value=[SimpleNamespace(boxes=None)])

    result = VehicleDetector().detect(sample_image_bytes)
    assert len(result.vehicles) == 0
    assert result.human_count == 0


@patch("app.services.detector.VehicleDetector.get_model")
def test_yolo_unclamped_degenerate_box_skipped(mock_get_model, sample_image_bytes):
    mock_get_model.return_value = yolo_model([2], [0.9], [[10, 10, 12, 12]])

    result = VehicleDetector().detect(sample_image_bytes)
    assert len(result.vehicles) == 0


def test_decode_image_rejects_gif_and_decompression_bombs(sample_gif_bytes):
    with pytest.raises(InvalidImageError, match="Unsupported image format"):
        decode_image(sample_gif_bytes)

    with (
        patch("PIL.Image.open", side_effect=Image.DecompressionBombError("Bomb detected")),
        pytest.raises(InvalidImageError, match="Image dimensions exceed permitted budget"),
    ):
        decode_image(b"dummy")


def test_load_rgb_grayscale_and_file_paths(tmp_path, sample_image_bytes):
    gray_arr = np.zeros((30, 30), dtype=np.uint8)
    img_gray = load_rgb(gray_arr)
    assert img_gray.size == (30, 30)
    assert img_gray.mode == "RGB"

    file_path = tmp_path / "test_img.jpg"
    file_path.write_bytes(sample_image_bytes)
    img_file = load_rgb(str(file_path))
    assert img_file.size == (100, 100)

    with pytest.raises(InvalidImageError, match="Could not decode uploaded image"):
        load_rgb(str(tmp_path / "nonexistent.jpg"))

    with (
        patch("PIL.Image.open", side_effect=Image.DecompressionBombError("Bomb")),
        pytest.raises(InvalidImageError, match="Image dimensions exceed permitted budget"),
    ):
        load_rgb(str(file_path))
