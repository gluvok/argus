"""
Tests for payload budgets, pixel caps, and image decode validation.
"""

from unittest.mock import MagicMock, patch

import pytest

from app.core import constants
from app.core.exceptions import InvalidImageError
from app.services.image_processing import decode_image
from app.services.pipeline import recognize_plate_image
from tests.helpers import create_test_jpeg as _jpeg

# --------------------------------------------------------------------------
# Upload validation
# --------------------------------------------------------------------------


def test_empty_upload_is_rejected():
    with pytest.raises(InvalidImageError):
        recognize_plate_image(b"", filename="empty.jpg")


# --------------------------------------------------------------------------
# Image decode & resolution
# --------------------------------------------------------------------------


def test_full_resolution_image_is_not_modified():
    """1920x1080 (camera native resolution) must pass through without any modification."""
    from PIL import Image

    out = decode_image(_jpeg(1920, 1080))
    assert isinstance(out, Image.Image)
    assert out.size == (1920, 1080)


def test_small_image_is_not_upscaled():
    from PIL import Image

    out = decode_image(_jpeg(320, 240))
    assert isinstance(out, Image.Image)
    assert out.size == (320, 240)


def test_undecodable_bytes_raise_invalid_image():
    with pytest.raises(InvalidImageError) as exc_info:
        decode_image(b"this is not an image")
    # The message goes to the client: no object repr or memory address.
    assert "BytesIO" not in exc_info.value.message
    assert "0x" not in exc_info.value.message


def test_multi_picture_jpeg_is_accepted():
    """Cameras that embed a second picture produce JPEGs Pillow reports as MPO."""
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "red").save(buf, format="MPO", save_all=True, append_images=[Image.new("RGB", (64, 48), "blue")])
    out = decode_image(buf.getvalue(), "image/jpeg")
    assert out.mode == "RGB"
    assert out.size == (64, 48)


def test_image_above_the_pixel_limit_is_refused_before_it_is_decoded(monkeypatch):
    """A 160 KB PNG of 13000 x 13000 pixels decodes to 500 MB."""
    from PIL.JpegImagePlugin import JpegImageFile

    monkeypatch.setattr("app.core.constants.MAX_IMAGE_PIXELS", 200 * 100)
    assert decode_image(_jpeg(200, 100)).size == (200, 100)
    monkeypatch.setattr(JpegImageFile, "load", lambda _: pytest.fail("decoded"))
    with pytest.raises(InvalidImageError, match="201 x 100"):
        decode_image(_jpeg(201, 100))


def test_pixel_limit_fits_phone_and_camera_photos():
    assert 5712 * 4284 <= constants.MAX_IMAGE_PIXELS < 50_000_000


def test_oversized_upload_is_refused_unread(client, sample_image_bytes, monkeypatch):
    """Reading it would put all of it in memory."""
    from starlette.datastructures import UploadFile

    monkeypatch.setattr("app.core.constants.MAX_UPLOAD_BYTES", len(sample_image_bytes) - 1)
    monkeypatch.setattr(UploadFile, "read", MagicMock(side_effect=AssertionError("the file was read")))
    response = client.post("/recognize", files={"file": ("big.jpg", sample_image_bytes, "image/jpeg")})
    assert response.status_code == 400
    assert response.json()["error_type"] == "InvalidImageError"
    assert "too large" in response.json()["message"]


def test_uploads_are_read_only_when_it_is_their_turn(client, sample_image_bytes):
    """Waiting requests must not hold their files in memory."""
    from starlette.datastructures import UploadFile

    semaphore, read, locked = client.app.state.inference_semaphore, UploadFile.read, []

    async def spy(self, size=-1):
        locked.append(semaphore._value)
        return await read(self, size)

    with patch.object(UploadFile, "read", spy):
        assert client.post("/recognize", files={"file": ("a.jpg", sample_image_bytes, "image/jpeg")}).status_code == 200
    assert locked[-1] == constants.MAX_CONCURRENT_INFERENCES - 1
