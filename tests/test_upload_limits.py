"""
Tests for payload budgets, pixel caps, and image decode validation.
"""

import pytest

from app.core.exceptions import InvalidImageError
from app.services.image_processing import decode_image
from app.services.pipeline import recognize_plate_image
from tests.conftest import create_test_jpeg as _jpeg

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
