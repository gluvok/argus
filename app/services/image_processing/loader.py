"""Polymorphic image decoding into oriented RGB Pillow images."""

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.core.exceptions import InvalidImageError

type ImageInput = str | bytes | Image.Image | np.ndarray

_TO_RGB = {1: cv2.COLOR_GRAY2RGB, 3: cv2.COLOR_BGR2RGB, 4: cv2.COLOR_BGRA2RGB}


def _from_ndarray(arr: np.ndarray) -> Image.Image:
    """Convert an OpenCV-style (grey, BGR or BGRA) array to an RGB image."""
    channels = 1 if arr.ndim == 2 else arr.shape[2]
    return Image.fromarray(cv2.cvtColor(arr, _TO_RGB[channels]))


def oriented_rgb(img: Image.Image) -> Image.Image:
    """Fully decode an opened image, apply its EXIF orientation, and return it as RGB."""
    img.load()
    transposed = ImageOps.exif_transpose(img)
    return transposed if transposed.mode == "RGB" else transposed.convert("RGB")


def load_rgb(image_input: ImageInput) -> Image.Image:
    """Decode polymorphic image input into an oriented PIL RGB image."""
    if isinstance(image_input, Image.Image):
        return image_input if image_input.mode == "RGB" else image_input.convert("RGB")

    if isinstance(image_input, np.ndarray):
        return _from_ndarray(image_input)

    try:
        with io.BytesIO(image_input) if isinstance(image_input, bytes) else open(image_input, "rb") as fh, Image.open(fh) as img:
            return oriented_rgb(img)
    except Image.DecompressionBombError as exc:
        raise InvalidImageError(f"Image dimensions exceed permitted budget: {exc}") from exc
    except Exception as exc:
        raise InvalidImageError(f"Could not decode uploaded image: {exc}") from exc


def make_dummy_frame(height: int, width: int) -> np.ndarray:
    """Create a synthetic blank BGR frame for model pre-warming."""
    return np.zeros((height, width, 3), dtype=np.uint8)
