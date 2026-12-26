"""Polymorphic image input into oriented RGB Pillow images."""

from pathlib import Path

import numpy as np
from PIL import Image

from app.core.exceptions import InvalidImageError
from app.services.image_processing.transformer import decode_image

type ImageInput = str | bytes | Image.Image


def load_rgb(image_input: ImageInput) -> Image.Image:
    """Return a decoded image as RGB; read a file path or raw bytes with the same checks as an upload."""
    if isinstance(image_input, Image.Image):
        return image_input if image_input.mode == "RGB" else image_input.convert("RGB")
    if isinstance(image_input, str):
        try:
            return decode_image(Path(image_input).read_bytes())
        except (OSError, ValueError) as exc:
            raise InvalidImageError(f"Failed to read image file '{image_input}': {exc}") from exc
    if isinstance(image_input, bytes):
        return decode_image(image_input)
    raise InvalidImageError(f"Unsupported image input type: {type(image_input).__name__}")


def make_dummy_frame(height: int, width: int) -> np.ndarray:
    """Create a synthetic blank BGR frame for model pre-warming."""
    return np.zeros((height, width, 3), dtype=np.uint8)
