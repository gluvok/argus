"""Upload validation and single-pass decoding into oriented RGB images."""

import io

from PIL import Image, ImageOps, UnidentifiedImageError

from app.core import constants
from app.core.exceptions import InvalidImageError
from app.services.image_processing.constants import (
    ALLOWED_IMAGE_FORMATS,
    ALLOWED_IMAGE_MIME_TYPES,
)


def _oriented_rgb(img: Image.Image) -> Image.Image:
    """Fully decode an opened image, apply its EXIF orientation, and return it as RGB."""
    ImageOps.exif_transpose(img, in_place=True)
    return img if img.mode == "RGB" else img.convert("RGB")


def decode_image(image_bytes: bytes, content_type: str | None = None) -> Image.Image:
    """Validate content type and format, then decode uploaded bytes into an RGB PIL image once."""
    if content_type:
        clean_type = content_type.split(";")[0].strip().lower()
        if clean_type != "application/octet-stream" and clean_type not in ALLOWED_IMAGE_MIME_TYPES:
            raise InvalidImageError(
                f"Unsupported content type '{content_type}'. Allowed types: image/jpeg, image/png, image/webp, image/bmp."
            )

    if not image_bytes:
        raise InvalidImageError("Uploaded image file is empty.")

    try:
        with io.BytesIO(image_bytes) as buf, Image.open(buf) as img:
            if img.format not in ALLOWED_IMAGE_FORMATS:
                allowed = ", ".join(sorted(ALLOWED_IMAGE_FORMATS))
                raise InvalidImageError(f"Unsupported image format '{img.format}'. Allowed formats: {allowed}.")
            if img.width * img.height > constants.MAX_IMAGE_PIXELS:
                limit = constants.MAX_IMAGE_PIXELS / 1_000_000
                raise InvalidImageError(f"Image is too large: {img.width} x {img.height}, the limit is {limit:g} megapixels.")
            return _oriented_rgb(img)
    except Image.DecompressionBombError as exc:
        raise InvalidImageError(f"Image dimensions exceed permitted budget: {exc}") from exc
    except InvalidImageError:
        raise
    except UnidentifiedImageError as exc:
        raise InvalidImageError("Uploaded file is not a valid image.") from exc
    except Exception as exc:
        raise InvalidImageError(f"Uploaded file is not a valid image: {exc}") from exc
