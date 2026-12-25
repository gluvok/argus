"""Upload validation and single-pass decoding into oriented RGB images."""

import io

from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.exceptions import InvalidImageError
from app.services.image_processing.constants import (
    ALLOWED_IMAGE_FORMATS,
    ALLOWED_IMAGE_MIME_TYPES,
)


def _oriented_rgb(img: Image.Image) -> Image.Image:
    """Fully decode an opened image, apply its EXIF orientation, and return it as RGB."""
    img.load()
    transposed = ImageOps.exif_transpose(img)
    return transposed if transposed.mode == "RGB" else transposed.convert("RGB")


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
            fmt = img.format
            if not fmt or fmt.upper() not in ALLOWED_IMAGE_FORMATS:
                allowed = ", ".join(sorted(ALLOWED_IMAGE_FORMATS))
                raise InvalidImageError(f"Unsupported image format '{fmt}'. Allowed formats: {allowed}.")
            return _oriented_rgb(img)
    except Image.DecompressionBombError as exc:
        raise InvalidImageError(f"Image dimensions exceed permitted budget: {exc}") from exc
    except InvalidImageError:
        raise
    except UnidentifiedImageError as exc:
        raise InvalidImageError("Uploaded file is not a valid image.") from exc
    except Exception as exc:
        raise InvalidImageError(f"Uploaded file is not a valid image: {exc}") from exc
