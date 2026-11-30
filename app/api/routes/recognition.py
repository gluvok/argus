"""Vehicle license plate recognition REST routes."""

import io
from typing import Annotated

from asyncer import asyncify
from fastapi import APIRouter, File, UploadFile
from PIL import Image, ImageOps

from app.api.dependencies import InferenceSemaphore
from app.core.exceptions import InvalidImageError
from app.schemas import RecognitionResponse
from app.services.image_processing.constants import (
    ALLOWED_IMAGE_FORMATS,
    ALLOWED_IMAGE_MIME_TYPES,
)
from app.services.pipeline import recognize_plate_image

router = APIRouter(tags=["Recognition"])


def _decode_and_validate_upload(image_bytes: bytes, content_type: str | None = None) -> Image.Image:
    """Validate content type, format, and decode uploaded bytes into an RGB PIL image once."""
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
            img.load()
            transposed = ImageOps.exif_transpose(img)
            return transposed if transposed.mode == "RGB" else transposed.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise InvalidImageError(f"Image dimensions exceed permitted budget: {exc}") from exc
    except InvalidImageError:
        raise
    except Exception as exc:
        raise InvalidImageError(f"Uploaded file is not a valid image: {exc}") from exc


@router.post("/recognize", summary="Recognize Vehicle License Plate")
async def recognize_plate(
    file: Annotated[UploadFile, File(description="Image file (JPEG, PNG, WebP, BMP)")],
    semaphore: InferenceSemaphore,
) -> RecognitionResponse:
    """Process an uploaded vehicle image through the 4-Tier Cascaded ANPR Pipeline."""
    image_bytes = await file.read()
    rgb_image = await asyncify(_decode_and_validate_upload)(image_bytes, file.content_type)
    async with semaphore:
        return await asyncify(recognize_plate_image)(
            rgb_image,
            filename=file.filename or "image.jpg",
        )
