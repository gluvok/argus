"""Vehicle license plate recognition REST routes."""

from typing import Annotated

from asyncer import asyncify
from fastapi import APIRouter, File, UploadFile

from app.api.dependencies import InferenceSemaphore
from app.core import constants
from app.core.exceptions import InvalidImageError
from app.schemas import RecognitionResponse
from app.services.image_processing import decode_image
from app.services.pipeline import recognize_plate_image

router = APIRouter(tags=["Recognition"])


@router.post("/recognize", summary="Recognize Vehicle License Plate")
async def recognize_plate(
    file: Annotated[UploadFile, File(description="Image file (JPEG, PNG, WebP, BMP)")],
    semaphore: InferenceSemaphore,
) -> RecognitionResponse:
    """Read the Indian number plates in an uploaded image and count the people in it."""
    if file.size and file.size > constants.MAX_UPLOAD_BYTES:
        raise InvalidImageError(f"Uploaded file is too large, the limit is {constants.MAX_UPLOAD_BYTES / 1_000_000:g} MB.")
    async with semaphore:
        image_bytes = await file.read()  # in here, so that waiting requests don't hold their files in memory
        rgb_image = await asyncify(decode_image)(image_bytes, file.content_type)
        return await asyncify(recognize_plate_image)(
            rgb_image,
            filename=file.filename or "image.jpg",
        )
