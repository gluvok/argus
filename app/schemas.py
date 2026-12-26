"""Domain models, internal dataclasses, and thin API response schemas for Argus ANPR."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

# (x1, y1, x2, y2) in pixels. Not a `type` statement: pydantic would then add a named schema to the API.
Box = tuple[int, int, int, int]


@dataclass(slots=True, frozen=True)
class OCRToken:
    text: str
    score: float
    cx: float
    cy: float
    box: Box
    is_piece: bool = False  # one word of a longer OCR text that is itself a token


@dataclass(slots=True)
class PlateCandidate:
    plate: str
    doubt: int
    confidence: float
    y_pos: float
    box: Box


@dataclass(slots=True)
class DetectedVehicle:
    vehicle_type: str
    box: Box
    crop: Image.Image


@dataclass(slots=True)
class DetectionResult:
    vehicles: list[DetectedVehicle] = field(default_factory=list)
    human_count: int = 0


class PlateResult(BaseModel):
    plate: str = Field(description="Normalized Indian vehicle registration number (raw text if matches_format is false)")
    vehicle_box: Box | None = Field(default=None, description="Vehicle box coordinates")
    execution_time_ms: float = Field(default=0.0, description="Processing duration in milliseconds")
    matches_format: bool = Field(
        default=True, description="False: the text matches no known Indian plate format and plate holds it exactly as read"
    )
    doubt: int = Field(default=0, exclude=True)  # internal: how far the plate is from the OCR text (PlateRead.doubt)


class RecognitionResponse(BaseModel):
    results: list[PlateResult] = Field(default_factory=list, description="Plate result items")
    human_count: int = Field(default=0, description="Number of people detected in the frame")
    execution_time_ms: float = Field(description="Processing duration in milliseconds")


class APIErrorResponse(BaseModel):
    success: bool = False
    status_code: int
    message: str
    error_type: str
    details: Any = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
