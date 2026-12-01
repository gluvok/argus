"""Domain models, internal dataclasses, and thin API response schemas for Argus ANPR."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


@dataclass(slots=True, frozen=True)
class OCRToken:
    text: str
    score: float
    cx: float | None = None
    cy: float | None = None
    box: tuple[int, int, int, int] | None = None


@dataclass(slots=True)
class PlateCandidate:
    y_pos: float
    rank: int
    info: dict[str, Any]
    confidence: float = 0.0
    box: tuple[int, int, int, int] | None = None


@dataclass(slots=True)
class DetectedVehicle:
    vehicle_type: str
    box: tuple[int, int, int, int]
    crop: Any = None
    crop_box: tuple[int, int, int, int] | None = None


@dataclass(slots=True)
class DetectionResult:
    vehicles: list[DetectedVehicle] = field(default_factory=list)
    human_count: int = 0


class PlateResult(BaseModel):
    plate: str = Field(description="Normalized Indian vehicle registration number")
    vehicle_box: tuple[int, int, int, int] | None = Field(default=None, description="Vehicle box coordinates")
    execution_time_ms: float = Field(default=0.0, description="Processing duration in milliseconds")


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
