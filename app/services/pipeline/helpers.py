"""Input resolution and result clean-up helpers."""

from pathlib import Path

from app.core.exceptions import InvalidImageError
from app.schemas import PlateResult
from app.services.plate_rules import is_near_duplicate


def _resolve_bytes(image_input: str | bytes) -> bytes:
    """Read polymorphic image input into raw in-memory bytes."""
    if isinstance(image_input, bytes):
        return image_input
    if isinstance(image_input, str):
        try:
            return Path(image_input).read_bytes()
        except Exception as e:
            raise InvalidImageError(f"Failed to read image file '{image_input}': {e}") from e
    raise InvalidImageError(f"Unsupported image input type: {type(image_input).__name__}")


def merge_near_duplicates(results: list[PlateResult]) -> list[PlateResult]:
    """Keep the first of each group of near-duplicate plates from the same vehicle box (or the same full frame).

    Results arrive in rank order, so the first is the engine's best reading (25.jpg: HR39G8733 before HR89G8733).
    """
    kept: list[PlateResult] = []
    for r in results:
        if not any(k.vehicle_box == r.vehicle_box and is_near_duplicate(k.plate, r.plate) for k in kept):
            kept.append(r)
    return kept
