"""Input resolution helpers."""

from pathlib import Path

from app.core.exceptions import InvalidImageError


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
