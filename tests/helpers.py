"""Builders shared by several test modules (import these; conftest only holds fixtures)."""

import io
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from PIL import Image


def create_test_jpeg(width: int, height: int, color: tuple[int, int, int] = (100, 100, 100)) -> bytes:
    """Encode a solid-colour RGB JPEG."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def yolo_model(cls: list[int], conf: list[float], xyxy: list[list[int]]) -> MagicMock:
    """A stand-in for the Ultralytics model whose single result holds the given boxes."""
    boxes = MagicMock()
    boxes.__len__.return_value = len(cls)
    boxes.cls.cpu().numpy.return_value = cls
    boxes.conf.cpu().numpy.return_value = conf
    boxes.xyxy.cpu().numpy.return_value = xyxy
    model = MagicMock()
    model.return_value = [SimpleNamespace(boxes=boxes)]
    return model


def rapidocr_engine(txts: list[str], scores: list[float], boxes: Any) -> MagicMock:
    """A stand-in RapidOCR engine returning one fixed result."""
    engine = MagicMock()
    engine.return_value = SimpleNamespace(txts=txts, scores=scores, boxes=boxes)
    return engine
