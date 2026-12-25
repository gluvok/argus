"""Extract license plates from image using OCR tokens, spatial lines, and candidates."""

from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from app.services.ocr.rapidocr import run_rapidocr_inference
from app.services.ocr.spatial import (
    build_spatial_pairs,
    clean_and_filter_tokens,
    cluster_horizontal_lines,
    collect_candidates,
    suppress_overlapping_candidates,
)
from app.services.plate_rules import PlateRead


def extract_plates(img_pil: Image.Image, engine: Callable[[np.ndarray], Any]) -> list[PlateRead]:
    """Return the Indian plates RapidOCR reads in an image, best first."""
    tokens = clean_and_filter_tokens(run_rapidocr_inference(img_pil, engine))
    lines = cluster_horizontal_lines([t for t in tokens if not t.is_piece])
    candidates = collect_candidates(tokens, lines, build_spatial_pairs(tokens))
    candidates.sort(key=lambda c: (-c.doubt, round(c.confidence, 2), c.y_pos), reverse=True)
    return [PlateRead(c.plate, c.doubt) for c in suppress_overlapping_candidates(candidates)]
