"""Spatial Non-Maximum Suppression (NMS) for license plate candidates."""

from app.schemas import PlateCandidate
from app.services.detector.box import BoundingBox
from app.services.plate_rules import is_repeat


def _is_candidate_overlapping(cand: PlateCandidate, sel: PlateCandidate) -> bool:
    """Check if candidate spatially overlaps or duplicates an already selected plate."""
    if is_repeat(cand.plate, cand.doubt, sel.plate):
        return True
    cb, sb = BoundingBox(*cand.box), BoundingBox(*sel.box)
    return cb.iou(sb) > 0.15 or sb.contains(cb, 0.60) or cb.contains(sb, 0.60)


def suppress_overlapping_candidates(candidates: list[PlateCandidate]) -> list[PlateCandidate]:
    """Select non-overlapping plate candidates using greedy Spatial NMS."""
    selected: list[PlateCandidate] = []
    for cand in candidates:
        if not any(_is_candidate_overlapping(cand, sel) for sel in selected):
            selected.append(cand)
    return selected
