"""Parse raw YOLO output arrays, clamp boxes, and sort vehicles."""

import numpy as np

from app.core import constants as cc
from app.core.bounds import bounded
from app.services.detector import constants as dc
from app.services.detector.box import BoundingBox
from app.services.detector.geometry import clamp_box


def _dedup_vehicles(candidates: list[tuple[float, str, BoundingBox]]) -> list[tuple[str, BoundingBox]]:
    """Deduplicate overlapping vehicles by confidence and spatial IoU."""
    candidates.sort(key=lambda item: item[0], reverse=True)
    deduped: list[tuple[str, BoundingBox]] = []
    for _, v_type, b in candidates:
        if not any(b.iou(eb) > cc.VEHICLE_IOU_THRESH or eb.contains(b, 0.70) or b.contains(eb, 0.70) for _, eb in deduped):
            deduped.append((v_type, b))
    deduped.sort(key=lambda item: item[1].area, reverse=True)
    return deduped


def parse_detections(
    cls_ids: np.ndarray,
    confs: np.ndarray,
    xyxy: np.ndarray | None,
    width: int,
    height: int,
    vehicle_conf_thresh: float,
) -> list[tuple[str, BoundingBox]]:
    """Parse raw YOLO output arrays, clamp boxes, filter candidates, and sort vehicles."""
    if xyxy is None:
        return []
    vehicle_candidates: list[tuple[float, str, BoundingBox]] = []
    min_v_area = cc.MIN_VEHICLE_BOX_AREA_RATIO * (width * height)

    detections = bounded(list(zip(cls_ids, confs, xyxy, strict=False)), dc.MAX_DETECTIONS, "detections")
    for raw_cls, conf, raw_box in detections:
        v_type = dc.VEHICLE_CLASS_NAMES.get(int(raw_cls))
        if v_type is None or conf < vehicle_conf_thresh:
            continue
        box = clamp_box(tuple(int(v) for v in raw_box[:4]), width, height)
        if box is not None and box.area >= min_v_area:
            vehicle_candidates.append((float(conf), v_type, box))

    return _dedup_vehicles(vehicle_candidates)


def count_humans(cls_ids: np.ndarray, confs: np.ndarray, conf_thresh: float) -> int:
    """Count person detections at or above the confidence threshold."""
    # Same cap as parse_detections, which already logs when it is exceeded.
    pairs = zip(cls_ids[: dc.MAX_DETECTIONS], confs[: dc.MAX_DETECTIONS], strict=False)
    return sum(1 for raw_cls, conf in pairs if int(raw_cls) == dc.PERSON_CLASS_ID and conf >= conf_thresh)
