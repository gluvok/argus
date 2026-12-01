"""Parse raw YOLO output arrays, clamp boxes, and sort vehicles."""

import numpy as np

from app.core import constants as cc
from app.core.bounds import bounded
from app.services.detector import constants as dc
from app.services.detector.geometry import BoundingBox, clamp_box


def _dedup_vehicles(candidates: list[tuple[float, int, str, BoundingBox]]) -> list[tuple[str, BoundingBox]]:
    """Deduplicate overlapping vehicles by confidence and spatial IoU."""
    candidates.sort(key=lambda item: item[0], reverse=True)
    deduped: list[tuple[str, BoundingBox]] = []
    for _, _, v_type, b in candidates:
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
    vehicle_candidates: list[tuple[float, int, str, BoundingBox]] = []
    min_v_area = cc.MIN_VEHICLE_BOX_AREA_RATIO * (width * height)

    for idx, (raw_cls, conf) in enumerate(bounded(list(zip(cls_ids, confs, strict=False)), dc.MAX_DETECTIONS, "detections")):
        cls_id = int(raw_cls)
        raw_b = (int(xyxy[idx][0]), int(xyxy[idx][1]), int(xyxy[idx][2]), int(xyxy[idx][3])) if xyxy is not None and idx < len(xyxy) and len(xyxy[idx]) >= 4 else None
        box = clamp_box(raw_b, width, height)
        if box is None:
            continue
        area = box.area

        if cls_id in dc.VEHICLE_CLASS_NAMES and conf >= vehicle_conf_thresh and area >= min_v_area:
            vehicle_candidates.append((float(conf), area, dc.VEHICLE_CLASS_NAMES[cls_id], box))

    return _dedup_vehicles(vehicle_candidates)


def count_humans(cls_ids: np.ndarray, confs: np.ndarray, conf_thresh: float) -> int:
    """Count person detections at or above the confidence threshold."""
    # Same cap as parse_detections, which already logs when it is exceeded.
    pairs = zip(cls_ids[: dc.MAX_DETECTIONS], confs[: dc.MAX_DETECTIONS], strict=False)
    return sum(1 for raw_cls, conf in pairs if int(raw_cls) == dc.PERSON_CLASS_ID and conf >= conf_thresh)

