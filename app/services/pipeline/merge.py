"""Combine the reads of several tiers without swapping one vehicle's plate for another's."""

from app.core.config import settings
from app.schemas import PlateResult
from app.services.plate_rules import edit_distance, is_same_plate

type Box = tuple[int, int, int, int]


def _is_better(new: PlateResult, old: PlateResult) -> bool:
    """Less doubt wins, then the longer plate (OCR loses characters at the edges), then the later tier (RapidOCR)."""
    if new.plate != old.plate and new.plate.replace("M", "N") == old.plate.replace("M", "N"):
        return new.plate.count("M") > old.plate.count("M")  # both engines misread M as N, never N as M
    return (new.doubt, -len(new.plate)) <= (old.doubt, -len(old.plate))


class CascadeReads:
    """The best plates so far, per vehicle and for the full frame."""

    def __init__(self, boxes: list[Box]) -> None:
        self._boxes = boxes  # leading vehicle first
        self._reads: dict[Box | None, list[PlateResult]] = {}  # None = full frame
        self._frame: list[PlateResult] = []  # every full-frame read, to correct a vehicle's plate with
        self._seen: dict[str, set[str]] = {}  # engine name -> every plate it read

    def add(self, engine: str, results: list[PlateResult]) -> None:
        """Add a tier's results. A plate that another engine also read is certain: it leads, whatever its doubt was."""
        self._seen.setdefault(engine, set()).update(r.plate for r in results)
        found: dict[Box | None, list[PlateResult]] = {}
        for result in results:
            found.setdefault(result.vehicle_box, []).append(result)
        for box, plates in found.items():
            lead = self._reads.get(box, plates)[0]
            if agreed := next((r for r in plates if self._is_confirmed(r.plate, lead.plate, engine)), None):
                plates = [agreed.model_copy(update={"doubt": 0}), *(r for r in plates if r is not agreed)]
            if box is None:
                self._frame.extend(plates)
            if box not in self._reads or _is_better(plates[0], self._reads[box][0]):
                self._reads[box] = plates

    def _is_confirmed(self, plate: str, lead: str, engine: str) -> bool:
        """Return True if another engine read this plate too, it is the leading plate's, and no longer read of it is known."""
        others = {p for name, plates in self._seen.items() if name != engine for p in plates}
        cut_off = any(len(p) > len(plate) and is_same_plate(p, plate) for plates in self._seen.values() for p in plates)
        return plate in others and is_same_plate(plate, lead) and not cut_off

    def _corrected_by_frame(self, plates: list[PlateResult]) -> list[PlateResult]:
        """Let the full frame correct a vehicle's leading plate, but only with another read of that same plate."""
        lead = plates[0]
        rereads = [r for r in self._frame if is_same_plate(r.plate, lead.plate) and _is_better(r, lead)]
        if not rereads:
            return plates
        read = min(rereads, key=lambda r: (r.doubt, -len(r.plate), edit_distance(r.plate, lead.plate)))
        return [read.model_copy(update={"vehicle_box": lead.vehicle_box}), *plates[1:]]

    def best(self) -> list[PlateResult]:
        """Return the plates of the leading vehicle (of every vehicle in multi-vehicle mode), else of the full frame."""
        groups = [self._corrected_by_frame(self._reads[box]) for box in self._boxes if box in self._reads]
        groups = groups or [self._reads.get(None, [])]
        multi = settings.ENABLE_MULTI_VEHICLE_OCR
        kept: list[PlateResult] = []
        for result in [r for group in (groups if multi else groups[:1]) for r in group]:
            # Trucks carry their number several times: with one vehicle expected, a near-identical plate is a repeat.
            if not any(k.plate == result.plate if multi else is_same_plate(k.plate, result.plate) for k in kept):
                kept.append(result)
        return kept
