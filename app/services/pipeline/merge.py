"""Combine the reads of several tiers without swapping one vehicle's plate for another's."""

from itertools import chain

from app.core.config import settings
from app.schemas import Box, PlateResult
from app.services.plate_rules import edit_distance, is_repeat, is_same_plate


def _has_m_for_n(new: str, old: str) -> bool:
    """Return True if new only differs by an M where old has an N: both engines misread M as N, never N as M."""
    return new.replace("M", "N") == old.replace("M", "N") and new.count("M") > old.count("M")


def _is_better(new: PlateResult, old: PlateResult) -> bool:
    """Less doubt wins, then the longer plate (OCR loses characters at the edges), then the later tier (RapidOCR)."""
    if _has_m_for_n(new.plate, old.plate):
        return True
    if _has_m_for_n(old.plate, new.plate):
        return False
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
        settled = self.settled()
        for result in sorted(results, key=lambda r: r.doubt):
            if result.vehicle_box not in settled:
                found.setdefault(result.vehicle_box, []).append(result)
        for box, plates in found.items():
            lead = self._reads.get(box, plates)[0]
            if agreed := next((r for r in plates if self._is_confirmed(r.plate, lead.plate, engine)), None):
                others = [r for r in plates if not is_same_plate(r.plate, agreed.plate)]
                plates = [agreed.model_copy(update={"doubt": 0}), *others]
            # A car's plate may come twice: from the truck's crop and from its own.
            plates = [r for i, r in enumerate(plates) if not any(is_repeat(r.plate, r.doubt, k.plate) for k in plates[:i])]
            if box is None:
                self._frame.extend(plates)
            if box not in self._reads or _is_better(plates[0], self._reads[box][0]):
                self._reads[box] = plates

    def _is_confirmed(self, plate: str, lead: str, engine: str) -> bool:
        """Return True if another engine read this plate too, it is the leading plate's, and no fuller read of it is known."""
        others = {p for name, plates in self._seen.items() if name != engine for p in plates}
        known = {p for plates in self._seen.values() for p in plates}
        fuller = any(_has_m_for_n(p, plate) or (len(p) > len(plate) and is_same_plate(p, plate)) for p in known)
        return plate in others and is_same_plate(plate, lead) and not fuller

    def _corrected_by_frame(self, plates: list[PlateResult], others: set[str]) -> list[PlateResult]:
        """Let the full frame correct a vehicle's leading plate, but only with another read of that same plate."""
        lead = plates[0]
        rereads = [r for r in self._frame if is_same_plate(r.plate, lead.plate) and _is_better(r, lead)]
        # Two trucks of a fleet can differ by one digit: leave the other one's plate to it.
        rereads = [r for r in rereads if r.plate not in others or len(r.plate) > len(lead.plate)]
        if not rereads:
            return plates
        read = min(rereads, key=lambda r: (r.doubt, -len(r.plate), edit_distance(r.plate, lead.plate)))
        return [read.model_copy(update={"vehicle_box": lead.vehicle_box}), *plates[1:]]

    def settled(self) -> set[Box]:
        """Return the vehicles that need no further reading in multi-vehicle mode: their own crop gave a certain plate."""
        if not settings.ENABLE_MULTI_VEHICLE_OCR:
            return set()
        return {b for b in self._boxes if b in self._reads and self._reads[b][0].doubt == 0}

    def is_complete(self, plateless: set[Box]) -> bool:
        """Return True once the leading vehicle's plate is certain, or that of every vehicle with one in multi-vehicle mode."""
        if self._boxes and settings.ENABLE_MULTI_VEHICLE_OCR:
            return self.settled() | plateless >= set(self._boxes)
        # A clean plate on another vehicle doesn't settle it: the largest one may still be readable by a later tier.
        best = self.best()
        return bool(best) and best[0].doubt == 0 and (not self._boxes or best[0].vehicle_box == self._boxes[0])

    def best(self) -> list[PlateResult]:
        """Return the plates of the leading vehicle (of every vehicle in multi-vehicle mode), else of the full frame."""
        multi, settled = settings.ENABLE_MULTI_VEHICLE_OCR, self.settled()
        read = [b for b in self._boxes if b in self._reads]
        groups = {b: self._reads[b] for b in (read if multi else read[:1])}
        for box, plates in groups.items():
            if box not in settled:
                others = {g[0].plate for b, g in groups.items() if b != box}
                groups[box] = self._corrected_by_frame(plates, others)
        kept: list[PlateResult] = []
        for result in chain.from_iterable(groups.values() or [self._reads.get(None, [])]):
            # Trucks carry their number several times: with one vehicle expected, a near-identical plate is a repeat.
            if not any(k.plate == result.plate if multi else is_same_plate(k.plate, result.plate) for k in kept):
                kept.append(result)
        return kept
