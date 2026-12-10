from typing import Self


class BoundingBox(tuple[int, int, int, int]):
    """Immutable Rich Value Object encapsulating (x1, y1, x2, y2) bounding box geometry."""

    def __new__(cls, x1: int, y1: int, x2: int, y2: int) -> Self:
        return super().__new__(cls, (int(x1), int(y1), int(x2), int(y2)))

    @property
    def x1(self) -> int:
        return self[0]

    @property
    def y1(self) -> int:
        return self[1]

    @property
    def x2(self) -> int:
        return self[2]

    @property
    def y2(self) -> int:
        return self[3]

    @property
    def area(self) -> int:
        return max(0, self[2] - self[0]) * max(0, self[3] - self[1])

    def _intersection(self, other: tuple[int, int, int, int]) -> int:
        iw = min(self[2], other[2]) - max(self[0], other[0])
        ih = min(self[3], other[3]) - max(self[1], other[1])
        return iw * ih if iw > 0 and ih > 0 else 0

    def contains(self, other: tuple[int, int, int, int], threshold: float = 0.80) -> bool:
        if not (inter := self._intersection(other)):
            return False
        other_area = max(1, (other[2] - other[0]) * (other[3] - other[1]))
        return (inter / other_area) >= threshold

    def iou(self, other: tuple[int, int, int, int]) -> float:
        if not (inter := self._intersection(other)):
            return 0.0
        union = self.area + max(0, other[2] - other[0]) * max(0, other[3] - other[1]) - inter
        return inter / max(1, union)
