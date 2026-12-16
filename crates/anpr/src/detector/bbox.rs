//! Immutable `(x1, y1, x2, y2)` pixel bounding box geometry.

/// Axis-aligned pixel bounding box `(x1, y1, x2, y2)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BoundingBox {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

impl BoundingBox {
    /// Construct a bounding box from pixel coordinates.
    #[must_use]
    pub const fn new(x1: i32, y1: i32, x2: i32, y2: i32) -> Self {
        Self { x1, y1, x2, y2 }
    }

    /// Pixel area, clamped at zero for degenerate boxes.
    #[must_use]
    pub fn area(self) -> i64 {
        let w = i64::from(self.x2).saturating_sub(i64::from(self.x1)).max(0);
        let h = i64::from(self.y2).saturating_sub(i64::from(self.y1)).max(0);
        w.saturating_mul(h)
    }

    fn intersection(self, other: Self) -> i64 {
        let iw = i64::from(self.x2.min(other.x2)).saturating_sub(i64::from(self.x1.max(other.x1)));
        let ih = i64::from(self.y2.min(other.y2)).saturating_sub(i64::from(self.y1.max(other.y1)));
        if iw > 0 && ih > 0 {
            iw.saturating_mul(ih)
        } else {
            0
        }
    }

    /// Return `true` when at least `threshold` of `other`'s area lies inside `self`.
    #[must_use]
    pub fn contains(self, other: Self, threshold: f64) -> bool {
        let inter = self.intersection(other);
        if inter == 0 {
            return false;
        }
        let other_area = other.area().max(1);
        (inter as f64 / other_area as f64) >= threshold
    }

    /// Intersection-over-Union (IoU) between `self` and `other`.
    #[must_use]
    pub fn iou(self, other: Self) -> f64 {
        let inter = self.intersection(other);
        if inter == 0 {
            return 0.0;
        }
        let union = self
            .area()
            .saturating_add(other.area())
            .saturating_sub(inter);
        inter as f64 / union.max(1) as f64
    }

    /// Return `[x1, y1, x2, y2]` as a fixed array.
    #[must_use]
    pub const fn as_array(self) -> [i32; 4] {
        [self.x1, self.y1, self.x2, self.y2]
    }
}
