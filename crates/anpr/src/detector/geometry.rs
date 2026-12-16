//! Bounding box coordinate validation, clamping, and containment math.

use super::DetectorError;
use super::bbox::BoundingBox;
use super::constants::MIN_CROP_EDGE_PX;

/// Clamp an `(x1, y1, x2, y2)` bounding box to valid `[0, width] x [0, height]`
/// pixel coordinates, repairing swapped corners and rejecting sub-minimum crops.
pub fn clamp_box(
    coords: [i32; 4],
    width: i32,
    height: i32,
) -> Result<Option<BoundingBox>, DetectorError> {
    if width <= 0 || height <= 0 {
        return Err(DetectorError::InvalidDimensions { width, height });
    }
    let [mut x1, mut y1, mut x2, mut y2] = coords;
    if x2 < x1 {
        std::mem::swap(&mut x1, &mut x2);
    }
    if y2 < y1 {
        std::mem::swap(&mut y1, &mut y2);
    }
    x1 = x1.clamp(0, width);
    y1 = y1.clamp(0, height);
    x2 = x2.clamp(0, width);
    y2 = y2.clamp(0, height);

    if x2 - x1 < MIN_CROP_EDGE_PX || y2 - y1 < MIN_CROP_EDGE_PX {
        return Ok(None);
    }
    Ok(Some(BoundingBox::new(x1, y1, x2, y2)))
}

/// Truncate floating-point `(x1, y1, x2, y2)` coordinates toward zero (matching
/// Python `int(v)`) and clamp to image bounds, rejecting non-finite inputs.
pub fn clamp_box_f32(
    coords: [f32; 4],
    width: i32,
    height: i32,
) -> Result<Option<BoundingBox>, DetectorError> {
    if width <= 0 || height <= 0 {
        return Err(DetectorError::InvalidDimensions { width, height });
    }
    if !coords.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }
    let truncated = coords.map(|v| {
        let t = f64::from(v).trunc();
        t.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
    });
    clamp_box(truncated, width, height)
}

/// Check whether `inner` is predominantly contained inside `outer`.
#[must_use]
pub fn is_contained(inner: BoundingBox, outer: BoundingBox, threshold: f64) -> bool {
    outer.contains(inner, threshold)
}

/// Compute Intersection-over-Union (IoU) between two bounding boxes.
#[must_use]
pub fn box_iou(a: BoundingBox, b: BoundingBox) -> f64 {
    a.iou(b)
}
