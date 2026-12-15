//! Geometry parsing and centroid calculations for OCR bounding boxes
//! (Python `app/services/ocr/spatial/geometry.py`).

use super::types::{BoxGeometry, RawBox};

fn parse_rect(vals: &[f64]) -> BoxGeometry {
    if vals.len() < 4 || !vals[..4].iter().all(|v| v.is_finite()) {
        return BoxGeometry::default();
    }
    let x1 = vals[0] as i32;
    let y1 = vals[1] as i32;
    let x2 = vals[2] as i32;
    let y2 = vals[3] as i32;
    BoxGeometry {
        cx: Some(f64::from(x1 + x2) / 2.0),
        cy: Some(f64::from(y1 + y2) / 2.0),
        bbox: Some([x1, y1, x2, y2]),
    }
}

fn parse_poly(pts: &[[f64; 2]]) -> BoxGeometry {
    if pts.len() < 4 || !pts.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
        return BoxGeometry::default();
    }
    let n = pts.len() as f64;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in pts {
        sum_x += x;
        sum_y += y;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    BoxGeometry {
        cx: Some(sum_x / n),
        cy: Some(sum_y / n),
        bbox: Some([min_x as i32, min_y as i32, max_x as i32, max_y as i32]),
    }
}

/// Extract `(cx, cy, [x1, y1, x2, y2])` from a RapidOCR rect or polygon.
#[must_use]
pub fn get_box_geometry(raw: Option<RawBox<'_>>) -> BoxGeometry {
    match raw {
        None => BoxGeometry::default(),
        Some(RawBox::Rect(vals)) => parse_rect(vals),
        Some(RawBox::Poly(pts)) => parse_poly(pts),
    }
}

/// Calculate the `(x_center, y_center)` centroid of an OCR bounding box.
#[must_use]
pub fn get_box_centroid(raw: Option<RawBox<'_>>) -> (Option<f64>, Option<f64>) {
    let geom = get_box_geometry(raw);
    (geom.cx, geom.cy)
}
