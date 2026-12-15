//! Quad geometry for DBNet post-processing: convex hull, minimum-area rectangle
//! (`cv2.minAreaRect` + `cv2.boxPoints`) and the two corner orderings RapidOCR uses.

/// A 2-D point `[x, y]` in pixels.
pub type Point2 = [f64; 2];

/// Four corners `[top-left, top-right, bottom-right, bottom-left]`.
pub type Quad = [Point2; 4];

/// Rect corners closer than this to an integer are snapped to it, so exact
/// axis-aligned rects keep integer corners (cv2 returns them exactly).
const SNAP_EPS: f64 = 1e-6;

fn cross(o: Point2, a: Point2, b: Point2) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Monotone-chain convex hull without collinear points (counter-clockwise).
#[must_use]
pub fn convex_hull(points: &[Point2]) -> Vec<Point2> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let mut hull: Vec<Point2> = Vec::with_capacity(pts.len() * 2);
    push_chain(&mut hull, pts.iter().copied(), 2);
    let upper_floor = hull.len() + 1;
    push_chain(&mut hull, pts.iter().rev().skip(1).copied(), upper_floor);
    hull.pop();
    hull
}

/// One monotone chain: pop while the last turn is not strictly left.
fn push_chain(hull: &mut Vec<Point2>, pts: impl Iterator<Item = Point2>, floor: usize) {
    for p in pts {
        while hull.len() >= floor && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
            hull.pop();
        }
        hull.push(p);
    }
}

fn snap(v: f64) -> f64 {
    let r = v.round();
    if (v - r).abs() < SNAP_EPS { r } else { v }
}

/// Bounding rect of `hull` aligned with the edge direction `(ux, uy)`:
/// returns `(area, short side, corners)`.
fn rect_along(hull: &[Point2], ux: f64, uy: f64) -> (f64, f64, Quad) {
    let (vx, vy) = (-uy, ux);
    let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[px, py] in hull {
        let u = px * ux + py * uy;
        let v = px * vx + py * vy;
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let (w, h) = (max_u - min_u, max_v - min_v);
    let corner = |u: f64, v: f64| [snap(u * ux + v * vx), snap(u * uy + v * vy)];
    let corners = [
        corner(min_u, min_v),
        corner(max_u, min_v),
        corner(max_u, max_v),
        corner(min_u, max_v),
    ];
    (w * h, w.min(h), corners)
}

/// Minimum-area enclosing rectangle (rotating calipers over the hull edges).
/// Returns the four corners and the short side, or `None` for degenerate input
/// (fewer than three non-collinear points, where cv2 reports a zero side).
#[must_use]
pub fn min_area_rect(points: &[Point2]) -> Option<(Quad, f64)> {
    let hull = convex_hull(points);
    if hull.len() < 3 {
        return None;
    }
    let mut best: Option<(f64, f64, Quad)> = None;
    for (i, &p0) in hull.iter().enumerate() {
        let p1 = hull[(i + 1) % hull.len()];
        let (dx, dy) = (p1[0] - p0[0], p1[1] - p0[1]);
        let len = dx.hypot(dy);
        if len == 0.0 {
            continue;
        }
        let cand = rect_along(&hull, dx / len, dy / len);
        if best.is_none_or(|b| cand.0 <= b.0) {
            best = Some(cand);
        }
    }
    best.map(|(_, sside, corners)| (corners, sside))
}

/// RapidOCR `get_mini_boxes` corner order: stable sort by x, then pick the
/// upper/lower point of the left and right pairs.
#[must_use]
pub fn mini_box_order(pts: Quad) -> Quad {
    let mut p = pts;
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let (i1, i4) = if p[1][1] > p[0][1] { (0, 1) } else { (1, 0) };
    let (i2, i3) = if p[3][1] > p[2][1] { (2, 3) } else { (3, 2) };
    [p[i1], p[i2], p[i3], p[i4]]
}

/// `DBPostProcess.order_points_clockwise`: stable sort by x, then each side
/// pair by y (stable), giving `[tl, tr, br, bl]`.
#[must_use]
pub fn order_points_clockwise(pts: Quad) -> Quad {
    let mut p = pts;
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let by_y = |a: Point2, b: Point2| if b[1] < a[1] { (b, a) } else { (a, b) };
    let (tl, bl) = by_y(p[0], p[1]);
    let (tr, br) = by_y(p[2], p[3]);
    [tl, tr, br, bl]
}

/// `get_mini_boxes`: min-area rect of `points` in RapidOCR corner order plus
/// its short side.
#[must_use]
pub fn mini_box(points: &[Point2]) -> Option<(Quad, f64)> {
    min_area_rect(points).map(|(corners, sside)| (mini_box_order(corners), sside))
}

/// Shoelace area and perimeter of a closed polygon (shapely `area`, `length`).
#[must_use]
pub fn area_and_perimeter(poly: &[Point2]) -> (f64, f64) {
    let n = poly.len();
    let mut twice_area = 0.0_f64;
    let mut perimeter = 0.0_f64;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        twice_area += a[0] * b[1] - b[0] * a[1];
        perimeter += (b[0] - a[0]).hypot(b[1] - a[1]);
    }
    (twice_area.abs() / 2.0, perimeter)
}
