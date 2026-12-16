//! `cv2.fillPoly(mask, pts, 1)` with integer vertices, `LINE_8`, shift 0:
//! every edge is drawn with OpenCV's 8-connected `LineIterator`, then each
//! scanline is filled between consecutive active edges (16-bit fixed point,
//! left end rounded up, right end rounded down). Used by `box_score_fast`.

const XY_SHIFT: i64 = 16;
const XY_ONE: i64 = 1 << XY_SHIFT;

/// Binary row-major mask of `width x height`.
pub struct Mask {
    pub width: usize,
    pub height: usize,
    pub data: Vec<bool>,
}

impl Mask {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![false; width * height],
        }
    }

    fn set(&mut self, x: i64, y: i64) {
        if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
            self.data[y as usize * self.width + x as usize] = true;
        }
    }

    fn hline(&mut self, y: i64, x1: i64, x2: i64) {
        let w = self.width as i64;
        if y < 0 || y >= self.height as i64 || x1 >= w || x2 < 0 {
            return;
        }
        for x in x1.max(0)..=x2.min(w - 1) {
            self.set(x, y);
        }
    }

    /// OpenCV `LineIterator` (8-connectivity, left to right).
    fn line(&mut self, p1: [i64; 2], p2: [i64; 2]) {
        let (mut start, mut dx, mut dy) = (p1, p2[0] - p1[0], p2[1] - p1[1]);
        if dx < 0 {
            dx = -dx;
            dy = -dy;
            start = p2;
        }
        let step_y = if dy < 0 { -1 } else { 1 };
        dy = dy.abs();
        let vert = dy > dx;
        let (major, minor) = if vert { (dy, dx) } else { (dx, dy) };
        let mut err = major - 2 * minor;
        let [mut x, mut y] = start;
        for _ in 0..=major {
            self.set(x, y);
            let diag = err < 0;
            err += -2 * minor + if diag { 2 * major } else { 0 };
            if vert {
                y += step_y;
                x += i64::from(diag);
            } else {
                x += 1;
                y += if diag { step_y } else { 0 };
            }
        }
    }
}

struct Edge {
    y0: i64,
    y1: i64,
    x: i64,
    dx: i64,
}

fn collect_edges(poly: &[[i64; 2]]) -> Vec<Edge> {
    let n = poly.len();
    (0..n)
        .filter_map(|i| {
            let (a, b) = (poly[(i + n - 1) % n], poly[i]);
            if a[1] == b[1] {
                return None;
            }
            let (top, bottom) = if a[1] < b[1] { (a, b) } else { (b, a) };
            let dx = ((b[0] - a[0]) << XY_SHIFT) / (b[1] - a[1]);
            Some(Edge {
                y0: top[1],
                y1: bottom[1],
                x: top[0] << XY_SHIFT,
                dx,
            })
        })
        .collect()
}

/// Rasterize a closed integer polygon into a `width x height` mask.
#[must_use]
pub fn fill_poly(poly: &[[i64; 2]], width: usize, height: usize) -> Mask {
    let mut mask = Mask::new(width, height);
    let n = poly.len();
    for i in 0..n {
        mask.line(poly[(i + n - 1) % n], poly[i]);
    }
    let edges = collect_edges(poly);
    if edges.len() < 2 {
        return mask;
    }
    let y_min = edges.iter().map(|e| e.y0).min().unwrap_or(0).max(0);
    let y_max = edges
        .iter()
        .map(|e| e.y1)
        .max()
        .unwrap_or(0)
        .min(height as i64);
    let mut xs: Vec<i64> = Vec::with_capacity(edges.len());
    for y in y_min..y_max {
        xs.clear();
        xs.extend(
            edges
                .iter()
                .filter(|e| e.y0 <= y && y < e.y1)
                .map(|e| e.x + (y - e.y0) * e.dx),
        );
        xs.sort_unstable();
        for pair in xs.as_chunks::<2>().0 {
            mask.hline(y, (pair[0] + XY_ONE - 1) >> XY_SHIFT, pair[1] >> XY_SHIFT);
        }
    }
    mask
}
