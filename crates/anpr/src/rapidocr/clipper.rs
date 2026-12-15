//! Port of the Clipper 6.4 `ClipperOffset` round-join closed-polygon offset
//! that RapidOCR's `unclip` calls through pyclipper (`JT_ROUND`,
//! `ET_CLOSEDPOLYGON`, default `ArcTolerance = 0.25`).
//!
//! pyclipper converts float input to integers by truncation toward zero and
//! returns integer points, so the result here is integral too. The final
//! Clipper union is omitted: offsetting a convex quad outward yields a simple
//! polygon that the union returns unchanged up to collinear points, which do
//! not affect the minimum-area rectangle computed from it.

use std::f64::consts::PI;

/// Integer point (Clipper `IntPoint`).
pub type IntPoint = [i64; 2];

const DEF_ARC_TOLERANCE: f64 = 0.25;
const NEAR_ZERO: f64 = 1.0e-20;

/// Clipper `Round`: half away from zero.
fn clip_round(v: f64) -> i64 {
    if v < 0.0 {
        (v - 0.5) as i64
    } else {
        (v + 0.5) as i64
    }
}

/// Clipper `Area` (positive for the orientation Clipper calls "true").
fn area(path: &[IntPoint]) -> f64 {
    let n = path.len();
    if n < 3 {
        return 0.0;
    }
    let mut a = 0.0_f64;
    let mut j = n - 1;
    for i in 0..n {
        a += (path[j][0] as f64 + path[i][0] as f64) * (path[j][1] as f64 - path[i][1] as f64);
        j = i;
    }
    -a * 0.5
}

fn unit_normal(p1: IntPoint, p2: IntPoint) -> [f64; 2] {
    if p1 == p2 {
        return [0.0, 0.0];
    }
    let dx = (p2[0] - p1[0]) as f64;
    let dy = (p2[1] - p1[1]) as f64;
    let f = 1.0 / dx.hypot(dy);
    [dy * f, -dx * f]
}

/// `ClipperOffset::AddPath` clean-up: drop trailing points equal to the first
/// and consecutive duplicates. Returns `None` for fewer than three points.
fn clean_path(path: &[IntPoint]) -> Option<Vec<IntPoint>> {
    let mut high = path.len().checked_sub(1)?;
    while high > 0 && path[0] == path[high] {
        high -= 1;
    }
    let mut out = vec![path[0]];
    for &p in &path[1..=high] {
        if out.last() != Some(&p) {
            out.push(p);
        }
    }
    (out.len() >= 3).then_some(out)
}

struct Offsetter<'a> {
    src: &'a [IntPoint],
    normals: Vec<[f64; 2]>,
    delta: f64,
    sin: f64,
    cos: f64,
    steps_per_rad: f64,
    out: Vec<IntPoint>,
}

impl Offsetter<'_> {
    fn push_offset(&mut self, j: usize, n: [f64; 2]) {
        let p = self.src[j];
        self.out.push([
            clip_round(p[0] as f64 + n[0] * self.delta),
            clip_round(p[1] as f64 + n[1] * self.delta),
        ]);
    }

    /// `OffsetPoint`; returns `false` on the near-straight early return, where
    /// Clipper leaves `k` unchanged for the next vertex.
    fn offset_point(&mut self, j: usize, k: usize) -> bool {
        let (nk, nj) = (self.normals[k], self.normals[j]);
        let mut sin_a = nk[0] * nj[1] - nj[0] * nk[1];
        let cos_a = nk[0] * nj[0] + nj[1] * nk[1];
        if (sin_a * self.delta).abs() < 1.0 {
            if cos_a > 0.0 {
                self.push_offset(j, nk);
                return false;
            }
        } else {
            sin_a = sin_a.clamp(-1.0, 1.0);
        }
        if sin_a * self.delta < 0.0 {
            self.push_offset(j, nk);
            self.out.push(self.src[j]);
            self.push_offset(j, nj);
        } else {
            self.do_round(j, nk, nj, sin_a.atan2(cos_a));
        }
        true
    }

    fn do_round(&mut self, j: usize, nk: [f64; 2], nj: [f64; 2], angle: f64) {
        let steps = clip_round(self.steps_per_rad * angle.abs()).max(1);
        let (mut x, mut y) = (nk[0], nk[1]);
        for _ in 0..steps {
            self.push_offset(j, [x, y]);
            let x2 = x;
            x = x * self.cos - self.sin * y;
            y = x2 * self.sin + y * self.cos;
        }
        self.push_offset(j, nj);
    }
}

/// Offset a closed polygon by `delta` with round joins. Input coordinates are
/// truncated toward zero first, exactly as pyclipper does.
#[must_use]
pub fn offset_round_closed(path: &[[f64; 2]], delta: f64) -> Vec<IntPoint> {
    let ints: Vec<IntPoint> = path.iter().map(|p| [p[0] as i64, p[1] as i64]).collect();
    let Some(mut src) = clean_path(&ints) else {
        return Vec::new();
    };
    if area(&src) < 0.0 {
        src.reverse();
    }
    if delta.abs() < NEAR_ZERO {
        return src;
    }
    let arc_tol = if DEF_ARC_TOLERANCE > delta.abs() * DEF_ARC_TOLERANCE {
        delta.abs() * DEF_ARC_TOLERANCE
    } else {
        DEF_ARC_TOLERANCE
    };
    let mut steps = PI / (1.0 - arc_tol / delta.abs()).acos();
    if steps > delta.abs() * PI {
        steps = delta.abs() * PI;
    }
    let n = src.len();
    let normals = (0..n)
        .map(|j| unit_normal(src[j], src[(j + 1) % n]))
        .collect();
    let sin = (2.0 * PI / steps).sin();
    let mut off = Offsetter {
        src: &src,
        normals,
        delta,
        sin: if delta < 0.0 { -sin } else { sin },
        cos: (2.0 * PI / steps).cos(),
        steps_per_rad: steps / (2.0 * PI),
        out: Vec::new(),
    };
    let mut k = n - 1;
    for j in 0..n {
        if off.offset_point(j, k) {
            k = j;
        }
    }
    off.out
}
