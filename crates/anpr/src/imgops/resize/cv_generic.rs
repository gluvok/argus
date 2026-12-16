//! OpenCV's own `resizeGeneric_` for 8-bit images (`imgproc/src/resize.cpp`, 5.1.0).
//!
//! Reached for every `INTER_CUBIC` call and for `INTER_LINEAR` calls that neither KleidiCV nor
//! carotene accept. Coordinates and weights follow `cv::hal::resize`: the source position is
//! `(float)((dx + 0.5) * scale - 0.5)` computed in double, weights are `cvRound(c * 2048)`.
//! `interpolateCubic` is evaluated with the multiply-adds GCC contracts into fused FMAs on
//! aarch64. The horizontal pass is exact integer arithmetic. The vertical cubic pass runs
//! `VResizeCubicVec_32s8u` (fused float multiply-adds, round half to even) on every full group
//! of 8 output elements of a row and the exact integer `FixedPtCast` on the remainder, which is
//! why a channel-permuted copy of an image can resize differently.

use super::ResizeRequest;

const COEF_SCALE: f32 = 2048.0;
const CUBIC_A: f32 = -0.75;
const CUBIC_VEC_LANES: usize = 8;
const FIXED_SHIFT: i32 = 22;
const FIXED_ROUND: i32 = 1 << (FIXED_SHIFT - 1);
/// `1.f / (INTER_RESIZE_COEF_SCALE * INTER_RESIZE_COEF_SCALE)`.
const CUBIC_VEC_SCALE: f32 = 1.0 / (2048.0 * 2048.0);

/// Source index and fixed-point weights of one destination coordinate.
#[derive(Clone, Copy)]
struct Tap<const K: usize> {
    start: i64,
    weights: [i32; K],
}

fn source_position(d: usize, scale: f64) -> (i64, f32) {
    let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
    let s = f.floor();
    (s as i64, f - s)
}

fn to_fixed(c: f32) -> i32 {
    (c * COEF_SCALE)
        .round_ties_even()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i32
}

/// `interpolateCubic` with the FMA contractions of the aarch64 GCC build.
fn cubic_coeffs(x: f32) -> [f32; 4] {
    let a = CUBIC_A;
    let x1 = x + 1.0;
    let c0 = a
        .mul_add(x1, -5.0 * a)
        .mul_add(x1, 8.0 * a)
        .mul_add(x1, -4.0 * a);
    let t1 = (a + 2.0).mul_add(x, -(a + 3.0));
    let c1 = (t1 * x).mul_add(x, 1.0);
    let omx = 1.0 - x;
    let t2 = (a + 2.0).mul_add(omx, -(a + 3.0));
    let c2 = (t2 * omx).mul_add(omx, 1.0);
    let c3 = 1.0 - c0 - c1 - c2;
    [c0, c1, c2, c3]
}

fn linear_taps(src_len: usize, dst_len: usize, scale: f64, clamp: bool) -> Vec<Tap<2>> {
    let last = src_len as i64 - 1;
    (0..dst_len)
        .map(|d| {
            let (mut s, mut f) = source_position(d, scale);
            if clamp && s < 0 {
                (s, f) = (0, 0.0);
            }
            if clamp && s >= last {
                (s, f) = (last, 0.0);
            }
            Tap {
                start: s,
                weights: [to_fixed(1.0 - f), to_fixed(f)],
            }
        })
        .collect()
}

/// Cubic taps start one pixel left of `floor(fx)`; borders are clamped when reading.
fn cubic_taps(dst_len: usize, scale: f64) -> Vec<Tap<4>> {
    (0..dst_len)
        .map(|d| {
            let (s, f) = source_position(d, scale);
            Tap {
                start: s - 1,
                weights: cubic_coeffs(f).map(to_fixed),
            }
        })
        .collect()
}

fn clamp_index(i: i64, len: usize) -> usize {
    i.clamp(0, len as i64 - 1) as usize
}

/// Horizontal pass of one source row into `i32` sums (`HResizeLinear` / `HResizeFilterK`).
fn hpass<const K: usize>(row: &[u8], req: &ResizeRequest, taps: &[Tap<K>], out: &mut [i32]) {
    let ch = req.ch;
    for (dx, tap) in taps.iter().enumerate() {
        let idx: [usize; K] = std::array::from_fn(|k| clamp_index(tap.start + k as i64, req.w));
        for c in 0..ch {
            out[dx * ch + c] = idx.iter().zip(tap.weights).fold(0_i32, |acc, (&i, w)| {
                acc.wrapping_add(i32::from(row[i * ch + c]).wrapping_mul(w))
            });
        }
    }
}

/// Caches horizontally resized source rows; the vertical taps visit them in order.
struct RowCache<'a, const K: usize> {
    src: &'a [u8],
    req: &'a ResizeRequest,
    taps: Vec<Tap<K>>,
    rows: Vec<(usize, Vec<i32>)>,
}

impl<'a, const K: usize> RowCache<'a, K> {
    fn new(src: &'a [u8], req: &'a ResizeRequest, taps: Vec<Tap<K>>) -> Self {
        Self {
            src,
            req,
            taps,
            rows: Vec::with_capacity(K + 1),
        }
    }

    fn row(&mut self, sy: usize) -> Vec<i32> {
        if let Some((_, r)) = self.rows.iter().find(|(y, _)| *y == sy) {
            return r.clone();
        }
        let stride = self.req.w * self.req.ch;
        let mut out = vec![0_i32; self.req.dw * self.req.ch];
        hpass(
            &self.src[sy * stride..(sy + 1) * stride],
            self.req,
            &self.taps,
            &mut out,
        );
        if self.rows.len() > K {
            self.rows.remove(0);
        }
        self.rows.push((sy, out.clone()));
        out
    }
}

/// `VResizeLinear<uchar, int, short, ...>`: `>> 4`, `mul_hi`, then `(x + 2) >> 2`.
fn vpass_linear(r0: &[i32], r1: &[i32], beta: [i32; 2], out: &mut [u8]) {
    for ((o, &a), &b) in out.iter_mut().zip(r0).zip(r1) {
        let v = ((beta[0] * (a >> 4)) >> 16) + ((beta[1] * (b >> 4)) >> 16);
        *o = ((v + 2) >> 2).clamp(0, 255) as u8;
    }
}

fn cubic_vec_lane(s: [i32; 4], b: [f32; 4]) -> u8 {
    let t = (s[3] as f32) * b[3];
    let t = (s[2] as f32).mul_add(b[2], t);
    let t = (s[1] as f32).mul_add(b[1], t);
    let t = (s[0] as f32).mul_add(b[0], t);
    t.round_ties_even().clamp(0.0, 255.0) as u8
}

fn cubic_fixed_lane(s: [i32; 4], beta: [i32; 4]) -> u8 {
    let sum = s.iter().zip(beta).fold(FIXED_ROUND, |acc, (&v, b)| {
        acc.wrapping_add(v.wrapping_mul(b))
    });
    (sum >> FIXED_SHIFT).clamp(0, 255) as u8
}

/// `VResizeCubic` with `VResizeCubicVec_32s8u` on full groups of 8 elements.
fn vpass_cubic(rows: [&[i32]; 4], beta: [i32; 4], out: &mut [u8]) {
    let vec_end = out.len() - out.len() % CUBIC_VEC_LANES;
    let bf = beta.map(|b| b as f32 * CUBIC_VEC_SCALE);
    for (x, o) in out.iter_mut().enumerate() {
        let s = [rows[0][x], rows[1][x], rows[2][x], rows[3][x]];
        *o = if x < vec_end {
            cubic_vec_lane(s, bf)
        } else {
            cubic_fixed_lane(s, beta)
        };
    }
}

/// OpenCV generic `INTER_LINEAR` on 8-bit data.
pub(super) fn linear(src: &[u8], req: &ResizeRequest) -> Vec<u8> {
    let x_taps = linear_taps(req.w, req.dw, 1.0 / req.inv_x, true);
    let y_taps = linear_taps(req.h, req.dh, 1.0 / req.inv_y, false);
    let mut cache = RowCache::new(src, req, x_taps);
    let row_len = req.dw * req.ch;
    let mut out = vec![0_u8; req.dh * row_len];
    for (dst_row, tap) in out.chunks_exact_mut(row_len).zip(&y_taps) {
        let r0 = cache.row(clamp_index(tap.start, req.h));
        let r1 = cache.row(clamp_index(tap.start + 1, req.h));
        vpass_linear(&r0, &r1, tap.weights, dst_row);
    }
    out
}

/// OpenCV generic `INTER_CUBIC` (`a = -0.75`) on 8-bit data.
pub(super) fn cubic(src: &[u8], req: &ResizeRequest) -> Vec<u8> {
    let x_taps = cubic_taps(req.dw, 1.0 / req.inv_x);
    let y_taps = cubic_taps(req.dh, 1.0 / req.inv_y);
    let mut cache = RowCache::new(src, req, x_taps);
    let row_len = req.dw * req.ch;
    let mut out = vec![0_u8; req.dh * row_len];
    for (dst_row, tap) in out.chunks_exact_mut(row_len).zip(&y_taps) {
        let rows: [Vec<i32>; 4] =
            std::array::from_fn(|k| cache.row(clamp_index(tap.start + k as i64, req.h)));
        vpass_cubic(
            [&rows[0], &rows[1], &rows[2], &rows[3]],
            tap.weights,
            dst_row,
        );
    }
    out
}

/// `cv::hal::resize` turns `INTER_LINEAR` into `INTER_AREA` when both scales are exactly 2
/// (`|scale - cvRound(scale)| < DBL_EPSILON`). Only reached after both HALs declined, which
/// in practice means `fx = fy = 0.5` on an odd side.
pub(super) fn is_area_half(req: &ResizeRequest) -> bool {
    [1.0 / req.inv_x, 1.0 / req.inv_y].iter().all(|&scale| {
        let rounded = scale.round_ties_even();
        (scale - rounded).abs() < f64::EPSILON && rounded == 2.0
    })
}

/// Sum and pixel count of the 2x2 block at `(dx, dy)`, clipped to the image.
fn area_block(src: &[u8], req: &ResizeRequest, dx: usize, dy: usize, c: usize) -> (i32, i32) {
    let (mut sum, mut count) = (0, 0);
    for y in 2 * dy..(2 * dy + 2).min(req.h) {
        for x in 2 * dx..(2 * dx + 2).min(req.w) {
            sum += i32::from(src[(y * req.w + x) * req.ch + c]);
            count += 1;
        }
    }
    (sum, count)
}

/// `resizeAreaFast_` with scale 2: full blocks `(sum + 2) >> 2` (`ResizeAreaFastVec` fast mode
/// for 1, 3 and 4 channels, `saturate_cast(sum * 0.25f)` otherwise); blocks clipped by an odd
/// last row or column `saturate_cast<uchar>((float)sum / count)`, rounding half to even.
pub(super) fn area_half(src: &[u8], req: &ResizeRequest) -> Vec<u8> {
    let fast = matches!(req.ch, 1 | 3 | 4);
    let full_cols = req.w / 2;
    let mut out = vec![0_u8; req.dw * req.dh * req.ch];
    for (i, o) in out.iter_mut().enumerate() {
        let (dy, dx, c) = (i / (req.dw * req.ch), (i / req.ch) % req.dw, i % req.ch);
        let (sum, count) = area_block(src, req, dx, dy, c);
        let full = 2 * dy + 2 <= req.h && dx < full_cols;
        let value = match (full, fast) {
            (true, true) => (sum + 2) >> 2,
            (true, false) => (sum as f32 * 0.25).round_ties_even() as i32,
            (false, _) => (sum as f32 / count as f32).round_ties_even() as i32,
        };
        *o = value.clamp(0, 255) as u8;
    }
    out
}
