//! DBNet text detection: `DetPreProcess`, `DBPostProcess` (threshold, 2x2
//! dilation, contours, min-area boxes, `box_score_fast`, pyclipper unclip,
//! scaling, `filter_det_res`) and `TextDetector.sorted_boxes`.

use image::{GrayImage, Luma, RgbImage};
use imageproc::contours::find_contours;
use ndarray::{Array4, ArrayView2, ArrayView4, s};

use super::clipper::offset_round_closed;
use super::config::{DetConfig, LimitType};
use super::error::RapidOcrError;
use super::geometry::{Point2, Quad, area_and_perimeter, mini_box, order_points_clockwise};
use super::mask::fill_poly;
use super::preprocess::{checked_dims, round_to_32};
use crate::imgops::resize_linear_rgb;

const BOX_SORT_Y_THRESHOLD: f64 = 10.0;
/// `DBPostProcess` drops unclipped boxes whose short side is below `min_size + 2`.
const UNCLIP_MIN_SIZE_MARGIN: f64 = 2.0;
/// `filter_det_res` drops boxes whose integer width or height is at most this.
const MIN_RECT_SIDE: i32 = 3;

fn det_ratio(w: u32, h: u32, cfg: &DetConfig) -> f64 {
    let limit = f64::from(cfg.limit_side_len);
    match cfg.limit_type {
        LimitType::Max if w.max(h) > cfg.limit_side_len => limit / f64::from(w.max(h)),
        LimitType::Min if w.min(h) < cfg.limit_side_len => limit / f64::from(w.min(h)),
        _ => 1.0,
    }
}

/// `DetPreProcess`: resize to multiples of 32 and normalize into an NCHW
/// tensor. Returns `None` when the target size is empty (RapidOCR then
/// reports no detections), `InvalidShape` when it exceeds
/// [`MAX_STAGE_PIXELS`](super::preprocess::MAX_STAGE_PIXELS).
pub fn det_preprocess(
    img: &RgbImage,
    cfg: &DetConfig,
) -> Result<Option<Array4<f32>>, RapidOcrError> {
    let (w, h) = img.dimensions();
    let ratio = det_ratio(w, h, cfg);
    let rh = round_to_32((f64::from(h) * ratio) as u64);
    let rw = round_to_32((f64::from(w) * ratio) as u64);
    if rw == 0 || rh == 0 {
        return Ok(None);
    }
    let (rw, rh) = checked_dims("det resize", rw, rh, 1)?;
    let resized = resize_linear_rgb(img, rw, rh)?;
    let mut tensor = Array4::<f32>::zeros((1, 3, rh as usize, rw as usize));
    let scale = (1.0_f64 / 255.0) as f32;
    for (x, y, px) in resized.enumerate_pixels() {
        for c in 0..3 {
            let v = f64::from(f32::from(px[c]) * scale);
            let norm = (v - f64::from(cfg.mean[c])) / f64::from(cfg.std[c]);
            tensor[[0, c, y as usize, x as usize]] = norm as f32;
        }
    }
    Ok(Some(tensor))
}

/// Binarize at `thresh`, then `cv2.dilate` with a 2x2 kernel (anchor at the
/// kernel centre, so each pixel takes the max of itself and its up/left
/// neighbours).
fn bitmap(map: ArrayView2<'_, f32>, cfg: &DetConfig) -> GrayImage {
    let (h, w) = map.dim();
    let mut out = GrayImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let on = if cfg.use_dilation {
                let (y0, x0) = (y.saturating_sub(1), x.saturating_sub(1));
                (y0..=y).any(|yy| (x0..=x).any(|xx| map[[yy, xx]] > cfg.thresh))
            } else {
                map[[y, x]] > cfg.thresh
            };
            if on {
                out.put_pixel(x as u32, y as u32, Luma([255]));
            }
        }
    }
    out
}

/// Integer bounds `(lo, hi)` of one coordinate of `rect`, floor/ceil then
/// clamped to `[0, n - 1]`.
fn bounds(rect: &Quad, axis: usize, n: usize) -> (i64, i64) {
    let lo = rect.iter().map(|p| p[axis]).fold(f64::INFINITY, f64::min);
    let hi = rect
        .iter()
        .map(|p| p[axis])
        .fold(f64::NEG_INFINITY, f64::max);
    let max = n as i64 - 1;
    (
        (lo.floor() as i64).clamp(0, max),
        (hi.ceil() as i64).clamp(0, max),
    )
}

/// `box_score_fast`: mean probability inside the filled box polygon.
fn box_score_fast(pred: ArrayView2<'_, f32>, rect: &Quad) -> f64 {
    let (xmin, xmax) = bounds(rect, 0, pred.ncols());
    let (ymin, ymax) = bounds(rect, 1, pred.nrows());
    let poly: Vec<[i64; 2]> = rect
        .iter()
        .map(|p| [(p[0] - xmin as f64) as i64, (p[1] - ymin as f64) as i64])
        .collect();
    let mw = (xmax - xmin + 1) as usize;
    let mask = fill_poly(&poly, mw, (ymax - ymin + 1) as usize);
    let (mut sum, mut count) = (0.0_f64, 0_usize);
    for (i, _) in mask.data.iter().enumerate().filter(|(_, on)| **on) {
        let (y, x) = (ymin as usize + i / mw, xmin as usize + i % mw);
        sum += f64::from(pred[[y, x]]);
        count += 1;
    }
    if count == 0 { 0.0 } else { sum / count as f64 }
}

/// `DBPostProcess.unclip` + second `get_mini_boxes`.
fn unclip(rect: &Quad, unclip_ratio: f64) -> Option<(Quad, f64)> {
    let (area, perimeter) = area_and_perimeter(rect);
    if perimeter <= 0.0 {
        return None;
    }
    let expanded = offset_round_closed(rect, area * unclip_ratio / perimeter);
    let pts: Vec<Point2> = expanded
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64])
        .collect();
    mini_box(&pts)
}

/// Scale a box from bitmap to destination pixels in `f32` like numpy, round
/// half to even and clip to `[0, dest]`.
fn scale_box(b: &Quad, map_w: usize, map_h: usize, dest_w: u32, dest_h: u32) -> Quad {
    let scale = |v: f64, from: usize, to: u32| {
        let to = to as f32;
        f64::from(
            ((v as f32) / (from as f32) * to)
                .round_ties_even()
                .clamp(0.0, to),
        )
    };
    b.map(|[x, y]| [scale(x, map_w, dest_w), scale(y, map_h, dest_h)])
}

/// `np.linalg.norm` of a float32 difference, truncated to `int`.
fn int_side(a: Point2, b: Point2) -> i32 {
    let (dx, dy) = ((a[0] - b[0]) as f32, (a[1] - b[1]) as f32);
    (dx * dx + dy * dy).sqrt() as i32
}

/// `filter_det_res` for one box: clockwise order, clip to the image, size check.
fn filter_box(b: Quad, dest_w: u32, dest_h: u32) -> Option<Quad> {
    let max_x = f64::from(dest_w.saturating_sub(1));
    let max_y = f64::from(dest_h.saturating_sub(1));
    let clipped = order_points_clockwise(b)
        .map(|[x, y]| [x.clamp(0.0, max_x).trunc(), y.clamp(0.0, max_y).trunc()]);
    let big_enough = int_side(clipped[0], clipped[1]) > MIN_RECT_SIDE
        && int_side(clipped[0], clipped[3]) > MIN_RECT_SIDE;
    big_enough.then_some(clipped)
}

fn process_contour(
    points: &[Point2],
    pred: ArrayView2<'_, f32>,
    dest: (u32, u32),
    cfg: &DetConfig,
) -> Option<Quad> {
    let (rect, sside) = mini_box(points)?;
    if sside < cfg.min_size || cfg.box_thresh > box_score_fast(pred, &rect) {
        return None;
    }
    let (expanded, sside) = unclip(&rect, cfg.unclip_ratio)?;
    if sside < cfg.min_size + UNCLIP_MIN_SIZE_MARGIN {
        return None;
    }
    let scaled = scale_box(&expanded, pred.ncols(), pred.nrows(), dest.0, dest.1);
    filter_box(scaled, dest.0, dest.1)
}

/// `DBPostProcess` on a `(1, 1, H, W)` probability map: quads in destination
/// (`dest_w x dest_h`) pixels, before `sorted_boxes`.
#[must_use]
pub fn db_postprocess(
    pred: ArrayView4<'_, f32>,
    dest_w: u32,
    dest_h: u32,
    cfg: &DetConfig,
) -> Vec<Quad> {
    if pred.shape().contains(&0) {
        return Vec::new();
    }
    let map = pred.slice(s![0, 0, .., ..]);
    find_contours::<i32>(&bitmap(map, cfg))
        .iter()
        .take(cfg.max_candidates)
        .filter_map(|c| {
            let pts: Vec<Point2> = c
                .points
                .iter()
                .map(|p| [f64::from(p.x), f64::from(p.y)])
                .collect();
            process_contour(&pts, map, (dest_w, dest_h), cfg)
        })
        .collect()
}

/// `TextDetector.sorted_boxes`: stable sort by top-left y, start a new line
/// where the y gap to the previous box is at least 10 px, then order each
/// line left to right (stable).
#[must_use]
pub fn sorted_boxes(boxes: &[Quad]) -> Vec<Quad> {
    let mut by_y = boxes.to_vec();
    by_y.sort_by(|a, b| a[0][1].total_cmp(&b[0][1]));
    let mut line = 0_usize;
    let mut keyed: Vec<(usize, Quad)> = Vec::with_capacity(by_y.len());
    for (i, b) in by_y.iter().enumerate() {
        if i > 0 && b[0][1] - by_y[i - 1][0][1] >= BOX_SORT_Y_THRESHOLD {
            line += 1;
        }
        keyed.push((line, *b));
    }
    keyed.sort_by(|(la, a), (lb, b)| la.cmp(lb).then_with(|| a[0][0].total_cmp(&b[0][0])));
    keyed.into_iter().map(|(_, b)| b).collect()
}
