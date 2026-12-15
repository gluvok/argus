//! OpenCV-compatible Contrast Limited Adaptive Histogram Equalization (CLAHE).

use image::GrayImage;

use super::error::{ImgOpsError, saturate_u8_f32};

const HIST_BINS: usize = 256;

#[inline]
fn border_reflect_101(idx: usize, len: usize) -> usize {
    if len <= 1 || idx < len {
        return idx.min(len.saturating_sub(1));
    }
    let period = 2 * (len - 1);
    let m = idx % period;
    if m < len { m } else { period - m }
}

fn build_tile_lut(
    hist: &mut [usize; HIST_BINS],
    clip_limit: usize,
    lut_scale: f32,
) -> [u8; HIST_BINS] {
    if clip_limit > 0 {
        let mut clipped = 0_usize;
        for bin in hist.iter_mut() {
            if *bin > clip_limit {
                clipped += *bin - clip_limit;
                *bin = clip_limit;
            }
        }
        let redist_batch = clipped / HIST_BINS;
        let mut residual = clipped - redist_batch * HIST_BINS;
        for bin in hist.iter_mut() {
            *bin += redist_batch;
        }
        if let Some(raw_step) = HIST_BINS.checked_div(residual) {
            let step = raw_step.max(1);
            let mut idx = 0_usize;
            while idx < HIST_BINS && residual > 0 {
                hist[idx] += 1;
                idx += step;
                residual -= 1;
            }
        }
    }
    let mut lut = [0_u8; HIST_BINS];
    let mut sum = 0_usize;
    for (i, &count) in hist.iter().enumerate() {
        sum += count;
        lut[i] = saturate_u8_f32(sum as f32 * lut_scale);
    }
    lut
}

fn compute_luts(
    src: &[u8],
    src_dims: (usize, usize),
    tiles: (usize, usize),
    tile_dims: (usize, usize),
    clip_limit_bins: usize,
) -> Vec<[u8; HIST_BINS]> {
    let (src_w, src_h) = src_dims;
    let (tiles_x, tiles_y) = tiles;
    let (tile_w, tile_h) = tile_dims;
    let lut_scale = 255.0_f32 / (tile_w * tile_h) as f32;
    let mut luts = Vec::with_capacity(tiles_x * tiles_y);
    for ty in 0..tiles_y {
        let y0 = ty * tile_h;
        for tx in 0..tiles_x {
            let x0 = tx * tile_w;
            let mut hist = [0_usize; HIST_BINS];
            for dy in 0..tile_h {
                let sy = border_reflect_101(y0 + dy, src_h);
                let row = &src[sy * src_w..(sy + 1) * src_w];
                for dx in 0..tile_w {
                    let sx = border_reflect_101(x0 + dx, src_w);
                    hist[usize::from(row[sx])] += 1;
                }
            }
            luts.push(build_tile_lut(&mut hist, clip_limit_bins, lut_scale));
        }
    }
    luts
}

#[derive(Clone, Copy)]
struct AxisInterp {
    i0: usize,
    i1: usize,
    w0: f32,
    w1: f32,
}

fn build_axis_interp(len: usize, tile_len: usize, num_tiles: usize) -> Vec<AxisInterp> {
    let inv_tile = 1.0_f32 / tile_len as f32;
    let max_tile = num_tiles as i32 - 1;
    (0..len)
        .map(|pos| {
            let f = (pos as f32).mul_add(inv_tile, -0.5_f32);
            let i1_raw = f.floor() as i32;
            let w1 = f - i1_raw as f32;
            let w0 = 1.0_f32 - w1;
            let i0 = i1_raw.clamp(0, max_tile) as usize;
            let i1 = (i1_raw + 1).clamp(0, max_tile) as usize;
            AxisInterp { i0, i1, w0, w1 }
        })
        .collect()
}

/// Applies OpenCV-compatible CLAHE (`clipLimit`, `tileGridSize`) to a grayscale image.
pub fn clahe(
    src: &GrayImage,
    clip_limit: f64,
    tiles: (usize, usize),
) -> Result<GrayImage, ImgOpsError> {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let (tiles_x, tiles_y) = tiles;
    if w == 0 || h == 0 {
        return Err(ImgOpsError::InvalidDimensions {
            width: src.width(),
            height: src.height(),
            channels: 1,
        });
    }
    if !clip_limit.is_finite() || clip_limit < 0.0 || tiles_x == 0 || tiles_y == 0 {
        return Err(ImgOpsError::InvalidClaheParams {
            clip_limit,
            tiles_x,
            tiles_y,
        });
    }
    let (ext_w, ext_h) = if w.is_multiple_of(tiles_x) && h.is_multiple_of(tiles_y) {
        (w, h)
    } else {
        (w + (tiles_x - w % tiles_x), h + (tiles_y - h % tiles_y))
    };
    let (tile_w, tile_h) = (ext_w / tiles_x, ext_h / tiles_y);
    let clip_bins = if clip_limit > 0.0 {
        ((clip_limit * (tile_w * tile_h) as f64 / HIST_BINS as f64) as usize).max(1)
    } else {
        0
    };
    let luts = compute_luts(
        src.as_raw(),
        (w, h),
        (tiles_x, tiles_y),
        (tile_w, tile_h),
        clip_bins,
    );
    let y_map = build_axis_interp(h, tile_h, tiles_y);
    let x_map = build_axis_interp(w, tile_w, tiles_x);
    let mut out = vec![0_u8; w * h];
    for (y, yt) in y_map.iter().enumerate() {
        let src_row = &src.as_raw()[y * w..(y + 1) * w];
        let dst_row = &mut out[y * w..(y + 1) * w];
        let row0 = yt.i0 * tiles_x;
        let row1 = yt.i1 * tiles_x;
        for (x, xt) in x_map.iter().enumerate() {
            let px = usize::from(src_row[x]);
            let top = f32::from(luts[row0 + xt.i0][px])
                .mul_add(xt.w0, f32::from(luts[row0 + xt.i1][px]) * xt.w1);
            let bot = f32::from(luts[row1 + xt.i0][px])
                .mul_add(xt.w0, f32::from(luts[row1 + xt.i1][px]) * xt.w1);
            dst_row[x] = saturate_u8_f32(top.mul_add(yt.w0, bot * yt.w1));
        }
    }
    GrayImage::from_raw(src.width(), src.height(), out).ok_or(ImgOpsError::InvalidDimensions {
        width: src.width(),
        height: src.height(),
        channels: 1,
    })
}
