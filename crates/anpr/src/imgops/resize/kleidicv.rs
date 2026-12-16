//! KleidiCV 26.09 `resize_linear_u8` as the OpenCV 5.1 HAL calls it on aarch64 NEON.
//!
//! Sources: `adapters/opencv/kleidicv_hal.cpp` (`resize`), `src/resize/resize_linear_api.cpp`
//! (dispatch), `resize_linear_generic_u8_neon.h` (generic kernel), `resize_linear_neon.cpp`
//! (1-channel 2x and 4x) and `resize_to_quarter_neon.cpp`. The generic kernel builds, once per
//! image, per-lane table indices and Q15 fractions for 16-lane ("full") and 8-lane ("half")
//! vectors, then blends with `vqrdmulh` twice horizontally and once vertically, so every
//! stage rounds to 8 bits. The lane layout (and the pull-backs at the row end) decide each
//! element's source coordinate, so this port reproduces it lane by lane.

use super::ResizeRequest;

const FIXP_BITS: u32 = 16;
const FIXP_HALF: u64 = 1 << (FIXP_BITS - 1);
const COORD_BITS: u32 = 32;
const STEP: usize = 16;
const HALF_STEP: usize = 8;
const MAX_DIM: usize = (1 << 24) - 1;
const FLT_EPSILON: f64 = f32::EPSILON as f64;
/// Single-thread 1-channel horizontal upscales above this go to carotene (HAL `resize`).
const ONE_CHANNEL_UPSCALE_LIMIT: f64 = 1.4;
/// Lane pixel offsets of the R, G and B vectors of a 3-channel 16-pixel triplet.
const TRIPLET_PIXELS: [[usize; 16]; 3] = [
    [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5],
    [5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10],
    [
        10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15,
    ],
];
/// Channel offset of each lane of the R, G and B vectors.
const TRIPLET_CHANNELS: [[i8; 16]; 3] = [
    [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
    [1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1],
    [2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
];

/// Table lookups and fractions of one vector store.
#[derive(Clone)]
struct LaneVec {
    dst: usize,
    base: usize,
    table_len: usize,
    lanes: usize,
    idx0: [u8; STEP],
    idx1: [u8; STEP],
    frac: [u16; STEP],
    direct_last: bool,
}

impl LaneVec {
    fn new(dst: usize, base: usize, table_len: usize, lanes: usize) -> Self {
        Self {
            dst,
            base,
            table_len,
            lanes,
            idx0: [0; STEP],
            idx1: [0; STEP],
            frac: [0; STEP],
            direct_last: false,
        }
    }
}

#[derive(Clone, Copy)]
struct Kernel {
    ratio: usize,
    upsize: bool,
}

fn rounding_div(nom: u64, denom: u64) -> u64 {
    nom.wrapping_add(denom / 2) / denom
}

fn aligned_scale(x: usize, nom: usize, denom: usize) -> i64 {
    let n = ((x as u64) << FIXP_BITS).wrapping_add(FIXP_HALF);
    rounding_div(n.wrapping_mul(nom as u64), denom as u64) as i64 - FIXP_HALF as i64 + 1
}

fn initial_coordinate(nom: usize, denom: usize) -> i64 {
    let bias = 3_i64 << (COORD_BITS - FIXP_BITS - 1);
    rounding_div((nom as u64) << (COORD_BITS - 1), denom as u64) as i64
        - (1_i64 << (COORD_BITS - 1))
        + bias
}

fn coordinate_step(pixels: usize, nom: usize, denom: usize) -> i64 {
    rounding_div(((nom * pixels) as u64) << COORD_BITS, denom as u64) as i64
}

fn narrow(coordinate: i64) -> i64 {
    coordinate >> (COORD_BITS - FIXP_BITS)
}

fn fraction(coordinate: i64) -> u16 {
    (coordinate as u16) >> 1
}

/// Byte 2 of a 32-bit lane as `int8`, the `vqtbl2_s8` index pick.
fn lane_index(delta: i32) -> i8 {
    (delta >> 16) as i8
}

fn lerp(a: u8, b: u8, w: u16) -> u8 {
    let d = i32::from(b) - i32::from(a);
    let delta = (d * i32::from(w) + (1 << 14)) >> 15;
    a.wrapping_add(delta as u8)
}

fn scale_x(dx: usize, sw: usize, dw: usize) -> u32 {
    rounding_div(((dx * sw) as u64) << FIXP_BITS, dw as u64) as u32
}

fn path_counts(sw: usize, dw: usize, ch: usize, full_read: usize) -> (usize, usize) {
    let two_x = if sw * ch >= full_read {
        dw * ch / (2 * STEP)
    } else {
        0
    };
    let rest = dw * ch - two_x * 2 * STEP;
    (two_x * 2, rest.div_ceil(HALF_STEP))
}

/// Fills lanes of a 1-channel vector from `vsx0 + xfrac0` (the non-3-channel generator).
fn fill_one_channel(v: &mut LaneVec, vsx0: &[u32; STEP], xfrac0: i32, clamp_max: Option<i8>) {
    for l in 0..v.lanes {
        let delta = (vsx0[l] as i32).wrapping_add(xfrac0);
        let mut i0 = lane_index(delta);
        let mut i1 = i0.wrapping_add(1);
        if let Some(max) = clamp_max {
            i0 = i0.clamp(0, max);
            i1 = i1.clamp(0, max);
        }
        v.idx0[l] = i0 as u8;
        v.idx1[l] = i1 as u8;
        v.frac[l] = (delta as u16) >> 1;
    }
}

fn one_channel_full(sw: usize, dw: usize, k: Kernel, count: usize) -> (Vec<LaneVec>, usize) {
    let full_read = STEP * k.ratio;
    let vsx0: [u32; STEP] = std::array::from_fn(|l| scale_x(l, sw, dw));
    let max_sx = sw.saturating_sub(full_read) as i64;
    let step = coordinate_step(STEP, sw, dw);
    let mut coord = initial_coordinate(sw, dw);
    let clamp = k.upsize.then_some((full_read - 1) as i8);
    let mut vecs = Vec::with_capacity(count);
    for i in 0..count {
        let sx_fixp = narrow(coord);
        let base = (sx_fixp >> FIXP_BITS).clamp(0, max_sx);
        let mut v = LaneVec::new(i * STEP, base as usize, full_read, STEP);
        fill_one_channel(&mut v, &vsx0, (sx_fixp - (base << FIXP_BITS)) as i32, clamp);
        vecs.push(v);
        coord += step;
    }
    (vecs, count * STEP)
}

fn one_channel_half(
    sw: usize,
    dw: usize,
    k: Kernel,
    start_dx: usize,
    count: usize,
) -> Vec<LaneVec> {
    let half_read = if k.ratio == 3 && !k.upsize {
        2 * STEP
    } else {
        STEP
    };
    let vsx0: [u32; STEP] = std::array::from_fn(|l| scale_x(l, sw, dw));
    let one = rounding_div((sw as u64) << FIXP_BITS, dw as u64) as i64;
    // `size_t` arithmetic in KleidiCV: a negative bound wraps to "no bound".
    let max_sx = sw.checked_sub(half_read).map_or(i64::MAX, |m| m as i64);
    let max_dx = dw - HALF_STEP;
    let half_step = rounding_div(((sw * HALF_STEP) as u64) << FIXP_BITS, dw as u64) as i64;
    let clamp = k.upsize.then_some((half_read - 1) as i8);
    let (mut dx, mut sx_fixp) = (start_dx, aligned_scale(start_dx, sw, dw));
    let mut vecs = Vec::with_capacity(count);
    for _ in 0..count {
        let pulled = dx.min(max_dx);
        sx_fixp -= (dx - pulled) as i64 * one;
        dx = pulled;
        let base = (sx_fixp >> FIXP_BITS).clamp(0, max_sx);
        let mut v = LaneVec::new(dx, base as usize, half_read, HALF_STEP);
        fill_one_channel(&mut v, &vsx0, (sx_fixp - (base << FIXP_BITS)) as i32, clamp);
        vecs.push(v);
        dx += HALF_STEP;
        sx_fixp += half_step;
    }
    vecs
}

fn one_channel_consts(sw: usize, dw: usize, k: Kernel) -> Vec<LaneVec> {
    let (full, half) = path_counts(sw, dw, 1, STEP * k.ratio);
    let (mut vecs, dx) = one_channel_full(sw, dw, k, full);
    vecs.extend(one_channel_half(sw, dw, k, dx, half));
    vecs
}

/// `fill_full_constants_vectorially` of the 3-channel generator.
fn three_channel_full_vec(sw: usize, dw: usize, k: Kernel, color: usize, sx_fixp: i64) -> LaneVec {
    let full_read = STEP * k.ratio;
    let max_base = (sw * 3).saturating_sub(full_read) as i64;
    let sx_base = sx_fixp >> FIXP_BITS;
    let elem_base = sx_base * 3;
    let xfrac0 = (sx_fixp & 0xFFFF) as i32;
    let mut i0s = [0_i8; STEP];
    let mut i1s = [0_i8; STEP];
    let mut v = LaneVec::new(0, 0, full_read, STEP);
    for l in 0..STEP {
        let delta = (scale_x(TRIPLET_PIXELS[color][l], sw, dw) as i32).wrapping_add(xfrac0);
        let mut i0 = lane_index(delta);
        let mut i1 = i0.wrapping_add(1);
        if k.upsize {
            let lo = (-sx_base).clamp(-128, 127) as i8;
            let hi = (sw as i64 - 1 - sx_base).clamp(-128, 127) as i8;
            i0 = i0.max(lo).min(hi);
            i1 = i1.max(lo).min(hi);
        }
        i0s[l] = i0.wrapping_mul(3).wrapping_add(TRIPLET_CHANNELS[color][l]);
        i1s[l] = i1.wrapping_mul(3).wrapping_add(TRIPLET_CHANNELS[color][l]);
        v.frac[l] = (delta as u16) >> 1;
    }
    let min_idx = i64::from(i0s[0].min(i0s[1]).min(i0s[2]));
    let final_base = (elem_base + min_idx).clamp(0, max_base);
    let adjust = (final_base - elem_base) as i8 as u8;
    v.base = final_base as usize;
    for l in 0..STEP {
        v.idx0[l] = (i0s[l] as u8).wrapping_sub(adjust);
        v.idx1[l] = (i1s[l] as u8).wrapping_sub(adjust);
    }
    v
}

fn three_channel_full(sw: usize, dw: usize, k: Kernel, count: usize) -> Vec<LaneVec> {
    let step = coordinate_step(STEP, sw, dw);
    let mut coord = initial_coordinate(sw, dw);
    let mut vecs = Vec::with_capacity(count);
    while vecs.len() < count {
        let sx_fixp = narrow(coord);
        for color in 0..3 {
            if vecs.len() == count {
                break;
            }
            let mut v = three_channel_full_vec(sw, dw, k, color, sx_fixp);
            v.dst = vecs.len() * STEP;
            vecs.push(v);
        }
        coord += step;
    }
    vecs
}

/// Source element indices `(sx0 * 3, sx1 * 3)` of a Q16 coordinate.
fn triplet_sources(sx_fixp: i64, sw: usize, upsize: bool) -> (i64, i64) {
    let mut s0 = sx_fixp >> FIXP_BITS;
    let mut s1 = s0 + 1;
    if upsize {
        s0 = s0.clamp(0, sw as i64 - 1);
        s1 = s1.clamp(0, sw as i64 - 1);
    }
    (s0 * 3, s1 * 3)
}

/// `fill_half_constants_scalarly` of the 3-channel generator.
fn three_channel_half_vec(
    sw: usize,
    dw: usize,
    k: Kernel,
    dst: usize,
    table_len: usize,
) -> LaneVec {
    let max_base = (sw * 3).saturating_sub(table_len) as i64;
    let (dx, in_pixel) = (dst / 3, (dst % 3) as i64);
    let mut sx_fixp = aligned_scale(dx, sw, dw);
    let first_elem = (sx_fixp >> FIXP_BITS) * 3 + in_pixel;
    let second_elem = (aligned_scale(dx + 1, sw, dw) >> FIXP_BITS) * 3;
    let base = first_elem.min(second_elem).clamp(0, max_base);
    let one = rounding_div((sw as u64) << FIXP_BITS, dw as u64) as i64;
    let mut v = LaneVec::new(dst, base as usize, table_len, HALF_STEP);
    let (s0, s1) = triplet_sources(sx_fixp, sw, k.upsize);
    let frac0 = if first_elem < base {
        0
    } else {
        fraction(sx_fixp)
    };
    let mut j = 0;
    for c in in_pixel..3 {
        v.idx0[j] = (s0 + c - base) as u8;
        v.idx1[j] = (s1 + c - base) as u8;
        v.frac[j] = frac0;
        j += 1;
    }
    while j < HALF_STEP {
        sx_fixp += one;
        let (s0, s1) = triplet_sources(sx_fixp, sw, k.upsize);
        for c in 0..3 {
            if j == HALF_STEP {
                break;
            }
            v.idx0[j] = (s0 + c - base) as u8;
            v.idx1[j] = (s1 + c - base) as u8;
            v.frac[j] = fraction(sx_fixp);
            j += 1;
        }
    }
    v
}

fn three_channel_consts(sw: usize, dw: usize, k: Kernel) -> Vec<LaneVec> {
    let (full, half) = path_counts(sw, dw, 3, STEP * k.ratio);
    let mut vecs = three_channel_full(sw, dw, k, full);
    let table_len = if k.upsize { STEP } else { 2 * STEP };
    let max_dst = dw * 3 - HALF_STEP;
    let mut dst = full * STEP;
    for _ in 0..half {
        dst = dst.min(max_dst);
        vecs.push(three_channel_half_vec(sw, dw, k, dst, table_len));
        dst += HALF_STEP;
    }
    if k.ratio == 3 && !k.upsize && sw as f64 / dw as f64 >= 2.8 {
        for v in vecs.iter_mut().filter(|v| v.table_len == 3 * STEP) {
            v.direct_last = true;
        }
    }
    vecs
}

fn fetch(image: &[u8], row_start: usize, v: &LaneVec, idx: u8, direct: bool) -> u8 {
    if usize::from(idx) >= v.table_len && !direct {
        return 0;
    }
    image
        .get(row_start + v.base + usize::from(idx))
        .copied()
        .unwrap_or(0)
}

fn apply_generic(src: &[u8], req: &ResizeRequest, vecs: &[LaneVec]) -> Vec<u8> {
    let stride = req.w * req.ch;
    let row_len = req.dw * req.ch;
    let mut out = vec![0_u8; req.dh * row_len];
    for (dy, dst_row) in out.chunks_exact_mut(row_len).enumerate() {
        let sy_fixp = aligned_scale(dy, req.h, req.dh);
        let sy = sy_fixp >> FIXP_BITS;
        let top = sy.clamp(0, req.h as i64 - 1) as usize * stride;
        let bottom = (sy + 1).clamp(0, req.h as i64 - 1) as usize * stride;
        let yfrac = fraction(sy_fixp);
        for v in vecs {
            for l in 0..v.lanes {
                let direct = v.direct_last && l == STEP - 1;
                let a = fetch(src, top, v, v.idx0[l], false);
                let b = fetch(src, top, v, v.idx1[l], direct);
                let c = fetch(src, bottom, v, v.idx0[l], false);
                let d = fetch(src, bottom, v, v.idx1[l], direct);
                let t = lerp(a, b, v.frac[l]);
                let u = lerp(c, d, v.frac[l]);
                dst_row[v.dst + l] = lerp(t, u, yfrac);
            }
        }
    }
    out
}

/// `resize_linear_stripe_u8` kernel selection for 1 and 3 channels.
fn generic_kernel(sw: usize, dw: usize, ch: usize) -> Kernel {
    let up = |ratio| Kernel {
        ratio,
        upsize: true,
    };
    let down = |ratio| Kernel {
        ratio,
        upsize: false,
    };
    if ch == 1 {
        return if dw * 14 > sw * 15 {
            up(1)
        } else if dw >= sw {
            up(2)
        } else if dw * 2 >= sw {
            down(2)
        } else {
            down(3)
        };
    }
    if dw * 2 > sw * 3 {
        up(1)
    } else if dw >= sw {
        up(2)
    } else if (sw as f64 / dw as f64) < 1.8 {
        down(2)
    } else {
        down(3)
    }
}

fn generic(src: &[u8], req: &ResizeRequest) -> Vec<u8> {
    let k = generic_kernel(req.w, req.dw, req.ch);
    let vecs = if req.ch == 3 {
        three_channel_consts(req.w, req.dw, k)
    } else {
        one_channel_consts(req.w, req.dw, k)
    };
    apply_generic(src, req, &vecs)
}

/// `resize_to_quarter_u8`: exact 2x downscale, `(a + b + c + d + 2) >> 2`.
fn quarter(src: &[u8], req: &ResizeRequest) -> Vec<u8> {
    let (ch, stride) = (req.ch, req.w * req.ch);
    let mut out = vec![0_u8; req.dh * req.dw * ch];
    for (i, o) in out.iter_mut().enumerate() {
        let (y, x, c) = (i / (req.dw * ch), (i / ch) % req.dw, i % ch);
        let p = 2 * y * stride + 2 * x * ch + c;
        let sum = u16::from(src[p]) + u16::from(src[p + ch]);
        let sum = sum + u16::from(src[p + stride]) + u16::from(src[p + stride + ch]);
        *o = ((sum + 2) >> 2) as u8;
    }
    out
}

/// 1-channel exact 2x / 4x upscale: weights in `1 / (2 * factor)`, edges copied.
fn fixed_taps(n: usize, factor: usize) -> Vec<(usize, usize, u32, u32)> {
    let den = 2 * factor;
    (0..n * factor)
        .map(|d| match (2 * d + 1).checked_sub(factor) {
            None => (0, 0, den as u32, 0),
            Some(num) if num / den >= n - 1 => (n - 1, n - 1, den as u32, 0),
            Some(num) => (
                num / den,
                num / den + 1,
                (den - num % den) as u32,
                (num % den) as u32,
            ),
        })
        .collect()
}

fn fixed(src: &[u8], req: &ResizeRequest, factor: usize) -> Vec<u8> {
    let xt = fixed_taps(req.w, factor);
    let yt = fixed_taps(req.h, factor);
    let shift = 2 * (factor.trailing_zeros() + 1);
    let mut out = vec![0_u8; req.dw * req.dh];
    for (dst_row, &(y0, y1, wy0, wy1)) in out.chunks_exact_mut(req.dw).zip(&yt) {
        let (r0, r1) = (&src[y0 * req.w..], &src[y1 * req.w..]);
        for (o, &(x0, x1, wx0, wx1)) in dst_row.iter_mut().zip(&xt) {
            let top = u32::from(r0[x0]) * wx0 + u32::from(r0[x1]) * wx1;
            let bottom = u32::from(r1[x0]) * wx0 + u32::from(r1[x1]) * wx1;
            *o = ((top * wy0 + bottom * wy1 + (1 << (shift - 1))) >> shift) as u8;
        }
    }
    out
}

/// `resize_linear_u8_is_implemented`.
fn is_implemented(req: &ResizeRequest) -> bool {
    let (sw, sh, dw, dh, ch) = (req.w, req.h, req.dw, req.dh, req.ch);
    if sw.max(sh).max(dw).max(dh) > MAX_DIM {
        return false;
    }
    if sw == 2 * dw && sh == 2 * dh {
        return true;
    }
    if ch == 1 && [2, 4].iter().any(|&r| sw * r == dw && sh * r == dh) {
        return true;
    }
    if dw >= sw {
        return sw * ch >= 16;
    }
    if dw * 3 >= sw {
        if dw * ch < 8 {
            return false;
        }
        return sw * ch >= if dw * 2 >= sw && ch != 3 { 16 } else { 32 };
    }
    false
}

/// The HAL entry's gate: which calls KleidiCV takes when cv2 runs single-threaded.
fn hal_accepts(req: &ResizeRequest) -> bool {
    if req.inv_x == 0.5 && req.inv_y == 0.5 {
        return true;
    }
    if (req.inv_x * req.w as f64 - req.dw as f64).abs() > FLT_EPSILON
        || (req.inv_y * req.h as f64 - req.dh as f64).abs() > FLT_EPSILON
    {
        return false;
    }
    let fixed_scale = [2.0, 4.0].iter().any(|&s| req.inv_x == s && req.inv_y == s);
    !(req.ch == 1 && req.inv_x > ONE_CHANNEL_UPSCALE_LIMIT && !fixed_scale)
}

/// Runs KleidiCV if the HAL would take this call, else `None` (fall through to carotene).
pub(super) fn try_resize(src: &[u8], req: &ResizeRequest) -> Option<Vec<u8>> {
    if !(req.ch == 1 || req.ch == 3) || !hal_accepts(req) || !is_implemented(req) {
        return None;
    }
    if req.w == 2 * req.dw && req.h == 2 * req.dh {
        return Some(quarter(src, req));
    }
    if req.ch == 1 {
        for factor in [2, 4] {
            if req.w * factor == req.dw && req.h * factor == req.dh {
                return Some(fixed(src, req, factor));
            }
        }
    }
    Some(generic(src, req))
}
