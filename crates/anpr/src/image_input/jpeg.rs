//! JPEG/MPO decode through libjpeg-turbo, bit-identical to Pillow (Task X1).
//!
//! Pillow decodes JPEG with libjpeg-turbo using libjpeg defaults: the accurate
//! integer DCT (`JDCT_ISLOW`), "fancy" (triangle-filter) chroma upsampling, and
//! the libjpeg YCbCr-to-RGB conversion. TurboJPEG's `tj3Decompress8` uses the
//! same defaults (`TJPARAM_FASTDCT` = 0, `TJPARAM_FASTUPSAMPLE` = 0), and the
//! crate's `set_fast_upsample` documents "smooth upsampling" as the default, so
//! no knob is turned here. The vendored library is libjpeg-turbo 3.1.0.
//!
//! The first frame is decoded; an MPO's extra pictures follow the first EOI and
//! are never read, matching Pillow's primary-image behaviour.
//!
//! Damaged input follows Pillow too. Pillow ignores libjpeg warnings (bad
//! Huffman codes, extraneous bytes, a short entropy segment) and keeps the
//! decoded pixels, but it raises on a fatal libjpeg error and on a file that
//! ends before its EOI ("image file is truncated"). TurboJPEG fails on any
//! warning by default, so the decoder accepts warnings and then re-imposes
//! those two rejections, see [`decode`]. It is deliberately stricter than Pillow
//! in one corner: a file with no EOI after its first scan is always rejected,
//! even when Pillow's decoder happened to stop before the missing bytes.
//!
//! # Memory at the pixel cap
//!
//! Measured with the ignored `measure_max_image_peak_rss` test in
//! `tests/decode.rs` (fresh process, debug test build, Docker linux/arm64, one
//! 5000x5000 = 25,000,000 px JPEG decode, `VmHWM` includes the input file bytes):
//!
//! | input | file | peak RSS |
//! |---|---|---|
//! | baseline JPEG | 23.7 MiB | 104 MiB |
//! | progressive JPEG | 19.3 MiB | 242 MiB |
//!
//! The 71.5 MiB RGB output buffer is the floor. A progressive file adds libjpeg's
//! DCT coefficient arrays (about 2x the pixel buffer at 4:2:0), and an EXIF
//! rotation (orientations 5 to 8) transiently adds one more 71.5 MiB buffer while
//! the pixels are turned, so the worst case is about 314 MiB per request.
//! Four concurrent worst-case decodes are about 1.2 GiB; four baseline, unrotated
//! decodes are about 0.4 GiB. These are the decode alone: Gate B measured the
//! full pipeline (decode, resize, CLAHE, OCR crops) at 2.04 GiB peak for four
//! concurrent 6000x4000 requests, against 3.79 GiB for four 8192x8192 requests
//! under the previous 64 MiPx cap, which did not fit a 4 GB Pi. The 25 MPx cap
//! and a 4-way bound on concurrent decodes (the Python service's
//! `MAX_CONCURRENT_INFERENCES`) are what keep this inside the device, so a larger
//! cap or a higher concurrency needs these numbers redone.

use image::DynamicImage;
use image::RgbImage;
use image::metadata::Orientation;
use turbojpeg::{Colorspace, Decompressor, Image, PixelFormat};

use super::{InvalidImage, check_pixel_budget};

/// Cap on progressive scans per image. Real progressive files use well under 20;
/// an unbounded count lets a small upload burn CPU (libjpeg-turbo advisory on
/// progressive JPEG scan bombs). Pillow has no such limit: this is a deliberate
/// denial-of-service guard, not a parity choice.
const MAX_PROGRESSIVE_SCANS: u32 = 100;

const RGB_CHANNELS: usize = 3;
const SOI: [u8; 2] = [0xFF, 0xD8];
const EXIF_PREFIX: &[u8] = b"Exif\0\0";
const MARKER_APP1: u8 = 0xE1;
const MARKER_SOF0: u8 = 0xC0;
const MARKER_RST0: u8 = 0xD0;
const MARKER_SOS: u8 = 0xDA;
const MARKER_EOI: u8 = 0xD9;
/// `FF 00` in scan data is a stuffed `FF` data byte.
const STUFFED_ZERO: u8 = 0x00;

/// libjpeg-turbo 3.1.0 warning texts (`JWRN_*` in `jerror.h`), cut at the first
/// printf conversion. The list is closed: every fatal `JERR_*` text differs.
/// `JWRN_JPEG_EOF` ("Premature end of JPEG file") is excluded on purpose, it
/// means the data ran out, which Pillow rejects as truncation.
const BENIGN_WARNING_PREFIXES: &[&str] = &[
    "Unknown Adobe color transform code ",
    "Corrupt JPEG data: bad arithmetic code",
    "Inconsistent progression sequence for component ",
    "Corrupt JPEG data: ",
    "Warning: unknown JFIF revision number ",
    "Invalid SOS parameters for sequential JPEG",
    "Application transferred too many scanlines",
];

/// Decode a JPEG into an EXIF-oriented RGB image.
///
/// Checks run in this order, all before any pixel buffer exists: the pixel
/// budget from the SOF dimensions (so a frame over the cap or over libjpeg's
/// 65,500 px axis limit gets the budget message), the libjpeg header, the
/// budget again from the libjpeg header, and an EOI that libjpeg's marker
/// reader reaches after the first scan ([`reaches_eoi`]).
///
/// Warnings are accepted like Pillow does, with two guards. A file without an
/// EOI after its first scan is truncated and rejected. TurboJPEG reports a
/// fatal error that follows a warning as a warning too (`tj3GetErrorCode` only
/// looks at a "warning seen" flag), so a "successful" call could hold a
/// half-decoded buffer; the message TurboJPEG keeps is then the fatal one, and
/// only the closed set of warning texts in `BENIGN_WARNING_PREFIXES` passes.
///
/// Returns `Ok(None)` for CMYK/YCCK JPEGs, which TurboJPEG cannot convert to
/// RGB; the caller decodes those through the `image` crate.
pub(super) fn decode(bytes: &[u8], error_prefix: &str) -> Result<Option<RgbImage>, InvalidImage> {
    let corrupt = || {
        InvalidImage::new(format!(
            "{error_prefix}: corrupted or truncated image data."
        ))
    };

    let layout = Layout::parse(bytes);
    if let Some((width, height)) = layout.size {
        check_pixel_budget(width, height)?;
    }

    let mut decompressor = Decompressor::new().map_err(|_| corrupt())?;
    decompressor
        .set_scan_limit(MAX_PROGRESSIVE_SCANS)
        .map_err(|_| corrupt())?;
    decompressor.set_accept_warnings(true);

    let header = decompressor.read_header(bytes).map_err(|_| corrupt())?;
    if !warning_is_benign(decompressor.warning()) {
        return Err(corrupt());
    }

    if matches!(header.colorspace, Colorspace::CMYK | Colorspace::YCCK) {
        return Ok(None);
    }

    let width = u32::try_from(header.width).map_err(|_| corrupt())?;
    let height = u32::try_from(header.height).map_err(|_| corrupt())?;
    check_pixel_budget(width, height)?;
    if !layout.scan_data.is_some_and(reaches_eoi) {
        return Err(corrupt());
    }

    let pitch = header.width * RGB_CHANNELS;
    let mut image = Image {
        pixels: vec![0u8; pitch * header.height],
        width: header.width,
        pitch,
        height: header.height,
        format: PixelFormat::RGB,
    };
    decompressor
        .decompress(bytes, image.as_deref_mut())
        .map_err(|_| corrupt())?;
    if !warning_is_benign(decompressor.warning()) {
        return Err(corrupt());
    }

    let rgb = RgbImage::from_raw(width, height, image.pixels).ok_or_else(corrupt)?;
    let mut dynamic = DynamicImage::ImageRgb8(rgb);
    dynamic.apply_orientation(layout.orientation());
    Ok(Some(dynamic.into_rgb8()))
}

/// `None` means TurboJPEG raised no warning.
fn warning_is_benign(warning: Option<&str>) -> bool {
    warning.is_none_or(|text| {
        BENIGN_WARNING_PREFIXES
            .iter()
            .any(|prefix| text.starts_with(prefix))
    })
}

/// Whether libjpeg's marker reader, started right after the first scan header,
/// reaches an EOI. Scan data and junk are skipped up to the next marker, and every
/// segment with a length (DHT, SOS, COM, APPn, ...) is skipped whole, so `FF D9`
/// bytes inside a segment payload are not an EOI. A segment that runs past the
/// data means the file is truncated.
fn reaches_eoi(scan_data: &[u8]) -> bool {
    segments(scan_data).any(|segment| segment.marker == MARKER_EOI)
}

/// Structure read from the marker segments in front of the first scan.
#[derive(Debug, Default)]
struct Layout<'a> {
    /// Frame (SOF) width and height as declared in the file.
    size: Option<(u32, u32)>,
    /// TIFF payload (after `Exif\0\0`) of the first Exif APP1 segment, as Pillow reads it.
    exif: Option<&'a [u8]>,
    /// Everything after the first SOS segment header (entropy data, later scans, EOI).
    scan_data: Option<&'a [u8]>,
}

impl<'a> Layout<'a> {
    /// Walk the marker segments up to the first SOS the way libjpeg does, so
    /// stray bytes between segments are skipped. Never fails: a malformed file
    /// yields whatever was found before the damage, and libjpeg judges it.
    fn parse(bytes: &'a [u8]) -> Self {
        let mut layout = Self::default();
        let Some(after_soi) = bytes.strip_prefix(&SOI) else {
            return layout;
        };
        for Segment {
            marker,
            payload,
            rest,
        } in segments(after_soi)
        {
            match marker {
                MARKER_EOI => break,
                MARKER_SOS => {
                    layout.scan_data = Some(rest);
                    break;
                }
                MARKER_APP1 if layout.exif.is_none() => {
                    layout.exif = payload.strip_prefix(EXIF_PREFIX);
                }
                // SOF0..SOF15 except DHT (C4), JPG (C8) and DAC (CC).
                0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) && layout.size.is_none() => {
                    layout.size = frame_size(payload);
                }
                _ => {}
            }
        }
        layout
    }

    /// Missing, malformed or out-of-range EXIF orientation means no transform.
    fn orientation(&self) -> Orientation {
        self.exif
            .and_then(Orientation::from_exif_chunk)
            .unwrap_or(Orientation::NoTransforms)
    }
}

/// `(width, height)` from an SOF payload: precision(1), height(2), width(2), ...
fn frame_size(payload: &[u8]) -> Option<(u32, u32)> {
    let (height, width) = (payload.get(1..3)?, payload.get(3..5)?);
    Some((
        u32::from(u16::from_be_bytes([width[0], width[1]])),
        u32::from(u16::from_be_bytes([height[0], height[1]])),
    ))
}

/// One marker segment as libjpeg's marker reader sees it.
#[derive(Debug, Clone, Copy)]
struct Segment<'a> {
    marker: u8,
    /// Bytes after the length field; empty for a marker without one.
    payload: &'a [u8],
    /// Everything after the segment.
    rest: &'a [u8],
}

/// The segments libjpeg reads from `bytes` on. Ends with the data, or at a
/// segment whose length runs past it. Each step consumes at least two bytes.
fn segments(bytes: &[u8]) -> impl Iterator<Item = Segment<'_>> {
    std::iter::successors(next_segment(bytes), |segment| next_segment(segment.rest))
}

/// The next segment after any junk. Its length field counts itself, and libjpeg
/// skips nothing past the field when the value is under 2 (`skip_variable`).
fn next_segment(bytes: &[u8]) -> Option<Segment<'_>> {
    let (marker, after_marker) = next_marker(bytes)?;
    if has_no_length(marker) {
        return Some(Segment {
            marker,
            payload: &[],
            rest: after_marker,
        });
    }
    let (length, body) = after_marker.split_first_chunk::<2>()?;
    let payload_len = usize::from(u16::from_be_bytes(*length)).saturating_sub(2);
    let (payload, rest) = body.split_at_checked(payload_len)?;
    Some(Segment {
        marker,
        payload,
        rest,
    })
}

/// libjpeg's `next_marker`: skip bytes up to an `FF`, swallow fill `FF`s, and
/// read `FF 00` as a stuffed data byte, not a marker. The entropy decoder ends a
/// scan on the same rule, so this also skips scan data. Returns the marker code
/// and the bytes after it, `None` when the data ends first.
fn next_marker(bytes: &[u8]) -> Option<(u8, &[u8])> {
    let mut rest = bytes;
    loop {
        let (_, from_ff) = rest.split_at(rest.iter().position(|&byte| byte == 0xFF)?);
        let (_, from_code) = from_ff.split_at(from_ff.iter().position(|&byte| byte != 0xFF)?);
        let (&code, after_code) = from_code.split_first()?;
        if code != STUFFED_ZERO {
            return Some((code, after_code));
        }
        rest = after_code;
    }
}

/// Markers libjpeg reads without a length field: RST0-7, SOI, EOI, and every
/// code below SOF0. TEM (01) is one; for the reserved codes libjpeg either stops
/// with an error or, at a restart boundary, resyncs past the bare marker.
fn has_no_length(marker: u8) -> bool {
    marker < MARKER_SOF0 || (MARKER_RST0..=MARKER_EOI).contains(&marker)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn libjpeg_warnings_are_benign_but_eof_and_fatal_messages_are_not() {
        for text in [
            "Corrupt JPEG data: 171 extraneous bytes before marker 0xd9",
            "Corrupt JPEG data: premature end of data segment",
            "Corrupt JPEG data: bad Huffman code",
            "Corrupt JPEG data: found marker 0xd5 instead of RST3",
            "Inconsistent progression sequence for component 1 coefficient 5",
            "Unknown Adobe color transform code 7",
            "Warning: unknown JFIF revision number 2.01",
            "Invalid SOS parameters for sequential JPEG",
        ] {
            assert!(warning_is_benign(Some(text)), "{text}");
        }
        assert!(warning_is_benign(None));
        for text in [
            "Premature end of JPEG file",
            // Fatal libjpeg messages that TurboJPEG reports as warnings once a
            // warning was seen earlier (flip4 in tests/decode.rs).
            "Unsupported marker type 0x3c",
            "Bogus marker length",
            "Premature end of input file",
            "Invalid JPEG file structure: two SOF markers",
            "Progressive JPEG image has more than 100 scans",
            "",
        ] {
            assert!(!warning_is_benign(Some(text)), "{text}");
        }
    }

    #[test]
    fn eoi_counts_only_where_libjpegs_marker_reader_lands() {
        // Scan data, a stuffed FF, a restart marker, junk, fill FFs, then EOI.
        assert!(reaches_eoi(&[
            0x12, 0xFF, 0x00, 0xFF, 0xD3, 0x34, 0xFF, 0xFF, 0xD9
        ]));
        // A later DHT segment, junk after it, then EOI.
        assert!(reaches_eoi(&[
            0xFF, 0xC4, 0x00, 0x03, 0xAA, 0x01, 0x02, 0xFF, 0xD9
        ]));
        // FF D9 inside a COM payload is payload; a real EOI after the COM counts.
        let com = [0xFF, 0xFE, 0x00, 0x06, 0xFF, 0xD9, 0xFF, 0xD9];
        assert!(!reaches_eoi(&com));
        assert!(reaches_eoi(&[&com[..], &[0xFF, 0xD9]].concat()));
        // A stuffed FF followed by D9 is two data bytes.
        assert!(!reaches_eoi(&[0x12, 0xFF, 0x00, 0xD9]));
        // A segment that runs past the data is a truncation, FF D9 inside or not.
        assert!(!reaches_eoi(&[0xFF, 0xDA, 0x00, 0x20, 0xFF, 0xD9]));
        // A length under 2 skips only the length field, as libjpeg's skip_variable.
        assert!(reaches_eoi(&[0xFF, 0xFE, 0x00, 0x01, 0xFF, 0xD9]));
        // A reserved code and TEM carry no length field.
        assert!(reaches_eoi(&[0xFF, 0x05, 0xFF, 0x01, 0xFF, 0xD9]));
        assert!(!reaches_eoi(&[0xFF, 0xFF]));
        assert!(!reaches_eoi(&[]));
    }

    #[test]
    fn layout_skips_junk_fill_and_stuffed_zeros_between_header_segments() {
        let jpg = [
            &SOI[..],
            &[0xFF, 0xE0, 0x00, 0x06, 1, 2, 3, 4],
            // Junk, then FF 00, which is not a marker.
            &[0x00, 0x01, 0x02, 0xFF, 0x00],
            // SOF0 behind a fill FF: height 0x0102, width 0x0304.
            &[
                0xFF, 0xFF, 0xC0, 0x00, 0x0B, 8, 0x01, 0x02, 0x03, 0x04, 1, 1, 0x11, 0,
            ],
            // Junk in front of the SOS.
            &[0x00, 0x07],
            &[0xFF, 0xDA, 0x00, 0x04, 0, 0],
            &[0xAA, 0xFF, 0xD9],
        ]
        .concat();
        let layout = Layout::parse(&jpg);
        assert_eq!(layout.size, Some((0x0304, 0x0102)));
        assert_eq!(layout.scan_data, Some(&[0xAA, 0xFF, 0xD9][..]));
    }

    /// `bytes` as scan data: every `FF` stuffed as `FF 00`, so no marker inside.
    fn stuffed(bytes: &[u8]) -> Vec<u8> {
        bytes
            .iter()
            .flat_map(|&byte| match byte {
                0xFF => vec![0xFF, STUFFED_ZERO],
                other => vec![other],
            })
            .collect()
    }

    proptest! {
        #[test]
        fn eoi_bytes_inside_a_segment_payload_never_end_the_walk(
            scan in proptest::collection::vec(any::<u8>(), 0..256),
            head in proptest::collection::vec(any::<u8>(), 0..256),
            tail in proptest::collection::vec(any::<u8>(), 0..256),
            marker in proptest::sample::select(vec![0xC4u8, 0xDA, 0xDB, 0xE1, 0xFE]),
        ) {
            let payload = [&head[..], &[0xFF, MARKER_EOI], &tail].concat();
            let length = u16::try_from(payload.len() + 2).expect("payload under 64 KiB");
            let cut = [&stuffed(&scan)[..], &[0xFF, marker], &length.to_be_bytes(), &payload].concat();
            prop_assert!(!reaches_eoi(&cut));
            prop_assert!(reaches_eoi(&[&cut[..], &[0xFF, MARKER_EOI]].concat()));
        }

        #[test]
        fn marker_walk_ends_on_any_bytes_and_never_invents_an_eoi(
            bytes in proptest::collection::vec(any::<u8>(), 0..4096),
        ) {
            if reaches_eoi(&bytes) {
                prop_assert!(bytes.windows(2).any(|pair| pair == [0xFF, MARKER_EOI]));
            }
            let jpg = [&SOI[..], &bytes].concat();
            if let Some(scan) = Layout::parse(&jpg).scan_data {
                // SOI, SOS marker and length precede the scan data.
                prop_assert!(jpg.ends_with(scan) && scan.len() + 6 <= jpg.len());
            }
        }
    }

    #[test]
    fn layout_reads_size_exif_and_scan_start_and_survives_damage() {
        let jpg = [
            &SOI[..],
            // APP0 (JFIF-ish, 4 payload bytes)
            &[0xFF, 0xE0, 0x00, 0x06, 1, 2, 3, 4],
            // APP1 without the Exif prefix, then the Exif one
            &[0xFF, 0xE1, 0x00, 0x04, 9, 9],
            &[0xFF, 0xE1, 0x00, 0x0A, b'E', b'x', b'i', b'f', 0, 0, 7, 7],
            // SOF0: precision 8, height 0x0102, width 0x0304, 1 component
            &[
                0xFF, 0xC0, 0x00, 0x0B, 8, 0x01, 0x02, 0x03, 0x04, 1, 1, 0x11, 0,
            ],
            // SOS header, scan bytes, EOI
            &[0xFF, 0xDA, 0x00, 0x04, 0, 0],
            &[0xAA, 0xBB, 0xFF, 0xD9],
        ]
        .concat();
        let layout = Layout::parse(&jpg);
        assert_eq!(layout.size, Some((0x0304, 0x0102)));
        assert_eq!(layout.exif, Some(&[7, 7][..]));
        assert_eq!(layout.scan_data, Some(&[0xAA, 0xBB, 0xFF, 0xD9][..]));

        // Cut inside the SOF segment: size unknown, no scan, no panic.
        let cut = Layout::parse(&jpg[..30]);
        assert_eq!(cut.size, None);
        assert_eq!(cut.scan_data, None);
        // Not a JPEG at all.
        assert!(Layout::parse(b"\x89PNG").size.is_none());
        // A segment length that overruns the data stops the walk.
        assert!(
            Layout::parse(&[0xFF, 0xD8, 0xFF, 0xE1, 0xFF, 0xFF, 1])
                .exif
                .is_none()
        );
    }
}
