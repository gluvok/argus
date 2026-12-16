//! Integration tests for upload validation, image decoding, pixel-bomb guards,
//! EXIF orientation, and golden corpus parity (Task A3).

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use anpr::image_input::{
    MAX_IMAGE_PIXELS, bgra_to_rgb, decode_image, gray_to_rgb, load_rgb_bytes, load_rgb_path,
    make_dummy_frame,
};
use image::{ImageBuffer, ImageEncoder, ImageFormat, Rgb, RgbImage};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Debug, Deserialize)]
struct DecodeGolden {
    images: BTreeMap<String, DecodeGoldenEntry>,
}

#[derive(Debug, Deserialize)]
struct DecodeGoldenEntry {
    width: u32,
    height: u32,
    mean_rgb: [f64; 3],
    rgb_sha256: String,
}

#[derive(Debug, Deserialize)]
struct Exif6Golden {
    oriented_width: u32,
    oriented_height: u32,
    oriented_rgb_mean: [f64; 3],
    oriented_rgb_sha256: String,
}

fn crate_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn encode_rgb(width: u32, height: u32, color: [u8; 3], format: ImageFormat) -> Vec<u8> {
    let img: RgbImage = ImageBuffer::from_pixel(width, height, Rgb(color));
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), format)
        .expect("encode test image");
    out
}

fn minimal_gif_20x20() -> Vec<u8> {
    // Valid 20x20 GIF89a with a 2-color global color table and valid LZW stream.
    let mut data = Vec::new();
    data.extend_from_slice(b"GIF89a");
    data.extend_from_slice(&20u16.to_le_bytes());
    data.extend_from_slice(&20u16.to_le_bytes());
    data.extend_from_slice(&[0x80, 0x00, 0x00]); // GCT flag, 2 colors
    data.extend_from_slice(&[0, 0, 0, 255, 255, 255]); // black, white
    data.extend_from_slice(&[0x2C, 0, 0, 0, 0]); // image descriptor
    data.extend_from_slice(&20u16.to_le_bytes());
    data.extend_from_slice(&20u16.to_le_bytes());
    data.push(0x00); // local color table off
    data.push(0x02); // LZW min code size = 2
    // Clear(4), 400 zeros in runs, EOI(5): valid minimal image data sub-block.
    let lzw_payload: [u8; 7] = [0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x05];
    data.push(lzw_payload.len() as u8);
    data.extend_from_slice(&lzw_payload);
    data.push(0x00); // block terminator
    data.push(0x3B); // GIF trailer
    data
}

fn build_png_with_ihdr(width: u32, height: u32, color_type: u8) -> Vec<u8> {
    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(color_type);
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    push_png_chunk(
        &mut png,
        b"IDAT",
        &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
    );
    push_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(chunk_type);
    crc_input.extend_from_slice(data);
    let crc = crc32(&crc_input);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn rgb_stats(img: &RgbImage) -> ([f64; 3], String) {
    let raw = img.as_raw();
    let pixel_count = (img.width() as f64) * (img.height() as f64);
    let mut sums = [0u64; 3];
    for px in raw.as_chunks::<3>().0 {
        sums[0] += u64::from(px[0]);
        sums[1] += u64::from(px[1]);
        sums[2] += u64::from(px[2]);
    }
    let means = [
        sums[0] as f64 / pixel_count,
        sums[1] as f64 / pixel_count,
        sums[2] as f64 / pixel_count,
    ];
    let mut hasher = Sha256::new();
    hasher.update(raw);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    (means, hex)
}

#[test]
fn empty_upload_is_rejected() {
    let err = decode_image(b"", None).expect_err("empty upload must fail");
    assert_eq!(err.message(), "Uploaded image file is empty.");
    assert_eq!(err.status_code(), 400);
}

#[test]
fn content_type_check_runs_before_empty_check_and_matches_allowlist() {
    let err = decode_image(b"", Some("text/plain; charset=utf-8"))
        .expect_err("bad content type must fail before empty check");
    assert_eq!(
        err.message(),
        "Unsupported content type 'text/plain; charset=utf-8'. Allowed types: image/jpeg, image/png, image/webp, image/bmp."
    );

    let jpg = encode_rgb(16, 16, [10, 20, 30], ImageFormat::Jpeg);
    for ct in [
        Some("image/jpeg"),
        Some("IMAGE/JPEG; charset=binary"),
        Some("image/jpg"),
        Some("image/pjpeg"),
        Some("image/png"),
        Some("image/x-png"),
        Some("image/webp"),
        Some("image/bmp"),
        Some("image/x-ms-bmp"),
        Some("application/octet-stream"),
        Some(""),
        None,
    ] {
        let img = decode_image(&jpg, ct).expect("allowed content type must pass");
        assert_eq!(img.dimensions(), (16, 16));
    }
}

#[test]
fn full_resolution_image_is_not_modified() {
    let bytes = encode_rgb(1920, 1080, [100, 100, 100], ImageFormat::Jpeg);
    let out = decode_image(&bytes, None).expect("1080p decode");
    assert_eq!(out.dimensions(), (1920, 1080));
}

#[test]
fn small_image_is_not_upscaled() {
    let bytes = encode_rgb(320, 240, [100, 100, 100], ImageFormat::Jpeg);
    let out = decode_image(&bytes, None).expect("320x240 decode");
    assert_eq!(out.dimensions(), (320, 240));
}

#[test]
fn undecodable_bytes_raise_invalid_image() {
    let err = decode_image(b"this is not an image", None).expect_err("garbage must fail");
    assert_eq!(err.message(), "Uploaded file is not a valid image.");
    assert!(!err.message().contains("BytesIO"));
    assert!(!err.message().contains("0x"));
    assert!(!err.message().contains("ImageError"));
}

#[test]
fn corrupt_jpeg_keeps_prefix_without_hex_or_debug_leaks() {
    let corrupt =
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xda\x00\x02";
    let err = decode_image(corrupt, Some("image/jpeg")).expect_err("corrupt jpeg must fail");
    assert!(
        err.message()
            .starts_with("Uploaded file is not a valid image:"),
        "unexpected message: {}",
        err.message()
    );
    assert!(!err.message().contains("0x"));
    assert!(!err.message().contains("BytesIO"));
    assert!(!err.message().contains("DecodingError"));
}

#[test]
fn multi_picture_jpeg_is_accepted() {
    // An MPO is a JPEG SOI stream followed by a second embedded JPEG image.
    let mut mpo = encode_rgb(64, 48, [255, 0, 0], ImageFormat::Jpeg);
    let second = encode_rgb(64, 48, [0, 0, 255], ImageFormat::Jpeg);
    mpo.extend_from_slice(&second);
    let out = decode_image(&mpo, Some("image/jpeg")).expect("MPO must be accepted");
    assert_eq!(out.dimensions(), (64, 48));
}

/// Rewrite the SOF0 frame header of a baseline JPEG to declare other dimensions.
fn jpeg_with_declared_size(width: u16, height: u16) -> Vec<u8> {
    let mut jpg = encode_rgb(16, 16, [10, 20, 30], ImageFormat::Jpeg);
    let sof = jpg
        .windows(2)
        .position(|w| w == [0xFF, 0xC0])
        .expect("baseline SOF0 marker");
    // marker(2) + length(2) + precision(1) precede height then width.
    jpg[sof + 5..sof + 7].copy_from_slice(&height.to_be_bytes());
    jpg[sof + 7..sof + 9].copy_from_slice(&width.to_be_bytes());
    jpg
}

#[test]
fn jpeg_header_over_pixel_cap_is_rejected_before_any_pixel_buffer() {
    // The SOF dimensions are checked before libjpeg sees the file, so the budget
    // message also wins over libjpeg's own 65,500 px axis limit (65,501, 65,535).
    for (w, h) in [
        (20_000u16, 20_000u16),
        (5_001, 5_000),
        (8_193, 8_192),
        (65_500, 65_500),
        (65_501, 65_501),
        (65_535, 65_535),
        (65_501, 1),
    ] {
        let jpg = jpeg_with_declared_size(w, h);
        for err in [
            decode_image(&jpg, Some("image/jpeg")).expect_err("jpeg bomb"),
            load_rgb_bytes(&jpg).expect_err("jpeg bomb via load_rgb_bytes"),
        ] {
            let over_cap = u64::from(w) * u64::from(h) > MAX_IMAGE_PIXELS;
            if over_cap {
                assert!(
                    err.message()
                        .starts_with("Image dimensions exceed permitted budget:"),
                    "unexpected error for {w}x{h}: {}",
                    err.message()
                );
            } else {
                // 65,501 x 1 is under the pixel cap; libjpeg rejects the axis.
                assert!(
                    err.message()
                        .ends_with(": corrupted or truncated image data."),
                    "unexpected error for {w}x{h}: {}",
                    err.message()
                );
            }
        }
    }
}

#[test]
fn jpeg_at_the_pixel_cap_edge_passes_the_budget_check() {
    // 5000 x 5000 = exactly MAX_IMAGE_PIXELS is not a budget error, and neither
    // is 5000 x 4999 (one row under) or 6000 x 4000 (24 MP, the largest common
    // camera frame the cap is sized for). The 600 byte file holds one 16x16 MCU
    // grid of entropy data; like Pillow, the decoder accepts the libjpeg
    // "premature end of data segment" warning and fills the rest.
    assert_eq!(MAX_IMAGE_PIXELS, 5_000 * 5_000);
    for (w, h) in [(5_000u16, 5_000u16), (5_000, 4_999), (6_000, 4_000)] {
        let jpg = jpeg_with_declared_size(w, h);
        let img = decode_image(&jpg, Some("image/jpeg"))
            .unwrap_or_else(|err| panic!("{w}x{h} is within budget: {}", err.message()));
        assert_eq!(img.dimensions(), (u32::from(w), u32::from(h)));
    }
}

const CORRUPT_UPLOAD_MESSAGE: &str =
    "Uploaded file is not a valid image: corrupted or truncated image data.";

fn corpus_image(name: &str) -> Vec<u8> {
    fs::read(crate_root().join("../../tests/images").join(name)).expect("read corpus image")
}

/// Offset of the first SOS marker, walking segments that follow each other
/// directly (true of the undamaged corpus files).
fn jpeg_sos_offset(jpg: &[u8]) -> usize {
    let mut pos = 2;
    loop {
        assert_eq!(jpg[pos], 0xFF, "marker at {pos}");
        if jpg[pos + 1] == 0xDA {
            return pos;
        }
        pos += 2 + usize::from(u16::from_be_bytes([jpg[pos + 2], jpg[pos + 3]]));
    }
}

/// Offset of the first byte after the first SOS segment header.
fn jpeg_scan_start(jpg: &[u8]) -> usize {
    let sos = jpeg_sos_offset(jpg);
    sos + 2 + usize::from(u16::from_be_bytes([jpg[sos + 2], jpg[sos + 3]]))
}

/// Offset of the first DHT or SOS marker after the first scan header: where the
/// first scan of a progressive file ends.
fn jpeg_first_scan_end(jpg: &[u8]) -> usize {
    let start = jpeg_scan_start(jpg);
    start
        + jpg[start..]
            .windows(2)
            .position(|pair| pair == [0xFF, 0xC4] || pair == [0xFF, 0xDA])
            .expect("a progressive JPEG has a marker after its first scan")
}

/// A COM segment whose 6-byte payload holds two `FF D9` pairs.
const COM_HIDING_EOI: [u8; 10] = [0xFF, 0xFE, 0x00, 0x08, 0xFF, 0xD9, 0xFF, 0xD9, 0x00, 0x00];

/// Deterministic damage applied to a corpus JPEG. The same rules, written in
/// Python, produced the Pillow ground truth in `PILLOW_ACCEPTS`/`PILLOW_REJECTS`/
/// `STRICTER_THAN_PILLOW` (input `tests/images/1.jpg`) and the `PROGRESSIVE_*`
/// tables (input `tests/images/2.jpg`); generator: Pillow 13.0.0, libjpeg-turbo
/// 3.2.0, in the `argus-oracle` image, `--network none`, repo mounted read-only.
/// `a+b` applies `a`, then `b` to its result.
///
/// ```python
/// start = <offset after the first SOS segment>; span = len(data) - 2 - start
/// sos = <offset of the first SOS marker>
/// end = min(data.find(m, start) for m in (b"\xff\xc4", b"\xff\xda") if found)
/// flipN:      x = N; repeat 3 times:
///               x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
///               data[start + ((x >> 8) % span)] = x >> 24
/// midcut:     data[:start + span // 2] + data[start + span // 2 + 100:]
/// junk:       data[:-2] + b"JUNKJUNKJUNKJUNK" + data[-2:]
/// trailing:   data + b"\xa5" * 64
/// rst:        data[:start + span // 10] + b"\xff\xd5" + data[start + span // 10:]
/// trunc_half: data[:len // 2]    trunc10: data[:-10]    trunc_eoi: data[:-2]
/// junk_app0:  app0_end = 4 + u16be(data[4:6]); data[:app0_end] + b"\x00\x01\x02" + data[app0_end:]
/// junk_sos:   data[:sos] + b"\x00\x07" + data[sos:]
/// scan1_rst:  mid = (start + end) // 2; data[:mid] + b"\xff\xd5" + data[mid:]
/// scan1_com:  data[:end] + b"\xff\xfe\x00\x08\xff\xd9\xff\xd9\x00\x00"
/// eoi:        data + b"\xff\xd9"
/// truth:      sha256(ImageOps.exif_transpose(Image.open(BytesIO(b))).convert("RGB").tobytes())
/// ```
fn damaged_variant(data: &[u8], name: &str) -> Vec<u8> {
    name.split('+')
        .fold(data.to_vec(), |current, step| damage_step(&current, step))
}

/// Damage that adds bytes to the marker structure rather than the scan data.
fn structural_damage_step(data: &[u8], step: &str) -> Option<Vec<u8>> {
    let insert = |at: usize, bytes: &[u8]| [&data[..at], bytes, &data[at..]].concat();
    match step {
        "junk_app0" => {
            let app0_end = 4 + usize::from(u16::from_be_bytes([data[4], data[5]]));
            Some(insert(app0_end, &[0x00, 0x01, 0x02]))
        }
        "junk_sos" => Some(insert(jpeg_sos_offset(data), &[0x00, 0x07])),
        "scan1_rst" => {
            let mid = (jpeg_scan_start(data) + jpeg_first_scan_end(data)) / 2;
            Some(insert(mid, &[0xFF, 0xD5]))
        }
        "scan1_com" => Some([&data[..jpeg_first_scan_end(data)], &COM_HIDING_EOI[..]].concat()),
        "eoi" => Some([data, &[0xFF, 0xD9][..]].concat()),
        _ => None,
    }
}

fn damage_step(data: &[u8], step: &str) -> Vec<u8> {
    if let Some(damaged) = structural_damage_step(data, step) {
        return damaged;
    }
    let start = jpeg_scan_start(data);
    let span = data.len() - 2 - start;
    if let Some(seed) = step.strip_prefix("flip") {
        let mut out = data.to_vec();
        let mut x: u32 = seed.parse().expect("flip seed");
        for _ in 0..3 {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out[start + ((x >> 8) as usize % span)] = (x >> 24) as u8;
        }
        return out;
    }
    match step {
        "midcut" => {
            let at = start + span / 2;
            [&data[..at], &data[at + 100..]].concat()
        }
        "junk" => [
            &data[..data.len() - 2],
            b"JUNKJUNKJUNKJUNK",
            &data[data.len() - 2..],
        ]
        .concat(),
        "trailing" => [data, &[0xA5u8; 64][..]].concat(),
        "rst" => {
            let at = start + span / 10;
            [&data[..at], &[0xFF, 0xD5][..], &data[at..]].concat()
        }
        "trunc_half" => data[..data.len() / 2].to_vec(),
        "trunc10" => data[..data.len() - 10].to_vec(),
        "trunc_eoi" => data[..data.len() - 2].to_vec(),
        other => panic!("unknown damage step {other}"),
    }
}

/// Variants of 1.jpg that Pillow decodes (libjpeg warnings only), with its RGB sha256.
const PILLOW_ACCEPTS: &[(&str, &str)] = &[
    (
        "flip1",
        "0560b203ebd6c45c3bcca849e9337d7b22435732c9cfcd14fc09946ab0ef5d15",
    ),
    (
        "flip2",
        "d57bf293243874c8458066354a9462c09f66633d5bd84f185fc89e31abd4f3ba",
    ),
    (
        "flip3",
        "3e397355ffd5be3d7afe85ae0793743f9f9e8c524af708870ff8be729c14f9ee",
    ),
    (
        "flip5",
        "09a2285d9d78627cf1de4bcb0c2c10904bc0c254bd3ea2075f9b23ce9ee1df2b",
    ),
    (
        "flip6",
        "a36c4910c0cc73ba2fdc7e7eafff5bc6e93094513b2557aadddcc58e213f971a",
    ),
    (
        "flip7",
        "151e1f3a14dbd4e7413107c75def7b078aacd50545657ddb2b3ec72436885603",
    ),
    (
        "flip8",
        "b30968d3a133eace8b08f52ec3f292ac2058f4abdf0d44315c9e3d9cf88cf50d",
    ),
    (
        "midcut",
        "8c2e39441840551781c9800969f5017286eb9ba9a6255ab18a9c6d33c4ae5f06",
    ),
    (
        "junk",
        "15fd0b35e2a09decf4d3ec7ffbc71bb05150c936d6e136ed57dc0629a25fa0ff",
    ),
    (
        "trailing",
        "15fd0b35e2a09decf4d3ec7ffbc71bb05150c936d6e136ed57dc0629a25fa0ff",
    ),
    // Stray bytes between header segments: libjpeg skips them like any junk in
    // front of a marker (one benign warning), so the pixels are the original's.
    (
        "junk_app0",
        "15fd0b35e2a09decf4d3ec7ffbc71bb05150c936d6e136ed57dc0629a25fa0ff",
    ),
    (
        "junk_sos",
        "15fd0b35e2a09decf4d3ec7ffbc71bb05150c936d6e136ed57dc0629a25fa0ff",
    ),
];

/// Variants Pillow raises on: flip4 ("broken data stream", a fatal libjpeg error
/// that follows a warning) and truncations ("image file is truncated"), including
/// truncation after an earlier corrupt-data warning, which hides TurboJPEG's own
/// "Premature end of JPEG file" warning and is caught by the EOI check instead.
const PILLOW_REJECTS: &[&str] = &[
    "flip4",
    "trunc_half",
    "trunc10",
    "trunc_eoi",
    "flip3+trunc_half",
    "midcut+trunc_eoi",
];

/// Damaged files without an EOI that Pillow still decodes, with the sha256 it
/// produced. Pillow only raises "truncated" when the entropy decoder needs bytes
/// past the end of the data; here the decoder stopped early (corrupt data, a stray
/// marker) or the junk tail supplied the bytes, so the missing EOI never mattered.
/// This decoder rejects every file whose first scan is not followed by an EOI: it
/// cannot see how far libjpeg read, and TurboJPEG's own "Premature end of JPEG
/// file" warning is hidden whenever an earlier warning fired (`rst+trunc_half` is
/// one: the stray marker's warning comes first). A half-decoded frame is the worse
/// failure for plate reading, so the stricter rule is deliberate and pinned here.
const STRICTER_THAN_PILLOW: &[(&str, &str)] = &[
    (
        "flip1+trunc_eoi",
        "0560b203ebd6c45c3bcca849e9337d7b22435732c9cfcd14fc09946ab0ef5d15",
    ),
    (
        "flip2+trunc10",
        "d57bf293243874c8458066354a9462c09f66633d5bd84f185fc89e31abd4f3ba",
    ),
    (
        "junk+trunc_eoi",
        "15fd0b35e2a09decf4d3ec7ffbc71bb05150c936d6e136ed57dc0629a25fa0ff",
    ),
    (
        "junk+trunc10",
        "15fd0b35e2a09decf4d3ec7ffbc71bb05150c936d6e136ed57dc0629a25fa0ff",
    ),
    (
        "rst+trunc_half",
        "de0380bda85a6f7e71a3b89f1caaf25dd63df6df3348871ce9ab98116fb993ac",
    ),
    (
        "rst+trunc_eoi",
        "de0380bda85a6f7e71a3b89f1caaf25dd63df6df3348871ce9ab98116fb993ac",
    ),
];

/// Variants of the progressive 2.jpg (735x1030, 10 scans) cut right after the
/// first scan, where a COM segment carrying `FF D9` bytes is appended. Those bytes
/// are segment payload, not an EOI. `scan1_rst` first puts a stray RST in the
/// middle of that scan: libjpeg warns there, so TurboJPEG's later "Premature end
/// of JPEG file" warning is hidden and only a marker walk sees the truncation.
/// Pillow raises "image file is truncated" on both cut files.
const PROGRESSIVE_PILLOW_REJECTS: &[&str] = &["scan1_com", "scan1_rst+scan1_com"];

/// The same cut files with a real EOI after the COM, which Pillow decodes.
const PROGRESSIVE_PILLOW_ACCEPTS: &[(&str, &str)] = &[
    (
        "scan1_com+eoi",
        "76a95973555b4fd8ad2aaf21e0a4c03a892b1d3de41c19ea1c7bd9f0792d31ff",
    ),
    (
        "scan1_rst+scan1_com+eoi",
        "99e140a85667320c13f4dd731c56a28dea8bb6651a9b8d6a29abeee8d69af8d3",
    ),
];

/// Decode variant `name` of `data` and compare it with Pillow's size and RGB sha256.
fn assert_decodes_to_pillow_pixels(data: &[u8], name: &str, size: (u32, u32), pillow_sha: &str) {
    let bytes = damaged_variant(data, name);
    assert_ne!(bytes, data, "{name} must actually damage the file");
    let img = decode_image(&bytes, Some("image/jpeg"))
        .unwrap_or_else(|err| panic!("{name}: Pillow accepts, got {}", err.message()));
    assert_eq!(img.dimensions(), size, "{name}");
    assert_eq!(rgb_stats(&img).1, pillow_sha, "{name} differs from Pillow");
}

/// Variant `name` of `data` must fail with the standard corrupt-upload message.
fn assert_rejected_as_corrupt(data: &[u8], name: &str, why: &str) {
    let result = decode_image(&damaged_variant(data, name), Some("image/jpeg"));
    let Err(err) = result else {
        panic!("{name}: {why}, but it decoded");
    };
    assert_eq!(err.message(), CORRUPT_UPLOAD_MESSAGE, "{name}");
}

#[test]
fn damaged_jpegs_pillow_accepts_decode_to_pillows_exact_pixels() {
    let data = corpus_image("1.jpg");
    for &(name, pillow_sha) in PILLOW_ACCEPTS {
        assert_decodes_to_pillow_pixels(&data, name, (800, 800), pillow_sha);
    }
}

#[test]
fn damaged_jpegs_pillow_rejects_are_rejected_with_the_standard_message() {
    let data = corpus_image("1.jpg");
    for &name in PILLOW_REJECTS {
        assert_rejected_as_corrupt(&data, name, "Pillow raises on this file");
    }
}

#[test]
fn jpegs_without_an_eoi_are_rejected_even_where_pillow_tolerates_them() {
    let data = corpus_image("1.jpg");
    for &(name, _pillow_sha) in STRICTER_THAN_PILLOW {
        assert_rejected_as_corrupt(&data, name, "a JPEG without its EOI must be rejected");
    }
}

#[test]
fn eoi_bytes_inside_a_segment_do_not_end_a_truncated_progressive_jpeg() {
    let data = corpus_image("2.jpg");
    for &name in PROGRESSIVE_PILLOW_REJECTS {
        assert_rejected_as_corrupt(&data, name, "Pillow raises \"image file is truncated\"");
    }
    for &(name, pillow_sha) in PROGRESSIVE_PILLOW_ACCEPTS {
        assert_decodes_to_pillow_pixels(&data, name, (735, 1030), pillow_sha);
    }
}

fn progressive_jpeg() -> Vec<u8> {
    let image = turbojpeg::Image::mandelbrot(64, 64, turbojpeg::PixelFormat::RGB);
    let mut compressor = turbojpeg::Compressor::new().expect("compressor");
    compressor.set_progressive(true).expect("progressive");
    compressor
        .compress_to_vec(image.as_deref())
        .expect("compress progressive")
}

/// `jpg` with its last scan (SOS segment + entropy data) repeated `extra` more times.
fn with_repeated_last_scan(jpg: &[u8], extra: usize) -> Vec<u8> {
    let body = &jpg[..jpg.len() - 2];
    let last_sos = body
        .windows(2)
        .rposition(|pair| pair == [0xFF, 0xDA])
        .expect("progressive JPEG has an SOS");
    let mut out = body.to_vec();
    for _ in 0..extra {
        out.extend_from_slice(&body[last_sos..]);
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

#[test]
fn progressive_scan_limit_rejects_scan_bombs_but_accepts_normal_progressive() {
    let normal = progressive_jpeg();
    let img = decode_image(&normal, Some("image/jpeg")).expect("normal progressive decodes");
    assert_eq!(img.dimensions(), (64, 64));

    // Control: a repeated final scan well under the 100-scan limit still decodes.
    let under = with_repeated_last_scan(&normal, 50);
    assert_eq!(
        decode_image(&under, Some("image/jpeg"))
            .expect("under the scan limit")
            .dimensions(),
        (64, 64)
    );

    let bomb = with_repeated_last_scan(&normal, 150);
    let err = decode_image(&bomb, Some("image/jpeg")).expect_err("scan bomb must be rejected");
    assert_eq!(err.message(), CORRUPT_UPLOAD_MESSAGE);
}

#[test]
fn cmyk_jpeg_is_decoded_by_the_image_crate_fallback() {
    let pixels = vec![40u8; 16 * 16 * 4];
    let cmyk = turbojpeg::Image {
        pixels: pixels.as_slice(),
        width: 16,
        pitch: 16 * 4,
        height: 16,
        format: turbojpeg::PixelFormat::CMYK,
    };
    let mut compressor = turbojpeg::Compressor::new().expect("compressor");
    compressor
        .set_subsamp(turbojpeg::Subsamp::None)
        .expect("subsamp");
    let jpg = compressor.compress_to_vec(cmyk).expect("compress CMYK");
    // The image crate decodes it. This path is not Pillow-parity (the CMYK to RGB
    // conversion differs), it only has to stay a stable, panic-free fallback.
    let img = decode_image(&jpg, Some("image/jpeg")).expect("CMYK fallback decodes");
    assert_eq!(img.dimensions(), (16, 16));
    assert_eq!(img.get_pixel(0, 0).0, [6, 6, 6]);
}

#[test]
fn decode_image_rejects_gif() {
    let gif = minimal_gif_20x20();
    let err = decode_image(&gif, None).expect_err("GIF must be rejected");
    assert_eq!(
        err.message(),
        "Unsupported image format 'GIF'. Allowed formats: BMP, JPEG, MPO, PNG, WEBP."
    );
}

#[test]
fn decode_image_accepts_png_webp_and_bmp() {
    for fmt in [ImageFormat::Png, ImageFormat::WebP, ImageFormat::Bmp] {
        let bytes = encode_rgb(32, 24, [12, 34, 56], fmt);
        let img = decode_image(&bytes, None).expect("supported format must decode");
        assert_eq!(img.dimensions(), (32, 24));
    }
}

#[test]
fn exif_orientation_6_yields_rotated_dims_and_matches_golden() {
    let fixtures = crate_root().join("tests/golden/fixtures");
    let jpg_bytes = fs::read(fixtures.join("exif6.jpg")).expect("read exif6.jpg");
    let golden: Exif6Golden = serde_json::from_str(
        &fs::read_to_string(fixtures.join("exif6.json")).expect("read exif6.json"),
    )
    .expect("parse exif6.json");

    let img = decode_image(&jpg_bytes, Some("image/jpeg")).expect("decode exif6.jpg");
    assert_eq!(img.width(), golden.oriented_width);
    assert_eq!(img.height(), golden.oriented_height);

    let (means, sha) = rgb_stats(&img);
    let max_diff = means
        .iter()
        .zip(golden.oriented_rgb_mean.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    println!(
        "exif6: sha_match={} max_mean_diff={:.6} rust_mean={:?} py_mean={:?}",
        sha == golden.oriented_rgb_sha256,
        max_diff,
        means,
        golden.oriented_rgb_mean
    );
    assert!(
        max_diff < 2.0,
        "exif6 rotated RGB mean drifted too far: {max_diff}"
    );
    assert_eq!(
        sha, golden.oriented_rgb_sha256,
        "exif6 oriented RGB is not bit-identical to the Pillow decode"
    );
}

#[test]
fn all_57_golden_images_match_pillow_rgb_sha256() {
    let golden_path = crate_root().join("tests/golden/decode.json");
    let golden: DecodeGolden =
        serde_json::from_str(&fs::read_to_string(&golden_path).expect("read decode.json"))
            .expect("parse decode.json");
    assert_eq!(golden.images.len(), 57);

    let images_dir = crate_root().join("../../tests/images");
    let mut sha_matches = 0usize;
    let mut max_mean_diff = 0.0f64;

    for (name, entry) in &golden.images {
        let bytes = fs::read(images_dir.join(name)).expect("read test image");
        let img = decode_image(&bytes, Some("image/jpeg")).expect("decode test image");
        assert_eq!(img.width(), entry.width, "width mismatch on {name}");
        assert_eq!(img.height(), entry.height, "height mismatch on {name}");

        let (means, sha) = rgb_stats(&img);
        if sha == entry.rgb_sha256 {
            sha_matches += 1;
        }
        let diff = means
            .iter()
            .zip(entry.mean_rgb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        if diff > max_mean_diff {
            max_mean_diff = diff;
        }
    }

    println!(
        "golden decode.json: 57/57 dimensions exact; rgb_sha256 matches={}/57; max_per_channel_mean_diff={:.6}",
        sha_matches, max_mean_diff
    );
    assert_eq!(
        sha_matches, 57,
        "JPEG decode must be bit-identical to Pillow (libjpeg-turbo) on every golden image"
    );
}

#[test]
fn png_header_declaring_178m_pixels_and_over_cap_are_rejected_before_allocation() {
    // 17,800 x 10,000 = 178,000,000 pixels (~178M px), plus 5001 x 5000, which is
    // 5,000 pixels over the 25,000,000 pixel cap.
    for (w, h) in [
        (17_800, 10_000),
        (17_896, 10_000),
        (8_193, 8_192),
        (5_001, 5_000),
    ] {
        let png = build_png_with_ihdr(w, h, 2);
        let err = decode_image(&png, Some("image/png")).expect_err("pixel bomb must be rejected");
        assert!(
            err.message()
                .starts_with("Image dimensions exceed permitted budget:"),
            "unexpected error for {w}x{h}: {}",
            err.message()
        );
    }
    assert_eq!(MAX_IMAGE_PIXELS, 25_000_000);
}

#[test]
fn load_rgb_grayscale_bgra_file_paths_and_make_dummy_frame() {
    let dummy = make_dummy_frame(64, 128);
    assert_eq!(dummy.dimensions(), (128, 64));
    assert!(dummy.as_raw().iter().all(|&b| b == 0));

    // BGRA -> RGB (blue=255 in channel 0 -> RGB (0, 0, 255))
    let mut bgra = vec![0u8; 4 * 4 * 4];
    for px in bgra.as_chunks_mut::<4>().0 {
        px[0] = 255;
        px[3] = 255;
    }
    let rgb = bgra_to_rgb(4, 4, &bgra).expect("bgra conversion");
    assert_eq!(rgb.get_pixel(0, 0).0, [0, 0, 255]);

    // Grayscale -> RGB
    let gray = vec![42u8; 30 * 30];
    let img_gray = gray_to_rgb(30, 30, &gray).expect("gray conversion");
    assert_eq!(img_gray.dimensions(), (30, 30));
    assert_eq!(img_gray.get_pixel(0, 0).0, [42, 42, 42]);

    // Grayscale PNG bytes via load_rgb_bytes
    let mut gray_png = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(&mut gray_png);
    encoder
        .write_image(&gray, 30, 30, image::ExtendedColorType::L8)
        .expect("encode gray png");
    let decoded_gray = load_rgb_bytes(&gray_png).expect("load_rgb_bytes grayscale");
    assert_eq!(decoded_gray.dimensions(), (30, 30));

    // File path loading and nonexistent file error
    let dir = tempfile::tempdir().expect("tempdir");
    let file_path = dir.path().join("test_img.jpg");
    fs::write(
        &file_path,
        encode_rgb(100, 100, [255, 0, 0], ImageFormat::Jpeg),
    )
    .expect("write temp jpg");
    let img_file = load_rgb_path(&file_path).expect("load_rgb_path");
    assert_eq!(img_file.dimensions(), (100, 100));

    let missing_err =
        load_rgb_path(&dir.path().join("nonexistent.jpg")).expect_err("missing file must fail");
    assert!(
        missing_err
            .message()
            .starts_with("Could not decode uploaded image")
    );

    // Bomb via load_rgb_bytes
    let bomb = build_png_with_ihdr(17_896, 10_000, 2);
    let bomb_err = load_rgb_bytes(&bomb).expect_err("bomb via load_rgb_bytes");
    assert!(
        bomb_err
            .message()
            .starts_with("Image dimensions exceed permitted budget:")
    );
}

proptest! {
    #[test]
    fn random_bytes_and_content_types_never_panic(
        bytes in proptest::collection::vec(any::<u8>(), 0..2048),
        ct in proptest::option::of(".*"),
    ) {
        let _ = decode_image(&bytes, ct.as_deref());
    }

    #[test]
    fn mutated_valid_jpeg_never_panics_leaks_or_returns_a_malformed_image(
        flips in proptest::collection::vec((any::<proptest::sample::Index>(), any::<u8>()), 0..8),
        cut in proptest::option::of(any::<proptest::sample::Index>()),
        app1_len in proptest::option::of(any::<u16>()),
    ) {
        let mut bytes = fs::read(crate_root().join("tests/golden/fixtures/exif6.jpg"))
            .expect("read exif6.jpg");
        let app1 = bytes
            .windows(2)
            .position(|pair| pair == [0xFF, 0xE1])
            .expect("exif6.jpg has an APP1 segment");
        if let Some(len) = app1_len {
            bytes[app1 + 2..app1 + 4].copy_from_slice(&len.to_be_bytes());
        }
        for (at, value) in &flips {
            let i = at.index(bytes.len());
            bytes[i] = *value;
        }
        if let Some(at) = cut {
            bytes.truncate(at.index(bytes.len() + 1));
        }
        match decode_image(&bytes, None) {
            Ok(img) => {
                let (w, h) = img.dimensions();
                prop_assert!(u64::from(w) * u64::from(h) <= MAX_IMAGE_PIXELS);
                prop_assert_eq!(img.as_raw().len(), (w as usize) * (h as usize) * 3);
            }
            Err(err) => {
                let msg = err.message();
                prop_assert!(
                    msg.starts_with("Uploaded file is not a valid image")
                        || msg.starts_with("Image dimensions exceed permitted budget:")
                        || msg.starts_with("Unsupported image format"),
                    "unexpected error: {msg}"
                );
                prop_assert!(!msg.contains("0x"), "leaked hex in error: {msg}");
                prop_assert!(!msg.contains("TurboJPEG"), "leaked library text in error: {msg}");
                prop_assert!(!msg.contains('{'), "leaked Debug brace in error: {msg}");
            }
        }
    }

    #[test]
    fn random_bytes_never_leak_debug_or_hex_in_error(
        bytes in proptest::collection::vec(any::<u8>(), 0..2048),
    ) {
        if let Err(err) = decode_image(&bytes, None) {
            let msg = err.message();
            prop_assert!(!msg.contains("0x"), "leaked hex in error: {msg}");
            prop_assert!(!msg.contains("BytesIO"), "leaked BytesIO in error: {msg}");
            prop_assert!(!msg.contains("ImageError"), "leaked ImageError in error: {msg}");
            prop_assert!(!msg.contains('{'), "leaked Debug brace in error: {msg}");
        }
    }
}

/// Write the probe image for `measure_max_image_peak_rss`: `dims` is `WxH`.
fn write_rss_probe_image(path: &str, dims: &str) {
    let mut parts = dims.split('x');
    let w: u32 = parts.next().unwrap().parse().unwrap();
    let h: u32 = parts.next().unwrap().parse().unwrap();
    if path.ends_with(".jpg") {
        let raw: Vec<u8> = (0..(w as usize) * (h as usize) * 3)
            .map(|i| ((i / 3) % 251 + (i / 3 / w as usize) % 241 + i % 3 * 17) as u8)
            .collect();
        let image = turbojpeg::Image {
            pixels: raw.as_slice(),
            width: w as usize,
            pitch: w as usize * 3,
            height: h as usize,
            format: turbojpeg::PixelFormat::RGB,
        };
        let mut compressor = turbojpeg::Compressor::new().expect("compressor");
        compressor
            .set_progressive(std::env::var("RSS_JPEG_PROGRESSIVE").is_ok_and(|v| v == "1"))
            .expect("progressive flag");
        let jpg = compressor.compress_to_vec(image).expect("compress jpeg");
        fs::write(path, jpg).expect("write jpeg");
        println!("WROTE_JPEG {path} {w}x{h}");
        return;
    }
    let raw = vec![128u8; (w as usize) * (h as usize) * 3];
    let file = fs::File::create(path).expect("create png");
    let encoder = image::codecs::png::PngEncoder::new(std::io::BufWriter::new(file));
    encoder
        .write_image(&raw, w, h, image::ExtendedColorType::Rgb8)
        .expect("write png");
    println!("WROTE_PNG {path} {w}x{h}");
}

/// Peak-RSS probe, run explicitly in Docker. Two phases over one file path:
/// `RSS_WRITE_DIMS=WxH RSS_PNG_PATH=x.png|x.jpg` writes an image (a `.jpg` path
/// writes a JPEG, progressive when `RSS_JPEG_PROGRESSIVE=1`), then the same path
/// without `RSS_WRITE_DIMS` decodes it in a fresh process and prints `VmHWM`.
#[test]
#[ignore = "RSS measurement helper run explicitly in Docker"]
fn measure_max_image_peak_rss() {
    fn read_vm_hwm_kib() -> Option<u64> {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let num = rest.split_whitespace().next()?;
                return num.parse().ok();
            }
        }
        None
    }

    let path = std::env::var("RSS_PNG_PATH").expect("set RSS_PNG_PATH");
    let is_jpeg = path.ends_with(".jpg");
    if let Ok(dims) = std::env::var("RSS_WRITE_DIMS") {
        write_rss_probe_image(&path, &dims);
        return;
    }

    let file_bytes = fs::read(&path).expect("read image");
    let rss_before_kib = read_vm_hwm_kib().unwrap_or(0);
    let content_type = if is_jpeg { "image/jpeg" } else { "image/png" };
    let decoded = decode_image(&file_bytes, Some(content_type)).expect("decode image");
    let rss_after_kib = read_vm_hwm_kib().unwrap_or(0);
    let (w, h) = decoded.dimensions();
    let rgb_copy_bytes = u64::from(w) * u64::from(h) * 3;
    println!(
        "RSS_PROBE: dims={}x{} pixels={} file_bytes={} rss_before_kib={} rss_after_kib={} peak_rss_mib={:.2} rgb_copy_mib={:.2}",
        w,
        h,
        u64::from(w) * u64::from(h),
        file_bytes.len(),
        rss_before_kib,
        rss_after_kib,
        rss_after_kib as f64 / 1024.0,
        rgb_copy_bytes as f64 / (1024.0 * 1024.0)
    );
}

#[allow(dead_code)]
fn _unused_path_helper(_p: &Path) {}
