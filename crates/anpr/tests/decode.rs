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
    // 20,000 x 20,000 = 400M px declared by a ~600 byte file; the header alone must reject it.
    for (w, h) in [(20_000u16, 20_000u16), (8_193, 8_192), (65_500, 65_500)] {
        let jpg = jpeg_with_declared_size(w, h);
        for err in [
            decode_image(&jpg, Some("image/jpeg")).expect_err("jpeg bomb"),
            load_rgb_bytes(&jpg).expect_err("jpeg bomb via load_rgb_bytes"),
        ] {
            assert!(
                err.message()
                    .starts_with("Image dimensions exceed permitted budget:"),
                "unexpected error for {w}x{h}: {}",
                err.message()
            );
        }
    }
}

#[test]
fn jpeg_at_the_pixel_cap_edge_passes_the_budget_check() {
    // 8192 x 8192 = exactly MAX_IMAGE_PIXELS: header is accepted, the truncated
    // entropy data then fails as corrupt (not as a budget error).
    let jpg = jpeg_with_declared_size(8_192, 8_192);
    let err = decode_image(&jpg, Some("image/jpeg")).expect_err("declared size has no pixel data");
    assert_eq!(
        err.message(),
        "Uploaded file is not a valid image: corrupted or truncated image data."
    );
}

#[test]
fn truncated_jpeg_is_rejected_not_padded() {
    let jpg = encode_rgb(64, 64, [200, 100, 50], ImageFormat::Jpeg);
    let err = decode_image(&jpg[..jpg.len() / 2], Some("image/jpeg"))
        .expect_err("truncated JPEG must fail like Pillow");
    assert_eq!(
        err.message(),
        "Uploaded file is not a valid image: corrupted or truncated image data."
    );
}

#[test]
fn cmyk_jpeg_falls_back_to_image_crate_without_panicking() {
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
    // Either the image crate decodes it (16x16) or it reports a client-safe error.
    match decode_image(&jpg, Some("image/jpeg")) {
        Ok(img) => assert_eq!(img.dimensions(), (16, 16)),
        Err(err) => assert!(
            err.message()
                .starts_with("Uploaded file is not a valid image:"),
            "unexpected CMYK error: {}",
            err.message()
        ),
    }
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
    // 17,800 x 10,000 = 178,000,000 pixels (~178M px) and just over 64 MiPx cap.
    for (w, h) in [(17_800, 10_000), (17_896, 10_000), (8_193, 8_192)] {
        let png = build_png_with_ihdr(w, h, 2);
        let err = decode_image(&png, Some("image/png")).expect_err("pixel bomb must be rejected");
        assert!(
            err.message()
                .starts_with("Image dimensions exceed permitted budget:"),
            "unexpected error for {w}x{h}: {}",
            err.message()
        );
    }
    assert_eq!(MAX_IMAGE_PIXELS, 67_108_864);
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
    fn jpeg_prefixed_random_bytes_never_panic_or_leak(
        tail in proptest::collection::vec(any::<u8>(), 0..2048),
    ) {
        let mut bytes = vec![0xFF, 0xD8, 0xFF, 0xE1];
        bytes.extend_from_slice(&tail);
        if let Err(err) = decode_image(&bytes, None) {
            let msg = err.message();
            prop_assert!(!msg.contains("0x"), "leaked hex in error: {msg}");
            prop_assert!(!msg.contains("TurboJPEG"), "leaked library text in error: {msg}");
            prop_assert!(!msg.contains('{'), "leaked Debug brace in error: {msg}");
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
    if let Ok(dims) = std::env::var("RSS_WRITE_DIMS") {
        let mut parts = dims.split('x');
        let w: u32 = parts.next().unwrap().parse().unwrap();
        let h: u32 = parts.next().unwrap().parse().unwrap();
        let raw = vec![128u8; (w as usize) * (h as usize) * 3];
        let file = fs::File::create(&path).expect("create png");
        let encoder = image::codecs::png::PngEncoder::new(std::io::BufWriter::new(file));
        encoder
            .write_image(&raw, w, h, image::ExtendedColorType::Rgb8)
            .expect("write png");
        println!("WROTE_PNG {path} {w}x{h}");
        return;
    }

    let png_bytes = fs::read(&path).expect("read png");
    let rss_before_kib = read_vm_hwm_kib().unwrap_or(0);
    let decoded = decode_image(&png_bytes, Some("image/png")).expect("decode png");
    let rss_after_kib = read_vm_hwm_kib().unwrap_or(0);
    let (w, h) = decoded.dimensions();
    let rgb_copy_bytes = u64::from(w) * u64::from(h) * 3;
    println!(
        "RSS_PROBE: dims={}x{} pixels={} png_bytes={} rss_before_kib={} rss_after_kib={} peak_rss_mib={:.2} rgb_copy_mib={:.2}",
        w,
        h,
        u64::from(w) * u64::from(h),
        png_bytes.len(),
        rss_before_kib,
        rss_after_kib,
        rss_after_kib as f64 / 1024.0,
        rgb_copy_bytes as f64 / (1024.0 * 1024.0)
    );
}

#[allow(dead_code)]
fn _unused_path_helper(_p: &Path) {}
