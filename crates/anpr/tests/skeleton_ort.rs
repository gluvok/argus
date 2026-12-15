//! Platform proof (Task 0.2): ONNX Runtime via `ort` links and runs YOLO26n on
//! aarch64 Linux, through the verified loader.

use std::{error::Error, path::Path};

use image::{RgbImage, imageops::FilterType};
use ndarray::Array4;
use ort::{inputs, value::Tensor};

const REPO_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const IMAGE: &str = "tests/images/4.jpg";
const SIDE: u32 = 640;
const PAD: u8 = 114;
const ANCHORS: usize = 8400;
const CLASSES: usize = 80;
/// COCO bicycle, car, motorcycle, bus, truck.
const VEHICLE_CLASSES: [usize; 5] = [1, 2, 3, 5, 7];
const MIN_SCORE: f32 = 0.35;

/// Naive letterbox: aspect-preserving resize, centred on a grey 640x640 canvas.
fn letterbox(image: &RgbImage) -> Array4<f32> {
    let (width, height) = image.dimensions();
    let scale = f64::from(SIDE) / f64::from(width.max(height));
    let new_w = (f64::from(width) * scale).round() as u32;
    let new_h = (f64::from(height) * scale).round() as u32;
    let resized = image::imageops::resize(image, new_w, new_h, FilterType::Triangle);
    let (left, top) = ((SIDE - new_w) / 2, (SIDE - new_h) / 2);
    let side = SIDE as usize;
    let mut tensor = Array4::from_elem((1, 3, side, side), f32::from(PAD) / 255.0);
    for (x, y, pixel) in resized.enumerate_pixels() {
        for channel in 0..3 {
            tensor[[0, channel, (y + top) as usize, (x + left) as usize]] =
                f32::from(pixel[channel]) / 255.0;
        }
    }
    tensor
}

#[test]
fn yolo26n_runs_on_this_platform_and_finds_a_vehicle() -> Result<(), Box<dyn Error>> {
    // Default ARGUS_MODELS_DIR is `models`, relative to the repo root.
    std::env::set_current_dir(Path::new(REPO_ROOT))?;
    anpr::models::init_runtime()?;
    let mut session = anpr::models::load_verified("yolo26n")?;

    let image = image::open(IMAGE)?.to_rgb8();
    let input = Tensor::from_array(letterbox(&image))?;
    let outputs = session.run(inputs!["images" => input])?;
    let output = outputs["output0"].try_extract_array::<f32>()?;

    assert_eq!(output.shape(), [1, 4 + CLASSES, ANCHORS]);
    let vehicles = (0..ANCHORS)
        .filter(|&anchor| {
            let (class, score) = (0..CLASSES)
                .map(|class| (class, output[[0, 4 + class, anchor]]))
                .fold(
                    (0, f32::MIN),
                    |best, next| if next.1 > best.1 { next } else { best },
                );
            VEHICLE_CLASSES.contains(&class) && score >= MIN_SCORE
        })
        .count();
    println!(
        "output shape {:?}; vehicle anchors with score >= {MIN_SCORE}: {vehicles}",
        output.shape()
    );
    assert!(vehicles >= 1, "no vehicle anchor with score >= {MIN_SCORE}");
    Ok(())
}
