use std::io::Cursor;
use std::path::{Path, PathBuf};

use archon_core::{Error, RgbImage};
use archon_media::{decode_image, load_image};
use image::{DynamicImage, ImageBuffer, ImageFormat, Luma, LumaA, Rgb, Rgba};
use serde_json::Value;

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/processor/qwen3-vl")
}

fn fixture_cases(kind: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(fixture_root().join("cases.json")).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v[kind].as_array().unwrap().clone()
}

fn encode(img: DynamicImage, format: ImageFormat) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, format).unwrap();
    out.into_inner()
}

fn pil_over_white(v: u8, a: u8) -> u8 {
    let (v, a) = (v as f64, a as f64);
    ((v * a + 255.0 * (255.0 - a)) / 255.0).round_ties_even() as u8
}

fn rgb_pattern(w: u32, h: u32) -> ImageBuffer<Rgb<u8>, Vec<u8>> {
    ImageBuffer::from_fn(w, h, |x, y| Rgb([(x * 7 + y) as u8, (y * 13) as u8, (x ^ y) as u8]))
}

fn assert_invalid(result: archon_core::Result<RgbImage>, what: &str) {
    match result {
        Err(Error::Invalid(_)) => {}
        other => panic!("{what}: expected Error::Invalid, got {other:?}"),
    }
}

#[test]
fn rgb_png_decodes_to_its_exact_pixels() {
    let src = rgb_pattern(37, 11);
    let got = decode_image(&encode(DynamicImage::ImageRgb8(src.clone()), ImageFormat::Png)).unwrap();
    assert_eq!((got.width, got.height), (37, 11));
    assert_eq!(got.data, src.into_raw());
}

#[test]
fn lossless_webp_decodes_to_its_exact_pixels() {
    let src = rgb_pattern(16, 9);
    let got = decode_image(&encode(DynamicImage::ImageRgb8(src.clone()), ImageFormat::WebP)).unwrap();
    assert_eq!(got.hw(), (9, 16));
    assert_eq!(got.data, src.into_raw());
}

#[test]
fn grayscale_replicates_luma_into_three_channels() {
    let src: ImageBuffer<Luma<u8>, Vec<u8>> =
        ImageBuffer::from_fn(256, 2, |x, y| Luma([(x as u8).wrapping_add(y as u8)]));
    let got = decode_image(&encode(DynamicImage::ImageLuma8(src.clone()), ImageFormat::Png)).unwrap();
    let want: Vec<u8> = src.into_raw().into_iter().flat_map(|l| [l; 3]).collect();
    assert_eq!(got.data, want);
}

#[test]
fn rgba_alpha_is_composited_over_white_with_pil_rounding() {
    let src: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_fn(256, 256, |x, y| Rgba([x as u8, 255 - x as u8, (x / 2 + y / 2) as u8, y as u8]));
    let got = decode_image(&encode(DynamicImage::ImageRgba8(src.clone()), ImageFormat::Png)).unwrap();
    assert_eq!(got.hw(), (256, 256));
    for (px, out) in src.pixels().zip(got.data.chunks_exact(3)) {
        let [r, g, b, a] = px.0;
        assert_eq!(out, [pil_over_white(r, a), pil_over_white(g, a), pil_over_white(b, a)], "rgba {:?}", px.0);
    }
}

#[test]
fn gray_alpha_is_composited_over_white_with_pil_rounding() {
    let src: ImageBuffer<LumaA<u8>, Vec<u8>> = ImageBuffer::from_fn(256, 256, |x, y| LumaA([x as u8, y as u8]));
    let got = decode_image(&encode(DynamicImage::ImageLumaA8(src.clone()), ImageFormat::Png)).unwrap();
    for (px, out) in src.pixels().zip(got.data.chunks_exact(3)) {
        let [l, a] = px.0;
        assert_eq!(out, [pil_over_white(l, a); 3], "luma-alpha {:?}", px.0);
    }
}

#[test]
fn sixteen_bit_extremes_map_to_eight_bit_extremes() {
    let src: ImageBuffer<Rgb<u16>, Vec<u16>> =
        ImageBuffer::from_fn(2, 1, |x, _| if x == 0 { Rgb([0, 0, 0]) } else { Rgb([u16::MAX; 3]) });
    let got = decode_image(&encode(DynamicImage::ImageRgb16(src), ImageFormat::Png)).unwrap();
    assert_eq!(got.data, [0, 0, 0, 255, 255, 255]);
}

#[test]
fn fixture_images_match_pil_convert_rgb() {
    for case in fixture_cases("images") {
        let (input, rgb) = (case["input"].as_str().unwrap(), case["rgb"].as_str().unwrap());
        let bytes = std::fs::read(fixture_root().join("media").join(input)).unwrap();
        let got = decode_image(&bytes).unwrap();
        let want = load_image(fixture_root().join("media").join(rgb)).unwrap();
        assert_eq!(got.hw(), want.hw(), "{input}");
        assert!(got.data == want.data, "{input}: decoded pixels differ from PIL convert(\"RGB\")");
    }
}

#[test]
fn exif_orientation_is_applied() {
    let path = fixture_root().join("media/exif.png");
    let (stored_w, stored_h) = image::image_dimensions(&path).unwrap();
    let got = load_image(&path).unwrap();
    assert_eq!(got.hw(), (stored_w as usize, stored_h as usize));
    assert_ne!(stored_w, stored_h);
}

#[test]
fn load_image_equals_decoding_the_file_bytes() {
    let path = fixture_root().join("media/a.png");
    assert_eq!(load_image(&path).unwrap(), decode_image(&std::fs::read(&path).unwrap()).unwrap());
}

#[test]
fn undecodable_bytes_are_invalid() {
    let png = encode(DynamicImage::ImageRgb8(rgb_pattern(8, 8)), ImageFormat::Png);
    for (what, bytes) in [
        ("empty", Vec::new()),
        ("unknown format", b"definitely not an image".to_vec()),
        ("png signature only", png[..8].to_vec()),
        ("truncated png", png[..png.len() / 2].to_vec()),
    ] {
        assert_invalid(decode_image(&bytes), what);
    }
}

#[test]
fn missing_file_is_invalid_and_names_the_path() {
    let path = fixture_root().join("media/no-such-image.png");
    let err = load_image(&path).unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "{err:?}");
    assert!(err.to_string().contains("no-such-image.png"), "{err}");
}
