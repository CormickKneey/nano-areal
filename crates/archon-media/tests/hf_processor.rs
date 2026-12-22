//! Intermediate stages against the HF processor oracle in
//! `fixtures/processor/qwen3-vl` (`tools/fixtures/gen_processor_fixtures.py`):
//! resize kernels, decode, resized frames, frame indices. Final outputs
//! (pixel values, grids, timestamps) are checked by `archon-conformance`'s
//! processor suite.

use std::path::{Path, PathBuf};

use archon_core::{RgbImage, Video};
use archon_media::qwen_vl::{QwenVlProcessor, VideoKind};
use archon_media::{ImageBackend, Resampler, decode_image, load_image, resize_bicubic};
use serde_json::Value;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/processor/qwen3-vl")
}

fn cases(kind: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(root().join("cases.json")).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v[kind].as_array().unwrap().clone()
}

fn media(name: &str) -> RgbImage {
    load_image(root().join("media").join(name)).unwrap()
}

fn hw(v: &Value) -> (usize, usize) {
    (v[0].as_u64().unwrap() as usize, v[1].as_u64().unwrap() as usize)
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
}

/// `(mismatching bytes, max abs diff)`.
fn diff(a: &[u8], b: &[u8]) -> (usize, u8) {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold((0, 0), |(n, m), (x, y)| (n + (x != y) as usize, m.max(x.abs_diff(*y))))
}

fn split_strip(strip: &RgbImage, n: usize) -> Vec<RgbImage> {
    let h = strip.height / n;
    assert_eq!(h * n, strip.height);
    strip.data.chunks_exact(h * strip.width * 3).map(|c| RgbImage::new(strip.width, h, c.to_vec()).unwrap()).collect()
}

fn processor(backend: ImageBackend) -> QwenVlProcessor {
    QwenVlProcessor::from_dir(root().join("processor"), Some(VideoKind::Qwen3Vl), backend).unwrap()
}

#[test]
fn resize_kernels_bit_exact() {
    let bytes = std::fs::read(root().join("resize.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let img = |name: &str| {
        let t = st.tensor(name).unwrap();
        let s = t.shape();
        RgbImage::new(s[1], s[0], t.data().to_vec()).unwrap()
    };
    let mut failures = vec![];
    for case in cases("resize") {
        let name = case["name"].as_str().unwrap();
        let (oh, ow) = hw(&case["output"]);
        let src = img(&format!("{name}.in"));
        for (r, key) in [(Resampler::Torchvision, "torch"), (Resampler::Pillow, "pillow")] {
            let want = img(&format!("{name}.{key}"));
            let got = resize_bicubic(&src, oh, ow, r).unwrap();
            let (n, max) = diff(&got.data, &want.data);
            if n > 0 {
                failures.push(format!("{name} {key}: {n}/{} bytes differ, max {max}", want.data.len()));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn decode_matches_pil_convert_rgb() {
    for case in cases("images") {
        let (input, rgb) = (case["input"].as_str().unwrap(), case["rgb"].as_str().unwrap());
        let bytes = std::fs::read(root().join("media").join(input)).unwrap();
        let got = decode_image(&bytes).unwrap();
        let want = media(rgb);
        assert_eq!(got.hw(), want.hw(), "{input}");
        let (n, max) = diff(&got.data, &want.data);
        // Includes a baseline 4:2:0 JPEG (Pillow q=90): zune-jpeg matches libjpeg-turbo exactly.
        assert_eq!((n, max), (0, 0), "{input}");
    }
}

#[test]
fn resized_images_bit_exact() {
    for case in cases("images") {
        let name = case["name"].as_str().unwrap();
        let backend = match case["backend"].as_str().unwrap() {
            "torchvision" => ImageBackend::Torchvision,
            "pil" => ImageBackend::Pil,
            b => panic!("backend {b}"),
        };
        let mut p = processor(backend);
        if let Some(size) = case["kwargs"].get("size") {
            p.image.min_pixels = size["shortest_edge"].as_u64().unwrap() as usize;
            p.image.max_pixels = size["longest_edge"].as_u64().unwrap() as usize;
        }
        let tag = format!("{name}/{backend:?}");
        // `rgb` is what HF sees (EXIF-transposed, so `input_hw` may be swapped).
        let img = media(case["rgb"].as_str().unwrap());
        let resized = p.resize_image(&img).unwrap();
        assert_eq!(resized.hw(), hw(&case["resized_hw"]), "{tag}");
        let want = media(case["resized"].as_str().unwrap());
        let (n, max) = diff(&resized.data, &want.data);
        assert_eq!((n, max), (0, 0), "{tag}: resized frame");
    }
}

#[test]
fn sampled_resized_videos_bit_exact() {
    for case in cases("videos") {
        let name = case["name"].as_str().unwrap();
        let mut p = processor(ImageBackend::Torchvision);
        let cfg = p.video.as_mut().unwrap();
        cfg.sample_frames = case["sample"].as_bool().unwrap();
        if let Some(cap) = case["kwargs"].get("cap_pixels_per_frame") {
            cfg.cap_pixels_per_frame = cap.as_bool().unwrap();
        }
        if let Some(n) = case["kwargs"].get("max_video_tokens") {
            cfg.max_video_tokens = n.as_u64().unwrap() as usize;
        }
        let frames =
            split_strip(&media(case["frames"].as_str().unwrap()), case["num_frames"].as_u64().unwrap() as usize);
        assert_eq!(frames[0].hw(), hw(&case["frame_hw"]), "{name}");
        let video = Video::new(frames, case["fps"].as_f64().unwrap()).unwrap();

        let (indices, resized) = p.resize_video(&video).unwrap();
        assert_eq!(indices, usizes(&case["indices"]), "{name}: indices");
        assert_eq!(resized[0].hw(), hw(&case["resized_hw"]), "{name}");
        let want = split_strip(&media(case["resized"].as_str().unwrap()), indices.len());
        for (i, (g, w)) in resized.iter().zip(&want).enumerate() {
            assert_eq!(diff(&g.data, &w.data), (0, 0), "{name}: resized frame {i}");
        }
    }
}
