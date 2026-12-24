use std::path::{Path, PathBuf};

use archon_core::model::Modality;
use archon_core::{Audio, Error, Media, MediaProcessor, RgbImage, Video};
use archon_media::qwen_vl::{PixelConfig, QwenVlProcessor, VideoKind, patchify, timestamps};
use archon_media::{ImageBackend, load_image};
use serde_json::{Value, json};

fn qwen3_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/processor/qwen3-vl")
}

fn omni_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/processor/qwen2.5-omni")
}

fn cases(kind: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(qwen3_root().join("cases.json")).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v[kind].as_array().unwrap().clone()
}

fn media(name: &str) -> RgbImage {
    load_image(qwen3_root().join("media").join(name)).unwrap()
}

fn hw(v: &Value) -> (usize, usize) {
    (v[0].as_u64().unwrap() as usize, v[1].as_u64().unwrap() as usize)
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
}

fn byte_diff(a: &[u8], b: &[u8]) -> (usize, u8) {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold((0, 0), |(n, m), (x, y)| (n + (x != y) as usize, m.max(x.abs_diff(*y))))
}

fn split_strip(strip: &RgbImage, n: usize) -> Vec<RgbImage> {
    let h = strip.height / n;
    assert_eq!(h * n, strip.height);
    strip.data.chunks_exact(h * strip.width * 3).map(|c| RgbImage::new(strip.width, h, c.to_vec()).unwrap()).collect()
}

fn qwen3(backend: ImageBackend) -> QwenVlProcessor {
    QwenVlProcessor::from_dir(qwen3_root().join("processor"), Some(VideoKind::Qwen3Vl), backend).unwrap()
}

fn gradient(w: usize, h: usize) -> RgbImage {
    let data = (0..h).flat_map(|y| (0..w).flat_map(move |x| [(x * 3) as u8, (y * 5) as u8, (x + y) as u8])).collect();
    RgbImage::new(w, h, data).unwrap()
}

fn scratch_dir(name: &str, files: &[(&str, Value)]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-media-qwen-vl-processor").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (file, v) in files {
        std::fs::write(dir.join(file), v.to_string()).unwrap();
    }
    dir
}

#[test]
fn from_dir_reads_image_and_video_preprocessor_configs() {
    let p = qwen3(ImageBackend::Torchvision);
    assert_eq!(
        (p.image.patching.patch_size, p.image.patching.temporal_patch_size, p.image.patching.merge_size),
        (16, 2, 2)
    );
    assert_eq!((p.image.min_pixels, p.image.max_pixels), (65536, 16777216));
    assert_eq!((p.image.mean, p.image.std), ([0.5; 3], [0.5; 3]));
    let video = p.video.as_ref().unwrap();
    assert_eq!(video.kind, VideoKind::Qwen3Vl);
    assert_eq!((video.pixels.min_pixels, video.pixels.max_pixels), (4096, 25165824));
    assert_eq!(p.modalities(), [Modality::Image, Modality::Video]);
}

#[test]
fn from_dir_without_video_kind_serves_images_only() {
    let p = QwenVlProcessor::from_dir(qwen3_root().join("processor"), None, ImageBackend::Pil).unwrap();
    assert!(p.video.is_none());
    assert_eq!(p.backend, ImageBackend::Pil);
    assert_eq!(p.modalities(), [Modality::Image]);
}

#[test]
fn video_config_falls_back_to_the_image_preprocessor_config() {
    let p =
        QwenVlProcessor::from_dir(omni_root().join("processor"), Some(VideoKind::Qwen2Vl), ImageBackend::Torchvision)
            .unwrap();
    assert_eq!((p.image.min_pixels, p.image.max_pixels, p.image.patching.patch_size), (3136, 12845056, 14));
    let video = p.video.as_ref().unwrap();
    assert_eq!(
        (video.pixels.min_pixels, video.pixels.max_pixels, video.pixels.patching.patch_size),
        (3136, 12845056, 14)
    );
}

#[test]
fn from_dir_missing_or_malformed_configs_fail() {
    let missing = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-media-no-such-processor");
    let err = QwenVlProcessor::from_dir(&missing, None, ImageBackend::Torchvision).unwrap_err();
    assert!(matches!(err, Error::Config(_)), "{err:?}");
    assert!(err.to_string().contains("preprocessor_config.json"), "{err}");

    let broken = scratch_dir("broken", &[]);
    std::fs::write(broken.join("preprocessor_config.json"), "{not json").unwrap();
    let err = QwenVlProcessor::from_dir(&broken, None, ImageBackend::Torchvision).unwrap_err();
    assert!(matches!(err, Error::Json(_)), "{err:?}");

    let no_resize = scratch_dir("no-resize", &[("preprocessor_config.json", json!({"do_resize": false}))]);
    let err = QwenVlProcessor::from_dir(&no_resize, None, ImageBackend::Torchvision).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err:?}");

    let bad_video = scratch_dir(
        "bad-video",
        &[("preprocessor_config.json", json!({})), ("video_preprocessor_config.json", json!({"fps": 0.0}))],
    );
    assert!(QwenVlProcessor::from_dir(&bad_video, None, ImageBackend::Torchvision).is_ok());
    let err = QwenVlProcessor::from_dir(&bad_video, Some(VideoKind::Qwen3Vl), ImageBackend::Torchvision).unwrap_err();
    assert!(matches!(err, Error::Config(_)), "{err:?}");
}

#[test]
fn image_preprocessor_honours_legacy_pixel_keys() {
    let dir = scratch_dir("legacy", &[("preprocessor_config.json", json!({"min_pixels": 1000, "max_pixels": 9000}))]);
    let p = QwenVlProcessor::from_dir(&dir, None, ImageBackend::Torchvision).unwrap();
    assert_eq!((p.image.min_pixels, p.image.max_pixels), (1000, 9000));
    assert_eq!(p.image.patching, PixelConfig::qwen2_vl_image().patching);
}

#[test]
fn new_rejects_an_invalid_image_config() {
    for image in [
        PixelConfig { min_pixels: 0, ..PixelConfig::qwen2_vl_image() },
        PixelConfig { min_pixels: 10, max_pixels: 5, ..PixelConfig::qwen2_vl_image() },
        PixelConfig { std: [1.0, 0.0, 1.0], ..PixelConfig::qwen2_vl_image() },
        PixelConfig { rescale_factor: 0.0, ..PixelConfig::qwen2_vl_image() },
    ] {
        let err = QwenVlProcessor::new(image, None, ImageBackend::Torchvision).unwrap_err();
        assert!(matches!(err, Error::Config(_)), "{err:?}");
    }
}

#[test]
fn processed_image_is_the_patchified_resize() {
    for backend in [ImageBackend::Torchvision, ImageBackend::Pil] {
        let p = qwen3(backend);
        let img = gradient(300, 220);
        let out = p.process_image(&img).unwrap();
        let resized = p.resize_image(&img).unwrap();
        assert_eq!(resized.hw(), (224, 320));
        assert_eq!(resized.hw(), p.image_hw(220, 300).unwrap());
        let norm = backend.normalizer(p.image.mean, p.image.std, p.image.rescale_factor);
        let (want, grid) = patchify(&[&resized], p.image.patching, &norm).unwrap();
        assert_eq!(out.input.meta.modality, Modality::Image);
        assert_eq!(out.input.meta.grid, [1, 14, 20]);
        assert_eq!(grid, [1, 14, 20]);
        assert_eq!(out.input.data.shape, [280, 1536]);
        assert_eq!(out.input.data, want, "{backend:?}");
        assert!(out.times.is_empty() && !out.soundtrack);
    }
}

#[test]
fn processed_qwen3_video_carries_one_timestamp_per_temporal_group() {
    let p = qwen3(ImageBackend::Pil);
    let frames: Vec<RgbImage> = vec![gradient(64, 48); 5];
    let video = Video::new(frames, 2.0).unwrap();
    let out = p.process_video(&video).unwrap();
    let (indices, resized) = p.resize_video(&video).unwrap();
    assert_eq!(indices, [0, 1, 2, 3, 4]);
    let refs: Vec<&RgbImage> = resized.iter().collect();
    let cfg = p.video.as_ref().unwrap();
    let norm = ImageBackend::Torchvision.normalizer(cfg.pixels.mean, cfg.pixels.std, cfg.pixels.rescale_factor);
    let (want, grid) = patchify(&refs, cfg.pixels.patching, &norm).unwrap();
    assert_eq!(out.input.meta.modality, Modality::Video);
    assert_eq!(out.input.meta.grid, grid);
    assert_eq!(grid[0], 3);
    assert_eq!(out.input.data, want);
    assert_eq!(out.times, timestamps(&indices, 2.0, 2));
    assert_eq!(out.times, [0.25, 1.25, 2.0]);
}

#[test]
fn processed_qwen2_video_has_no_timestamps() {
    let p =
        QwenVlProcessor::from_dir(omni_root().join("processor"), Some(VideoKind::Qwen2Vl), ImageBackend::Torchvision)
            .unwrap();
    let video = Video::new(vec![gradient(56, 56); 4], 2.0).unwrap();
    let out = p.process_video(&video).unwrap();
    assert_eq!(out.input.meta.modality, Modality::Video);
    assert_eq!(out.input.meta.grid[0], 2);
    assert!(out.times.is_empty());
}

#[test]
fn media_processor_dispatches_by_modality() {
    let p = qwen3(ImageBackend::Torchvision);
    let img = gradient(64, 64);
    let video = Video::new(vec![gradient(64, 64); 4], 2.0).unwrap();
    assert_eq!(p.process(&Media::Image(img.clone())).unwrap(), p.process_image(&img).unwrap());
    assert_eq!(p.process(&Media::Video(video.clone())).unwrap(), p.process_video(&video).unwrap());
    let all = p.process_all(&[Media::Image(img.clone()), Media::Video(video)]).unwrap();
    assert_eq!(all.iter().map(|m| m.input.meta.modality).collect::<Vec<_>>(), [Modality::Image, Modality::Video]);
}

#[test]
fn unsupported_media_fails_closed() {
    let audio = Audio::new(vec![0.0; 160], 16000).unwrap();
    let video = Video::new(vec![gradient(64, 64); 4], 2.0).unwrap();
    let with_video = qwen3(ImageBackend::Torchvision);
    let image_only =
        QwenVlProcessor::from_dir(qwen3_root().join("processor"), None, ImageBackend::Torchvision).unwrap();
    let rejected = [
        (&with_video, Media::Audio(audio.clone())),
        (&with_video, Media::Video(video.clone().with_audio(audio))),
        (&image_only, Media::Video(video.clone())),
    ];
    for (p, m) in rejected {
        let err = p.process(&m).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{:?}: {err:?}", m.modality());
    }
    assert!(matches!(image_only.resize_video(&video), Err(Error::Unsupported(_))));
    assert!(matches!(image_only.process_video(&video), Err(Error::Unsupported(_))));
}

#[test]
fn extreme_aspect_images_are_invalid() {
    let p = qwen3(ImageBackend::Torchvision);
    let img = RgbImage::new(2010, 10, vec![0; 2010 * 10 * 3]).unwrap();
    assert!(matches!(p.process_image(&img), Err(Error::Invalid(_))));
    assert!(matches!(p.process(&Media::Image(img)), Err(Error::Invalid(_))));
}

#[test]
fn resized_fixture_images_are_bit_exact() {
    for case in cases("images") {
        let name = case["name"].as_str().unwrap();
        let backend = match case["backend"].as_str().unwrap() {
            "torchvision" => ImageBackend::Torchvision,
            "pil" => ImageBackend::Pil,
            b => panic!("backend {b}"),
        };
        let mut p = qwen3(backend);
        if let Some(size) = case["kwargs"].get("size") {
            p.image.min_pixels = size["shortest_edge"].as_u64().unwrap() as usize;
            p.image.max_pixels = size["longest_edge"].as_u64().unwrap() as usize;
        }
        let tag = format!("{name}/{backend:?}");
        let img = media(case["rgb"].as_str().unwrap());
        let resized = p.resize_image(&img).unwrap();
        assert_eq!(resized.hw(), hw(&case["resized_hw"]), "{tag}");
        let want = media(case["resized"].as_str().unwrap());
        assert_eq!(byte_diff(&resized.data, &want.data), (0, 0), "{tag}: resized frame");
        let processed = p.process_image(&img).unwrap();
        assert_eq!(processed.input.meta.grid.to_vec(), usizes(&case["grid"]), "{tag}: grid");
    }
}

#[test]
fn sampled_resized_fixture_videos_are_bit_exact() {
    for case in cases("videos") {
        let name = case["name"].as_str().unwrap();
        let mut p = qwen3(ImageBackend::Torchvision);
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
            assert_eq!(byte_diff(&g.data, &w.data), (0, 0), "{name}: resized frame {i}");
        }
        let processed = p.process_video(&video).unwrap();
        assert_eq!(processed.input.meta.grid.to_vec(), usizes(&case["grid"]), "{name}: grid");
    }
}
