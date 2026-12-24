use std::path::{Path, PathBuf};

use archon_core::{Error, RgbImage, Video};
use archon_media::ImageBackend;
use archon_media::qwen_vl::{
    PixelConfig, QwenVlProcessor, VideoConfig, VideoKind, linspace_round, smart_resize_image, smart_resize_video,
    timestamps,
};
use serde_json::{Value, json};

fn qwen3_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/processor/qwen3-vl")
}

fn omni_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/processor/qwen2.5-omni")
}

fn cases(root: &Path, kind: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(root.join("cases.json")).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v[kind].as_array().unwrap().clone()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
}

fn strip_frames(strip: &RgbImage, n: usize) -> Vec<RgbImage> {
    let h = strip.height / n;
    assert_eq!(h * n, strip.height);
    strip.data.chunks_exact(h * strip.width * 3).map(|c| RgbImage::new(strip.width, h, c.to_vec()).unwrap()).collect()
}

fn sampling(kind: VideoKind, fps: f64, min_frames: usize, max_frames: usize) -> VideoConfig {
    VideoConfig { fps, min_frames, max_frames, sample_frames: true, ..VideoConfig::defaults(kind) }
}

#[test]
fn image_sides_round_to_the_nearest_factor_with_ties_to_even() {
    for ((h, w), want) in
        [((336, 272), (320, 256)), ((224, 320), (224, 320)), ((240, 280), (256, 288)), ((48, 80), (64, 64))]
    {
        assert_eq!(smart_resize_image(h, w, 32, 1, 1 << 30).unwrap(), want, "{h}x{w}");
    }
}

#[test]
fn image_below_min_pixels_scales_up_to_the_budget() {
    assert_eq!(smart_resize_image(10, 20, 32, 65536, 16777216).unwrap(), (192, 384));
    assert_eq!(smart_resize_image(220, 300, 32, 65536, 16777216).unwrap(), (224, 320));
}

#[test]
fn image_above_max_pixels_scales_down_to_the_budget() {
    assert_eq!(smart_resize_image(400, 600, 32, 65536, 131072).unwrap(), (288, 416));
}

#[test]
fn image_result_is_factor_aligned_and_inside_the_pixel_budget() {
    let (factor, min, max) = (28, 56 * 56, 28 * 28 * 64);
    for h in (5..900).step_by(37) {
        for w in (5..900).step_by(41) {
            let (rh, rw) = smart_resize_image(h, w, factor, min, max).unwrap();
            assert!(rh % factor == 0 && rw % factor == 0 && rh > 0 && rw > 0, "{h}x{w} -> {rh}x{rw}");
            assert!((min..=max).contains(&(rh * rw)), "{h}x{w} -> {rh}x{rw}");
        }
    }
}

#[test]
fn image_aspect_ratio_over_200_or_empty_is_invalid() {
    assert!(smart_resize_image(1, 200, 32, 1, 1 << 30).is_ok());
    for (h, w) in [(10, 2010), (2010, 10), (1, 201), (0, 10), (10, 0)] {
        assert!(matches!(smart_resize_image(h, w, 32, 1, 1 << 30), Err(Error::Invalid(_))), "{h}x{w}");
    }
}

#[test]
fn video_needs_at_least_one_temporal_patch_of_frames() {
    assert!(matches!(smart_resize_video(1, 64, 64, 2, 32, 4096, 1 << 30), Err(Error::Invalid(_))));
    assert!(matches!(smart_resize_video(0, 64, 64, 1, 32, 4096, 1 << 30), Err(Error::Invalid(_))));
    assert_eq!(smart_resize_video(2, 64, 64, 2, 32, 4096, 1 << 30).unwrap(), (64, 64));
}

#[test]
fn video_frames_smaller_than_the_factor_are_upscaled_first() {
    assert_eq!(smart_resize_video(4, 20, 40, 2, 32, 4096, 25165824).unwrap(), (32, 64));
    assert_eq!(smart_resize_video(4, 40, 20, 2, 32, 4096, 25165824).unwrap(), (64, 32));
}

#[test]
fn video_budget_counts_frames_padded_to_the_temporal_patch() {
    let per_frame = 64 * 64;
    assert_eq!(smart_resize_video(4, 64, 64, 2, 32, 1, 4 * per_frame).unwrap(), (64, 64));
    let (h, w) = smart_resize_video(3, 64, 64, 2, 32, 1, 3 * per_frame).unwrap();
    assert!(4 * h * w <= 3 * per_frame, "{h}x{w}");
}

#[test]
fn video_empty_or_extreme_frames_are_invalid() {
    for (h, w) in [(0, 64), (64, 0), (32, 6464)] {
        assert!(matches!(smart_resize_video(2, h, w, 2, 32, 1, 1 << 30), Err(Error::Invalid(_))), "{h}x{w}");
    }
}

#[test]
fn linspace_round_matches_numpy_linspace_rounding() {
    assert_eq!(linspace_round(29, 6), [0, 6, 12, 17, 23, 29]);
    assert_eq!(linspace_round(3, 3), [0, 2, 3]);
    assert_eq!(linspace_round(9, 4), [0, 3, 6, 9]);
    assert_eq!(linspace_round(7, 2), [0, 7]);
}

#[test]
fn linspace_round_boundaries() {
    assert_eq!(linspace_round(5, 1), [0]);
    assert!(linspace_round(5, 0).is_empty());
    assert_eq!(linspace_round(0, 3), [0, 0, 0]);
}

#[test]
fn timestamps_average_each_temporal_group_padding_with_the_last_frame() {
    assert_eq!(timestamps(&[0, 1, 2, 3, 4], 1.0, 2), [0.5, 2.5, 4.0]);
    assert_eq!(timestamps(&[0, 6, 12, 17, 23, 29], 10.0, 2), [0.3, 1.45, 2.5999999999999996]);
    assert_eq!(timestamps(&[0, 1, 2, 3, 4, 5], 2.0, 2), [0.25, 1.25, 2.25]);
}

#[test]
fn timestamps_boundaries() {
    assert!(timestamps(&[], 2.0, 2).is_empty());
    assert_eq!(timestamps(&[4], 2.0, 2), [2.0]);
    assert_eq!(timestamps(&[0, 3, 5], 2.0, 1), [0.0, 1.5, 2.5]);
}

#[test]
fn unsampled_videos_keep_every_frame() {
    for kind in [VideoKind::Qwen3Vl, VideoKind::Qwen2Vl] {
        let cfg = VideoConfig { sample_frames: false, ..VideoConfig::defaults(kind) };
        assert_eq!(cfg.frame_indices(7, 30.0), (0..7).collect::<Vec<_>>(), "{kind:?}");
    }
}

#[test]
fn qwen3_sampling_spreads_fps_scaled_frames_evenly() {
    let cfg = sampling(VideoKind::Qwen3Vl, 2.0, 4, 768);
    assert_eq!(cfg.frame_indices(30, 10.0), [0, 6, 12, 17, 23, 29]);
    assert_eq!(cfg.frame_indices(10, 10.0), [0, 3, 6, 9]);
    assert_eq!(cfg.frame_indices(3, 10.0), [0, 1, 2]);
    assert_eq!(sampling(VideoKind::Qwen3Vl, 2.0, 4, 5).frame_indices(100, 1.0), [0, 25, 50, 74, 99]);
}

#[test]
fn qwen2_sampling_takes_uniform_strides_in_temporal_patch_multiples() {
    let cfg = sampling(VideoKind::Qwen2Vl, 2.0, 4, 768);
    assert_eq!(cfg.frame_indices(30, 10.0), [0, 5, 10, 15, 20, 25]);
    assert_eq!(cfg.frame_indices(10, 10.0), [0, 2, 5, 7]);
    assert_eq!(cfg.frame_indices(5, 10.0), [0, 1, 2, 3]);
    assert_eq!(sampling(VideoKind::Qwen2Vl, 2.0, 4, 7).frame_indices(100, 1.0), [0, 16, 33, 50, 66, 83]);
}

#[test]
fn qwen2_sampling_matches_hf_on_the_fixture_videos() {
    let p =
        QwenVlProcessor::from_dir(omni_root().join("processor"), Some(VideoKind::Qwen2Vl), ImageBackend::Torchvision)
            .unwrap();
    for case in cases(&omni_root(), "videos") {
        let name = case["name"].as_str().unwrap();
        let mut p = p.clone();
        let cfg = p.video.as_mut().unwrap();
        cfg.sample_frames = case["sample"].as_bool().unwrap();
        cfg.pixels.min_pixels = 128 * 28 * 28;
        cfg.pixels.max_pixels = 768 * 28 * 28;
        let n = case["num_frames"].as_u64().unwrap() as usize;
        let strip = archon_media::load_image(omni_root().join("media").join(case["frames"].as_str().unwrap())).unwrap();
        let frames = strip_frames(&strip, n);
        let (h, w) = frames[0].hw();
        let cfg = p.video.as_ref().unwrap();
        let indices = cfg.frame_indices(n, case["fps"].as_f64().unwrap());
        assert_eq!(indices, usizes(&case["indices"]), "{name}: indices");
        let (rh, rw) = cfg.target_hw(indices.len(), h, w).unwrap();
        assert_eq!(vec![rh, rw], usizes(&case["resized_hw"]), "{name}: resized hw");
    }
}

#[test]
fn qwen3_sampling_and_sizing_match_hf_on_the_fixture_videos() {
    let p =
        QwenVlProcessor::from_dir(qwen3_root().join("processor"), Some(VideoKind::Qwen3Vl), ImageBackend::Torchvision)
            .unwrap();
    for case in cases(&qwen3_root(), "videos") {
        let name = case["name"].as_str().unwrap();
        let mut cfg = p.video.clone().unwrap();
        cfg.sample_frames = case["sample"].as_bool().unwrap();
        if let Some(cap) = case["kwargs"].get("cap_pixels_per_frame") {
            cfg.cap_pixels_per_frame = cap.as_bool().unwrap();
        }
        if let Some(n) = case["kwargs"].get("max_video_tokens") {
            cfg.max_video_tokens = n.as_u64().unwrap() as usize;
        }
        let n = case["num_frames"].as_u64().unwrap() as usize;
        let indices = cfg.frame_indices(n, case["fps"].as_f64().unwrap());
        assert_eq!(indices, usizes(&case["indices"]), "{name}: indices");
        let fhw = usizes(&case["frame_hw"]);
        let (rh, rw) = cfg.target_hw(indices.len(), fhw[0], fhw[1]).unwrap();
        assert_eq!(vec![rh, rw], usizes(&case["resized_hw"]), "{name}: resized hw");
        let want_times: Vec<f64> = case["timestamps"].as_array().unwrap().iter().map(|t| t.as_f64().unwrap()).collect();
        let got_times = timestamps(&indices, case["fps"].as_f64().unwrap(), cfg.pixels.patching.temporal_patch_size);
        assert_eq!(got_times, want_times, "{name}: timestamps");
    }
}

#[test]
fn video_config_defaults_per_kind() {
    let q3 = VideoConfig::defaults(VideoKind::Qwen3Vl);
    assert_eq!(q3.pixels, PixelConfig::qwen3_vl_video());
    assert!(q3.sample_frames && !q3.cap_pixels_per_frame);
    assert_eq!((q3.fps, q3.min_frames, q3.max_frames, q3.max_video_tokens), (2.0, 4, 768, 768));
    let q2 = VideoConfig::defaults(VideoKind::Qwen2Vl);
    assert_eq!(q2.pixels, PixelConfig::qwen2_vl_video());
    assert!(!q2.sample_frames);
    assert_eq!(VideoKind::Qwen3Vl.hf_class(), "Qwen3VLVideoProcessor");
    assert_eq!(VideoKind::Qwen2Vl.hf_class(), "Qwen2VLVideoProcessor");
}

#[test]
fn video_config_json_overrides_the_defaults() {
    let v = json!({
        "video_processor_type": "Qwen3VLVideoProcessor",
        "size": {"shortest_edge": 1000, "longest_edge": 2000},
        "patch_size": 8, "temporal_patch_size": 3, "merge_size": 1,
        "image_mean": 0.25, "image_std": [0.1, 0.2, 0.3], "rescale_factor": 0.5,
        "fps": 1.5, "min_frames": 2, "max_frames": 9, "do_sample_frames": false,
        "cap_pixels_per_frame": true, "max_video_tokens": 33, "resample": 3, "do_resize": true,
        "min_pixels": 1, "max_pixels": 2
    });
    let c = VideoConfig::from_json(VideoKind::Qwen3Vl, &v).unwrap();
    assert_eq!((c.pixels.min_pixels, c.pixels.max_pixels), (1000, 2000));
    assert_eq!(
        (c.pixels.patching.patch_size, c.pixels.patching.temporal_patch_size, c.pixels.patching.merge_size),
        (8, 3, 1)
    );
    assert_eq!((c.pixels.mean, c.pixels.std, c.pixels.rescale_factor), ([0.25; 3], [0.1, 0.2, 0.3], 0.5));
    assert_eq!((c.fps, c.min_frames, c.max_frames, c.sample_frames), (1.5, 2, 9, false));
    assert_eq!((c.cap_pixels_per_frame, c.max_video_tokens), (true, 33));
    assert_eq!(
        VideoConfig::from_json(VideoKind::Qwen3Vl, &json!({})).unwrap(),
        VideoConfig::defaults(VideoKind::Qwen3Vl)
    );
}

#[test]
fn legacy_min_max_pixels_apply_to_qwen2_video_only() {
    let v = json!({"min_pixels": 1234, "max_pixels": 5678});
    let q2 = VideoConfig::from_json(VideoKind::Qwen2Vl, &v).unwrap();
    assert_eq!((q2.pixels.min_pixels, q2.pixels.max_pixels), (1234, 5678));
    let q3 = VideoConfig::from_json(VideoKind::Qwen3Vl, &v).unwrap();
    assert_eq!(q3.pixels, PixelConfig::qwen3_vl_video());
}

#[test]
fn video_config_rejects_unsupported_features() {
    for v in [
        json!({"video_processor_type": "Qwen2VLVideoProcessor"}),
        json!({"num_frames": 8}),
        json!({"do_resize": false}),
        json!({"do_rescale": false}),
        json!({"do_normalize": false}),
        json!({"resample": 2}),
    ] {
        let err = VideoConfig::from_json(VideoKind::Qwen3Vl, &v).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{v}: {err:?}");
    }
    assert!(VideoConfig::from_json(VideoKind::Qwen3Vl, &json!({"num_frames": null, "resample": null})).is_ok());
}

#[test]
fn video_config_rejects_malformed_values() {
    for v in [
        json!({"size": {"shortest_edge": 10}}),
        json!({"size": {"longest_edge": 10}}),
        json!({"size": {"shortest_edge": 20, "longest_edge": 10}}),
        json!({"size": {"shortest_edge": 0, "longest_edge": 10}}),
        json!({"patch_size": "16"}),
        json!({"patch_size": -1}),
        json!({"merge_size": 0}),
        json!({"temporal_patch_size": 0}),
        json!({"image_std": [0.5, 0.0, 0.5]}),
        json!({"image_mean": [0.5, 0.5]}),
        json!({"image_mean": [0.5, "x", 0.5]}),
        json!({"rescale_factor": 0.0}),
        json!({"rescale_factor": -1.0}),
        json!({"fps": 0.0}),
        json!({"fps": -2.0}),
        json!({"min_frames": 0}),
        json!({"min_frames": 9, "max_frames": 8}),
        json!({"max_video_tokens": 1.5}),
    ] {
        let err = VideoConfig::from_json(VideoKind::Qwen3Vl, &v).unwrap_err();
        assert!(matches!(err, Error::Config(_)), "{v}: {err:?}");
    }
}

#[test]
fn processor_rejects_a_video_whose_frames_cannot_form_a_temporal_patch() {
    let mut p =
        QwenVlProcessor::from_dir(qwen3_root().join("processor"), Some(VideoKind::Qwen3Vl), ImageBackend::Torchvision)
            .unwrap();
    p.video.as_mut().unwrap().sample_frames = false;
    let video = Video::new(vec![RgbImage::new(64, 64, vec![0; 64 * 64 * 3]).unwrap()], 2.0).unwrap();
    assert!(matches!(p.resize_video(&video), Err(Error::Invalid(_))));
}
