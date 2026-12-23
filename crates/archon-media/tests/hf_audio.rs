//! Audio front end against the HF oracle in `fixtures/processor/qwen2.5-omni`
//! (`tools/fixtures/gen_omni_fixtures.py --processor`): WAV decode and
//! `WhisperFeatureExtractor` log-mel features, plus the Qwen2-VL video frame
//! sampling / resize targets of the same fixture.

use std::path::{Path, PathBuf};

use archon_core::{RgbImage, Video};
use archon_media::qwen_vl::{QwenVlProcessor, VideoKind};
use archon_media::{ImageBackend, WhisperFeatureExtractor, load_image, load_wav};
use serde_json::Value;

/// HF computes the log-mel in f32 torch (`torch.stft`), archon in f64.
const LOG_MEL_TOL: f32 = 1e-4;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/processor/qwen2.5-omni")
}

fn cases(kind: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(root().join("cases.json")).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v[kind].as_array().unwrap().clone()
}

fn read_json(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join("processor").join(name)).unwrap()).unwrap()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
}

#[test]
fn whisper_log_mel_matches_hf() {
    let bytes = std::fs::read(root().join("audio.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let base = WhisperFeatureExtractor::from_json(&read_json("preprocessor_config.json")).unwrap();
    assert_eq!((base.feature_size, base.sampling_rate, base.hop_length, base.n_fft), (128, 16000, 160, 400));
    let mut worst = 0f32;
    for case in cases("audios") {
        let name = case["name"].as_str().unwrap();
        let audio = load_wav(root().join("media").join(case["wav"].as_str().unwrap())).unwrap();
        assert_eq!(audio.samples.len(), case["num_samples"].as_u64().unwrap() as usize, "{name}: samples");
        assert_eq!(audio.sample_rate, 16000, "{name}");
        let mut fe = base.clone();
        if let Some(n) = case["kwargs"].get("max_length") {
            fe.n_samples = n.as_u64().unwrap() as usize;
        }
        let got = fe.extract(&audio).unwrap();
        let t = st.tensor(name).unwrap();
        assert_eq!(got.shape, t.shape(), "{name}: shape");
        assert_eq!(got.shape, [128, case["frames"].as_u64().unwrap() as usize], "{name}: frames");
        let want: Vec<f32> = t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let err = got.data.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("{name:8} frames {:5} max |err| {err:.2e}", got.shape[1]);
        assert!(err <= LOG_MEL_TOL, "{name}: log-mel max error {err:e} > {LOG_MEL_TOL:e}");
        worst = worst.max(err);
    }
    eprintln!("log-mel max |err| over all cases: {worst:.2e}");
}

#[test]
fn qwen2_vl_video_sampling_matches_hf() {
    let p = QwenVlProcessor::from_dir(root().join("processor"), Some(VideoKind::Qwen2Vl), ImageBackend::Torchvision)
        .unwrap();
    for case in cases("videos") {
        let name = case["name"].as_str().unwrap();
        let mut p = p.clone();
        let cfg = p.video.as_mut().unwrap();
        cfg.sample_frames = case["sample"].as_bool().unwrap();
        // `Qwen2_5OmniProcessor.videos_kwargs`: the call-time video pixel range.
        cfg.pixels.min_pixels = 128 * 28 * 28;
        cfg.pixels.max_pixels = 768 * 28 * 28;
        let n = case["num_frames"].as_u64().unwrap() as usize;
        let strip = load_image(root().join("media").join(case["frames"].as_str().unwrap())).unwrap();
        let h = strip.height / n;
        let frames = strip
            .data
            .chunks_exact(h * strip.width * 3)
            .map(|c| RgbImage::new(strip.width, h, c.to_vec()).unwrap())
            .collect();
        let video = Video::new(frames, case["fps"].as_f64().unwrap()).unwrap();
        let cfg = p.video.as_ref().unwrap();
        let indices = cfg.frame_indices(n, video.fps);
        assert_eq!(indices, usizes(&case["indices"]), "{name}: indices");
        let (rh, rw) = cfg.target_hw(indices.len(), h, strip.width).unwrap();
        assert_eq!(vec![rh, rw], usizes(&case["resized_hw"]), "{name}: resized hw");
    }
}
