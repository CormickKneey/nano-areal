use std::path::{Path, PathBuf};

use archon_core::{Error, HostTensor, Media, MediaInput, MediaMeta, Modality, ProcessedMedia, RgbImage, Video};
use archon_media::ImageBackend;
use archon_media::qwen_vl::{QwenVlProcessor, VideoKind};
use archon_models::qwen3_vl::processor::{Expander, IMAGE_PAD, VIDEO_PAD, VISION_END, VISION_START, chat_format, load};
use archon_models::{ProcessorOptions, load_processor};
use archon_tokenizer::{PromptExpander, RenderOptions};
use serde_json::{Value, json};

const E: Expander = Expander { image_merge: 2, video_merge: 2 };

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl")
}

fn item(modality: Modality, grid: [usize; 3], times: Vec<f64>) -> ProcessedMedia {
    let data = HostTensor::new(vec![0], vec![]).unwrap();
    ProcessedMedia::new(MediaInput { meta: MediaMeta { modality, grid }, data }, times)
}

fn gray(w: usize, h: usize, v: u8) -> RgbImage {
    RgbImage::new(w, h, vec![v; w * h * 3]).unwrap()
}

fn generation() -> RenderOptions {
    RenderOptions { add_generation_prompt: true, ..Default::default() }
}

fn tiny_copy(name: &str, edit: impl FnOnce(&mut Value)) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-models-qwen3-vl-processor").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for entry in std::fs::read_dir(tiny()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "json" || e == "jinja") {
            std::fs::copy(&path, dir.join(path.file_name().unwrap())).unwrap();
        }
    }
    let mut config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    edit(&mut config);
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    dir
}

#[test]
fn expander_expands_placeholders_in_prompt_order() {
    let text = format!("a{VISION_START}{IMAGE_PAD}{VISION_END}b{VISION_START}{VIDEO_PAD}{VISION_END}c");
    let media = [item(Modality::Image, [1, 2, 4], vec![]), item(Modality::Video, [2, 2, 2], vec![0.25, 1.45])];
    let want = format!(
        "a{VISION_START}{}{VISION_END}b<0.2 seconds>{VISION_START}{VIDEO_PAD}{VISION_END}<1.4 seconds>{VISION_START}{VIDEO_PAD}{VISION_END}c",
        IMAGE_PAD.repeat(2)
    );
    assert_eq!(E.expand(&text, &media).unwrap(), want);
}

#[test]
fn expander_passes_text_without_media_through() {
    for text in ["", "plain", "<|vision_start|>x<|vision_end|>"] {
        assert_eq!(E.expand(text, &[]).unwrap(), text);
    }
    let wrapped = format!("{VISION_START}{IMAGE_PAD}{VISION_END}");
    assert_eq!(E.expand(&wrapped, &[item(Modality::Image, [1, 2, 2], vec![])]).unwrap(), wrapped);
}

#[test]
fn expander_image_pads_count_merged_patches_over_all_frames() {
    for (grid, pads) in [([1, 2, 2], 1), ([1, 4, 6], 6), ([2, 4, 4], 8), ([1, 32, 18], 144)] {
        let out = E.expand(IMAGE_PAD, &[item(Modality::Image, grid, vec![])]).unwrap();
        assert_eq!(out, IMAGE_PAD.repeat(pads), "{grid:?}");
    }
    let wide = Expander { image_merge: 1, video_merge: 2 };
    assert_eq!(wide.expand(IMAGE_PAD, &[item(Modality::Image, [1, 2, 3], vec![])]).unwrap(), IMAGE_PAD.repeat(6));
}

#[test]
fn expander_video_frames_carry_their_timestamps() {
    let media = [item(Modality::Video, [3, 4, 2], vec![0.0, 1.0, 2.0])];
    let frame = |t: &str| format!("<{t} seconds>{VISION_START}{}{VISION_END}", VIDEO_PAD.repeat(2));
    let want = format!("x{}{}{}y", frame("0.0"), frame("1.0"), frame("2.0"));
    assert_eq!(E.expand(&format!("x{VISION_START}{VIDEO_PAD}{VISION_END}y"), &media).unwrap(), want);
    assert_eq!(E.expand(&format!("x{VIDEO_PAD}y"), &media).unwrap(), want);
    let coarse = Expander { image_merge: 2, video_merge: 4 };
    let media = [item(Modality::Video, [1, 4, 4], vec![0.5])];
    assert_eq!(
        coarse.expand(VIDEO_PAD, &media).unwrap(),
        format!("<0.5 seconds>{VISION_START}{VIDEO_PAD}{VISION_END}")
    );
}

#[test]
fn expander_timestamps_round_like_python_format() {
    for (x, py) in [
        (0.25, "0.2"),
        (0.75, "0.8"),
        (2.25, "2.2"),
        (0.05, "0.1"),
        (0.35, "0.3"),
        (1.45, "1.4"),
        (2.5999999999999996, "2.6"),
        (1234.55, "1234.5"),
        (0.0, "0.0"),
    ] {
        let out = E.expand(VIDEO_PAD, &[item(Modality::Video, [1, 2, 2], vec![x])]).unwrap();
        assert_eq!(out, format!("<{py} seconds>{VISION_START}{VIDEO_PAD}{VISION_END}"), "{x}");
    }
}

#[test]
fn expander_fails_closed_on_mismatched_media() {
    let img = item(Modality::Image, [1, 2, 2], vec![]);
    let vid = item(Modality::Video, [1, 2, 2], vec![0.0]);
    for (name, text, media) in [
        ("more placeholders than media", IMAGE_PAD.repeat(2), vec![img.clone()]),
        ("more media than placeholders", IMAGE_PAD.to_string(), vec![img.clone(), img.clone()]),
        ("media without placeholders", "text".to_string(), vec![img.clone()]),
        ("modality order", format!("{VIDEO_PAD}{IMAGE_PAD}"), vec![img.clone(), vid.clone()]),
        ("video placeholder without media", VIDEO_PAD.to_string(), vec![]),
        ("missing timestamps", VIDEO_PAD.to_string(), vec![item(Modality::Video, [2, 2, 2], vec![0.0])]),
        ("extra timestamps", VIDEO_PAD.to_string(), vec![item(Modality::Video, [1, 2, 2], vec![0.0, 1.0])]),
        ("image grid not divisible", IMAGE_PAD.to_string(), vec![item(Modality::Image, [1, 3, 2], vec![])]),
        ("video grid not divisible", VIDEO_PAD.to_string(), vec![item(Modality::Video, [1, 2, 5], vec![0.0])]),
        ("audio item", IMAGE_PAD.to_string(), vec![item(Modality::Audio, [21, 1, 1], vec![])]),
    ] {
        let err = E.expand(&text, &media).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{name}: {err:?}");
    }
}

#[test]
fn expander_takes_merge_sizes_from_the_media_processor() {
    let with_video = QwenVlProcessor::from_dir(tiny(), Some(VideoKind::Qwen3Vl), ImageBackend::default()).unwrap();
    assert_eq!(Expander::new(&with_video), Expander { image_merge: 2, video_merge: 2 });
    let image_only = QwenVlProcessor::from_dir(tiny(), None, ImageBackend::default()).unwrap();
    assert_eq!(Expander::new(&image_only), Expander { image_merge: 2, video_merge: 2 });
}

#[test]
fn chat_format_uses_the_hermes_tool_parser() {
    let media = QwenVlProcessor::from_dir(tiny(), Some(VideoKind::Qwen3Vl), ImageBackend::default()).unwrap();
    let chat = chat_format(&tiny(), &media).unwrap();
    assert_eq!(chat.tool_parser().name(), "hermes");
    let parsed = chat.parse_output("hi<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>");
    assert_eq!(parsed.content, "hi");
    assert_eq!(parsed.tool_calls.len(), 1);
}

#[test]
fn tiny_fixture_prepares_an_image_prompt() {
    let p = load(&tiny(), &ProcessorOptions::default()).unwrap();
    let messages = json!([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hé?"}]}]);
    let prompt = p.prepare(&messages, &generation(), &[Media::Image(gray(40, 24, 128))]).unwrap();
    let pads = prompt.media[0].input.meta.grid.iter().product::<usize>() / 4;
    assert_eq!(prompt.ids.iter().filter(|&&t| t == 500).count(), pads);
    assert!(prompt.text.ends_with("hé?<|im_end|>\n<|im_start|>assistant\n"), "{}", prompt.text);
    let tok = p.chat().tokenizer();
    assert_eq!(tok.decode(&prompt.ids, false).unwrap(), prompt.text);
    assert_eq!(&prompt.ids[..3], &[257, b'u'.into(), b's'.into()]);
}

#[test]
fn tiny_fixture_prepares_a_timestamped_video_prompt() {
    let p = load_processor(tiny(), &ProcessorOptions::default()).unwrap();
    let frames: Vec<RgbImage> = (0..6).map(|i| gray(32, 32, 40 * i as u8)).collect();
    let video = Video::new(frames, 2.0).unwrap();
    let messages = json!([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "what?"}]}]);
    let prompt = p.prepare(&messages, &generation(), &[Media::Video(video)]).unwrap();
    let item = &prompt.media[0];
    let [t, h, w] = item.input.meta.grid;
    assert_eq!(item.input.meta.modality, Modality::Video);
    assert_eq!(item.times.len(), t);
    assert_eq!(prompt.ids.iter().filter(|&&id| id == 501).count(), t * h * w / 4);
    assert_eq!(prompt.ids.iter().filter(|&&id| id == 498).count(), t);
    for time in &item.times {
        assert!(prompt.text.contains(&format!("<{time:.1} seconds>{VISION_START}{VIDEO_PAD}")), "{}", prompt.text);
    }
}

#[test]
fn prepare_rejects_media_the_prompt_does_not_reference() {
    let p = load(&tiny(), &ProcessorOptions::default()).unwrap();
    let messages = json!([{"role": "user", "content": "no image here"}]);
    let err = p.prepare(&messages, &generation(), &[Media::Image(gray(32, 32, 0))]).unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "{err:?}");
    let messages = json!([{"role": "user", "content": [{"type": "image"}]}]);
    let err = p.prepare(&messages, &generation(), &[]).unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "{err:?}");
}

#[test]
fn load_rejects_a_tokenizer_that_disagrees_with_config_token_ids() {
    assert!(load(&tiny_copy("consistent", |_| {}), &ProcessorOptions::default()).is_ok());
    for (key, token) in [
        ("image_token_id", IMAGE_PAD),
        ("video_token_id", VIDEO_PAD),
        ("vision_start_token_id", VISION_START),
        ("vision_end_token_id", VISION_END),
    ] {
        let dir = tiny_copy(key, |c| c[key] = json!(497));
        let err = load(&dir, &ProcessorOptions::default()).err().unwrap();
        assert!(matches!(&err, Error::Config(m) if m.contains(token)), "{key}: {err:?}");
    }
}

#[test]
fn load_needs_tokenizer_template_and_preprocessor_files() {
    for missing in ["tokenizer.json", "preprocessor_config.json"] {
        let dir = tiny_copy(&format!("without-{missing}"), |_| {});
        std::fs::remove_file(dir.join(missing)).unwrap();
        let err = load(&dir, &ProcessorOptions::default()).err().unwrap();
        assert!(matches!(&err, Error::Config(m) if m.contains(missing)), "{missing}: {err:?}");
    }
    let dir = tiny_copy("without-template", |_| {});
    std::fs::remove_file(dir.join("chat_template.jinja")).unwrap();
    assert!(matches!(load(&dir, &ProcessorOptions::default()), Err(Error::Config(_))));
}

#[test]
fn image_backends_both_produce_servable_prompts() {
    for backend in [ImageBackend::Torchvision, ImageBackend::Pil] {
        let p = load(&tiny(), &ProcessorOptions { image_backend: backend }).unwrap();
        let messages = json!([{"role": "user", "content": [{"type": "image"}]}]);
        let prompt = p.prepare(&messages, &generation(), &[Media::Image(gray(50, 30, 200))]).unwrap();
        assert_eq!(prompt.media[0].input.meta.grid, [1, 4, 6], "{backend:?}");
    }
}
