use std::path::{Path, PathBuf};

use archon_core::{
    Audio, Error, HostTensor, Media, MediaInput, MediaMeta, MediaProcessor, Modality, ProcessedMedia, RgbImage, Video,
};
use archon_media::ImageBackend;
use archon_models::qwen2_5_omni::positions::layout;
use archon_models::qwen2_5_omni::processor::{
    AUDIO, AUDIO_BOS, AUDIO_EOS, AutoSample, Expander, IMAGE, OmniMedia, VIDEO, VIDEO_MAX_PIXELS, VIDEO_MIN_PIXELS,
    VISION_BOS, VISION_EOS, audio_processor, chat_format, load, vision_processor,
};
use archon_models::qwen2_5_omni::{Config, audio_tokens};
use archon_models::{ProcessorOptions, load_processor};
use archon_tokenizer::{PromptExpander, RenderOptions};
use serde_json::{Value, json};

const IMAGE_ID: u32 = 500;
const VIDEO_ID: u32 = 501;
const AUDIO_ID: u32 = 502;

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen2.5-omni")
}

fn cfg() -> Config {
    Config::parse(&std::fs::read_to_string(tiny().join("config.json")).unwrap()).unwrap()
}

fn item(modality: Modality, grid: [usize; 3], soundtrack: bool) -> ProcessedMedia {
    let data = HostTensor::new(vec![0], vec![]).unwrap();
    ProcessedMedia {
        soundtrack,
        ..ProcessedMedia::new(MediaInput { meta: MediaMeta { modality, grid }, data }, vec![])
    }
}

fn gray(w: usize, h: usize, v: u8) -> RgbImage {
    RgbImage::new(w, h, vec![v; w * h * 3]).unwrap()
}

fn tone(samples: usize, rate: u32) -> Audio {
    let wave = (0..samples).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
    Audio::new(wave, rate).unwrap()
}

fn clip(frames: usize, fps: f64) -> Video {
    Video::new((0..frames).map(|i| gray(32, 32, (i * 15) as u8)).collect(), fps).unwrap()
}

fn generation() -> RenderOptions {
    RenderOptions { add_generation_prompt: true, ..Default::default() }
}

fn user(content: Value) -> Value {
    json!([{"role": "user", "content": content}])
}

fn count(ids: &[u32], id: u32) -> usize {
    ids.iter().filter(|&&t| t == id).count()
}

fn tiny_copy(name: &str, file: &str, edit: impl FnOnce(&mut Value)) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-models-qwen2-5-omni-processor").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for entry in std::fs::read_dir(tiny()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "json" || e == "jinja") {
            std::fs::copy(&path, dir.join(path.file_name().unwrap())).unwrap();
        }
    }
    let mut json: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(file)).unwrap()).unwrap();
    edit(&mut json);
    std::fs::write(dir.join(file), json.to_string()).unwrap();
    dir
}

fn omni_media() -> OmniMedia {
    let vision = vision_processor(&tiny(), ImageBackend::default()).unwrap();
    OmniMedia::new(Box::new(AutoSample(vision)), Box::new(audio_processor(&tiny()).unwrap()))
}

#[test]
fn expander_expands_each_modality_by_its_token_count() {
    let e = Expander::new(&cfg());
    for (text, media, want) in [
        (IMAGE, item(Modality::Image, [1, 4, 4], false), IMAGE.repeat(4)),
        (IMAGE, item(Modality::Image, [1, 2, 6], false), IMAGE.repeat(3)),
        (VIDEO, item(Modality::Video, [2, 2, 2], false), VIDEO.repeat(2)),
        (VIDEO, item(Modality::Video, [3, 4, 2], false), VIDEO.repeat(6)),
        (AUDIO, item(Modality::Audio, [21, 1, 1], false), AUDIO.repeat(5)),
        (AUDIO, item(Modality::Audio, [3, 1, 1], false), AUDIO.to_string()),
        (AUDIO, item(Modality::Audio, [400, 1, 1], false), AUDIO.repeat(audio_tokens(400))),
    ] {
        assert_eq!(e.expand(text, std::slice::from_ref(&media)).unwrap(), want, "{:?}", media.input.meta);
    }
}

#[test]
fn expander_passes_text_without_media_through() {
    let e = Expander::new(&cfg());
    for text in ["", "plain", "<|vision_bos|><|vision_eos|>", "<|audio_bos|>x<|audio_eos|>"] {
        assert_eq!(e.expand(text, &[]).unwrap(), text);
    }
}

#[test]
fn expander_keeps_surrounding_text_and_prompt_order() {
    let e = Expander::new(&cfg());
    let text = format!("a{AUDIO}b{IMAGE}c{VIDEO}d");
    let media = [
        item(Modality::Audio, [21, 1, 1], false),
        item(Modality::Image, [1, 2, 2], false),
        item(Modality::Video, [1, 2, 4], false),
    ];
    let want = format!("a{}b{IMAGE}c{}d", AUDIO.repeat(5), VIDEO.repeat(2));
    assert_eq!(e.expand(&text, &media).unwrap(), want);
}

#[test]
fn expander_interleaves_a_soundtrack_in_time_chunks() {
    let e = Expander::new(&cfg());
    let media = [item(Modality::Video, [3, 2, 2], false), item(Modality::Audio, [21, 1, 1], true)];
    let text = format!("{VISION_BOS}{VIDEO}{VISION_EOS}");
    let want = format!("{VISION_BOS}{AUDIO_BOS}{}{}{VIDEO}{AUDIO_EOS}{VISION_EOS}", VIDEO.repeat(2), AUDIO.repeat(5));
    assert_eq!(e.expand(&text, &media).unwrap(), want);
    let media = [item(Modality::Video, [2, 4, 2], false), item(Modality::Audio, [400, 1, 1], true)];
    let want = format!("{AUDIO_BOS}{}{}{}{AUDIO_EOS}", VIDEO.repeat(4), AUDIO.repeat(50), AUDIO.repeat(50));
    assert_eq!(e.expand(VIDEO, &media).unwrap(), want);
}

#[test]
fn expander_fails_closed_on_mismatched_media() {
    let e = Expander::new(&cfg());
    let img = item(Modality::Image, [1, 2, 2], false);
    let vid = item(Modality::Video, [1, 2, 2], false);
    let aud = item(Modality::Audio, [21, 1, 1], false);
    let track = item(Modality::Audio, [21, 1, 1], true);
    for (name, text, media) in [
        ("more placeholders than media", IMAGE.repeat(2), vec![img.clone()]),
        ("modality mismatch", AUDIO.to_string(), vec![img.clone()]),
        ("soundtrack without its video", AUDIO.to_string(), vec![track.clone()]),
        ("more media than placeholders", IMAGE.to_string(), vec![img.clone(), aud.clone()]),
        ("soundtrack after an image", format!("{IMAGE}{AUDIO}"), vec![img.clone(), track.clone()]),
        ("media without placeholders", "text".to_string(), vec![aud.clone()]),
        ("modality order", format!("{VIDEO}{IMAGE}"), vec![img.clone(), vid.clone()]),
        ("image grid not divisible", IMAGE.to_string(), vec![item(Modality::Image, [1, 3, 2], false)]),
        ("video grid not divisible", VIDEO.to_string(), vec![item(Modality::Video, [1, 2, 5], false)]),
        ("video placeholder without media", VIDEO.to_string(), vec![]),
        ("text item", IMAGE.to_string(), vec![item(Modality::Text, [1, 1, 1], false)]),
    ] {
        let err = e.expand(&text, &media).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{name}: {err:?}");
    }
    assert_eq!(e.expand(AUDIO, &[aud]).unwrap(), AUDIO.repeat(5));
}

#[test]
fn vision_processor_overrides_only_the_video_pixel_budget() {
    let p = vision_processor(&tiny(), ImageBackend::default()).unwrap();
    let video = p.video.as_ref().unwrap();
    assert_eq!((video.pixels.min_pixels, video.pixels.max_pixels), (VIDEO_MIN_PIXELS, VIDEO_MAX_PIXELS));
    assert_eq!((p.image.min_pixels, p.image.max_pixels), (1024, 16384));
    assert!(!video.sample_frames);
    let grid = p.process(&Media::Video(clip(2, 2.0))).unwrap().input.meta.grid;
    assert_eq!(grid, [1, 40, 40]);
    let grid = p.process(&Media::Image(gray(32, 32, 9))).unwrap().input.meta.grid;
    assert_eq!(grid, [1, 4, 4]);
}

#[test]
fn audio_processor_reads_the_whisper_preprocessor() {
    let a = audio_processor(&tiny()).unwrap();
    assert_eq!((a.feature_size, a.sampling_rate, a.hop_length, a.n_fft), (128, 16000, 160, 400));
    let missing = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-models-qwen2-5-omni-processor/no-such-dir");
    assert!(matches!(audio_processor(&missing), Err(Error::Config(_))));
}

#[test]
fn chat_format_has_no_tool_parser() {
    let chat = chat_format(&tiny(), &cfg()).unwrap();
    assert_eq!(chat.tool_parser().name(), "none");
    let text = "hi<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>";
    let parsed = chat.parse_output(text);
    assert_eq!(parsed.content, text);
    assert!(parsed.tool_calls.is_empty());
}

#[test]
fn auto_sample_samples_frames_only_above_the_target_fps() {
    let plain = vision_processor(&tiny(), ImageBackend::default()).unwrap();
    let auto = AutoSample(plain.clone());
    let frames = |p: &dyn MediaProcessor, v: Video| p.process(&Media::Video(v)).unwrap().input.meta.grid[0];
    assert_eq!(frames(&plain, clip(16, 8.0)), 8);
    assert_eq!(frames(&auto, clip(16, 8.0)), 2);
    assert_eq!(frames(&plain, clip(6, 2.0)), 3);
    assert_eq!(frames(&auto, clip(6, 2.0)), 3);
    let mut sampling = plain;
    sampling.video.as_mut().unwrap().sample_frames = true;
    assert_eq!(frames(&sampling, clip(7, 1.0)), 3);
    assert_eq!(frames(&AutoSample(sampling), clip(7, 1.0)), 4);
    assert_eq!(auto.modalities(), [Modality::Image, Modality::Video]);
}

#[test]
fn omni_media_routes_each_modality_to_its_processor() {
    let m = omni_media();
    assert_eq!(m.modalities(), [Modality::Image, Modality::Video, Modality::Audio]);
    let image = m.process(&Media::Image(gray(32, 32, 9))).unwrap();
    assert_eq!(image.input.meta, MediaMeta { modality: Modality::Image, grid: [1, 4, 4] });
    let audio = m.process(&Media::Audio(tone(8000, 16000))).unwrap();
    assert_eq!(audio.input.meta, MediaMeta { modality: Modality::Audio, grid: [50, 1, 1] });
    assert_eq!(audio.input.data.shape, [128, 50]);
    let resampled = m.process(&Media::Audio(tone(4000, 8000))).unwrap();
    assert_eq!(resampled.input.meta.grid, [50, 1, 1]);
    assert!(!audio.soundtrack && !image.soundtrack);
}

#[test]
fn a_video_soundtrack_is_a_separate_trailing_audio_item() {
    let m = omni_media();
    let video = clip(4, 2.0).with_audio(tone(16000, 16000));
    assert!(matches!(m.process(&Media::Video(video.clone())), Err(Error::Invalid(_))));
    let out =
        m.process_all(&[Media::Image(gray(32, 32, 1)), Media::Video(video), Media::Audio(tone(800, 16000))]).unwrap();
    let metas: Vec<(Modality, [usize; 3], bool)> =
        out.iter().map(|p| (p.input.meta.modality, p.input.meta.grid, p.soundtrack)).collect();
    assert_eq!(
        metas,
        [
            (Modality::Image, [1, 4, 4], false),
            (Modality::Video, [2, 40, 40], false),
            (Modality::Audio, [100, 1, 1], true),
            (Modality::Audio, [5, 1, 1], false),
        ]
    );
    assert!(m.process_all(&[]).unwrap().is_empty());
}

#[test]
fn tiny_fixture_prepares_an_image_prompt() {
    let p = load(&tiny(), &ProcessorOptions::default()).unwrap();
    let prompt = p
        .prepare(
            &user(json!([{"type": "image"}, {"type": "text", "text": "hé?"}])),
            &generation(),
            &[Media::Image(gray(40, 24, 128))],
        )
        .unwrap();
    let grid = prompt.media[0].input.meta.grid;
    assert_eq!(count(&prompt.ids, IMAGE_ID), cfg().vision_tokens(grid));
    assert!(prompt.text.ends_with("hé?<|im_end|>\n<|im_start|>assistant\n"), "{}", prompt.text);
    assert_eq!(p.chat().tokenizer().decode(&prompt.ids, false).unwrap(), prompt.text);
}

#[test]
fn tiny_fixture_prepares_an_audio_prompt() {
    let p = load_processor(tiny(), &ProcessorOptions::default()).unwrap();
    let prompt =
        p.prepare(&user(json!([{"type": "audio"}])), &generation(), &[Media::Audio(tone(8000, 16000))]).unwrap();
    assert_eq!(prompt.media[0].input.meta.grid, [50, 1, 1]);
    assert_eq!(count(&prompt.ids, AUDIO_ID), audio_tokens(50));
    let metas: Vec<MediaMeta> = prompt.media.iter().map(|m| m.input.meta).collect();
    let l = layout(&cfg(), &prompt.ids, &metas).unwrap();
    assert_eq!(l.spans.iter().map(|s| s.len).sum::<usize>(), audio_tokens(50));
}

#[test]
fn tiny_fixture_prepares_a_video_with_its_soundtrack() {
    let p = load(&tiny(), &ProcessorOptions::default()).unwrap();
    let video = clip(6, 2.0).with_audio(tone(48000, 16000));
    let prompt = p
        .prepare(
            &user(json!([{"type": "video"}, {"type": "text", "text": "and?"}])),
            &generation(),
            &[Media::Video(video)],
        )
        .unwrap();
    assert_eq!(prompt.media.len(), 2);
    assert!(prompt.media[1].soundtrack);
    let [vgrid, agrid] = [0, 1].map(|i| prompt.media[i].input.meta.grid);
    assert_eq!(vgrid, [3, 40, 40]);
    assert_eq!(agrid, [300, 1, 1]);
    assert_eq!(count(&prompt.ids, VIDEO_ID), cfg().vision_tokens(vgrid));
    assert_eq!(count(&prompt.ids, AUDIO_ID), audio_tokens(300));
    assert!(prompt.text.contains(&format!("{VISION_BOS}{AUDIO_BOS}{VIDEO}")), "{}", prompt.text);
    assert!(prompt.text.contains(&format!("{AUDIO_EOS}{VISION_EOS}and?")), "{}", prompt.text);
    let metas: Vec<MediaMeta> = prompt.media.iter().map(|m| m.input.meta).collect();
    let l = layout(&cfg(), &prompt.ids, &metas).unwrap();
    let covered = l.spans.iter().map(|s| s.len).sum::<usize>();
    assert_eq!(covered, cfg().vision_tokens(vgrid) + audio_tokens(300));
    assert_eq!(l.positions.len(), prompt.ids.len());
}

#[test]
fn prepare_rejects_media_the_prompt_does_not_reference() {
    let p = load(&tiny(), &ProcessorOptions::default()).unwrap();
    for (content, media) in [
        (json!("no media here"), vec![Media::Audio(tone(8000, 16000))]),
        (json!([{"type": "audio"}]), vec![]),
        (json!([{"type": "image"}]), vec![Media::Audio(tone(8000, 16000))]),
        (json!([{"type": "audio"}]), vec![Media::Video(clip(2, 2.0).with_audio(tone(8000, 16000)))]),
    ] {
        let err = p.prepare(&user(content.clone()), &generation(), &media).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{content}: {err:?}");
    }
}

#[test]
fn load_rejects_a_tokenizer_that_disagrees_with_config_token_ids() {
    assert!(load(&tiny_copy("consistent", "config.json", |_| {}), &ProcessorOptions::default()).is_ok());
    for key in [
        "image_token_index",
        "video_token_index",
        "audio_token_index",
        "vision_start_token_id",
        "vision_end_token_id",
        "audio_start_token_id",
        "audio_end_token_id",
    ] {
        let dir = tiny_copy(key, "config.json", |c| c[key] = json!(497));
        let err = load(&dir, &ProcessorOptions::default()).err().unwrap();
        assert!(matches!(err, Error::Config(_)), "{key}: {err:?}");
    }
}

#[test]
fn load_rejects_a_preprocessor_merge_size_that_disagrees_with_the_vision_tower() {
    let dir = tiny_copy("merge-size", "preprocessor_config.json", |c| c["merge_size"] = json!(1));
    let err = load(&dir, &ProcessorOptions::default()).err().unwrap();
    assert!(matches!(err, Error::Config(ref m) if m.contains("merge_size")), "{err:?}");
}

#[test]
fn load_needs_config_tokenizer_template_and_preprocessor_files() {
    for file in ["config.json", "tokenizer.json", "chat_template.jinja", "preprocessor_config.json"] {
        let dir = tiny_copy(&format!("without-{file}"), "config.json", |_| {});
        std::fs::remove_file(dir.join(file)).unwrap();
        assert!(load(&dir, &ProcessorOptions::default()).is_err(), "{file}");
    }
}

#[test]
fn image_backends_both_produce_servable_prompts() {
    for backend in [ImageBackend::Torchvision, ImageBackend::Pil] {
        let p = load(&tiny(), &ProcessorOptions { image_backend: backend }).unwrap();
        let prompt =
            p.prepare(&user(json!([{"type": "image"}])), &generation(), &[Media::Image(gray(50, 30, 77))]).unwrap();
        assert_eq!(count(&prompt.ids, IMAGE_ID), cfg().vision_tokens(prompt.media[0].input.meta.grid));
    }
}
