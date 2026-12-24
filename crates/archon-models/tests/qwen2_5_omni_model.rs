use std::path::{Path, PathBuf};

use archon_core::{
    Audio, DType, Error, HostData, KvStore, LogitsRows, Media, MediaEmbedding, MediaMeta, MemoryWeights, Modality,
    Model, ModelSpec, RgbImage, SafetensorsStore, SeqChunk, SpecialTokens, Video, WeightSource,
};
use archon_models::qwen2_5_omni::{Qwen25Omni, SITE_MODULES, SITES_PER_LAYER};
use archon_models::{LoadOptions, ProcessorOptions, load_processor, load_source};
use archon_nn::DenseStore;
use archon_reference::Reference;
use archon_tokenizer::{Prompt, RenderOptions};
use serde_json::{Value, json};

type Boxed = Box<dyn Model<Reference>>;

const IMAGE_ID: u32 = 500;
const VIDEO_ID: u32 = 501;
const AUDIO_ID: u32 = 502;
const VOCAB: usize = 512;
const EMBED: &str = "model.embed_tokens.weight";

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen2.5-omni")
}

fn config() -> Value {
    serde_json::from_str(&std::fs::read_to_string(tiny().join("config.json")).unwrap()).unwrap()
}

fn nested_config() -> Value {
    json!({"model_type": "qwen2_5_omni", "enable_talker": false, "thinker_config": config()})
}

fn f32_opts() -> LoadOptions {
    LoadOptions { dtype: DType::F32 }
}

fn load_with(config: &Value, weights: &dyn WeightSource) -> archon_core::Result<Boxed> {
    load_source::<Reference>(&config.to_string(), weights, &f32_opts())
}

fn canonical() -> Boxed {
    load_with(&config(), &SafetensorsStore::open(tiny()).unwrap()).unwrap()
}

fn copy(skip: &[&str], rename: impl Fn(&str) -> String) -> MemoryWeights {
    let store = SafetensorsStore::open(tiny()).unwrap();
    let mut out = MemoryWeights::new();
    for name in store.names() {
        if skip.contains(&name) {
            continue;
        }
        let view = store.view(name).unwrap();
        out.insert(rename(name), view.host(), view.shape).unwrap();
    }
    out
}

fn tensor(name: &str) -> (Vec<f32>, Vec<usize>) {
    let store = SafetensorsStore::open(tiny()).unwrap();
    let view = store.view(name).unwrap();
    (view.host().to_f32().unwrap(), view.shape.to_vec())
}

fn gray(w: usize, h: usize, v: u8) -> RgbImage {
    RgbImage::new(w, h, vec![v; w * h * 3]).unwrap()
}

fn tone(samples: usize, step: f32) -> Audio {
    Audio::new((0..samples).map(|i| (i as f32 * step).sin() * 0.3).collect(), 16000).unwrap()
}

fn prompt() -> Prompt {
    let p = load_processor(tiny(), &ProcessorOptions::default()).unwrap();
    let frames: Vec<RgbImage> = (0..2).map(|i| gray(32, 32, 60 + 90 * i as u8)).collect();
    let video = Video::new(frames, 2.0).unwrap().with_audio(tone(16000, 0.07));
    let messages = json!([{"role": "user", "content": [
        {"type": "image"}, {"type": "audio"}, {"type": "video"}, {"type": "text", "text": "describe"}
    ]}]);
    let opts = RenderOptions { add_generation_prompt: true, ..Default::default() };
    let media = [Media::Image(gray(40, 24, 128)), Media::Audio(tone(8000, 0.03)), Media::Video(video)];
    p.prepare(&messages, &opts, &media).unwrap()
}

fn metas(prompt: &Prompt) -> Vec<MediaMeta> {
    prompt.media.iter().map(|m| m.input.meta).collect()
}

fn encode(model: &dyn Model<Reference>, prompt: &Prompt) -> Vec<MediaEmbedding<Reference>> {
    let inputs: Vec<_> = prompt.media.iter().map(|m| &m.input).collect();
    model.encode_media(&inputs).unwrap()
}

fn values(e: &MediaEmbedding<Reference>) -> Vec<Vec<f32>> {
    std::iter::once(&e.embeds).chain(&e.extra).map(|t| t.to_vec_f32().unwrap()).collect()
}

fn logits(model: &dyn Model<Reference>, prompt: &Prompt, rows: LogitsRows) -> Option<(Vec<usize>, Vec<f32>)> {
    let embeds = encode(model, prompt);
    let media: Vec<&MediaEmbedding<Reference>> = embeds.iter().collect();
    let layout = model.layout(&prompt.ids, &metas(prompt)).unwrap();
    let mut store = DenseStore::<Reference>::new(model.spec().num_layers);
    let seq = store.add_seq();
    store.begin(&[(seq, prompt.ids.len())]).unwrap();
    let chunk = SeqChunk { tokens: &prompt.ids, layout: &layout, media: &media, logits: rows };
    let mut out = model.forward(&[chunk], &mut store).unwrap();
    store.commit().unwrap();
    out.pop().unwrap().map(|t| (t.shape(), t.to_vec_f32().unwrap()))
}

#[test]
fn spec_describes_the_checkpoint() {
    let want = ModelSpec {
        model_type: "qwen2_5_omni".into(),
        vocab_size: VOCAB,
        hidden_size: 96,
        num_layers: 3,
        num_kv_heads: 2,
        head_dim: 24,
        dtype: DType::F32,
        modalities: vec![Modality::Text, Modality::Image, Modality::Video, Modality::Audio],
        special: SpecialTokens {
            image: Some(IMAGE_ID),
            video: Some(VIDEO_ID),
            audio: Some(AUDIO_ID),
            vision_start: Some(498),
            vision_end: Some(499),
            audio_start: Some(503),
            audio_end: Some(504),
            ..Default::default()
        },
    };
    assert_eq!(canonical().spec(), &want);
    let mut c = config();
    c["text_config"]["eos_token_id"] = json!([7, 8]);
    c["text_config"]["bos_token_id"] = json!(5);
    c["text_config"]["pad_token_id"] = json!(6);
    let model = load_with(&c, &SafetensorsStore::open(tiny()).unwrap()).unwrap();
    let special = &model.spec().special;
    assert_eq!((special.bos, special.eos.as_slice(), special.pad), (Some(5), &[7, 8][..], Some(6)));
}

#[test]
fn load_keeps_the_parsed_config() {
    let model = Qwen25Omni::<Reference>::load(
        &config().to_string(),
        &SafetensorsStore::open(tiny()).unwrap(),
        &LoadOptions { dtype: DType::BF16 },
    )
    .unwrap();
    assert_eq!(model.config().mrope_section, [2, 5, 5]);
    assert!(!model.config().nested);
    assert_eq!(model.spec().dtype, DType::BF16);
}

#[test]
fn media_tokens_count_merged_patches_and_audio_frames() {
    let model = canonical();
    for (modality, grid, n) in [
        (Modality::Image, [1, 4, 6], 6),
        (Modality::Image, [1, 2, 2], 1),
        (Modality::Video, [3, 4, 4], 12),
        (Modality::Video, [1, 2, 2], 1),
        (Modality::Audio, [21, 1, 1], 5),
        (Modality::Audio, [3, 1, 1], 1),
        (Modality::Audio, [3000, 1, 1], 750),
    ] {
        assert_eq!(model.media_tokens(&MediaMeta { modality, grid }).unwrap(), n, "{modality:?} {grid:?}");
    }
    for (modality, grid) in [
        (Modality::Image, [1, 3, 2]),
        (Modality::Video, [1, 2, 5]),
        (Modality::Audio, [2, 1, 1]),
        (Modality::Audio, [0, 1, 1]),
        (Modality::Audio, [21, 2, 1]),
        (Modality::Audio, [21, 1, 3]),
        (Modality::Text, [1, 1, 1]),
    ] {
        let err = model.media_tokens(&MediaMeta { modality, grid }).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{modality:?} {grid:?}: {err:?}");
    }
}

#[test]
fn layout_spans_cover_every_placeholder_of_a_prepared_prompt() {
    let model = canonical();
    let prompt = prompt();
    let modalities: Vec<(Modality, bool)> =
        prompt.media.iter().map(|m| (m.input.meta.modality, m.soundtrack)).collect();
    assert_eq!(
        modalities,
        [(Modality::Image, false), (Modality::Audio, false), (Modality::Video, false), (Modality::Audio, true)]
    );
    let layout = model.layout(&prompt.ids, &metas(&prompt)).unwrap();
    assert_eq!(layout.positions.len(), prompt.ids.len());
    let covered: usize = layout.spans.iter().map(|s| s.len).sum();
    let expected: usize = metas(&prompt).iter().map(|m| model.media_tokens(m).unwrap()).sum();
    assert_eq!(covered, expected);
    for s in &layout.spans {
        let want = [IMAGE_ID, AUDIO_ID, VIDEO_ID, AUDIO_ID][s.media];
        assert!(prompt.ids[s.start..s.start + s.len].iter().all(|&t| t == want), "{s:?}");
    }
    let err = model.layout(&prompt.ids, &metas(&prompt)[..3]).unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "{err:?}");
}

#[test]
fn encode_media_returns_one_embedding_per_item_in_input_order() {
    let model = canonical();
    let prompt = prompt();
    let embeds = encode(model.as_ref(), &prompt);
    assert_eq!(embeds.len(), prompt.media.len());
    for (e, m) in embeds.iter().zip(&prompt.media) {
        let n = model.media_tokens(&m.input.meta).unwrap();
        assert_eq!(e.n_tokens(), n);
        assert_eq!(e.embeds.shape(), [n, 96]);
        assert!(e.extra.is_empty());
        assert!(values(e).iter().flatten().all(|x| x.is_finite()));
    }
}

#[test]
fn encode_media_is_independent_of_batching() {
    let model = canonical();
    let prompt = prompt();
    let batched = encode(model.as_ref(), &prompt);
    let n = prompt.media.len();
    let reversed: Vec<_> = prompt.media.iter().rev().map(|m| &m.input).collect();
    let reversed = model.encode_media(&reversed).unwrap();
    for (i, m) in prompt.media.iter().enumerate() {
        let solo = model.encode_media(&[&m.input]).unwrap();
        assert_eq!(values(&solo[0]), values(&batched[i]), "item {i}");
        assert_eq!(values(&reversed[n - 1 - i]), values(&batched[i]), "item {i}");
    }
    assert!(model.encode_media(&[]).unwrap().is_empty());
}

#[test]
fn forward_returns_the_requested_logit_rows() {
    let model = canonical();
    let prompt = prompt();
    let n = prompt.ids.len();
    let (all_shape, all) = logits(model.as_ref(), &prompt, LogitsRows::All).unwrap();
    assert_eq!(all_shape, [n, VOCAB]);
    assert!(all.iter().all(|x| x.is_finite()));
    let (last_shape, last) = logits(model.as_ref(), &prompt, LogitsRows::Last).unwrap();
    assert_eq!(last_shape, [1, VOCAB]);
    assert_eq!(last, &all[(n - 1) * VOCAB..]);
    assert!(logits(model.as_ref(), &prompt, LogitsRows::None).is_none());
}

#[test]
fn forward_rejects_chunks_that_disagree_with_the_kv_step() {
    let model = canonical();
    let tokens = [1u32, 2, 3];
    let layout = model.layout(&tokens, &[]).unwrap();
    let mut store = DenseStore::<Reference>::new(3);
    let seq = store.add_seq();
    store.begin(&[(seq, 2)]).unwrap();
    let chunk = SeqChunk { tokens: &tokens, layout: &layout, media: &[], logits: LogitsRows::Last };
    let err = model.forward(&[chunk], &mut store).err().unwrap();
    assert!(matches!(err, Error::Invalid(_)), "{err:?}");
    store.abort();
}

#[test]
fn nested_configs_read_thinker_prefixed_weights() {
    let prompt = prompt();
    let want = logits(canonical().as_ref(), &prompt, LogitsRows::All).unwrap();
    let flat = copy(&[], str::to_string);
    let err = load_with(&nested_config(), &flat).err().unwrap();
    assert!(matches!(err, Error::Weights(_)), "{err:?}");
    let nested = copy(&[], |name| format!("thinker.{name}"));
    let model = load_with(&nested_config(), &nested).unwrap();
    assert_eq!(logits(model.as_ref(), &prompt, LogitsRows::All).unwrap(), want);
    let sites = model.adapter_sites();
    assert_eq!(sites[0].name, format!("thinker.model.layers.0.{}", SITE_MODULES[0]));
    assert_eq!(sites.len(), 3 * SITES_PER_LAYER);
}

#[test]
fn untied_checkpoints_need_an_lm_head() {
    let err = load_with(&config(), &copy(&["lm_head.weight"], str::to_string)).err().unwrap();
    assert!(matches!(&err, Error::Weights(m) if m.contains("lm_head.weight")), "{err:?}");
}

#[test]
fn tied_checkpoints_use_the_embedding_only_without_an_lm_head() {
    let prompt = prompt();
    let mut tied = config();
    tied["tie_word_embeddings"] = json!(true);
    let with_head = load_with(&tied, &copy(&[], str::to_string)).unwrap();
    let want = logits(canonical().as_ref(), &prompt, LogitsRows::Last).unwrap();
    assert_eq!(logits(with_head.as_ref(), &prompt, LogitsRows::Last).unwrap(), want);
    let headless = load_with(&tied, &copy(&["lm_head.weight"], str::to_string)).unwrap();
    let (embed, shape) = tensor(EMBED);
    let mut embed_as_head = copy(&["lm_head.weight"], str::to_string);
    embed_as_head.insert("lm_head.weight", HostData::F32(&embed), &shape).unwrap();
    let untied = load_with(&config(), &embed_as_head).unwrap();
    assert_eq!(
        logits(headless.as_ref(), &prompt, LogitsRows::Last).unwrap(),
        logits(untied.as_ref(), &prompt, LogitsRows::Last).unwrap()
    );
}

#[test]
fn missing_or_misshapen_tensors_fail_the_load() {
    for name in [
        EMBED,
        "model.norm.weight",
        "model.layers.2.mlp.down_proj.weight",
        "lm_head.weight",
        "visual.patch_embed.proj.weight",
        "visual.merger.mlp.2.weight",
        "audio_tower.conv1.weight",
        "audio_tower.proj.weight",
        "audio_tower.layers.0.self_attn.k_proj.weight",
    ] {
        let err = load_with(&config(), &copy(&[name], str::to_string)).err().unwrap_or_else(|| panic!("{name}"));
        assert!(matches!(&err, Error::Weights(m) if m.contains(name)), "{name}: {err:?}");
        let (data, shape) = tensor(name);
        let mut wrong = copy(&[name], str::to_string);
        let reshaped = if shape.len() == 1 { vec![1, data.len()] } else { vec![data.len()] };
        wrong.insert(name, HostData::F32(&data), &reshaped).unwrap();
        assert!(load_with(&config(), &wrong).is_err(), "{name} reshaped");
    }
}

#[test]
fn adapter_sites_cover_every_decoder_layer() {
    let model = canonical();
    let sites = model.adapter_sites();
    assert_eq!(sites.len(), 3 * SITES_PER_LAYER);
    let dims = [(96, 96), (96, 48), (96, 48), (96, 96), (96, 192), (96, 192), (192, 96)];
    for (i, site) in sites.iter().enumerate() {
        let (layer, module) = (i / SITES_PER_LAYER, SITE_MODULES[i % SITES_PER_LAYER]);
        assert_eq!(site.name, format!("model.layers.{layer}.{module}"));
        assert_eq!((site.d_in, site.d_out), dims[i % SITES_PER_LAYER], "{}", site.name);
    }
    assert_eq!(model.layered().map(|l| l.num_layers()), Some(3));
}
