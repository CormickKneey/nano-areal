use std::path::{Path, PathBuf};

use archon_core::{
    DType, Error, HostData, KvStore, LogitsRows, Media, MediaEmbedding, MediaMeta, MemoryWeights, Modality, Model,
    ModelSpec, RgbImage, SafetensorsStore, SeqChunk, SpecialTokens, Video, WeightSource,
};
use archon_models::qwen3_vl::{Qwen3Vl, SITE_MODULES, SITES_PER_LAYER};
use archon_models::{LoadOptions, ProcessorOptions, load_processor, load_source};
use archon_nn::DenseStore;
use archon_reference::Reference;
use archon_tokenizer::{Prompt, RenderOptions};
use serde_json::{Value, json};

type Boxed = Box<dyn Model<Reference>>;

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl")
}

fn config() -> Value {
    serde_json::from_str(&std::fs::read_to_string(tiny().join("config.json")).unwrap()).unwrap()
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

fn mlx_name(name: &str) -> String {
    [
        ("model.language_model.", "language_model.model."),
        ("model.visual.", "vision_tower."),
        ("lm_head.", "language_model.lm_head."),
    ]
    .iter()
    .find_map(|(from, to)| name.strip_prefix(from).map(|rest| format!("{to}{rest}")))
    .unwrap_or_else(|| name.to_string())
}

const PATCH: &str = "model.visual.patch_embed.proj.weight";

fn mlx_dialect(channels_last: bool) -> MemoryWeights {
    let mut out = copy(if channels_last { &[PATCH] } else { &[] }, mlx_name);
    if channels_last {
        let (src, shape) = tensor(PATCH);
        let &[o, c, t, p, q] = shape.as_slice() else { panic!("{shape:?}") };
        let inner = t * p * q;
        let mut dst = vec![0f32; src.len()];
        for oi in 0..o {
            for ci in 0..c {
                for k in 0..inner {
                    dst[(oi * inner + k) * c + ci] = src[(oi * c + ci) * inner + k];
                }
            }
        }
        out.insert(mlx_name(PATCH), HostData::F32(&dst), &[o, t, p, q, c]).unwrap();
    }
    out
}

fn gray(w: usize, h: usize, v: u8) -> RgbImage {
    RgbImage::new(w, h, vec![v; w * h * 3]).unwrap()
}

fn prompt() -> Prompt {
    let p = load_processor(tiny(), &ProcessorOptions::default()).unwrap();
    let frames: Vec<RgbImage> = (0..4).map(|i| gray(32, 32, 50 * i as u8)).collect();
    let messages = json!([{"role": "user", "content": [
        {"type": "image"}, {"type": "video"}, {"type": "text", "text": "describe"}
    ]}]);
    let opts = RenderOptions { add_generation_prompt: true, ..Default::default() };
    let media = [Media::Image(gray(40, 24, 128)), Media::Video(Video::new(frames, 2.0).unwrap())];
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
        model_type: "qwen3_vl".into(),
        vocab_size: 512,
        hidden_size: 96,
        num_layers: 3,
        num_kv_heads: 2,
        head_dim: 32,
        dtype: DType::F32,
        modalities: vec![Modality::Text, Modality::Image, Modality::Video],
        special: SpecialTokens {
            image: Some(500),
            video: Some(501),
            vision_start: Some(498),
            vision_end: Some(499),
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
    let model = Qwen3Vl::<Reference>::load(
        &config().to_string(),
        &SafetensorsStore::open(tiny()).unwrap(),
        &LoadOptions { dtype: DType::BF16 },
    )
    .unwrap();
    assert_eq!(model.config().mrope_section, [6, 5, 5]);
    assert_eq!(model.spec().dtype, DType::BF16);
}

#[test]
fn media_tokens_count_merged_patches() {
    let model = canonical();
    for (modality, grid, n) in [
        (Modality::Image, [1, 4, 6], 6),
        (Modality::Image, [1, 2, 2], 1),
        (Modality::Video, [3, 4, 4], 12),
        (Modality::Video, [1, 2, 2], 1),
    ] {
        assert_eq!(model.media_tokens(&MediaMeta { modality, grid }).unwrap(), n, "{modality:?} {grid:?}");
    }
    for grid in [[1, 3, 2], [1, 2, 5]] {
        let err = model.media_tokens(&MediaMeta { modality: Modality::Image, grid }).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{grid:?}: {err:?}");
    }
    for modality in [Modality::Audio, Modality::Text] {
        let err = model.media_tokens(&MediaMeta { modality, grid: [21, 1, 1] }).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{modality:?}: {err:?}");
    }
}

#[test]
fn layout_spans_cover_every_placeholder_of_a_prepared_prompt() {
    let model = canonical();
    let prompt = prompt();
    let layout = model.layout(&prompt.ids, &metas(&prompt)).unwrap();
    assert_eq!(layout.positions.len(), prompt.ids.len());
    let video_frames = prompt.media[1].input.meta.grid[0];
    assert_eq!(layout.spans.len(), 1 + video_frames);
    let covered: usize = layout.spans.iter().map(|s| s.len).sum();
    let expected: usize = metas(&prompt).iter().map(|m| model.media_tokens(m).unwrap()).sum();
    assert_eq!(covered, expected);
    for s in &layout.spans {
        let want = if s.media == 0 { 500 } else { 501 };
        assert!(prompt.ids[s.start..s.start + s.len].iter().all(|&t| t == want), "{s:?}");
    }
    let err = model.layout(&prompt.ids, &metas(&prompt)[..1]).unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "{err:?}");
}

#[test]
fn encode_media_returns_one_embedding_per_item_with_deepstack_taps() {
    let model = canonical();
    let prompt = prompt();
    let embeds = encode(model.as_ref(), &prompt);
    assert_eq!(embeds.len(), 2);
    for (e, m) in embeds.iter().zip(&prompt.media) {
        let n = model.media_tokens(&m.input.meta).unwrap();
        assert_eq!(e.n_tokens(), n);
        assert_eq!(e.embeds.shape(), [n, 96]);
        assert_eq!(e.extra.len(), 2);
        assert!(e.extra.iter().all(|x| x.shape() == [n, 96]));
        assert!(values(e).iter().flatten().all(|x| x.is_finite()));
    }
}

#[test]
fn encode_media_is_independent_of_batching() {
    let model = canonical();
    let prompt = prompt();
    let batched = encode(model.as_ref(), &prompt);
    let reversed: Vec<_> = prompt.media.iter().rev().map(|m| &m.input).collect();
    let reversed = model.encode_media(&reversed).unwrap();
    for (i, m) in prompt.media.iter().enumerate() {
        let solo = model.encode_media(&[&m.input]).unwrap();
        assert_eq!(values(&solo[0]), values(&batched[i]), "item {i}");
        assert_eq!(values(&reversed[1 - i]), values(&batched[i]), "item {i}");
    }
    assert!(model.encode_media(&[]).unwrap().is_empty());
}

#[test]
fn forward_returns_the_requested_logit_rows() {
    let model = canonical();
    let prompt = prompt();
    let n = prompt.ids.len();
    let (all_shape, all) = logits(model.as_ref(), &prompt, LogitsRows::All).unwrap();
    assert_eq!(all_shape, [n, 512]);
    assert!(all.iter().all(|x| x.is_finite()));
    let (last_shape, last) = logits(model.as_ref(), &prompt, LogitsRows::Last).unwrap();
    assert_eq!(last_shape, [1, 512]);
    assert_eq!(last, &all[(n - 1) * 512..]);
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
fn mlx_community_dialect_loads_the_same_model() {
    let prompt = prompt();
    let reference = canonical();
    let want_media: Vec<_> = encode(reference.as_ref(), &prompt).iter().map(values).collect();
    let want_logits = logits(reference.as_ref(), &prompt, LogitsRows::All).unwrap();
    for channels_last in [false, true] {
        let weights = mlx_dialect(channels_last);
        assert!(!weights.contains("model.language_model.embed_tokens.weight"));
        let model = load_with(&config(), &weights).unwrap();
        let got_media: Vec<_> = encode(model.as_ref(), &prompt).iter().map(values).collect();
        assert_eq!(got_media, want_media, "channels_last {channels_last}");
        assert_eq!(logits(model.as_ref(), &prompt, LogitsRows::All).unwrap(), want_logits, "{channels_last}");
    }
}

#[test]
fn untied_checkpoints_read_lm_head_in_either_dialect() {
    let prompt = prompt();
    let want = logits(canonical().as_ref(), &prompt, LogitsRows::Last).unwrap();
    let (embed, shape) = tensor("model.language_model.embed_tokens.weight");
    let mut untied = config();
    untied["tie_word_embeddings"] = json!(false);
    for dialect in [false, true] {
        let mut weights = if dialect { mlx_dialect(false) } else { copy(&[], str::to_string) };
        let name = if dialect { "language_model.lm_head.weight" } else { "lm_head.weight" };
        let err = load_with(&untied, &weights).err().unwrap();
        assert!(matches!(err, Error::Weights(_)), "{err:?}");
        weights.insert(name, HostData::F32(&embed), &shape).unwrap();
        let model = load_with(&untied, &weights).unwrap();
        assert_eq!(logits(model.as_ref(), &prompt, LogitsRows::Last).unwrap(), want, "dialect {dialect}");
    }
}

#[test]
fn an_explicit_lm_head_overrides_tied_embeddings() {
    let prompt = prompt();
    let (_, shape) = tensor("model.language_model.embed_tokens.weight");
    let mut weights = copy(&[], str::to_string);
    weights.insert("lm_head.weight", HostData::F32(&vec![0.0; shape.iter().product()]), &shape).unwrap();
    let model = load_with(&config(), &weights).unwrap();
    let (_, l) = logits(model.as_ref(), &prompt, LogitsRows::Last).unwrap();
    assert!(l.iter().all(|&x| x == 0.0));
}

#[test]
fn missing_or_misshapen_tensors_fail_the_load() {
    for name in [
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "model.language_model.layers.2.mlp.down_proj.weight",
        PATCH,
        "model.visual.merger.linear_fc2.weight",
    ] {
        let err = load_with(&config(), &copy(&[name], str::to_string)).err().unwrap();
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
    let dims = [(96, 128), (96, 64), (96, 64), (128, 96), (96, 192), (96, 192), (192, 96)];
    for (i, site) in sites.iter().enumerate() {
        let (layer, module) = (i / SITES_PER_LAYER, SITE_MODULES[i % SITES_PER_LAYER]);
        assert_eq!(site.name, format!("model.language_model.layers.{layer}.{module}"));
        assert_eq!((site.d_in, site.d_out), dims[i % SITES_PER_LAYER], "{}", site.name);
    }
    assert_eq!(model.layered().map(|l| l.num_layers()), Some(3));
}
