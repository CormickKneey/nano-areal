//! Deliberately broken implementations must be caught (rattle's `tests/flaws`).
//! If one of these starts passing, a suite has lost its teeth.

use archon_conformance::model::{FixtureTol, check_model};
use archon_conformance::{Report, backend, engine, fixture_dir, kv, model, processor};
use archon_core::attention::paged_attention_composed;
use archon_core::{
    AttnMask, Backend, BinaryOp, DType, HostData, HostTensor, Media, MediaInput, MediaMeta, MediaProcessor, Modality,
    PagedMeta, PagedSeq, ProcessedMedia, QuantSpec, ReduceOp, Result, RgbImage, SafetensorsStore, UnaryOp,
};
use archon_engine::Flaw;
use archon_media::WhisperFeatureExtractor;
use archon_media::qwen_vl::{QwenVlProcessor, patchify};
use archon_media::{Resampler, resize_bicubic};
use archon_models::LoadOptions;
use archon_models::flaws::{ModelFlaw, set_flaw as set_model_flaw};
use archon_models::qwen3_vl::processor::{Expander, VIDEO_PAD, VISION_END, VISION_START};
use archon_reference::{CpuTensor, Reference};
use archon_tokenizer::minijinja::{Environment, Value as JValue};
use archon_tokenizer::{ChatTemplate, PromptExpander};

const NO_CAUSAL: u8 = 1;
const SEGMENTS_AS_NONE: u8 = 2;
const ROPE_NO_ROTATE: u8 = 3;
const BF16_TRUNCATE: u8 = 4;
const NIBBLE_REVERSED: u8 = 5;
const PAGED_TOP_LEFT: u8 = 6;
const SCATTER_OFF_BY_ONE: u8 = 7;
const BATCH_VARIANT: u8 = 8;
const GLU_SWAPPED: u8 = 9;
const ADD_RMS_STALE: u8 = 10;
const RMS_ROPE_UNWEIGHTED: u8 = 11;
const QMM_REV_NO_BIAS: u8 = 12;

/// `Reference` with flaw `K` injected.
#[derive(Copy, Clone, Default, Debug)]
struct Flawed<const K: u8>;

impl<const K: u8> Backend for Flawed<K> {
    type Tensor = CpuTensor;
    const NAME: &'static str = "flawed";

    fn from_host(data: HostData<'_>, shape: &[usize]) -> Result<CpuTensor> {
        Reference::from_host(data, shape)
    }
    fn to_host_f32(t: &CpuTensor) -> Result<Vec<f32>> {
        Reference::to_host_f32(t)
    }
    fn to_host_i32(t: &CpuTensor) -> Result<Vec<i32>> {
        Reference::to_host_i32(t)
    }
    fn shape(t: &CpuTensor) -> Vec<usize> {
        Reference::shape(t)
    }
    fn dtype(t: &CpuTensor) -> DType {
        Reference::dtype(t)
    }
    fn full(shape: &[usize], value: f64, dtype: DType) -> Result<CpuTensor> {
        Reference::full(shape, value, dtype)
    }
    fn cast(t: &CpuTensor, dtype: DType) -> Result<CpuTensor> {
        if K == BF16_TRUNCATE && dtype == DType::BF16 && t.dtype() == DType::F32 {
            let v: Vec<f32> =
                Reference::to_host_f32(t)?.iter().map(|x| f32::from_bits(x.to_bits() & 0xFFFF_0000)).collect();
            return Reference::cast(&Reference::from_host(HostData::F32(&v), t.shape())?, dtype);
        }
        Reference::cast(t, dtype)
    }
    fn reshape(t: &CpuTensor, shape: &[usize]) -> Result<CpuTensor> {
        Reference::reshape(t, shape)
    }
    fn permute(t: &CpuTensor, axes: &[usize]) -> Result<CpuTensor> {
        Reference::permute(t, axes)
    }
    fn slice(t: &CpuTensor, axis: usize, start: usize, end: usize) -> Result<CpuTensor> {
        Reference::slice(t, axis, start, end)
    }
    fn concat(ts: &[&CpuTensor], axis: usize) -> Result<CpuTensor> {
        Reference::concat(ts, axis)
    }
    fn broadcast_to(t: &CpuTensor, shape: &[usize]) -> Result<CpuTensor> {
        Reference::broadcast_to(t, shape)
    }
    fn unary(op: UnaryOp, t: &CpuTensor) -> Result<CpuTensor> {
        Reference::unary(op, t)
    }
    fn binary(op: BinaryOp, a: &CpuTensor, b: &CpuTensor) -> Result<CpuTensor> {
        Reference::binary(op, a, b)
    }
    fn reduce(op: ReduceOp, t: &CpuTensor, axis: usize, keepdim: bool) -> Result<CpuTensor> {
        Reference::reduce(op, t, axis, keepdim)
    }
    fn matmul(a: &CpuTensor, b: &CpuTensor) -> Result<CpuTensor> {
        Reference::matmul(a, b)
    }
    fn gather(table: &CpuTensor, ids: &CpuTensor) -> Result<CpuTensor> {
        Reference::gather(table, ids)
    }
    fn softmax(t: &CpuTensor, axis: usize) -> Result<CpuTensor> {
        Reference::softmax(t, axis)
    }
    fn linear(x: &CpuTensor, w: &CpuTensor, b: Option<&CpuTensor>) -> Result<CpuTensor> {
        Reference::linear(x, w, b)
    }
    fn rms_norm(x: &CpuTensor, w: &CpuTensor, eps: f32) -> Result<CpuTensor> {
        Reference::rms_norm(x, w, eps)
    }
    fn layer_norm(x: &CpuTensor, w: Option<&CpuTensor>, b: Option<&CpuTensor>, eps: f32) -> Result<CpuTensor> {
        Reference::layer_norm(x, w, b, eps)
    }
    fn glu(act: UnaryOp, gate: &CpuTensor, up: &CpuTensor) -> Result<CpuTensor> {
        if K == GLU_SWAPPED {
            return Reference::glu(act, up, gate);
        }
        Reference::glu(act, gate, up)
    }
    fn add_rms_norm(x: &CpuTensor, r: &CpuTensor, w: &CpuTensor, eps: f32) -> Result<(CpuTensor, CpuTensor)> {
        let (s, n) = Reference::add_rms_norm(x, r, w, eps)?;
        if K == ADD_RMS_STALE {
            // Normalizes the residual stream before the update landed.
            return Ok((s, Reference::rms_norm(x, w, eps)?));
        }
        Ok((s, n))
    }
    fn rms_norm_rope(x: &CpuTensor, w: &CpuTensor, eps: f32, cos: &CpuTensor, sin: &CpuTensor) -> Result<CpuTensor> {
        if K == RMS_ROPE_UNWEIGHTED {
            let ones = Reference::full(&Reference::shape(w), 1.0, Reference::dtype(w))?;
            return Reference::rms_norm_rope(x, &ones, eps, cos, sin);
        }
        Reference::rms_norm_rope(x, w, eps, cos, sin)
    }
    fn rope(x: &CpuTensor, cos: &CpuTensor, sin: &CpuTensor) -> Result<CpuTensor> {
        if K == ROPE_NO_ROTATE {
            let a = Reference::binary(BinaryOp::Mul, x, cos)?;
            return Reference::binary(BinaryOp::Add, &a, &Reference::binary(BinaryOp::Mul, x, sin)?);
        }
        Reference::rope(x, cos, sin)
    }
    fn sdpa(q: &CpuTensor, k: &CpuTensor, v: &CpuTensor, scale: f32, mask: AttnMask<'_>) -> Result<CpuTensor> {
        let mask = match mask {
            AttnMask::Causal if K == NO_CAUSAL => AttnMask::None,
            AttnMask::Segments(_) if K == SEGMENTS_AS_NONE => AttnMask::None,
            m => m,
        };
        Reference::sdpa(q, k, v, scale, mask)
    }
    fn quantized_matmul_rev(
        g: &CpuTensor,
        w: &CpuTensor,
        scales: &CpuTensor,
        biases: &CpuTensor,
        spec: QuantSpec,
    ) -> Result<CpuTensor> {
        if K == QMM_REV_NO_BIAS {
            // Drops the affine offset: right for zero-point-free codes only.
            let zeros = Reference::full(biases.shape(), 0.0, Reference::dtype(biases))?;
            return Reference::quantized_matmul_rev(g, w, scales, &zeros, spec);
        }
        // The default composition, over this backend's (possibly flawed) dequantize.
        Self::matmul(g, &Self::dequantize(w, scales, biases, spec)?)
    }
    // `quantized_matmul` / `quantized_gather` keep their defaults over this.
    fn dequantize(w: &CpuTensor, scales: &CpuTensor, biases: &CpuTensor, spec: QuantSpec) -> Result<CpuTensor> {
        if K == NIBBLE_REVERSED {
            let (bits, n) = (spec.bits, spec.per_word());
            let mask = spec.max_code();
            let words: Vec<u32> = Reference::to_host_i32(w)?
                .into_iter()
                .map(|x| {
                    let x = x as u32;
                    (0..n)
                        .fold(0, |acc, i| acc | (((x >> (bits as usize * i)) & mask) << (bits as usize * (n - 1 - i))))
                })
                .collect();
            let w = Reference::from_host(HostData::U32(&words), w.shape())?;
            return Reference::dequantize(&w, scales, biases, spec);
        }
        Reference::dequantize(w, scales, biases, spec)
    }
    fn scatter_rows(dst: &CpuTensor, idx: &CpuTensor, src: &CpuTensor) -> Result<CpuTensor> {
        if K == SCATTER_OFF_BY_ONE {
            let n = dst.shape()[0] as i32;
            let next: Vec<i32> = Reference::to_host_i32(idx)?.iter().map(|&r| (r + 1) % n).collect();
            return Reference::scatter_rows(dst, &Reference::from_host(HostData::I32(&next), idx.shape())?, src);
        }
        Reference::scatter_rows(dst, idx, src)
    }
    fn paged_attention(
        q: &CpuTensor,
        k_pool: &CpuTensor,
        v_pool: &CpuTensor,
        meta: &PagedMeta<Self>,
        scale: f32,
    ) -> Result<CpuTensor> {
        if K == PAGED_TOP_LEFT {
            // Causal from the first key: row i sees keys 0..=i, not the cache.
            let seqs = meta.seqs().iter().map(|s| PagedSeq { kv_len: s.q_len, ..s.clone() }).collect();
            let top_left = PagedMeta::<Reference>::new(meta.block_size(), meta.num_blocks(), seqs)?;
            return Reference::paged_attention(q, k_pool, v_pool, &top_left, scale);
        }
        if K == BATCH_VARIANT {
            // Numerics that depend on the batch: within tolerance, not invariant.
            let scale = scale * (1.0 + 1e-6 * (meta.seqs().len() - 1) as f32);
            return paged_attention_composed::<Self>(q, k_pool, v_pool, meta, scale);
        }
        paged_attention_composed::<Self>(q, k_pool, v_pool, meta, scale)
    }
}

#[track_caller]
fn assert_caught(report: &Report, check: &str) {
    assert!(!report.is_ok(), "flaw slipped through:\n{}", report.details());
    assert!(report.has_failure(check), "expected a failing `{check}` check:\n{report}");
}

fn fixture<B: Backend>() -> Report {
    model::check_fixture::<B>(fixture_dir("tiny-qwen3-vl")).expect("fixture run")
}

#[test]
fn backend_suite_catches_operator_flaws() {
    assert_caught(&backend::check_all::<Flawed<NO_CAUSAL>>(), "Causal");
    assert_caught(&backend::check_all::<Flawed<SEGMENTS_AS_NONE>>(), "Segments");
    assert_caught(&backend::check_all::<Flawed<ROPE_NO_ROTATE>>(), "rope");
    assert_caught(&backend::check_all::<Flawed<GLU_SWAPPED>>(), "glu");
    assert_caught(&backend::check_all::<Flawed<ADD_RMS_STALE>>(), "add_rms_norm");
    assert_caught(&backend::check_all::<Flawed<RMS_ROPE_UNWEIGHTED>>(), "rms_norm_rope");
    assert_caught(&backend::check_all::<Flawed<BF16_TRUNCATE>>(), "cast f32->bf16");
    let reversed = backend::check_all::<Flawed<NIBBLE_REVERSED>>();
    for op in ["dequantize", "quantized_matmul", "quantized_matmul_rev", "quantized_gather"] {
        assert_caught(&reversed, op);
    }
    let no_bias = backend::check_all::<Flawed<QMM_REV_NO_BIAS>>();
    assert_caught(&no_bias, "quantized_matmul_rev");
    assert!(!no_bias.has_failure("quantized_matmul "), "{no_bias}");
    assert_caught(&backend::check_all::<Flawed<PAGED_TOP_LEFT>>(), "paged_attention");
    assert_caught(&backend::check_all::<Flawed<SCATTER_OFF_BY_ONE>>(), "scatter_rows");
}

#[test]
fn kv_suite_catches_paged_kv_flaws() {
    assert_caught(&kv::check_all::<Flawed<PAGED_TOP_LEFT>>(), "paged == dense");
    assert_caught(&kv::check_all::<Flawed<SCATTER_OFF_BY_ONE>>(), "paged == dense");
    let variant = kv::check_all::<Flawed<BATCH_VARIANT>>();
    assert_caught(&variant, "batch invariant");
    assert!(!variant.has_failure("paged == dense"), "{variant}");
}

#[test]
fn fixture_suite_catches_paged_kv_flaws() {
    for report in [fixture::<Flawed<PAGED_TOP_LEFT>>(), fixture::<Flawed<SCATTER_OFF_BY_ONE>>()] {
        assert_caught(&report, "logits paged batch");
        assert!(!report.has_failure("logits packed batch"), "{report}");
    }
}

fn engine_suite<B: Backend>(flaw: Flaw) -> Report {
    let mut settings = engine::Settings::new(true);
    settings.base.flaw = flaw;
    engine::check_fixture::<B>(fixture_dir("tiny-qwen3-vl"), &settings).expect("engine run")
}

#[test]
fn engine_suite_catches_prefix_cache_ignoring_media() {
    let report = engine_suite::<Reference>(Flaw::PrefixIgnoresMedia);
    assert_caught(&report, "other pixels image hit");
    assert_caught(&report, "other pixels image ");
}

#[test]
fn engine_suite_catches_slot_seeded_sampling() {
    let report = engine_suite::<Reference>(Flaw::RngBySlot);
    assert_caught(&report, "sampling: ");
    assert!(!report.has_failure("concurrent"), "greedy requests draw no randomness:\n{report}");
}

#[test]
fn engine_suite_catches_leaked_preemption() {
    assert_caught(&engine_suite::<Reference>(Flaw::LeakOnPreempt), "preempt");
}

/// A batch-variant backend passes solo but not concurrent serving in exact
/// mode.
#[test]
fn engine_suite_catches_batch_variant_backend() {
    let report = engine_suite::<Flawed<BATCH_VARIANT>>(Flaw::None);
    assert_caught(&report, "concurrent: ");
    assert!(!report.has_failure("solo: "), "{report}");
}

#[test]
fn fixture_suite_catches_non_causal_text_attention() {
    assert_caught(&fixture::<Flawed<NO_CAUSAL>>(), "logits full");
}

#[test]
fn fixture_suite_catches_cross_frame_vision_attention() {
    assert_caught(&fixture::<Flawed<SEGMENTS_AS_NONE>>(), "video: media 0 embeds");
}

#[test]
fn fixture_suite_catches_missing_rotation() {
    assert_caught(&fixture::<Flawed<ROPE_NO_ROTATE>>(), "logits");
}

/// Load the fixture checkpoint with an edited config.
fn mutated(edit: impl FnOnce(&mut serde_json::Value)) -> Report {
    mutated_in("tiny-qwen3-vl", edit)
}

fn mutated_in(fixture: &str, edit: impl FnOnce(&mut serde_json::Value)) -> Report {
    let dir = fixture_dir(fixture);
    let mut cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    edit(&mut cfg);
    let store = SafetensorsStore::open(&dir).unwrap();
    let model =
        archon_models::load_source::<Reference>(&cfg.to_string(), &store, &LoadOptions { dtype: DType::F32 }).unwrap();
    check_model(&dir, model.as_ref(), FixtureTol::F32).unwrap()
}

#[test]
fn fixture_suite_catches_collapsed_mrope() {
    // M-RoPE collapsed to 1-D (every frequency on the temporal axis). Smaller
    // section edits such as [8, 4, 4] only move frequencies j >= 12, which at
    // theta = 5e6 rotate < 1e-5 rad per position: below f32 noise at fixture
    // lengths (measured logit change ~5e-6), so they are not a testable flaw.
    let report = mutated(|c| c["text_config"]["rope_parameters"]["mrope_section"] = serde_json::json!([16, 0, 0]));
    assert_caught(&report, "image: logits full");
}

#[test]
fn fixture_suite_catches_missing_deepstack() {
    let report = mutated(|c| c["vision_config"]["deepstack_visual_indexes"] = serde_json::json!([]));
    assert_caught(&report, "deepstack");
    assert_caught(&report, "image: logits full");
}

#[test]
fn fixture_suite_catches_wrong_rope_theta() {
    let report = mutated(|c| c["text_config"]["rope_parameters"]["rope_theta"] = serde_json::json!(10000.0));
    assert_caught(&report, "text: logits full");
}

// ---- Qwen2.5-Omni model flaws ----

/// `archon_models::flaws` are per thread: the suite runs on this one.
fn omni_fixture_with(flaw: ModelFlaw) -> Report {
    set_model_flaw(flaw);
    let report = model::check_fixture::<Reference>(fixture_dir("tiny-qwen2.5-omni"));
    set_model_flaw(ModelFlaw::None);
    report.expect("fixture run")
}

#[test]
fn omni_fixture_suite_catches_window_attention_everywhere() {
    let report =
        mutated_in("tiny-qwen2.5-omni", |c| c["vision_config"]["fullatt_block_indexes"] = serde_json::json!([]));
    assert_caught(&report, "image: media 0 embeds");
    assert!(!report.has_failure("audio: media 0 embeds"), "{report}");
}

#[test]
fn omni_fixture_suite_catches_unchunked_audio_attention() {
    let report = omni_fixture_with(ModelFlaw::OmniAudioFullAttention);
    assert_caught(&report, "audio: media 0 embeds");
    assert!(!report.has_failure("image: media 0 embeds"), "{report}");
}

#[test]
fn omni_fixture_suite_catches_sequential_tmrope() {
    let report = omni_fixture_with(ModelFlaw::OmniSequentialTmrope);
    assert_caught(&report, "video_audio: positions");
    assert!(!report.has_failure("image_audio: positions"), "{report}");
}

// ---- processor flaws: one component replaced per run ----

fn processor_suite(subject: &dyn processor::Subject) -> Report {
    processor::check(&fixture_dir("processor/qwen3-vl"), subject).expect("fixture run")
}

/// Images resized by `resize` (target size and all), then archon's normalize + patchify.
struct ImageResize(fn(&QwenVlProcessor, &RgbImage) -> Result<RgbImage>);

struct ImageResizeProcessor(QwenVlProcessor, fn(&QwenVlProcessor, &RgbImage) -> Result<RgbImage>);

impl MediaProcessor for ImageResizeProcessor {
    fn modalities(&self) -> &[Modality] {
        self.0.modalities()
    }

    fn process(&self, media: &Media) -> Result<ProcessedMedia> {
        let (p, Media::Image(img)) = (&self.0, media) else { return self.0.process(media) };
        let resized = (self.1)(p, img)?;
        let norm = p.backend.normalizer(p.image.mean, p.image.std, p.image.rescale_factor);
        let (data, grid) = patchify(&[&resized], p.image.patching, &norm)?;
        Ok(ProcessedMedia::new(MediaInput { meta: MediaMeta { modality: Modality::Image, grid }, data }, vec![]))
    }
}

impl processor::Subject for ImageResize {
    fn media(&self, p: QwenVlProcessor) -> Box<dyn MediaProcessor> {
        Box::new(ImageResizeProcessor(p, self.0))
    }
}

/// Bicubic with a fixed 4-tap support: downscaling aliases instead of
/// widening the filter (torchvision `antialias=False`).
fn resize_no_antialias(img: &RgbImage, oh: usize, ow: usize) -> Result<RgbImage> {
    fn cubic(x: f64) -> f64 {
        let (a, x) = (-0.75, x.abs());
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
        } else {
            0.0
        }
    }
    let taps = |n_in: usize, n_out: usize, i: usize| -> Vec<(usize, f64)> {
        let c = (i as f64 + 0.5) * n_in as f64 / n_out as f64 - 0.5;
        let base = c.floor() as i64;
        (base - 1..=base + 2).map(|j| (j.clamp(0, n_in as i64 - 1) as usize, cubic(c - j as f64))).collect()
    };
    let mut out = vec![0u8; oh * ow * 3];
    for y in 0..oh {
        let ty = taps(img.height, oh, y);
        for x in 0..ow {
            let tx = taps(img.width, ow, x);
            for ch in 0..3 {
                let mut acc = 0.0;
                for &(sy, wy) in &ty {
                    for &(sx, wx) in &tx {
                        acc += wy * wx * img.data[(sy * img.width + sx) * 3 + ch] as f64;
                    }
                }
                out[(y * ow + x) * 3 + ch] = acc.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage::new(ow, oh, out)
}

#[test]
fn processor_suite_catches_wrong_cubic_kernel() {
    // Pillow's a = -0.5 kernel on torchvision (a = -0.75) cases.
    let report = processor_suite(&ImageResize(|p, img| {
        let (h, w) = p.image_hw(img.height, img.width)?;
        resize_bicubic(img, h, w, Resampler::Pillow)
    }));
    assert_caught(&report, "image/a/torchvision");
}

#[test]
fn processor_suite_catches_missing_antialias() {
    let report = processor_suite(&ImageResize(|p, img| {
        let (h, w) = p.image_hw(img.height, img.width)?;
        resize_no_antialias(img, h, w)
    }));
    assert_caught(&report, "image/maxpix/torchvision");
}

#[test]
fn processor_suite_catches_half_up_rounding() {
    // smart_resize rounds with Python's round (ties to even): 336 / 32 = 10.5
    // -> 10. Nudging exact ties up by a pixel reproduces half-up rounding.
    let report = processor_suite(&ImageResize(|p, img| {
        let f = p.image.patching.factor();
        let nudge = |x: usize| if x % f == f / 2 { x + 1 } else { x };
        let (h, w) = p.image_hw(nudge(img.height), nudge(img.width))?;
        resize_bicubic(img, h, w, p.backend.resampler())
    }));
    assert_caught(&report, "image/half/torchvision");
}

/// Video timestamps taken from the first frame of each temporal patch
/// instead of the mean of its first and last.
struct FirstFrameTimes(QwenVlProcessor);

impl MediaProcessor for FirstFrameTimes {
    fn modalities(&self) -> &[Modality] {
        self.0.modalities()
    }

    fn process(&self, media: &Media) -> Result<ProcessedMedia> {
        let mut out = self.0.process(media)?;
        if let Media::Video(v) = media {
            let (indices, _) = self.0.resize_video(v)?;
            let t = self.0.video.as_ref().unwrap().pixels.patching.temporal_patch_size;
            out.times = indices.chunks(t).map(|g| g[0] as f64 / v.fps).collect();
        }
        Ok(out)
    }
}

struct TimestampFlaw;

impl processor::Subject for TimestampFlaw {
    fn media(&self, p: QwenVlProcessor) -> Box<dyn MediaProcessor> {
        Box::new(FirstFrameTimes(p))
    }
}

#[test]
fn processor_suite_catches_wrong_timestamps() {
    let report = processor_suite(&TimestampFlaw);
    assert_caught(&report, "video/v6");
    assert_caught(&report, "chat/video/expanded");
}

/// `tojson` as compact serde_json (`{"a":1}`) instead of Python `json.dumps`.
struct CompactTojson;

impl processor::Subject for CompactTojson {
    fn template(&self, dir: &std::path::Path) -> Result<ChatTemplate> {
        let mut env: Environment<'static> = archon_tokenizer::environment();
        env.add_filter("tojson", |v: JValue| JValue::from_safe_string(serde_json::to_string(&v).unwrap()));
        ChatTemplate::from_dir_in(env, dir)
    }
}

#[test]
fn processor_suite_catches_compact_tojson() {
    assert_caught(&processor_suite(&CompactTojson), "chat/tools/rendered");
}

/// Expands video pads inside the template's `<|vision_start|>...<|vision_end|>`
/// wrapper instead of replacing it (an extra start/end pair around all frames).
struct KeepsVideoWrapper(Expander);

impl PromptExpander for KeepsVideoWrapper {
    fn expand(&self, text: &str, media: &[ProcessedMedia]) -> Result<String> {
        let wrapper = format!("{VISION_START}{VIDEO_PAD}{VISION_END}");
        let hidden = text.replace(&wrapper, &format!("{VISION_START}\u{0}{VIDEO_PAD}\u{0}{VISION_END}"));
        Ok(self.0.expand(&hidden, media)?.replace('\u{0}', ""))
    }
}

struct WrapperFlaw;

impl processor::Subject for WrapperFlaw {
    fn expander(&self, p: &QwenVlProcessor) -> Box<dyn PromptExpander> {
        Box::new(KeepsVideoWrapper(Expander::new(p)))
    }
}

#[test]
fn processor_suite_catches_kept_video_wrapper() {
    let report = processor_suite(&WrapperFlaw);
    assert_caught(&report, "chat/video/expanded");
    assert!(!report.has_failure("chat/image/expanded"), "{report}");
}

/// Every deliberately broken backward rule fails the gradient suite.
#[test]
fn grad_suite_catches_backward_flaws() {
    use archon_conformance::grad;
    use archon_train::grad::{GradFlaw, set_flaw};
    for (flaw, op) in [
        (GradFlaw::RmsNoMean, "rms_norm"),
        (GradFlaw::RopeForwardRotation, "rope"),
        (GradFlaw::SdpaNoRowsum, "sdpa"),
        (GradFlaw::MatmulNoTranspose, "matmul square"),
    ] {
        set_flaw(flaw);
        let report = grad::check_ops::<archon_reference::Reference>();
        set_flaw(GradFlaw::None);
        assert!(report.has_failure(op), "{flaw:?} not caught by {op} cases:\n{}", report.details());
    }
}

/// A buffer without the staleness filter and a truncation policy that keeps
/// truncated rewards both fail the rl contracts.
#[test]
fn rl_contracts_catch_flaws() {
    use archon_conformance::rl;
    use archon_rl::flaws::{RlFlaw, set_flaw};
    rl::check_contracts().assert_ok();
    for (flaw, case) in
        [(RlFlaw::NoStaleFilter, "buffer: η=0"), (RlFlaw::KeepTruncatedReward, "truncation: Length under ZeroReward")]
    {
        set_flaw(flaw);
        let report = rl::check_contracts();
        set_flaw(RlFlaw::None);
        assert!(report.has_failure(case), "{flaw:?} not caught by {case}:\n{}", report.details());
    }
}

/// Whisper log-mel without the dynamic-range clamp `max(x, max - 8)`.
struct UnclampedLogMel(WhisperFeatureExtractor);

impl MediaProcessor for UnclampedLogMel {
    fn modalities(&self) -> &[Modality] {
        &[Modality::Audio]
    }

    fn process(&self, media: &Media) -> Result<ProcessedMedia> {
        let Media::Audio(audio) = media else { return self.0.process(media) };
        let mel = self.0.log_mel(&audio.samples)?;
        let data = mel.data.iter().map(|&x| ((x + 4.0) / 4.0) as f32).collect();
        let data = HostTensor::new(vec![self.0.feature_size, mel.frames], data)?;
        let meta = MediaMeta { modality: Modality::Audio, grid: [mel.frames, 1, 1] };
        Ok(ProcessedMedia::new(MediaInput { meta, data }, vec![]))
    }
}

struct LogMelFlaw;

impl processor::Subject for LogMelFlaw {
    fn audio(&self, fe: WhisperFeatureExtractor) -> Box<dyn MediaProcessor> {
        Box::new(UnclampedLogMel(fe))
    }
}

#[test]
fn processor_suite_catches_unclamped_log_mel() {
    let report = processor::check(&fixture_dir("processor/qwen2.5-omni"), &LogMelFlaw).expect("fixture run");
    assert_caught(&report, "audio/long");
    assert!(!report.has_failure("audio/short"), "{report}");
}
