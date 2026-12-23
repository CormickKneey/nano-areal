//! Qwen2.5-Omni thinker (`model_type = "qwen2_5_omni"` or
//! `"qwen2_5_omni_thinker"`): text + image + video + audio in, text out.
//! The talker and token2wav (speech output) are not loaded.
//!
//! * vision ([`vision`]): Qwen2.5-VL encoder, window attention with
//!   full-attention blocks at `fullatt_block_indexes`;
//! * audio ([`audio`]): Whisper-style encoder attending within
//!   `2 * n_window`-frame chunks, then 2x average pooling;
//! * language ([`text`]): Qwen2 decoder with contiguous-section M-RoPE;
//! * positions ([`positions`]): TMRoPE (`get_rope_index`), video and audio
//!   placed on a shared 25-per-second temporal axis and, for a video with its
//!   soundtrack, interleaved in 2-second chunks.

mod audio;
pub mod config;
pub mod positions;
pub mod processor;
mod text;
mod vision;

use std::path::Path;

use archon_core::{
    Adapter, AdapterSite, AttentionStore, Backend, Embedded, Error, Layered, MediaEmbedding, MediaInput, MediaMeta,
    Modality, Model, ModelSpec, Result, SeqChunk, SequenceLayout, SpecialTokens, Tensor, WeightSource, check_adapter,
};
use archon_nn::Weights;

use crate::{Family, LoadOptions, Processor, ProcessorOptions};
use audio::AudioTower;
pub use config::{Config, audio_tokens};
use text::TextTower;
pub use text::{SITE_MODULES, SITES_PER_LAYER};
use vision::VisionTower;

/// Registry entry: [`Qwen25Omni`] + [`processor::load`].
pub struct Qwen25OmniFamily;

impl Family for Qwen25OmniFamily {
    const NAME: &'static str = "qwen2_5_omni";
    const MODEL_TYPES: &'static [&'static str] = &["qwen2_5_omni", "qwen2_5_omni_thinker"];

    fn load_model<B: Backend>(
        config: &str,
        weights: &dyn WeightSource,
        opts: &LoadOptions,
    ) -> Result<Box<dyn Model<B>>> {
        Ok(Box::new(Qwen25Omni::<B>::load(config, weights, opts)?))
    }

    fn processor(dir: &Path, opts: &ProcessorOptions) -> Result<Processor> {
        processor::load(dir, opts)
    }
}

pub struct Qwen25Omni<B: Backend> {
    cfg: Config,
    spec: ModelSpec,
    vision: VisionTower<B>,
    audio: AudioTower<B>,
    text: TextTower<B>,
}

impl<B: Backend> Qwen25Omni<B> {
    /// Weights by HF name: `thinker.{model,visual,audio_tower,lm_head}.*` in
    /// a full Omni checkpoint (talker/token2wav tensors are never read),
    /// without the `thinker.` prefix in a thinker-only one.
    pub fn load(config_json: &str, weights: &dyn WeightSource, opts: &LoadOptions) -> Result<Self> {
        let cfg = Config::parse(config_json)?;
        let root = Weights::<B>::new(weights, opts.dtype);
        let (thinker, prefix) = if cfg.nested { (root.pp("thinker"), "thinker.model.") } else { (root, "model.") };
        let vision = VisionTower::load(&thinker.pp("visual"), &cfg)?;
        let audio = AudioTower::load(&thinker.pp("audio_tower"), &cfg)?;
        let text = TextTower::load(&thinker.pp("model"), &thinker, &cfg, prefix)?;
        let t = &cfg.text;
        let spec = ModelSpec {
            model_type: "qwen2_5_omni".into(),
            vocab_size: t.vocab_size,
            hidden_size: t.hidden_size,
            num_layers: t.num_hidden_layers,
            num_kv_heads: t.num_key_value_heads,
            head_dim: cfg.head_dim,
            dtype: opts.dtype,
            modalities: vec![Modality::Text, Modality::Image, Modality::Video, Modality::Audio],
            special: SpecialTokens {
                bos: cfg.bos_token_id,
                eos: cfg.eos_token_id.clone(),
                pad: cfg.pad_token_id,
                image: Some(cfg.image_token_id),
                video: Some(cfg.video_token_id),
                audio: Some(cfg.audio_token_id),
                vision_start: Some(cfg.vision_start_token_id),
                vision_end: Some(cfg.vision_end_token_id),
                audio_start: Some(cfg.audio_start_token_id),
                audio_end: Some(cfg.audio_end_token_id),
            },
        };
        Ok(Self { cfg, spec, vision, audio, text })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }
}

impl<B: Backend> Model<B> for Qwen25Omni<B> {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn media_tokens(&self, meta: &MediaMeta) -> Result<usize> {
        let [t, h, w] = meta.grid;
        let m = self.cfg.vision.spatial_merge_size;
        match meta.modality {
            Modality::Image | Modality::Video if h % m == 0 && w % m == 0 => Ok(self.cfg.vision_tokens(meta.grid)),
            Modality::Image | Modality::Video => {
                Err(Error::invalid(format!("grid {:?} not divisible by {m}", meta.grid)))
            }
            Modality::Audio if h == 1 && w == 1 && audio_tokens(t) > 0 => Ok(audio_tokens(t)),
            Modality::Audio => Err(Error::invalid(format!("audio grid {:?} must be [frames >= 3, 1, 1]", meta.grid))),
            Modality::Text => Err(Error::invalid("text is not a media item")),
        }
    }

    fn layout(&self, tokens: &[u32], media: &[MediaMeta]) -> Result<SequenceLayout> {
        positions::layout(&self.cfg, tokens, media)
    }

    /// Vision items through the vision tower and audio items through the
    /// audio tower (each batched), returned in input order.
    fn encode_media(&self, inputs: &[&MediaInput]) -> Result<Vec<MediaEmbedding<B>>> {
        let (audio, vision): (Vec<_>, Vec<_>) =
            inputs.iter().enumerate().partition(|(_, m)| m.meta.modality == Modality::Audio);
        let run = |items: &[(usize, &&MediaInput)], audio: bool| -> Result<Vec<(usize, MediaEmbedding<B>)>> {
            if items.is_empty() {
                return Ok(vec![]);
            }
            let batch: Vec<&MediaInput> = items.iter().map(|(_, m)| **m).collect();
            let out = if audio { self.audio.forward(&batch)? } else { self.vision.forward(&batch)? };
            Ok(items.iter().map(|(i, _)| *i).zip(out).collect())
        };
        let mut all = run(&vision, false)?;
        all.extend(run(&audio, true)?);
        all.sort_by_key(|(i, _)| *i);
        Ok(all.into_iter().map(|(_, e)| e).collect())
    }

    fn forward(&self, chunks: &[SeqChunk<'_, B>], attn: &mut dyn AttentionStore<B>) -> Result<Vec<Option<Tensor<B>>>> {
        self.forward_with(chunks, attn, None)
    }

    fn adapter_sites(&self) -> Vec<AdapterSite> {
        self.text.sites().to_vec()
    }

    fn forward_with(
        &self,
        chunks: &[SeqChunk<'_, B>],
        attn: &mut dyn AttentionStore<B>,
        adapter: Option<&dyn Adapter<B>>,
    ) -> Result<Vec<Option<Tensor<B>>>> {
        self.text.forward(chunks, attn, adapter)
    }

    fn layered(&self) -> Option<&dyn Layered<B>> {
        Some(self)
    }
}

impl<B: Backend> Layered<B> for Qwen25Omni<B> {
    fn num_layers(&self) -> usize {
        self.text.num_layers()
    }

    fn embed(&self, chunks: &[SeqChunk<'_, B>]) -> Result<Embedded<B>> {
        self.text.embed(chunks)
    }

    fn layer(
        &self,
        i: usize,
        carry: &[Tensor<B>],
        consts: &[Tensor<B>],
        attn: &mut dyn AttentionStore<B>,
        adapter: Option<&dyn Adapter<B>>,
    ) -> Result<Vec<Tensor<B>>> {
        check_adapter(adapter, self.text.sites().len())?;
        self.text.layer(i, carry, consts, attn, adapter)
    }

    fn head(&self, carry: &[Tensor<B>], rows: &[usize]) -> Result<Tensor<B>> {
        self.text.head(carry, rows)
    }
}
