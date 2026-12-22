//! Qwen3-VL (dense): `model_type = "qwen3_vl"`.

pub mod config;
pub mod positions;
pub mod processor;
mod text;
mod vision;

use std::path::Path;

use archon_core::{
    Adapter, AdapterSite, AttentionStore, Backend, Embedded, Error, Layered, MediaEmbedding, MediaInput, MediaMeta,
    Modality, Model, ModelSpec, PrefixNaming, Result, SeqChunk, SequenceLayout, SpecialTokens, Tensor, WeightSource,
    check_adapter,
};
use archon_nn::Weights;

use crate::{Family, LoadOptions, Processor, ProcessorOptions};
pub use config::Config;
use text::TextTower;
pub use text::{SITE_MODULES, SITES_PER_LAYER};
use vision::VisionTower;

/// Registry entry: [`Qwen3Vl`] + [`processor::load`].
pub struct Qwen3VlFamily;

impl Family for Qwen3VlFamily {
    const NAME: &'static str = "qwen3_vl";
    const MODEL_TYPES: &'static [&'static str] = &["qwen3_vl"];

    fn load_model<B: Backend>(
        config: &str,
        weights: &dyn WeightSource,
        opts: &LoadOptions,
    ) -> Result<Box<dyn Model<B>>> {
        Ok(Box::new(Qwen3Vl::<B>::load(config, weights, opts)?))
    }

    fn processor(dir: &Path, opts: &ProcessorOptions) -> Result<Processor> {
        processor::load(dir, opts)
    }
}

pub struct Qwen3Vl<B: Backend> {
    cfg: Config,
    spec: ModelSpec,
    vision: VisionTower<B>,
    text: TextTower<B>,
}

impl<B: Backend> Qwen3Vl<B> {
    pub fn load(config_json: &str, weights: &dyn WeightSource, opts: &LoadOptions) -> Result<Self> {
        let cfg = Config::parse(config_json)?;
        let naming = naming(&cfg, weights);
        let root = Weights::<B>::new(weights, opts.dtype).with_naming(&naming);
        let vision = VisionTower::load(&root.pp("model.visual"), &cfg)?;
        let text = TextTower::load(&root.pp("model.language_model"), &root, &cfg)?;
        let t = &cfg.text;
        let spec = ModelSpec {
            model_type: "qwen3_vl".into(),
            vocab_size: t.vocab_size,
            hidden_size: t.hidden_size,
            num_layers: t.num_hidden_layers,
            num_kv_heads: t.num_key_value_heads,
            head_dim: cfg.head_dim,
            dtype: opts.dtype,
            modalities: vec![Modality::Text, Modality::Image, Modality::Video],
            special: SpecialTokens {
                bos: t.bos_token_id,
                eos: cfg.eos(),
                pad: t.pad_token_id,
                image: Some(cfg.image_token_id),
                video: Some(cfg.video_token_id),
                vision_start: Some(cfg.vision_start_token_id),
                vision_end: Some(cfg.vision_end_token_id),
                ..Default::default()
            },
        };
        Ok(Self { cfg, spec, vision, text })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }
}

/// Checkpoint dialects. Canonical = HF (`model.language_model.*`,
/// `model.visual.*`, `lm_head.*`). mlx-vlm conversions (mlx-community) store
/// `language_model.model.*` / `vision_tower.*` / `language_model.lm_head.*`
/// and a channels-last patch conv `(o, T, P, P, C)`.
fn naming(cfg: &Config, weights: &dyn WeightSource) -> PrefixNaming {
    if !weights.contains("language_model.model.embed_tokens.weight") {
        return PrefixNaming::new();
    }
    let naming = PrefixNaming::new()
        .rename("model.language_model.", "language_model.model.")
        .rename("model.visual.", "vision_tower.")
        .rename("lm_head.", "language_model.lm_head.");
    let c = cfg.vision.in_channels;
    let channels_last = weights
        .view("vision_tower.patch_embed.proj.weight")
        .is_ok_and(|v| v.shape.len() == 5 && v.shape[4] == c && v.shape[1] != c);
    if channels_last { naming.permuted("model.visual.patch_embed.proj.weight", &[0, 4, 1, 2, 3]) } else { naming }
}

impl<B: Backend> Model<B> for Qwen3Vl<B> {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn media_tokens(&self, meta: &MediaMeta) -> Result<usize> {
        let [t, h, w] = meta.grid;
        let m = self.cfg.vision.spatial_merge_size;
        match meta.modality {
            Modality::Image | Modality::Video if h % m == 0 && w % m == 0 => Ok(t * self.cfg.tokens_per_frame(h, w)),
            Modality::Image | Modality::Video => {
                Err(Error::invalid(format!("grid {:?} not divisible by {m}", meta.grid)))
            }
            other => Err(Error::unsupported(format!("qwen3_vl has no {other:?} encoder"))),
        }
    }

    fn layout(&self, tokens: &[u32], media: &[MediaMeta]) -> Result<SequenceLayout> {
        positions::layout(&self.cfg, tokens, media)
    }

    fn encode_media(&self, inputs: &[&MediaInput]) -> Result<Vec<MediaEmbedding<B>>> {
        self.vision.forward(inputs)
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
        self.text.forward(chunks, attn, self.cfg.vision.deepstack_visual_indexes.len(), adapter)
    }

    fn layered(&self) -> Option<&dyn Layered<B>> {
        Some(self)
    }
}

impl<B: Backend> Layered<B> for Qwen3Vl<B> {
    fn num_layers(&self) -> usize {
        self.text.num_layers()
    }

    fn embed(&self, chunks: &[SeqChunk<'_, B>]) -> Result<Embedded<B>> {
        self.text.embed(chunks, self.cfg.vision.deepstack_visual_indexes.len())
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
