//! The model-family contract consumed by the engine and trainer.
//!
//! A request flows through three stages, each a method on [`Model`]:
//! 1. [`Model::layout`] (host only): placeholder spans + 3-axis positions for
//!    the prompt (M-RoPE/TMRoPE; plain RoPE models repeat one axis).
//! 2. [`Model::encode_media`]: modality encoders -> embeddings that replace
//!    placeholder tokens (cacheable by content hash).
//! 3. [`Model::forward`]: packed multi-sequence decoder step whose attention
//!    goes through an [`AttentionStore`] (dense, paged or training KV)
//!    (prefill chunks and decode tokens mix freely in one call).
//!
//! Training opts in with [`Model::adapter_sites`] + [`Model::forward_with`]
//! (forward under an [`Adapter`]) and [`Model::layered`] (the same forward
//! split at layer boundaries, see [`crate::adapter`]).

use serde::{Deserialize, Serialize};

use crate::adapter::{Adapter, Layered};
use crate::attention::{AttentionStore, KvStore, SeqId};
use crate::backend::Backend;
use crate::host::HostTensor;
use crate::tensor::Tensor;
use crate::{DType, Error, Result};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    Text,
    Image,
    Video,
    Audio,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecialTokens {
    pub bos: Option<u32>,
    pub eos: Vec<u32>,
    pub pad: Option<u32>,
    pub image: Option<u32>,
    pub video: Option<u32>,
    pub audio: Option<u32>,
    pub vision_start: Option<u32>,
    pub vision_end: Option<u32>,
    pub audio_start: Option<u32>,
    pub audio_end: Option<u32>,
}

impl SpecialTokens {
    pub fn placeholder(&self, m: Modality) -> Option<u32> {
        match m {
            Modality::Image => self.image,
            Modality::Video => self.video,
            Modality::Audio => self.audio,
            Modality::Text => None,
        }
    }
}

/// Static facts the engine needs to size caches, batches and prompts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    /// HF `model_type`, e.g. `qwen3_vl`.
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Activation dtype, which is also the dtype of attention keys/values.
    pub dtype: DType,
    pub modalities: Vec<Modality>,
    pub special: SpecialTokens,
}

/// Geometry of one media item, known before encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MediaMeta {
    pub modality: Modality,
    /// Vision: patch grid `(t, h, w)` before spatial merge.
    /// Audio: `(frames, 1, 1)` after the feature extractor.
    pub grid: [usize; 3],
}

/// Pre-processed media (output of `archon-media`).
#[derive(Clone, Debug, PartialEq)]
pub struct MediaInput {
    pub meta: MediaMeta,
    /// Vision: flattened patches `(t*h*w, C*Tp*P*P)`; audio: log-mel `(mel, frames)`.
    pub data: HostTensor,
}

/// Encoder output for one media item.
#[derive(Clone, Debug)]
pub struct MediaEmbedding<B: Backend> {
    /// `(n_tokens, hidden)` rows that replace the placeholder tokens.
    pub embeds: Tensor<B>,
    /// Extra per-token features injected inside the decoder
    /// (e.g. Qwen3-VL DeepStack: one `(n_tokens, hidden)` tensor per tapped layer).
    pub extra: Vec<Tensor<B>>,
}

impl<B: Backend> MediaEmbedding<B> {
    pub fn n_tokens(&self) -> usize {
        self.embeds.shape()[0]
    }
}

/// A run of placeholder tokens that takes rows `offset..offset+len` of media item `media`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaSpan {
    /// First token index (relative to the layout).
    pub start: usize,
    pub len: usize,
    /// Index into the request's media list.
    pub media: usize,
    /// First embedding row used by this span.
    pub offset: usize,
}

/// Host-side token layout of one sequence (or a chunk of it).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequenceLayout {
    /// `[t, h, w]` rotary positions per token.
    pub positions: Vec<[i32; 3]>,
    /// Placeholder spans in token order.
    pub spans: Vec<MediaSpan>,
    /// Position of the token following this layout (all three axes).
    pub next_position: i32,
}

impl SequenceLayout {
    /// `n` text tokens starting at position `start` on every axis.
    pub fn text(start: i32, n: usize) -> Self {
        let positions = (0..n as i32).map(|i| [start + i; 3]).collect();
        Self { positions, spans: Vec::new(), next_position: start + n as i32 }
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Append `n` text tokens at `next_position` (generated tokens).
    pub fn push_text(&mut self, n: usize) {
        let p = self.next_position;
        self.positions.extend((0..n as i32).map(|i| [p + i; 3]));
        self.next_position = p + n as i32;
    }

    /// Tokens `start..end` (chunked prefill). Spans are clipped and re-based;
    /// `next_position` is kept so a later decode continues correctly.
    pub fn slice(&self, start: usize, end: usize) -> Result<Self> {
        if start > end || end > self.len() {
            return Err(Error::invalid(format!("layout slice {start}..{end} of {}", self.len())));
        }
        let spans = self
            .spans
            .iter()
            .filter_map(|s| {
                let (a, b) = (s.start.max(start), (s.start + s.len).min(end));
                (a < b).then(|| MediaSpan {
                    start: a - start,
                    len: b - a,
                    media: s.media,
                    offset: s.offset + (a - s.start),
                })
            })
            .collect();
        Ok(Self { positions: self.positions[start..end].to_vec(), spans, next_position: self.next_position })
    }
}

/// Which logits rows a chunk wants back.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LogitsRows {
    /// Every token (training / scoring).
    All,
    /// The last token only (sampling).
    Last,
    /// None (intermediate prefill chunk).
    None,
}

/// One sequence's contribution to a packed forward step.
#[derive(Clone, Debug)]
pub struct SeqChunk<'a, B: Backend> {
    pub tokens: &'a [u32],
    pub layout: &'a SequenceLayout,
    /// Embeddings indexed by `MediaSpan::media`.
    pub media: &'a [&'a MediaEmbedding<B>],
    pub logits: LogitsRows,
}

/// A model family instance, generic over the compute backend.
pub trait Model<B: Backend>: Send + Sync {
    fn spec(&self) -> &ModelSpec;

    /// Number of placeholder tokens a media item expands to in the prompt.
    fn media_tokens(&self, meta: &MediaMeta) -> Result<usize>;

    /// Positions and placeholder spans of a full prompt. `media` lists the
    /// items in order of appearance; placeholder runs must match `media_tokens`.
    fn layout(&self, tokens: &[u32], media: &[MediaMeta]) -> Result<SequenceLayout>;

    /// Encode media items (may batch them into one encoder call).
    fn encode_media(&self, inputs: &[&MediaInput]) -> Result<Vec<MediaEmbedding<B>>>;

    /// One packed step. `chunks[i]` is sequence `i` of `attn`'s step
    /// (requires: `chunks[i].tokens.len() == attn.query_lens()[i]`); every
    /// layer's attention goes through [`AttentionStore::attend`], so the
    /// store decides where keys and values live and when they are committed.
    /// Returns `(rows, vocab)` f32 logits per chunk as requested by
    /// `SeqChunk::logits`.
    fn forward(&self, chunks: &[SeqChunk<'_, B>], attn: &mut dyn AttentionStore<B>) -> Result<Vec<Option<Tensor<B>>>>;

    /// Linear layers an [`Adapter`] may update (empty: not adaptable).
    fn adapter_sites(&self) -> Vec<crate::adapter::AdapterSite> {
        Vec::new()
    }

    /// [`Model::forward`] with every adapted linear computing
    /// `base(x) + adapter.delta(site, x)`. `None` is exactly `forward`.
    /// requires: `adapter` built for [`Model::adapter_sites`].
    fn forward_with(
        &self,
        chunks: &[SeqChunk<'_, B>],
        attn: &mut dyn AttentionStore<B>,
        adapter: Option<&dyn Adapter<B>>,
    ) -> Result<Vec<Option<Tensor<B>>>> {
        match adapter {
            None => self.forward(chunks, attn),
            Some(_) => Err(Error::unsupported(format!("{} does not support adapters", self.spec().model_type))),
        }
    }

    /// The decoder split at layer boundaries, for checkpointed training.
    fn layered(&self) -> Option<&dyn Layered<B>> {
        None
    }
}

/// One serving step: `chunks[i]` extends `seqs[i]` in `store`, under
/// `adapter` if any. Opens the step, runs the forward and commits it, or
/// aborts it on any error so the store is unchanged.
pub fn forward_step<B: Backend>(
    model: &dyn Model<B>,
    store: &mut dyn KvStore<B>,
    seqs: &[SeqId],
    chunks: &[SeqChunk<'_, B>],
    adapter: Option<&dyn Adapter<B>>,
) -> Result<Vec<Option<Tensor<B>>>> {
    if seqs.len() != chunks.len() {
        return Err(Error::invalid(format!("{} sequences but {} chunks", seqs.len(), chunks.len())));
    }
    let batch: Vec<(SeqId, usize)> = seqs.iter().zip(chunks).map(|(&s, c)| (s, c.tokens.len())).collect();
    store.begin(&batch)?;
    match model.forward_with(chunks, store, adapter).and_then(|out| store.commit().map(|()| out)) {
        Ok(out) => Ok(out),
        Err(e) => {
            store.abort();
            Err(e)
        }
    }
}
