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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
    pub modalities: Vec<Modality>,
    pub special: SpecialTokens,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MediaMeta {
    pub modality: Modality,
    pub grid: [usize; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub struct MediaInput {
    pub meta: MediaMeta,
    pub data: HostTensor,
}

#[derive(Clone, Debug)]
pub struct MediaEmbedding<B: Backend> {
    pub embeds: Tensor<B>,
    pub extra: Vec<Tensor<B>>,
}

impl<B: Backend> MediaEmbedding<B> {
    pub fn n_tokens(&self) -> usize {
        self.embeds.shape()[0]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaSpan {
    pub start: usize,
    pub len: usize,
    pub media: usize,
    pub offset: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequenceLayout {
    pub positions: Vec<[i32; 3]>,
    pub spans: Vec<MediaSpan>,
    pub next_position: i32,
}

impl SequenceLayout {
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

    pub fn push_text(&mut self, n: usize) {
        let p = self.next_position;
        self.positions.extend((0..n as i32).map(|i| [p + i; 3]));
        self.next_position = p + n as i32;
    }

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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LogitsRows {
    All,
    Last,
    None,
}

#[derive(Clone, Debug)]
pub struct SeqChunk<'a, B: Backend> {
    pub tokens: &'a [u32],
    pub layout: &'a SequenceLayout,
    pub media: &'a [&'a MediaEmbedding<B>],
    pub logits: LogitsRows,
}

pub trait Model<B: Backend>: Send + Sync {
    fn spec(&self) -> &ModelSpec;

    fn media_tokens(&self, meta: &MediaMeta) -> Result<usize>;

    fn layout(&self, tokens: &[u32], media: &[MediaMeta]) -> Result<SequenceLayout>;

    fn encode_media(&self, inputs: &[&MediaInput]) -> Result<Vec<MediaEmbedding<B>>>;

    fn forward(&self, chunks: &[SeqChunk<'_, B>], attn: &mut dyn AttentionStore<B>) -> Result<Vec<Option<Tensor<B>>>>;

    fn adapter_sites(&self) -> Vec<crate::adapter::AdapterSite> {
        Vec::new()
    }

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

    fn layered(&self) -> Option<&dyn Layered<B>> {
        None
    }
}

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
