//! archon-core: the contracts every other crate is written against.
//!
//! * [`Backend`] — the operator contract a compute backend implements. Only
//!   primitives are required; fused operators (`linear`, `rms_norm`,
//!   `layer_norm`, `rope`, `sdpa`, `softmax`, the quantized-weight ops
//!   `dequantize` / `quantized_matmul` / `quantized_gather`, and the paged-KV
//!   ops `scatter_rows` / `paged_attention`) have reference compositions as
//!   default methods that a backend may override with fast kernels.
//! * [`Tensor`] — an ergonomic, backend-generic handle used by model code.
//! * [`WeightSource`] — named tensors from disk (safetensors) or memory.
//! * [`Model`] — what the engine needs from a model family: media encoding,
//!   host-side sequence layout, and a packed multi-sequence forward whose
//!   attention goes through an [`AttentionStore`].
//! * [`AttentionStore`] / [`KvStore`] — where keys and values live (dense,
//!   paged, training batch) is the store's business, not the model's.
//! * [`Media`] / [`MediaProcessor`] — raw request media and the family's
//!   preprocessing into [`MediaInput`]s.
//! * [`Adapter`] / [`Layered`] — the training seams: additive updates of a
//!   model's linear layers (LoRA) and the decoder split at layer boundaries.

pub mod adapter;
pub mod attention;
pub mod backend;
pub mod dtype;
pub mod error;
pub mod host;
pub mod media;
pub mod model;
pub mod quant;
pub mod shape;
pub mod tensor;
pub mod weights;

pub use adapter::{Adapter, AdapterSite, Embedded, Layered, RowMasked, check_adapter};
pub use attention::{AttentionStore, KvStore, PagedMeta, PagedSeq, SeqId};
pub use backend::{AttnMask, Backend, BinaryOp, ReduceOp, UnaryOp};
pub use dtype::DType;
pub use error::{Error, Result};
pub use host::{HostData, HostTensor};
pub use media::{Audio, Media, MediaProcessor, ProcessedMedia, RgbImage, Video};
pub use model::{
    LogitsRows, MediaEmbedding, MediaInput, MediaMeta, MediaSpan, Modality, Model, ModelSpec, SeqChunk, SequenceLayout,
    SpecialTokens, forward_step,
};
pub use quant::{QuantMode, QuantSpec};
pub use tensor::Tensor;
pub use weights::{Canonical, MemoryWeights, PrefixNaming, SafetensorsStore, TensorView, WeightNaming, WeightSource};
