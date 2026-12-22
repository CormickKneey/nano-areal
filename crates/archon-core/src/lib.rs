//! archon-core: the contracts every other crate is written against.
//!
//! * [`Backend`] — the operator contract a compute backend implements. Only
//!   primitives are required; fused operators (`linear`, `rms_norm`,
//!   `layer_norm`, `rope`, `sdpa`, `softmax`, and the quantized-weight ops
//!   `dequantize` / `quantized_matmul` / `quantized_gather`) have reference
//!   compositions as default methods that a backend may override with fast
//!   kernels.
//! * [`Tensor`] — an ergonomic, backend-generic handle used by model code.
//! * [`WeightSource`] — named tensors from disk (safetensors) or memory.
//! * [`Model`] / [`KvCache`] — what the engine needs from a model family:
//!   media encoding, host-side sequence layout, and a packed multi-sequence
//!   forward over KV caches.
//! * [`Media`] / [`MediaProcessor`] — raw request media and the family's
//!   preprocessing into [`MediaInput`]s.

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

pub use backend::{AttnMask, Backend, BinaryOp, ReduceOp, UnaryOp};
pub use dtype::DType;
pub use error::{Error, Result};
pub use host::{HostData, HostTensor};
pub use media::{Media, MediaProcessor, ProcessedMedia, RgbImage, Video};
pub use model::{
    KvCache, LogitsRows, MediaEmbedding, MediaInput, MediaMeta, MediaSpan, Modality, Model, ModelSpec, SeqChunk,
    SequenceLayout, SpecialTokens,
};
pub use quant::{QuantMode, QuantSpec};
pub use tensor::Tensor;
pub use weights::{Canonical, MemoryWeights, PrefixNaming, SafetensorsStore, TensorView, WeightNaming, WeightSource};
