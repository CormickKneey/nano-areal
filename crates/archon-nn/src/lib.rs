//! `archon-nn`: building blocks every model family composes. All layers are
//! generic over [`Backend`], so a family is written once and runs on every
//! backend that passes the conformance suite.

mod kv;
mod layers;
mod weights;

pub use kv::{BlockAllocator, BlockHash, DenseStore, PagedConfig, PagedStore, PrefixHit};
pub use layers::{
    Activation, Embedding, FusedLinear, LayerNorm, Linear, LinearWeight, QuantizedMatrix, RmsNorm, rope_tables,
};
pub use weights::Weights;

pub use archon_core::{Backend, Tensor};
