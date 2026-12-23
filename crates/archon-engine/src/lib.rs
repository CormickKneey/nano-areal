//! archon-engine: continuous-batching multimodal inference over any
//! [`archon_core::Model`] on any [`archon_core::Backend`].
//!
//! * [`Engine`] — synchronous core: `add_request` / `step` / `abort`.
//!   Scheduling (decodes first, chunked prefill that may split media spans,
//!   recompute preemption), paged KV with block-level prefix caching keyed by
//!   token ids *and* media content, an encoder output cache, and a
//!   counter-based sampler whose draws depend only on `(seed, output index)`.
//! * [`EngineHandle`] — the engine on its own thread; `submit` returns a
//!   [`RequestStream`] of [`Event`]s (in-process API for agents and the
//!   server).
//!
//! The engine only uses the `archon-core` contracts: a new model family or
//! backend is served without engine changes once it passes the conformance
//! suites (including `archon-conformance`'s engine suite).

mod config;
mod encode_cache;
mod engine;
mod handle;
pub mod hash;
mod request;
pub mod sampling;

pub use config::{EngineConfig, Flaw};
pub use engine::{Engine, EngineInfo, EngineStats, StepTimes};
pub use handle::{Completion, EngineHandle, JobResult, RequestStream};
pub use hash::MediaHash;
pub use request::{Event, FinishReason, MediaItem, Output, Request, RequestId, TokenOutput, Usage, Weights};
pub use sampling::{LogprobMode, Sampled, SamplingParams};
