//! `archon-conformance`: the contracts a backend or model family must meet.
//!
//! * [`backend::check_all`] — every `Backend` operator, on seeded random
//!   inputs across dtypes, against `archon-reference`.
//! * [`model::check_fixture`] — a model family on a backend against HF golden
//!   fixtures (layout, media encoders, full forward, incremental decode,
//!   chunked prefill and packed multi-sequence batches).
//! * [`kv::check_all`] — the paged KV store against the dense one on random
//!   step schedules (and batch invariance, block accounting, capacity).
//! * [`engine::check_fixture`] — the serving engine on a fixture's prompts:
//!   concurrent batches, chunked prefill, preemption, prefix and encoder
//!   caches, aborts and seeded sampling must not change a request's output,
//!   and every KV block comes back.
//! * [`processor::check_fixture`] — a family's request processor (media
//!   preprocessing, chat template, placeholder expansion, token ids) against
//!   the HF processor, exactly.
//! * [`grad::check_ops`] / [`grad::check_model`] — the training backend
//!   `Grad<B>`: every operator's backward rule, and a model's LoRA gradients,
//!   against finite differences of the reference forward.
//! * [`train::check_fixture`] — the trainer against the engine: on-policy
//!   logprobs equal the engine's sampling logprobs (bit for bit on an exact
//!   backend), partial rollouts across an adapter swap, learning, saving.
//! * [`rl::check_fixture`] — the RL runtime end to end: the off-policy
//!   filter and truncation contracts, the on-policy theorem through the
//!   rollout → buffer → idle-job training loop, seeded reproducibility,
//!   bounded staleness with async rollouts, learning, replayable logs.
//! * [`Composed`] — runs a backend with only its primitives, so the default
//!   fused-op compositions are checked too.
//!
//! A new backend crate adds one test:
//! `archon_conformance::backend::check_all::<MyBackend>().assert_ok()`.

pub mod backend;
pub mod engine;
pub mod grad;
pub mod kv;
pub mod model;
pub mod processor;
mod report;
pub mod rl;
mod rng;
pub mod train;
mod wrap;

pub use archon_core;
pub use report::{Check, Report, Tol};
pub use rng::Rng;
pub use wrap::Composed;

/// `fixtures/<name>` in this repository (golden fixtures are checked in).
pub fn fixture_dir(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures").join(name)
}
