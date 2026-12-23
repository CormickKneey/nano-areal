//! `archon-bench`: measurement harness shared by the M0 baselines and every
//! later archon milestone, so numbers are comparable across engines.
//!
//! * [`serve`] — closed-loop load against any OpenAI-compatible streaming
//!   server: image TTFT, per-request decode rate, aggregate output
//!   throughput at each concurrency level.
//! * [`corpus`] — deterministic, per-request-distinct synthetic images
//!   (sha256-recorded).
//! * [`mem`] — physical footprint of the server's process tree, sampled.

pub mod client;
pub mod corpus;
pub mod mem;
pub mod serve;

pub use serve::{Level, ServeConfig, ServeReport, markdown, run_serve};
