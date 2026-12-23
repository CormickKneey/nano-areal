//! `archon-rl`: the RL runtime on one engine.
//!
//! * [`trajectory`] — [`Trajectory`]: tokens, their behavior logprobs and the
//!   policy version that sampled each, media by reference; the truncation
//!   policy; conversion to a training [`Sample`](archon_train::Sample).
//! * [`store`] — append-only `trajectories.jsonl` plus content-addressed
//!   media, and replay.
//! * [`buffer`] — [`Buffer`]: groups wait here; the off-policy filter runs at
//!   consumption (v0.2's contract, shared by sync and async runs).
//! * [`reward`] — [`Reward`] and verifiable built-ins (`<answer>` tags,
//!   numbers, choice letters).
//! * [`env`] — [`Environment`] (rolls out one advantage group),
//!   [`SingleTurn`] and its greedy [`Evaluator`].
//! * [`episode`] — multi-turn chaining: [`EpisodeBuilder`] and the
//!   [`EpisodeRecorder`] that turns an HTTP agent's requests into
//!   trajectories.
//! * [`runner`] — [`run`]: producers gated by staleness, the trainer
//!   stepping in inference-first idle jobs, hot adapter swaps, metrics.
//! * [`agent`] — [`AgentApi`]: online RL for an external agent over HTTP
//!   (reward submission, status), as the runner's environment.

pub mod agent;
pub mod buffer;
pub mod env;
pub mod episode;
pub mod flaws;
pub mod reward;
pub mod runner;
pub mod store;
pub mod trajectory;

pub use agent::{AgentApi, AgentStatus, EpisodeReward, SubmitGroup, SubmitStats, Submitted};
pub use buffer::{Buffer, BufferStats, Group, Taken};
pub use env::{
    BoxFuture, Detokenize, Environment, Eval, Evaluator, RolloutCtx, SingleTurn, SingleTurnEval, Task, Tasks,
};
pub use episode::{EpisodeBuilder, EpisodeRecorder, RecorderConfig, RecorderStats};
pub use reward::{ChoiceMatch, NumberMatch, Reward, Scored, answer_tag, choice_letter};
pub use runner::{Hooks, OnStep, RunConfig, RunSummary, StepMetrics, run, run_with};
pub use store::{MediaDir, TrajectoryLog, load_trajectories};
pub use trajectory::{Finish, Record, Trajectory, Truncation};

/// A stream of `u64`s from `seed` (splitmix64): seeds, shuffles.
#[derive(Clone, Debug)]
pub struct SplitMix(pub u64);

impl SplitMix {
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A seed for `(a, b)` under `seed`.
    pub fn mix(seed: u64, a: u64, b: u64) -> u64 {
        let mut r = SplitMix(seed ^ a.wrapping_mul(0xD6E8_FEB8_6659_FD93));
        r.next();
        r.0 ^= b.wrapping_mul(0xA076_1D64_78BD_642F);
        r.next()
    }
}
