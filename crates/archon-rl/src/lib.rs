pub mod agent;
pub mod buffer;
pub mod env;
pub mod episode;
pub mod flaws;
pub mod reward;
pub mod runner;
pub mod sft;
pub mod store;
pub mod trajectory;

pub use agent::{AgentApi, AgentStatus, EpisodeReward, SubmitGroup, SubmitStats, Submitted};
pub use buffer::{Buffer, BufferStats, Group, Taken};
pub use env::{
    BoxFuture, Detokenize, Environment, Eval, Evaluator, RolloutCtx, SingleTurn, SingleTurnEval, Task, Tasks,
};
pub use episode::{EpisodeBuilder, EpisodeRecorder, RecorderConfig, RecorderStats};
pub use reward::{ChoiceMatch, NumberMatch, Reward, Scored, answer_tag, choice_letter};
pub use runner::{Hooks, OnStep, RunConfig, RunSummary, StepMetrics, read_resume_metrics, run, run_with};
pub use sft::{
    ReloadingSftDataset, SftConfig, SftDataset, SftEpochReport, SftRecord, SftReplaySource, SftSummary,
    prepare_sft_sample, run_sft,
};
pub use store::{MediaDir, TrajectoryLog, load_trajectories};
pub use trajectory::{Finish, Record, Trajectory, Truncation};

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

    pub fn mix(seed: u64, a: u64, b: u64) -> u64 {
        let mut r = SplitMix(seed ^ a.wrapping_mul(0xD6E8_FEB8_6659_FD93));
        r.next();
        r.0 ^= b.wrapping_mul(0xA076_1D64_78BD_642F);
        r.next()
    }
}
