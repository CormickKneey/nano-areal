pub mod agent;
pub mod baseline;
pub mod cards;
pub mod executor;
pub mod frames;
pub mod game;
pub mod live;
pub mod power_log;
pub mod prompt;
pub mod render;
pub mod reward;
pub mod rng;
pub mod sim;
pub mod state;

pub use cards::{CardInfo, resolve_card};
pub use executor::{BoardGeometry, Command, DryRunExecutor, ExecutionResult, Executor, Point, action_to_commands};
pub use frames::{FrameDiffGate, FrameDiffResult, RollingFrameBuffer, extract_placement_from_text};
pub use game::{DecisionPoints, Game, Observation, ReplayGame, SimGame, SimGameConfig};
pub use power_log::{EventKind, LogEvent, PowerLogParser};
pub use prompt::{
    ActionParams, ActionType, ChatMessage, LegalAction, ParsedDecision, build_prompt, format_state_text,
    generate_legal_actions, parse_decision,
};
pub use render::render_frame;
pub use reward::{RewardConfig, StepOutcome, compute_step_rewards, placement_reward};
pub use rng::SplitMix64;
pub use sim::{SimConfig, Simulator};
pub use state::{DiscoverOption, GameState, HandCard, HeroState, MinionState, Phase, TimewarpedOffer};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("placement must be in 1..8, got {0}")]
    InvalidPlacement(u8),
    #[error("gamma must be in (0, 1], got {0}")]
    InvalidGamma(f64),
    #[error("game is over")]
    GameOver,
    #[error("executor: {0}")]
    Executor(String),
    #[error("capture: {0}")]
    Capture(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
