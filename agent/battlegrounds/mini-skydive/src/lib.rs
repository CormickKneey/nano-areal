//! `mini-skydive`: the v0.2 "skydive" Hearthstone Battlegrounds agent
//! (`nano_areal/battlegrounds/*` at git tag `v0.2`) on archon — the game
//! logic ported as is, plus the model agent, its online RL environment and
//! live play (no telemetry, streaming or VM code).
//!
//! * [`state`] — [`GameState`] and its parts (Python `BattlegroundsState`).
//! * [`cards`] — offline [`CardInfo`] table with name fallback (`cards.py`).
//! * [`power_log`] — incremental Power.log parser → [`GameState`] + [`LogEvent`]s (`power_log.py`).
//! * [`prompt`] — [`LegalAction`] menu, state text, prompt budget, strict decision parser (`state_prompt.py`).
//! * [`reward`] — placement / combat shaping, discounted step rewards, turn buckets (`reward.py`).
//! * [`executor`] — [`BoardGeometry`], pointer [`Command`]s, [`Executor`] + [`DryRunExecutor`] (`executor.py`).
//! * [`sim`] — deterministic 8-player mini lobby [`Simulator`] (`agent.py` `DryRunMatchSimulator`).
//! * [`render`] — deterministic synthetic "screenshot" of a [`GameState`].
//! * [`frames`] — [`FrameDiffGate`], [`RollingFrameBuffer`], placement OCR helper (`duplex.py`).
//! * [`game`] — the [`Game`] environment trait, [`SimGame`] and [`ReplayGame`].
//! * [`rng`] — [`SplitMix64`], the only randomness source.
//! * [`baseline`] — scripted greedy / random / passive policies.
//! * [`agent`] — the model agent on the archon engine: prompts, decisions,
//!   [`SkydiveEnv`](agent::SkydiveEnv) (online RL) and [`SkydiveEval`](agent::SkydiveEval).
//! * [`live`] — Power.log tail → [`LiveGame`](live::LiveGame), screen frames,
//!   CoreGraphics pointer executor, permission preflight.
//!
//! Agent loop sketch (a model would replace the fixed reply):
//!
//! ```
//! use std::collections::BTreeMap;
//! use mini_skydive::*;
//!
//! let mut game = SimGame::with_seed(7);
//! let (mut steps, mut deltas) = (Vec::new(), BTreeMap::new());
//! while let Some(obs) = game.observe()? {
//!     let _messages = build_prompt(&obs.state, &obs.actions, &[], 1200); // + obs.frame for a VLM
//!     let decision = parse_decision("<think>tempo</think><action>0</action>", &obs.actions);
//!     let (action, invalid) = decision.resolve(&obs.actions).expect("non-empty menu");
//!     let mut outcome = game.act(&action)?;
//!     outcome.invalid_action = invalid;
//!     deltas.insert(outcome.turn, outcome.combat_hp_delta);
//!     steps.push(outcome);
//! }
//! let rewards = compute_step_rewards(&steps, game.placement(), &deltas, &RewardConfig::default())?;
//! assert_eq!(rewards.len(), steps.len());
//! # Ok::<(), mini_skydive::Error>(())
//! ```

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

/// Crate error type.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Placement outside `1..=8`.
    #[error("placement must be in 1..8, got {0}")]
    InvalidPlacement(u8),
    /// Discount factor outside `(0, 1]`.
    #[error("gamma must be in (0, 1], got {0}")]
    InvalidGamma(f64),
    /// `act` was called after the game ended or before an observation existed.
    #[error("game is over")]
    GameOver,
    /// The executor failed to run a command batch.
    #[error("executor: {0}")]
    Executor(String),
    /// Screen capture or live log setup failed.
    #[error("capture: {0}")]
    Capture(String),
    /// Reading a replay log failed.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// Crate result alias.
pub type Result<T, E = Error> = std::result::Result<T, E>;
