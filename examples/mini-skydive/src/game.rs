//! Environment abstraction the agent plays against (new in Rust), plus the
//! small v0.2 `agent.py` helpers used by the decision loop
//! (`_recruiting_state_key`, `_action_signature`, `_filter_suppressed_actions`).
//!
//! * [`SimGame`] — the deterministic [`Simulator`], frames from [`render_frame`],
//!   END_TURN forced after `max_steps_per_turn` decisions (v0.2 default 12),
//!   truncation after `max_total_steps` (v0.2 default 120).
//! * [`ReplayGame`] — feeds a recorded Power.log through [`PowerLogParser`]
//!   and stops at every decision point; the agent's actions are executed on
//!   a [`DryRunExecutor`] (recorded, they do not change the log).
//!
//! Replay decision point: after a line at a quiescent boundary (block depth
//! 0 and the next line is not a `tag=` / `Entities[i]=` continuation) where the state is
//! actionable — recruiting with a hero, or discover options pending — and its
//! [`StateKey`] differs from the previous decision point. Replay stops at the
//! end of the first game (game over) or at EOF.

use std::collections::BTreeMap;
use std::path::Path;

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::Result;
use crate::executor::{BoardGeometry, DryRunExecutor, Executor};
use crate::power_log::{EventKind, LogEvent, PowerLogParser, is_continuation_line};
use crate::prompt::{ActionType, LegalAction, generate_legal_actions, number_actions};
use crate::render::render_frame;
use crate::reward::StepOutcome;
use crate::sim::{SimConfig, Simulator};
use crate::state::{GameState, Phase};

/// What the agent sees at a decision point.
#[derive(Clone, Debug)]
pub struct Observation {
    pub state: GameState,
    /// Legal actions with ids `0..K` (the prompt menu).
    pub actions: Vec<LegalAction>,
    /// Optional key frame for multimodal prompts.
    pub frame: Option<RgbImage>,
}

/// An environment the agent plays one match in.
pub trait Game: Send {
    /// Current decision point, or `None` once the match is over.
    fn observe(&mut self) -> Result<Option<Observation>>;
    /// Applies / executes `action` (one of the last observed actions) and
    /// advances to the next decision point. `invalid_action` is left `false`
    /// for the caller to set when the action was a parse fallback.
    fn act(&mut self, action: &LegalAction) -> Result<StepOutcome>;
    /// Final placement 1..=8 once known.
    fn placement(&self) -> Option<u8>;
    /// Combat results by turn that were observed after the step that ended
    /// the turn was returned (a live game learns them on a later
    /// [`observe`](Game::observe)); they override the steps' own deltas.
    fn combat_deltas(&self) -> BTreeMap<u32, i32> {
        BTreeMap::new()
    }
}

/// Identity of a decision-relevant state (Python `_recruiting_state_key`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateKey {
    pub game_id: String,
    pub turn: u32,
    pub phase: Phase,
    pub gold: i32,
    pub tavern_tier: i32,
    pub shop_frozen: bool,
    pub hero_power_exhausted: bool,
    pub is_timewarped_shop: bool,
    pub chronum_left: i32,
    pub timewarped_ids: Vec<u32>,
    pub board_ids: Vec<u32>,
    pub hand_ids: Vec<u32>,
    pub shop_ids: Vec<u32>,
    pub discover_ids: Vec<u32>,
}

/// Builds the [`StateKey`] of `state`.
pub fn recruiting_state_key(state: &GameState) -> StateKey {
    StateKey {
        game_id: state.game_id.clone(),
        turn: state.turn,
        phase: state.phase,
        gold: state.gold,
        tavern_tier: state.tavern_tier,
        shop_frozen: state.shop_frozen,
        hero_power_exhausted: state.hero.as_ref().is_some_and(|h| h.hero_power_exhausted),
        is_timewarped_shop: state.is_timewarped_shop,
        chronum_left: state.chronum_left,
        timewarped_ids: state.timewarped_cards.iter().map(|c| c.entity_id).collect(),
        board_ids: state.board.iter().map(|m| m.entity_id).collect(),
        hand_ids: state.hand.iter().map(|c| c.entity_id).collect(),
        shop_ids: state.shop.iter().map(|m| m.entity_id).collect(),
        discover_ids: state.discover_options.iter().map(|d| d.entity_id).collect(),
    }
}

/// Stable `(type, target keys)` signature for per-turn no-op detection.
pub type ActionSignature = (ActionType, [Option<i64>; 3]);

/// Python `_action_signature`.
pub fn action_signature(action: &LegalAction) -> ActionSignature {
    let p = &action.params;
    let u = |v: Option<usize>| v.map(|v| v as i64);
    let e = |v: Option<u32>| v.map(i64::from);
    let keys = match action.action_type {
        ActionType::Buy | ActionType::BuyTimewarped => [e(p.entity_id), u(p.shop_index), None],
        ActionType::Play => [e(p.entity_id), u(p.board_pos), e(p.target_entity_id)],
        ActionType::Sell => [e(p.entity_id), u(p.board_index), None],
        ActionType::Reorder => [u(p.from_index), u(p.to_index), None],
        ActionType::Discover => [e(p.entity_id), u(p.choice_index), None],
        ActionType::Upgrade => [p.target_tier.map(i64::from), None, None],
        ActionType::Freeze => [p.currently_frozen.map(i64::from), None, None],
        ActionType::HeroPower => [e(p.entity_id), None, None],
        ActionType::Refresh | ActionType::EndTurn => [None, None, None],
    };
    (action.action_type, keys)
}

/// Drops actions whose signature is suppressed (END_TURN / DISCOVER are
/// always kept; never returns an empty list) and renumbers ids.
pub fn filter_suppressed_actions(actions: &[LegalAction], suppressed: &[ActionSignature]) -> Vec<LegalAction> {
    if suppressed.is_empty() || actions.len() <= 1 {
        return actions.to_vec();
    }
    let kept: Vec<&LegalAction> = actions
        .iter()
        .filter(|a| {
            matches!(a.action_type, ActionType::EndTurn | ActionType::Discover)
                || !suppressed.contains(&action_signature(a))
        })
        .collect();
    if kept.is_empty() {
        return actions.to_vec();
    }
    number_actions(kept.into_iter().map(|a| (a.action_type, a.label.clone(), a.params.clone())).collect())
}

/// [`SimGame`] options.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimGameConfig {
    /// Simulator options (seed, turns, opponents).
    pub sim: SimConfig,
    /// Key frame size; `None` disables frames.
    pub frame_size: Option<(u32, u32)>,
    /// Decisions per turn before only END_TURN is offered.
    pub max_steps_per_turn: usize,
    /// Decisions per match before the episode is truncated.
    pub max_total_steps: usize,
}

impl Default for SimGameConfig {
    fn default() -> Self {
        Self { sim: SimConfig::default(), frame_size: Some((640, 360)), max_steps_per_turn: 12, max_total_steps: 120 }
    }
}

/// [`Game`] over the deterministic [`Simulator`].
#[derive(Clone, Debug)]
pub struct SimGame {
    config: SimGameConfig,
    sim: Simulator,
    steps: usize,
    steps_this_turn: usize,
}

impl SimGame {
    /// New match from `config`.
    pub fn new(config: SimGameConfig) -> Self {
        Self { sim: Simulator::new(config.sim.clone()), config, steps: 0, steps_this_turn: 0 }
    }

    /// Shortcut for `SimGame::new` with a seed and otherwise default options.
    pub fn with_seed(seed: u64) -> Self {
        Self::new(SimGameConfig { sim: SimConfig { seed, ..SimConfig::default() }, ..SimGameConfig::default() })
    }

    /// Underlying simulator (state, opponents).
    pub fn simulator(&self) -> &Simulator {
        &self.sim
    }

    fn truncated(&self) -> bool {
        self.steps >= self.config.max_total_steps
    }
}

impl Game for SimGame {
    fn observe(&mut self) -> Result<Option<Observation>> {
        if self.sim.is_over() || self.truncated() {
            return Ok(None);
        }
        let mut actions = self.sim.legal_actions();
        if self.steps_this_turn >= self.config.max_steps_per_turn {
            actions.retain(|a| a.action_type == ActionType::EndTurn);
            actions = number_actions(actions.into_iter().map(|a| (a.action_type, a.label, a.params)).collect());
        }
        let state = self.sim.state().clone();
        let frame = self.config.frame_size.map(|(w, h)| render_frame(&state, w, h));
        Ok(Some(Observation { state, actions, frame }))
    }

    fn act(&mut self, action: &LegalAction) -> Result<StepOutcome> {
        if self.sim.is_over() || self.truncated() {
            return Err(crate::Error::GameOver);
        }
        let before = self.sim.state();
        let mut outcome = StepOutcome {
            response_id: format!("{}:{}", before.game_id, self.steps),
            turn: before.turn,
            step_idx: self.steps,
            action_type: action.action_type.as_str().into(),
            unspent_gold_at_end_turn: if action.action_type == ActionType::EndTurn { before.gold } else { 0 },
            ..StepOutcome::default()
        };
        outcome.combat_hp_delta = self.sim.apply(action);
        self.steps += 1;
        self.steps_this_turn = if action.action_type == ActionType::EndTurn { 0 } else { self.steps_this_turn + 1 };
        outcome.truncated = self.truncated() && !self.sim.is_over();
        Ok(outcome)
    }

    fn placement(&self) -> Option<u8> {
        self.sim.state().placement
    }
}

/// Decision-point detection over a Power.log stream, shared by
/// [`ReplayGame`] and the live game: the state is actionable (recruiting with
/// a hero, or discover options pending) and its [`StateKey`] differs from the
/// previous decision point's. Callers decide where line boundaries are
/// quiescent ([`check`](Self::check)).
#[derive(Clone, Debug)]
pub struct DecisionPoints {
    parser: PowerLogParser,
    last_key: Option<StateKey>,
}

impl DecisionPoints {
    /// `local_player_name` pins the local player.
    pub fn new(local_player_name: Option<&str>) -> Self {
        Self { parser: PowerLogParser::new(local_player_name), last_key: None }
    }

    /// The parser (state, phase, block depth).
    pub fn parser(&self) -> &PowerLogParser {
        &self.parser
    }

    /// Feeds one log line.
    pub fn feed(&mut self, line: &str) -> Vec<LogEvent> {
        self.parser.feed_line(line)
    }

    /// The game has ended.
    pub fn game_over(&self) -> bool {
        self.parser.phase() == Phase::GameOver
    }

    /// Whether `state` is one the agent acts in.
    pub fn actionable(state: &GameState) -> bool {
        !state.discover_options.is_empty() || (state.phase == Phase::Recruiting && state.hero.is_some())
    }

    /// A new decision point after the last fed line, given whether the next
    /// line continues the current entity (`tag=` / `Entities[i]=`).
    pub fn check(&mut self, next_is_continuation: bool) -> Option<(GameState, Vec<LegalAction>)> {
        if self.parser.block_depth() > 0 || next_is_continuation || self.game_over() {
            return None;
        }
        let state = self.parser.state();
        let key = recruiting_state_key(&state);
        if !Self::actionable(&state) || self.last_key.as_ref() == Some(&key) {
            return None;
        }
        self.last_key = Some(key);
        let actions = generate_legal_actions(&state);
        Some((state, actions))
    }

    /// Offer the current state again even if its key is unchanged (an
    /// action that did not take effect).
    pub fn forget(&mut self) {
        self.last_key = None;
    }
}

/// [`Game`] replaying a recorded Power.log (open loop: actions are recorded, not applied).
#[derive(Clone, Debug)]
pub struct ReplayGame {
    lines: Vec<String>,
    cursor: usize,
    points: DecisionPoints,
    executor: DryRunExecutor,
    frame_size: Option<(u32, u32)>,
    pending: Option<(GameState, Vec<LegalAction>)>,
    events: Vec<LogEvent>,
    steps: usize,
    finished: bool,
}

impl ReplayGame {
    /// Replays `log` (Power.log contents); `local_player_name` pins the local player.
    pub fn new(log: &str, local_player_name: Option<&str>) -> Self {
        Self {
            lines: log.lines().map(str::to_string).collect(),
            cursor: 0,
            points: DecisionPoints::new(local_player_name),
            executor: DryRunExecutor::new(BoardGeometry::default()),
            frame_size: Some((640, 360)),
            pending: None,
            events: Vec::new(),
            steps: 0,
            finished: false,
        }
    }

    /// Reads a Power.log file.
    pub fn from_path(path: impl AsRef<Path>, local_player_name: Option<&str>) -> Result<Self> {
        Ok(Self::new(&std::fs::read_to_string(path)?, local_player_name))
    }

    /// Sets the key frame size (`None` disables frames).
    pub fn with_frame_size(mut self, frame_size: Option<(u32, u32)>) -> Self {
        self.frame_size = frame_size;
        self
    }

    /// Recorded pointer commands, one batch per `act`.
    pub fn executor(&self) -> &DryRunExecutor {
        &self.executor
    }

    /// All parser events so far.
    pub fn events(&self) -> &[LogEvent] {
        &self.events
    }

    /// Parsed state at the current log position.
    pub fn state(&self) -> GameState {
        self.points.parser().state()
    }

    /// Log lines consumed so far (the current decision point is after line
    /// `cursor - 1`).
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Feeds lines until the next decision point (stored in `pending`) or the end.
    fn advance(&mut self) -> Vec<LogEvent> {
        let mut new_events = Vec::new();
        while !self.finished && self.cursor < self.lines.len() {
            let events = self.points.feed(&self.lines[self.cursor]);
            self.cursor += 1;
            new_events.extend(events);
            if self.points.game_over() {
                self.finished = true;
                break;
            }
            let next_is_continuation = self.lines.get(self.cursor).is_some_and(|l| is_continuation_line(l));
            if let Some(point) = self.points.check(next_is_continuation) {
                self.pending = Some(point);
                break;
            }
        }
        if self.cursor >= self.lines.len() {
            self.finished = true;
        }
        self.events.extend(new_events.iter().cloned());
        new_events
    }
}

impl Game for ReplayGame {
    fn observe(&mut self) -> Result<Option<Observation>> {
        if self.pending.is_none() && !self.finished {
            self.advance();
        }
        Ok(self.pending.as_ref().map(|(state, actions)| Observation {
            frame: self.frame_size.map(|(w, h)| render_frame(state, w, h)),
            state: state.clone(),
            actions: actions.clone(),
        }))
    }

    fn act(&mut self, action: &LegalAction) -> Result<StepOutcome> {
        let (state, _) = self.pending.take().ok_or(crate::Error::GameOver)?;
        self.executor.execute_action(action, &state)?;
        let combat_hp_delta = self
            .advance()
            .iter()
            .filter_map(|e| match e.kind {
                EventKind::CombatEnded { combat_hp_delta, .. } => Some(combat_hp_delta),
                _ => None,
            })
            .sum();
        let outcome = StepOutcome {
            response_id: format!("{}:{}", state.game_id, self.steps),
            turn: state.turn,
            step_idx: self.steps,
            action_type: action.action_type.as_str().into(),
            unspent_gold_at_end_turn: if action.action_type == ActionType::EndTurn { state.gold } else { 0 },
            combat_hp_delta,
            ..StepOutcome::default()
        };
        self.steps += 1;
        Ok(outcome)
    }

    fn placement(&self) -> Option<u8> {
        self.points.parser().state().placement
    }
}
