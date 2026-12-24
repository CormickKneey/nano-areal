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

#[derive(Clone, Debug)]
pub struct Observation {
    pub state: GameState,
    pub actions: Vec<LegalAction>,
    pub frame: Option<RgbImage>,
}

pub trait Game: Send {
    fn observe(&mut self) -> Result<Option<Observation>>;
    fn act(&mut self, action: &LegalAction) -> Result<StepOutcome>;
    fn placement(&self) -> Option<u8>;
    fn combat_deltas(&self) -> BTreeMap<u32, i32> {
        BTreeMap::new()
    }
}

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

pub type ActionSignature = (ActionType, [Option<i64>; 3]);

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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimGameConfig {
    pub sim: SimConfig,
    pub frame_size: Option<(u32, u32)>,
    pub max_steps_per_turn: usize,
    pub max_total_steps: usize,
}

impl Default for SimGameConfig {
    fn default() -> Self {
        Self { sim: SimConfig::default(), frame_size: Some((640, 360)), max_steps_per_turn: 12, max_total_steps: 120 }
    }
}

#[derive(Clone, Debug)]
pub struct SimGame {
    config: SimGameConfig,
    sim: Simulator,
    steps: usize,
    steps_this_turn: usize,
}

impl SimGame {
    pub fn new(config: SimGameConfig) -> Self {
        Self { sim: Simulator::new(config.sim.clone()), config, steps: 0, steps_this_turn: 0 }
    }

    pub fn with_seed(seed: u64) -> Self {
        Self::new(SimGameConfig { sim: SimConfig { seed, ..SimConfig::default() }, ..SimGameConfig::default() })
    }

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

#[derive(Clone, Debug)]
pub struct DecisionPoints {
    parser: PowerLogParser,
    last_key: Option<StateKey>,
}

impl DecisionPoints {
    pub fn new(local_player_name: Option<&str>) -> Self {
        Self { parser: PowerLogParser::new(local_player_name), last_key: None }
    }

    pub fn parser(&self) -> &PowerLogParser {
        &self.parser
    }

    pub fn feed(&mut self, line: &str) -> Vec<LogEvent> {
        self.parser.feed_line(line)
    }

    pub fn game_over(&self) -> bool {
        self.parser.phase() == Phase::GameOver
    }

    pub fn actionable(state: &GameState) -> bool {
        !state.discover_options.is_empty() || (state.phase == Phase::Recruiting && state.hero.is_some())
    }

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

    pub fn forget(&mut self) {
        self.last_key = None;
    }
}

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

    pub fn from_path(path: impl AsRef<Path>, local_player_name: Option<&str>) -> Result<Self> {
        Ok(Self::new(&std::fs::read_to_string(path)?, local_player_name))
    }

    pub fn with_frame_size(mut self, frame_size: Option<(u32, u32)>) -> Self {
        self.frame_size = frame_size;
        self
    }

    pub fn executor(&self) -> &DryRunExecutor {
        &self.executor
    }

    pub fn events(&self) -> &[LogEvent] {
        &self.events
    }

    pub fn state(&self) -> GameState {
        self.points.parser().state()
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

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
