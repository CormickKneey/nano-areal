//! The model agent on the archon engine (in process, no HTTP): prompts with
//! the state text and a key frame, sampled decisions, the online RL
//! [`Environment`] and a fixed-seed [`Evaluator`].
//!
//! * [`Prompter`] renders an [`Observation`] with the checkpoint's processor:
//!   system prompt (v0.2's [`SYSTEM_PROMPT`]), then the frame (resized to fit
//!   [`PromptConfig::frame`]) and the state/action text of
//!   [`build_prompt_with`] counted with the real tokenizer.
//! * [`Policy::decide`] samples one completion and resolves it against the
//!   legal actions; unparseable output falls back to END_TURN and is flagged
//!   invalid (v0.2's penalty applies).
//! * [`play`] runs one match. Game calls run on blocking threads (a live game
//!   waits on its log); decision `i` samples with seed `mix(seed, i, 0)`.
//! * [`SkydiveEnv`]: one rollout = `games_per_group` matches of one game seed
//!   (concurrently on the simulator, one after another live). Every decision
//!   is a trajectory whose reward is its discounted step return
//!   ([`compute_step_rewards`]); the group id is the turn bucket
//!   (`bg:early|mid|late`), so the trainer normalizes returns within each
//!   bucket across the update's matches — v0.2's `build_turn_group_ids`.
//! * [`SkydiveEval`]: greedy matches on fixed seeds; reward = mean placement
//!   reward, info = placement / top-4 / win / invalid rate / decision latency.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use archon_core::{Error, Media, Result};
use archon_engine::{EngineHandle, FinishReason, MediaItem, Request, SamplingParams, TokenOutput};
use archon_models::Processor;
use archon_rl::env::EvalExample;
use archon_rl::{BoxFuture, Detokenize, Environment, Eval, Evaluator, RolloutCtx, SplitMix, Trajectory};
use archon_tokenizer::RenderOptions;
use futures_util::StreamExt;
use futures_util::future::try_join_all;
use image::imageops::FilterType;
use serde_json::{Value, json};

use crate::game::{Game, Observation, SimGame, SimGameConfig};
use crate::prompt::{ChatMessage, LegalAction, SYSTEM_PROMPT, build_prompt_with, parse_decision};
use crate::reward::{RewardConfig, StepOutcome, compute_step_rewards, placement_reward, turn_bucket};

fn game_err(e: crate::Error) -> Error {
    Error::invalid(format!("game: {e}"))
}

/// How observations become prompts.
#[derive(Clone, Debug)]
pub struct PromptConfig {
    pub system: String,
    /// Key frames are resized (aspect kept) to fit this box; `None` sends
    /// text-only prompts.
    pub frame: Option<(u32, u32)>,
    /// Text budget of [`build_prompt_with`] (the frame's tokens are extra).
    pub max_prompt_tokens: usize,
    /// Playbook rules added while they fit.
    pub playbook: Vec<String>,
}

impl Default for PromptConfig {
    fn default() -> Self {
        Self { system: SYSTEM_PROMPT.into(), frame: Some((448, 256)), max_prompt_tokens: 1536, playbook: Vec::new() }
    }
}

/// A rendered, tokenized prompt.
#[derive(Clone, Debug)]
pub struct Prepared {
    pub ids: Vec<u32>,
    pub media: Vec<MediaItem>,
}

/// Observations → model prompts with a checkpoint's processor.
pub struct Prompter {
    processor: Arc<Processor>,
    config: PromptConfig,
}

impl Prompter {
    pub fn new(processor: Arc<Processor>, config: PromptConfig) -> Self {
        Self { processor, config }
    }

    pub fn config(&self) -> &PromptConfig {
        &self.config
    }

    /// `[system, user]` text messages (the user text without the frame).
    pub fn messages(&self, obs: &Observation) -> Vec<ChatMessage> {
        let tok = self.processor.chat().tokenizer();
        let count = |t: &str| tok.encode(t).map_or(t.len() / 3, |ids| ids.len());
        let mut m =
            build_prompt_with(&obs.state, &obs.actions, &self.config.playbook, self.config.max_prompt_tokens, &count);
        m[0].content.clone_from(&self.config.system);
        m
    }

    /// Render and tokenize `obs` (placeholders expanded, media preprocessed).
    pub fn prepare(&self, obs: &Observation) -> Result<Prepared> {
        let messages = self.messages(obs);
        let media: Vec<Media> = match (self.config.frame, &obs.frame) {
            (Some((w, h)), Some(frame)) => vec![frame_media(frame, w, h)?],
            _ => Vec::new(),
        };
        let mut user: Vec<Value> = media.iter().map(|_| json!({"type": "image"})).collect();
        user.push(json!({"type": "text", "text": messages[1].content}));
        let chat = json!([
            {"role": "system", "content": messages[0].content},
            {"role": "user", "content": user},
        ]);
        let opts = RenderOptions { add_generation_prompt: true, ..RenderOptions::default() };
        let p = self.processor.prepare(&chat, &opts, &media)?;
        Ok(Prepared { ids: p.ids, media: p.media.into_iter().map(|m| MediaItem::new(m.input)).collect() })
    }

    /// Completion ids to text (special tokens skipped).
    pub fn decode(&self, ids: &[u32]) -> String {
        self.processor.chat().tokenizer().decode(ids, true).unwrap_or_default()
    }
}

/// `frame` resized (aspect kept, never enlarged) to fit `max_w × max_h`.
pub fn frame_media(frame: &image::RgbImage, max_w: u32, max_h: u32) -> Result<Media> {
    let (w0, h0) = frame.dimensions();
    let scale = (max_w as f64 / w0 as f64).min(max_h as f64 / h0 as f64).min(1.0);
    let (w, h) = (((w0 as f64 * scale).round() as u32).max(1), ((h0 as f64 * scale).round() as u32).max(1));
    let raw = if (w, h) == (w0, h0) {
        frame.as_raw().clone()
    } else {
        image::imageops::resize(frame, w, h, FilterType::Triangle).into_raw()
    };
    Ok(Media::Image(archon_core::RgbImage::new(w as usize, h as usize, raw)?))
}

/// One sampled decision.
#[derive(Clone, Debug)]
pub struct Decision {
    pub action: LegalAction,
    /// The output did not name a legal action; `action` is the fallback.
    pub invalid: bool,
    pub prompt: Vec<u32>,
    pub media: Vec<MediaItem>,
    pub tokens: Vec<TokenOutput>,
    pub finish: FinishReason,
    pub text: String,
    /// Observation → parsed action (prompt preparation + generation).
    pub latency_s: f64,
}

/// The model policy: prompts, sampling, parsing.
#[derive(Clone)]
pub struct Policy {
    pub prompter: Arc<Prompter>,
    pub decode: Arc<dyn Detokenize>,
    /// The seed is set per decision; for training, the temperature must be
    /// the trainer's.
    pub sampling: SamplingParams,
}

impl Policy {
    /// A policy decoding with the prompter's tokenizer.
    pub fn new(prompter: Arc<Prompter>, sampling: SamplingParams) -> Self {
        let p = prompter.clone();
        Self { prompter, decode: Arc::new(move |ids: &[u32]| p.decode(ids)), sampling }
    }

    /// Decide in `obs`; `None` when the engine aborted the request.
    pub async fn decide(&self, engine: &EngineHandle, obs: Arc<Observation>, seed: u64) -> Result<Option<Decision>> {
        let t0 = Instant::now();
        if obs.actions.is_empty() {
            return Err(Error::invalid("observation without legal actions"));
        }
        let (prompter, o) = (self.prompter.clone(), obs.clone());
        let prepared = tokio::task::spawn_blocking(move || prompter.prepare(&o))
            .await
            .map_err(|e| Error::invalid(format!("prompt: {e}")))??;
        let mut sampling = self.sampling.clone();
        sampling.seed = Some(seed);
        let c = engine.submit(Request::new(prepared.ids.clone(), prepared.media.clone(), sampling)).collect().await?;
        if c.finish == FinishReason::Abort {
            return Ok(None);
        }
        let text = self.decode.decode(&c.token_ids());
        let (action, invalid) = parse_decision(&text, &obs.actions)
            .resolve(&obs.actions)
            .ok_or_else(|| Error::invalid("observation without legal actions"))?;
        Ok(Some(Decision {
            action,
            invalid,
            prompt: prepared.ids,
            media: prepared.media,
            tokens: c.tokens,
            finish: c.finish,
            text,
            latency_s: t0.elapsed().as_secs_f64(),
        }))
    }
}

/// A finished match.
#[derive(Clone, Debug)]
pub struct Episode {
    pub decisions: Vec<Decision>,
    /// One per decision (`invalid_action` set from the decision).
    pub steps: Vec<StepOutcome>,
    pub placement: Option<u8>,
    /// Combat results the game reported after the deciding step.
    pub combat_deltas: BTreeMap<u32, i32>,
    pub seconds: f64,
}

impl Episode {
    /// Discounted per-step returns (v0.2's credit assignment).
    pub fn returns(&self, cfg: &RewardConfig) -> Result<Vec<f64>> {
        compute_step_rewards(&self.steps, self.placement, &self.combat_deltas, cfg).map_err(game_err)
    }

    /// Cut at the game's step limit before it ended.
    pub fn truncated(&self) -> bool {
        self.steps.last().is_some_and(|s| s.truncated)
    }

    /// Ended without a placement and without truncation (abandoned: a live
    /// game that stopped logging); not used for training.
    pub fn abandoned(&self) -> bool {
        self.placement.is_none() && !self.truncated()
    }
}

/// Run `f` on `game` on a blocking thread.
async fn on_game<T, F>(mut game: Box<dyn Game>, f: F) -> Result<(Box<dyn Game>, T)>
where
    T: Send + 'static,
    F: FnOnce(&mut dyn Game) -> crate::Result<T> + Send + 'static,
{
    let (game, r) = tokio::task::spawn_blocking(move || {
        let r = f(game.as_mut());
        (game, r)
    })
    .await
    .map_err(|e| Error::invalid(format!("game thread: {e}")))?;
    Ok((game, r.map_err(game_err)?))
}

/// Play `game` to its end; `None` when the engine aborted a decision.
pub async fn play(engine: &EngineHandle, policy: &Policy, game: Box<dyn Game>, seed: u64) -> Result<Option<Episode>> {
    let t0 = Instant::now();
    let (mut game, mut decisions, mut steps) = (game, Vec::new(), Vec::new());
    loop {
        let (g, obs) = on_game(game, |g| g.observe()).await?;
        game = g;
        let Some(obs) = obs else { break };
        let Some(d) = policy.decide(engine, Arc::new(obs), SplitMix::mix(seed, decisions.len() as u64, 0)).await?
        else {
            return Ok(None);
        };
        let action = d.action.clone();
        let (g, mut outcome) = on_game(game, move |g| g.act(&action)).await?;
        game = g;
        outcome.invalid_action = d.invalid;
        steps.push(outcome);
        decisions.push(d);
    }
    Ok(Some(Episode {
        decisions,
        steps,
        placement: game.placement(),
        combat_deltas: game.combat_deltas(),
        seconds: t0.elapsed().as_secs_f64(),
    }))
}

/// Where matches come from.
pub trait GameFactory: Send + Sync + 'static {
    /// A new match; the matches of one group share `seed`.
    fn make(&self, seed: u64, slot: usize) -> crate::Result<Box<dyn Game>>;
    /// Matches may be played at once (simulated); live ones are sequential.
    fn concurrent(&self) -> bool {
        true
    }
}

/// Simulated matches (`config.sim.seed` is replaced by the group seed).
#[derive(Clone, Debug, Default)]
pub struct SimFactory(pub SimGameConfig);

impl GameFactory for SimFactory {
    fn make(&self, seed: u64, _slot: usize) -> crate::Result<Box<dyn Game>> {
        let mut config = self.0.clone();
        config.sim.seed = seed;
        Ok(Box::new(SimGame::new(config)))
    }
}

/// Play `n` matches of `seed` (match `k` samples from `mix(sample_seed, k, 1)`).
async fn play_group(
    engine: &EngineHandle,
    policy: &Policy,
    games: &dyn GameFactory,
    seed: u64,
    sample_seed: u64,
    n: usize,
) -> Result<Option<Vec<Episode>>> {
    let one = |slot: usize| async move {
        let game = games.make(seed, slot).map_err(game_err)?;
        play(engine, policy, game, SplitMix::mix(sample_seed, slot as u64, 1)).await
    };
    let episodes = if games.concurrent() {
        try_join_all((0..n).map(one)).await?
    } else {
        let mut out = Vec::with_capacity(n);
        for slot in 0..n {
            out.push(one(slot).await?);
        }
        out
    };
    Ok(episodes.into_iter().collect())
}

/// The group's trajectories: one per decision, reward = discounted step
/// return, group = turn bucket, no precomputed advantage. Abandoned matches
/// contribute nothing.
pub fn group_trajectories(index: u64, seed: u64, episodes: &[Episode], cfg: &RewardConfig) -> Result<Vec<Trajectory>> {
    let mut out = Vec::new();
    for (slot, e) in episodes.iter().enumerate().filter(|(_, e)| !e.abandoned()) {
        let returns = e.returns(cfg)?;
        let placement = e.placement.map_or(0.0, f64::from);
        for (i, ((d, s), g)) in e.decisions.iter().zip(&e.steps).zip(returns).enumerate() {
            let mut t = Trajectory::sampled(
                format!("{index}/{slot}/{i}"),
                format!("seed:{seed}"),
                format!("bg:{}", turn_bucket(s.turn)),
                d.prompt.clone(),
                d.media.clone(),
                &d.tokens,
                d.finish.into(),
            );
            t.reward = g;
            t.text.clone_from(&d.text);
            t.info = BTreeMap::from([
                ("placement".into(), placement),
                ("invalid".into(), f64::from(u8::from(d.invalid))),
                ("turn".into(), f64::from(s.turn)),
                ("latency_s".into(), d.latency_s),
            ]);
            out.push(t);
        }
    }
    Ok(out)
}

/// The online RL environment.
pub struct SkydiveEnv {
    pub games: Arc<dyn GameFactory>,
    pub policy: Policy,
    /// Matches per rollout (v0.2 trained every N matches).
    pub games_per_group: usize,
    pub reward: RewardConfig,
}

impl SkydiveEnv {
    /// The game seed of rollout `index` under run `seed`.
    pub fn game_seed(seed: u64, index: u64) -> u64 {
        SplitMix::mix(seed, index, 0x5D1E)
    }
}

impl Environment for SkydiveEnv {
    fn rollout(&self, ctx: RolloutCtx) -> BoxFuture<'_, Result<Option<Vec<Trajectory>>>> {
        Box::pin(async move {
            if self.games_per_group == 0 {
                return Err(Error::invalid("SkydiveEnv needs games_per_group > 0"));
            }
            let seed = Self::game_seed(ctx.seed, ctx.index);
            let sample_seed = SplitMix::mix(ctx.seed, ctx.index, 0x5A3B);
            let group =
                play_group(&ctx.engine, &self.policy, self.games.as_ref(), seed, sample_seed, self.games_per_group);
            let Some(episodes) = group.await? else { return Ok(None) };
            let trajectories = group_trajectories(ctx.index, seed, &episodes, &self.reward)?;
            Ok((!trajectories.is_empty()).then_some(trajectories))
        })
    }
}

/// Per-match statistics of a set of episodes.
pub fn summarize(episodes: &[Episode]) -> BTreeMap<String, f64> {
    let n = episodes.len().max(1) as f64;
    let placed: Vec<f64> = episodes.iter().filter_map(|e| e.placement.map(f64::from)).collect();
    let decisions: usize = episodes.iter().map(|e| e.decisions.len()).sum();
    let invalid = episodes.iter().flat_map(|e| &e.decisions).filter(|d| d.invalid).count();
    let mut latency: Vec<f64> = episodes.iter().flat_map(|e| &e.decisions).map(|d| d.latency_s).collect();
    latency.sort_by(f64::total_cmp);
    let pct = |q: f64| -> f64 {
        if latency.is_empty() {
            return 0.0;
        }
        let k = ((q * latency.len() as f64).ceil() as usize).clamp(1, latency.len());
        latency[k - 1] * 1e3
    };
    let tokens: usize = episodes.iter().flat_map(|e| &e.decisions).map(|d| d.tokens.len()).sum();
    BTreeMap::from([
        ("placement".into(), placed.iter().sum::<f64>() / placed.len().max(1) as f64),
        ("top4".into(), placed.iter().filter(|&&p| p <= 4.0).count() as f64 / n),
        ("win".into(), placed.iter().filter(|&&p| p == 1.0).count() as f64 / n),
        ("unplaced".into(), (episodes.len() - placed.len()) as f64 / n),
        ("decisions".into(), decisions as f64 / n),
        ("invalid_rate".into(), invalid as f64 / decisions.max(1) as f64),
        ("completion_tokens".into(), tokens as f64 / decisions.max(1) as f64),
        ("latency_p50_ms".into(), pct(0.5)),
        ("latency_p95_ms".into(), pct(0.95)),
    ])
}

/// Greedy matches on fixed seeds.
pub struct SkydiveEval {
    pub games: Arc<dyn GameFactory>,
    /// Usually greedy sampling.
    pub policy: Policy,
    pub seeds: Vec<u64>,
    /// Matches played at once (simulated games only).
    pub concurrency: usize,
    /// Decisions of the first match kept as examples.
    pub examples: usize,
}

impl SkydiveEval {
    /// Play every seed once.
    pub async fn episodes(&self, engine: &EngineHandle) -> Result<Vec<Episode>> {
        let conc = if self.games.concurrent() { self.concurrency.max(1) } else { 1 };
        let one = |seed: u64| async move {
            let game = self.games.make(seed, 0).map_err(game_err)?;
            let e = play(engine, &self.policy, game, SplitMix::mix(seed, 0xE7A1, 0)).await?;
            e.ok_or_else(|| Error::invalid("evaluation aborted"))
        };
        futures_util::stream::iter(self.seeds.iter().copied())
            .map(one)
            .buffered(conc)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect()
    }
}

impl Evaluator for SkydiveEval {
    fn evaluate<'a>(&'a self, engine: &'a EngineHandle) -> BoxFuture<'a, Result<Eval>> {
        Box::pin(async move {
            let t0 = Instant::now();
            let episodes = self.episodes(engine).await?;
            let rewards: Vec<f64> =
                episodes.iter().map(|e| placement_reward(e.placement).map_err(game_err)).collect::<Result<_>>()?;
            let examples = episodes
                .first()
                .map(|e| {
                    e.decisions
                        .iter()
                        .take(self.examples)
                        .map(|d| EvalExample {
                            task: format!("seed:{}", self.seeds[0]),
                            answer: d.action.label.clone(),
                            text: d.text.clone(),
                            reward: f64::from(u8::from(!d.invalid)),
                        })
                        .collect()
                })
                .unwrap_or_default();
            Ok(Eval {
                version: engine.stats().policy_version,
                n: episodes.len(),
                reward: rewards.iter().sum::<f64>() / rewards.len().max(1) as f64,
                info: summarize(&episodes),
                seconds: t0.elapsed().as_secs_f64(),
                examples,
            })
        })
    }
}
