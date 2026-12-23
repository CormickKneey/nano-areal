//! `mini-skydive`: play, evaluate and train the skydive agent.
//!
//! * `sim` — simulated matches with a scripted (`greedy|random|passive`) or
//!   model policy: placement, top-4, invalid rate, decision latency.
//! * `replay` — a recorded Power.log, open loop (decisions are printed).
//! * `train` — online RL on the simulator: every update trains on
//!   `--games-per-group` matches, the adapter is hot-swapped into the engine
//!   (no restart), fixed-seed greedy evaluation.
//! * `live` — Hearthstone's Power.log + screen + pointer (`--dry-run` records
//!   pointer commands instead, `--check` only reports permissions); `--train`
//!   updates after every 4 matches, between matches (η = 0).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use archon_core::{Backend, DType, Model};
use archon_engine::{Engine, EngineConfig, EngineHandle, SamplingParams};
use archon_mlx::Mlx;
use archon_models::{LoadOptions, ProcessorOptions};
use archon_reference::Reference;
use archon_rl::{Evaluator, RunConfig, Truncation};
use archon_train::{AdamWConfig, Grad, Lora, LoraConfig, LossConfig, LossKind, TrainConfig, Trainer};
use clap::{Args, Parser, Subcommand, ValueEnum};
use mini_skydive::agent::{
    Episode, GameFactory, Policy, PromptConfig, Prompter, SimFactory, SkydiveEnv, SkydiveEval, play, summarize,
};
use mini_skydive::live::{
    CgEventExecutor, FileTail, FrameSource, LiveConfig, LiveGame, RenderedFrames, ScreenCapture, discover_power_log,
    preflight,
};
use mini_skydive::{
    DryRunExecutor, Executor, Game, ReplayGame, RewardConfig, SimConfig, SimGame, SimGameConfig, SplitMix64, baseline,
    compute_step_rewards,
};
use serde_json::json;

#[derive(Parser)]
#[command(name = "mini-skydive", about = "The skydive Battlegrounds agent on archon")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Simulated matches with a scripted or model policy.
    Sim(SimArgs),
    /// A recorded Power.log, open loop.
    Replay(ReplayArgs),
    /// Online RL on the simulator.
    Train(TrainArgs),
    /// Live play from Hearthstone's Power.log (optionally training online).
    Live(LiveArgs),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum BackendArg {
    Mlx,
    Reference,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum PolicyArg {
    Greedy,
    Random,
    Passive,
    Model,
}

/// A `WxH` box or `none`.
#[derive(Copy, Clone, Debug)]
struct FrameBox(Option<(u32, u32)>);

fn parse_box(s: &str) -> Result<FrameBox, String> {
    if s == "none" {
        return Ok(FrameBox(None));
    }
    let (w, h) = s.split_once('x').ok_or_else(|| format!("{s:?}: expected WxH or none"))?;
    let n = |v: &str| v.parse::<u32>().map_err(|e| format!("{s:?}: {e}"));
    Ok(FrameBox(Some((n(w)?, n(h)?))))
}

#[derive(Args, Clone, Debug)]
struct ModelArgs {
    /// Checkpoint directory, or an HF repo id already in the hub cache.
    #[arg(long, default_value = "mlx-community/Qwen3-VL-4B-Instruct-4bit")]
    model: String,
    #[arg(long, value_enum, default_value_t = BackendArg::Mlx)]
    backend: BackendArg,
    /// PEFT adapter to serve (e.g. a `train` run's `adapter/`).
    #[arg(long)]
    adapter: Option<PathBuf>,
    /// Completion budget per decision.
    #[arg(long, default_value_t = 96)]
    max_tokens: usize,
    /// Key frame box `WxH` (frames are rendered / downscaled to fit), or `none`.
    #[arg(long = "frame", value_name = "WxH", default_value = "448x256", value_parser = parse_box)]
    frame_box: FrameBox,
    #[arg(long, default_value_t = 1536)]
    max_prompt_tokens: usize,
    #[arg(long, default_value_t = 32)]
    max_num_seqs: usize,
    #[arg(long, default_value_t = 3.0)]
    kv_cache_gib: f64,
    #[arg(long, default_value_t = 2048)]
    max_batched_tokens: usize,
    #[arg(long, default_value_t = 1.0)]
    mlx_cache_gib: f64,
}

impl ModelArgs {
    fn frame(&self) -> Option<(u32, u32)> {
        self.frame_box.0
    }
}

#[derive(Args, Clone, Debug)]
struct SimOpts {
    /// The match ends after this turn's combat.
    #[arg(long, default_value_t = 3)]
    max_turns: u32,
    #[arg(long, default_value_t = 7)]
    opponents: usize,
    /// Decisions per turn before only END_TURN is offered.
    #[arg(long, default_value_t = 6)]
    max_steps_per_turn: usize,
    #[arg(long, default_value_t = 60)]
    max_total_steps: usize,
}

impl SimOpts {
    fn config(&self, frame: Option<(u32, u32)>) -> SimGameConfig {
        SimGameConfig {
            sim: SimConfig { seed: 0, max_turns: self.max_turns, opponents: self.opponents },
            frame_size: frame,
            max_steps_per_turn: self.max_steps_per_turn,
            max_total_steps: self.max_total_steps,
        }
    }
}

#[derive(Args, Debug)]
struct SimArgs {
    #[arg(long, value_enum, default_value_t = PolicyArg::Greedy)]
    policy: PolicyArg,
    #[arg(long, default_value_t = 20)]
    games: u64,
    /// Matches use seeds `seed .. seed + games`.
    #[arg(long, default_value_t = 1_000_000)]
    seed: u64,
    /// Model sampling temperature (0: greedy).
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    /// Model matches played at once.
    #[arg(long, default_value_t = 8)]
    concurrency: usize,
    /// Per-match results (jsonl).
    #[arg(long)]
    out: Option<PathBuf>,
    #[command(flatten)]
    sim: SimOpts,
    #[command(flatten)]
    model: ModelArgs,
}

#[derive(Args, Debug)]
struct ReplayArgs {
    /// Power.log to replay.
    #[arg(long)]
    log: PathBuf,
    /// Pins the local player by name (default: detected from the log).
    #[arg(long)]
    player: Option<String>,
    #[arg(long, value_enum, default_value_t = PolicyArg::Greedy)]
    policy: PolicyArg,
    #[command(flatten)]
    model: ModelArgs,
}

#[derive(Args, Clone, Debug)]
struct RlOpts {
    /// Updates.
    #[arg(long, default_value_t = 12)]
    steps: u64,
    /// Matches per rollout group (one update = groups-per-step groups).
    #[arg(long, default_value_t = 4)]
    games_per_group: usize,
    #[arg(long, default_value_t = 1)]
    groups_per_step: usize,
    /// Max policy versions between sampling and training.
    #[arg(long, default_value_t = 1)]
    max_offpolicyness: u64,
    #[arg(long, default_value_t = 1.0)]
    temperature: f32,
    #[arg(long, default_value_t = 2e-5)]
    lr: f64,
    #[arg(long, default_value_t = 0.0)]
    kl_coef: f64,
    #[arg(long, default_value_t = 16)]
    rank: usize,
    #[arg(long, default_value_t = 4096)]
    micro_batch_tokens: usize,
    #[arg(long, default_value_t = 4)]
    eval_every: u64,
    #[arg(long, default_value_t = 0)]
    save_every: u64,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Run directory: run.json, metrics.jsonl, evals.jsonl, trajectories, adapter.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args, Debug)]
struct TrainArgs {
    #[command(flatten)]
    rl: RlOpts,
    /// Evaluation matches (greedy, fixed seeds 1000000..).
    #[arg(long, default_value_t = 16)]
    eval_games: u64,
    #[command(flatten)]
    sim: SimOpts,
    #[command(flatten)]
    model: ModelArgs,
}

#[derive(Args, Debug)]
struct LiveArgs {
    /// Power.log, or a Hearthstone Logs directory (default: the newest under
    /// ~/Library/Logs/Hearthstone and /Applications/Hearthstone/Logs).
    #[arg(long)]
    log: Option<PathBuf>,
    /// Pins the local player by name (default: detected from the log).
    #[arg(long)]
    player: Option<String>,
    /// Game window `x,y,width,height` in points (default: the main display).
    #[arg(long)]
    region: Option<mini_skydive::live::Region>,
    /// Record pointer commands instead of posting them; frames are rendered
    /// from the parsed state instead of captured.
    #[arg(long)]
    dry_run: bool,
    /// Report permissions, display and log, then exit.
    #[arg(long)]
    check: bool,
    /// Matches to play (without --train).
    #[arg(long, default_value_t = 1)]
    games: usize,
    /// Train online (needs --out).
    #[arg(long)]
    train: bool,
    #[arg(long)]
    steps: Option<u64>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[command(flatten)]
    model: ModelArgs,
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Sim(a) => sim(a),
        Cmd::Replay(a) => replay(a),
        Cmd::Train(a) => with_backend(a.model.backend, |b| match b {
            BackendArg::Mlx => train::<Mlx>(
                &a.model,
                &a.rl,
                Arc::new(SimFactory(a.sim.config(a.model.frame()))),
                Some(eval_seeds(a.eval_games)),
            ),
            BackendArg::Reference => train::<Reference>(
                &a.model,
                &a.rl,
                Arc::new(SimFactory(a.sim.config(a.model.frame()))),
                Some(eval_seeds(a.eval_games)),
            ),
        }),
        Cmd::Live(a) => live(a),
    }
}

fn with_backend(b: BackendArg, f: impl FnOnce(BackendArg) -> Result<()>) -> Result<()> {
    if b == BackendArg::Mlx {
        archon_mlx::set_cache_limit((1u64 << 30) as usize)?;
    }
    f(b)
}

fn eval_seeds(n: u64) -> Vec<u64> {
    (0..n).map(|i| 1_000_000 + i).collect()
}

fn runtime() -> Result<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build()?)
}

fn engine_config(m: &ModelArgs) -> EngineConfig {
    EngineConfig {
        kv_cache_bytes: (m.kv_cache_gib * (1u64 << 30) as f64) as usize,
        max_num_seqs: m.max_num_seqs,
        max_batched_tokens: m.max_batched_tokens,
        ..EngineConfig::default()
    }
}

fn prompter(m: &ModelArgs, dir: &Path) -> Result<Arc<Prompter>> {
    let processor = Arc::new(archon_models::load_processor(dir, &ProcessorOptions::default())?);
    let config = PromptConfig { frame: m.frame(), max_prompt_tokens: m.max_prompt_tokens, ..PromptConfig::default() };
    Ok(Arc::new(Prompter::new(processor, config)))
}

fn sampling(temperature: f32, max_tokens: usize) -> SamplingParams {
    SamplingParams { temperature, max_tokens, ..SamplingParams::default() }
}

/// An inference engine on `B`, serving `--adapter` if given.
fn serving_engine<B: Backend>(m: &ModelArgs, dir: &Path) -> Result<EngineHandle> {
    if m.backend == BackendArg::Mlx {
        archon_mlx::set_cache_limit((m.mlx_cache_gib * (1u64 << 30) as f64) as usize)?;
    }
    let (d, opts) = (dir.to_path_buf(), LoadOptions { dtype: DType::BF16 });
    let engine = EngineHandle::spawn::<B, _>(engine_config(m), move || {
        archon_models::load::<B>(&d, &opts).map(|m| Arc::from(m) as Arc<dyn Model<B>>)
    })?;
    if let Some(adapter) = m.adapter.clone() {
        let version = Trainer::<B>::saved_version(&adapter).unwrap_or(1);
        engine
            .job(move |e: &mut Engine<B>| -> archon_core::Result<()> {
                let sites = e.model().adapter_sites();
                let lora = Lora::<B>::load_peft(&adapter, &sites)?.cast(e.model().spec().dtype)?;
                e.set_adapter(Some(Arc::new(lora)), version)
            })
            .blocking_wait()??;
    }
    Ok(engine)
}

fn print_summary(label: &str, s: &std::collections::BTreeMap<String, f64>) {
    let g = |k: &str| s.get(k).copied().unwrap_or(0.0);
    println!(
        "{label}: placement {:.2}  top4 {:.2}  win {:.2}  decisions/game {:.1}  invalid {:.3}  latency p50 {:.0} ms p95 {:.0} ms",
        g("placement"),
        g("top4"),
        g("win"),
        g("decisions"),
        g("invalid_rate"),
        g("latency_p50_ms"),
        g("latency_p95_ms")
    );
}

/// Scripted matches (no engine).
fn scripted(policy: PolicyArg, game: &mut dyn Game, rng: &mut SplitMix64) -> Result<(Option<u8>, usize, f64)> {
    let (mut steps, mut n) = (Vec::new(), 0);
    while let Some(obs) = game.observe()? {
        let action = match policy {
            PolicyArg::Greedy => baseline::greedy(&obs),
            PolicyArg::Random => baseline::random(&obs, rng),
            PolicyArg::Passive => baseline::passive(&obs),
            PolicyArg::Model => unreachable!(),
        };
        steps.push(game.act(&action)?);
        n += 1;
    }
    let returns = compute_step_rewards(&steps, game.placement(), &game.combat_deltas(), &RewardConfig::default())?;
    Ok((game.placement(), n, returns.first().copied().unwrap_or(0.0)))
}

fn sim(a: SimArgs) -> Result<()> {
    let seeds: Vec<u64> = (a.seed..a.seed + a.games).collect();
    if a.policy != PolicyArg::Model {
        let mut rows = Vec::new();
        for &seed in &seeds {
            let mut game =
                SimGame::new(SimGameConfig { sim: SimConfig { seed, ..a.sim.config(None).sim }, ..a.sim.config(None) });
            let (placement, decisions, ret) = scripted(a.policy, &mut game, &mut SplitMix64::new(seed))?;
            rows.push(json!({"seed": seed, "placement": placement, "decisions": decisions, "return0": ret}));
        }
        let placements: Vec<f64> = rows.iter().filter_map(|r| r["placement"].as_f64()).collect();
        let mean = placements.iter().sum::<f64>() / placements.len().max(1) as f64;
        let top4 = placements.iter().filter(|&&p| p <= 4.0).count() as f64 / rows.len() as f64;
        println!("{:?} over {} matches: placement {mean:.2}  top4 {top4:.2}", a.policy, rows.len());
        return write_rows(a.out.as_deref(), &rows);
    }
    with_backend(a.model.backend, |b| match b {
        BackendArg::Mlx => sim_model::<Mlx>(&a, seeds),
        BackendArg::Reference => sim_model::<Reference>(&a, seeds),
    })
}

fn episode_row(seed: u64, e: &Episode) -> serde_json::Value {
    let latency: Vec<f64> = e.decisions.iter().map(|d| d.latency_s).collect();
    json!({
        "seed": seed, "placement": e.placement, "decisions": e.decisions.len(),
        "invalid": e.decisions.iter().filter(|d| d.invalid).count(), "seconds": e.seconds,
        "latency_s": latency,
        "actions": e.decisions.iter().map(|d| &d.action.label).collect::<Vec<_>>(),
        "first_text": e.decisions.first().map(|d| d.text.clone()),
    })
}

fn write_rows(out: Option<&Path>, rows: &[serde_json::Value]) -> Result<()> {
    if let Some(out) = out {
        if let Some(dir) = out.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let body: String = rows.iter().map(|r| r.to_string() + "\n").collect();
        std::fs::write(out, body)?;
    }
    Ok(())
}

fn sim_model<B: Backend>(a: &SimArgs, seeds: Vec<u64>) -> Result<()> {
    let dir = archon_models::checkpoint::resolve(&a.model.model)?;
    let engine = serving_engine::<B>(&a.model, &dir)?;
    let policy = Policy::new(prompter(&a.model, &dir)?, sampling(a.temperature, a.model.max_tokens));
    let eval = SkydiveEval {
        games: Arc::new(SimFactory(a.sim.config(a.model.frame()))),
        policy,
        seeds: seeds.clone(),
        concurrency: a.concurrency,
        examples: 0,
    };
    let t0 = std::time::Instant::now();
    let episodes = runtime()?.block_on(eval.episodes(&engine))?;
    let s = summarize(&episodes);
    print_summary(&format!("model over {} matches ({:.0} s)", episodes.len(), t0.elapsed().as_secs_f64()), &s);
    let rows: Vec<_> = seeds.iter().zip(&episodes).map(|(&s, e)| episode_row(s, e)).collect();
    write_rows(a.out.as_deref(), &rows)
}

fn replay(a: ReplayArgs) -> Result<()> {
    let game = ReplayGame::from_path(&a.log, a.player.as_deref())?.with_frame_size(a.model.frame());
    if a.policy != PolicyArg::Model {
        let mut game = game;
        let mut n = 0;
        while let Some(obs) = game.observe()? {
            let action = baseline::greedy(&obs);
            println!(
                "turn {:>2} gold {:>2} [{} actions] -> {}",
                obs.state.turn,
                obs.state.gold,
                obs.actions.len(),
                action.label
            );
            game.act(&action)?;
            n += 1;
        }
        println!("{n} decisions, placement {:?}", game.placement());
        return Ok(());
    }
    with_backend(a.model.backend, |b| match b {
        BackendArg::Mlx => replay_model::<Mlx>(&a, game),
        BackendArg::Reference => replay_model::<Reference>(&a, game),
    })
}

fn replay_model<B: Backend>(a: &ReplayArgs, game: ReplayGame) -> Result<()> {
    let dir = archon_models::checkpoint::resolve(&a.model.model)?;
    let engine = serving_engine::<B>(&a.model, &dir)?;
    let policy = Policy::new(prompter(&a.model, &dir)?, SamplingParams::greedy(a.model.max_tokens));
    let e = runtime()?.block_on(play(&engine, &policy, Box::new(game), 0))?.context("aborted")?;
    for (d, s) in e.decisions.iter().zip(&e.steps) {
        println!(
            "turn {:>2} {:>5} ms {:>4}+{:<3} tok {}{}\n    {}",
            s.turn,
            (d.latency_s * 1e3).round(),
            d.prompt.len(),
            d.tokens.len(),
            d.action.label,
            if d.invalid { " (invalid → fallback)" } else { "" },
            d.text.replace('\n', " ")
        );
    }
    print_summary("replay", &summarize(std::slice::from_ref(&e)));
    Ok(())
}

/// Online RL: `games` supplies matches, `eval` seeds (simulated) or none.
fn train<B: Backend>(m: &ModelArgs, rl: &RlOpts, games: Arc<dyn GameFactory>, eval: Option<Vec<u64>>) -> Result<()> {
    if m.backend == BackendArg::Mlx {
        archon_mlx::set_cache_limit((m.mlx_cache_gib * (1u64 << 30) as f64) as usize)?;
    }
    let dir = archon_models::checkpoint::resolve(&m.model)?;
    let prompter = prompter(m, &dir)?;
    let env = Arc::new(SkydiveEnv {
        games: games.clone(),
        policy: Policy::new(prompter.clone(), sampling(rl.temperature, m.max_tokens)),
        games_per_group: rl.games_per_group,
        reward: RewardConfig::default(),
    });
    let evaluator = eval.map(|seeds| {
        Arc::new(SkydiveEval {
            games,
            policy: Policy::new(prompter.clone(), SamplingParams::greedy(m.max_tokens)),
            seeds,
            concurrency: m.max_num_seqs,
            examples: 6,
        }) as Arc<dyn Evaluator>
    });
    let (d, opts) = (dir.clone(), LoadOptions { dtype: DType::BF16 });
    let engine = EngineHandle::spawn::<Grad<B>, _>(engine_config(m), move || {
        archon_models::load::<Grad<B>>(&d, &opts).map(|m| Arc::from(m) as Arc<dyn Model<Grad<B>>>)
    })?;
    let train_cfg = TrainConfig {
        loss: LossConfig { kind: LossKind::Grpo, kl_coef: rl.kl_coef, ..LossConfig::default() },
        optim: AdamWConfig { lr: rl.lr, ..AdamWConfig::default() },
        temperature: rl.temperature,
        micro_batch_tokens: rl.micro_batch_tokens,
        ..TrainConfig::default()
    };
    let (rank, seed) = (rl.rank, rl.seed);
    let init = move |m: &Arc<dyn Model<Grad<B>>>| {
        let lora = LoraConfig { rank, alpha: 2.0 * rank as f32, ..LoraConfig::default() };
        Trainer::new(m.clone(), Lora::<B>::init(lora, &m.adapter_sites(), seed)?, train_cfg)
    };
    let run = RunConfig {
        steps: rl.steps,
        groups_per_step: rl.groups_per_step,
        max_offpolicyness: rl.max_offpolicyness,
        max_inflight: rl.groups_per_step * (rl.max_offpolicyness as usize + 1),
        train_max_wait_s: None,
        truncation: Truncation::Keep,
        eval_every: rl.eval_every,
        save_every: rl.save_every,
        seed: rl.seed,
        out: Some(rl.out.clone()),
        record_trajectories: true,
        record_media: false,
        log: true,
    };
    std::fs::create_dir_all(&rl.out)?;
    let device = archon_mlx::device_info().ok().map(|d| format!("{} ({})", d.name, d.architecture));
    let meta = json!({
        "model": m.model, "backend": format!("{:?}", m.backend), "device": device, "frame": m.frame(),
        "max_tokens": m.max_tokens, "games_per_group": rl.games_per_group, "groups_per_step": rl.groups_per_step,
        "temperature": rl.temperature, "lr": rl.lr, "rank": rl.rank, "kl_coef": rl.kl_coef,
        "max_offpolicyness": rl.max_offpolicyness, "reward": format!("{:?}", RewardConfig::default()),
    });
    std::fs::write(rl.out.join("run.json"), serde_json::to_string_pretty(&meta)? + "\n")?;
    let summary = runtime()?.block_on(archon_rl::run::<B, _>(engine, init, env, evaluator, run))?;
    let curve: Vec<String> = summary
        .evals
        .iter()
        .map(|e| e.info.get("placement").map_or_else(|| "-".into(), |p| format!("v{} {p:.2}", e.version)))
        .collect();
    eprintln!(
        "done: {} updates in {:.0}s; eval placement {}",
        summary.steps.len(),
        summary.seconds,
        curve.join(" -> ")
    );
    Ok(())
}

/// Live matches: the newest Power.log at each match start.
struct LiveFactory {
    log: Option<PathBuf>,
    player: Option<String>,
    region: mini_skydive::live::Region,
    frame: Option<(u32, u32)>,
    dry_run: bool,
}

impl GameFactory for LiveFactory {
    fn make(&self, seed: u64, _slot: usize) -> mini_skydive::Result<Box<dyn Game>> {
        let log = discover_power_log(self.log.as_deref())
            .ok_or_else(|| mini_skydive::Error::Capture("no Power.log found (enable it in log.config)".into()))?;
        let frames: Box<dyn FrameSource> = match (self.frame, self.dry_run) {
            (None, _) => Box::new(mini_skydive::live::NoFrames),
            (Some((w, h)), true) => Box::new(RenderedFrames(w, h)),
            (Some(fit), false) => Box::new(ScreenCapture::new(Some(self.region), fit)),
        };
        let executor: Box<dyn Executor> = if self.dry_run {
            Box::new(DryRunExecutor::new(self.region.geometry()))
        } else {
            Box::new(CgEventExecutor::new(self.region.geometry(), seed))
        };
        eprintln!("waiting for a match in {}", log.display());
        Ok(Box::new(LiveGame::new(
            Box::new(FileTail::open(log, true)),
            frames,
            executor,
            LiveConfig::default(),
            self.player.as_deref(),
        )))
    }

    fn concurrent(&self) -> bool {
        false
    }
}

fn live(a: LiveArgs) -> Result<()> {
    let p = preflight();
    let log = discover_power_log(a.log.as_deref());
    if a.check {
        println!("post events (Accessibility): {}", p.post_events);
        println!("screen capture (Screen Recording): {}", p.screen_capture);
        println!("main display: {:?}", p.display);
        println!("Power.log: {}", log.as_ref().map_or("not found".into(), |l| l.display().to_string()));
        return Ok(());
    }
    if !(a.dry_run || p.post_events && p.screen_capture) {
        bail!(
            "live play needs Accessibility and Screen Recording for this binary (see `live --check`), or use --dry-run"
        );
    }
    let factory = Arc::new(LiveFactory {
        log: a.log.clone(),
        player: a.player.clone(),
        region: a.region.unwrap_or(p.display),
        frame: a.model.frame(),
        dry_run: a.dry_run,
    });
    if a.train {
        let out = a.out.clone().context("--train needs --out")?;
        let rl = RlOpts {
            steps: a.steps.unwrap_or(u64::MAX),
            games_per_group: 4,
            groups_per_step: 1,
            // η = 0: the update runs between matches (the next match waits for
            // it), so training micro-batches never delay a live decision.
            max_offpolicyness: 0,
            temperature: 1.0,
            lr: 2e-5,
            kl_coef: 0.0,
            rank: 16,
            micro_batch_tokens: 4096,
            eval_every: 0,
            save_every: 1,
            seed: 0,
            out,
        };
        return with_backend(a.model.backend, |b| match b {
            BackendArg::Mlx => train::<Mlx>(&a.model, &rl, factory, None),
            BackendArg::Reference => train::<Reference>(&a.model, &rl, factory, None),
        });
    }
    with_backend(a.model.backend, |b| match b {
        BackendArg::Mlx => live_play::<Mlx>(&a, factory),
        BackendArg::Reference => live_play::<Reference>(&a, factory),
    })
}

fn live_play<B: Backend>(a: &LiveArgs, factory: Arc<LiveFactory>) -> Result<()> {
    let dir = archon_models::checkpoint::resolve(&a.model.model)?;
    let engine = serving_engine::<B>(&a.model, &dir)?;
    let policy = Policy::new(prompter(&a.model, &dir)?, SamplingParams::greedy(a.model.max_tokens));
    let rt = runtime()?;
    for k in 0..a.games {
        let game = factory.make(k as u64, 0)?;
        let e = rt.block_on(play(&engine, &policy, game, k as u64))?.context("aborted")?;
        print_summary(&format!("match {k}: placement {:?}", e.placement), &summarize(std::slice::from_ref(&e)));
    }
    Ok(())
}
