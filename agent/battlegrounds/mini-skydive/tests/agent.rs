//! The model agent on the archon engine (reference backend, tiny Qwen3-VL
//! fixture, a stub decoder so decisions are a deterministic function of the
//! sampled ids) and the live game against the replay environment.

use std::io::Write;
use std::sync::Arc;
use std::time::Duration;

use archon_conformance::fixture_dir;
use archon_conformance::grad::test_lora_config;
use archon_conformance::model::load_fixture;
use archon_core::{Backend, Model};
use archon_engine::{EngineConfig, EngineHandle, SamplingParams};
use archon_models::ProcessorOptions;
use archon_reference::Reference;
use archon_rl::{RunConfig, Truncation};
use archon_train::{AdamWConfig, Grad, Lora, LossConfig, LossKind, TrainConfig, Trainer};
use mini_skydive::agent::{
    GameFactory, Policy, PromptConfig, Prompter, SimFactory, SkydiveEnv, SkydiveEval, group_trajectories, play,
    summarize,
};
use mini_skydive::live::{FileTail, LineSource, LiveConfig, LiveGame, NoFrames, ScriptedLines};
use mini_skydive::reward::turn_bucket;
use mini_skydive::{
    BoardGeometry, DryRunExecutor, Game, LegalAction, ReplayGame, RewardConfig, SimConfig, SimGameConfig, StepOutcome,
    baseline, compute_step_rewards,
};

const SYNTHETIC_LOG: &str = include_str!("../replay/synthetic-power.log");
const DISCOVER_LOG: &str = include_str!("../replay/discover-choices.log");

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap()
}

fn engine_config() -> EngineConfig {
    EngineConfig { block_size: 4, num_blocks: Some(4096), max_batched_tokens: 512, ..EngineConfig::default() }
}

fn engine<B: Backend>() -> EngineHandle {
    let dir = fixture_dir("tiny-qwen3-vl");
    EngineHandle::spawn::<B, _>(engine_config(), move || {
        load_fixture::<B>(&dir).map(|(_, m)| Arc::from(m) as Arc<dyn Model<B>>)
    })
    .unwrap()
}

/// Short prompts (the fixture's byte-level vocabulary spends a token per
/// character) with a small key frame.
fn prompter() -> Arc<Prompter> {
    let processor = archon_models::load_processor(fixture_dir("tiny-qwen3-vl"), &ProcessorOptions::default()).unwrap();
    let config = PromptConfig {
        system: "Pick one action.".into(),
        frame: Some((64, 48)),
        max_prompt_tokens: 320,
        playbook: Vec::new(),
    };
    Arc::new(Prompter::new(Arc::new(processor), config))
}

/// Decisions from the sampled ids: `<action>(sum % 4)</action>` (indices
/// past the menu fall back to END_TURN as invalid).
fn policy(temperature: f32) -> Policy {
    let mut p = Policy::new(
        prompter(),
        SamplingParams { temperature, max_tokens: 4, ignore_eos: true, ..SamplingParams::default() },
    );
    p.decode = Arc::new(|ids: &[u32]| format!("<action>{}</action>", ids.iter().sum::<u32>() % 4));
    p
}

fn sim_games() -> Arc<dyn GameFactory> {
    Arc::new(SimFactory(SimGameConfig {
        sim: SimConfig { seed: 0, max_turns: 2, opponents: 7 },
        frame_size: Some((128, 72)),
        max_steps_per_turn: 3,
        max_total_steps: 10,
    }))
}

#[test]
fn model_play_is_seeded_and_credits_v02_rewards() {
    let (rt, engine, policy, games) = (runtime(), engine::<Reference>(), policy(1.0), sim_games());
    let one = |seed: u64| rt.block_on(play(&engine, &policy, games.make(11, 0).unwrap(), seed)).unwrap().unwrap();
    let (a, b, c) = (one(5), one(5), one(6));
    let ids = |e: &mini_skydive::agent::Episode| -> Vec<Vec<u32>> {
        e.decisions.iter().map(|d| d.tokens.iter().map(|t| t.id).collect()).collect()
    };
    assert!(!a.decisions.is_empty());
    assert_eq!(ids(&a), ids(&b), "same game and sampling seed: same completions");
    assert_eq!(a.placement, b.placement);
    assert_ne!(ids(&a), ids(&c), "another sampling seed samples differently");
    for d in &a.decisions {
        assert_eq!(d.media.len(), 1, "every prompt carries the key frame");
        assert_eq!(d.tokens.len(), 4);
        assert!(d.action.action_id < 4 || d.invalid);
    }
    assert!(a.placement.is_some() || a.truncated());

    let cfg = RewardConfig::default();
    let returns = compute_step_rewards(&a.steps, a.placement, &a.combat_deltas, &cfg).unwrap();
    assert_eq!(a.returns(&cfg).unwrap(), returns);
    let ts = group_trajectories(3, 11, std::slice::from_ref(&a), &cfg).unwrap();
    assert_eq!(ts.len(), a.decisions.len());
    for ((t, (d, s)), g) in ts.iter().zip(a.decisions.iter().zip(&a.steps)).zip(&returns) {
        assert_eq!(t.group, format!("bg:{}", turn_bucket(s.turn)));
        assert_eq!(t.reward, *g);
        assert_eq!(t.advantage, None, "the trainer normalizes per turn bucket");
        assert_eq!(&t.tokens[..t.prompt_len], &d.prompt[..]);
        assert_eq!(t.tokens.len(), d.prompt.len() + d.tokens.len());
        assert_eq!(t.info["invalid"], f64::from(u8::from(d.invalid)));
        assert_eq!(t.info["placement"], a.placement.map_or(0.0, f64::from));
    }

    let s = summarize(&[a.clone(), b]);
    assert_eq!(s["decisions"], a.decisions.len() as f64);
    assert!(s["latency_p50_ms"] > 0.0 && s["latency_p95_ms"] >= s["latency_p50_ms"]);
}

#[test]
fn skydive_env_trains_online_and_hot_swaps() {
    type B = Reference;
    let dir = fixture_dir("tiny-qwen3-vl");
    let out = std::env::temp_dir().join(format!("mini-skydive-rl-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let engine = EngineHandle::spawn::<Grad<B>, _>(engine_config(), move || {
        load_fixture::<Grad<B>>(&dir).map(|(_, m)| Arc::from(m) as Arc<dyn Model<Grad<B>>>)
    })
    .unwrap();
    let env = Arc::new(SkydiveEnv {
        games: sim_games(),
        policy: policy(1.0),
        games_per_group: 2,
        reward: RewardConfig::default(),
    });
    let eval = Arc::new(SkydiveEval {
        games: sim_games(),
        policy: policy(0.0),
        seeds: vec![1, 2],
        concurrency: 2,
        examples: 2,
    });
    let train = TrainConfig {
        loss: LossConfig { kind: LossKind::Grpo, kl_coef: 0.0, ..LossConfig::default() },
        optim: AdamWConfig { lr: 2e-2, ..AdamWConfig::default() },
        temperature: 1.0,
        ..TrainConfig::default()
    };
    let init = move |m: &Arc<dyn Model<Grad<B>>>| {
        Trainer::new(m.clone(), Lora::<B>::init_with(test_lora_config(), &m.adapter_sites(), 5, 0.05)?, train)
    };
    let cfg = RunConfig {
        steps: 2,
        groups_per_step: 1,
        max_offpolicyness: 1,
        max_inflight: 2,
        truncation: Truncation::Keep,
        eval_every: 2,
        seed: 9,
        out: Some(out.clone()),
        record_trajectories: true,
        ..RunConfig::default()
    };
    let summary = runtime().block_on(archon_rl::run::<B, _>(engine, init, env, Some(eval), cfg)).unwrap();
    assert_eq!(summary.steps.len(), 2);
    assert_eq!(summary.version, 2);
    let (first, last) = (summary.evals.first().unwrap(), summary.evals.last().unwrap());
    assert_eq!((first.version, last.version), (0, 2), "evaluated before training and on the swapped adapter");
    assert_eq!(last.n, 2);
    assert!(last.info.contains_key("latency_p95_ms"));
    for f in ["metrics.jsonl", "evals.jsonl", "trajectories.jsonl"] {
        assert!(out.join(f).is_file(), "{f}");
    }
    let _ = std::fs::remove_dir_all(&out);
}

/// A greedy-scripted match.
struct Run {
    /// Log lines consumed at each decision point (replay only).
    cursors: Vec<usize>,
    actions: Vec<LegalAction>,
    steps: Vec<StepOutcome>,
    placement: Option<u8>,
    rewards: Vec<f64>,
    abandoned: bool,
}

fn greedy_run<G: Game>(game: &mut G, cursor: impl Fn(&G) -> Option<usize>) -> Run {
    let (mut cursors, mut actions, mut steps) = (Vec::new(), Vec::new(), Vec::new());
    while let Some(obs) = game.observe().unwrap() {
        assert!(obs.frame.is_none());
        cursors.extend(cursor(game));
        let a = baseline::greedy(&obs);
        steps.push(game.act(&a).unwrap());
        actions.push(a);
    }
    let rewards =
        compute_step_rewards(&steps, game.placement(), &game.combat_deltas(), &RewardConfig::default()).unwrap();
    Run { cursors, actions, steps, placement: game.placement(), rewards, abandoned: false }
}

fn replay_run(log: &str) -> Run {
    greedy_run(&mut ReplayGame::new(log, None).with_frame_size(None), |g| Some(g.cursor()))
}

fn live_config() -> LiveConfig {
    LiveConfig {
        poll: Duration::from_millis(1),
        quiet: Duration::ZERO,
        redecide: Duration::from_secs(3600),
        deadman: Duration::from_millis(150),
        start_timeout: Duration::from_secs(10),
        max_steps_per_turn: usize::MAX,
    }
}

fn live_run(source: Box<dyn LineSource>, config: LiveConfig) -> Run {
    let executor = Box::new(DryRunExecutor::new(BoardGeometry::default()));
    let mut game = LiveGame::new(source, Box::new(NoFrames), executor, config, None);
    let mut run = greedy_run(&mut game, |_| None);
    run.abandoned = game.abandoned();
    run
}

/// The log as it would arrive live: a burst up to each decision point, the
/// game waiting for the agent in between.
fn bursts(log: &str, cursors: &[usize]) -> Vec<Vec<String>> {
    let lines: Vec<String> = log.lines().map(str::to_string).collect();
    let mut out = Vec::new();
    let mut prev = 0;
    for &c in cursors.iter().chain([&lines.len()]) {
        out.push(lines[prev..c].to_vec());
        prev = c;
    }
    out
}

#[test]
fn live_game_decides_like_the_replay() {
    for (name, log) in [("synthetic", SYNTHETIC_LOG), ("discover", DISCOVER_LOG)] {
        let replay = replay_run(log);
        assert!(!replay.actions.is_empty(), "{name}");
        let live = live_run(Box::new(ScriptedLines::new(bursts(log, &replay.cursors))), live_config());
        assert_eq!(live.actions, replay.actions, "{name}: same decision points, same menus");
        let turns = |r: &Run| r.steps.iter().map(|s| s.turn).collect::<Vec<_>>();
        assert_eq!(turns(&live), turns(&replay), "{name}");
        assert_eq!(live.placement, replay.placement, "{name}");
        assert_eq!(live.rewards, replay.rewards, "{name}: combat attribution matches the replay's");
        assert_eq!(live.abandoned, replay.placement.is_none(), "{name}: a log that stops mid-game is abandoned");
    }
    assert!(replay_run(SYNTHETIC_LOG).placement.is_some(), "the synthetic log plays to the end");
}

#[test]
fn live_game_over_a_growing_file() {
    let replay = replay_run(SYNTHETIC_LOG);
    let path = std::env::temp_dir().join(format!("mini-skydive-tail-{}.log", std::process::id()));
    std::fs::write(&path, "stale line from an earlier match\n").unwrap();
    let chunks = bursts(SYNTHETIC_LOG, &replay.cursors);
    let writer = {
        let path = path.clone();
        std::thread::spawn(move || {
            let mut f = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
            for chunk in chunks {
                let text: String = chunk.iter().map(|l| format!("{l}\n")).collect();
                // Half a burst, a pause mid-line, then the rest: decisions
                // wait for a quiet log, never act on a partial burst.
                let (a, b) = text.as_bytes().split_at(text.len() / 2);
                f.write_all(a).unwrap();
                f.flush().unwrap();
                std::thread::sleep(Duration::from_millis(5));
                f.write_all(b).unwrap();
                f.flush().unwrap();
                std::thread::sleep(Duration::from_millis(80));
            }
        })
    };
    let config = LiveConfig { quiet: Duration::from_millis(40), deadman: Duration::from_secs(5), ..live_config() };
    let live = live_run(Box::new(FileTail::open(&path, true)), config);
    writer.join().unwrap();
    assert_eq!(live.actions, replay.actions);
    assert_eq!(live.placement, replay.placement);
    assert!(!live.abandoned);
    assert_eq!(live.rewards, replay.rewards);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn file_tail_lines_truncation_and_replacement() {
    let dir = std::env::temp_dir().join(format!("mini-skydive-filetail-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("Power.log");
    let _ = std::fs::remove_file(&path);
    let mut tail = FileTail::open(&path, true);
    assert!(tail.poll().unwrap().is_empty(), "missing file: nothing yet");

    std::fs::write(&path, "one\r\ntw").unwrap();
    assert_eq!(tail.poll().unwrap(), ["one"], "CRLF stripped, partial line held");
    let mut f = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
    // "é" split across two writes: never decoded half.
    f.write_all(b"o \xc3").unwrap();
    assert!(tail.poll().unwrap().is_empty());
    f.write_all(b"\xa9\nthree\n").unwrap();
    assert_eq!(tail.poll().unwrap(), ["two é", "three"]);
    assert!(tail.poll().unwrap().is_empty());

    // Truncated in place (the game restarted its log): start over.
    std::fs::write(&path, "new\n").unwrap();
    assert_eq!(tail.poll().unwrap(), ["new"]);

    // Replaced by a new file (rename over): start over even if longer.
    let other = dir.join("next.log");
    std::fs::write(&other, "fresh 1\nfresh 2\n").unwrap();
    std::fs::rename(&other, &path).unwrap();
    assert_eq!(tail.poll().unwrap(), ["fresh 1", "fresh 2"]);

    // Opening at the end skips what is already there.
    let mut late = FileTail::open(&path, true);
    assert!(late.poll().unwrap().is_empty());
    std::fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(b"after\n").unwrap();
    assert_eq!(late.poll().unwrap(), ["after"]);
    let _ = std::fs::remove_dir_all(&dir);
}
