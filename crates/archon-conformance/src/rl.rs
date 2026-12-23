//! The rl suite: the RL runtime on a fixture, end to end through the engine
//! handle (rollouts, buffer, idle-job training, adapter swaps).
//!
//! * contracts (model-free): the buffer's off-policy filter at consumption
//!   and the truncation policy (v0.2's S5 cases).
//! * sync (η = 0): every trained token was sampled by the version being
//!   trained, and the trainer's logprobs equal the engine's (bit for bit on
//!   an exact backend) — the on-policy theorem at system level.
//! * reproducible (exact backends): two runs with one seed write identical
//!   trajectories and adapters.
//! * async (η = 1): rollouts overlap training, and no consumed group lags
//!   more than η versions; token versions never decrease within a
//!   trajectory.
//! * learning: a toy verifiable reward rises.
//! * replay: the trajectory log round-trips with its media.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use archon_core::{Backend, Model, Result};
use archon_engine::{EngineConfig, EngineHandle, SamplingParams, TokenOutput};
use archon_rl::{
    Buffer, Environment, Finish, Group, RunConfig, RunSummary, Scored, SingleTurn, Task, Trajectory, Truncation,
    load_trajectories,
};
use archon_train::loss::{LossConfig, LossKind};
use archon_train::{AdamWConfig, Grad, Lora, TrainConfig, Trainer};

use crate::grad::{fixture_samples, test_lora_config};
use crate::model::{Manifest, load_fixture};
use crate::{Report, Tol};

const TEMPERATURE: f32 = 0.8;
const GROUP: usize = 4;

#[derive(Clone, Debug)]
pub struct Settings {
    /// The backend is batch invariant: logprob equality and reproducibility
    /// are exact.
    pub exact: bool,
    /// Updates per run.
    pub steps: u64,
    /// Tokens sampled per completion.
    pub max_new: usize,
}

impl Settings {
    pub fn new(exact: bool) -> Self {
        Self { exact, steps: 8, max_new: 6 }
    }
}

const EXACT: Tol = Tol::new(0.0, 0.0);

fn check(report: &mut Report, name: String, ok: bool, why: &str) {
    if ok {
        report.pass(name, 0.0, EXACT);
    } else {
        report.fail(name, f32::INFINITY, EXACT, why);
    }
}

/// The model-free contracts (also run by [`check_fixture`]).
pub fn check_contracts() -> Report {
    let mut report = Report::new("rl contracts");
    contracts(&mut report);
    report
}

fn contracts(report: &mut Report) {
    let traj = |version: u64, finish: Finish| {
        let t = TokenOutput { id: 2, logprob: -0.5, top: vec![], policy_version: version };
        let mut t = Trajectory::sampled("t".into(), "t".into(), "g".into(), vec![1], vec![], &[t], finish);
        t.reward = 1.0;
        t
    };
    // v0.2: versions 0..=4 queued, the trainer at 3.
    for max in [0u64, 2] {
        let buffer = Buffer::new();
        for v in 0..5 {
            buffer.put(Group { index: v, trajectories: vec![traj(v, Finish::Stop)] });
        }
        let want: Vec<u64> = (0..5u64).filter(|&v| v <= 3 && 3 - v <= max).collect();
        let got = buffer.try_take(5, 3, max);
        let got: Vec<u64> = got.groups.iter().map(|g| g.index).collect();
        check(
            report,
            format!("buffer: η={max} keeps versions {want:?} at trainer version 3"),
            got == want,
            &format!("kept {got:?}"),
        );
    }
    for (finish, policy, want) in [
        (Finish::Length, Truncation::ZeroReward, 0.0),
        (Finish::Stop, Truncation::ZeroReward, 1.0),
        (Finish::Length, Truncation::Keep, 1.0),
    ] {
        let mut t = traj(0, finish);
        t.apply_truncation(policy);
        check(
            report,
            format!("truncation: {finish:?} under {policy:?} -> reward {want}"),
            t.reward == want,
            &format!("reward {}", t.reward),
        );
    }
}

struct Fixture {
    dir: PathBuf,
    tasks: Vec<Task>,
}

/// The toy task: every prompt of the fixture; the reward is the fraction of
/// even completion token ids.
fn env(f: &Fixture, max_new: usize) -> Arc<dyn Environment> {
    Arc::new(SingleTurn {
        tasks: Arc::new(f.tasks.clone()),
        reward: Arc::new(move |_: &str, text: &str| {
            let ids: Vec<u32> = text.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            let low = ids.iter().filter(|&&t| t % 2 == 0).count() as f64;
            Scored { reward: low / ids.len().max(1) as f64, info: Default::default() }
        }),
        decode: Arc::new(|ids: &[u32]| ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")),
        group_size: GROUP,
        sampling: SamplingParams {
            temperature: TEMPERATURE,
            max_tokens: max_new,
            ignore_eos: true,
            ..SamplingParams::default()
        },
    })
}

/// Per process, family and backend, so suites in one test binary run in parallel.
fn run_dir<B: Backend>(family: &str, name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("archon-rl-{}-{family}-{}-{name}", std::process::id(), B::NAME))
}

/// One run of `steps` updates on a fresh engine.
fn run<B: Backend>(f: &Fixture, s: &Settings, eta: u64, groups: usize, out: &Path) -> Result<RunSummary> {
    let _ = std::fs::remove_dir_all(out);
    let dir = f.dir.clone();
    let cfg = EngineConfig { block_size: 4, num_blocks: Some(512), max_batched_tokens: 64, ..EngineConfig::default() };
    let engine = EngineHandle::spawn::<Grad<B>, _>(cfg, move || {
        load_fixture::<Grad<B>>(&dir).map(|(_, m)| Arc::from(m) as Arc<dyn Model<Grad<B>>>)
    })?;
    let train = TrainConfig {
        loss: LossConfig { kind: LossKind::Grpo, kl_coef: 0.0, ..LossConfig::default() },
        optim: AdamWConfig { lr: 2e-2, ..AdamWConfig::default() },
        temperature: TEMPERATURE,
        ..TrainConfig::default()
    };
    let init = move |m: &Arc<dyn Model<Grad<B>>>| {
        Trainer::new(m.clone(), Lora::<B>::init_with(test_lora_config(), &m.adapter_sites(), 5, 0.05)?, train)
    };
    let cfg = RunConfig {
        steps: s.steps,
        groups_per_step: groups,
        max_offpolicyness: eta,
        max_inflight: groups * (eta as usize + 1),
        truncation: Truncation::Keep,
        seed: 7,
        out: Some(out.to_path_buf()),
        ..RunConfig::default()
    };
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(archon_rl::run::<B, _>(engine, init, env(f, s.max_new), None, cfg))
}

fn files(dir: &Path) -> Result<Vec<(String, Vec<u8>)>> {
    let mut out: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .map(|e| Ok((e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path())?)))
        .collect::<Result<_>>()?;
    out.sort();
    Ok(out)
}

/// Run the rl suite on the fixture in `dir`.
pub fn check_fixture<B: Backend>(dir: impl AsRef<Path>, settings: &Settings) -> Result<Report> {
    let dir = dir.as_ref();
    let manifest = Manifest::read(dir)?;
    manifest.verify(dir)?;
    let tasks = fixture_samples(dir, &manifest)?
        .into_iter()
        .map(|(name, s)| Task {
            id: name,
            prompt: s.tokens[..s.prompt_len].to_vec(),
            media: s.media,
            answer: String::new(),
        })
        .collect();
    let mut report = Report::new(format!("rl {} on {}", manifest.family, B::NAME));
    contracts(&mut report);
    let f = Fixture { dir: dir.to_path_buf(), tasks };
    let tol = if settings.exact { EXACT } else { Tol::new(2e-3, 0.0) };

    // Sync.
    let a = run_dir::<B>(&manifest.family, "sync-a");
    let sync = run::<B>(&f, settings, 0, 2, &a)?;
    let log = load_trajectories(&a)?;
    let want = settings.steps as usize * 2 * GROUP;
    check(&mut report, format!("replay: {want} trajectories with media"), log.len() == want, &format!("{}", log.len()));
    let off: usize = log.iter().map(|(step, t)| t.versions.iter().filter(|&&v| Some(v) != *step).count()).sum();
    check(
        &mut report,
        "sync: every trained token sampled by the version being trained".into(),
        off == 0,
        &format!("{off} tokens from another version"),
    );
    let drift: Vec<f32> = sync.steps.iter().map(|m| m.train.behavior_max.unwrap_or(f64::NAN) as f32).collect();
    report.compare("sync: trainer logprobs vs behavior, per step", &drift, &vec![0.0; drift.len()], tol);
    let discarded: usize = sync.steps.iter().map(|m| m.discarded_groups).sum();
    check(&mut report, "sync: nothing discarded".into(), discarded == 0, &format!("{discarded} groups"));
    let rewards: Vec<f64> = sync.steps.iter().map(|m| m.reward_mean).collect();
    let half = rewards.len() / 2;
    let (first, last) = (
        rewards[..half].iter().sum::<f64>() / half as f64,
        rewards[half..].iter().sum::<f64>() / (rewards.len() - half) as f64,
    );
    check(
        &mut report,
        format!("learning: toy reward {first:.3} -> {last:.3}"),
        last > first,
        &format!("per step {rewards:.3?}"),
    );

    // Reproducible.
    if settings.exact {
        let b = run_dir::<B>(&manifest.family, "sync-b");
        run::<B>(&f, settings, 0, 2, &b)?;
        // Metrics carry timings; the log, media and adapter must not differ.
        for (name, sub, only) in
            [("trajectory log", "", Some("trajectories.jsonl")), ("media", "media", None), ("adapter", "adapter", None)]
        {
            let pick = |dir: &Path| -> Result<Vec<(String, Vec<u8>)>> {
                Ok(files(&dir.join(sub))?.into_iter().filter(|(n, _)| only.is_none_or(|o| n == o)).collect())
            };
            let (x, y) = (pick(&a)?, pick(&b)?);
            check(&mut report, format!("reproducible: same seed, same {name}"), !x.is_empty() && x == y, "runs differ");
        }
        let _ = std::fs::remove_dir_all(&b);
    }
    let _ = std::fs::remove_dir_all(&a);

    // Async.
    let c = run_dir::<B>(&manifest.family, "async");
    let eta = 1;
    let asynch = run::<B>(&f, settings, eta, 2, &c)?;
    let log = load_trajectories(&c)?;
    let lag = asynch.steps.iter().map(|m| m.head_gap_max).max().unwrap_or(0);
    let mixed: usize = asynch.steps.iter().map(|m| m.mixed_version).sum();
    let discarded: usize = asynch.steps.iter().map(|m| m.discarded_groups).sum();
    check(
        &mut report,
        format!("async: consumed lag ≤ η={eta} (max {lag}, {mixed} partial rollouts, {discarded} groups discarded)"),
        lag <= eta,
        &format!("lag {lag}"),
    );
    check(&mut report, "async: rollouts overlap training (some group one version late)".into(), lag >= 1, "lag 0");
    let backwards = log.iter().filter(|(_, t)| t.versions.windows(2).any(|w| w[1] < w[0])).count();
    check(
        &mut report,
        "async: token versions never decrease within a trajectory".into(),
        backwards == 0,
        &format!("{backwards} trajectories"),
    );
    let _ = std::fs::remove_dir_all(&c);
    Ok(report)
}
