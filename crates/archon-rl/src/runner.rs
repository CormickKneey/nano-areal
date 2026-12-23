//! The train-serve loop on one engine.
//!
//! * Producers: rollouts run as tasks talking to the engine. A rollout
//!   starts only while `consumed + pending < (steps + η + 1) · groups_per_step`
//!   (AReaL's staleness capacity: no group can start more than η versions
//!   before the step that will consume it), `inflight < max_inflight` and
//!   fewer than `steps · groups_per_step` groups have started.
//! * Consumer: takes `groups_per_step` fresh groups ([`Buffer::take`], which
//!   discards off-policy ones), applies the truncation policy, and runs one
//!   policy-gradient step on the engine thread: `begin` as a job, each
//!   micro-batch as an **idle job** (inference first — rollouts and served
//!   requests are never delayed by training, unless `train_max_wait`
//!   elapses), then gradients + AdamW + the adapter swap as one job.
//!   Requests in flight across the swap continue under the new version
//!   (partial rollout; each token records its version).
//! * Evaluation runs between steps, so the policy is pinned meanwhile.
//!
//! With η = 0 the loop is synchronous and on-policy: every trained token
//! was sampled by the version being trained. [`run_with`] adds [`Hooks`]: a
//! stop signal (ends the run after the current step, adapter saved) and a
//! per-step callback, for open-ended runs fed by an external agent.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use archon_core::{Adapter, Backend, Error, Model, Result};
use archon_engine::{Engine, EngineHandle};
use archon_train::{Grad, Sample, StepReport, Trainer};
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;
use tokio::task::JoinSet;

use crate::buffer::{Buffer, BufferStats, Group};
use crate::env::{BoxFuture, Environment, Eval, Evaluator, RolloutCtx};
use crate::store::TrajectoryLog;
use crate::trajectory::{Trajectory, Truncation};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunConfig {
    /// Policy updates to run (`u64::MAX`: until stopped, see [`Hooks`]).
    pub steps: u64,
    /// Advantage groups per update.
    pub groups_per_step: usize,
    /// η: how many versions a group's oldest token may lag the trainer
    /// (0 = synchronous on-policy).
    pub max_offpolicyness: u64,
    /// Rollouts in flight at once.
    pub max_inflight: usize,
    /// Run a training micro-batch after it waited this long for an idle
    /// engine (`None`: only when idle).
    pub train_max_wait_s: Option<f64>,
    pub truncation: Truncation,
    /// Evaluate before every `eval_every`-th step and after the last (0: never).
    pub eval_every: u64,
    /// Save the adapter every `save_every` steps and at the end (0: at the end only).
    pub save_every: u64,
    pub seed: u64,
    /// Run directory: `config.json`, `metrics.jsonl`, `evals.jsonl`,
    /// `trajectories.jsonl` (+ `media/`), `adapter/`.
    pub out: Option<PathBuf>,
    pub record_trajectories: bool,
    /// Also store the trajectories' media (needed to replay them).
    pub record_media: bool,
    /// A progress line per step on stderr.
    pub log: bool,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            steps: 1,
            groups_per_step: 1,
            max_offpolicyness: 0,
            max_inflight: 8,
            train_max_wait_s: None,
            truncation: Truncation::ZeroReward,
            eval_every: 0,
            save_every: 0,
            seed: 0,
            out: None,
            record_trajectories: true,
            record_media: true,
            log: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepMetrics {
    pub step: u64,
    /// Policy version after the update.
    pub version: u64,
    pub groups: usize,
    pub trajectories: usize,
    pub reward_mean: f64,
    pub reward_std: f64,
    /// Means of the trajectories' info entries.
    pub info: BTreeMap<String, f64>,
    pub truncated: usize,
    pub completion_tokens_mean: f64,
    /// Trainer version minus each trajectory's head version.
    pub head_gap_max: u64,
    pub head_gap_mean: f64,
    /// Trajectories sampled by more than one version (partial rollouts).
    pub mixed_version: usize,
    /// Groups discarded as off-policy while taking this step's batch.
    pub discarded_groups: usize,
    /// Waiting for rollouts.
    pub wait_s: f64,
    /// Training, including waits for an idle engine.
    pub train_s: f64,
    pub step_s: f64,
    pub elapsed_s: f64,
    /// Tokens the engine generated during the step (rollouts and evals).
    pub generated_tokens: u64,
    pub train: StepReport,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    pub steps: Vec<StepMetrics>,
    pub evals: Vec<Eval>,
    pub buffer: BufferStats,
    pub version: u64,
    pub seconds: f64,
}

/// A per-step callback ([`Hooks::on_step`]).
pub type OnStep = Box<dyn Fn(&StepMetrics) + Send + Sync>;

/// Optional runner callbacks ([`run_with`]).
#[derive(Default)]
pub struct Hooks {
    /// Resolving ends the run after the current step; the run still
    /// evaluates (if configured), saves the adapter and returns its summary.
    pub stop: Option<BoxFuture<'static, ()>>,
    /// Called after every step with its metrics.
    pub on_step: Option<OnStep>,
}

/// Producer state (see the module docs).
#[derive(Default)]
struct Prod {
    steps: u64,
    version: u64,
    consumed: u64,
    pending: u64,
    inflight: usize,
    next: u64,
    stop: bool,
    error: Option<Error>,
}

struct Shared {
    prod: Mutex<Prod>,
    /// Wakes the producer loop (one waiter: `notify_one` keeps a permit).
    wake: Notify,
    buffer: Buffer,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, Prod> {
        self.prod.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn fail(&self, e: Error) {
        self.lock().error.get_or_insert(e);
        self.buffer.close();
    }

    fn finished(&self, index: u64, r: Result<Option<Vec<Trajectory>>>) {
        let r = r.and_then(|t| {
            t.iter().flatten().try_for_each(Trajectory::validate)?;
            Ok(t)
        });
        let mut p = self.lock();
        p.inflight -= 1;
        match r {
            Ok(Some(trajectories)) if !trajectories.is_empty() => {
                drop(p);
                self.buffer.put(Group { index, trajectories });
            }
            Ok(_) => p.pending -= 1,
            Err(e) => {
                p.pending -= 1;
                drop(p);
                self.fail(e);
            }
        }
        self.wake.notify_one();
    }
}

async fn produce(shared: Arc<Shared>, env: Arc<dyn Environment>, engine: EngineHandle, cfg: RunConfig) {
    let mut tasks = JoinSet::new();
    let per_step = cfg.groups_per_step as u64;
    loop {
        {
            let mut p = shared.lock();
            if p.stop {
                break;
            }
            // Never start a group no step will consume.
            while p.error.is_none()
                && p.next < cfg.steps.saturating_mul(per_step)
                && p.inflight < cfg.max_inflight
                && p.consumed + p.pending < (p.steps + cfg.max_offpolicyness + 1).saturating_mul(per_step)
            {
                let ctx = RolloutCtx { engine: engine.clone(), index: p.next, seed: cfg.seed, version: p.version };
                p.next += 1;
                p.pending += 1;
                p.inflight += 1;
                let (env, shared) = (env.clone(), shared.clone());
                tasks.spawn(async move {
                    let index = ctx.index;
                    let r = env.rollout(ctx).await;
                    shared.finished(index, r);
                });
            }
        }
        tokio::select! {
            _ = shared.wake.notified() => {}
            Some(r) = tasks.join_next() => {
                if let Err(e) = r && e.is_panic() {
                    shared.fail(Error::invalid(format!("rollout panicked: {e}")));
                }
            }
        }
    }
    // Dropping the rollouts drops their request streams: the engine aborts them.
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
}

type G<B> = Grad<B>;

/// One policy-gradient step on the engine thread (see the module docs).
/// The trainer comes back even when the step fails.
async fn train_step<B: Backend>(
    engine: &EngineHandle,
    trainer: Trainer<B>,
    samples: Vec<Sample>,
    max_wait: Option<Duration>,
) -> Result<(Trainer<B>, Result<StepReport>)> {
    let (mut trainer, acc) = engine
        .job::<G<B>, _, _>(move |_| {
            let acc = trainer.begin(samples);
            (trainer, acc)
        })
        .wait()
        .await?;
    let mut acc = match acc {
        Ok(a) => a,
        Err(e) => return Ok((trainer, Err(e))),
    };
    loop {
        let (t, a, more) = engine
            .idle_job::<G<B>, _, _>(max_wait, move |_| {
                let more = trainer.accumulate(&mut acc);
                (trainer, acc, more)
            })
            .wait()
            .await?;
        (trainer, acc) = (t, a);
        match more {
            Ok(true) => {}
            Ok(false) => break,
            Err(e) => return Ok((trainer, Err(e))),
        }
    }
    engine
        .job::<G<B>, _, _>(move |e: &mut Engine<G<B>>| {
            let mut trainer = trainer;
            let r = (|| {
                let report = trainer.apply(trainer.gradients(acc)?)?;
                e.set_adapter(Some(trainer.snapshot()? as Arc<dyn Adapter<G<B>>>), trainer.version())?;
                Ok(report)
            })();
            (trainer, r)
        })
        .wait()
        .await
}

async fn save<B: Backend>(engine: &EngineHandle, trainer: Trainer<B>, dir: PathBuf) -> Result<Trainer<B>> {
    let (trainer, r) = engine
        .job::<G<B>, _, _>(move |_| {
            let r = trainer.save(&dir);
            (trainer, r)
        })
        .wait()
        .await?;
    r.map(|_| trainer)
}

fn append_jsonl(path: &std::path::Path, value: &impl Serialize) -> Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::options().create(true).append(true).open(path)?;
    let mut line = serde_json::to_vec(value)?;
    line.push(b'\n');
    f.write_all(&line)?;
    Ok(())
}

fn mean_std(xs: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let n = xs.clone().count().max(1) as f64;
    let mean = xs.clone().sum::<f64>() / n;
    let var = xs.map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    (mean, var.sqrt())
}

/// Run `cfg.steps` updates: `init` builds the trainer on the engine thread
/// from the engine's model (the engine must serve `Grad<B>`), then the
/// runner swaps its adapter in and loops (see the module docs).
pub async fn run<B, I>(
    engine: EngineHandle,
    init: I,
    env: Arc<dyn Environment>,
    evaluator: Option<Arc<dyn Evaluator>>,
    cfg: RunConfig,
) -> Result<RunSummary>
where
    B: Backend,
    I: FnOnce(&Arc<dyn Model<G<B>>>) -> Result<Trainer<B>> + Send + 'static,
{
    run_with(engine, init, env, evaluator, cfg, Hooks::default()).await
}

/// [`run`] with [`Hooks`].
pub async fn run_with<B, I>(
    engine: EngineHandle,
    init: I,
    env: Arc<dyn Environment>,
    evaluator: Option<Arc<dyn Evaluator>>,
    cfg: RunConfig,
    hooks: Hooks,
) -> Result<RunSummary>
where
    B: Backend,
    I: FnOnce(&Arc<dyn Model<G<B>>>) -> Result<Trainer<B>> + Send + 'static,
{
    if cfg.groups_per_step == 0 || cfg.max_inflight == 0 {
        return Err(Error::invalid("groups_per_step and max_inflight must be positive"));
    }
    if let Some(dir) = &cfg.out {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    }
    let trainer = engine
        .job::<G<B>, _, _>(move |e: &mut Engine<G<B>>| -> Result<Trainer<B>> {
            let t = init(e.model())?;
            e.set_adapter(Some(t.snapshot()? as Arc<dyn Adapter<G<B>>>), t.version())?;
            Ok(t)
        })
        .wait()
        .await??;
    let shared = Arc::new(Shared {
        prod: Mutex::new(Prod { version: trainer.version(), ..Prod::default() }),
        wake: Notify::new(),
        buffer: Buffer::new(),
    });
    let producer = tokio::spawn(produce(shared.clone(), env, engine.clone(), cfg.clone()));
    let out = Loop { engine: &engine, shared: &shared, evaluator, cfg: &cfg }.run(trainer, hooks).await;
    shared.lock().stop = true;
    shared.wake.notify_one();
    let _ = producer.await;
    let (mut summary, trainer) = out?;
    summary.buffer = shared.buffer.stats();
    if let Some(dir) = &cfg.out {
        save(&engine, trainer, dir.join("adapter")).await?;
    }
    Ok(summary)
}

struct Loop<'a> {
    engine: &'a EngineHandle,
    shared: &'a Arc<Shared>,
    evaluator: Option<Arc<dyn Evaluator>>,
    cfg: &'a RunConfig,
}

impl Loop<'_> {
    async fn eval(&self, version: u64, summary: &mut RunSummary) -> Result<()> {
        let Some(ev) = &self.evaluator else { return Ok(()) };
        let mut e = ev.evaluate(self.engine).await?;
        e.version = version;
        if self.cfg.log {
            let info: Vec<String> = e.info.iter().map(|(k, v)| format!("{k} {v:.3}")).collect();
            eprintln!(
                "eval v{version}: reward {:.3} over {} ({}) in {:.1}s",
                e.reward,
                e.n,
                info.join(", "),
                e.seconds
            );
        }
        if let Some(dir) = &self.cfg.out {
            append_jsonl(&dir.join("evals.jsonl"), &e)?;
        }
        summary.evals.push(e);
        Ok(())
    }

    async fn run<B: Backend>(&self, mut trainer: Trainer<B>, hooks: Hooks) -> Result<(RunSummary, Trainer<B>)> {
        let cfg = self.cfg;
        let mut stop = hooks.stop.unwrap_or_else(|| Box::pin(std::future::pending()));
        let total = if cfg.steps == u64::MAX { String::new() } else { format!("/{}", cfg.steps) };
        let t_start = Instant::now();
        let mut summary = RunSummary {
            steps: vec![],
            evals: vec![],
            buffer: BufferStats::default(),
            version: trainer.version(),
            seconds: 0.0,
        };
        let mut log = match (&cfg.out, cfg.record_trajectories) {
            (Some(dir), true) => Some(TrajectoryLog::open(dir)?),
            _ => None,
        };
        let max_wait = cfg.train_max_wait_s.map(Duration::from_secs_f64);
        for step in 0..cfg.steps {
            let version = trainer.version();
            if cfg.eval_every > 0 && step % cfg.eval_every == 0 {
                self.eval(version, &mut summary).await?;
            }
            let t0 = Instant::now();
            let generated0 = self.engine.stats().generated_tokens;
            let taken = tokio::select! {
                biased;
                () = &mut stop => break,
                t = self.shared.buffer.take(cfg.groups_per_step, version, cfg.max_offpolicyness) => t,
            };
            {
                let mut p = self.shared.lock();
                p.pending -= (taken.groups.len() + taken.discarded.len()) as u64;
                p.consumed += taken.groups.len() as u64;
                if let Some(e) = p.error.take() {
                    return Err(e);
                }
            }
            self.shared.wake.notify_one();
            if taken.groups.len() < cfg.groups_per_step {
                return Err(Error::invalid("rollouts stopped before the step had its groups"));
            }
            let wait_s = t0.elapsed().as_secs_f64();
            let mut groups = taken.groups;
            groups.sort_by_key(|g| g.index);
            let n_groups = groups.len();
            let mut trajectories: Vec<Trajectory> = groups.into_iter().flat_map(|g| g.trajectories).collect();
            let truncated = trajectories.iter_mut().map(|t| t.apply_truncation(cfg.truncation)).filter(|&t| t).count();
            let samples = trajectories.iter().map(Trajectory::to_sample).collect();

            let t1 = Instant::now();
            let (t, report) = train_step(self.engine, trainer, samples, max_wait).await?;
            trainer = t;
            let report = report?;
            let train_s = t1.elapsed().as_secs_f64();
            {
                let mut p = self.shared.lock();
                p.version = trainer.version();
                p.steps += 1;
            }
            self.shared.wake.notify_one();

            if let Some(log) = &mut log {
                for t in &trajectories {
                    log.append(t, Some(step), cfg.record_media)?;
                }
                log.flush()?;
            }
            let n = trajectories.len();
            let (reward_mean, reward_std) = mean_std(trajectories.iter().map(|t| t.reward));
            let mut info: BTreeMap<String, f64> = BTreeMap::new();
            for t in &trajectories {
                for (k, v) in &t.info {
                    *info.entry(k.clone()).or_default() += v / n as f64;
                }
            }
            let gaps: Vec<u64> =
                trajectories.iter().filter_map(Trajectory::head_version).map(|h| version.saturating_sub(h)).collect();
            let m = StepMetrics {
                step,
                version: trainer.version(),
                groups: n_groups,
                trajectories: n,
                reward_mean,
                reward_std,
                info,
                truncated,
                completion_tokens_mean: trajectories.iter().map(|t| t.completion_len() as f64).sum::<f64>() / n as f64,
                head_gap_max: gaps.iter().copied().max().unwrap_or(0),
                head_gap_mean: gaps.iter().sum::<u64>() as f64 / gaps.len().max(1) as f64,
                mixed_version: trajectories.iter().filter(|t| t.mixed_versions()).count(),
                discarded_groups: taken.discarded.len(),
                wait_s,
                train_s,
                step_s: t0.elapsed().as_secs_f64(),
                elapsed_s: t_start.elapsed().as_secs_f64(),
                generated_tokens: self.engine.stats().generated_tokens - generated0,
                train: report,
            };
            if cfg.log {
                let info: Vec<String> = m.info.iter().map(|(k, v)| format!("{k} {v:.2}")).collect();
                eprintln!(
                    "step {}{total} v{}: reward {:.3}±{:.3} [{}] len {:.0} trunc {} gap≤{} disc {} | wait {:.1}s train {:.1}s | loss {:+.4} |g| {:.3} drift {:.1e}",
                    step + 1,
                    m.version,
                    m.reward_mean,
                    m.reward_std,
                    info.join(", "),
                    m.completion_tokens_mean,
                    m.truncated,
                    m.head_gap_max,
                    m.discarded_groups,
                    m.wait_s,
                    m.train_s,
                    m.train.loss.loss,
                    m.train.optim.grad_norm,
                    m.train.behavior_max.unwrap_or(0.0),
                );
            }
            if let Some(dir) = &cfg.out {
                append_jsonl(&dir.join("metrics.jsonl"), &m)?;
                if cfg.save_every > 0 && (step + 1) % cfg.save_every == 0 && step + 1 < cfg.steps {
                    trainer = save(self.engine, trainer, dir.join("adapter")).await?;
                }
            }
            if let Some(f) = &hooks.on_step {
                f(&m);
            }
            summary.steps.push(m);
        }
        if cfg.eval_every > 0 {
            self.eval(trainer.version(), &mut summary).await?;
        }
        summary.version = trainer.version();
        summary.seconds = t_start.elapsed().as_secs_f64();
        Ok((summary, trainer))
    }
}
