use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use archon_core::{Adapter, Backend, Error, Model, Result};
use archon_engine::{Engine, EngineHandle};
use archon_train::{Grad, LossConfig, LossKind, Sample, StepReport, Trainer};
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;
use tokio::task::JoinSet;

use crate::buffer::{Buffer, BufferStats, Group};
use crate::env::{BoxFuture, Environment, Eval, Evaluator, RolloutCtx};
use crate::sft::SftReplaySource;
use crate::store::TrajectoryLog;
use crate::trajectory::{Trajectory, Truncation};

fn default_mini_epochs() -> usize {
    1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunConfig {
    pub steps: u64,
    pub groups_per_step: usize,
    pub max_offpolicyness: u64,
    pub max_inflight: usize,
    pub train_max_wait_s: Option<f64>,
    pub truncation: Truncation,
    pub eval_every: u64,
    pub save_every: u64,
    pub seed: u64,
    pub out: Option<PathBuf>,
    pub record_trajectories: bool,
    pub record_media: bool,
    pub log: bool,
    #[serde(default = "default_mini_epochs")]
    pub mini_epochs: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_kl: Option<f64>,
    #[serde(default)]
    pub post_kl_samples: usize,
    #[serde(default)]
    pub sft_replay_ratio: f64,
    #[serde(default)]
    pub start_step: u64,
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
            mini_epochs: 1,
            max_kl: None,
            post_kl_samples: 0,
            sft_replay_ratio: 0.0,
            start_step: 0,
        }
    }
}

pub fn read_resume_metrics(dir: &Path) -> Result<(u64, Option<StepMetrics>)> {
    let path = dir.join("metrics.jsonl");
    if !path.is_file() {
        return Ok((0, None));
    }
    let file = std::fs::File::open(&path)?;
    let reader = std::io::BufReader::new(file);
    let mut count = 0u64;
    let mut last: Option<StepMetrics> = None;
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        count += 1;
        last = Some(serde_json::from_str(trimmed)?);
    }
    let steps = last.as_ref().map_or(count, |m| count.max(m.step + 1));
    Ok((steps, last))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepMetrics {
    pub step: u64,
    pub version: u64,
    pub groups: usize,
    pub trajectories: usize,
    pub reward_mean: f64,
    pub reward_std: f64,
    pub info: BTreeMap<String, f64>,
    pub truncated: usize,
    pub completion_tokens_mean: f64,
    pub head_gap_max: u64,
    pub head_gap_mean: f64,
    pub mixed_version: usize,
    pub discarded_groups: usize,
    pub wait_s: f64,
    pub train_s: f64,
    pub step_s: f64,
    pub elapsed_s: f64,
    pub generated_tokens: u64,
    #[serde(default)]
    pub rolled_back: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_kl: Option<f64>,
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

pub type OnStep = Box<dyn Fn(&StepMetrics) + Send + Sync>;

#[derive(Default)]
pub struct Hooks {
    pub stop: Option<BoxFuture<'static, ()>>,
    pub on_step: Option<OnStep>,
    pub sft_replay: Option<Arc<dyn SftReplaySource>>,
}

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
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
}

type G<B> = Grad<B>;

struct TrainStepOut {
    report: StepReport,
    rolled_back: bool,
    post_kl: Option<f64>,
}

async fn run_accumulation<B: Backend>(
    engine: &EngineHandle,
    trainer: Trainer<B>,
    samples: Vec<Sample>,
    loss_override: Option<LossConfig>,
    max_wait: Option<Duration>,
) -> Result<(Trainer<B>, Result<archon_train::LossGrads<B>>)> {
    let (mut trainer, acc) = engine
        .job::<G<B>, _, _>(move |_| {
            let acc = match loss_override {
                Some(cfg) => trainer.begin_with_loss(samples, cfg),
                None => trainer.begin(samples),
            };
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
        .job::<G<B>, _, _>(move |_| {
            let g = trainer.gradients(acc);
            (trainer, g)
        })
        .wait()
        .await
}

#[allow(clippy::too_many_arguments)]
async fn train_step<B: Backend>(
    engine: &EngineHandle,
    mut trainer: Trainer<B>,
    samples: Vec<Sample>,
    sft_samples: Option<Vec<Sample>>,
    sft_replay_ratio: f64,
    mini_epochs: usize,
    max_kl: Option<f64>,
    post_kl_samples: usize,
    max_wait: Option<Duration>,
) -> Result<(Trainer<B>, Result<TrainStepOut>)> {
    let media_hashes: Vec<archon_engine::MediaHash> =
        samples.iter().chain(sft_samples.iter().flatten()).flat_map(|s| s.media.iter().map(|m| m.hash)).collect();
    let (t, prep_res) = engine
        .job::<G<B>, _, _>(move |e: &mut Engine<G<B>>| {
            let seeded: Vec<_> = media_hashes.into_iter().filter_map(|h| e.cached_media(&h).map(|m| (h, m))).collect();
            trainer.seed_vision_cache(seeded);
            let cp = if max_kl.is_some() { Some(trainer.checkpoint()) } else { None };
            let _ = B::clear_cache();
            (trainer, cp)
        })
        .wait()
        .await?;
    trainer = t;
    let checkpoint = match prep_res {
        Some(Ok(cp)) => Some(cp),
        Some(Err(e)) => {
            trainer.clear_vision_cache();
            return Ok((trainer, Err(e)));
        }
        None => None,
    };

    let epochs = mini_epochs.max(1);
    let mut last_report: Option<StepReport> = None;
    let mut cached_ref_logprobs: Option<Vec<Vec<f32>>> = None;
    for _ in 0..epochs {
        let (t, g_rl) = run_accumulation(engine, trainer, samples.clone(), None, max_wait).await?;
        trainer = t;
        let mut g = match g_rl {
            Ok(g) => g,
            Err(e) => {
                trainer.clear_vision_cache();
                return Ok((trainer, Err(e)));
            }
        };
        if cached_ref_logprobs.is_none() {
            cached_ref_logprobs = g.ref_logprobs.take();
        }
        if let Some(ref sft) = sft_samples
            && !sft.is_empty()
            && sft_replay_ratio > 0.0
        {
            let sft_cfg = LossConfig { kind: LossKind::Sft, kl_coef: 0.0, ..LossConfig::default() };
            let (t, g_sft) = run_accumulation(engine, trainer, sft.clone(), Some(sft_cfg), max_wait).await?;
            trainer = t;
            let g_sft = match g_sft {
                Ok(g) => g,
                Err(e) => {
                    trainer.clear_vision_cache();
                    return Ok((trainer, Err(e)));
                }
            };
            let (t, blended) = engine
                .job::<G<B>, _, _>(move |_| {
                    let b = Trainer::<B>::blend_grads(g, g_sft, sft_replay_ratio);
                    (trainer, b)
                })
                .wait()
                .await?;
            trainer = t;
            g = match blended {
                Ok(b) => b,
                Err(e) => {
                    trainer.clear_vision_cache();
                    return Ok((trainer, Err(e)));
                }
            };
        }
        let (t, rep) = engine
            .job::<G<B>, _, _>(move |_| {
                let mut trainer = trainer;
                let r = trainer.apply(g);
                (trainer, r)
            })
            .wait()
            .await?;
        trainer = t;
        match rep {
            Ok(r) => last_report = Some(r),
            Err(e) => {
                trainer.clear_vision_cache();
                return Ok((trainer, Err(e)));
            }
        }
    }
    let report = last_report.expect("epochs >= 1");

    engine
        .job::<G<B>, _, _>(move |e: &mut Engine<G<B>>| {
            let mut trainer = trainer;
            let r = (|| {
                if let Some(limit) = max_kl {
                    let post_kl =
                        trainer.mean_kl_with_ref(&samples, cached_ref_logprobs.as_deref(), post_kl_samples)?;
                    if !post_kl.is_finite() || post_kl > limit {
                        if let Some(cp) = checkpoint {
                            trainer.restore(cp)?;
                        }
                        return Ok(TrainStepOut { report, rolled_back: true, post_kl: Some(post_kl) });
                    }
                    e.set_adapter(Some(trainer.snapshot()? as Arc<dyn Adapter<G<B>>>), trainer.version())?;
                    return Ok(TrainStepOut { report, rolled_back: false, post_kl: Some(post_kl) });
                }
                e.set_adapter(Some(trainer.snapshot()? as Arc<dyn Adapter<G<B>>>), trainer.version())?;
                Ok(TrainStepOut { report, rolled_back: false, post_kl: None })
            })();
            trainer.clear_vision_cache();
            let _ = B::clear_cache();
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
        let adapter_dir = dir.join("adapter");
        if !summary.steps.is_empty() || !adapter_dir.join("adapter_model.safetensors").is_file() {
            save(&engine, trainer, adapter_dir).await?;
        }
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
            let global_step = cfg.start_step + step;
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
            let samples: Vec<Sample> = trajectories.iter().map(Trajectory::to_sample).collect();
            let sft_samples = if let Some(src) = &hooks.sft_replay
                && cfg.sft_replay_ratio > 0.0
            {
                let n_sft = ((samples.len() as f64) * cfg.sft_replay_ratio).ceil().max(1.0) as usize;
                let src = src.clone();
                let seed = crate::SplitMix::mix(cfg.seed, global_step, 0x5F7);
                let s = tokio::task::spawn_blocking(move || src.sample(n_sft, seed))
                    .await
                    .map_err(|e| Error::invalid(format!("sft replay sample failed: {e}")))??;
                Some(s)
            } else {
                None
            };

            let t1 = Instant::now();
            let (t, step_out) = train_step(
                self.engine,
                trainer,
                samples,
                sft_samples,
                cfg.sft_replay_ratio,
                cfg.mini_epochs,
                cfg.max_kl,
                cfg.post_kl_samples,
                max_wait,
            )
            .await?;
            trainer = t;
            let TrainStepOut { report, rolled_back, post_kl } = step_out?;
            let train_s = t1.elapsed().as_secs_f64();
            {
                let mut p = self.shared.lock();
                p.version = trainer.version();
                p.steps += 1;
            }
            self.shared.wake.notify_one();

            if let Some(log) = &mut log {
                for t in &trajectories {
                    log.append(t, Some(global_step), cfg.record_media)?;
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
                step: global_step,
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
                rolled_back,
                post_kl,
                train: report,
            };
            if cfg.log {
                let info: Vec<String> = m.info.iter().map(|(k, v)| format!("{k} {v:.2}")).collect();
                let rb = if m.rolled_back {
                    format!(
                        " [ROLLBACK post_kl={:.4} > max_kl={:.4}]",
                        m.post_kl.unwrap_or(f64::NAN),
                        cfg.max_kl.unwrap_or(0.0)
                    )
                } else if let Some(pkl) = m.post_kl {
                    format!(" post_kl {pkl:.4}")
                } else {
                    String::new()
                };
                eprintln!(
                    "step {}{total} v{}: reward {:.3}±{:.3} [{}] len {:.0} trunc {} gap≤{} disc {} | wait {:.1}s train {:.1}s | loss {:+.4} |g| {:.3} drift {:.1e}{rb}",
                    global_step + 1,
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
