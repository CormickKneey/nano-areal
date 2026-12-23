//! Environments: where trajectories come from.
//!
//! An [`Environment`] rolls out one advantage group per call, talking to the
//! engine through its [`EngineHandle`] (in-process, no HTTP). Single-turn
//! verifiable tasks are [`SingleTurn`]; agents with their own loop implement
//! [`Environment`] directly (multi-turn chaining: [`EpisodeBuilder`](crate::EpisodeBuilder)).

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use archon_core::{Error, Result};
use archon_engine::{EngineHandle, FinishReason, MediaItem, Request, SamplingParams};
use futures_util::StreamExt;
use futures_util::future::try_join_all;
use serde::{Deserialize, Serialize};

use crate::SplitMix;
use crate::reward::Reward;
use crate::trajectory::Trajectory;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// What a rollout knows about the run.
#[derive(Clone)]
pub struct RolloutCtx {
    pub engine: EngineHandle,
    /// Rollouts are numbered 0, 1, 2, ... in start order.
    pub index: u64,
    /// The run seed (derive sampling seeds from it and `index`).
    pub seed: u64,
    /// The trainer's version when the rollout started.
    pub version: u64,
}

pub trait Environment: Send + Sync + 'static {
    /// Roll out group `ctx.index`: trajectories sharing an advantage group,
    /// rewards set. `None` skips the index (e.g. an unusable task).
    fn rollout(&self, ctx: RolloutCtx) -> BoxFuture<'_, Result<Option<Vec<Trajectory>>>>;
}

/// A prepared prompt and its reference answer.
#[derive(Clone, Debug)]
pub struct Task {
    pub id: String,
    /// Rendered, tokenized prompt (placeholders expanded).
    pub prompt: Vec<u32>,
    pub media: Vec<MediaItem>,
    pub answer: String,
}

/// A task source. `get` may be slow (decoding, resizing); it runs on a
/// blocking thread.
pub trait Tasks: Send + Sync + 'static {
    fn len(&self) -> usize;
    fn get(&self, i: usize) -> Result<Task>;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The `n` prompts of one advantage group on task `i`, each with its own
    /// reference answer. Default: `n` copies of [`get`](Self::get). Override
    /// to vary the presentation within a group, e.g. rotate multiple-choice
    /// options so every letter is right equally often and a positional prior
    /// earns no net advantage.
    fn group(&self, i: usize, n: usize) -> Result<Vec<Task>> {
        Ok(vec![self.get(i)?; n])
    }
}

impl Tasks for Vec<Task> {
    fn len(&self) -> usize {
        self.as_slice().len()
    }
    fn get(&self, i: usize) -> Result<Task> {
        self.as_slice().get(i).cloned().ok_or_else(|| Error::invalid(format!("no task {i}")))
    }
}

/// Completion ids to text (special tokens skipped).
pub trait Detokenize: Send + Sync + 'static {
    fn decode(&self, ids: &[u32]) -> String;
}

impl<F: Fn(&[u32]) -> String + Send + Sync + 'static> Detokenize for F {
    fn decode(&self, ids: &[u32]) -> String {
        self(ids)
    }
}

async fn load_task(tasks: &Arc<dyn Tasks>, i: usize) -> Result<Task> {
    let tasks = tasks.clone();
    tokio::task::spawn_blocking(move || tasks.get(i)).await.map_err(|e| Error::invalid(format!("task {i}: {e}")))?
}

async fn load_group(tasks: &Arc<dyn Tasks>, i: usize, n: usize) -> Result<Vec<Task>> {
    let tasks = tasks.clone();
    let group = tokio::task::spawn_blocking(move || tasks.group(i, n))
        .await
        .map_err(|e| Error::invalid(format!("task {i}: {e}")))??;
    match group.len() == n {
        true => Ok(group),
        false => Err(Error::invalid(format!("task {i}: group of {} prompts, want {n}", group.len()))),
    }
}

/// `group_size` samples of one task per rollout (the prompts of
/// [`Tasks::group`]); tasks are visited in a fresh seeded shuffle every epoch.
pub struct SingleTurn {
    pub tasks: Arc<dyn Tasks>,
    pub reward: Arc<dyn Reward>,
    pub decode: Arc<dyn Detokenize>,
    pub group_size: usize,
    /// Rollout sampling (its temperature must be the trainer's); the seed is
    /// set per sample from the run seed.
    pub sampling: SamplingParams,
}

impl SingleTurn {
    /// The task of rollout `index` under run `seed`.
    pub fn task_index(&self, seed: u64, index: u64) -> usize {
        let n = self.tasks.len();
        let (epoch, k) = (index / n as u64, (index % n as u64) as usize);
        let mut order: Vec<usize> = (0..n).collect();
        let mut rng = SplitMix(SplitMix::mix(seed, epoch, 0x5EED));
        for i in (1..n).rev() {
            order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
        }
        order[k]
    }
}

impl Environment for SingleTurn {
    fn rollout(&self, ctx: RolloutCtx) -> BoxFuture<'_, Result<Option<Vec<Trajectory>>>> {
        Box::pin(async move {
            if self.tasks.is_empty() || self.group_size == 0 {
                return Err(Error::invalid("SingleTurn needs tasks and a group size"));
            }
            let tasks = load_group(&self.tasks, self.task_index(ctx.seed, ctx.index), self.group_size).await?;
            let runs = tasks.iter().enumerate().map(|(j, task)| {
                let mut sampling = self.sampling.clone();
                sampling.seed = Some(SplitMix::mix(ctx.seed, ctx.index, j as u64));
                ctx.engine.submit(Request::new(task.prompt.clone(), task.media.clone(), sampling)).collect()
            });
            let done = try_join_all(runs).await?;
            if done.iter().any(|c| c.finish == FinishReason::Abort) {
                return Ok(None);
            }
            let group = format!("g{}", ctx.index);
            let out = done
                .into_iter()
                .zip(tasks)
                .enumerate()
                .map(|(j, (c, task))| {
                    let mut t = Trajectory::sampled(
                        format!("{group}-{j}"),
                        task.id.clone(),
                        group.clone(),
                        task.prompt,
                        task.media,
                        &c.tokens,
                        c.finish.into(),
                    );
                    t.text = self.decode.decode(&c.token_ids());
                    let s = self.reward.score(&task.answer, &t.text);
                    t.reward = s.reward;
                    t.info = s.info;
                    t
                })
                .collect();
            Ok(Some(out))
        })
    }
}

/// One evaluated task (kept for the first few).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalExample {
    pub task: String,
    pub answer: String,
    pub text: String,
    pub reward: f64,
}

/// An evaluation at a pinned policy version.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Eval {
    pub version: u64,
    pub n: usize,
    pub reward: f64,
    /// Means of the reward components.
    pub info: BTreeMap<String, f64>,
    pub seconds: f64,
    pub examples: Vec<EvalExample>,
}

pub trait Evaluator: Send + Sync + 'static {
    /// Evaluate the policy the engine serves (the runner pins it meanwhile).
    fn evaluate<'a>(&'a self, engine: &'a EngineHandle) -> BoxFuture<'a, Result<Eval>>;
}

/// Mean reward over the first `limit` tasks, one sample each (greedy by
/// default).
pub struct SingleTurnEval {
    pub tasks: Arc<dyn Tasks>,
    pub reward: Arc<dyn Reward>,
    pub decode: Arc<dyn Detokenize>,
    pub sampling: SamplingParams,
    pub limit: Option<usize>,
    /// Tasks in flight (bounds prepared media in memory).
    pub concurrency: usize,
    /// Examples kept in the report.
    pub examples: usize,
}

impl Evaluator for SingleTurnEval {
    fn evaluate<'a>(&'a self, engine: &'a EngineHandle) -> BoxFuture<'a, Result<Eval>> {
        Box::pin(async move {
            let t0 = Instant::now();
            let n = self.limit.map_or(self.tasks.len(), |l| l.min(self.tasks.len()));
            let one = |i: usize| async move {
                let task = load_task(&self.tasks, i).await?;
                let mut sampling = self.sampling.clone();
                sampling.seed = Some(SplitMix::mix(0xE7A1, i as u64, 0));
                let c = engine.submit(Request::new(task.prompt, task.media, sampling)).collect().await?;
                let text = self.decode.decode(&c.token_ids());
                let s = self.reward.score(&task.answer, &text);
                Ok::<_, Error>((i, EvalExample { task: task.id, answer: task.answer, text, reward: s.reward }, s.info))
            };
            let mut results: Vec<_> = futures_util::stream::iter(0..n)
                .map(one)
                .buffer_unordered(self.concurrency.max(1))
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<Result<_>>()?;
            results.sort_by_key(|r| r.0);
            let mut info: BTreeMap<String, f64> = BTreeMap::new();
            for (_, _, i) in &results {
                for (k, v) in i {
                    *info.entry(k.clone()).or_default() += v / n.max(1) as f64;
                }
            }
            let reward = results.iter().map(|r| r.1.reward).sum::<f64>() / n.max(1) as f64;
            let examples = results.into_iter().take(self.examples).map(|r| r.1).collect();
            let version = engine.stats().policy_version;
            Ok(Eval { version, n, reward, info, seconds: t0.elapsed().as_secs_f64(), examples })
        })
    }
}
