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

#[derive(Clone)]
pub struct RolloutCtx {
    pub engine: EngineHandle,
    pub index: u64,
    pub seed: u64,
    pub version: u64,
}

pub trait Environment: Send + Sync + 'static {
    fn rollout(&self, ctx: RolloutCtx) -> BoxFuture<'_, Result<Option<Vec<Trajectory>>>>;
}

#[derive(Clone, Debug)]
pub struct Task {
    pub id: String,
    pub prompt: Vec<u32>,
    pub media: Vec<MediaItem>,
    pub answer: String,
}

pub trait Tasks: Send + Sync + 'static {
    fn len(&self) -> usize;
    fn get(&self, i: usize) -> Result<Task>;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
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

pub struct SingleTurn {
    pub tasks: Arc<dyn Tasks>,
    pub reward: Arc<dyn Reward>,
    pub decode: Arc<dyn Detokenize>,
    pub group_size: usize,
    pub sampling: SamplingParams,
}

impl SingleTurn {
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalExample {
    pub task: String,
    pub answer: String,
    pub text: String,
    pub reward: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Eval {
    pub version: u64,
    pub n: usize,
    pub reward: f64,
    pub info: BTreeMap<String, f64>,
    pub seconds: f64,
    pub examples: Vec<EvalExample>,
}

pub trait Evaluator: Send + Sync + 'static {
    fn evaluate<'a>(&'a self, engine: &'a EngineHandle) -> BoxFuture<'a, Result<Eval>>;
}

pub struct SingleTurnEval {
    pub tasks: Arc<dyn Tasks>,
    pub reward: Arc<dyn Reward>,
    pub decode: Arc<dyn Detokenize>,
    pub sampling: SamplingParams,
    pub limit: Option<usize>,
    pub concurrency: usize,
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
