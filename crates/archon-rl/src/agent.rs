//! The agent API: online RL for an agent in any language that speaks the
//! OpenAI/Anthropic endpoints (docs/CONTRACTS.md §2j).
//!
//! The agent plays episodes against the server, whose [`EpisodeRecorder`]
//! turns each episode's requests into trajectories (tagged with
//! [`archon_server::EPISODE_HEADER`], or untagged and named by their response
//! ids), then rewards them here:
//!
//! * `POST /v1/rl/groups` `{task?, episodes: [{id, reward, group?, advantage?}]}`
//!   closes the episodes and queues their trajectories as one buffer group;
//!   it waits for room in the queue (backpressure: a long-lived agent client
//!   needs a long timeout). Each `group` string is an advantage group within
//!   a step (default: one per submission). Answers `{trajectories, missing,
//!   version}`; unknown, base-weight, opted-out and other-temperature
//!   requests are `missing`. `advantage` is all or none, fixed for the run by
//!   its first submission (a step trains on precomputed advantages or on
//!   group-normalized rewards, never both).
//! * `POST /v1/rl/discard` `{ids}` drops open episodes.
//! * `GET /v1/rl/status`: policy version, steps, the last step's metrics,
//!   recorder and queue counters.
//!
//! [`AgentApi`] is the runner's [`Environment`]: each rollout is the next
//! submitted group, so staleness gating and the off-policy filter work as for
//! in-process environments. Once [`closed`](AgentApi::close) (the run is
//! over), submissions fail with 503.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::Mutex;

use archon_core::Result;
use archon_engine::EngineHandle;
use archon_server::{ApiError, ApiResult};
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::env::{BoxFuture, Environment, RolloutCtx};
use crate::episode::{EpisodeRecorder, RecorderStats};
use crate::runner::{Hooks, StepMetrics};
use crate::trajectory::Trajectory;

/// One rewarded episode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpisodeReward {
    /// The episode tag, or the response id of an untagged request.
    pub id: String,
    pub reward: f64,
    /// Advantage group within the step (default: the submission's).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// Use this advantage instead of the group-normalized reward.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advantage: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubmitGroup {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    pub episodes: Vec<EpisodeReward>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Submitted {
    /// Trajectories queued (an episode yields one per prompt rebase).
    pub trajectories: usize,
    /// Ids with nothing recorded.
    pub missing: Vec<String>,
    /// Policy version when queued.
    pub version: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Discard {
    pub ids: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Discarded {
    pub discarded: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubmitStats {
    /// Groups queued.
    pub groups: u64,
    pub trajectories: u64,
    /// Episode ids with nothing recorded.
    pub missing: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentStatus {
    /// The engine's policy version.
    pub version: u64,
    /// Policy updates so far.
    pub steps: u64,
    pub last_step: Option<StepMetrics>,
    /// Submitted groups not yet taken by a rollout.
    pub queued: usize,
    pub open_episodes: usize,
    pub recorder: RecorderStats,
    pub submitted: SubmitStats,
}

#[derive(Default)]
struct Progress {
    steps: u64,
    last: Option<StepMetrics>,
    submitted: SubmitStats,
    submissions: u64,
    /// Whether this run's episodes carry advantages (fixed by the first
    /// submission: a step trains on all or none).
    advantages: Option<bool>,
}

/// The agent-facing RL API and its [`Environment`] (see the module docs).
pub struct AgentApi {
    engine: EngineHandle,
    recorder: Arc<EpisodeRecorder>,
    tx: mpsc::Sender<Vec<Trajectory>>,
    rx: tokio::sync::Mutex<mpsc::Receiver<Vec<Trajectory>>>,
    progress: Mutex<Progress>,
    closed: tokio::sync::watch::Sender<bool>,
}

impl AgentApi {
    /// `queue`: submitted groups waiting for a rollout before submissions
    /// block. Serve `recorder` as the server's interaction sink.
    pub fn new(engine: EngineHandle, recorder: Arc<EpisodeRecorder>, queue: usize) -> Arc<Self> {
        let (tx, rx) = mpsc::channel(queue.max(1));
        Arc::new(Self {
            engine,
            recorder,
            tx,
            rx: tokio::sync::Mutex::new(rx),
            progress: Mutex::default(),
            closed: tokio::sync::watch::Sender::new(false),
        })
    }

    /// Stop taking submissions (pending ones fail too): nothing trains on
    /// them any more.
    pub fn close(&self) {
        self.closed.send_replace(true);
    }

    fn progress(&self) -> std::sync::MutexGuard<'_, Progress> {
        self.progress.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The routes, to mount with [`archon_server::router_with`] (which
    /// applies the server's auth).
    pub fn router(self: &Arc<Self>) -> Router {
        Router::new()
            .route("/v1/rl/groups", post(submit))
            .route("/v1/rl/discard", post(discard))
            .route("/v1/rl/status", get(status))
            .with_state(self.clone())
    }

    /// Runner hooks that keep [`status`](Self::status) current; `stop` as in
    /// [`Hooks::stop`].
    pub fn hooks(self: &Arc<Self>, stop: Option<BoxFuture<'static, ()>>) -> Hooks {
        let api = self.clone();
        Hooks {
            stop,
            on_step: Some(Box::new(move |m: &StepMetrics| {
                let mut p = api.progress();
                p.steps += 1;
                p.last = Some(m.clone());
            })),
        }
    }

    /// Close the episodes and queue their trajectories as one group (waits
    /// for room in the queue).
    pub async fn submit(&self, req: SubmitGroup) -> ApiResult<Submitted> {
        let closed = || ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "training is over");
        let mut stop = self.closed.subscribe();
        if *stop.borrow() {
            return Err(closed());
        }
        let mut seen = HashSet::new();
        for e in &req.episodes {
            if !seen.insert(e.id.as_str()) {
                return Err(ApiError::invalid(format!("episode {} submitted twice", e.id)));
            }
            if !e.reward.is_finite() || e.advantage.is_some_and(|a| !a.is_finite()) {
                return Err(ApiError::invalid(format!("episode {}: reward and advantage must be finite", e.id)));
            }
        }
        let with_advantage = req.episodes.iter().filter(|e| e.advantage.is_some()).count();
        if with_advantage != 0 && with_advantage != req.episodes.len() {
            return Err(ApiError::invalid("advantage: set it on every episode or on none"));
        }
        let n = {
            let mut p = self.progress();
            if let Some(first) = req.episodes.first() {
                let has = first.advantage.is_some();
                match p.advantages {
                    Some(mode) if mode != has => {
                        let set = if mode { "set" } else { "do not set" };
                        return Err(ApiError::invalid(format!("advantage: this run's episodes {set} it")));
                    }
                    _ => p.advantages = Some(has),
                }
            }
            p.submissions += 1;
            p.submissions
        };
        let task = req.task.as_deref().unwrap_or("agent");
        let default_group = format!("submission-{n}");
        let mut trajectories = vec![];
        let mut missing = vec![];
        for e in &req.episodes {
            let group = e.group.as_deref().unwrap_or(&default_group);
            let mut ts = self.recorder.finish(&e.id, task, group, e.reward);
            if ts.is_empty() {
                missing.push(e.id.clone());
            }
            for t in &mut ts {
                t.advantage = e.advantage;
            }
            trajectories.append(&mut ts);
        }
        let queued = trajectories.len();
        if queued > 0 {
            tokio::select! {
                r = self.tx.send(trajectories) => r.map_err(|_| closed())?,
                _ = stop.wait_for(|c| *c) => return Err(closed()),
            }
        }
        let mut p = self.progress();
        p.submitted.groups += u64::from(queued > 0);
        p.submitted.trajectories += queued as u64;
        p.submitted.missing += missing.len() as u64;
        Ok(Submitted { trajectories: queued, missing, version: self.engine.stats().policy_version })
    }

    pub fn discard(&self, ids: &[String]) -> usize {
        ids.iter().filter(|id| self.recorder.discard(id)).count()
    }

    pub fn status(&self) -> AgentStatus {
        let p = self.progress();
        AgentStatus {
            version: self.engine.stats().policy_version,
            steps: p.steps,
            last_step: p.last.clone(),
            queued: self.tx.max_capacity() - self.tx.capacity(),
            open_episodes: self.recorder.open(),
            recorder: self.recorder.stats(),
            submitted: p.submitted,
        }
    }
}

impl Environment for AgentApi {
    fn rollout(&self, _ctx: RolloutCtx) -> BoxFuture<'_, Result<Option<Vec<Trajectory>>>> {
        Box::pin(async move {
            // `self` holds a sender: the channel never closes.
            Ok(self.rx.lock().await.recv().await)
        })
    }
}

async fn submit(State(api): State<Arc<AgentApi>>, body: axum::body::Bytes) -> ApiResult<Json<Submitted>> {
    let req: SubmitGroup = serde_json::from_slice(&body)?;
    Ok(Json(api.submit(req).await?))
}

async fn discard(State(api): State<Arc<AgentApi>>, body: axum::body::Bytes) -> ApiResult<Json<Discarded>> {
    let req: Discard = serde_json::from_slice(&body)?;
    Ok(Json(Discarded { discarded: api.discard(&req.ids) }))
}

async fn status(State(api): State<Arc<AgentApi>>) -> Json<AgentStatus> {
    Json(api.status())
}
