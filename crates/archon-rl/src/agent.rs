use std::collections::{BTreeMap, HashSet};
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

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EpisodeReward {
    pub id: String,
    pub reward: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advantage: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub info: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub episode_outcome: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_changed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_valid: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_kind: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubmitGroup {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    pub episodes: Vec<EpisodeReward>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Submitted {
    pub trajectories: usize,
    pub missing: Vec<String>,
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
    pub groups: u64,
    pub trajectories: u64,
    pub missing: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentStatus {
    pub version: u64,
    pub steps: u64,
    pub last_step: Option<StepMetrics>,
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
    advantages: Option<bool>,
}

pub struct AgentApi {
    engine: EngineHandle,
    recorder: Arc<EpisodeRecorder>,
    tx: mpsc::Sender<Vec<Trajectory>>,
    rx: tokio::sync::Mutex<mpsc::Receiver<Vec<Trajectory>>>,
    progress: Mutex<Progress>,
    closed: tokio::sync::watch::Sender<bool>,
}

impl AgentApi {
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

    pub fn close(&self) {
        self.closed.send_replace(true);
    }

    pub fn seed_progress(&self, steps: u64, last_step: Option<StepMetrics>) {
        let mut p = self.progress();
        p.steps = steps;
        p.last = last_step;
    }

    fn progress(&self) -> std::sync::MutexGuard<'_, Progress> {
        self.progress.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn router(self: &Arc<Self>) -> Router {
        Router::new()
            .route("/v1/rl/groups", post(submit))
            .route("/v1/rl/discard", post(discard))
            .route("/v1/rl/status", get(status))
            .with_state(self.clone())
    }

    pub fn hooks(self: &Arc<Self>, stop: Option<BoxFuture<'static, ()>>) -> Hooks {
        let api = self.clone();
        Hooks {
            stop,
            on_step: Some(Box::new(move |m: &StepMetrics| {
                let mut p = api.progress();
                p.steps += 1;
                p.last = Some(m.clone());
            })),
            ..Hooks::default()
        }
    }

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
                for (k, &v) in &e.info {
                    if v.is_finite() {
                        t.info.insert(k.clone(), v);
                    }
                }
                if let Some(sc) = e.state_changed {
                    t.info.insert("state_changed".into(), f64::from(u8::from(sc)));
                }
                if let Some(av) = e.action_valid {
                    t.info.insert("action_valid".into(), f64::from(u8::from(av)));
                }
                if let Some(out) = &e.episode_outcome {
                    t.meta.insert("episode_outcome".into(), out.clone());
                }
                if let Some(kind) = &e.decision_kind {
                    t.meta.insert("decision_kind".into(), kind.clone());
                }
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
        Box::pin(async move { Ok(self.rx.lock().await.recv().await) })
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
