use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use archon_core::{Backend, Error, Media, Tensor};
use archon_engine::{Engine, EngineHandle, MediaItem};
use archon_media::decode_image;
use archon_models::Processor;
use archon_server::{ApiError, ApiResult};
use archon_train::{AdamWConfig, Grad};
use axum::extract::State;
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde::{Deserialize, Serialize};

use crate::config::{
    ActionInput, CandidateScore, DEFAULT_CAUSAL_PROB_FLOOR, DEFAULT_NORMALIZED_ENTROPY_THRESHOLD, JepaConfig,
    JepaStepMetrics, JepaTransition, LossWeights, ScoreWeights, ValueEstimate,
};
use crate::model::{JepaWorldModel, sigmoid_f32};
use crate::train::JepaTrainer;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EncodeRequest {
    #[serde(default)]
    pub vision_features: Option<Vec<f32>>,
    #[serde(default)]
    pub image_base64: Option<String>,
    #[serde(default)]
    pub hud_features: Vec<f32>,
    #[serde(default)]
    pub return_vision_features: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EncodeResponse {
    pub latent: Vec<f32>,
    pub value: ValueEstimate,
    pub latency_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_features: Option<Vec<f32>>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ValueRequest {
    #[serde(default)]
    pub latent: Option<Vec<f32>>,
    #[serde(default)]
    pub vision_features: Option<Vec<f32>>,
    #[serde(default)]
    pub image_base64: Option<String>,
    #[serde(default)]
    pub hud_features: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ValueResponse {
    pub expected_placement: f32,
    pub expected_placement_norm: f32,
    pub combat_win_prob: f32,
    pub combat_win_logit: f32,
    pub expected_hp_delta: f32,
    pub scalar_value: f32,
    pub latency_ms: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ScoreRequest {
    #[serde(default)]
    pub latent: Option<Vec<f32>>,
    #[serde(default)]
    pub vision_features: Option<Vec<f32>>,
    #[serde(default)]
    pub image_base64: Option<String>,
    #[serde(default)]
    pub hud_features: Vec<f32>,
    pub candidates: Vec<ActionInput>,
    #[serde(default)]
    pub goal_embed: Option<Vec<f32>>,
    #[serde(default)]
    pub weights: Option<ScoreWeights>,
    #[serde(default)]
    pub causal_weight: Option<f32>,
    #[serde(default)]
    pub value_weight: Option<f32>,
    #[serde(default)]
    pub policy_weight: Option<f32>,
    #[serde(default)]
    pub entropy_threshold: Option<f32>,
    #[serde(default)]
    pub causal_prob_floor: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScoreResponse {
    pub ranked: Vec<CandidateScore>,
    pub fast_policy_entropy: f32,
    pub max_causal_prob: f32,
    pub should_escalate_system2: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalation_reason: Option<String>,
    pub latency_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainStepRequest {
    pub transitions: Vec<JepaTransition>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JepaCheckpointMeta {
    pub steps: u64,
    pub last_step: Option<JepaStepMetrics>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JepaStatus {
    pub config: JepaConfig,
    pub trainable_params: usize,
    pub total_params: usize,
    pub steps: u64,
    pub last_step: Option<JepaStepMetrics>,
    pub shared_vit_attached: bool,
}

pub struct JepaApi<B: Backend> {
    trainer: Mutex<JepaTrainer<B>>,
    last_step: Mutex<Option<JepaStepMetrics>>,
    engine: Option<EngineHandle>,
    processor: Option<Arc<Processor>>,
    engine_uses_grad: bool,
    save_dir: Mutex<Option<(PathBuf, u64)>>,
}

impl<B: Backend> JepaApi<B> {
    pub fn new(
        model: JepaWorldModel<B>,
        optim_cfg: AdamWConfig,
        loss_weights: LossWeights,
    ) -> archon_core::Result<Arc<Self>> {
        let trainer = JepaTrainer::new(model, optim_cfg, loss_weights)?;
        Ok(Arc::new(Self {
            trainer: Mutex::new(trainer),
            last_step: Mutex::new(None),
            engine: None,
            processor: None,
            engine_uses_grad: false,
            save_dir: Mutex::new(None),
        }))
    }

    pub fn with_shared_vit(
        model: JepaWorldModel<B>,
        optim_cfg: AdamWConfig,
        loss_weights: LossWeights,
        engine: EngineHandle,
        processor: Arc<Processor>,
        engine_uses_grad: bool,
    ) -> archon_core::Result<Arc<Self>> {
        let trainer = JepaTrainer::new(model, optim_cfg, loss_weights)?;
        Ok(Arc::new(Self {
            trainer: Mutex::new(trainer),
            last_step: Mutex::new(None),
            engine: Some(engine),
            processor: Some(processor),
            engine_uses_grad,
            save_dir: Mutex::new(None),
        }))
    }

    pub fn configure_persistence(&self, dir: PathBuf, save_every: u64) {
        *self.save_dir.lock().unwrap_or_else(|p| p.into_inner()) = Some((dir, save_every.max(1)));
    }

    pub fn seed_progress(&self, steps: u64, last_step: Option<JepaStepMetrics>) {
        self.trainer.lock().unwrap_or_else(|p| p.into_inner()).set_steps(steps);
        *self.last_step.lock().unwrap_or_else(|p| p.into_inner()) = last_step;
    }

    pub fn read_checkpoint_meta(dir: &Path) -> Option<JepaCheckpointMeta> {
        let bytes = std::fs::read(dir.join("jepa_meta.json")).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    pub fn save_checkpoint_to(&self, dir: &Path) -> archon_core::Result<()> {
        let guard = self.trainer.lock().unwrap_or_else(|p| p.into_inner());
        let last_step = *self.last_step.lock().unwrap_or_else(|p| p.into_inner());
        guard.model.save_checkpoint(dir)?;
        let meta = JepaCheckpointMeta { steps: guard.steps(), last_step };
        let meta_json = serde_json::to_string_pretty(&meta)
            .map_err(|e| Error::invalid(format!("serialize jepa_meta.json: {e}")))?;
        std::fs::write(dir.join("jepa_meta.json"), meta_json + "\n")?;
        Ok(())
    }

    pub fn save_checkpoint(&self) -> archon_core::Result<()> {
        let target = self.save_dir.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some((dir, _)) = target {
            self.save_checkpoint_to(&dir)?;
        }
        Ok(())
    }

    pub fn router(self: &Arc<Self>) -> Router {
        Router::new()
            .route("/v1/jepa/encode", post(handle_encode::<B>))
            .route("/v1/jepa/score", post(handle_score::<B>))
            .route("/v1/jepa/value", post(handle_value::<B>))
            .route("/v1/jepa/train_step", post(handle_train_step::<B>))
            .route("/v1/jepa/status", get(handle_status::<B>))
            .with_state(self.clone())
    }

    async fn extract_vit_pooled(&self, b64: &str, expected_dim: usize) -> ApiResult<Vec<f32>> {
        let (Some(engine), Some(processor)) = (&self.engine, &self.processor) else {
            return Err(ApiError::invalid(
                "image_base64 requires a shared EngineHandle + Processor; pass vision_features otherwise",
            ));
        };
        let payload = b64.split_once(',').map_or(b64, |(_, tail)| tail).trim();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(payload)
            .map_err(|e| ApiError::invalid(format!("invalid image_base64: {e}")))?;
        let img = decode_image(&bytes).map_err(|e| ApiError::invalid(format!("decode image: {e}")))?;
        let processed = processor
            .media()
            .process(&Media::Image(img))
            .map_err(|e| ApiError::invalid(format!("prepare media: {e}")))?;
        let item = MediaItem::new(processed.input);

        let pooled = if self.engine_uses_grad {
            engine
                .job(move |e: &mut Engine<Grad<B>>| -> archon_core::Result<Vec<f32>> {
                    let emb = e.encode_media_cached(&item)?;
                    let mean = emb.embeds.mean(0, false)?;
                    mean.to_vec_f32()
                })
                .wait()
                .await
                .map_err(|e| ApiError::invalid(format!("vit job: {e}")))?
                .map_err(|e| ApiError::invalid(format!("vit encode: {e}")))?
        } else {
            engine
                .job(move |e: &mut Engine<B>| -> archon_core::Result<Vec<f32>> {
                    let emb = e.encode_media_cached(&item)?;
                    let mean = emb.embeds.mean(0, false)?;
                    mean.to_vec_f32()
                })
                .wait()
                .await
                .map_err(|e| ApiError::invalid(format!("vit job: {e}")))?
                .map_err(|e| ApiError::invalid(format!("vit encode: {e}")))?
        };
        Ok(fit_feature_dim(pooled, expected_dim))
    }

    pub async fn encode(&self, req: EncodeRequest) -> ApiResult<EncodeResponse> {
        let t0 = Instant::now();
        let (vis_dim, hud_dim) = {
            let guard = self.trainer.lock().unwrap_or_else(|p| p.into_inner());
            (guard.model.cfg.vision_dim, guard.model.cfg.hud_dim)
        };
        let vision = match (req.vision_features, req.image_base64) {
            (Some(v), _) => fit_feature_dim(v, vis_dim),
            (None, Some(b64)) => self.extract_vit_pooled(&b64, vis_dim).await?,
            (None, None) => return Err(ApiError::invalid("provide vision_features or image_base64")),
        };
        let hud = fit_feature_dim(req.hud_features, hud_dim);
        let guard = self.trainer.lock().unwrap_or_else(|p| p.into_inner());
        let vt = Tensor::<B>::from_f32(&vision, &[1, vis_dim]).map_err(map_core_err)?;
        let ht = Tensor::<B>::from_f32(&hud, &[1, hud_dim]).map_err(map_core_err)?;
        let z = guard.model.encode(&vt, &ht).map_err(map_core_err)?;
        let v = guard.model.predict_value(&z).map_err(map_core_err)?;
        B::eval(&[z.inner(), v.inner()]).map_err(map_core_err)?;
        let latent = z.to_vec_f32().map_err(map_core_err)?;
        let vh = v.to_vec_f32().map_err(map_core_err)?;
        Ok(EncodeResponse {
            latent,
            value: ValueEstimate {
                expected_placement_norm: vh[0],
                combat_win_logit: vh[1],
                combat_win_prob: sigmoid_f32(vh[1]),
                expected_hp_delta: vh[2],
            },
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            vision_features: if req.return_vision_features { Some(vision) } else { None },
        })
    }

    pub async fn value(&self, req: ValueRequest) -> ApiResult<ValueResponse> {
        let t0 = Instant::now();
        let (vis_dim, hud_dim, lat_dim) = {
            let guard = self.trainer.lock().unwrap_or_else(|p| p.into_inner());
            (guard.model.cfg.vision_dim, guard.model.cfg.hud_dim, guard.model.cfg.latent_dim)
        };
        let vision_opt = match (req.latent.is_some(), req.vision_features, req.image_base64) {
            (true, _, _) => None,
            (false, Some(v), _) => Some(fit_feature_dim(v, vis_dim)),
            (false, None, Some(b64)) => Some(self.extract_vit_pooled(&b64, vis_dim).await?),
            (false, None, None) => {
                return Err(ApiError::invalid("provide latent, vision_features, or image_base64"));
            }
        };
        let guard = self.trainer.lock().unwrap_or_else(|p| p.into_inner());
        let z_t = if let Some(lat) = req.latent {
            if lat.len() != lat_dim {
                return Err(ApiError::invalid(format!("latent len {} != {}", lat.len(), lat_dim)));
            }
            Tensor::<B>::from_f32(&lat, &[1, lat_dim]).map_err(map_core_err)?
        } else {
            let vis = vision_opt.expect("checked");
            let hud = fit_feature_dim(req.hud_features, hud_dim);
            let vt = Tensor::<B>::from_f32(&vis, &[1, vis_dim]).map_err(map_core_err)?;
            let ht = Tensor::<B>::from_f32(&hud, &[1, hud_dim]).map_err(map_core_err)?;
            guard.model.encode(&vt, &ht).map_err(map_core_err)?
        };
        let v = guard.model.predict_value(&z_t).map_err(map_core_err)?;
        B::eval(&[v.inner()]).map_err(map_core_err)?;
        let vh = v.to_vec_f32().map_err(map_core_err)?;
        let est = ValueEstimate {
            expected_placement_norm: vh[0],
            combat_win_logit: vh[1],
            combat_win_prob: sigmoid_f32(vh[1]),
            expected_hp_delta: vh[2],
        };
        Ok(ValueResponse {
            expected_placement: est.expected_placement(),
            expected_placement_norm: est.expected_placement_norm,
            combat_win_prob: est.combat_win_prob,
            combat_win_logit: est.combat_win_logit,
            expected_hp_delta: est.expected_hp_delta,
            scalar_value: est.scalar_value(),
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub async fn score(&self, req: ScoreRequest) -> ApiResult<ScoreResponse> {
        let t0 = Instant::now();
        let (vis_dim, hud_dim, lat_dim, goal_dim) = {
            let guard = self.trainer.lock().unwrap_or_else(|p| p.into_inner());
            (guard.model.cfg.vision_dim, guard.model.cfg.hud_dim, guard.model.cfg.latent_dim, guard.model.cfg.goal_dim)
        };
        let vision_opt = match (req.latent.is_some(), req.vision_features, req.image_base64) {
            (true, _, _) => None,
            (false, Some(v), _) => Some(fit_feature_dim(v, vis_dim)),
            (false, None, Some(b64)) => Some(self.extract_vit_pooled(&b64, vis_dim).await?),
            (false, None, None) => {
                return Err(ApiError::invalid("provide latent, vision_features, or image_base64"));
            }
        };
        let guard = self.trainer.lock().unwrap_or_else(|p| p.into_inner());
        let z_t = if let Some(lat) = req.latent {
            if lat.len() != lat_dim {
                return Err(ApiError::invalid(format!("latent len {} != {}", lat.len(), lat_dim)));
            }
            Tensor::<B>::from_f32(&lat, &[1, lat_dim]).map_err(map_core_err)?
        } else {
            let vis = vision_opt.expect("checked");
            let hud = fit_feature_dim(req.hud_features, hud_dim);
            let vt = Tensor::<B>::from_f32(&vis, &[1, vis_dim]).map_err(map_core_err)?;
            let ht = Tensor::<B>::from_f32(&hud, &[1, hud_dim]).map_err(map_core_err)?;
            guard.model.encode(&vt, &ht).map_err(map_core_err)?
        };
        let fitted_goal = req.goal_embed.filter(|g| !g.is_empty()).map(|g| fit_feature_dim(g, goal_dim));
        let weights =
            req.weights.unwrap_or_default().with_overrides(req.causal_weight, req.value_weight, req.policy_weight);
        let ranked = guard
            .model
            .score_candidates(&z_t, &req.candidates, fitted_goal.as_deref(), &weights)
            .map_err(map_core_err)?;
        let fast_policy_entropy = ranked.first().map_or(0.0, |c| c.fast_policy_entropy);
        let max_causal_prob = ranked.iter().map(|c| c.causal_prob).fold(0.0f32, f32::max);
        let causal_floor = req.causal_prob_floor.unwrap_or(DEFAULT_CAUSAL_PROB_FLOOR);
        let k = ranked.len();
        let ent_thresh = match req.entropy_threshold {
            Some(t) => t,
            None if k > 1 => DEFAULT_NORMALIZED_ENTROPY_THRESHOLD * (k as f32).ln(),
            None => f32::INFINITY,
        };
        let escalation_reason = if ranked.is_empty() {
            Some("no_candidates".to_string())
        } else if max_causal_prob < causal_floor {
            Some("low_causal_prob".to_string())
        } else if k > 1 && fast_policy_entropy > ent_thresh {
            Some("high_policy_entropy".to_string())
        } else {
            None
        };
        let should_escalate_system2 = escalation_reason.is_some();
        Ok(ScoreResponse {
            ranked,
            fast_policy_entropy,
            max_causal_prob,
            should_escalate_system2,
            escalation_reason,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn train_step(&self, mut req: TrainStepRequest) -> ApiResult<JepaStepMetrics> {
        let metrics = {
            let mut guard = self.trainer.lock().unwrap_or_else(|p| p.into_inner());
            let goal_dim = guard.model.cfg.goal_dim;
            for tr in &mut req.transitions {
                if let Some(g) = tr.goal_embed.take() {
                    tr.goal_embed = Some(fit_feature_dim(g, goal_dim));
                }
            }
            let m = guard.train_step(&req.transitions).map_err(map_core_err)?;
            *self.last_step.lock().unwrap_or_else(|p| p.into_inner()) = Some(m);
            m
        };
        let target = self.save_dir.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some((dir, every)) = target
            && metrics.step % every == 0
        {
            self.save_checkpoint_to(&dir).map_err(map_core_err)?;
        }
        Ok(metrics)
    }

    pub fn status(&self) -> JepaStatus {
        let guard = self.trainer.lock().unwrap_or_else(|p| p.into_inner());
        let last_step = *self.last_step.lock().unwrap_or_else(|p| p.into_inner());
        JepaStatus {
            config: guard.model.cfg.clone(),
            trainable_params: guard.model.trainable_param_count(),
            total_params: guard.model.total_param_count(),
            steps: guard.steps(),
            last_step,
            shared_vit_attached: self.engine.is_some(),
        }
    }
}

fn fit_feature_dim(mut v: Vec<f32>, expected: usize) -> Vec<f32> {
    if v.len() > expected {
        v.truncate(expected);
    } else if v.len() < expected {
        v.resize(expected, 0.0);
    }
    v
}

fn map_core_err(err: Error) -> ApiError {
    ApiError::invalid(err.to_string())
}

async fn handle_encode<B: Backend>(
    State(api): State<Arc<JepaApi<B>>>,
    body: axum::body::Bytes,
) -> ApiResult<Json<EncodeResponse>> {
    let req: EncodeRequest = serde_json::from_slice(&body)?;
    Ok(Json(api.encode(req).await?))
}

async fn handle_score<B: Backend>(
    State(api): State<Arc<JepaApi<B>>>,
    body: axum::body::Bytes,
) -> ApiResult<Json<ScoreResponse>> {
    let req: ScoreRequest = serde_json::from_slice(&body)?;
    Ok(Json(api.score(req).await?))
}

async fn handle_value<B: Backend>(
    State(api): State<Arc<JepaApi<B>>>,
    body: axum::body::Bytes,
) -> ApiResult<Json<ValueResponse>> {
    let req: ValueRequest = serde_json::from_slice(&body)?;
    Ok(Json(api.value(req).await?))
}

async fn handle_train_step<B: Backend>(
    State(api): State<Arc<JepaApi<B>>>,
    body: axum::body::Bytes,
) -> ApiResult<Json<JepaStepMetrics>> {
    let req: TrainStepRequest = serde_json::from_slice(&body)?;
    Ok(Json(api.train_step(req)?))
}

async fn handle_status<B: Backend>(State(api): State<Arc<JepaApi<B>>>) -> Json<JepaStatus> {
    Json(api.status())
}
