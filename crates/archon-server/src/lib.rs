pub mod anthropic;
pub mod error;
pub mod generate;
pub mod media;
pub mod openai;
mod sse;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use archon_engine::{EngineHandle, MediaItem, SamplingParams, Weights};
use archon_models::{GenerationConfig, Processor};
use axum::Router;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::json;

pub use error::{ApiError, ApiResult, Dialect};
pub use generate::{ChoiceEnd, ChoiceRecord, Collector, Conversation, Finish, GenSpec, Piece, Prepared, StopReason};
pub use media::{MediaLoader, MediaPolicy, MediaRef, Source};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
}

impl SamplingDefaults {
    pub fn from_generation_config(g: &GenerationConfig) -> Self {
        Self { temperature: g.temperature, top_p: g.top_p, top_k: g.top_k, min_p: g.min_p }
    }

    pub fn base(&self) -> SamplingParams {
        let d = SamplingParams::default();
        SamplingParams {
            temperature: self.temperature.unwrap_or(d.temperature),
            top_p: self.top_p.unwrap_or(d.top_p),
            top_k: self.top_k.unwrap_or(d.top_k),
            min_p: self.min_p.unwrap_or(d.min_p),
            ..d
        }
    }
}

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_name: String,
    pub api_key: Option<String>,
    pub media: MediaPolicy,
    pub defaults: SamplingDefaults,
    pub max_body_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_name: "archon".into(),
            api_key: None,
            media: MediaPolicy::default(),
            defaults: SamplingDefaults::default(),
            max_body_bytes: 64 << 20,
        }
    }
}

pub const EPISODE_HEADER: &str = "x-archon-episode";
pub const ADAPTER_HEADER: &str = "x-archon-adapter";
pub const RECORD_HEADER: &str = "x-archon-record";

#[derive(Clone, Debug, PartialEq)]
pub struct Tags {
    pub episode: Option<String>,
    pub weights: Weights,
    pub record: bool,
    pub temperature: f32,
}

impl Tags {
    pub(crate) fn of(headers: &HeaderMap) -> ApiResult<Self> {
        let episode = headers
            .get(EPISODE_HEADER)
            .and_then(|v| v.to_str().ok())
            .filter(|v| !v.is_empty() && v.len() <= 128 && v.bytes().all(|b| b.is_ascii_graphic()));
        let value = |name: &str| headers.get(name).map(|v| v.to_str().unwrap_or("?").trim().to_ascii_lowercase());
        let weights = match value(ADAPTER_HEADER).as_deref() {
            None | Some("policy") => Weights::Policy,
            Some("base") => Weights::Base,
            Some(v) => return Err(ApiError::invalid(format!("{ADAPTER_HEADER}: {v:?} (expected base or policy)"))),
        };
        let record = match value(RECORD_HEADER).as_deref() {
            None | Some("1") | Some("true") => true,
            Some("0") | Some("false") => false,
            Some(v) => return Err(ApiError::invalid(format!("{RECORD_HEADER}: {v:?} (expected 0 or 1)"))),
        };
        Ok(Self { episode: episode.map(str::to_string), weights, record, temperature: 1.0 })
    }
}

#[derive(Clone, Debug)]
pub struct Interaction {
    pub id: String,
    pub dialect: Dialect,
    pub episode: Option<String>,
    pub weights: Weights,
    pub record: bool,
    pub temperature: f32,
    pub prompt: Vec<u32>,
    pub media: Vec<MediaItem>,
    pub choices: Vec<ChoiceRecord>,
}

pub trait InteractionSink: Send + Sync {
    fn record(&self, interaction: Interaction);
}

pub struct AppState {
    pub engine: EngineHandle,
    pub processor: Arc<Processor>,
    pub media: MediaLoader,
    pub config: ServerConfig,
    sink: Option<Arc<dyn InteractionSink>>,
    started: u64,
    counter: AtomicU64,
}

impl AppState {
    pub fn new(
        engine: EngineHandle,
        processor: Arc<Processor>,
        config: ServerConfig,
    ) -> archon_core::Result<Arc<Self>> {
        Self::with_sink(engine, processor, config, None)
    }

    pub fn with_sink(
        engine: EngineHandle,
        processor: Arc<Processor>,
        config: ServerConfig,
        sink: Option<Arc<dyn InteractionSink>>,
    ) -> archon_core::Result<Arc<Self>> {
        let media = MediaLoader::new(config.media.clone())?;
        let started = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        Ok(Arc::new(Self { engine, processor, media, config, sink, started, counter: AtomicU64::new(0) }))
    }

    pub fn new_id(&self, prefix: &str) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}{:016x}", splitmix64(self.started ^ splitmix64(n)))
    }

    pub fn created() -> u64 {
        SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
    }

    pub(crate) fn record(&self, id: &str, dialect: Dialect, prepared: &Prepared, collector: &Collector, tags: &Tags) {
        let Some(sink) = &self.sink else { return };
        if collector.choices.iter().any(|c| c.end.is_none()) {
            return;
        }
        sink.record(Interaction {
            id: id.to_string(),
            dialect,
            episode: tags.episode.clone(),
            weights: tags.weights,
            record: tags.record,
            temperature: tags.temperature,
            prompt: prepared.prompt.clone(),
            media: prepared.media.clone(),
            choices: collector.choices.clone(),
        });
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub fn router(state: Arc<AppState>) -> Router {
    router_with(state, Router::new())
}

pub fn router_with(state: Arc<AppState>, extra: Router) -> Router {
    let extra =
        if extra.has_routes() { extra.route_layer(middleware::from_fn_with_state(state.clone(), auth)) } else { extra };
    let api = Router::new()
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        .route("/v1/models", get(models))
        .route("/tokenize", post(openai::tokenize))
        .route("/detokenize", post(openai::detokenize))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth));
    Router::new()
        .merge(api)
        .route("/health", get(|| async { "" }))
        .route("/version", get(|| async { axum::Json(json!({"version": env!("CARGO_PKG_VERSION")})) }))
        .route("/metrics", get(metrics))
        .with_state(state.clone())
        .merge(extra)
        .layer(DefaultBodyLimit::max(state.config.max_body_bytes))
}

pub async fn serve(
    listener: tokio::net::TcpListener,
    state: Arc<AppState>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    serve_with(listener, state, Router::new(), shutdown).await
}

pub async fn serve_with(
    listener: tokio::net::TcpListener,
    state: Arc<AppState>,
    extra: Router,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(listener, router_with(state, extra)).with_graceful_shutdown(shutdown).await
}

fn presented_keys(headers: &HeaderMap) -> impl Iterator<Item = &str> {
    let bearer =
        headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer "));
    let x = headers.get("x-api-key").and_then(|v| v.to_str().ok());
    bearer.into_iter().chain(x)
}

fn same_key(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

async fn auth(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let Some(key) = &state.config.api_key else { return next.run(req).await };
    if presented_keys(req.headers()).any(|k| same_key(k.trim(), key)) {
        return next.run(req).await;
    }
    let dialect = if req.uri().path().starts_with("/v1/messages") { Dialect::Anthropic } else { Dialect::OpenAi };
    ApiError::unauthorized().with_dialect(dialect).into_response()
}

async fn models(State(state): State<Arc<AppState>>) -> Response {
    let info = state.engine.info();
    axum::Json(json!({"object": "list", "data": [{
        "id": state.config.model_name,
        "object": "model",
        "created": AppState::created(),
        "owned_by": "archon",
        "root": state.config.model_name,
        "max_model_len": info.max_model_len,
    }]}))
    .into_response()
}

async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let s = state.engine.stats();
    let rows: [(&str, &str, u64); 20] = [
        ("archon_requests_running", "gauge", s.running as u64),
        ("archon_requests_waiting", "gauge", s.waiting as u64),
        ("archon_kv_blocks_total", "gauge", s.kv_blocks_total as u64),
        ("archon_kv_blocks_used", "gauge", s.kv_blocks_used as u64),
        ("archon_kv_blocks_cached", "gauge", s.kv_blocks_cached as u64),
        ("archon_encode_cache_bytes", "gauge", s.encode_cache_bytes as u64),
        ("archon_max_model_len", "gauge", state.engine.info().max_model_len as u64),
        ("archon_steps_total", "counter", s.steps),
        ("archon_prompt_tokens_total", "counter", s.prompt_tokens),
        ("archon_cached_tokens_total", "counter", s.cached_tokens),
        ("archon_forward_tokens_total", "counter", s.forward_tokens),
        ("archon_generation_tokens_total", "counter", s.generated_tokens),
        ("archon_preemptions_total", "counter", s.preemptions),
        ("archon_media_encoded_total", "counter", s.media_encoded),
        ("archon_encode_cache_hits_total", "counter", s.encode_cache_hits),
        ("archon_step_schedule_us_total", "counter", s.time.schedule_us),
        ("archon_step_encode_us_total", "counter", s.time.encode_us),
        ("archon_step_build_us_total", "counter", s.time.build_us),
        ("archon_step_eval_us_total", "counter", s.time.eval_us),
        ("archon_step_sample_us_total", "counter", s.time.sample_us),
    ];
    let text: String = rows.iter().map(|(name, kind, v)| format!("# TYPE {name} {kind}\n{name} {v}\n")).collect();
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], text).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_compare_exactly() {
        assert!(same_key("abc", "abc"));
        assert!(!same_key("abc", "abd"));
        assert!(!same_key("abc", "ab"));
        assert!(!same_key("", "x"));
    }

    #[test]
    fn defaults_fill_only_omitted_fields() {
        let g = GenerationConfig { temperature: Some(0.7), top_k: Some(20), ..Default::default() };
        let base = SamplingDefaults::from_generation_config(&g).base();
        assert_eq!((base.temperature, base.top_k, base.top_p), (0.7, 20, 1.0));
        assert_eq!(SamplingDefaults::default().base(), SamplingParams::default());
    }
}
