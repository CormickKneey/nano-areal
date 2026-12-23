//! The agent API end to end on the reference backend: an HTTP agent chats
//! with the real server (untagged and tagged), rewards its episodes over
//! `/v1/rl/groups`, and the runner trains on them; base-weight, opted-out
//! and other-temperature requests are never trained on.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use archon_core::{DType, Model};
use archon_engine::{EngineConfig, EngineHandle};
use archon_models::{LoadOptions, ProcessorOptions};
use archon_reference::Reference;
use archon_rl::{AgentApi, EpisodeRecorder, RecorderConfig, RunConfig, Truncation};
use archon_server::{ADAPTER_HEADER, AppState, EPISODE_HEADER, InteractionSink, RECORD_HEADER, ServerConfig};
use archon_train::{AdamWConfig, Grad, Lora, LoraConfig, LossConfig, LossKind, TrainConfig, Trainer};
use serde_json::{Value, json};

const T: f32 = 0.9;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl")
}

struct Setup {
    engine: EngineHandle,
    recorder: Arc<EpisodeRecorder>,
    api: Arc<AgentApi>,
    base: String,
}

async fn setup() -> Setup {
    let cfg = EngineConfig { block_size: 4, num_blocks: Some(256), max_batched_tokens: 64, ..EngineConfig::default() };
    let engine = EngineHandle::spawn::<Grad<Reference>, _>(cfg, || {
        archon_models::load::<Grad<Reference>>(fixture(), &LoadOptions { dtype: DType::F32 })
            .map(|m| Arc::from(m) as Arc<dyn Model<Grad<Reference>>>)
    })
    .unwrap();
    let processor = Arc::new(archon_models::load_processor(fixture(), &ProcessorOptions::default()).unwrap());
    let recorder = Arc::new(EpisodeRecorder::with_config(RecorderConfig {
        untagged: true,
        temperature: Some(T),
        capacity: Some(16),
    }));
    let api = AgentApi::new(engine.clone(), recorder.clone(), 2);
    let sink: Arc<dyn InteractionSink> = recorder.clone();
    let state = AppState::with_sink(engine.clone(), processor, ServerConfig::default(), Some(sink)).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(archon_server::serve_with(listener, state, api.router(), std::future::pending()));
    Setup { engine, recorder, api, base }
}

fn init() -> impl FnOnce(&Arc<dyn Model<Grad<Reference>>>) -> archon_core::Result<Trainer<Reference>> + Send + 'static {
    let train = TrainConfig {
        loss: LossConfig { kind: LossKind::Grpo, kl_coef: 0.0, ..LossConfig::default() },
        optim: AdamWConfig { lr: 1e-2, ..AdamWConfig::default() },
        temperature: T,
        ..TrainConfig::default()
    };
    let lora = LoraConfig { rank: 4, alpha: 8.0, targets: vec!["q_proj".into(), "v_proj".into()] };
    move |m| Trainer::new(m.clone(), Lora::<Reference>::init(lora, &m.adapter_sites(), 3)?, train)
}

async fn chat(base: &str, text: &str, temperature: f32, headers: &[(&str, &str)]) -> String {
    let body = json!({
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 4, "temperature": temperature, "seed": 5, "ignore_eos": true,
    });
    let mut req = reqwest::Client::new().post(format!("{base}/v1/chat/completions")).json(&body);
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    let r = req.send().await.unwrap();
    assert_eq!(r.status(), 200);
    r.json::<Value>().await.unwrap()["id"].as_str().unwrap().to_string()
}

async fn post(base: &str, path: &str, body: Value) -> (u16, Value) {
    let r = reqwest::Client::new().post(format!("{base}{path}")).json(&body).send().await.unwrap();
    (r.status().as_u16(), r.json::<Value>().await.unwrap())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn agent_rewards_train_the_served_policy() {
    let Setup { engine, recorder, api, base } = setup().await;
    let run_cfg = RunConfig {
        steps: 2,
        groups_per_step: 1,
        max_offpolicyness: 1,
        max_inflight: 2,
        truncation: Truncation::Keep,
        ..RunConfig::default()
    };
    let hooks = api.hooks(None);
    let runner =
        tokio::spawn(archon_rl::run_with::<Reference, _>(engine.clone(), init(), api.clone(), None, run_cfg, hooks));

    let a = chat(&base, "count the cubes", T, &[]).await;
    let b = chat(&base, "count the spheres", T, &[]).await;
    chat(&base, "tagged", T, &[(EPISODE_HEADER, "ep-1")]).await;
    chat(&base, "tagged again", T, &[(EPISODE_HEADER, "ep-1")]).await;
    let based = chat(&base, "base", T, &[(ADAPTER_HEADER, "base")]).await;
    let opted_out = chat(&base, "ui", T, &[(RECORD_HEADER, "0")]).await;
    let greedy = chat(&base, "eval", 0.0, &[]).await;
    let dropped = chat(&base, "dropped", T, &[]).await;
    let stats = recorder.stats();
    assert_eq!(
        (stats.recorded, stats.skipped_base, stats.skipped_opt_out, stats.skipped_temperature),
        (5, 1, 1, 1),
        "{stats:?}"
    );
    assert_eq!(recorder.open(), 4);

    let (status, r) = post(&base, "/v1/rl/discard", json!({"ids": [dropped, "nope"]})).await;
    assert_eq!((status, r["discarded"].as_u64()), (200, Some(1)));
    let (status, _) =
        post(&base, "/v1/rl/groups", json!({"episodes": [{"id": a, "reward": 1}, {"id": a, "reward": 0}]})).await;
    assert_eq!(status, 400, "duplicate ids");
    let mixed = json!({"episodes": [{"id": a, "reward": 1, "advantage": 1.0}, {"id": b, "reward": 0}]});
    let (status, _) = post(&base, "/v1/rl/groups", mixed).await;
    assert_eq!(status, 400, "advantage on some episodes only");

    let episodes = json!([
        {"id": a, "reward": 1.0}, {"id": b, "reward": 0.0},
        {"id": based, "reward": 1.0}, {"id": opted_out, "reward": 1.0}, {"id": greedy, "reward": 1.0},
    ]);
    let (status, r) = post(&base, "/v1/rl/groups", json!({"task": "count", "episodes": episodes})).await;
    assert_eq!(status, 200, "{r}");
    assert_eq!(r["trajectories"], 2);
    assert_eq!(r["missing"], json!([based, opted_out, greedy]));
    let (status, _) =
        post(&base, "/v1/rl/groups", json!({"episodes": [{"id": "ep-1", "reward": 1.0, "advantage": 0.5}]})).await;
    assert_eq!(status, 400, "the run's first submission had no advantages");
    let (status, r) = post(&base, "/v1/rl/groups", json!({"episodes": [{"id": "ep-1", "reward": 1.0}]})).await;
    assert_eq!(status, 200, "{r}");
    assert!(r["trajectories"].as_u64().unwrap() >= 1, "{r}");
    assert_eq!(recorder.open(), 0);

    let summary = tokio::time::timeout(Duration::from_secs(120), runner).await.unwrap().unwrap().unwrap();
    assert_eq!(summary.steps.len(), 2);
    assert_eq!(summary.steps[0].trajectories, 2);
    assert_eq!(summary.steps[0].reward_mean, 0.5);
    let status: Value =
        reqwest::Client::new().get(format!("{base}/v1/rl/status")).send().await.unwrap().json().await.unwrap();
    assert_eq!(status["version"], summary.version);
    assert_eq!(status["steps"], 2);
    assert_eq!(status["last_step"]["version"], summary.version);
    assert_eq!(status["submitted"]["groups"], 2);
    assert_eq!(status["submitted"]["missing"], 3);
    assert_eq!(status["recorder"]["recorded"], 5);
    assert!(summary.version >= 2, "{summary:?}");

    assert_eq!(engine.stats().policy_version, summary.version);
}

/// An open-ended run (`steps: u64::MAX`) ends on its stop signal after the
/// current step and saves the adapter.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stop_ends_an_open_ended_run() {
    let Setup { engine, api, base, .. } = setup().await;
    let out = std::env::temp_dir().join(format!("archon-rl-agent-stop-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let run_cfg = RunConfig { steps: u64::MAX, out: Some(out.clone()), ..RunConfig::default() };
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let hooks = api.hooks(Some(Box::pin(async {
        let _ = stopped.await;
    })));
    let runner = tokio::spawn(archon_rl::run_with::<Reference, _>(engine, init(), api.clone(), None, run_cfg, hooks));
    let a = chat(&base, "one", T, &[]).await;
    let (status, _) = post(&base, "/v1/rl/groups", json!({"episodes": [{"id": a, "reward": 1.0}]})).await;
    assert_eq!(status, 200);
    while api.status().steps < 1 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    stop.send(()).unwrap();
    let summary = tokio::time::timeout(Duration::from_secs(60), runner).await.unwrap().unwrap().unwrap();
    assert_eq!(summary.steps.len(), 1);
    assert!(out.join("adapter").join("adapter_model.safetensors").exists());

    // Nothing trains on submissions any more: a blocked one fails, so does a new one.
    let (b, c, d) = (chat(&base, "b", T, &[]).await, chat(&base, "c", T, &[]).await, chat(&base, "d", T, &[]).await);
    for id in [&b, &c] {
        let (status, _) = post(&base, "/v1/rl/groups", json!({"episodes": [{"id": id, "reward": 1.0}]})).await;
        assert_eq!(status, 200, "queued");
    }
    let blocked = tokio::spawn({
        let base = base.clone();
        async move { post(&base, "/v1/rl/groups", json!({"episodes": [{"id": d, "reward": 1.0}]})).await.0 }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!blocked.is_finished());
    api.close();
    assert_eq!(blocked.await.unwrap(), 503);
    let (status, _) = post(&base, "/v1/rl/groups", json!({"episodes": [{"id": "x", "reward": 1.0}]})).await;
    assert_eq!(status, 503);
    let _ = std::fs::remove_dir_all(&out);
}
