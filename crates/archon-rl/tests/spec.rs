use std::path::PathBuf;
use std::sync::Arc;

use archon_core::{DType, Model};
use archon_engine::{EngineConfig, EngineHandle, TokenOutput};
use archon_models::LoadOptions;
use archon_reference::Reference;
use archon_rl::{AgentApi, EpisodeRecorder, EpisodeReward, Finish, Group, SubmitGroup, Trajectory};
use serde_json::Value;

fn vectors(module: &str) -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../formal/vectors").join(format!("{module}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).expect("vector file is a JSON list of cases")
}

fn cases(name: &str) -> Vec<(Value, Value)> {
    let found: Vec<_> = vectors("rl")
        .into_iter()
        .filter(|c| c["input"]["fn"] == name)
        .map(|c| (c["input"].clone(), c["output"].clone()))
        .collect();
    assert!(!found.is_empty(), "no {name} cases");
    found
}

fn trajectory(head: Option<u64>) -> Trajectory {
    let tokens: Vec<TokenOutput> =
        head.into_iter().map(|v| TokenOutput { id: 2, logprob: -0.5, top: vec![], policy_version: v }).collect();
    Trajectory::sampled("t".into(), "t".into(), "g".into(), vec![1], vec![], &tokens, Finish::Stop)
}

#[test]
fn group_is_stale_iff_its_earliest_head_is_offpolicy() {
    for (input, out) in cases("is_stale") {
        let heads = input["heads"].as_array().expect("heads");
        let group = Group { index: 0, trajectories: heads.iter().map(|h| trajectory(h.as_u64())).collect() };
        let version = input["version"].as_u64().expect("version");
        let max = input["max"].as_u64().expect("max");
        assert_eq!(group.is_stale(version, max), out.as_bool().expect("verdict"), "{input}");
    }
}

fn value(v: &Value) -> f64 {
    match v.as_str() {
        Some("nan") => f64::NAN,
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        Some(other) => panic!("unknown value {other}"),
        None => v.as_i64().expect("integer value") as f64,
    }
}

fn episode(e: &Value) -> EpisodeReward {
    EpisodeReward {
        id: e["id"].as_str().expect("episode id").to_owned(),
        reward: value(&e["reward"]),
        group: None,
        advantage: (!e["advantage"].is_null()).then(|| value(&e["advantage"])),
        ..EpisodeReward::default()
    }
}

fn engine() -> EngineHandle {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl");
    let cfg = EngineConfig { block_size: 4, num_blocks: Some(64), max_batched_tokens: 64, ..EngineConfig::default() };
    EngineHandle::spawn::<Reference, _>(cfg, move || {
        archon_models::load::<Reference>(fixture, &LoadOptions { dtype: DType::F32 })
            .map(|m| Arc::from(m) as Arc<dyn Model<Reference>>)
    })
    .expect("engine")
}

fn reply(r: Result<archon_rl::Submitted, archon_server::ApiError>) -> Value {
    match r {
        Ok(_) => serde_json::json!({"status": 200}),
        Err(e) => serde_json::json!({"status": e.status.as_u16(), "message": e.message}),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn submissions_follow_the_spec_state_machine() {
    let engine = engine();
    for (input, out) in cases("submit") {
        let api = AgentApi::new(engine.clone(), Arc::new(EpisodeRecorder::new()), 2);
        let mut replies = vec![];
        for step in input["steps"].as_array().expect("steps") {
            if step == "close" {
                api.close();
                replies.push(serde_json::json!({"status": 200}));
                continue;
            }
            let episodes = step["submit"].as_array().expect("submit step").iter().map(episode).collect();
            replies.push(reply(api.submit(SubmitGroup { task: None, episodes }).await));
        }
        assert_eq!(Value::Array(replies), out, "{input}");
    }
}
