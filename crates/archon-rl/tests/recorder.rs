//! `EpisodeRecorder` behind the real server: an agent's chat turns, tagged
//! with `x-archon-episode`, become trajectories carrying exactly the served
//! tokens and logprobs; a turn whose prompt extends the previous sequence
//! chains into the same trajectory, otherwise it starts a new one.

use std::path::PathBuf;
use std::sync::Arc;

use archon_core::{DType, Model, Result};
use archon_engine::{EngineConfig, EngineHandle};
use archon_models::{LoadOptions, ProcessorOptions};
use archon_reference::Reference;
use archon_rl::EpisodeRecorder;
use archon_server::{AppState, EPISODE_HEADER, InteractionSink, ServerConfig};
use serde_json::{Value, json};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl")
}

fn load() -> Result<Arc<dyn Model<Reference>>> {
    archon_models::load::<Reference>(fixture(), &LoadOptions { dtype: DType::F32 }).map(Arc::from)
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

fn logprobs(choice: &Value) -> Vec<f32> {
    choice["logprobs"]["content"].as_array().unwrap().iter().map(|e| e["logprob"].as_f64().unwrap() as f32).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn episodes_become_trajectories() {
    let cfg = EngineConfig { block_size: 4, num_blocks: Some(256), max_batched_tokens: 32, ..EngineConfig::default() };
    let engine = EngineHandle::spawn::<Reference, _>(cfg, load).unwrap();
    let processor = Arc::new(archon_models::load_processor(fixture(), &ProcessorOptions::default()).unwrap());
    let recorder = Arc::new(EpisodeRecorder::new());
    let sink: Arc<dyn InteractionSink> = recorder.clone();
    let state = AppState::with_sink(engine, processor, ServerConfig::default(), Some(sink)).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1/chat/completions", listener.local_addr().unwrap());
    tokio::spawn(archon_server::serve(listener, state, std::future::pending()));
    let http = reqwest::Client::new();
    let chat = |messages: Value, episode: Option<&'static str>| {
        let body = json!({
            "messages": messages, "max_tokens": 4, "temperature": 0.9, "seed": 3,
            "logprobs": true, "return_token_ids": true,
        });
        let mut req = http.post(&url).json(&body);
        if let Some(e) = episode {
            req = req.header(EPISODE_HEADER, e);
        }
        async move { req.send().await.unwrap().json::<Value>().await.unwrap() }
    };

    let first = json!([{"role": "user", "content": "count the cubes"}]);
    let r1 = chat(first.clone(), Some("ep-a")).await;
    let reply = r1["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    let second = json!([
        {"role": "user", "content": "count the cubes"},
        {"role": "assistant", "content": reply},
        {"role": "user", "content": "again"},
    ]);
    let r2 = chat(second, Some("ep-a")).await;
    chat(first.clone(), None).await;
    chat(first, Some("ep-b")).await;
    assert_eq!(recorder.open(), 2, "untagged requests are not recorded");
    recorder.discard("ep-b");
    assert_eq!(recorder.open(), 1);

    let (p1, o1) = (ids(&r1["prompt_token_ids"]), ids(&r1["choices"][0]["token_ids"]));
    let (p2, o2) = (ids(&r2["prompt_token_ids"]), ids(&r2["choices"][0]["token_ids"]));
    let (l1, l2) = (logprobs(&r1["choices"][0]), logprobs(&r2["choices"][0]));
    let seq1: Vec<u32> = p1.iter().chain(&o1).copied().collect();
    let chained = p2.starts_with(&seq1);

    let ts = recorder.finish("ep-a", "task", "g0", 1.0);
    assert_eq!(recorder.open(), 0);
    for t in &ts {
        t.validate().unwrap();
        assert_eq!(t.reward, 1.0);
        assert_eq!(t.group, "g0");
    }
    let sampled = |t: &archon_rl::Trajectory| -> (Vec<u32>, Vec<f32>) {
        let c = &t.tokens[t.prompt_len..];
        c.iter().zip(&t.mask).zip(&t.logprobs).filter(|((_, m), _)| **m != 0.0).map(|((&id, _), &lp)| (id, lp)).unzip()
    };
    if chained {
        assert_eq!(ts.len(), 1);
        let t = &ts[0];
        assert_eq!(&t.tokens[..t.prompt_len], &p1[..]);
        assert_eq!(t.tokens, [&p2[..], &o2[..]].concat());
        let (got, lps) = sampled(t);
        assert_eq!(got, [&o1[..], &o2[..]].concat());
        assert_eq!(lps, [&l1[..], &l2[..]].concat());
        assert_eq!(t.info["turns"], 2.0);
    } else {
        assert_eq!(ts.len(), 2);
        assert_eq!(ts[0].tokens, seq1);
        assert_eq!(ts[1].tokens, [&p2[..], &o2[..]].concat());
        assert_eq!(sampled(&ts[0]), (o1, l1));
        assert_eq!(sampled(&ts[1]), (o2, l2));
    }
}
