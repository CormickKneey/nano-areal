mod common;

use std::collections::HashSet;

use archon_engine::{SamplingParams, TokenOutput, Usage};
use archon_models::GenerationConfig;
use archon_server::{AppState, ChoiceEnd, Collector, Finish, Piece, SamplingDefaults, ServerConfig};
use common::*;
use serde_json::json;

#[test]
fn generation_config_defaults_fill_only_omitted_fields() {
    let g = GenerationConfig { temperature: Some(0.7), top_k: Some(20), ..Default::default() };
    let defaults = SamplingDefaults::from_generation_config(&g);
    assert_eq!(defaults, SamplingDefaults { temperature: Some(0.7), top_k: Some(20), ..SamplingDefaults::default() });
    let base = defaults.base();
    let d = SamplingParams::default();
    assert_eq!((base.temperature, base.top_k, base.top_p, base.min_p), (0.7, 20, d.top_p, d.min_p));
    assert_eq!(SamplingParams { temperature: d.temperature, top_k: d.top_k, ..base }, d);
    assert_eq!(SamplingDefaults::default().base(), d);
    let all = SamplingDefaults { temperature: Some(0.5), top_p: Some(0.9), top_k: Some(3), min_p: Some(0.1) }.base();
    assert_eq!((all.temperature, all.top_p, all.top_k, all.min_p), (0.5, 0.9, 3, 0.1));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_tokens_resolve_within_the_model_length() {
    let s = start().await;
    let max_len = s.state.engine.info().max_model_len;
    let cases: [(Option<usize>, usize, Result<usize, String>); 7] = [
        (None, 10, Ok(max_len - 10)),
        (None, max_len - 1, Ok(1)),
        (Some(5), 10, Ok(5)),
        (Some(max_len - 10), 10, Ok(max_len - 10)),
        (
            Some(max_len - 9),
            10,
            Err(format!("prompt of 10 tokens + max_tokens {} exceeds the model length {max_len}", max_len - 9)),
        ),
        (Some(0), 10, Err("max_tokens must be at least 1".into())),
        (Some(1), max_len, Err(format!("prompt of {max_len} tokens leaves no room in the model length {max_len}"))),
    ];
    for (max_tokens, prompt_len, want) in cases {
        let mut sampling = SamplingParams::default();
        let got = s.state.resolve_sampling(&mut sampling, max_tokens, prompt_len);
        match want {
            Ok(m) => {
                assert!(got.is_ok(), "{max_tokens:?} {prompt_len}: {got:?}");
                assert_eq!(sampling.max_tokens, m);
            }
            Err(message) => {
                let e = got.unwrap_err();
                assert_eq!((e.status.as_u16(), e.message), (400, message));
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resolved_sampling_is_validated_against_the_vocab() {
    let s = start().await;
    let vocab = s.state.engine.info().vocab_size as u32;
    let cases = [
        (SamplingParams { temperature: -1.0, ..SamplingParams::default() }, "sampling: temperature -1"),
        (SamplingParams { logit_bias: vec![(vocab, 1.0)], ..SamplingParams::default() }, "outside vocab"),
        (SamplingParams { stop_token_ids: vec![vocab], ..SamplingParams::default() }, "outside vocab"),
    ];
    for (mut sampling, needle) in cases {
        let e = s.state.resolve_sampling(&mut sampling, Some(1), 10).unwrap_err();
        assert_eq!(e.status.as_u16(), 400);
        assert!(e.message.contains(needle), "{needle:?} not in {:?}", e.message);
    }
    let mut ok = SamplingParams { logit_bias: vec![(vocab - 1, 1.0)], ..SamplingParams::default() };
    s.state.resolve_sampling(&mut ok, Some(1), 10).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn server_defaults_apply_to_omitted_request_fields() {
    let defaults = SamplingDefaults { top_k: Some(1), ..SamplingDefaults::default() };
    let s = start_with(ServerConfig { model_name: "tiny".into(), defaults, ..ServerConfig::default() }, None).await;
    let (_, greedy) = s.post("/v1/chat/completions", &image_chat(json!({"return_token_ids": true}))).await;
    for seed in [1, 2, 3] {
        let body = image_chat(json!({"return_token_ids": true, "temperature": 1.0, "seed": seed}));
        let (_, r) = s.post("/v1/chat/completions", &body).await;
        assert_eq!(r["choices"][0]["token_ids"], greedy["choices"][0]["token_ids"], "seed {seed}");
    }

    let defaults = SamplingDefaults { top_p: Some(2.0), ..SamplingDefaults::default() };
    let s = start_with(ServerConfig { model_name: "tiny".into(), defaults, ..ServerConfig::default() }, None).await;
    let (status, r) = s.post("/v1/chat/completions", &text_chat(json!({}))).await;
    assert_openai_error(status, &r, 400, "sampling: top_p 2 not in (0, 1]");
    let (status, r) = s.post("/v1/chat/completions", &text_chat(json!({"top_p": 0.9}))).await;
    assert_eq!(status, 200, "{r}");
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ids_are_prefixed_unique_hex() {
    let s = start().await;
    let ids: Vec<String> = (0..1000).map(|_| s.state.new_id("x-")).collect();
    assert!(ids.iter().all(|id| id.len() == 18 && id[2..].bytes().all(|b| b.is_ascii_hexdigit())));
    assert!(ids.iter().all(|id| id.starts_with("x-")));
    assert_eq!(ids.iter().collect::<HashSet<_>>().len(), ids.len());
    let other = start().await;
    assert_ne!(other.state.new_id("x-"), ids[0]);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    assert!(AppState::created().abs_diff(now) <= 1);
}

fn token(id: u32) -> TokenOutput {
    TokenOutput { id, logprob: -0.5, top: vec![], policy_version: 0 }
}

fn end(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> ChoiceEnd {
    ChoiceEnd {
        finish: Finish::Length,
        stop_reason: None,
        tool_calls: vec![],
        usage: Usage { prompt_tokens, completion_tokens, cached_tokens },
    }
}

#[test]
fn collected_usage_counts_the_prompt_once_and_sums_completions() {
    let mut c = Collector::new(3);
    assert_eq!(c.usage(), Usage::default());
    c.push(&Piece::Delta { index: 1, text: "a".into(), tokens: vec![token(97)] });
    c.push(&Piece::Delta { index: 1, text: "b".into(), tokens: vec![token(98)] });
    c.push(&Piece::Delta { index: 1, text: "".into(), tokens: vec![] });
    c.push(&Piece::Done { index: 1, end: end(7, 2, 4) });
    c.push(&Piece::Done { index: 2, end: end(7, 5, 4) });
    c.push(&Piece::Error(archon_server::ApiError::internal("ignored")));
    assert_eq!(c.choices[1].content, "ab");
    assert_eq!(c.choices[1].tokens.iter().map(|t| t.id).collect::<Vec<_>>(), [97, 98]);
    assert!(c.choices[0].end.is_none() && c.choices[0].content.is_empty());
    assert_eq!(c.usage(), Usage { prompt_tokens: 7, completion_tokens: 7, cached_tokens: 4 });
    assert_eq!(Collector::new(0).usage(), Usage::default());
}
