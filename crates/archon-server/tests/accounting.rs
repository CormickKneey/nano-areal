mod common;

use std::sync::Arc;

use archon_engine::Weights;
use archon_server::{ADAPTER_HEADER, Dialect, EPISODE_HEADER, RECORD_HEADER, SamplingDefaults, ServerConfig};
use common::*;
use serde_json::{Value, json};

async fn recorded(config: ServerConfig) -> (Server, Arc<Recorder>) {
    let sink = Arc::new(Recorder::default());
    let s = start_with(config, Some(sink.clone())).await;
    (s, sink)
}

fn message(extra: Value) -> Value {
    merged(json!({"max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]}), extra)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_finished_generation_is_recorded_once() {
    let (s, sink) = recorded(ServerConfig::default()).await;
    let (_, r) = s.post("/v1/chat/completions", &image_chat(json!({"return_token_ids": true, "logprobs": true}))).await;
    let headers = [(EPISODE_HEADER, "ep-1"), (ADAPTER_HEADER, "base"), (RECORD_HEADER, "0")];
    let r2 = s
        .http
        .post(format!("{}/v1/messages", s.url))
        .header(headers[0].0, headers[0].1)
        .header(headers[1].0, headers[1].1)
        .header(headers[2].0, headers[2].1)
        .json(&message(json!({"max_tokens": 3, "stream": true, "temperature": 0.7})))
        .send()
        .await
        .unwrap();
    assert!(r2.text().await.unwrap().contains("message_stop"));
    let got = sink.take();
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].id, r["id"].as_str().unwrap());
    assert_eq!(got[0].dialect, Dialect::OpenAi);
    assert_eq!(got[0].prompt, ids(&r["prompt_token_ids"]));
    assert_eq!(got[0].media.len(), 1);
    assert_eq!((got[0].episode.as_deref(), got[1].episode.as_deref()), (None, Some("ep-1")));
    assert_eq!((got[0].weights, got[0].record, got[0].temperature), (Weights::Policy, true, 0.0));
    assert_eq!((got[1].weights, got[1].record, got[1].temperature), (Weights::Base, false, 0.7));
    let tokens: Vec<u32> = got[0].choices[0].tokens.iter().map(|t| t.id).collect();
    assert_eq!(tokens, ids(&r["choices"][0]["token_ids"]));
    assert_eq!(got[0].choices[0].content, r["choices"][0]["message"]["content"].as_str().unwrap());
    let lps: Vec<f32> = r["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["logprob"].as_f64().unwrap() as f32)
        .collect();
    assert_eq!(lps, got[0].choices[0].tokens.iter().map(|t| t.logprob).collect::<Vec<_>>());
    assert_eq!(got[1].dialect, Dialect::Anthropic);
    assert!(got[1].id.starts_with("msg_"));
    assert!(got[1].media.is_empty());
    assert_eq!(got[1].choices[0].tokens.len(), 3);
    assert!(got.iter().all(|i| i.choices.iter().all(|c| c.end.is_some())));
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn n_choices_are_recorded_as_one_interaction() {
    let (s, sink) = recorded(ServerConfig::default()).await;
    for stream in [false, true] {
        let body = text_chat(json!({"n": 3, "max_tokens": 2, "temperature": 1.0, "seed": 5, "stream": stream}));
        if stream {
            s.stream("/v1/chat/completions", &body).await;
        } else {
            s.post("/v1/chat/completions", &body).await;
        }
        let got = sink.take();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].choices.len(), 3);
        assert!(got[0].choices.iter().all(|c| c.tokens.len() == 2 && c.end.is_some()));
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn episode_tags_are_short_printable_ascii() {
    let (s, sink) = recorded(ServerConfig::default()).await;
    let long = "e".repeat(128);
    let too_long = "e".repeat(129);
    let cases = [
        (Some("ep-1"), Some("ep-1")),
        (Some("a:b/c#1"), Some("a:b/c#1")),
        (Some(long.as_str()), Some(long.as_str())),
        (Some(too_long.as_str()), None),
        (Some(""), None),
        (Some("a b"), None),
        (None, None),
    ];
    for (header, want) in cases {
        let headers: Vec<(&str, &str)> = header.map(|h| (EPISODE_HEADER, h)).into_iter().collect();
        let (status, r) = s.post_with("/v1/chat/completions", &headers, &text_chat(json!({"max_tokens": 1}))).await;
        assert_eq!(status, 200, "{r}");
        let got = sink.take();
        assert_eq!(got[0].episode.as_deref(), want, "{header:?}");
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adapter_and_record_headers_are_case_insensitive() {
    let (s, sink) = recorded(ServerConfig::default()).await;
    let cases = [
        (vec![], Weights::Policy, true),
        (vec![(ADAPTER_HEADER, "policy")], Weights::Policy, true),
        (vec![(ADAPTER_HEADER, "BASE")], Weights::Base, true),
        (vec![(ADAPTER_HEADER, "Policy")], Weights::Policy, true),
        (vec![(RECORD_HEADER, "1")], Weights::Policy, true),
        (vec![(RECORD_HEADER, "TRUE")], Weights::Policy, true),
        (vec![(RECORD_HEADER, "0")], Weights::Policy, false),
        (vec![(RECORD_HEADER, "False"), (ADAPTER_HEADER, "base")], Weights::Base, false),
    ];
    for (headers, weights, record) in cases {
        for path in ["/v1/chat/completions", "/v1/messages"] {
            let (status, r) = s.post_with(path, &headers, &text_chat(json!({"max_tokens": 1}))).await;
            assert_eq!(status, 200, "{headers:?}: {r}");
            let got = sink.take();
            assert_eq!((got[0].weights, got[0].record), (weights, record), "{path} {headers:?}");
        }
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn invalid_tag_headers_are_rejected_in_the_request_dialect() {
    let (s, sink) = recorded(ServerConfig::default()).await;
    let cases = [
        (ADAPTER_HEADER, "lora", "x-archon-adapter: \"lora\" (expected base or policy)"),
        (ADAPTER_HEADER, "", "x-archon-adapter: \"\" (expected base or policy)"),
        (RECORD_HEADER, "maybe", "x-archon-record: \"maybe\" (expected 0 or 1)"),
        (RECORD_HEADER, "yes", "x-archon-record: \"yes\" (expected 0 or 1)"),
    ];
    for (name, value, needle) in cases {
        let (status, r) = s.post_with("/v1/chat/completions", &[(name, value)], &text_chat(json!({}))).await;
        assert_openai_error(status, &r, 400, needle);
        assert_eq!(r["error"]["type"], "invalid_request_error");
        let (status, r) = s.post_with("/v1/messages", &[(name, value)], &message(json!({}))).await;
        assert_anthropic_error(status, &r, 400, "invalid_request_error", needle);
    }
    assert!(sink.take().is_empty());
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recorded_temperature_is_the_resolved_one() {
    let defaults = SamplingDefaults { temperature: Some(0.3), ..SamplingDefaults::default() };
    let (s, sink) = recorded(ServerConfig { defaults, ..ServerConfig::default() }).await;
    let chat = json!({"model": "tiny", "messages": text_messages(), "max_tokens": 1});
    let cases = [
        ("/v1/chat/completions", chat.clone(), 0.3),
        ("/v1/chat/completions", merged(chat, json!({"temperature": 1.5})), 1.5),
        ("/v1/messages", message(json!({})), 0.3),
        ("/v1/messages", message(json!({"temperature": 0})), 0.0),
    ];
    for (path, body, temperature) in cases {
        let (status, r) = s.post(path, &body).await;
        assert_eq!(status, 200, "{r}");
        assert_eq!(sink.take()[0].temperature, temperature, "{path} {body}");
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_finished_generations_are_recorded() {
    let (s, sink) = recorded(ServerConfig::default()).await;
    s.post("/v1/messages/count_tokens", &message(json!({}))).await;
    s.post("/tokenize", &json!({"messages": text_messages()})).await;
    s.post("/v1/chat/completions", &text_chat(json!({"max_tokens": 0}))).await;
    s.post("/v1/messages", &message(json!({"top_p": 0}))).await;
    let prompt_len = s.prompt_len(&text_messages());
    let room = s.state.engine.info().max_model_len - prompt_len;
    s.script_after(prompt_len, &emit(&vec![s.encode("a")[0]; room]));
    let bodies = [
        ("/v1/chat/completions", text_chat(json!({"max_tokens": null, "ignore_eos": true, "stream": true}))),
        ("/v1/messages", message(json!({"max_tokens": room, "temperature": 0, "stream": true}))),
    ];
    for (path, body) in bodies {
        let mut r = s.http.post(format!("{}{path}", s.url)).json(&body).send().await.unwrap();
        assert!(r.chunk().await.unwrap().is_some());
        drop(r);
        s.wait_idle().await;
    }
    assert!(sink.take().is_empty());
}
