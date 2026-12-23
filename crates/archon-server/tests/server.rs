//! End-to-end serving on the reference backend and the tiny Qwen3-VL (and
//! Qwen2.5-Omni, for audio) fixtures: a real HTTP server on 127.0.0.1, driven
//! with reqwest.
//!
//! The proxy contract: prompt ids are exactly the template's ids, output ids
//! are exactly the engine's (and carry its logprobs), usage agrees with both,
//! streaming and non-streaming agree, and anything unsupported fails closed.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use archon_core::{Audio, DType, Media, Model, Result, Video};
use archon_engine::{EngineConfig, EngineHandle, MediaItem, Request, SamplingParams, Weights};
use archon_models::{LoadOptions, ProcessorOptions};
use archon_reference::Reference;
use archon_server::{AppState, Interaction, InteractionSink, ServerConfig};
use archon_tokenizer::RenderOptions;
use base64::Engine as _;
use serde_json::{Value, json};
use tokio::sync::oneshot;

fn fixture_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures").join(name)
}

fn fixture() -> PathBuf {
    fixture_dir("tiny-qwen3-vl")
}

fn load_from(dir: PathBuf) -> Result<Arc<dyn Model<Reference>>> {
    archon_models::load::<Reference>(dir, &LoadOptions { dtype: DType::F32 }).map(Arc::from)
}

fn engine_config() -> EngineConfig {
    EngineConfig { block_size: 4, num_blocks: Some(128), max_batched_tokens: 32, ..EngineConfig::default() }
}

#[derive(Default)]
struct Recorder(Mutex<Vec<Interaction>>);

impl InteractionSink for Recorder {
    fn record(&self, i: Interaction) {
        self.0.lock().unwrap().push(i);
    }
}

struct Server {
    url: String,
    state: Arc<AppState>,
    http: reqwest::Client,
    _stop: oneshot::Sender<()>,
}

async fn start_with(config: ServerConfig, sink: Option<Arc<dyn InteractionSink>>) -> Server {
    start_on(fixture(), engine_config(), config, sink).await
}

async fn start_on(
    dir: PathBuf,
    engine: EngineConfig,
    config: ServerConfig,
    sink: Option<Arc<dyn InteractionSink>>,
) -> Server {
    let model_dir = dir.clone();
    let engine = EngineHandle::spawn::<Reference, _>(engine, move || load_from(model_dir)).unwrap();
    let processor = Arc::new(archon_models::load_processor(dir, &ProcessorOptions::default()).unwrap());
    let state = AppState::with_sink(engine, processor, config, sink).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = oneshot::channel::<()>();
    tokio::spawn(archon_server::serve(listener, state.clone(), async {
        let _ = stopped.await;
    }));
    Server { url, state, http: reqwest::Client::new(), _stop: stop }
}

async fn start() -> Server {
    start_with(ServerConfig { model_name: "tiny".into(), ..ServerConfig::default() }, None).await
}

impl Server {
    async fn post(&self, path: &str, body: &Value) -> (u16, Value) {
        let r = self.http.post(format!("{}{path}", self.url)).json(body).send().await.unwrap();
        let status = r.status().as_u16();
        (status, r.json().await.unwrap())
    }

    /// SSE `(event name, data)` pairs of a streamed request.
    async fn stream(&self, path: &str, body: &Value) -> Vec<(Option<String>, String)> {
        let r = self.http.post(format!("{}{path}", self.url)).json(body).send().await.unwrap();
        assert_eq!(r.status(), 200);
        assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
        let text = r.text().await.unwrap();
        text.split("\n\n")
            .filter(|e| !e.trim().is_empty())
            .map(|e| {
                let mut name = None;
                let mut data = String::new();
                for line in e.lines() {
                    if let Some(n) = line.strip_prefix("event: ") {
                        name = Some(n.to_string());
                    } else if let Some(d) = line.strip_prefix("data: ") {
                        data.push_str(d);
                    }
                }
                (name, data)
            })
            .collect()
    }

    async fn wait_idle(&self) {
        let start = Instant::now();
        loop {
            let s = self.state.engine.stats();
            if s.running == 0 && s.waiting == 0 && s.kv_blocks_used == 0 {
                return;
            }
            assert!(start.elapsed() < Duration::from_secs(10), "engine never went idle: {s:?}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}

fn png(w: u32, h: u32, seed: u8) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let pixels: Vec<u8> = (0..w * h * 3).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect();
    enc.write_header().unwrap().write_image_data(&pixels).unwrap();
    out
}

fn data_url(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes))
}

/// A 16 kHz PCM16 WAV of a sine tone.
fn wav(seconds: f64, hz: f32) -> Vec<u8> {
    let n = (seconds * 16_000.0) as usize;
    let samples = (0..n).map(|i| (i as f32 * hz * std::f32::consts::TAU / 16_000.0).sin() * 0.4).collect();
    archon_media::audio::encode_wav_pcm16(&Audio::new(samples, 16_000).unwrap())
}

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn image_chat(extra: Value) -> Value {
    let mut body = json!({
        "model": "tiny",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url(&png(40, 36, 1))}},
                {"type": "text", "text": "what is this?"},
            ]},
        ],
        "temperature": 0,
        "max_tokens": 12,
        "ignore_eos": true,
    });
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chat_serves_exactly_what_the_engine_generates() {
    let s = start().await;
    let (status, r) = s
        .post(
            "/v1/chat/completions",
            &image_chat(json!({"return_token_ids": true, "logprobs": true, "top_logprobs": 3})),
        )
        .await;
    assert_eq!(status, 200, "{r}");

    // The prompt is the template's rendering of the same conversation.
    let image = archon_media::decode_image(&png(40, 36, 1)).unwrap();
    let messages = json!([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "what is this?"}]},
    ]);
    let render = RenderOptions { add_generation_prompt: true, ..Default::default() };
    let prompt = s.state.processor.prepare(&messages, &render, &[Media::Image(image)]).unwrap();
    assert_eq!(ids(&r["prompt_token_ids"]), prompt.ids);

    // The output is what the engine generates for that prompt.
    let media = prompt.media.into_iter().map(|m| MediaItem::new(m.input)).collect();
    let sampling = SamplingParams { ignore_eos: true, logprobs: 3, ..SamplingParams::greedy(12) };
    let direct = s.state.engine.submit(Request::new(prompt.ids.clone(), media, sampling)).collect().await.unwrap();
    let choice = &r["choices"][0];
    assert_eq!(ids(&choice["token_ids"]), direct.token_ids());
    let lp = choice["logprobs"]["content"].as_array().unwrap();
    assert_eq!(lp.len(), 12);
    for (e, t) in lp.iter().zip(&direct.tokens) {
        assert_eq!(e["logprob"].as_f64().unwrap() as f32, t.logprob);
        assert_eq!(e["top_logprobs"].as_array().unwrap().len(), 3);
    }
    let text = s.state.processor.chat().tokenizer().decode(&direct.token_ids(), true).unwrap();
    assert_eq!(choice["message"]["content"], json!(text));
    assert_eq!(choice["finish_reason"], "length");
    assert_eq!(r["usage"]["prompt_tokens"], json!(prompt.ids.len()));
    assert_eq!(r["usage"]["completion_tokens"], json!(12));
    assert_eq!(r["usage"]["total_tokens"], json!(prompt.ids.len() + 12));
    assert_eq!(r["model"], "tiny");
    assert_eq!(r["object"], "chat.completion");

    // /tokenize renders the same prompt; /detokenize inverts the tokenizer.
    let (_, t) = s.post("/tokenize", &json!({"messages": image_chat(json!({}))["messages"]})).await;
    assert_eq!(ids(&t["tokens"]), prompt.ids);
    assert_eq!(t["count"], json!(prompt.ids.len()));
    let (_, d) = s.post("/detokenize", &json!({"tokens": direct.token_ids()})).await;
    assert_eq!(d["prompt"], json!(s.state.processor.chat().tokenizer().decode(&direct.token_ids(), false).unwrap()));
    s.wait_idle().await;
}

/// Concatenated content, token ids and the final chunk's fields of a stream.
fn fold_openai_stream(
    events: &[(Option<String>, String)],
    n: usize,
) -> (Vec<String>, Vec<Vec<u32>>, Vec<Value>, Option<Value>) {
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let mut content = vec![String::new(); n];
    let mut tokens = vec![Vec::new(); n];
    let mut finish = vec![Value::Null; n];
    let mut usage = None;
    for (_, data) in &events[..events.len() - 1] {
        let c: Value = serde_json::from_str(data).unwrap();
        assert_eq!(c["object"], "chat.completion.chunk");
        if let Some(u) = c.get("usage") {
            usage = Some(u.clone());
        }
        for ch in c["choices"].as_array().unwrap() {
            let i = ch["index"].as_u64().unwrap() as usize;
            if let Some(t) = ch["delta"]["content"].as_str() {
                content[i].push_str(t);
            }
            if let Some(t) = ch.get("token_ids") {
                tokens[i].extend(ids(t));
            }
            if !ch["finish_reason"].is_null() {
                finish[i] = ch["finish_reason"].clone();
            }
        }
    }
    (content, tokens, finish, usage)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streaming_matches_non_streaming() {
    let s = start().await;
    let body = image_chat(json!({"return_token_ids": true, "n": 2, "temperature": 0.9, "seed": 11}));
    let (_, full) = s.post("/v1/chat/completions", &body).await;
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    streamed["stream_options"] = json!({"include_usage": true});
    let events = s.stream("/v1/chat/completions", &streamed).await;
    let (content, tokens, finish, usage) = fold_openai_stream(&events, 2);
    for i in 0..2 {
        let c = &full["choices"][i];
        assert_eq!(content[i], c["message"]["content"].as_str().unwrap());
        assert_eq!(tokens[i], ids(&c["token_ids"]));
        assert_eq!(finish[i], c["finish_reason"]);
    }
    // The repeat hits the prefix cache, so only cached_tokens may differ.
    let usage = usage.unwrap();
    for k in ["prompt_tokens", "completion_tokens", "total_tokens"] {
        assert_eq!(usage[k], full["usage"][k]);
    }
    assert!(usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0);
    assert_eq!(full["usage"]["completion_tokens"], json!(24));
    let first: Value = serde_json::from_str(&events[0].1).unwrap();
    assert_eq!(ids(&first["prompt_token_ids"]), ids(&full["prompt_token_ids"]));
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn seeds_make_choices_reproducible() {
    let s = start().await;
    let body = image_chat(json!({"return_token_ids": true, "n": 3, "temperature": 1.0, "seed": 7}));
    let (_, a) = s.post("/v1/chat/completions", &body).await;
    let (_, b) = s.post("/v1/chat/completions", &body).await;
    let choices = |r: &Value| -> Vec<Vec<u32>> { (0..3).map(|i| ids(&r["choices"][i]["token_ids"])).collect() };
    assert_eq!(choices(&a), choices(&b));
    assert_ne!(choices(&a)[0], choices(&a)[1], "choices share a seed");
    // Choice i is the single request seeded with seed + i.
    let (_, single) = s
        .post("/v1/chat/completions", &image_chat(json!({"return_token_ids": true, "temperature": 1.0, "seed": 9})))
        .await;
    assert_eq!(ids(&single["choices"][0]["token_ids"]), choices(&a)[2]);
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stop_tokens_and_strings_end_choices() {
    let s = start().await;
    let (_, base) =
        s.post("/v1/chat/completions", &image_chat(json!({"return_token_ids": true, "max_tokens": 24}))).await;
    let out = ids(&base["choices"][0]["token_ids"]);

    // A stop token id ends the choice on its first occurrence (excluded from the text).
    let stop = out[5];
    let first = out.iter().position(|&t| t == stop).unwrap();
    let (_, r) = s
        .post(
            "/v1/chat/completions",
            &image_chat(json!({"return_token_ids": true, "max_tokens": 24, "stop_token_ids": [stop]})),
        )
        .await;
    let c = &r["choices"][0];
    assert_eq!(ids(&c["token_ids"]), out[..=first]);
    assert_eq!(c["finish_reason"], "stop");
    assert_eq!(c["stop_reason"], json!(stop));
    let tok = s.state.processor.chat().tokenizer();
    assert_eq!(c["message"]["content"], json!(tok.decode(&out[..first], true).unwrap()));
    assert_eq!(r["usage"]["completion_tokens"], json!(first + 1));

    // A stop string truncates the text before its first match.
    let text = base["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    let chars: Vec<char> = text.chars().collect();
    assert!(chars.len() > 8, "{text:?}");
    let needle: String = chars[4..6].iter().collect();
    let expect = &text[..text.find(&needle).unwrap()];
    for stream in [false, true] {
        let body = image_chat(json!({"max_tokens": 24, "stop": needle, "stream": stream}));
        let (content, finish) = if stream {
            let (content, _, finish, _) = fold_openai_stream(&s.stream("/v1/chat/completions", &body).await, 1);
            (content[0].clone(), finish[0].clone())
        } else {
            let (_, r) = s.post("/v1/chat/completions", &body).await;
            assert_eq!(r["choices"][0]["stop_reason"], json!(needle));
            (
                r["choices"][0]["message"]["content"].as_str().unwrap().to_string(),
                r["choices"][0]["finish_reason"].clone(),
            )
        };
        assert_eq!(content, expect);
        assert_eq!(finish, "stop");
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn anthropic_messages_stream_and_not() {
    let s = start().await;
    let body = json!({
        "model": "tiny",
        "max_tokens": 10,
        "system": [{"type": "text", "text": "be brief"}],
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64::engine::general_purpose::STANDARD.encode(png(40, 36, 1))}},
            {"type": "text", "text": "what is this?"},
        ]}],
        "temperature": 0,
    });
    let (status, r) = s.post("/v1/messages", &body).await;
    assert_eq!(status, 200, "{r}");
    assert_eq!(r["type"], "message");
    assert_eq!(r["stop_reason"], "max_tokens");
    assert_eq!(r["usage"]["output_tokens"], json!(10));
    let text = r["content"][0]["text"].as_str().unwrap();

    // Same prompt as the OpenAI form of the conversation.
    let (_, count) = s.post("/v1/messages/count_tokens", &body).await;
    let (_, o) = s.post("/v1/chat/completions", &image_chat(json!({"max_tokens": 10, "ignore_eos": false}))).await;
    assert_eq!(count["input_tokens"], o["usage"]["prompt_tokens"]);
    assert_eq!(r["usage"]["input_tokens"], o["usage"]["prompt_tokens"]);
    assert_eq!(text, o["choices"][0]["message"]["content"].as_str().unwrap());

    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let events = s.stream("/v1/messages", &streamed).await;
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_deref().unwrap()).collect();
    assert_eq!(names[0], "message_start");
    assert_eq!(names[1], "content_block_start");
    assert_eq!(&names[names.len() - 3..], ["content_block_stop", "message_delta", "message_stop"]);
    let mut streamed_text = String::new();
    for (name, data) in &events {
        let v: Value = serde_json::from_str(data).unwrap();
        assert_eq!(v["type"], name.as_deref().unwrap());
        if name.as_deref() == Some("content_block_delta") {
            streamed_text.push_str(v["delta"]["text"].as_str().unwrap());
        }
        if name.as_deref() == Some("message_delta") {
            assert_eq!(v["delta"]["stop_reason"], "max_tokens");
            assert_eq!(v["usage"]["output_tokens"], json!(10));
        }
    }
    assert_eq!(streamed_text, text);
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unsupported_requests_fail_closed() {
    let s = start().await;
    let cases = [
        json!({"presence_penalty": 0.5}),
        json!({"repetition_penalty": 1.1}),
        json!({"tool_choice": "required", "tools": [{"type": "function", "function": {"name": "f"}}]}),
        json!({"response_format": {"type": "json_object"}}),
        json!({"guided_json": {"type": "object"}}),
        json!({"max_tokens": 100000}),
        json!({"max_tokens": 0}),
        json!({"logit_bias": {"99999": 1}}),
        json!({"top_logprobs": 2}),
        json!({"n": 0}),
        json!({"add_generation_prompt": true, "continue_final_message": true}),
        json!({"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}]}]}),
        // A valid clip, but Qwen3-VL has no audio tower: the processor refuses it.
        json!({"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64(&wav(0.5, 440.0)), "format": "wav"}}]}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://127.0.0.1:9/x.png"}}]}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "/etc/hosts"}}]}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,!!"}}]}]}),
    ];
    for extra in cases {
        let (status, r) = s.post("/v1/chat/completions", &image_chat(extra.clone())).await;
        assert!((400..500).contains(&status), "{extra}: {status} {r}");
        assert!(r["error"]["message"].is_string(), "{r}");
    }
    let r = s
        .http
        .post(format!("{}/v1/chat/completions", s.url))
        .body("{")
        .header("content-type", "application/json")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);

    for (name, value) in [(archon_server::ADAPTER_HEADER, "lora"), (archon_server::RECORD_HEADER, "maybe")] {
        let r = s
            .http
            .post(format!("{}/v1/chat/completions", s.url))
            .header(name, value)
            .json(&image_chat(json!({})))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 400, "{name}: {value}");
    }

    let (status, r) = s.post("/v1/messages", &json!({"messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(status, 400);
    assert_eq!(r["type"], "error");
    assert_eq!(r["error"]["type"], "invalid_request_error");
    let (status, _) = s
        .post(
            "/v1/messages",
            &json!({"max_tokens": 4, "tool_choice": {"type": "any"}, "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
    assert_eq!(status, 400);
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn api_key_guards_the_api() {
    let s = start_with(ServerConfig { api_key: Some("sekret".into()), ..ServerConfig::default() }, None).await;
    let body = image_chat(json!({"max_tokens": 2}));
    let url = format!("{}/v1/chat/completions", s.url);
    assert_eq!(s.http.post(&url).json(&body).send().await.unwrap().status(), 401);
    assert_eq!(s.http.post(&url).bearer_auth("wrong").json(&body).send().await.unwrap().status(), 401);
    assert_eq!(s.http.post(&url).bearer_auth("sekret").json(&body).send().await.unwrap().status(), 200);
    assert_eq!(s.http.post(&url).header("x-api-key", "sekret").json(&body).send().await.unwrap().status(), 200);
    let r = s.http.post(format!("{}/v1/messages", s.url)).json(&json!({})).send().await.unwrap();
    assert_eq!(r.status(), 401);
    assert_eq!(r.json::<Value>().await.unwrap()["error"]["type"], "authentication_error");
    assert_eq!(s.http.get(format!("{}/health", s.url)).send().await.unwrap().status(), 200);
    let metrics = s.http.get(format!("{}/metrics", s.url)).send().await.unwrap().text().await.unwrap();
    assert!(metrics.contains("archon_generation_tokens_total 4"), "{metrics}");
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disconnects_free_the_engine() {
    let s = start().await;
    let body = image_chat(json!({"max_tokens": 200, "stream": true, "n": 2}));
    let mut r = s.http.post(format!("{}/v1/chat/completions", s.url)).json(&body).send().await.unwrap();
    assert!(r.chunk().await.unwrap().is_some());
    drop(r);
    s.wait_idle().await;
    assert!(s.state.engine.stats().generated_tokens < 400);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_generation_is_recorded() {
    let sink = Arc::new(Recorder::default());
    let s = start_with(ServerConfig::default(), Some(sink.clone())).await;
    let (_, r) = s.post("/v1/chat/completions", &image_chat(json!({"return_token_ids": true, "logprobs": true}))).await;
    let r2 = s
        .http
        .post(format!("{}/v1/messages", s.url))
        .header(archon_server::EPISODE_HEADER, "ep-1")
        .header(archon_server::ADAPTER_HEADER, "base")
        .header(archon_server::RECORD_HEADER, "0")
        .json(&json!({"max_tokens": 3, "stream": true, "temperature": 0.7, "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    let events = r2.text().await.unwrap();
    assert!(events.contains("message_stop"));
    let got = sink.0.lock().unwrap().clone();
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].id, r["id"].as_str().unwrap());
    assert_eq!(got[0].prompt, ids(&r["prompt_token_ids"]));
    assert_eq!(got[0].media.len(), 1);
    assert_eq!((got[0].episode.as_deref(), got[1].episode.as_deref()), (None, Some("ep-1")));
    assert_eq!((got[0].weights, got[0].record, got[0].temperature), (Weights::Policy, true, 0.0));
    assert_eq!((got[1].weights, got[1].record, got[1].temperature), (Weights::Base, false, 0.7));
    let tokens: Vec<u32> = got[0].choices[0].tokens.iter().map(|t| t.id).collect();
    assert_eq!(tokens, ids(&r["choices"][0]["token_ids"]));
    let lps: Vec<f32> = r["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["logprob"].as_f64().unwrap() as f32)
        .collect();
    assert_eq!(lps, got[0].choices[0].tokens.iter().map(|t| t.logprob).collect::<Vec<_>>());
    assert_eq!(got[1].dialect, archon_server::Dialect::Anthropic);
    assert_eq!(got[1].choices[0].tokens.len(), 3);
    s.wait_idle().await;
}

/// Audio in, over HTTP: an `input_audio` clip and a frame-list video with a
/// WAV soundtrack (Qwen2.5-Omni `use_audio_in_video`) give the processor's
/// prompt ids and exactly the engine's tokens.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn omni_serves_audio_and_video_with_soundtrack() {
    let engine = EngineConfig { num_blocks: Some(256), max_batched_tokens: 256, ..engine_config() };
    let config = ServerConfig { model_name: "tiny-omni".into(), ..ServerConfig::default() };
    let s = start_on(fixture_dir("tiny-qwen2.5-omni"), engine, config, None).await;
    let clip = wav(0.7, 440.0);
    let track = wav(1.0, 880.0);
    let frames = [png(56, 28, 1), png(56, 28, 2)];
    let body = json!({
        "model": "tiny-omni",
        "messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": b64(&clip), "format": "wav"}},
            {"type": "video", "video": frames.iter().map(|f| data_url(f)).collect::<Vec<_>>(), "fps": 2.0,
             "audio": format!("data:audio/wav;base64,{}", b64(&track))},
            {"type": "text", "text": "what do you hear?"},
        ]}],
        "temperature": 0,
        "max_tokens": 6,
        "ignore_eos": true,
        "return_token_ids": true,
        "logprobs": true,
    });
    let (status, r) = s.post("/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{r}");

    let video = Video::new(frames.iter().map(|f| archon_media::decode_image(f).unwrap()).collect(), 2.0).unwrap();
    let media = [
        Media::Audio(archon_media::decode_wav(&clip).unwrap()),
        Media::Video(video.with_audio(archon_media::decode_wav(&track).unwrap())),
    ];
    let messages = json!([{"role": "user", "content": [
        {"type": "audio"}, {"type": "video"}, {"type": "text", "text": "what do you hear?"},
    ]}]);
    let render = RenderOptions { add_generation_prompt: true, ..Default::default() };
    let prompt = s.state.processor.prepare(&messages, &render, &media).unwrap();
    assert_eq!(prompt.media.len(), 3, "clip, video, soundtrack");
    assert_eq!(ids(&r["prompt_token_ids"]), prompt.ids);

    let media = prompt.media.into_iter().map(|m| MediaItem::new(m.input)).collect();
    let sampling = SamplingParams { ignore_eos: true, ..SamplingParams::greedy(6) };
    let direct = s.state.engine.submit(Request::new(prompt.ids.clone(), media, sampling)).collect().await.unwrap();
    let choice = &r["choices"][0];
    assert_eq!(ids(&choice["token_ids"]), direct.token_ids());
    let lp = choice["logprobs"]["content"].as_array().unwrap();
    for (e, t) in lp.iter().zip(&direct.tokens) {
        assert_eq!(e["logprob"].as_f64().unwrap() as f32, t.logprob);
    }
    assert_eq!(r["usage"]["prompt_tokens"], json!(prompt.ids.len()));
    s.wait_idle().await;
}
