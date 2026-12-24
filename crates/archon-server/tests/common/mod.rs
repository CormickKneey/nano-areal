#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use archon_core::{
    AttentionStore, Audio, DType, MediaEmbedding, MediaInput, MediaMeta, Model, ModelSpec, Result, SeqChunk,
    SequenceLayout, Tensor,
};
use archon_engine::{EngineConfig, EngineHandle};
use archon_models::{LoadOptions, ProcessorOptions};
use archon_reference::Reference;
use archon_server::{AppState, Interaction, InteractionSink, ServerConfig};
use base64::Engine as _;
use serde_json::{Value, json};
use tokio::sync::oneshot;

pub fn fixture_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures").join(name)
}

pub fn tiny() -> PathBuf {
    fixture_dir("tiny-qwen3-vl")
}

pub fn load_from(dir: PathBuf) -> Result<Arc<dyn Model<Reference>>> {
    archon_models::load::<Reference>(dir, &LoadOptions { dtype: DType::F32 }).map(Arc::from)
}

pub fn engine_config() -> EngineConfig {
    EngineConfig { block_size: 4, num_blocks: Some(128), max_batched_tokens: 32, ..EngineConfig::default() }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    Emit(u32),
    Poison,
}

pub type Script = Arc<Mutex<BTreeMap<i32, Step>>>;

struct Scripted {
    inner: Arc<dyn Model<Reference>>,
    script: Script,
}

impl Model<Reference> for Scripted {
    fn spec(&self) -> &ModelSpec {
        self.inner.spec()
    }

    fn media_tokens(&self, meta: &MediaMeta) -> Result<usize> {
        self.inner.media_tokens(meta)
    }

    fn layout(&self, tokens: &[u32], media: &[MediaMeta]) -> Result<SequenceLayout> {
        self.inner.layout(tokens, media)
    }

    fn encode_media(&self, inputs: &[&MediaInput]) -> Result<Vec<MediaEmbedding<Reference>>> {
        self.inner.encode_media(inputs)
    }

    fn forward(
        &self,
        chunks: &[SeqChunk<'_, Reference>],
        attn: &mut dyn AttentionStore<Reference>,
    ) -> Result<Vec<Option<Tensor<Reference>>>> {
        let out = self.inner.forward(chunks, attn)?;
        let script = self.script.lock().unwrap();
        out.into_iter()
            .zip(chunks)
            .map(|(logits, chunk)| {
                let (Some(logits), Some(last)) = (logits, chunk.layout.positions.last()) else { return Ok(None) };
                let Some(&step) = script.get(&last[0]) else { return Ok(Some(logits)) };
                let shape = logits.shape();
                let vocab = *shape.last().unwrap();
                let mut data = logits.to_vec_f32()?;
                let row = data.len() - vocab;
                match step {
                    Step::Emit(token) => {
                        data[row..].fill(-1e4);
                        data[row + token as usize] = 0.0;
                    }
                    Step::Poison => data[row..].fill(f32::NAN),
                }
                Tensor::from_f32(&data, &shape).map(Some)
            })
            .collect()
    }
}

#[derive(Default)]
pub struct Recorder(pub Mutex<Vec<Interaction>>);

impl InteractionSink for Recorder {
    fn record(&self, i: Interaction) {
        self.0.lock().unwrap().push(i);
    }
}

impl Recorder {
    pub fn take(&self) -> Vec<Interaction> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

pub struct Server {
    pub url: String,
    pub state: Arc<AppState>,
    pub http: reqwest::Client,
    pub script: Script,
    _stop: oneshot::Sender<()>,
}

pub struct Launch {
    pub dir: PathBuf,
    pub engine: EngineConfig,
    pub config: ServerConfig,
    pub sink: Option<Arc<dyn InteractionSink>>,
    pub extra: axum::Router,
}

impl Default for Launch {
    fn default() -> Self {
        Self {
            dir: tiny(),
            engine: engine_config(),
            config: ServerConfig { model_name: "tiny".into(), ..ServerConfig::default() },
            sink: None,
            extra: axum::Router::new(),
        }
    }
}

impl Launch {
    pub async fn start(self) -> Server {
        let script = Script::default();
        let (model_dir, model_script) = (self.dir.clone(), script.clone());
        let engine = EngineHandle::spawn::<Reference, _>(self.engine, move || {
            let inner = load_from(model_dir)?;
            Ok(Arc::new(Scripted { inner, script: model_script }) as Arc<dyn Model<Reference>>)
        })
        .unwrap();
        let processor = Arc::new(archon_models::load_processor(self.dir, &ProcessorOptions::default()).unwrap());
        let state = AppState::with_sink(engine, processor, self.config, self.sink).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (stop, stopped) = oneshot::channel::<()>();
        tokio::spawn(archon_server::serve_with(listener, state.clone(), self.extra, async {
            let _ = stopped.await;
        }));
        Server { url, state, http: reqwest::Client::new(), script, _stop: stop }
    }
}

pub async fn start() -> Server {
    Launch::default().start().await
}

pub async fn start_with(config: ServerConfig, sink: Option<Arc<dyn InteractionSink>>) -> Server {
    Launch { config, sink, ..Launch::default() }.start().await
}

pub type Events = Vec<(Option<String>, String)>;

impl Server {
    pub async fn post(&self, path: &str, body: &Value) -> (u16, Value) {
        let r = self.http.post(format!("{}{path}", self.url)).json(body).send().await.unwrap();
        let status = r.status().as_u16();
        (status, r.json().await.unwrap())
    }

    pub async fn post_with(&self, path: &str, headers: &[(&str, &str)], body: &Value) -> (u16, Value) {
        let mut req = self.http.post(format!("{}{path}", self.url)).json(body);
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        let r = req.send().await.unwrap();
        let status = r.status().as_u16();
        (status, r.json().await.unwrap())
    }

    pub async fn stream(&self, path: &str, body: &Value) -> Events {
        let r = self.http.post(format!("{}{path}", self.url)).json(body).send().await.unwrap();
        assert_eq!(r.status(), 200);
        assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
        parse_events(&r.text().await.unwrap())
    }

    pub fn prompt_len(&self, messages: &Value) -> usize {
        let render = archon_tokenizer::RenderOptions { add_generation_prompt: true, ..Default::default() };
        self.state.processor.prepare(messages, &render, &[]).unwrap().ids.len()
    }

    pub fn script_after(&self, prompt_len: usize, steps: &[Step]) {
        let mut script = self.script.lock().unwrap();
        script.clear();
        for (k, &s) in steps.iter().enumerate() {
            script.insert((prompt_len + k) as i32 - 1, s);
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.state.processor.chat().tokenizer().encode(text).unwrap()
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        self.state.processor.chat().tokenizer().decode(ids, skip_special).unwrap()
    }

    pub async fn wait_idle(&self) {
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

pub fn parse_events(text: &str) -> Events {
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

pub fn emit(ids: &[u32]) -> Vec<Step> {
    ids.iter().map(|&t| Step::Emit(t)).collect()
}

pub fn png(w: u32, h: u32, seed: u8) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let pixels: Vec<u8> = (0..w * h * 3).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect();
    enc.write_header().unwrap().write_image_data(&pixels).unwrap();
    out
}

pub fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub fn data_url(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", b64(bytes))
}

pub fn wav(seconds: f64, hz: f32) -> Vec<u8> {
    let n = (seconds * 16_000.0) as usize;
    let samples = (0..n).map(|i| (i as f32 * hz * std::f32::consts::TAU / 16_000.0).sin() * 0.4).collect();
    archon_media::audio::encode_wav_pcm16(&Audio::new(samples, 16_000).unwrap())
}

pub fn merged(mut body: Value, extra: Value) -> Value {
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}

pub fn image_messages() -> Value {
    json!([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(&png(40, 36, 1))}},
            {"type": "text", "text": "what is this?"},
        ]},
    ])
}

pub fn image_chat(extra: Value) -> Value {
    merged(
        json!({"model": "tiny", "messages": image_messages(), "temperature": 0, "max_tokens": 12, "ignore_eos": true}),
        extra,
    )
}

pub fn text_messages() -> Value {
    json!([{"role": "user", "content": "hi"}])
}

pub fn text_chat(extra: Value) -> Value {
    merged(json!({"model": "tiny", "messages": text_messages(), "temperature": 0, "max_tokens": 12}), extra)
}

pub fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
}

pub struct Folded {
    pub content: Vec<String>,
    pub tokens: Vec<Vec<u32>>,
    pub finish: Vec<Value>,
    pub stop_reason: Vec<Value>,
    pub tool_calls: Vec<Vec<Value>>,
    pub usage: Option<Value>,
}

pub fn fold_openai_stream(events: &Events, n: usize) -> Folded {
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let mut f = Folded {
        content: vec![String::new(); n],
        tokens: vec![Vec::new(); n],
        finish: vec![Value::Null; n],
        stop_reason: vec![Value::Null; n],
        tool_calls: vec![Vec::new(); n],
        usage: None,
    };
    for (_, data) in &events[..events.len() - 1] {
        let c: Value = serde_json::from_str(data).unwrap();
        assert_eq!(c["object"], "chat.completion.chunk");
        if let Some(u) = c.get("usage") {
            f.usage = Some(u.clone());
        }
        for ch in c["choices"].as_array().unwrap() {
            let i = ch["index"].as_u64().unwrap() as usize;
            if let Some(t) = ch["delta"]["content"].as_str() {
                f.content[i].push_str(t);
            }
            if let Some(calls) = ch["delta"]["tool_calls"].as_array() {
                f.tool_calls[i].extend(calls.iter().cloned());
            }
            if let Some(t) = ch.get("token_ids") {
                f.tokens[i].extend(ids(t));
            }
            if !ch["finish_reason"].is_null() {
                f.finish[i] = ch["finish_reason"].clone();
                f.stop_reason[i] = ch["stop_reason"].clone();
            }
        }
    }
    f
}

pub fn assert_openai_error(status: u16, body: &Value, want_status: u16, needle: &str) {
    assert_eq!(status, want_status, "{body}");
    let e = &body["error"];
    assert_eq!(e["code"], json!(want_status), "{body}");
    assert!(e["type"].is_string() && e["param"].is_null(), "{body}");
    let message = e["message"].as_str().unwrap();
    assert!(message.contains(needle), "{needle:?} not in {message:?}");
}

pub fn assert_anthropic_error(status: u16, body: &Value, want_status: u16, kind: &str, needle: &str) {
    assert_eq!(status, want_status, "{body}");
    assert_eq!(body["type"], "error", "{body}");
    assert_eq!(body["error"]["type"], kind, "{body}");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains(needle), "{needle:?} not in {message:?}");
}
