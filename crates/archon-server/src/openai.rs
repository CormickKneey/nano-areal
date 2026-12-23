//! OpenAI Chat Completions (`/v1/chat/completions`) plus vLLM's
//! `/tokenize` and `/detokenize`.
//!
//! Content parts: `text`; `image_url` (`{"url": ...}` or a string);
//! `{"type": "video", "video": [frame urls], "fps": 2.0}` for a video given
//! as frames, with `"audio": <WAV url>` for its soundtrack (Qwen-Omni
//! `use_audio_in_video`); audio as `input_audio` (`{"data": base64,
//! "format": "wav"}`) or vLLM's `audio_url`. Video files and non-WAV audio
//! are rejected.

use std::sync::Arc;

use archon_engine::{SamplingParams, TokenOutput, Usage, Weights};
use archon_tokenizer::{RenderOptions, ToolCall};
use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::error::{ApiError, ApiResult, Dialect};
use crate::generate::{ChoiceEnd, Collector, Conversation, Finish, GenSpec, Piece, Prepared, StopReason};
use crate::media::{MediaRef, Source};
use crate::sse::{self, Formatter, data};
use crate::{AppState, Tags};

/// Most choices per request.
pub const MAX_N: usize = 64;
/// Frame rate assumed for a frame-list video without `fps`.
pub const DEFAULT_FRAME_FPS: f64 = 2.0;

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize, Default)]
struct StreamOptions {
    include_usage: Option<bool>,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<u64>,
    max_completion_tokens: Option<u64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    seed: Option<Value>,
    n: Option<usize>,
    stop: Option<OneOrMany>,
    stop_token_ids: Option<Vec<u32>>,
    ignore_eos: Option<bool>,
    min_tokens: Option<usize>,
    logit_bias: Option<Map<String, Value>>,
    logprobs: Option<bool>,
    top_logprobs: Option<usize>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    response_format: Option<Value>,
    skip_special_tokens: Option<bool>,
    include_stop_str_in_output: Option<bool>,
    return_token_ids: Option<bool>,
    return_tokens_as_token_ids: Option<bool>,
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
    chat_template_kwargs: Option<Map<String, Value>>,
    documents: Option<Value>,
    echo: Option<bool>,
    cache_salt: Option<String>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

/// Fields that ask for behavior the server does not implement.
const REJECTED: &[(&str, &str)] = &[
    ("functions", "legacy `functions` (use `tools`)"),
    ("function_call", "legacy `function_call` (use `tool_choice`)"),
    ("guided_json", "guided decoding"),
    ("guided_regex", "guided decoding"),
    ("guided_choice", "guided decoding"),
    ("guided_grammar", "guided decoding"),
    ("structured_outputs", "structured outputs"),
    ("prompt_logprobs", "prompt_logprobs"),
    ("audio", "audio output"),
    ("prediction", "predicted outputs"),
    ("chat_template", "per-request chat templates"),
];

fn check_rejected(rest: &Map<String, Value>) -> ApiResult<()> {
    for (key, what) in REJECTED {
        if rest.get(*key).is_some_and(|v| !v.is_null()) {
            return Err(ApiError::unsupported(what));
        }
    }
    if rest.get("best_of").and_then(Value::as_u64).is_some_and(|b| b > 1) {
        return Err(ApiError::unsupported("best_of > 1"));
    }
    if rest.get("use_beam_search").and_then(Value::as_bool) == Some(true) {
        return Err(ApiError::unsupported("beam search"));
    }
    if let Some(m) = rest.get("modalities").and_then(Value::as_array)
        && m.iter().any(|x| x.as_str() != Some("text"))
    {
        return Err(ApiError::unsupported("output modalities other than text"));
    }
    Ok(())
}

/// What the response reports besides content.
#[derive(Clone, Copy, Debug)]
struct Report {
    logprobs: bool,
    token_ids: bool,
    as_token_ids: bool,
    include_usage: bool,
}

/// Messages in OpenAI form -> chat-template form and the media they reference.
pub fn conversation(messages: &[Value]) -> ApiResult<(Vec<Value>, Vec<MediaRef>)> {
    if messages.is_empty() {
        return Err(ApiError::invalid("`messages` must not be empty"));
    }
    let mut media = Vec::new();
    let mut out = Vec::with_capacity(messages.len());
    for (i, m) in messages.iter().enumerate() {
        let obj = m.as_object().ok_or_else(|| ApiError::invalid(format!("messages[{i}] must be an object")))?;
        let role = match obj.get("role").and_then(Value::as_str) {
            Some("system" | "developer") => "system",
            Some(r @ ("user" | "assistant" | "tool")) => r,
            other => return Err(ApiError::invalid(format!("messages[{i}].role {other:?}"))),
        };
        let mut msg = obj.clone();
        msg.insert("role".into(), role.into());
        let content = match obj.get("content") {
            None | Some(Value::Null) => Value::String(String::new()),
            Some(Value::String(s)) => Value::String(s.clone()),
            Some(Value::Array(parts)) => Value::Array(
                parts
                    .iter()
                    .enumerate()
                    .map(|(j, p)| {
                        content_part(p, &mut media).map_err(|e| at(e, &format!("messages[{i}].content[{j}]")))
                    })
                    .collect::<ApiResult<_>>()?,
            ),
            Some(_) => return Err(ApiError::invalid(format!("messages[{i}].content must be a string or a list"))),
        };
        msg.insert("content".into(), content);
        if msg.get("tool_calls").is_some_and(Value::is_null) {
            msg.remove("tool_calls");
        }
        if let Some(calls) = msg.get("tool_calls") {
            let ok = role == "assistant"
                && calls
                    .as_array()
                    .is_some_and(|c| c.iter().all(|c| c.pointer("/function/name").and_then(Value::as_str).is_some()));
            if !ok {
                return Err(ApiError::invalid(format!(
                    "messages[{i}].tool_calls must be assistant calls [{{\"function\": {{\"name\", \"arguments\"}}}}]"
                )));
            }
        }
        out.push(Value::Object(msg));
    }
    Ok((out, media))
}

fn at(e: ApiError, place: &str) -> ApiError {
    ApiError { message: format!("{place}: {}", e.message), ..e }
}

fn url_of(v: Option<&Value>) -> Option<String> {
    match v? {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => o.get("url")?.as_str().map(str::to_string),
        _ => None,
    }
}

fn content_part(p: &Value, media: &mut Vec<MediaRef>) -> ApiResult<Value> {
    let kind = p.get("type").and_then(Value::as_str);
    match kind {
        Some("text") => {
            let text =
                p.get("text").and_then(Value::as_str).ok_or_else(|| ApiError::invalid("text part without `text`"))?;
            Ok(json!({"type": "text", "text": text}))
        }
        Some("image_url") => {
            let url = url_of(p.get("image_url")).ok_or_else(|| ApiError::invalid("image_url part without a url"))?;
            media.push(MediaRef::Image(Source::Url(url)));
            Ok(json!({"type": "image"}))
        }
        Some("video") => {
            let Some(frames) = p.get("video").and_then(Value::as_array) else {
                return Err(ApiError::unsupported(
                    "video files; send frames as {\"type\": \"video\", \"video\": [urls], \"fps\": 2.0}",
                ));
            };
            let frames = frames
                .iter()
                .map(|f| url_of(Some(f)).map(Source::Url))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| ApiError::invalid("video frames must be urls"))?;
            let fps = match p.get("fps") {
                None | Some(Value::Null) => DEFAULT_FRAME_FPS,
                Some(v) => v.as_f64().ok_or_else(|| ApiError::invalid("video fps must be a number"))?,
            };
            let audio = match p.get("audio") {
                None | Some(Value::Null) => None,
                a => Some(Source::Url(url_of(a).ok_or_else(|| ApiError::invalid("video audio must be a url"))?)),
            };
            media.push(MediaRef::Frames { frames, fps, audio });
            Ok(json!({"type": "video"}))
        }
        Some("video_url") => Err(ApiError::unsupported(
            "video files; send frames as {\"type\": \"video\", \"video\": [urls], \"fps\": 2.0}",
        )),
        Some("input_audio") => {
            let a = p.get("input_audio");
            let data = a
                .and_then(|a| a.get("data"))
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid("input_audio part without `data`"))?;
            match a.and_then(|a| a.get("format")).and_then(Value::as_str) {
                Some("wav") => {}
                other => return Err(ApiError::unsupported(format!("audio format {other:?} (only \"wav\")"))),
            }
            media.push(MediaRef::Audio(Source::Base64(data.to_string())));
            Ok(json!({"type": "audio"}))
        }
        Some("audio_url") => {
            let url = url_of(p.get("audio_url")).ok_or_else(|| ApiError::invalid("audio_url part without a url"))?;
            media.push(MediaRef::Audio(Source::Url(url)));
            Ok(json!({"type": "audio"}))
        }
        other => Err(ApiError::invalid(format!("content part type {other:?}"))),
    }
}

fn tool_schemas(tools: Option<Vec<Value>>) -> ApiResult<Option<Value>> {
    let Some(tools) = tools.filter(|t| !t.is_empty()) else { return Ok(None) };
    for (i, t) in tools.iter().enumerate() {
        let ok = t.get("type").and_then(Value::as_str) == Some("function")
            && t.pointer("/function/name").and_then(Value::as_str).is_some();
        if !ok {
            return Err(ApiError::invalid(format!(
                "tools[{i}] must be {{\"type\": \"function\", \"function\": {{\"name\", ...}}}}"
            )));
        }
    }
    Ok(Some(Value::Array(tools)))
}

/// `add_generation_prompt` / `continue_final_message` as vLLM resolves them.
fn prompt_mode(add: Option<bool>, cont: Option<bool>) -> ApiResult<(bool, bool)> {
    let cont = cont.unwrap_or(false);
    match (add, cont) {
        (Some(true), true) => Err(ApiError::invalid("add_generation_prompt and continue_final_message are exclusive")),
        (_, true) => Ok((false, true)),
        (add, false) => Ok((add.unwrap_or(true), false)),
    }
}

fn seed_of(v: Option<Value>) -> ApiResult<Option<u64>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .or_else(|| v.as_i64().map(|s| s as u64))
            .map(Some)
            .ok_or_else(|| ApiError::invalid(format!("seed {v} must be an integer"))),
    }
}

fn logit_bias_of(m: Option<Map<String, Value>>) -> ApiResult<Vec<(u32, f32)>> {
    m.unwrap_or_default()
        .into_iter()
        .map(|(k, v)| {
            let id = k
                .trim()
                .parse::<u32>()
                .map_err(|_| ApiError::invalid(format!("logit_bias key {k:?} is not a token id")))?;
            let b = v.as_f64().ok_or_else(|| ApiError::invalid(format!("logit_bias[{k}] must be a number")))?;
            Ok((id, b as f32))
        })
        .collect()
}

/// A parsed chat request: what to render and how to generate.
struct Plan {
    conversation: Conversation,
    spec: GenSpec,
    max_tokens: Option<usize>,
    stream: bool,
    report: Report,
}

fn plan(state: &AppState, req: ChatRequest) -> ApiResult<Plan> {
    check_rejected(&req.rest)?;
    if req.presence_penalty.is_some_and(|p| p != 0.0) || req.frequency_penalty.is_some_and(|p| p != 0.0) {
        return Err(ApiError::unsupported("presence/frequency penalties"));
    }
    if req.repetition_penalty.is_some_and(|p| p != 1.0) {
        return Err(ApiError::unsupported("repetition_penalty"));
    }
    if let Some(f) = &req.response_format
        && f.get("type").and_then(Value::as_str) != Some("text")
    {
        return Err(ApiError::unsupported("response_format other than text"));
    }
    if req.echo == Some(true) {
        return Err(ApiError::unsupported("echo"));
    }
    let parse_tools = match req.tool_choice.as_ref().filter(|c| !c.is_null()) {
        None => true,
        Some(Value::String(s)) if s == "auto" => true,
        Some(Value::String(s)) if s == "none" => false,
        Some(c) => return Err(ApiError::unsupported(format!("tool_choice {c} (supported: \"auto\", \"none\")"))),
    };
    let n = req.n.unwrap_or(1);
    if !(1..=MAX_N).contains(&n) {
        return Err(ApiError::invalid(format!("n must be in 1..={MAX_N}")));
    }
    let logprobs = req.logprobs.unwrap_or(false);
    if !logprobs && req.top_logprobs.is_some_and(|k| k > 0) {
        return Err(ApiError::invalid("top_logprobs requires logprobs: true"));
    }

    let (messages, media) = conversation(&req.messages)?;
    let tools = tool_schemas(req.tools)?;
    let (add_generation_prompt, continue_final_message) =
        prompt_mode(req.add_generation_prompt, req.continue_final_message)?;
    let parse_tools = parse_tools && tools.is_some();
    let render = RenderOptions {
        tools,
        documents: req.documents.filter(|d| !d.is_null()),
        add_generation_prompt,
        continue_final_message,
        kwargs: req.chat_template_kwargs.unwrap_or_default(),
    };

    let mut s: SamplingParams = state.config.defaults.base();
    if let Some(t) = req.temperature {
        s.temperature = t;
    }
    if let Some(p) = req.top_p {
        s.top_p = p;
    }
    if let Some(k) = req.top_k {
        s.top_k = k.max(0) as usize;
    }
    if let Some(p) = req.min_p {
        s.min_p = p;
    }
    s.seed = seed_of(req.seed)?;
    s.min_tokens = req.min_tokens.unwrap_or(0);
    s.stop_token_ids = req.stop_token_ids.unwrap_or_default();
    s.ignore_eos = req.ignore_eos.unwrap_or(false);
    s.logit_bias = logit_bias_of(req.logit_bias)?;
    s.logprobs = if logprobs { req.top_logprobs.unwrap_or(0) } else { 0 };

    let stop = match req.stop {
        None => vec![],
        Some(OneOrMany::One(s)) => vec![s],
        Some(OneOrMany::Many(v)) => v,
    };
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).map(|m| m as usize);
    let spec = GenSpec {
        sampling: s,
        n,
        stop,
        include_stop_str: req.include_stop_str_in_output.unwrap_or(false),
        skip_special_tokens: req.skip_special_tokens.unwrap_or(true),
        parse_tools,
        cache_salt: req.cache_salt,
        weights: Weights::Policy,
    };
    let report = Report {
        logprobs,
        token_ids: req.return_token_ids.unwrap_or(false),
        as_token_ids: req.return_tokens_as_token_ids.unwrap_or(false),
        include_usage: req.stream_options.unwrap_or_default().include_usage.unwrap_or(false),
    };
    Ok(Plan {
        conversation: Conversation { messages, media, render },
        spec,
        max_tokens,
        stream: req.stream.unwrap_or(false),
        report,
    })
}

pub async fn chat_completions(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    chat(state, &headers, body).await.unwrap_or_else(IntoResponse::into_response)
}

async fn chat(state: Arc<AppState>, headers: &HeaderMap, body: Bytes) -> ApiResult<Response> {
    let req: ChatRequest = serde_json::from_slice(&body)?;
    let mut tags = Tags::of(headers)?;
    let mut plan = plan(&state, req)?;
    plan.spec.weights = tags.weights;
    let prepared = state.prepare(plan.conversation).await?;
    state.resolve_sampling(&mut plan.spec.sampling, plan.max_tokens, prepared.prompt.len())?;
    tags.temperature = plan.spec.sampling.temperature;
    let n = plan.spec.n;
    let rx = state.generate(&prepared, plan.spec);
    let out = Out {
        id: state.new_id("chatcmpl-"),
        created: AppState::created(),
        model: state.config.model_name.clone(),
        report: plan.report,
        call_ids: vec![],
        state: state.clone(),
        prepared,
        collector: Collector::new(n),
        tags,
    };
    if plan.stream {
        return Ok(sse::respond(rx, out));
    }
    out.complete(rx).await
}

/// Response rendering (shared by the streamed and non-streamed forms).
struct Out {
    id: String,
    created: u64,
    model: String,
    report: Report,
    /// Tool-call ids handed out (streamed calls keep the same ids).
    call_ids: Vec<String>,
    state: Arc<AppState>,
    prepared: Prepared,
    collector: Collector,
    tags: Tags,
}

fn finish_str(f: Finish) -> &'static str {
    match f {
        Finish::Stop => "stop",
        Finish::Length => "length",
        Finish::ToolCalls => "tool_calls",
    }
}

fn stop_reason_json(r: &Option<StopReason>) -> Value {
    match r {
        None => Value::Null,
        Some(StopReason::Token(t)) => json!(t),
        Some(StopReason::Text(s)) => json!(s),
    }
}

pub fn usage_json(u: &Usage) -> Value {
    json!({
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.prompt_tokens + u.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": u.cached_tokens},
    })
}

impl Out {
    fn token(&self, id: u32, logprob: f32) -> Value {
        let bytes = self.state.processor.chat().tokenizer().token_bytes(id).unwrap_or_default();
        let token = if self.report.as_token_ids {
            format!("token_id:{id}")
        } else {
            String::from_utf8_lossy(&bytes).into_owned()
        };
        json!({"token": token, "logprob": logprob, "bytes": bytes})
    }

    fn logprobs(&self, tokens: &[TokenOutput]) -> Value {
        let content: Vec<Value> = tokens
            .iter()
            .map(|t| {
                let mut e = self.token(t.id, t.logprob);
                e["top_logprobs"] = t.top.iter().map(|&(id, lp)| self.token(id, lp)).collect();
                e
            })
            .collect();
        json!({"content": content})
    }

    fn tool_calls(&mut self, calls: &[ToolCall]) -> Vec<Value> {
        calls
            .iter()
            .map(|c| {
                let id = self.state.new_id("call_");
                self.call_ids.push(id.clone());
                json!({"id": id, "type": "function", "function": {"name": c.name, "arguments": c.arguments.to_string()}})
            })
            .collect()
    }

    fn chunk(&self, choices: Value) -> Value {
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model, "choices": choices})
    }

    async fn complete(mut self, mut rx: tokio::sync::mpsc::UnboundedReceiver<Piece>) -> ApiResult<Response> {
        while let Some(p) = rx.recv().await {
            if let Piece::Error(e) = p {
                return Err(e);
            }
            self.collector.push(&p);
        }
        let records = std::mem::take(&mut self.collector.choices);
        let mut choices = Vec::with_capacity(records.len());
        for (index, c) in records.iter().enumerate() {
            let end: &ChoiceEnd =
                c.end.as_ref().ok_or_else(|| ApiError::internal(format!("choice {index} did not finish")))?;
            let calls = self.tool_calls(&end.tool_calls);
            let content = if !calls.is_empty() && c.content.trim().is_empty() { Value::Null } else { json!(c.content) };
            let mut message = json!({"role": "assistant", "content": content});
            if !calls.is_empty() {
                message["tool_calls"] = Value::Array(calls);
            }
            let mut choice = json!({
                "index": index,
                "message": message,
                "logprobs": if self.report.logprobs { self.logprobs(&c.tokens) } else { Value::Null },
                "finish_reason": finish_str(end.finish),
                "stop_reason": stop_reason_json(&end.stop_reason),
            });
            if self.report.token_ids {
                choice["token_ids"] = c.tokens.iter().map(|t| t.id).collect();
            }
            choices.push(choice);
        }
        self.collector.choices = records;
        let mut out = json!({
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": choices,
            "usage": usage_json(&self.collector.usage()),
        });
        if self.report.token_ids {
            out["prompt_token_ids"] = json!(self.prepared.prompt);
        }
        self.state.record(&self.id, Dialect::OpenAi, &self.prepared, &self.collector, &self.tags);
        Ok(Json(out).into_response())
    }
}

impl Formatter for Out {
    fn start(&mut self) -> Vec<axum::response::sse::Event> {
        (0..self.collector.choices.len())
            .map(|index| {
                let mut c = self.chunk(json!([{
                    "index": index,
                    "delta": {"role": "assistant", "content": ""},
                    "logprobs": null,
                    "finish_reason": null,
                }]));
                if index == 0 && self.report.token_ids {
                    c["prompt_token_ids"] = json!(self.prepared.prompt);
                }
                data(&c)
            })
            .collect()
    }

    fn piece(&mut self, piece: Piece) -> Vec<axum::response::sse::Event> {
        self.collector.push(&piece);
        match piece {
            Piece::Delta { index, text, tokens } => {
                let per_token = !tokens.is_empty() && (self.report.logprobs || self.report.token_ids);
                if text.is_empty() && !per_token {
                    return vec![];
                }
                let mut choice =
                    json!({"index": index, "delta": {"content": text}, "logprobs": null, "finish_reason": null});
                if self.report.logprobs && !tokens.is_empty() {
                    choice["logprobs"] = self.logprobs(&tokens);
                }
                if self.report.token_ids {
                    choice["token_ids"] = tokens.iter().map(|t| t.id).collect();
                }
                vec![data(&self.chunk(json!([choice])))]
            }
            Piece::Done { index, end } => {
                let mut events = vec![];
                if !end.tool_calls.is_empty() {
                    let calls: Vec<Value> = self
                        .tool_calls(&end.tool_calls)
                        .into_iter()
                        .enumerate()
                        .map(|(k, mut c)| {
                            c["index"] = json!(k);
                            c
                        })
                        .collect();
                    let choice = json!({"index": index, "delta": {"tool_calls": calls}, "logprobs": null, "finish_reason": null});
                    events.push(data(&self.chunk(json!([choice]))));
                }
                let choice = json!({
                    "index": index,
                    "delta": {},
                    "logprobs": null,
                    "finish_reason": finish_str(end.finish),
                    "stop_reason": stop_reason_json(&end.stop_reason),
                });
                events.push(data(&self.chunk(json!([choice]))));
                events
            }
            Piece::Error(e) => vec![data(&e.body()), axum::response::sse::Event::default().data("[DONE]")],
        }
    }

    fn end(&mut self) -> Vec<axum::response::sse::Event> {
        self.state.record(&self.id, Dialect::OpenAi, &self.prepared, &self.collector, &self.tags);
        let mut events = vec![];
        if self.report.include_usage {
            let mut c = self.chunk(json!([]));
            c["usage"] = usage_json(&self.collector.usage());
            events.push(data(&c));
        }
        events.push(axum::response::sse::Event::default().data("[DONE]"));
        events
    }
}

#[derive(Deserialize)]
struct TokenizeRequest {
    prompt: Option<String>,
    messages: Option<Vec<Value>>,
    tools: Option<Vec<Value>>,
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
    chat_template_kwargs: Option<Map<String, Value>>,
    return_token_strs: Option<bool>,
}

/// vLLM `/tokenize`: a raw `prompt`, or `messages` rendered (with media)
/// exactly as a chat request would be.
pub async fn tokenize(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    async {
        let req: TokenizeRequest = serde_json::from_slice(&body)?;
        let ids = match (req.prompt, req.messages) {
            (Some(p), None) => state.processor.chat().tokenizer().encode(&p)?,
            (None, Some(m)) => {
                let (messages, media) = conversation(&m)?;
                let (add_generation_prompt, continue_final_message) =
                    prompt_mode(req.add_generation_prompt, req.continue_final_message)?;
                let render = RenderOptions {
                    tools: tool_schemas(req.tools)?,
                    add_generation_prompt,
                    continue_final_message,
                    kwargs: req.chat_template_kwargs.unwrap_or_default(),
                    ..Default::default()
                };
                state.prepare(Conversation { messages, media, render }).await?.prompt
            }
            _ => return Err(ApiError::invalid("give exactly one of `prompt` and `messages`")),
        };
        let tok = state.processor.chat().tokenizer();
        let strs = req
            .return_token_strs
            .unwrap_or(false)
            .then(|| ids.iter().map(|&t| tok.id_to_token(t).unwrap_or_default()).collect::<Vec<_>>());
        Ok(Json(json!({
            "count": ids.len(),
            "max_model_len": state.engine.info().max_model_len,
            "tokens": ids,
            "token_strs": strs,
        }))
        .into_response())
    }
    .await
    .unwrap_or_else(|e: ApiError| e.into_response())
}

#[derive(Deserialize)]
struct DetokenizeRequest {
    tokens: Vec<u32>,
}

pub async fn detokenize(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let run = || -> ApiResult<Response> {
        let req: DetokenizeRequest = serde_json::from_slice(&body)?;
        let vocab = state.engine.info().vocab_size;
        if let Some(t) = req.tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(ApiError::invalid(format!("token {t} outside vocab {vocab}")));
        }
        let text = state.processor.chat().tokenizer().decode(&req.tokens, false)?;
        Ok(Json(json!({"prompt": text})).into_response())
    };
    run().unwrap_or_else(IntoResponse::into_response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_normalize_to_template_form() {
        let msgs = vec![
            json!({"role": "developer", "content": [{"type": "text", "text": "sys"}]}),
            json!({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "video", "video": ["/a.png", {"url": "/b.png"}]},
                {"type": "video", "video": ["/c.png"], "fps": 1, "audio": {"url": "/c.wav"}},
                {"type": "input_audio", "input_audio": {"data": "UklG", "format": "wav"}},
                {"type": "audio_url", "audio_url": {"url": "/d.wav"}},
                {"type": "text", "text": "hi"},
            ]}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c", "content": "ok"}),
        ];
        let (out, media) = conversation(&msgs).unwrap();
        assert_eq!(out[0], json!({"role": "system", "content": [{"type": "text", "text": "sys"}]}));
        assert_eq!(
            out[1]["content"],
            json!([
                {"type": "image"},
                {"type": "video"},
                {"type": "video"},
                {"type": "audio"},
                {"type": "audio"},
                {"type": "text", "text": "hi"}
            ])
        );
        assert_eq!(out[2]["content"], json!(""));
        assert_eq!(out[3], msgs[3]);
        assert_eq!(
            media,
            vec![
                MediaRef::Image(Source::Url("data:image/png;base64,AA==".into())),
                MediaRef::Frames {
                    frames: vec![Source::Url("/a.png".into()), Source::Url("/b.png".into())],
                    fps: 2.0,
                    audio: None
                },
                MediaRef::Frames {
                    frames: vec![Source::Url("/c.png".into())],
                    fps: 1.0,
                    audio: Some(Source::Url("/c.wav".into()))
                },
                MediaRef::Audio(Source::Base64("UklG".into())),
                MediaRef::Audio(Source::Url("/d.wav".into())),
            ]
        );
    }

    #[test]
    fn unsupported_inputs_fail_closed() {
        let bad = [
            json!({"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}),
            json!({"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AA==", "format": "mp3"}}]}),
            json!({"role": "user", "content": [{"type": "video", "video": ["/a.png"], "audio": 3}]}),
            json!({"role": "user", "content": [{"type": "video_url", "video_url": {"url": "/v.mp4"}}]}),
            json!({"role": "user", "content": [{"type": "refusal", "refusal": "x"}]}),
            json!({"role": "user", "content": 3}),
            json!({"role": "robot", "content": "x"}),
            json!({"role": "user", "content": "x", "tool_calls": [{}]}),
        ];
        for m in bad {
            assert!(conversation(std::slice::from_ref(&m)).is_err(), "{m}");
        }
        assert!(conversation(&[]).is_err());
        assert!(prompt_mode(Some(true), Some(true)).is_err());
        assert_eq!(prompt_mode(None, Some(true)).unwrap(), (false, true));
        assert_eq!(seed_of(Some(json!(-1))).unwrap(), Some(u64::MAX));
        assert!(logit_bias_of(Some(json!({"x": 1}).as_object().unwrap().clone())).is_err());
    }
}
