//! Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`).
//!
//! Blocks map onto the same template-form conversation as the OpenAI API:
//! `text`; `image` (base64 or url source); assistant `tool_use` -> tool
//! calls; user `tool_result` -> a `tool` message (text and images).
//! `thinking` blocks are dropped (the served models do not think), and
//! `cache_control` / `metadata` are accepted and ignored. Forced tool choice
//! and server tools are rejected.

use std::sync::Arc;

use archon_engine::Weights;
use archon_tokenizer::{RenderOptions, ToolCall};
use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::UnboundedReceiver;

use crate::error::{ApiError, ApiResult, Dialect};
use crate::generate::{Collector, Conversation, Finish, GenSpec, Piece, Prepared, StopReason};
use crate::media::{MediaRef, Source};
use crate::sse::{self, Formatter};
use crate::{AppState, Tags};

#[derive(Deserialize)]
#[serde(untagged)]
enum System {
    Text(String),
    Blocks(Vec<Value>),
}

#[derive(Deserialize)]
struct MessagesRequest {
    max_tokens: Option<u64>,
    messages: Vec<Value>,
    system: Option<System>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    stop_sequences: Option<Vec<String>>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    stream: Option<bool>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

fn system_text(s: Option<System>) -> ApiResult<Option<String>> {
    match s {
        None => Ok(None),
        Some(System::Text(t)) => Ok(Some(t)),
        Some(System::Blocks(blocks)) => {
            let texts = blocks
                .iter()
                .map(|b| match b.get("type").and_then(Value::as_str) {
                    Some("text") => b
                        .get("text")
                        .and_then(Value::as_str)
                        .ok_or_else(|| ApiError::invalid("system text block without `text`")),
                    other => Err(ApiError::invalid(format!("system block type {other:?}"))),
                })
                .collect::<ApiResult<Vec<_>>>()?;
            Ok(Some(texts.join("\n\n")))
        }
    }
}

fn image_source(b: &Value) -> ApiResult<Source> {
    let src = b.get("source").ok_or_else(|| ApiError::invalid("image block without `source`"))?;
    match src.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let data = src
                .get("data")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid("base64 image without `data`"))?;
            Ok(Source::Base64(data.to_string()))
        }
        Some("url") => {
            let url =
                src.get("url").and_then(Value::as_str).ok_or_else(|| ApiError::invalid("url image without `url`"))?;
            Ok(Source::Url(url.to_string()))
        }
        other => Err(ApiError::unsupported(format!("image source type {other:?}"))),
    }
}

/// Text and image blocks (user content, tool results) -> template parts.
fn simple_part(b: &Value, media: &mut Vec<MediaRef>) -> ApiResult<Value> {
    match b.get("type").and_then(Value::as_str) {
        Some("text") => {
            let text =
                b.get("text").and_then(Value::as_str).ok_or_else(|| ApiError::invalid("text block without `text`"))?;
            Ok(json!({"type": "text", "text": text}))
        }
        Some("image") => {
            media.push(MediaRef::Image(image_source(b)?));
            Ok(json!({"type": "image"}))
        }
        Some(t @ ("document" | "search_result" | "container_upload")) => {
            Err(ApiError::unsupported(format!("{t} blocks")))
        }
        other => Err(ApiError::invalid(format!("block type {other:?}"))),
    }
}

fn tool_result(b: &Value, media: &mut Vec<MediaRef>) -> ApiResult<Value> {
    let id = b
        .get("tool_use_id")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid("tool_result without `tool_use_id`"))?;
    let content = match b.get("content") {
        None | Some(Value::Null) => Value::String(String::new()),
        Some(Value::String(s)) => Value::String(s.clone()),
        Some(Value::Array(parts)) => {
            Value::Array(parts.iter().map(|p| simple_part(p, media)).collect::<ApiResult<_>>()?)
        }
        Some(_) => return Err(ApiError::invalid("tool_result content must be a string or a list")),
    };
    Ok(json!({"role": "tool", "tool_call_id": id, "content": content}))
}

/// Messages in Anthropic form -> chat-template form and their media.
pub fn conversation(system: Option<String>, messages: &[Value]) -> ApiResult<(Vec<Value>, Vec<MediaRef>)> {
    if messages.is_empty() {
        return Err(ApiError::invalid("`messages` must not be empty"));
    }
    let mut out = Vec::with_capacity(messages.len() + 1);
    let mut media = Vec::new();
    if let Some(s) = system {
        out.push(json!({"role": "system", "content": s}));
    }
    for (i, m) in messages.iter().enumerate() {
        let place = |e: ApiError| ApiError { message: format!("messages[{i}]: {}", e.message), ..e };
        let role = m.get("role").and_then(Value::as_str);
        let blocks = match m.get("content") {
            Some(Value::String(s)) => {
                match role {
                    Some(r @ ("user" | "assistant")) => out.push(json!({"role": r, "content": s})),
                    other => return Err(place(ApiError::invalid(format!("role {other:?}")))),
                }
                continue;
            }
            Some(Value::Array(blocks)) => blocks,
            _ => return Err(place(ApiError::invalid("content must be a string or a list of blocks"))),
        };
        match role {
            Some("user") => {
                let mut parts = Vec::new();
                for b in blocks {
                    if b.get("type").and_then(Value::as_str) == Some("tool_result") {
                        if !parts.is_empty() {
                            out.push(json!({"role": "user", "content": std::mem::take(&mut parts)}));
                        }
                        out.push(tool_result(b, &mut media).map_err(place)?);
                    } else {
                        parts.push(simple_part(b, &mut media).map_err(place)?);
                    }
                }
                if !parts.is_empty() {
                    out.push(json!({"role": "user", "content": parts}));
                }
            }
            Some("assistant") => {
                let mut text = String::new();
                let mut calls = Vec::new();
                for b in blocks {
                    match b.get("type").and_then(Value::as_str) {
                        Some("text") => text.push_str(b.get("text").and_then(Value::as_str).unwrap_or_default()),
                        Some("tool_use") => {
                            let name = b
                                .get("name")
                                .and_then(Value::as_str)
                                .ok_or_else(|| place(ApiError::invalid("tool_use without `name`")))?;
                            let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                            let id = b.get("id").cloned().unwrap_or(Value::Null);
                            calls.push(
                                json!({"id": id, "type": "function", "function": {"name": name, "arguments": input}}),
                            );
                        }
                        Some("thinking" | "redacted_thinking") => {}
                        Some("image") => return Err(place(ApiError::unsupported("images in assistant messages"))),
                        other => return Err(place(ApiError::invalid(format!("assistant block type {other:?}")))),
                    }
                }
                let mut msg = json!({"role": "assistant", "content": text});
                if !calls.is_empty() {
                    msg["tool_calls"] = Value::Array(calls);
                }
                out.push(msg);
            }
            other => return Err(place(ApiError::invalid(format!("role {other:?} (user or assistant)")))),
        }
    }
    Ok((out, media))
}

/// Anthropic tool definitions -> the template's OpenAI function form.
fn tool_schemas(tools: Option<Vec<Value>>) -> ApiResult<Option<Value>> {
    let Some(tools) = tools.filter(|t| !t.is_empty()) else { return Ok(None) };
    let out = tools
        .iter()
        .enumerate()
        .map(|(i, t)| {
            if let Some(kind) = t.get("type").and_then(Value::as_str)
                && kind != "custom"
            {
                return Err(ApiError::unsupported(format!("server tool {kind:?} (tools[{i}])")));
            }
            let name = t
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid(format!("tools[{i}] without `name`")))?;
            let schema =
                t.get("input_schema").ok_or_else(|| ApiError::invalid(format!("tools[{i}] without `input_schema`")))?;
            let mut f = json!({"name": name, "parameters": schema});
            if let Some(d) = t.get("description") {
                f["description"] = d.clone();
            }
            Ok(json!({"type": "function", "function": f}))
        })
        .collect::<ApiResult<Vec<_>>>()?;
    Ok(Some(Value::Array(out)))
}

/// Whether generated tool calls are parsed (`auto`) or left as text (`none`).
fn parse_tools(choice: Option<&Value>) -> ApiResult<bool> {
    match choice.filter(|c| !c.is_null()).map(|c| c.get("type").and_then(Value::as_str)) {
        None | Some(Some("auto")) => Ok(true),
        Some(Some("none")) => Ok(false),
        Some(other) => Err(ApiError::unsupported(format!("tool_choice {other:?} (supported: auto, none)"))),
    }
}

struct Plan {
    conversation: Conversation,
    spec: GenSpec,
    max_tokens: Option<usize>,
    stream: bool,
}

fn plan(state: &AppState, req: MessagesRequest, count_only: bool) -> ApiResult<Plan> {
    if let Some(m) = req.rest.get("mcp_servers").and_then(Value::as_array)
        && !m.is_empty()
    {
        return Err(ApiError::unsupported("mcp_servers"));
    }
    let max_tokens = match req.max_tokens {
        Some(m) => Some(m as usize),
        None if count_only => None,
        None => return Err(ApiError::invalid("`max_tokens` is required")),
    };
    let (messages, media) = conversation(system_text(req.system)?, &req.messages)?;
    let tools = tool_schemas(req.tools)?;
    let parse = parse_tools(req.tool_choice.as_ref())? && tools.is_some();
    let render = RenderOptions { tools, add_generation_prompt: true, ..Default::default() };
    let mut s = state.config.defaults.base();
    if let Some(t) = req.temperature {
        s.temperature = t;
    }
    if let Some(p) = req.top_p {
        s.top_p = p;
    }
    if let Some(k) = req.top_k {
        s.top_k = k.max(0) as usize;
    }
    let spec = GenSpec {
        sampling: s,
        n: 1,
        stop: req.stop_sequences.unwrap_or_default(),
        include_stop_str: false,
        skip_special_tokens: true,
        parse_tools: parse,
        cache_salt: None,
        weights: Weights::Policy,
    };
    Ok(Plan {
        conversation: Conversation { messages, media, render },
        spec,
        max_tokens,
        stream: req.stream.unwrap_or(false),
    })
}

fn anthropic(e: ApiError) -> ApiError {
    e.with_dialect(Dialect::Anthropic)
}

pub async fn messages(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    run(state, &headers, body).await.unwrap_or_else(|e| anthropic(e).into_response())
}

async fn run(state: Arc<AppState>, headers: &HeaderMap, body: Bytes) -> ApiResult<Response> {
    let req: MessagesRequest = serde_json::from_slice(&body)?;
    let mut tags = Tags::of(headers)?;
    let mut plan = plan(&state, req, false)?;
    plan.spec.weights = tags.weights;
    let prepared = state.prepare(plan.conversation).await?;
    state.resolve_sampling(&mut plan.spec.sampling, plan.max_tokens, prepared.prompt.len())?;
    tags.temperature = plan.spec.sampling.temperature;
    let rx = state.generate(&prepared, plan.spec);
    let out = Out {
        id: state.new_id("msg_"),
        model: state.config.model_name.clone(),
        state: state.clone(),
        prepared,
        collector: Collector::new(1),
        blocks: 0,
        text_open: false,
        pending_ws: String::new(),
        tags,
    };
    if plan.stream {
        return Ok(sse::respond(rx, out));
    }
    out.complete(rx).await
}

pub async fn count_tokens(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    async {
        let req: MessagesRequest = serde_json::from_slice(&body)?;
        let plan = plan(&state, req, true)?;
        let prepared = state.prepare(plan.conversation).await?;
        Ok::<_, ApiError>(Json(json!({"input_tokens": prepared.prompt.len()})).into_response())
    }
    .await
    .unwrap_or_else(|e| anthropic(e).into_response())
}

fn stop_fields(finish: Finish, reason: &Option<StopReason>) -> (&'static str, Value) {
    match (finish, reason) {
        (Finish::ToolCalls, _) => ("tool_use", Value::Null),
        (Finish::Length, _) => ("max_tokens", Value::Null),
        (Finish::Stop, Some(StopReason::Text(s))) => ("stop_sequence", json!(s)),
        (Finish::Stop, _) => ("end_turn", Value::Null),
    }
}

struct Out {
    id: String,
    model: String,
    state: Arc<AppState>,
    prepared: Prepared,
    collector: Collector,
    /// Content blocks emitted so far (streaming).
    blocks: usize,
    text_open: bool,
    /// Leading whitespace not yet emitted: a text block is only opened for
    /// real text, so whitespace before a tool call does not create one.
    pending_ws: String,
    tags: Tags,
}

impl Out {
    fn tool_use(&self, c: &ToolCall) -> (String, Value) {
        let id = self.state.new_id("toolu_");
        let input = if c.arguments.is_object() { c.arguments.clone() } else { json!({"arguments": c.arguments}) };
        (id, input)
    }

    async fn complete(mut self, mut rx: UnboundedReceiver<Piece>) -> ApiResult<Response> {
        while let Some(p) = rx.recv().await {
            if let Piece::Error(e) = p {
                return Err(e);
            }
            self.collector.push(&p);
        }
        let c = &self.collector.choices[0];
        let end = c.end.as_ref().ok_or_else(|| ApiError::internal("choice did not finish"))?;
        let mut content = Vec::new();
        if end.tool_calls.is_empty() || !c.content.trim().is_empty() {
            content.push(json!({"type": "text", "text": c.content}));
        }
        for call in &end.tool_calls {
            let (id, input) = self.tool_use(call);
            content.push(json!({"type": "tool_use", "id": id, "name": call.name, "input": input}));
        }
        let (stop_reason, stop_sequence) = stop_fields(end.finish, &end.stop_reason);
        let usage = self.collector.usage();
        self.state.record(&self.id, Dialect::Anthropic, &self.prepared, &self.collector, &self.tags);
        Ok(Json(json!({
            "id": self.id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": stop_sequence,
            "usage": {"input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens},
        }))
        .into_response())
    }

    fn open_text(&mut self, events: &mut Vec<Event>) {
        if !self.text_open {
            events.push(event(
                "content_block_start",
                json!({"index": self.blocks, "content_block": {"type": "text", "text": ""}}),
            ));
            self.text_open = true;
        }
    }

    fn close_text(&mut self, events: &mut Vec<Event>) {
        if self.text_open {
            events.push(event("content_block_stop", json!({"index": self.blocks})));
            self.text_open = false;
            self.blocks += 1;
        }
    }

    fn text_delta(&self, text: String) -> Event {
        event("content_block_delta", json!({"index": self.blocks, "delta": {"type": "text_delta", "text": text}}))
    }
}

/// An SSE event whose data repeats its name as `type`.
fn event(name: &str, mut data: Value) -> Event {
    data["type"] = json!(name);
    Event::default().event(name).data(data.to_string())
}

impl Formatter for Out {
    fn start(&mut self) -> Vec<Event> {
        vec![event(
            "message_start",
            json!({"message": {
                "id": self.id,
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {"input_tokens": self.prepared.prompt.len(), "output_tokens": 0},
            }}),
        )]
    }

    fn piece(&mut self, piece: Piece) -> Vec<Event> {
        self.collector.push(&piece);
        let mut events = Vec::new();
        match piece {
            Piece::Delta { text, .. } => {
                if text.is_empty() {
                } else if !self.text_open && text.trim().is_empty() {
                    self.pending_ws.push_str(&text);
                } else {
                    self.open_text(&mut events);
                    let text = std::mem::take(&mut self.pending_ws) + &text;
                    events.push(self.text_delta(text));
                }
            }
            Piece::Done { end, .. } => {
                if end.tool_calls.is_empty() && self.blocks == 0 {
                    self.open_text(&mut events);
                    if !self.pending_ws.is_empty() {
                        let ws = std::mem::take(&mut self.pending_ws);
                        events.push(self.text_delta(ws));
                    }
                }
                self.close_text(&mut events);
                for call in &end.tool_calls {
                    let (id, input) = self.tool_use(call);
                    let index = self.blocks;
                    events.push(event(
                        "content_block_start",
                        json!({"index": index, "content_block": {"type": "tool_use", "id": id, "name": call.name, "input": {}}}),
                    ));
                    events.push(event(
                        "content_block_delta",
                        json!({"index": index, "delta": {"type": "input_json_delta", "partial_json": input.to_string()}}),
                    ));
                    events.push(event("content_block_stop", json!({"index": index})));
                    self.blocks += 1;
                }
                let (stop_reason, stop_sequence) = stop_fields(end.finish, &end.stop_reason);
                events.push(event(
                    "message_delta",
                    json!({
                        "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
                        "usage": {"output_tokens": end.usage.completion_tokens},
                    }),
                ));
            }
            Piece::Error(e) => events.push(event("error", anthropic(e).body())),
        }
        events
    }

    fn end(&mut self) -> Vec<Event> {
        self.state.record(&self.id, Dialect::Anthropic, &self.prepared, &self.collector, &self.tags);
        vec![event("message_stop", json!({}))]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_map_to_template_messages() {
        let msgs = vec![
            json!({"role": "user", "content": [
                {"type": "text", "text": "look", "cache_control": {"type": "ephemeral"}},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
            ]}),
            json!({"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hm", "signature": "s"},
                {"type": "text", "text": "calling"},
                {"type": "tool_use", "id": "t1", "name": "click", "input": {"x": 1}},
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "done"}, {"type": "image", "source": {"type": "url", "url": "/s.png"}}]},
                {"type": "text", "text": "next?"},
            ]}),
        ];
        let system = system_text(Some(System::Blocks(vec![
            json!({"type": "text", "text": "a"}),
            json!({"type": "text", "text": "b"}),
        ])))
        .unwrap();
        let (out, media) = conversation(system, &msgs).unwrap();
        assert_eq!(
            out,
            vec![
                json!({"role": "system", "content": "a\n\nb"}),
                json!({"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image"}]}),
                json!({"role": "assistant", "content": "calling", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "click", "arguments": {"x": 1}}}]}),
                json!({"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "done"}, {"type": "image"}]}),
                json!({"role": "user", "content": [{"type": "text", "text": "next?"}]}),
            ]
        );
        assert_eq!(
            media,
            vec![MediaRef::Image(Source::Base64("AA==".into())), MediaRef::Image(Source::Url("/s.png".into()))]
        );
    }

    #[test]
    fn unsupported_requests_fail_closed() {
        assert!(conversation(None, &[json!({"role": "system", "content": "x"})]).is_err());
        assert!(
            conversation(None, &[json!({"role": "user", "content": [{"type": "document", "source": {}}]})]).is_err()
        );
        assert!(conversation(None, &[]).is_err());
        assert!(tool_schemas(Some(vec![json!({"type": "web_search_20250305", "name": "web_search"})])).is_err());
        assert!(tool_schemas(Some(vec![json!({"name": "f"})])).is_err());
        assert!(parse_tools(Some(&json!({"type": "any"}))).is_err());
        assert!(!parse_tools(Some(&json!({"type": "none"}))).unwrap());
        assert_eq!(
            tool_schemas(Some(vec![json!({"name": "f", "description": "d", "input_schema": {"type": "object"}})]))
                .unwrap(),
            Some(
                json!([{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}])
            )
        );
    }
}
