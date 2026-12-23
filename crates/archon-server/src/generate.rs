//! Generation shared by the OpenAI and Anthropic front ends.
//!
//! A front end turns its request into a [`Conversation`] (template-form
//! messages + media in prompt order) and a [`GenSpec`]; [`AppState::prepare`]
//! renders and tokenizes it, [`AppState::generate`] runs `n` engine requests
//! and reports each choice as a sequence of [`Piece`]s. Streaming formats
//! pieces as they arrive; non-streaming folds them with a [`Collector`], so
//! both paths share one text pipeline and produce the same output.
//!
//! Per choice, each generated token goes through
//! [`Detokenizer`] -> [`StopMatcher`] -> [`ToolCallSplitter`]. Eos / stop
//! token ids end the text without contributing to it (unless
//! `include_stop_str_in_output`); a stop string aborts the engine request,
//! and tokens the engine produced after the match are not reported.
//!
//! Contract checks (a violation is a 500, never a silently wrong answer):
//! * the engine's `prompt_tokens` equals the prepared prompt length;
//! * reported `completion_tokens` equals the tokens reported to the client
//!   (the engine's count, or at least it after a stop-string abort);
//! * a `Stop(t)` finish ends with token `t`;
//! * every reported logprob is finite and `<= 0` (up to rounding).

use std::sync::Arc;

use archon_core::Media;
use archon_engine::{
    Event, FinishReason, MediaItem, Request, RequestStream, SamplingParams, TokenOutput, Usage, Weights,
};
use archon_models::Processor;
use archon_tokenizer::{Detokenizer, RenderOptions, StopMatcher, ToolCall, ToolCallSplitter};
use futures_util::future::join_all;
use serde_json::Value;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::AppState;
use crate::error::{ApiError, ApiResult};
use crate::media::MediaRef;

/// Largest logprob accepted as `<= 0` (f32 log-softmax rounding).
const LOGPROB_SLACK: f32 = 1e-3;

/// A chat in chat-template form.
#[derive(Clone, Debug, Default)]
pub struct Conversation {
    /// Messages whose content is a string or a list of
    /// `{"type": "text", "text"}` / `{"type": "image"}` / `{"type": "video"}` / `{"type": "audio"}`.
    pub messages: Vec<Value>,
    /// The media of `messages`, in order.
    pub media: Vec<MediaRef>,
    pub render: RenderOptions,
}

/// A tokenized conversation, ready for the engine.
#[derive(Clone, Debug)]
pub struct Prepared {
    pub prompt: Vec<u32>,
    pub media: Vec<MediaItem>,
}

/// How to generate and post-process each choice.
#[derive(Clone, Debug)]
pub struct GenSpec {
    /// `max_tokens` already resolved; choice `i` uses `seed + i`.
    pub sampling: SamplingParams,
    pub n: usize,
    pub stop: Vec<String>,
    pub include_stop_str: bool,
    pub skip_special_tokens: bool,
    /// Split tool calls out of the text with the family's parser.
    pub parse_tools: bool,
    pub cache_salt: Option<String>,
    pub weights: Weights,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
    ToolCalls,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// A `stop_token_ids` entry (not reported for the model's eos).
    Token(u32),
    /// A stop string.
    Text(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChoiceEnd {
    pub finish: Finish,
    pub stop_reason: Option<StopReason>,
    pub tool_calls: Vec<ToolCall>,
    /// `completion_tokens` counts the tokens reported for this choice.
    pub usage: Usage,
}

#[derive(Debug)]
pub enum Piece {
    /// Content text and the tokens consumed since this choice's previous piece.
    Delta {
        index: usize,
        text: String,
        tokens: Vec<TokenOutput>,
    },
    Done {
        index: usize,
        end: ChoiceEnd,
    },
    Error(ApiError),
}

/// One choice folded from its pieces.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChoiceRecord {
    pub content: String,
    pub tokens: Vec<TokenOutput>,
    pub end: Option<ChoiceEnd>,
}

/// Folds pieces into per-choice records.
#[derive(Clone, Debug, Default)]
pub struct Collector {
    pub choices: Vec<ChoiceRecord>,
}

impl Collector {
    pub fn new(n: usize) -> Self {
        Self { choices: vec![ChoiceRecord::default(); n] }
    }

    pub fn push(&mut self, piece: &Piece) {
        match piece {
            Piece::Delta { index, text, tokens } => {
                let c = &mut self.choices[*index];
                c.content.push_str(text);
                c.tokens.extend(tokens.iter().cloned());
            }
            Piece::Done { index, end } => self.choices[*index].end = Some(end.clone()),
            Piece::Error(_) => {}
        }
    }

    /// Usage over all choices: the prompt once, completions summed, cached
    /// tokens of the first choice.
    pub fn usage(&self) -> Usage {
        let ends = || self.choices.iter().filter_map(|c| c.end.as_ref());
        Usage {
            prompt_tokens: ends().next().map_or(0, |e| e.usage.prompt_tokens),
            completion_tokens: ends().map(|e| e.usage.completion_tokens).sum(),
            cached_tokens: ends().next().map_or(0, |e| e.usage.cached_tokens),
        }
    }
}

impl AppState {
    /// Load media, render the template and tokenize (off the async runtime).
    pub async fn prepare(&self, conv: Conversation) -> ApiResult<Prepared> {
        let media: Vec<Media> = self.media.load(conv.media).await?;
        let processor = self.processor.clone();
        tokio::task::spawn_blocking(move || -> ApiResult<Prepared> {
            let messages = Value::Array(conv.messages);
            let prompt = processor.prepare(&messages, &conv.render, &media)?;
            let media = prompt.media.into_iter().map(|m| MediaItem::new(m.input)).collect();
            Ok(Prepared { prompt: prompt.ids, media })
        })
        .await
        .map_err(|e| ApiError::internal(format!("prepare task: {e}")))?
    }

    /// Resolve `max_tokens` (default: the rest of the model length) and
    /// validate `sampling` against the engine before anything is submitted.
    pub fn resolve_sampling(
        &self,
        sampling: &mut SamplingParams,
        max_tokens: Option<usize>,
        prompt_len: usize,
    ) -> ApiResult<()> {
        let max_len = self.engine.info().max_model_len;
        if prompt_len >= max_len {
            return Err(ApiError::invalid(format!(
                "prompt of {prompt_len} tokens leaves no room in the model length {max_len}"
            )));
        }
        sampling.max_tokens = match max_tokens {
            Some(0) => return Err(ApiError::invalid("max_tokens must be at least 1")),
            Some(m) if prompt_len + m > max_len => {
                return Err(ApiError::invalid(format!(
                    "prompt of {prompt_len} tokens + max_tokens {m} exceeds the model length {max_len}"
                )));
            }
            Some(m) => m,
            None => max_len - prompt_len,
        };
        sampling.validate(self.engine.info().vocab_size)?;
        Ok(())
    }

    /// Submit the `n` choices and stream their pieces. Dropping the receiver
    /// aborts the remaining work.
    pub fn generate(self: &Arc<Self>, prepared: &Prepared, spec: GenSpec) -> UnboundedReceiver<Piece> {
        let (tx, rx) = unbounded_channel();
        let spec = Arc::new(spec);
        let streams: Vec<RequestStream> = (0..spec.n)
            .map(|i| {
                let mut sampling = spec.sampling.clone();
                sampling.seed = sampling.seed.map(|s| s.wrapping_add(i as u64));
                let mut req = Request::new(prepared.prompt.clone(), prepared.media.clone(), sampling);
                req.cache_salt = spec.cache_salt.clone();
                req.weights = spec.weights;
                self.engine.submit(req)
            })
            .collect();
        let state = self.clone();
        let prompt_len = prepared.prompt.len();
        tokio::spawn(async move {
            let runs = streams.into_iter().enumerate().map(|(index, stream)| {
                let (state, spec, tx) = (state.clone(), spec.clone(), tx.clone());
                async move {
                    if let Err(e) = run_choice(&state, &spec, prompt_len, index, stream, &tx).await {
                        let _ = tx.send(Piece::Error(e));
                    }
                }
            });
            join_all(runs).await;
        });
        rx
    }

    /// The tokens that end a choice (with `sampling`).
    fn stops(&self, sampling: &SamplingParams, id: u32) -> bool {
        sampling.stop_token_ids.contains(&id) || (!sampling.ignore_eos && self.engine.info().eos.contains(&id))
    }
}

/// Text post-processing of one choice.
struct TextPipeline {
    processor: Arc<Processor>,
    detok: Detokenizer,
    stop: StopMatcher,
    tools: Option<ToolCallSplitter>,
}

impl TextPipeline {
    fn new(processor: Arc<Processor>, spec: &GenSpec) -> Self {
        let chat = processor.chat();
        let detok = Detokenizer::new(chat.tokenizer().clone(), spec.skip_special_tokens);
        let stop = StopMatcher::new(spec.stop.clone(), spec.include_stop_str);
        let tools = spec.parse_tools.then(|| ToolCallSplitter::new(chat.tool_parser()));
        Self { processor, detok, stop, tools }
    }

    fn release(&mut self, text: &str) -> String {
        let t = self.stop.push(text);
        match &mut self.tools {
            Some(s) => s.push(&t),
            None => t,
        }
    }

    fn push(&mut self, id: u32) -> ApiResult<String> {
        let text = self.detok.push(id)?;
        Ok(self.release(&text))
    }

    fn stop_hit(&self) -> Option<&str> {
        self.stop.hit()
    }

    /// Remaining content and the parsed tool calls.
    fn finish(&mut self) -> ApiResult<(String, Vec<ToolCall>)> {
        let mut out = String::new();
        if self.stop.hit().is_none() {
            let tail = self.detok.flush()?;
            out.push_str(&self.release(&tail));
            if self.stop.hit().is_none() {
                let held = self.stop.flush();
                out.push_str(&match &mut self.tools {
                    Some(s) => s.push(&held),
                    None => held,
                });
            }
        }
        let mut calls = Vec::new();
        if let Some(s) = &mut self.tools {
            let (content, parsed) = s.finish(self.processor.chat().tool_parser());
            out.push_str(&content);
            calls = parsed;
        }
        Ok((out, calls))
    }
}

fn check_logprobs(t: &TokenOutput) -> ApiResult<()> {
    let ok = |lp: f32| lp.is_finite() && lp <= LOGPROB_SLACK;
    if ok(t.logprob) && t.top.iter().all(|&(_, lp)| ok(lp)) {
        Ok(())
    } else {
        Err(ApiError::internal(format!("engine reported an invalid logprob for token {}: {:?}", t.id, t)))
    }
}

async fn run_choice(
    state: &AppState,
    spec: &GenSpec,
    prompt_len: usize,
    index: usize,
    mut stream: RequestStream,
    tx: &UnboundedSender<Piece>,
) -> ApiResult<()> {
    let mut text = TextPipeline::new(state.processor.clone(), spec);
    let mut consumed: Vec<u32> = Vec::new();
    let mut stopped = false;
    loop {
        let event = tokio::select! {
            e = stream.recv() => e.ok_or_else(|| ApiError::internal("engine stopped before the request finished"))?,
            // The client is gone: dropping the stream aborts the request.
            () = tx.closed() => return Ok(()),
        };
        match event {
            Event::Token(t) => {
                if stopped {
                    continue;
                }
                check_logprobs(&t)?;
                consumed.push(t.id);
                let delta = if state.stops(&spec.sampling, t.id) && !spec.include_stop_str {
                    String::new()
                } else {
                    text.push(t.id)?
                };
                if text.stop_hit().is_some() {
                    stopped = true;
                    stream.abort();
                }
                if tx.send(Piece::Delta { index, text: delta, tokens: vec![t] }).is_err() {
                    return Ok(());
                }
            }
            Event::Error(e) => return Err(e.into()),
            Event::Finished { reason, usage } => {
                if usage.prompt_tokens != prompt_len {
                    return Err(ApiError::internal(format!(
                        "engine counted {} prompt tokens for a {prompt_len}-token prompt",
                        usage.prompt_tokens
                    )));
                }
                let n = consumed.len();
                let counted = if stopped { usage.completion_tokens >= n } else { usage.completion_tokens == n };
                if !counted {
                    return Err(ApiError::internal(format!(
                        "engine counted {} completion tokens, {n} were reported",
                        usage.completion_tokens
                    )));
                }
                let mut finish = match reason {
                    _ if stopped => Finish::Stop,
                    FinishReason::Stop(t) if consumed.last() == Some(&t) => Finish::Stop,
                    FinishReason::Stop(t) => {
                        return Err(ApiError::internal(format!(
                            "engine stopped on token {t}, last was {:?}",
                            consumed.last()
                        )));
                    }
                    FinishReason::Length => Finish::Length,
                    FinishReason::Abort => {
                        return Err(ApiError::new(
                            axum::http::StatusCode::SERVICE_UNAVAILABLE,
                            "request aborted by the engine",
                        ));
                    }
                };
                let stop_reason = match (text.stop_hit(), reason) {
                    (Some(s), _) => Some(StopReason::Text(s.to_string())),
                    (None, FinishReason::Stop(t)) if spec.sampling.stop_token_ids.contains(&t) => {
                        Some(StopReason::Token(t))
                    }
                    _ => None,
                };
                let (tail, tool_calls) = text.finish()?;
                if !tool_calls.is_empty() {
                    finish = Finish::ToolCalls;
                }
                if !tail.is_empty() && tx.send(Piece::Delta { index, text: tail, tokens: vec![] }).is_err() {
                    return Ok(());
                }
                let usage = Usage { completion_tokens: n, ..usage };
                let _ = tx.send(Piece::Done { index, end: ChoiceEnd { finish, stop_reason, tool_calls, usage } });
                return Ok(());
            }
        }
    }
}
