use std::sync::Arc;

use archon_core::{Error, MediaInput};

use crate::hash::{MediaHash, media_hash};
use crate::sampling::SamplingParams;

/// Caller-chosen request identity (unique among live requests).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(pub u64);

/// A pre-processed media item and its content hash (the key of the encoder
/// cache and of prefix-cache blocks holding its placeholder tokens).
#[derive(Clone, Debug)]
pub struct MediaItem {
    pub input: Arc<MediaInput>,
    pub hash: MediaHash,
}

impl MediaItem {
    /// Hash `input` (sha256 over its geometry and values; ~10 ms for a
    /// 1280x720 image — do it off the engine thread).
    pub fn new(input: MediaInput) -> Self {
        let hash = media_hash(&input);
        Self { input: Arc::new(input), hash }
    }

    /// Trust a caller-computed content hash (e.g. of the encoded file plus
    /// the processor settings). Equal hashes must mean equal inputs.
    pub fn with_hash(input: Arc<MediaInput>, hash: MediaHash) -> Self {
        Self { input, hash }
    }
}

/// One generation request: a rendered, tokenized prompt (placeholders
/// expanded, see [`archon_core::Model::media_tokens`]) and its media in order
/// of appearance.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub media: Vec<MediaItem>,
    pub sampling: SamplingParams,
    /// Isolates prefix-cache sharing (e.g. per tenant or adapter version).
    pub cache_salt: Option<String>,
}

impl Request {
    pub fn new(prompt: Vec<u32>, media: Vec<MediaItem>, sampling: SamplingParams) -> Self {
        Self { prompt, media, sampling, cache_salt: None }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TokenOutput {
    pub id: u32,
    pub logprob: f32,
    /// Alternatives, most likely first (see [`SamplingParams::logprobs`]).
    pub top: Vec<(u32, f32)>,
    /// Version of the policy (adapter) that sampled the token
    /// ([`Engine::set_adapter`](crate::Engine::set_adapter); 0 = base).
    pub policy_version: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// Sampled an eos or stop token (the last output token).
    Stop(u32),
    /// `max_tokens` or the model length.
    Length,
    Abort,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Prompt tokens served from the prefix cache at admission.
    pub cached_tokens: usize,
}

#[derive(Debug)]
pub enum Event {
    Token(TokenOutput),
    Finished {
        reason: FinishReason,
        usage: Usage,
    },
    /// The request failed (invalid, or its step failed); nothing follows.
    Error(Error),
}

impl Event {
    /// Nothing follows this event.
    pub fn is_last(&self) -> bool {
        !matches!(self, Event::Token(_))
    }
}

/// An [`Event`] of request `id`.
#[derive(Debug)]
pub struct Output {
    pub id: RequestId,
    pub event: Event,
}
