use std::sync::Arc;

use archon_core::{Error, MediaInput};

use crate::hash::{MediaHash, media_hash};
use crate::sampling::SamplingParams;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(pub u64);

#[derive(Clone, Debug)]
pub struct MediaItem {
    pub input: Arc<MediaInput>,
    pub hash: MediaHash,
}

impl MediaItem {
    pub fn new(input: MediaInput) -> Self {
        let hash = media_hash(&input);
        Self { input: Arc::new(input), hash }
    }

    pub fn with_hash(input: Arc<MediaInput>, hash: MediaHash) -> Self {
        Self { input, hash }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Weights {
    #[default]
    Policy,
    Base,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub media: Vec<MediaItem>,
    pub sampling: SamplingParams,
    pub cache_salt: Option<String>,
    pub weights: Weights,
}

impl Request {
    pub fn new(prompt: Vec<u32>, media: Vec<MediaItem>, sampling: SamplingParams) -> Self {
        Self { prompt, media, sampling, cache_salt: None, weights: Weights::Policy }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TokenOutput {
    pub id: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
    pub policy_version: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop(u32),
    Length,
    Abort,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
}

#[derive(Debug)]
pub enum Event {
    Token(TokenOutput),
    Finished { reason: FinishReason, usage: Usage },
    Error(Error),
}

impl Event {
    pub fn is_last(&self) -> bool {
        !matches!(self, Event::Token(_))
    }
}

#[derive(Debug)]
pub struct Output {
    pub id: RequestId,
    pub event: Event,
}
