//! Multi-turn episodes as trajectories.
//!
//! An agent's turn `k + 1` prompt usually starts with turn `k`'s prompt and
//! completion (the chat template re-renders the history): the extension is
//! environment output (tool results, observations — mask 0) and the new
//! completion is policy output (mask 1), so the whole episode trains as one
//! sequence. A turn whose prompt does not extend the previous sequence
//! (history rewritten, re-tokenized differently, truncated) starts a new
//! segment; every segment of an episode gets its reward.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use archon_engine::{MediaItem, TokenOutput, Weights};
use archon_server::{Finish as ServedFinish, Interaction, InteractionSink};
use serde::{Deserialize, Serialize};

use crate::trajectory::{Finish, Trajectory};

#[derive(Clone, Debug)]
struct Segment {
    tokens: Vec<u32>,
    prompt_len: usize,
    media: Vec<MediaItem>,
    mask: Vec<f32>,
    logprobs: Vec<f32>,
    versions: Vec<u64>,
    finish: Finish,
    turns: usize,
}

/// Chains an episode's turns (see the module docs).
#[derive(Clone, Debug, Default)]
pub struct EpisodeBuilder {
    segments: Vec<Segment>,
}

impl EpisodeBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Turns pushed so far.
    pub fn turns(&self) -> usize {
        self.segments.iter().map(|s| s.turns).sum()
    }

    pub fn segments(&self) -> usize {
        self.segments.len()
    }

    /// Add a turn: its full prompt (history included), the prompt's media
    /// and the sampled tokens.
    pub fn push(&mut self, prompt: &[u32], media: &[MediaItem], tokens: &[TokenOutput], finish: Finish) {
        let extends = self.segments.last().is_some_and(|s| {
            prompt.len() >= s.tokens.len()
                && prompt.starts_with(&s.tokens)
                && media.len() >= s.media.len()
                && s.media.iter().zip(media).all(|(a, b)| a.hash == b.hash)
        });
        if extends {
            let s = self.segments.last_mut().expect("segment");
            let env = &prompt[s.tokens.len()..];
            let last = s.versions.last().copied().unwrap_or(0);
            s.tokens.extend_from_slice(env);
            s.mask.extend(std::iter::repeat_n(0.0, env.len()));
            s.logprobs.extend(std::iter::repeat_n(0.0, env.len()));
            s.versions.extend(std::iter::repeat_n(last, env.len()));
            s.media = media.to_vec();
        } else {
            self.segments.push(Segment {
                tokens: prompt.to_vec(),
                prompt_len: prompt.len(),
                media: media.to_vec(),
                mask: Vec::new(),
                logprobs: Vec::new(),
                versions: Vec::new(),
                finish: Finish::Stop,
                turns: 0,
            });
        }
        let s = self.segments.last_mut().expect("segment");
        s.tokens.extend(tokens.iter().map(|t| t.id));
        s.mask.extend(std::iter::repeat_n(1.0, tokens.len()));
        s.logprobs.extend(tokens.iter().map(|t| t.logprob));
        s.versions.extend(tokens.iter().map(|t| t.policy_version));
        s.finish = finish;
        s.turns += 1;
    }

    /// The episode's segments as trajectories `{id}.{k}`, all with `reward`
    /// and advantage group `group`.
    pub fn finish(self, id: &str, task: &str, group: &str, reward: f64) -> Vec<Trajectory> {
        self.segments
            .into_iter()
            .enumerate()
            .map(|(k, s)| Trajectory {
                id: format!("{id}.{k}"),
                task: task.to_string(),
                group: group.to_string(),
                tokens: s.tokens,
                prompt_len: s.prompt_len,
                media: s.media,
                mask: s.mask,
                logprobs: s.logprobs,
                versions: s.versions,
                finish: s.finish,
                reward,
                advantage: None,
                info: [("turns".to_string(), s.turns as f64)].into(),
                text: String::new(),
            })
            .collect()
    }
}

/// What an [`EpisodeRecorder`] records. Base-weight requests and requests
/// sent with `x-archon-record: 0` are never recorded.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RecorderConfig {
    /// Also record requests without [`archon_server::EPISODE_HEADER`], each
    /// as a one-turn episode named by its response id (`chatcmpl-…`,
    /// `msg_…`), so an agent can reward the responses it got back.
    pub untagged: bool,
    /// Record only requests sampled at this temperature (the trainer's: the
    /// behavior logprobs are `log_softmax(logits / temperature)`).
    pub temperature: Option<f32>,
    /// Open episodes kept at most (each holds its prompt's media); the
    /// earliest started is dropped first.
    pub capacity: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecorderStats {
    /// Turns recorded.
    pub recorded: u64,
    /// Open episodes dropped to stay within the capacity.
    pub evicted: u64,
    pub skipped_base: u64,
    pub skipped_opt_out: u64,
    /// Sampled at another temperature than the trainer's.
    pub skipped_temperature: u64,
}

#[derive(Default)]
struct Open {
    /// Episode -> (start number, turns).
    episodes: HashMap<String, (u64, EpisodeBuilder)>,
    /// Start order; entries of closed episodes are skipped (and compacted).
    order: VecDeque<(u64, String)>,
    started: u64,
    stats: RecorderStats,
}

/// Records an HTTP agent's requests by episode ([`archon_server::EPISODE_HEADER`]),
/// so agents that only speak OpenAI/Anthropic become trainable unchanged.
/// The reward is given to [`finish`](Self::finish) (in-process, or by the
/// agent over HTTP: [`crate::agent`]); only choice 0 of each request is
/// recorded. Untagged requests are ignored unless
/// [`RecorderConfig::untagged`].
#[derive(Default)]
pub struct EpisodeRecorder {
    cfg: RecorderConfig,
    open: Mutex<Open>,
}

impl EpisodeRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(cfg: RecorderConfig) -> Self {
        Self { cfg, open: Mutex::default() }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Open> {
        self.open.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Episodes with recorded turns.
    pub fn open(&self) -> usize {
        self.lock().episodes.len()
    }

    pub fn stats(&self) -> RecorderStats {
        self.lock().stats
    }

    /// Close `episode`: its trajectories (empty if nothing was recorded).
    pub fn finish(&self, episode: &str, task: &str, group: &str, reward: f64) -> Vec<Trajectory> {
        self.lock().episodes.remove(episode).map(|(_, b)| b.finish(episode, task, group, reward)).unwrap_or_default()
    }

    /// Drop `episode` without training on it; whether it was open.
    pub fn discard(&self, episode: &str) -> bool {
        self.lock().episodes.remove(episode).is_some()
    }
}

impl InteractionSink for EpisodeRecorder {
    fn record(&self, i: Interaction) {
        let Some(choice) = i.choices.first() else { return };
        let Some(end) = &choice.end else { return };
        let Some(episode) = i.episode.or_else(|| self.cfg.untagged.then_some(i.id)) else { return };
        let mut open = self.lock();
        let stats = &mut open.stats;
        if i.weights == Weights::Base {
            stats.skipped_base += 1;
            return;
        }
        if !i.record {
            stats.skipped_opt_out += 1;
            return;
        }
        if self.cfg.temperature.is_some_and(|t| (t - i.temperature).abs() > 1e-6) {
            stats.skipped_temperature += 1;
            return;
        }
        stats.recorded += 1;
        let finish = match end.finish {
            ServedFinish::Length => Finish::Length,
            ServedFinish::Stop | ServedFinish::ToolCalls => Finish::Stop,
        };
        let Open { episodes, order, started, stats } = &mut *open;
        let (_, builder) = episodes.entry(episode.clone()).or_insert_with(|| {
            *started += 1;
            order.push_back((*started, episode));
            (*started, EpisodeBuilder::new())
        });
        builder.push(&i.prompt, &i.media, &choice.tokens, finish);
        let live = |episodes: &HashMap<String, (u64, EpisodeBuilder)>, (n, e): &(u64, String)| {
            episodes.get(e).is_some_and(|(m, _)| m == n)
        };
        if let Some(cap) = self.cfg.capacity {
            while episodes.len() > cap {
                let Some(first) = order.pop_front() else { break };
                if live(episodes, &first) {
                    episodes.remove(&first.1);
                    stats.evicted += 1;
                }
            }
        }
        if order.len() > 2 * episodes.len() + 64 {
            order.retain(|x| live(episodes, x));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(ids: &[u32], version: u64) -> Vec<TokenOutput> {
        ids.iter().map(|&id| TokenOutput { id, logprob: -(id as f32), top: vec![], policy_version: version }).collect()
    }

    #[test]
    fn turns_chain_into_one_sequence() {
        let mut b = EpisodeBuilder::new();
        b.push(&[1, 2], &[], &toks(&[3, 4], 0), Finish::Stop);
        // History + observation 5, 6, then the next completion.
        b.push(&[1, 2, 3, 4, 5, 6], &[], &toks(&[7], 1), Finish::Length);
        // A rewritten history starts a new segment.
        b.push(&[1, 9], &[], &toks(&[8], 1), Finish::Stop);
        assert_eq!((b.turns(), b.segments()), (3, 2));
        let t = b.finish("ep", "task", "g", 0.5);
        assert_eq!(t[0].tokens, [1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(t[0].prompt_len, 2);
        assert_eq!(t[0].mask, [1.0, 1.0, 0.0, 0.0, 1.0]);
        assert_eq!(t[0].logprobs, [-3.0, -4.0, 0.0, 0.0, -7.0]);
        assert_eq!(t[0].versions, [0, 0, 0, 0, 1]);
        assert_eq!((t[0].finish, t[0].head_version(), t[0].mixed_versions()), (Finish::Length, Some(0), true));
        assert_eq!((t[1].id.as_str(), t[1].tokens.as_slice(), t[1].prompt_len), ("ep.1", &[1, 9, 8][..], 2));
        for x in &t {
            x.validate().unwrap();
            assert_eq!((x.reward, x.group.as_str()), (0.5, "g"));
        }
    }
}
