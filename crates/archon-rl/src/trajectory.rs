//! Trajectories: what a rollout produced, as the trainer will score it.

use std::collections::BTreeMap;

use archon_core::{Error, Result};
use archon_engine::{FinishReason, MediaHash, MediaItem, TokenOutput};
use archon_train::Sample;
use serde::{Deserialize, Serialize};

use crate::flaws::{RlFlaw, active};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Finish {
    /// Ended by an eos/stop token (or the agent ended the episode).
    Stop,
    /// Cut off by its token limit.
    Length,
    Abort,
}

impl From<FinishReason> for Finish {
    fn from(f: FinishReason) -> Self {
        match f {
            FinishReason::Stop(_) => Finish::Stop,
            FinishReason::Length => Finish::Length,
            FinishReason::Abort => Finish::Abort,
        }
    }
}

/// What a trajectory cut off by its token limit is worth.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Truncation {
    /// Reward 0 (v0.2's contract: an unfinished answer earns nothing).
    #[default]
    ZeroReward,
    /// Keep the environment's reward (tasks without a natural end).
    Keep,
}

/// One sequence for the trainer: a prompt and the tokens after it, each
/// with the logprob and policy version it was sampled with.
///
/// Completion tokens with mask 0 were not sampled by the policy (tool or
/// environment output between turns, see [`EpisodeBuilder`](crate::EpisodeBuilder)):
/// their logprob is 0 and their version is the last sampled one.
#[derive(Clone, Debug)]
pub struct Trajectory {
    pub id: String,
    /// The task it answers (dataset row, game, ...).
    pub task: String,
    /// Advantage group: rewards are normalized within it.
    pub group: String,
    /// Prompt followed by the completion.
    pub tokens: Vec<u32>,
    pub prompt_len: usize,
    /// Media of the prompt, in placeholder order.
    pub media: Vec<MediaItem>,
    /// Per completion token.
    pub mask: Vec<f32>,
    pub logprobs: Vec<f32>,
    pub versions: Vec<u64>,
    pub finish: Finish,
    pub reward: f64,
    /// A precomputed advantage (e.g. a discounted return); all or none of a
    /// step's trajectories set it.
    pub advantage: Option<f64>,
    /// Reward components and other per-trajectory scalars (averaged in the
    /// step metrics).
    pub info: BTreeMap<String, f64>,
    /// Decoded completion, for inspection.
    pub text: String,
}

impl Trajectory {
    /// A single-turn trajectory: `prompt` then the sampled `tokens`.
    pub fn sampled(
        id: String,
        task: String,
        group: String,
        prompt: Vec<u32>,
        media: Vec<MediaItem>,
        tokens: &[TokenOutput],
        finish: Finish,
    ) -> Self {
        let prompt_len = prompt.len();
        let mut all = prompt;
        all.extend(tokens.iter().map(|t| t.id));
        Self {
            id,
            task,
            group,
            tokens: all,
            prompt_len,
            media,
            mask: vec![1.0; tokens.len()],
            logprobs: tokens.iter().map(|t| t.logprob).collect(),
            versions: tokens.iter().map(|t| t.policy_version).collect(),
            finish,
            reward: 0.0,
            advantage: None,
            info: BTreeMap::new(),
            text: String::new(),
        }
    }

    pub fn completion_len(&self) -> usize {
        self.tokens.len().saturating_sub(self.prompt_len)
    }

    /// The oldest policy version among the sampled tokens (`None`: nothing
    /// sampled). Off-policyness is measured from it.
    pub fn head_version(&self) -> Option<u64> {
        self.versions.iter().zip(&self.mask).filter(|(_, m)| **m != 0.0).map(|(v, _)| *v).min()
    }

    /// Sampled by more than one policy version (a partial rollout).
    pub fn mixed_versions(&self) -> bool {
        let mut it = self.versions.iter().zip(&self.mask).filter(|(_, m)| **m != 0.0).map(|(v, _)| *v);
        it.next().is_some_and(|first| it.any(|v| v != first))
    }

    pub fn truncated(&self) -> bool {
        self.finish == Finish::Length
    }

    /// Apply `policy` to a truncated trajectory; returns whether it was.
    pub fn apply_truncation(&mut self, policy: Truncation) -> bool {
        let truncated = self.truncated();
        if truncated && policy == Truncation::ZeroReward && !active(RlFlaw::KeepTruncatedReward) {
            self.reward = 0.0;
        }
        truncated
    }

    pub fn validate(&self) -> Result<()> {
        let n = self.completion_len();
        if self.prompt_len == 0 || self.prompt_len > self.tokens.len() {
            return Err(Error::invalid(format!("trajectory {}: prompt_len out of range", self.id)));
        }
        if self.mask.len() != n || self.logprobs.len() != n || self.versions.len() != n {
            return Err(Error::invalid(format!(
                "trajectory {}: {} completion tokens but {} mask / {} logprobs / {} versions",
                self.id,
                n,
                self.mask.len(),
                self.logprobs.len(),
                self.versions.len()
            )));
        }
        Ok(())
    }

    /// The training sample: behavior logprobs from the engine, the group as
    /// the advantage group.
    pub fn to_sample(&self) -> Sample {
        Sample {
            tokens: self.tokens.clone(),
            media: self.media.clone(),
            prompt_len: self.prompt_len,
            mask: self.mask.clone(),
            behavior: Some(self.logprobs.clone()),
            reward: self.reward,
            group: Some(self.group.clone()),
            advantage: self.advantage,
        }
    }

    /// The serialized form (media by content hash).
    pub fn record(&self, step: Option<u64>) -> Record {
        Record {
            id: self.id.clone(),
            step,
            task: self.task.clone(),
            group: self.group.clone(),
            tokens: self.tokens.clone(),
            prompt_len: self.prompt_len,
            media: self.media.iter().map(|m| hex(&m.hash)).collect(),
            mask: self.mask.clone(),
            logprobs: self.logprobs.clone(),
            versions: self.versions.clone(),
            finish: self.finish,
            reward: self.reward,
            advantage: self.advantage,
            info: self.info.clone(),
            text: self.text.clone(),
        }
    }

    /// Rebuild from a record, resolving its media with `media`.
    pub fn from_record(r: Record, mut media: impl FnMut(MediaHash) -> Result<MediaItem>) -> Result<Self> {
        let media = r.media.iter().map(|h| parse_hex(h).and_then(&mut media)).collect::<Result<_>>()?;
        let t = Self {
            id: r.id,
            task: r.task,
            group: r.group,
            tokens: r.tokens,
            prompt_len: r.prompt_len,
            media,
            mask: r.mask,
            logprobs: r.logprobs,
            versions: r.versions,
            finish: r.finish,
            reward: r.reward,
            advantage: r.advantage,
            info: r.info,
            text: r.text,
        };
        t.validate()?;
        Ok(t)
    }
}

/// A [`Trajectory`] on disk (one `trajectories.jsonl` line).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    /// The training step that consumed it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u64>,
    pub task: String,
    pub group: String,
    pub tokens: Vec<u32>,
    pub prompt_len: usize,
    /// Content hashes (hex) of the media, see [`MediaDir`](crate::MediaDir).
    pub media: Vec<String>,
    pub mask: Vec<f32>,
    pub logprobs: Vec<f32>,
    pub versions: Vec<u64>,
    pub finish: Finish,
    pub reward: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advantage: Option<f64>,
    #[serde(default)]
    pub info: BTreeMap<String, f64>,
    #[serde(default)]
    pub text: String,
}

pub fn hex(h: &MediaHash) -> String {
    h.0.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn parse_hex(s: &str) -> Result<MediaHash> {
    let bad = || Error::invalid(format!("bad media hash {s:?}"));
    if s.len() != 64 {
        return Err(bad());
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|_| bad())?;
    }
    Ok(MediaHash(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn traj(finish: Finish, reward: f64) -> Trajectory {
        let tokens: Vec<TokenOutput> = (0..2)
            .map(|i| TokenOutput {
                id: 10 + i,
                logprob: -0.1 * (i + 1) as f32,
                top: vec![],
                policy_version: 3 + i as u64,
            })
            .collect();
        let mut t = Trajectory::sampled("s5".into(), "t".into(), "g".into(), vec![1], vec![], &tokens, finish);
        t.reward = reward;
        t
    }

    /// v0.2 `test_captured_truncation_contract`.
    #[test]
    fn truncation_zeroes_the_reward() {
        for (finish, truncated) in [(Finish::Length, true), (Finish::Stop, false)] {
            let mut t = traj(finish, 1.0);
            assert_eq!(t.apply_truncation(Truncation::ZeroReward), truncated);
            assert_eq!(t.reward, if truncated { 0.0 } else { 1.0 });
            let mut kept = traj(finish, 1.0);
            kept.apply_truncation(Truncation::Keep);
            assert_eq!(kept.reward, 1.0);
        }
    }

    #[test]
    fn versions_and_samples() {
        let mut t = traj(Finish::Stop, 1.0);
        assert_eq!(t.head_version(), Some(3));
        assert!(t.mixed_versions());
        t.mask[0] = 0.0;
        assert_eq!(t.head_version(), Some(4));
        assert!(!t.mixed_versions());
        t.validate().unwrap();
        let s = t.to_sample();
        assert_eq!((s.prompt_len, s.tokens.len(), s.behavior.unwrap().len()), (1, 3, 2));
        assert_eq!(s.group.as_deref(), Some("g"));
        let back = Trajectory::from_record(t.record(Some(7)), |_| unreachable!()).unwrap();
        assert_eq!(back.record(Some(7)), t.record(Some(7)));
        let h = MediaHash([0xab; 32]);
        assert_eq!(parse_hex(&hex(&h)).unwrap(), h);
        assert!(parse_hex("zz").is_err());
    }
}
