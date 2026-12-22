//! The group buffer between rollouts and the trainer.
//!
//! Off-policyness is checked when a group is consumed, not when it is
//! produced (the policy may move while it waits): a group whose oldest
//! sampled token is more than `max_offpolicyness` versions behind the
//! trainer — or from a future version — is discarded whole, so a group's
//! advantages are never computed over a subset. Sync training is the
//! special case `max_offpolicyness == 0` with the same filter.

use std::collections::VecDeque;
use std::sync::Mutex;

use archon_train::loss::is_offpolicy;
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use crate::flaws::{RlFlaw, active};
use crate::trajectory::Trajectory;

/// The trajectories of one advantage group.
#[derive(Clone, Debug)]
pub struct Group {
    /// Rollout index (groups train in index order within a step).
    pub index: u64,
    pub trajectories: Vec<Trajectory>,
}

impl Group {
    /// The oldest version that sampled any of its tokens.
    pub fn head_version(&self) -> Option<u64> {
        self.trajectories.iter().filter_map(Trajectory::head_version).min()
    }

    /// Too old (or too new) for a trainer at `version`.
    pub fn is_stale(&self, version: u64, max_offpolicyness: u64) -> bool {
        if active(RlFlaw::NoStaleFilter) {
            return false;
        }
        self.head_version().is_some_and(|h| is_offpolicy(version as i64 - h as i64, max_offpolicyness as i64))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferStats {
    /// Groups put.
    pub produced: u64,
    /// Groups handed to the trainer.
    pub consumed: u64,
    /// Groups dropped as off-policy.
    pub discarded: u64,
}

/// What a [`Buffer::take`] removed.
#[derive(Debug, Default)]
pub struct Taken {
    pub groups: Vec<Group>,
    pub discarded: Vec<Group>,
}

#[derive(Default)]
struct State {
    queue: VecDeque<Group>,
    closed: bool,
    stats: BufferStats,
}

/// FIFO of finished groups; one consumer.
#[derive(Default)]
pub struct Buffer {
    state: Mutex<State>,
    ready: Notify,
}

impl Buffer {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn put(&self, group: Group) {
        let mut s = self.lock();
        s.queue.push_back(group);
        s.stats.produced += 1;
        drop(s);
        self.ready.notify_one();
    }

    /// Wake the consumer for good: [`take`](Self::take) returns what it has.
    pub fn close(&self) {
        self.lock().closed = true;
        self.ready.notify_one();
    }

    pub fn len(&self) -> usize {
        self.lock().queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn stats(&self) -> BufferStats {
        self.lock().stats
    }

    /// Pop groups in arrival order until `n - into.groups.len()` fresh ones
    /// are found, discarding stale ones on the way (later groups are not
    /// examined).
    fn pop_into(&self, into: &mut Taken, n: usize, version: u64, max_offpolicyness: u64) {
        let mut s = self.lock();
        while into.groups.len() < n {
            let Some(g) = s.queue.pop_front() else { break };
            if g.is_stale(version, max_offpolicyness) {
                s.stats.discarded += 1;
                into.discarded.push(g);
            } else {
                s.stats.consumed += 1;
                into.groups.push(g);
            }
        }
    }

    /// Up to `n` fresh groups for a trainer at `version`, without waiting.
    pub fn try_take(&self, n: usize, version: u64, max_offpolicyness: u64) -> Taken {
        let mut out = Taken::default();
        self.pop_into(&mut out, n, version, max_offpolicyness);
        out
    }

    /// `n` fresh groups for a trainer at `version`, waiting for producers
    /// (fewer only once the buffer is closed).
    pub async fn take(&self, n: usize, version: u64, max_offpolicyness: u64) -> Taken {
        let mut out = Taken::default();
        loop {
            let ready = self.ready.notified();
            self.pop_into(&mut out, n, version, max_offpolicyness);
            if out.groups.len() >= n || self.lock().closed {
                return out;
            }
            ready.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trajectory::Finish;
    use archon_engine::TokenOutput;

    fn group(index: u64, version: u64) -> Group {
        let t = TokenOutput { id: 2, logprob: -0.5, top: vec![], policy_version: version };
        let traj = Trajectory::sampled(format!("{index}"), "t".into(), "g".into(), vec![1], vec![], &[t], Finish::Stop);
        Group { index, trajectories: vec![traj] }
    }

    /// v0.2 `test_sync_and_async_share_filter_at_consumption`: versions
    /// 0..=4 queued, the trainer at 3; sync (wait for exactly the expected
    /// count) and async (bounded) consumption apply the same filter.
    #[tokio::test]
    async fn sync_and_async_share_the_filter_at_consumption() {
        for max in [0u64, 2] {
            for sync in [false, true] {
                let buffer = Buffer::new();
                for v in 0..5 {
                    buffer.put(group(v, v));
                }
                let expected: Vec<u64> = (0..5).filter(|&v| !is_offpolicy(3 - v as i64, max as i64)).collect();
                let got = if sync {
                    buffer.take(expected.len(), 3, max).await
                } else {
                    buffer.try_take(expected.len(), 3, max)
                };
                assert_eq!(got.groups.iter().map(|g| g.index).collect::<Vec<_>>(), expected);
                // The newer-than-trainer group is left for the next call.
                assert_eq!(buffer.len(), 1);
                let rest = buffer.try_take(1, 3, max);
                assert!(rest.groups.is_empty());
                assert_eq!(rest.discarded[0].index, 4);
                let s = buffer.stats();
                assert_eq!(
                    (s.produced, s.consumed, s.discarded),
                    (5, expected.len() as u64, 5 - expected.len() as u64)
                );
            }
        }
    }

    #[test]
    fn a_stale_member_discards_the_group() {
        let mut g = group(0, 3);
        g.trajectories.push(group(0, 1).trajectories.remove(0));
        assert_eq!(g.head_version(), Some(1));
        assert!(g.is_stale(3, 1));
        assert!(!g.is_stale(3, 2));
    }

    #[tokio::test]
    async fn take_waits_for_producers_and_close() {
        let buffer = std::sync::Arc::new(Buffer::new());
        let b = buffer.clone();
        let producer = tokio::spawn(async move {
            for v in 0..3 {
                tokio::task::yield_now().await;
                b.put(group(v, 0));
            }
        });
        let got = buffer.take(3, 0, 0).await;
        assert_eq!(got.groups.len(), 3);
        producer.await.unwrap();
        buffer.close();
        assert!(buffer.take(1, 0, 0).await.groups.is_empty());
    }
}
