use std::collections::VecDeque;
use std::sync::Mutex;

use archon_train::loss::is_offpolicy;
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use crate::flaws::{RlFlaw, active};
use crate::trajectory::Trajectory;

#[derive(Clone, Debug)]
pub struct Group {
    pub index: u64,
    pub trajectories: Vec<Trajectory>,
}

impl Group {
    pub fn head_version(&self) -> Option<u64> {
        self.trajectories.iter().filter_map(Trajectory::head_version).min()
    }

    pub fn is_stale(&self, version: u64, max_offpolicyness: u64) -> bool {
        if active(RlFlaw::NoStaleFilter) {
            return false;
        }
        self.head_version().is_some_and(|h| is_offpolicy(version as i64 - h as i64, max_offpolicyness as i64))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferStats {
    pub produced: u64,
    pub consumed: u64,
    pub discarded: u64,
}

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

    pub fn try_take(&self, n: usize, version: u64, max_offpolicyness: u64) -> Taken {
        let mut out = Taken::default();
        self.pop_into(&mut out, n, version, max_offpolicyness);
        out
    }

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
