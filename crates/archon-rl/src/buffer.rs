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
