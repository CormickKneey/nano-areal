use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use archon_core::{Backend, MediaEmbedding};

use crate::hash::MediaHash;

/// Encoder outputs by media content hash, least recently used evicted
/// first within a byte budget. Requests hold their own `Arc`s while their
/// placeholder tokens are being prefilled, so eviction never pulls an
/// embedding from under a running request.
pub(crate) struct EncodeCache<B: Backend> {
    budget: usize,
    used: usize,
    clock: u64,
    entries: HashMap<MediaHash, Entry<B>>,
    lru: BTreeMap<u64, MediaHash>,
}

struct Entry<B: Backend> {
    emb: Arc<MediaEmbedding<B>>,
    bytes: usize,
    stamp: u64,
}

pub(crate) fn embedding_bytes<B: Backend>(e: &MediaEmbedding<B>) -> usize {
    std::iter::once(&e.embeds).chain(&e.extra).map(|t| t.shape().iter().product::<usize>() * t.dtype().size()).sum()
}

impl<B: Backend> EncodeCache<B> {
    pub(crate) fn new(budget: usize) -> Self {
        Self { budget, used: 0, clock: 0, entries: HashMap::new(), lru: BTreeMap::new() }
    }

    pub(crate) fn get(&mut self, h: &MediaHash) -> Option<Arc<MediaEmbedding<B>>> {
        let e = self.entries.get_mut(h)?;
        self.lru.remove(&e.stamp);
        self.clock += 1;
        e.stamp = self.clock;
        self.lru.insert(e.stamp, *h);
        Some(e.emb.clone())
    }

    pub(crate) fn insert(&mut self, h: MediaHash, emb: Arc<MediaEmbedding<B>>) {
        let bytes = embedding_bytes(&emb);
        if bytes > self.budget || self.entries.contains_key(&h) {
            return;
        }
        while self.used + bytes > self.budget {
            let (_, old) = self.lru.pop_first().expect("used > 0 means entries");
            self.used -= self.entries.remove(&old).expect("lru tracks entries").bytes;
        }
        self.clock += 1;
        self.lru.insert(self.clock, h);
        self.entries.insert(h, Entry { emb, bytes, stamp: self.clock });
        self.used += bytes;
    }

    pub(crate) fn bytes(&self) -> usize {
        self.used
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.used = 0;
    }
}
