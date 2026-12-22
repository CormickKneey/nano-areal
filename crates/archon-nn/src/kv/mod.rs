//! KV stores: where a model's keys and values live between steps.
//!
//! * [`DenseStore`] — one growing `(1, Hkv, len, D)` tensor pair per sequence
//!   and layer. Simple and exact; the conformance baseline.
//! * [`PagedStore`] — per-layer block pools addressed through block tables
//!   ([`archon_core::Backend::paged_attention`]); the engine's store.
//!
//! Both implement [`archon_core::KvStore`], so model code, the engine and the
//! conformance suites treat them interchangeably.

mod dense;
mod paged;

pub use dense::DenseStore;
pub use paged::{BlockAllocator, BlockHash, PagedConfig, PagedStore, PrefixHit};

use std::collections::HashSet;

use archon_core::{Error, Result, SeqId};

/// Bookkeeping shared by the stores' open step.
#[derive(Debug)]
struct Step {
    batch: Vec<(SeqId, usize)>,
    lens: Vec<usize>,
    attended: Vec<bool>,
}

impl Step {
    fn new(batch: &[(SeqId, usize)], layers: usize, known: impl Fn(SeqId) -> bool) -> Result<Self> {
        if batch.is_empty() {
            return Err(Error::invalid("kv step without sequences"));
        }
        let mut seen = HashSet::new();
        for &(seq, n) in batch {
            if n == 0 || !known(seq) || !seen.insert(seq) {
                return Err(Error::invalid(format!("kv step entry {seq:?} x {n}: unknown, repeated or empty")));
            }
        }
        Ok(Self { batch: batch.to_vec(), lens: batch.iter().map(|b| b.1).collect(), attended: vec![false; layers] })
    }

    fn mark(&mut self, layer: usize) -> Result<()> {
        match self.attended.get_mut(layer) {
            Some(done) if !*done => {
                *done = true;
                Ok(())
            }
            Some(_) => Err(Error::invalid(format!("kv layer {layer} attended twice in one step"))),
            None => Err(Error::invalid(format!("kv layer {layer} out of range ({})", self.attended.len()))),
        }
    }

    fn complete(&self) -> Result<()> {
        match self.attended.iter().position(|&a| !a) {
            Some(layer) => Err(Error::invalid(format!("commit before kv layer {layer} was attended"))),
            None => Ok(()),
        }
    }
}

fn no_step() -> Error {
    Error::invalid("kv store has no open step")
}

fn open_step() -> Error {
    Error::invalid("kv store has an open step")
}

fn unknown(seq: SeqId) -> Error {
    Error::invalid(format!("unknown kv sequence {seq:?}"))
}
