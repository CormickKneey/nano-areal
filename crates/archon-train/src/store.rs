//! [`PackedCausal`]: the training [`AttentionStore`] — whole sequences
//! packed into one batch, causal attention within each, no KV cache.

use archon_core::attention::check_attend;
use archon_core::tensor::sdpa;
use archon_core::{AttentionStore, AttnMask, Backend, Result, Tensor};

/// Each sequence attends causally to itself only. Equivalent to a fresh
/// prefill of every sequence, so the logits equal the serving engine's
/// (the paged store is checked against the dense one by the conformance
/// suite).
#[derive(Clone, Debug)]
pub struct PackedCausal {
    lens: Vec<usize>,
}

impl PackedCausal {
    pub fn new(lens: Vec<usize>) -> Self {
        Self { lens }
    }
}

/// `(n, H, D)` rows -> `(1, H, n, D)`.
fn heads_first<B: Backend>(t: &Tensor<B>, start: usize, n: usize, heads: usize, d: usize) -> Result<Tensor<B>> {
    t.slice(0, start, start + n)?.permute(&[1, 0, 2])?.reshape(&[1, heads, n, d])
}

impl<B: Backend> AttentionStore<B> for PackedCausal {
    fn query_lens(&self) -> &[usize] {
        &self.lens
    }

    fn attend(&mut self, _layer: usize, q: &Tensor<B>, k: &Tensor<B>, v: &Tensor<B>, scale: f32) -> Result<Tensor<B>> {
        let (_, hq, hkv, d) = check_attend(q, k, v, &self.lens)?;
        let mut outs = Vec::with_capacity(self.lens.len());
        let mut start = 0;
        for &n in &self.lens {
            let o = sdpa(
                &heads_first(q, start, n, hq, d)?,
                &heads_first(k, start, n, hkv, d)?,
                &heads_first(v, start, n, hkv, d)?,
                scale,
                AttnMask::Causal,
            )?;
            outs.push(o.reshape(&[hq, n, d])?.permute(&[1, 0, 2])?);
            start += n;
        }
        if outs.len() == 1 {
            return Ok(outs.pop().expect("one"));
        }
        Tensor::concat(&outs.iter().collect::<Vec<_>>(), 0)
    }
}
