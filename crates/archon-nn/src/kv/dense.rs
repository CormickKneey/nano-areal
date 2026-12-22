use std::collections::HashMap;

use archon_core::attention::check_attend;
use archon_core::tensor::sdpa;
use archon_core::{AttentionStore, AttnMask, Backend, Error, KvStore, Result, SeqId, Tensor};

use super::{Step, no_step, open_step, unknown};

/// Contiguous per-sequence KV: each layer holds `(1, Hkv, len, D)` keys and
/// values grown by concatenation; attention is one causal
/// [`Backend::sdpa`] per sequence. Steps are staged and swapped in on
/// commit.
pub struct DenseStore<B: Backend> {
    layers: usize,
    next: u32,
    seqs: HashMap<SeqId, Seq<B>>,
    step: Option<DenseStep<B>>,
}

type Kv<B> = (Tensor<B>, Tensor<B>);

struct Seq<B: Backend> {
    len: usize,
    kv: Vec<Option<Kv<B>>>,
}

struct DenseStep<B: Backend> {
    step: Step,
    /// `[sequence][layer]` keys/values including this step's rows.
    staged: Vec<Vec<Option<Kv<B>>>>,
}

impl<B: Backend> DenseStore<B> {
    pub fn new(num_layers: usize) -> Self {
        Self { layers: num_layers, next: 0, seqs: HashMap::new(), step: None }
    }

    fn seq(&self, seq: SeqId) -> Result<&Seq<B>> {
        self.seqs.get(&seq).ok_or_else(|| unknown(seq))
    }
}

/// `(n, H, D)` rows -> `(1, H, n, D)`.
fn heads_first<B: Backend>(t: &Tensor<B>, start: usize, n: usize, heads: usize, d: usize) -> Result<Tensor<B>> {
    t.slice(0, start, start + n)?.permute(&[1, 0, 2])?.reshape(&[1, heads, n, d])
}

impl<B: Backend> AttentionStore<B> for DenseStore<B> {
    fn query_lens(&self) -> &[usize] {
        self.step.as_ref().map_or(&[], |s| &s.step.lens)
    }

    fn attend(&mut self, layer: usize, q: &Tensor<B>, k: &Tensor<B>, v: &Tensor<B>, scale: f32) -> Result<Tensor<B>> {
        let step = self.step.as_mut().ok_or_else(no_step)?;
        let (_, hq, hkv, d) = check_attend(q, k, v, &step.step.lens)?;
        step.step.mark(layer)?;
        let mut outs = Vec::with_capacity(step.step.batch.len());
        let mut start = 0;
        for (i, &(seq, n)) in step.step.batch.iter().enumerate() {
            let (kc, vc) = (heads_first(k, start, n, hkv, d)?, heads_first(v, start, n, hkv, d)?);
            let (kf, vf) = match &self.seqs[&seq].kv[layer] {
                None => (kc, vc),
                Some((ck, cv)) => (Tensor::concat(&[ck, &kc], 2)?, Tensor::concat(&[cv, &vc], 2)?),
            };
            let o = sdpa(&heads_first(q, start, n, hq, d)?, &kf, &vf, scale, AttnMask::Causal)?;
            outs.push(o.reshape(&[hq, n, d])?.permute(&[1, 0, 2])?);
            step.staged[i][layer] = Some((kf, vf));
            start += n;
        }
        Tensor::concat(&outs.iter().collect::<Vec<_>>(), 0)
    }
}

impl<B: Backend> KvStore<B> for DenseStore<B> {
    fn num_layers(&self) -> usize {
        self.layers
    }

    fn add_seq(&mut self) -> SeqId {
        let id = SeqId(self.next);
        self.next += 1;
        self.seqs.insert(id, Seq { len: 0, kv: vec![None; self.layers] });
        id
    }

    fn remove_seq(&mut self, seq: SeqId) -> Result<()> {
        if self.step.is_some() {
            return Err(open_step());
        }
        self.seqs.remove(&seq).map(|_| ()).ok_or_else(|| unknown(seq))
    }

    fn seq_len(&self, seq: SeqId) -> Result<usize> {
        Ok(self.seq(seq)?.len)
    }

    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()> {
        if self.step.is_some() {
            return Err(open_step());
        }
        let s = self.seqs.get_mut(&seq).ok_or_else(|| unknown(seq))?;
        if len > s.len {
            return Err(Error::invalid(format!("truncate {seq:?} to {len} > {}", s.len)));
        }
        for slot in s.kv.iter_mut() {
            if let Some((k, v)) = slot.take() {
                *slot = (len > 0).then(|| Ok::<_, Error>((k.slice(2, 0, len)?, v.slice(2, 0, len)?))).transpose()?;
            }
        }
        s.len = len;
        Ok(())
    }

    fn begin(&mut self, batch: &[(SeqId, usize)]) -> Result<()> {
        if self.step.is_some() {
            return Err(open_step());
        }
        let step = Step::new(batch, self.layers, |s| self.seqs.contains_key(&s))?;
        self.step = Some(DenseStep { staged: vec![vec![None; self.layers]; batch.len()], step });
        Ok(())
    }

    fn commit(&mut self) -> Result<()> {
        let step = self.step.as_ref().ok_or_else(no_step)?;
        step.step.complete()?;
        let step = self.step.take().expect("checked");
        for (&(seq, n), staged) in step.step.batch.iter().zip(step.staged) {
            let s = self.seqs.get_mut(&seq).expect("validated at begin");
            s.kv = staged;
            s.len += n;
        }
        Ok(())
    }

    fn abort(&mut self) {
        self.step = None;
    }
}
