//! The training-facing side of the model contract.
//!
//! * [`Adapter`] — a low-rank (or any additive) update of a model's linear
//!   layers. A model lists its adaptable linears as [`AdapterSite`]s
//!   ([`Model::adapter_sites`](crate::Model::adapter_sites)); an adapter
//!   built for those sites is passed to every forward (serving and
//!   training alike), so a policy is "base weights + adapter" everywhere and
//!   swapping adapters never touches the base weights.
//! * [`Layered`] — the same decoder forward split at layer boundaries, so a
//!   trainer can checkpoint activations (keep only layer inputs, recompute a
//!   layer under autograd during backward). Composing
//!   `embed → layer 0..L → head` is, op for op, what
//!   [`Model::forward_with`](crate::Model::forward_with) computes.

use crate::attention::AttentionStore;
use crate::backend::Backend;
use crate::model::SeqChunk;
use crate::tensor::Tensor;
use crate::{Error, Result};

/// One adaptable linear layer `y = x W^T (+ b)` with `W (d_out, d_in)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterSite {
    /// HF / PEFT module path, e.g.
    /// `model.language_model.layers.3.self_attn.q_proj`.
    pub name: String,
    pub d_in: usize,
    pub d_out: usize,
}

impl AdapterSite {
    /// The module's last path component (`q_proj`), which PEFT's
    /// `target_modules` matches.
    pub fn module(&self) -> &str {
        self.name.rsplit('.').next().unwrap_or(&self.name)
    }

    /// Decoder layer index parsed from `...layers.{i}...`, if any.
    pub fn layer(&self) -> Option<usize> {
        let mut parts = self.name.split('.');
        while let Some(p) = parts.next() {
            if p == "layers" {
                return parts.next().and_then(|i| i.parse().ok());
            }
        }
        None
    }
}

/// An additive update of a model's linear layers.
///
/// Site indices are positions in the model's
/// [`adapter_sites`](crate::Model::adapter_sites) list. The adapted layer
/// computes `base(x) + delta(x)`, each rounded to the activation dtype.
pub trait Adapter<B: Backend>: Send + Sync {
    /// Number of sites the adapter was built for (must equal the model's).
    fn num_sites(&self) -> usize;

    /// requires: `x (.., d_in)` of site `site`. ensures: `(.., d_out)` in
    /// `x`'s dtype, or `None` when the site is not adapted.
    fn delta(&self, site: usize, x: &Tensor<B>) -> Result<Option<Tensor<B>>>;
}

/// `inner` on some rows of a packed batch only: the delta of a row whose
/// flag is false is zeroed. `d · 1 = d` and `y + 0 = y`, so every row gets
/// exactly what a batch of its own kind computes, and one forward serves
/// requests with and without the adapter.
///
/// requires: every activation the adapter sees is packed as
/// `(rows, .., d_in)` in the batch's row order (all archon models do so).
pub struct RowMasked<'a, B: Backend> {
    inner: &'a dyn Adapter<B>,
    rows: Vec<f32>,
    /// The mask in the activation dtype and rank, built on first use.
    mask: std::sync::Mutex<Option<Tensor<B>>>,
}

impl<'a, B: Backend> RowMasked<'a, B> {
    pub fn new(inner: &'a dyn Adapter<B>, adapted: &[bool]) -> Self {
        let rows = adapted.iter().map(|&a| if a { 1.0 } else { 0.0 }).collect();
        Self { inner, rows, mask: std::sync::Mutex::new(None) }
    }

    fn mask_for(&self, d: &Tensor<B>) -> Result<Tensor<B>> {
        let mut shape = vec![1; d.rank()];
        match shape.first_mut() {
            Some(n) if d.shape()[0] == self.rows.len() => *n = self.rows.len(),
            _ => return Err(Error::shape(format!("delta {:?} for {} masked rows", d.shape(), self.rows.len()))),
        }
        let mut cached = self.mask.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(m) = cached.as_ref().filter(|m| m.dtype() == d.dtype() && m.shape() == shape) {
            return Ok(m.clone());
        }
        let m = Tensor::from_f32(&self.rows, &shape)?.cast(d.dtype())?;
        *cached = Some(m.clone());
        Ok(m)
    }
}

impl<B: Backend> Adapter<B> for RowMasked<'_, B> {
    fn num_sites(&self) -> usize {
        self.inner.num_sites()
    }

    fn delta(&self, site: usize, x: &Tensor<B>) -> Result<Option<Tensor<B>>> {
        let Some(d) = self.inner.delta(site, x)? else { return Ok(None) };
        d.mul(&self.mask_for(&d)?).map(Some)
    }
}

/// Check that `adapter` was built for a model with `sites` sites.
pub fn check_adapter<B: Backend>(adapter: Option<&dyn Adapter<B>>, sites: usize) -> Result<()> {
    match adapter {
        Some(a) if a.num_sites() != sites => {
            Err(Error::invalid(format!("adapter built for {} sites, model has {sites}", a.num_sites())))
        }
        _ => Ok(()),
    }
}

/// Output of [`Layered::embed`] for a packed batch.
#[derive(Clone, Debug)]
pub struct Embedded<B: Backend> {
    /// Residual-stream state entering layer 0 (model-defined arity).
    pub carry: Vec<Tensor<B>>,
    /// Per-step constants every layer reads (rotary tables, injected media
    /// features, ...). Model-defined; no gradient flows into them.
    pub consts: Vec<Tensor<B>>,
}

/// A decoder split at layer boundaries.
///
/// Contract: for any packed batch, `embed`, then `layer(i, ..)` for
/// `i = 0..num_layers()` threading the carry, then `head` over a set of
/// rows produces the same values as `Model::forward_with` on the same
/// chunks (with `LogitsRows::All`), store and adapter — the trainer's
/// logprobs are the server's logprobs.
pub trait Layered<B: Backend> {
    fn num_layers(&self) -> usize;

    /// Token / media embeddings and per-step constants of `chunks` (their
    /// `logits` field is ignored). requires: `chunks` lengths equal the
    /// store's `query_lens` when the layers run.
    fn embed(&self, chunks: &[SeqChunk<'_, B>]) -> Result<Embedded<B>>;

    /// Decoder layer `i`: carry in -> carry out.
    fn layer(
        &self,
        i: usize,
        carry: &[Tensor<B>],
        consts: &[Tensor<B>],
        attn: &mut dyn AttentionStore<B>,
        adapter: Option<&dyn Adapter<B>>,
    ) -> Result<Vec<Tensor<B>>>;

    /// Final norm + LM head over packed `rows` of the last layer's carry:
    /// `(rows.len(), vocab)` f32 logits. requires: distinct rows.
    fn head(&self, carry: &[Tensor<B>], rows: &[usize]) -> Result<Tensor<B>>;
}
