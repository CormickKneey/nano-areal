//! [`Trainer`]: policy-gradient steps on the serving model.
//!
//! The trainer and the engine share one `Model<Grad<B>>` (one copy of the
//! quantized base weights); the policy is that model plus a [`Lora`]
//! adapter. A step:
//!
//! 1. Advantages and the token normalizer for the whole batch, then
//!    micro-batches of whole sequences packed up to `micro_batch_tokens`.
//! 2. Per micro-batch: media encoded once per content hash; a forward with
//!    no tape through [`Layered`] keeping only each layer's input carry
//!    (activation checkpointing); the LM head in `head_rows` chunks with
//!    logprobs computed on the host exactly as the engine's sampler does
//!    ([`log_softmax_at`]), so on a batch-invariant backend the trainer's
//!    logprobs are the behavior logprobs bit for bit.
//! 3. [`sequence_terms`] gives `dL/dlogprob` per token; the head is
//!    differentiated chunk by chunk, then each layer is recomputed under a
//!    [`Tape`] from its saved input, newest first, accumulating LoRA
//!    gradients.
//! 4. AdamW over the accumulated gradients; the policy version increments.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use archon_core::{
    Adapter, Backend, DType, Error, Layered, LogitsRows, MediaEmbedding, MediaMeta, Model, Result, SeqChunk,
    SequenceLayout, Tensor,
};
use archon_engine::sampling::log_softmax_at;
use archon_engine::{MediaHash, MediaItem};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::grad::{GTensor, Grad, ParamId, Tape, lower};
use crate::lora::Lora;
use crate::loss::{AdvantageStats, LossConfig, LossStats, Norm, batch_advantages, sequence_terms};
use crate::optim::{AdamW, AdamWConfig, OptimStats};
use crate::store::PackedCausal;

type G<B> = Grad<B>;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    pub loss: LossConfig,
    pub optim: AdamWConfig,
    /// Temperature of the behavior policy: logprobs are
    /// `log_softmax(logits / temperature)`, as the engine reports them.
    pub temperature: f32,
    /// Token budget of a packed micro-batch (a longer sequence runs alone).
    pub micro_batch_tokens: usize,
    /// LM-head rows per chunk (bounds the `(rows, vocab)` f32 logits).
    pub head_rows: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            loss: LossConfig::default(),
            optim: AdamWConfig::default(),
            temperature: 1.0,
            micro_batch_tokens: 4096,
            head_rows: 512,
        }
    }
}

impl TrainConfig {
    fn validate(&self) -> Result<()> {
        if !(self.temperature.is_finite() && self.temperature > 0.0) {
            return Err(Error::config(format!("temperature {} must be positive", self.temperature)));
        }
        if self.micro_batch_tokens == 0 || self.head_rows == 0 {
            return Err(Error::config("micro_batch_tokens and head_rows must be positive"));
        }
        Ok(())
    }
}

/// One scored trajectory.
#[derive(Clone, Debug)]
pub struct Sample {
    /// Prompt followed by the completion.
    pub tokens: Vec<u32>,
    /// Media of the prompt, in placeholder order.
    pub media: Vec<MediaItem>,
    pub prompt_len: usize,
    /// Loss weight per completion token (`tokens.len() - prompt_len`):
    /// 1 for tokens the policy sampled, 0 for tokens it did not (tool output).
    pub mask: Vec<f32>,
    /// The engine's logprob per completion token (`None`: on-policy).
    pub behavior: Option<Vec<f32>>,
    pub reward: f64,
    /// Advantage group id (all or none of a batch's samples set it).
    pub group: Option<String>,
    /// A precomputed advantage (e.g. a discounted per-turn return); all or
    /// none of a batch's samples set it, and it overrides `reward`/`group`.
    pub advantage: Option<f64>,
}

impl Sample {
    pub fn completion_len(&self) -> usize {
        self.tokens.len().saturating_sub(self.prompt_len)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StepTiming {
    pub encode_s: f64,
    pub forward_s: f64,
    pub head_s: f64,
    pub backward_s: f64,
    pub optim_s: f64,
    pub total_s: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepReport {
    /// Policy version after the update.
    pub version: u64,
    pub loss: LossStats,
    pub optim: OptimStats,
    pub sequences: usize,
    pub tokens: usize,
    /// Completion tokens with a nonzero mask.
    pub scored: usize,
    pub micro_batches: usize,
    /// Mean / max `|trainer - behavior|` logprob over scored tokens
    /// (`None`: no behavior logprobs).
    pub behavior_mae: Option<f64>,
    pub behavior_max: Option<f64>,
    pub timing: StepTiming,
}

#[derive(Serialize, Deserialize)]
struct TrainerState {
    version: u64,
    optimizer_steps: u64,
    config: TrainConfig,
}

/// A validated sample: its layout and LM-head rows.
struct Seq<'a> {
    idx: usize,
    s: &'a Sample,
    layout: &'a SequenceLayout,
}

impl Seq<'_> {
    fn len(&self) -> usize {
        self.s.tokens.len()
    }

    /// Packed rows (at `offset`) whose logits score completion tokens, and
    /// those tokens.
    fn rows(&self, offset: usize) -> impl Iterator<Item = (usize, u32)> + '_ {
        (self.s.prompt_len..self.len()).map(move |p| (offset + p - 1, self.s.tokens[p]))
    }
}

/// Media embeddings of a step by content hash.
type MediaCache<B> = HashMap<MediaHash, MediaEmbedding<G<B>>>;

/// Policy-gradient training of a LoRA adapter on a shared model (see the
/// module docs).
pub struct Trainer<B: Backend> {
    model: Arc<dyn Model<G<B>>>,
    lora: Lora<G<B>>,
    optim: AdamW<B>,
    cfg: TrainConfig,
    version: u64,
}

impl<B: Backend> Trainer<B> {
    /// requires: `model` is [`Layered`] and `lora` was built for its
    /// adapter sites. The factors become f32 parameters.
    pub fn new(model: Arc<dyn Model<G<B>>>, lora: Lora<B>, cfg: TrainConfig) -> Result<Self> {
        cfg.validate()?;
        if model.layered().is_none() {
            return Err(Error::unsupported(format!("{} cannot be trained (not layered)", model.spec().model_type)));
        }
        if lora.sites() != model.adapter_sites() {
            return Err(Error::invalid("LoRA sites differ from the model's adapter sites"));
        }
        let lora = lora.map(|t| {
            let t = if t.dtype() == DType::F32 { t.clone() } else { t.cast(DType::F32)? };
            Ok(Tensor::from_inner(GTensor::param(t.into_inner())))
        })?;
        let optim = AdamW::new(cfg.optim.clone(), lora.tensors().count());
        Ok(Self { model, lora, optim, cfg, version: 0 })
    }

    pub fn model(&self) -> &Arc<dyn Model<G<B>>> {
        &self.model
    }

    pub fn config(&self) -> &TrainConfig {
        &self.cfg
    }

    /// Policy version: 0 for the initial adapter, +1 per step.
    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.cfg.optim.lr = lr;
        self.optim.set_lr(lr);
    }

    /// The current f32 factors.
    pub fn lora(&self) -> Result<Lora<B>> {
        self.lora.map(|t| Ok(lower(t)))
    }

    /// The current policy as constants in the model's dtype — what the
    /// engine serves (bit-identical to the trainer's forward, which casts
    /// the f32 factors to the activation dtype in every delta).
    pub fn snapshot(&self) -> Result<Arc<Lora<G<B>>>> {
        let dt = self.model.spec().dtype;
        let snap = self.lora.map(|t| {
            let t = if t.dtype() == dt { lower(t) } else { lower(t).cast(dt)? };
            Ok(Tensor::from_inner(GTensor::constant(t.into_inner())))
        })?;
        Ok(Arc::new(snap))
    }

    /// Write the adapter (PEFT layout) and `trainer_state.json` into `dir`.
    /// Optimizer moments are not saved: a resumed run restarts them.
    pub fn save(&self, dir: &Path) -> Result<()> {
        self.lora()?.save_peft(dir)?;
        let state =
            TrainerState { version: self.version, optimizer_steps: self.optim.steps(), config: self.cfg.clone() };
        std::fs::write(dir.join("trainer_state.json"), serde_json::to_vec_pretty(&state)?)?;
        Ok(())
    }

    /// Restore the policy version saved by [`save`](Self::save) (the
    /// adapter itself is loaded with [`Lora::load_peft`]).
    pub fn saved_version(dir: &Path) -> Result<u64> {
        let state: TrainerState = serde_json::from_slice(&std::fs::read(dir.join("trainer_state.json"))?)?;
        Ok(state.version)
    }

    pub fn set_version(&mut self, version: u64) {
        self.version = version;
    }

    fn layered(&self) -> &dyn Layered<G<B>> {
        self.model.layered().expect("checked in new")
    }

    /// Validate `samples` and lay them out: the prompt by the model, the
    /// completion as text from the prompt's `next_position`, exactly as the
    /// engine placed the tokens it sampled (some layouts, e.g. Qwen2.5-Omni
    /// after an interleaved video+audio, continue the prompt's own trailing
    /// text below `next_position`).
    fn prepare(&self, samples: &[Sample]) -> Result<Vec<SequenceLayout>> {
        samples
            .iter()
            .enumerate()
            .map(|(idx, s)| {
                let n = s.tokens.len();
                if s.prompt_len == 0 || s.prompt_len >= n {
                    return Err(Error::invalid(format!("sample {idx}: prompt {} of {n} tokens", s.prompt_len)));
                }
                let c = n - s.prompt_len;
                if s.mask.len() != c || s.behavior.as_ref().is_some_and(|b| b.len() != c) {
                    return Err(Error::invalid(format!(
                        "sample {idx}: {c} completion tokens, mask {}, behavior {:?}",
                        s.mask.len(),
                        s.behavior.as_ref().map(Vec::len)
                    )));
                }
                let metas: Vec<MediaMeta> = s.media.iter().map(|m| m.input.meta).collect();
                let mut layout = self.model.layout(&s.tokens[..s.prompt_len], &metas)?;
                layout.push_text(c);
                Ok(layout)
            })
            .collect()
    }

    /// Consecutive sequences packed up to the token budget.
    fn micro_batches(&self, seqs: &[Seq<'_>]) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let (mut start, mut tokens) = (0, 0);
        for (i, s) in seqs.iter().enumerate() {
            if i > start && tokens + s.len() > self.cfg.micro_batch_tokens {
                out.push(start..i);
                (start, tokens) = (i, 0);
            }
            tokens += s.len();
        }
        if start < seqs.len() {
            out.push(start..seqs.len());
        }
        out
    }

    fn encode(&self, cache: &mut MediaCache<B>, seqs: &[Seq<'_>]) -> Result<()> {
        let mut todo: Vec<&MediaItem> = Vec::new();
        for m in seqs.iter().flat_map(|s| &s.s.media) {
            if !cache.contains_key(&m.hash) && !todo.iter().any(|t| t.hash == m.hash) {
                todo.push(m);
            }
        }
        if todo.is_empty() {
            return Ok(());
        }
        let embeds = self.model.encode_media(&todo.iter().map(|m| &*m.input).collect::<Vec<_>>())?;
        // Evaluate here: lazy backends would otherwise run the encoder inside
        // the first forward (and bill it there).
        let all: Vec<&B::Tensor> =
            embeds.iter().flat_map(|e| [&e.embeds].into_iter().chain(&e.extra)).map(|t| t.inner().value()).collect();
        B::eval(&all)?;
        for (m, e) in todo.iter().zip(embeds) {
            cache.insert(m.hash, e);
        }
        Ok(())
    }

    /// Layers `0..L` without a tape. Returns every layer's input carry
    /// (`keep`) or only the last one, and the per-step constants.
    #[allow(clippy::type_complexity)]
    fn forward_layers(
        &self,
        chunks: &[SeqChunk<'_, G<B>>],
        adapter: Option<&dyn Adapter<G<B>>>,
        keep: bool,
    ) -> Result<(Vec<Vec<Tensor<G<B>>>>, Vec<Tensor<G<B>>>)> {
        let layered = self.layered();
        let lens: Vec<usize> = chunks.iter().map(|c| c.tokens.len()).collect();
        let emb = layered.embed(chunks)?;
        let mut carries = vec![emb.carry];
        let mut store = PackedCausal::new(lens);
        for i in 0..layered.num_layers() {
            let next = layered.layer(i, carries.last().expect("nonempty"), &emb.consts, &mut store, adapter)?;
            if keep {
                // Saved carries must not keep their layer's graph alive.
                eval_all(&next)?;
            } else {
                carries.clear();
            }
            carries.push(next);
        }
        Ok((carries, emb.consts))
    }

    /// `log_softmax(logits / t)[target]` of packed `rows` of the last
    /// carry, as the engine computes it.
    fn score(&self, last: &[Tensor<G<B>>], rows: &[(usize, u32)]) -> Result<Vec<f32>> {
        let t = self.cfg.temperature;
        let mut out = Vec::with_capacity(rows.len());
        for chunk in rows.chunks(self.cfg.head_rows) {
            let ids: Vec<usize> = chunk.iter().map(|r| r.0).collect();
            let logits = self.layered().head(last, &ids)?.to_vec_f32()?;
            let v = logits.len() / chunk.len();
            let lp: Vec<f32> = logits
                .par_chunks(v)
                .zip(chunk.par_iter())
                .map(|(row, &(_, tok))| log_softmax_at(row, t, tok as usize))
                .collect();
            out.extend(lp);
        }
        Ok(out)
    }

    /// Gradient of `sum_r w_r * logprob_r` w.r.t. the last carry.
    fn head_backward(&self, last: &[Tensor<G<B>>], rows: &[(usize, u32)], w: &[f64]) -> Result<Vec<Tensor<B>>> {
        let inv_t = 1.0 / f64::from(self.cfg.temperature);
        let mut acc: Vec<Option<Tensor<B>>> = vec![None; last.len()];
        let live: Vec<(usize, u32, f64)> =
            rows.iter().zip(w).filter(|&(_, &w)| w != 0.0).map(|(&(r, tok), &w)| (r, tok, w)).collect();
        for chunk in live.chunks(self.cfg.head_rows) {
            let n = chunk.len();
            let tape = Tape::<B>::start()?;
            let inputs: Vec<GTensor<B>> =
                last.iter().map(|t| tape.input(t.inner().value().clone())).collect::<Result<_>>()?;
            let carry: Vec<Tensor<G<B>>> = inputs.iter().map(|g| Tensor::from_inner(g.clone())).collect();
            let ids: Vec<usize> = chunk.iter().map(|c| c.0).collect();
            let z = self.layered().head(&carry, &ids)?;
            let v = z.dim(1)?;
            // d logprob / d z = (onehot - softmax(z / t)) / t, seeded as a
            // dense term on z and a sparse one on the target logits.
            let wt: Vec<f32> = chunk.iter().map(|c| (c.2 * inv_t) as f32).collect();
            let wt = Tensor::<B>::from_f32(&wt, &[n, 1])?;
            let p = lower(&z).mul_scalar(inv_t)?.softmax(-1)?;
            let dense = p.mul(&wt)?.neg()?;
            let flat: Vec<i32> = chunk.iter().enumerate().map(|(i, c)| (i * v + c.1 as usize) as i32).collect();
            let picked = z.reshape(&[n * v, 1])?.gather(&Tensor::from_i32(&flat, &[n])?)?;
            let grads = tape.backward(&[(z.inner(), dense.into_inner()), (picked.inner(), wt.into_inner())])?;
            for (a, inp) in acc.iter_mut().zip(&inputs) {
                if let Some(g) = grads.get(inp) {
                    let g = Tensor::<B>::from_inner(g.clone());
                    *a = Some(match a.take() {
                        Some(prev) => prev.add(&g)?,
                        None => g,
                    });
                }
            }
            eval_all(&acc.iter().flatten().cloned().collect::<Vec<_>>())?;
        }
        acc.into_iter().zip(last).map(|(g, x)| g.map_or_else(|| Tensor::zeros(&x.shape(), x.dtype()), Ok)).collect()
    }

    /// Recompute layers newest first under a tape from their saved inputs,
    /// seeded with `g` (gradient of the last carry); LoRA gradients are
    /// added to `grads`.
    fn layers_backward(
        &self,
        mut carries: Vec<Vec<Tensor<G<B>>>>,
        consts: &[Tensor<G<B>>],
        lens: &[usize],
        mut g: Vec<Tensor<B>>,
        grads: &mut HashMap<ParamId, Tensor<B>>,
    ) -> Result<()> {
        let layered = self.layered();
        let adapter: &dyn Adapter<G<B>> = &self.lora;
        for i in (0..layered.num_layers()).rev() {
            carries.truncate(i + 1);
            let input = carries.pop().expect("one carry per layer");
            let tape = Tape::<B>::start()?;
            let tracked: Vec<GTensor<B>> = if i == 0 {
                Vec::new()
            } else {
                input.iter().map(|t| tape.input(t.inner().value().clone())).collect::<Result<_>>()?
            };
            let carry: Vec<Tensor<G<B>>> =
                if i == 0 { input.clone() } else { tracked.iter().map(|t| Tensor::from_inner(t.clone())).collect() };
            let mut store = PackedCausal::new(lens.to_vec());
            let out = layered.layer(i, &carry, consts, &mut store, Some(adapter))?;
            if out.len() != g.len() {
                return Err(Error::invalid(format!("layer {i} returned {} carries, expected {}", out.len(), g.len())));
            }
            let seeds: Vec<(&GTensor<B>, B::Tensor)> =
                out.iter().zip(&g).map(|(o, g)| (o.inner(), g.inner().clone())).collect();
            let back = tape.backward(&seeds)?;
            drop(out);
            if i > 0 {
                g = tracked
                    .iter()
                    .zip(&input)
                    .map(|(t, x)| match back.get(t) {
                        Some(gx) => Ok(Tensor::from_inner(gx.clone())),
                        None => Tensor::zeros(&x.shape(), x.dtype()),
                    })
                    .collect::<Result<_>>()?;
            }
            for (id, gp) in back.into_params() {
                let gp = Tensor::<B>::from_inner(gp);
                let sum = match grads.remove(&id) {
                    Some(prev) => prev.add(&gp)?,
                    None => gp,
                };
                grads.insert(id, sum);
            }
            let mut live: Vec<Tensor<B>> = grads.values().cloned().collect();
            if i > 0 {
                live.extend(g.iter().cloned());
            }
            eval_all(&live)?;
        }
        Ok(())
    }

    /// The current policy's logprobs of each sample's completion tokens
    /// (no update).
    pub fn logprobs(&self, samples: &[Sample]) -> Result<Vec<Vec<f32>>> {
        let layouts = self.prepare(samples)?;
        let seqs = seqs(samples, &layouts, 0);
        let mut cache = MediaCache::<B>::new();
        let mut out = Vec::with_capacity(seqs.len());
        for r in self.micro_batches(&seqs) {
            let mb = &seqs[r];
            self.encode(&mut cache, mb)?;
            let refs = media_refs(&cache, mb);
            let chunks = chunks(mb, &refs);
            let (carries, _) = self.forward_layers(&chunks, Some(&self.lora), false)?;
            let (rows, spans) = packed_rows(mb);
            let lp = self.score(carries.last().expect("last carry"), &rows)?;
            out.extend(spans.into_iter().map(|r| lp[r].to_vec()));
        }
        Ok(out)
    }

    /// Start a step on `samples`: validate them, compute the batch's
    /// advantages and token normalizer, and plan the micro-batches. Run
    /// them with [`accumulate`](Self::accumulate) (other GPU work may run in
    /// between), then [`gradients`](Self::gradients) and
    /// [`apply`](Self::apply).
    pub fn begin(&self, samples: Vec<Sample>) -> Result<Accumulation<B>> {
        if samples.is_empty() {
            return Err(Error::invalid("a training step needs at least one sample"));
        }
        let layouts = self.prepare(&samples)?;
        let cfg = self.cfg.loss.clone();
        let rewards: Vec<f64> = samples.iter().map(|s| s.reward).collect();
        let groups = group_ids(&samples)?;
        let pre = all_or_none(&samples, |s| s.advantage, "an advantage")?;
        let (adv, adv_stats) = batch_advantages(&cfg, &rewards, groups.as_deref(), pre.as_deref())?;
        let masks: Vec<Vec<f64>> = samples.iter().map(|s| s.mask.iter().map(|&m| f64::from(m)).collect()).collect();
        let norm = Norm::of(masks.iter().map(Vec::as_slice));
        let batches = self.micro_batches(&seqs(&samples, &layouts, 0));
        let mut last_use = HashMap::new();
        for (b, r) in batches.iter().enumerate() {
            for m in samples[r.clone()].iter().flat_map(|s| &s.media) {
                last_use.insert(m.hash, b);
            }
        }
        Ok(Accumulation {
            samples,
            layouts,
            batches,
            next: 0,
            version: self.version,
            cfg,
            rewards,
            adv,
            adv_stats,
            masks,
            norm,
            grads: HashMap::new(),
            cache: MediaCache::<B>::new(),
            last_use,
            sums: Sums::default(),
            timing: StepTiming::default(),
        })
    }

    /// Run the next micro-batch of `acc`: forward, loss terms, backward,
    /// gradients added to `acc`. Returns whether micro-batches remain.
    pub fn accumulate(&self, acc: &mut Accumulation<B>) -> Result<bool> {
        if acc.version != self.version {
            return Err(Error::invalid(format!(
                "step began at policy version {}, the trainer is at {}",
                acc.version, self.version
            )));
        }
        let Some(range) = acc.batches.get(acc.next).cloned() else { return Ok(false) };
        let b = acc.next;
        let seqs = seqs(&acc.samples, &acc.layouts, 0);
        let mb = &seqs[range];
        let cfg = &acc.cfg;
        let t = Instant::now();
        self.encode(&mut acc.cache, mb)?;
        acc.timing.encode_s += t.elapsed().as_secs_f64();

        let refs = media_refs(&acc.cache, mb);
        let chunks = chunks(mb, &refs);
        let lens: Vec<usize> = mb.iter().map(Seq::len).collect();
        let (rows, spans) = packed_rows(mb);

        let t = Instant::now();
        let (carries, consts) = self.forward_layers(&chunks, Some(&self.lora), true)?;
        acc.timing.forward_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let lp = self.score(carries.last().expect("last carry"), &rows)?;
        let reference = if cfg.kl_coef != 0.0 {
            let (base, _) = self.forward_layers(&chunks, None, false)?;
            Some(self.score(base.last().expect("last carry"), &rows)?)
        } else {
            None
        };
        acc.timing.head_s += t.elapsed().as_secs_f64();

        let sums = &mut acc.sums;
        let mut w = Vec::with_capacity(rows.len());
        for (s, span) in mb.iter().zip(&spans) {
            let lp_s: Vec<f64> = lp[span.clone()].iter().map(|&x| f64::from(x)).collect();
            let old: Vec<f64> = match &s.s.behavior {
                Some(b) => b.iter().map(|&x| f64::from(x)).collect(),
                None => lp_s.clone(),
            };
            let reference: Vec<f64> = match &reference {
                Some(r) => r[span.clone()].iter().map(|&x| f64::from(x)).collect(),
                None => lp_s.clone(),
            };
            let terms = sequence_terms(cfg, &lp_s, &old, &reference, &acc.masks[s.idx], acc.adv[s.idx], acc.norm)?;
            sums.loss += terms.loss;
            sums.kl += terms.kl_sum;
            sums.ratio += terms.ratio_sum;
            w.extend(terms.grad);
            if let Some(b) = &s.s.behavior {
                for ((&a, &b), &m) in lp[span.clone()].iter().zip(b).zip(&s.s.mask) {
                    if m != 0.0 {
                        let d = (f64::from(a) - f64::from(b)).abs();
                        sums.abs += d;
                        sums.abs_max = sums.abs_max.max(d);
                        sums.abs_n += 1;
                    }
                }
            }
        }
        if w.iter().any(|&x| x != 0.0) {
            let t = Instant::now();
            let g = self.head_backward(carries.last().expect("last carry"), &rows, &w)?;
            self.layers_backward(carries, &consts, &lens, g, &mut acc.grads)?;
            acc.timing.backward_s += t.elapsed().as_secs_f64();
        }
        drop(chunks);
        drop(refs);
        acc.cache.retain(|h, _| acc.last_use.get(h).is_some_and(|&l| l > b));
        acc.next += 1;
        Ok(acc.next < acc.batches.len())
    }

    /// Finish `acc` (running any micro-batches left): the batch loss and
    /// its gradient w.r.t. every factor.
    pub fn gradients(&self, mut acc: Accumulation<B>) -> Result<LossGrads<B>> {
        while self.accumulate(&mut acc)? {}
        let loss = acc.sums.loss;
        if !loss.is_finite() {
            return Err(Error::invalid(format!("non-finite loss {loss}")));
        }
        // Every factor is on the graph of every forward, so a missing
        // gradient is a zero one (as in PyTorch), not a skipped parameter.
        let grads = self
            .lora
            .tensors()
            .map(|t| {
                let id = t.inner().param_id().expect("parameters");
                acc.grads.remove(&id).map_or_else(|| Tensor::zeros(&t.shape(), DType::F32), Ok)
            })
            .collect::<Result<_>>()?;
        let samples = &acc.samples;
        let s = &acc.sums;
        Ok(LossGrads {
            loss: LossStats::new(&acc.cfg, loss, s.kl, s.ratio, &acc.rewards, acc.norm, acc.adv_stats.clone()),
            grads,
            version: acc.version,
            sequences: samples.len(),
            tokens: samples.iter().map(|s| s.tokens.len()).sum(),
            scored: samples.iter().flat_map(|s| &s.mask).filter(|&&m| m != 0.0).count(),
            micro_batches: acc.batches.len(),
            behavior_mae: (s.abs_n > 0).then(|| s.abs / s.abs_n as f64),
            behavior_max: (s.abs_n > 0).then_some(s.abs_max),
            timing: acc.timing,
        })
    }

    /// The loss of `samples` and its gradient w.r.t. every factor, without
    /// an update.
    pub fn loss_and_grads(&self, samples: &[Sample]) -> Result<LossGrads<B>> {
        self.gradients(self.begin(samples.to_vec())?)
    }

    /// AdamW on `g` (from the current version); the version increments.
    pub fn apply(&mut self, g: LossGrads<B>) -> Result<StepReport> {
        if g.version != self.version {
            return Err(Error::invalid(format!(
                "gradients of policy version {}, the trainer is at {}",
                g.version, self.version
            )));
        }
        let t = Instant::now();
        let mut values: Vec<Tensor<B>> = self.lora.tensors().map(lower).collect();
        let grads: Vec<Option<Tensor<B>>> = g.grads.into_iter().map(Some).collect();
        let optim = self.optim.step(&mut values, &grads)?;
        let mut it = values.into_iter();
        self.lora = self.lora.map(|t| {
            let v = it.next().ok_or_else(|| Error::invalid("parameter count changed"))?;
            Ok(Tensor::from_inner(t.inner().with_value(v.into_inner())?))
        })?;
        self.version += 1;
        let mut timing = g.timing;
        timing.optim_s = t.elapsed().as_secs_f64();
        timing.total_s = timing.encode_s + timing.forward_s + timing.head_s + timing.backward_s + timing.optim_s;
        Ok(StepReport {
            version: self.version,
            loss: g.loss,
            optim,
            sequences: g.sequences,
            tokens: g.tokens,
            scored: g.scored,
            micro_batches: g.micro_batches,
            behavior_mae: g.behavior_mae,
            behavior_max: g.behavior_max,
            timing,
        })
    }

    /// One policy update on `samples` (see the module docs).
    pub fn step(&mut self, samples: &[Sample]) -> Result<StepReport> {
        let t0 = Instant::now();
        let g = self.loss_and_grads(samples)?;
        let mut report = self.apply(g)?;
        report.timing.total_s = t0.elapsed().as_secs_f64();
        Ok(report)
    }
}

/// Running sums of a step.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    loss: f64,
    kl: f64,
    ratio: f64,
    abs: f64,
    abs_max: f64,
    abs_n: usize,
}

/// A step in progress ([`Trainer::begin`]). Owns its samples and the media
/// encodings later micro-batches still need.
pub struct Accumulation<B: Backend> {
    samples: Vec<Sample>,
    layouts: Vec<SequenceLayout>,
    batches: Vec<Range<usize>>,
    next: usize,
    version: u64,
    cfg: LossConfig,
    rewards: Vec<f64>,
    adv: Vec<f64>,
    adv_stats: AdvantageStats,
    masks: Vec<Vec<f64>>,
    norm: Norm,
    grads: HashMap<ParamId, Tensor<B>>,
    cache: MediaCache<B>,
    last_use: HashMap<MediaHash, usize>,
    sums: Sums,
    timing: StepTiming,
}

impl<B: Backend> Accumulation<B> {
    /// Micro-batches run / planned.
    pub fn progress(&self) -> (usize, usize) {
        (self.next, self.batches.len())
    }

    pub fn samples(&self) -> &[Sample] {
        &self.samples
    }
}

/// The loss of a batch and its gradients ([`Trainer::gradients`]).
pub struct LossGrads<B: Backend> {
    pub loss: LossStats,
    /// f32, one per factor in [`Lora::tensors`] order.
    pub grads: Vec<Tensor<B>>,
    /// Policy version the gradients were taken at.
    pub version: u64,
    pub sequences: usize,
    pub tokens: usize,
    pub scored: usize,
    pub micro_batches: usize,
    pub behavior_mae: Option<f64>,
    pub behavior_max: Option<f64>,
    pub timing: StepTiming,
}

fn eval_all<B: Backend>(ts: &[Tensor<B>]) -> Result<()> {
    if ts.is_empty() {
        return Ok(());
    }
    B::eval(&ts.iter().map(Tensor::inner).collect::<Vec<_>>())
}

fn group_ids(samples: &[Sample]) -> Result<Option<Vec<String>>> {
    all_or_none(samples, |s| s.group.clone(), "a group id")
}

fn all_or_none<T>(samples: &[Sample], f: impl Fn(&Sample) -> Option<T>, what: &str) -> Result<Option<Vec<T>>> {
    let v: Vec<Option<T>> = samples.iter().map(f).collect();
    match v.iter().filter(|x| x.is_some()).count() {
        0 => Ok(None),
        n if n == v.len() => Ok(Some(v.into_iter().flatten().collect())),
        _ => Err(Error::invalid(format!("either every sample or none sets {what}"))),
    }
}

fn seqs<'a>(samples: &'a [Sample], layouts: &'a [SequenceLayout], first: usize) -> Vec<Seq<'a>> {
    samples.iter().zip(layouts).enumerate().map(|(i, (s, layout))| Seq { idx: first + i, s, layout }).collect()
}

fn media_refs<'c, B: Backend>(cache: &'c MediaCache<B>, seqs: &[Seq<'_>]) -> Vec<Vec<&'c MediaEmbedding<G<B>>>> {
    seqs.iter().map(|s| s.s.media.iter().map(|m| &cache[&m.hash]).collect()).collect()
}

fn chunks<'a, B: Backend>(seqs: &'a [Seq<'_>], refs: &'a [Vec<&'a MediaEmbedding<G<B>>>]) -> Vec<SeqChunk<'a, G<B>>> {
    seqs.iter()
        .zip(refs)
        .map(|(s, r)| SeqChunk { tokens: &s.s.tokens, layout: s.layout, media: r, logits: LogitsRows::All })
        .collect()
}

/// Scored rows of a packed micro-batch and each sequence's range of them.
fn packed_rows(seqs: &[Seq<'_>]) -> (Vec<(usize, u32)>, Vec<Range<usize>>) {
    let (mut rows, mut spans, mut offset) = (Vec::new(), Vec::new(), 0);
    for s in seqs {
        let start = rows.len();
        rows.extend(s.rows(offset));
        spans.push(start..rows.len());
        offset += s.len();
    }
    (rows, spans)
}
