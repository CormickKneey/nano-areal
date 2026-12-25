use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use archon_core::{
    Adapter, Backend, DType, Error, Layered, LogitsRows, MediaEmbedding, MediaMeta, Model, Result, SeqChunk,
    SequenceLayout, Tensor,
};
use archon_engine::sampling::log_softmax_at;
use archon_engine::{MediaHash, MediaItem};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::grad::{GTensor, Grad, ParamId, SavedTape, Tape, lower};
use crate::lora::{Lora, write_atomic};
use crate::loss::{AdvantageStats, LossConfig, LossStats, Norm, batch_advantages, sequence_terms};
use crate::optim::{AdamW, AdamWConfig, OptimStats};
use crate::store::PackedCausal;

type G<B> = Grad<B>;

fn default_checkpoint_budget() -> usize {
    0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    pub loss: LossConfig,
    pub optim: AdamWConfig,
    pub temperature: f32,
    pub micro_batch_tokens: usize,
    pub head_rows: usize,
    #[serde(default = "default_checkpoint_budget")]
    pub checkpoint_budget_bytes: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            loss: LossConfig::default(),
            optim: AdamWConfig::default(),
            temperature: 1.0,
            micro_batch_tokens: 4096,
            head_rows: 512,
            checkpoint_budget_bytes: default_checkpoint_budget(),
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

#[derive(Clone, Debug)]
pub struct Sample {
    pub tokens: Vec<u32>,
    pub media: Vec<MediaItem>,
    pub prompt_len: usize,
    pub mask: Vec<f32>,
    pub behavior: Option<Vec<f32>>,
    pub reward: f64,
    pub group: Option<String>,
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
    pub version: u64,
    pub loss: LossStats,
    pub optim: OptimStats,
    pub sequences: usize,
    pub tokens: usize,
    pub scored: usize,
    pub micro_batches: usize,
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

struct Seq<'a> {
    idx: usize,
    s: &'a Sample,
    layout: &'a SequenceLayout,
}

impl Seq<'_> {
    fn len(&self) -> usize {
        self.s.tokens.len()
    }

    fn rows(&self, offset: usize) -> impl Iterator<Item = (usize, u32)> + '_ {
        (self.s.prompt_len..self.len()).map(move |p| (offset + p - 1, self.s.tokens[p]))
    }
}

type MediaCache<B> = HashMap<MediaHash, Arc<MediaEmbedding<G<B>>>>;

const FORWARD_EVAL_STRIDE: usize = 2;

struct SavedLayer<B: Backend> {
    tracked: Vec<GTensor<B>>,
    out: Vec<Tensor<G<B>>>,
    tape: SavedTape<B>,
}

struct ForwardOut<B: Backend> {
    carries: Vec<Vec<Tensor<G<B>>>>,
    consts: Vec<Tensor<G<B>>>,
    saved: Vec<SavedLayer<B>>,
}

pub struct TrainerCheckpoint<B: Backend> {
    lora: Lora<B>,
    optim: AdamW<B>,
    version: u64,
}

pub struct Trainer<B: Backend> {
    model: Arc<dyn Model<G<B>>>,
    lora: Lora<G<B>>,
    ref_adapter: Option<Arc<Lora<G<B>>>>,
    optim: AdamW<B>,
    cfg: TrainConfig,
    version: u64,
    vision_cache: Mutex<MediaCache<B>>,
}

impl<B: Backend> Trainer<B> {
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
        Ok(Self { model, lora, ref_adapter: None, optim, cfg, version: 0, vision_cache: Mutex::new(HashMap::new()) })
    }

    pub fn seed_vision_cache(&self, entries: impl IntoIterator<Item = (MediaHash, Arc<MediaEmbedding<G<B>>>)>) {
        let mut cache = self.vision_cache.lock().unwrap_or_else(|p| p.into_inner());
        for (h, e) in entries {
            cache.entry(h).or_insert(e);
        }
    }

    pub fn clear_vision_cache(&self) {
        self.vision_cache.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }

    pub fn vision_cache_len(&self) -> usize {
        self.vision_cache.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    pub fn set_ref_adapter(&mut self, adapter: Option<Lora<B>>) -> Result<()> {
        let Some(adapter) = adapter else {
            self.ref_adapter = None;
            return Ok(());
        };
        if adapter.sites() != self.model.adapter_sites() {
            return Err(Error::invalid("reference LoRA sites differ from the model's adapter sites"));
        }
        let dt = self.model.spec().dtype;
        let snap = adapter.map(|t| {
            let t = if t.dtype() == dt { t.clone() } else { t.cast(dt)? };
            Ok(Tensor::from_inner(GTensor::constant(t.into_inner())))
        })?;
        self.ref_adapter = Some(Arc::new(snap));
        Ok(())
    }

    pub fn has_ref_adapter(&self) -> bool {
        self.ref_adapter.is_some()
    }

    pub fn checkpoint(&self) -> Result<TrainerCheckpoint<B>> {
        Ok(TrainerCheckpoint { lora: self.lora()?, optim: self.optim.clone(), version: self.version })
    }

    pub fn restore(&mut self, cp: TrainerCheckpoint<B>) -> Result<()> {
        if cp.lora.sites() != self.model.adapter_sites() {
            return Err(Error::invalid("checkpoint LoRA sites differ from the model's adapter sites"));
        }
        let mut values: Vec<Tensor<B>> = cp.lora.tensors().cloned().collect();
        let mut it = values.drain(..);
        self.lora = self.lora.map(|t| {
            let v = it.next().ok_or_else(|| Error::invalid("checkpoint parameter count changed"))?;
            let v = if v.dtype() == DType::F32 { v } else { v.cast(DType::F32)? };
            Ok(Tensor::from_inner(t.inner().with_value(v.into_inner())?))
        })?;
        self.optim = cp.optim;
        self.version = cp.version;
        Ok(())
    }

    pub fn model(&self) -> &Arc<dyn Model<G<B>>> {
        &self.model
    }

    pub fn config(&self) -> &TrainConfig {
        &self.cfg
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.cfg.optim.lr = lr;
        self.optim.set_lr(lr);
    }

    pub fn lora(&self) -> Result<Lora<B>> {
        self.lora.map(|t| Ok(lower(t)))
    }

    pub fn snapshot(&self) -> Result<Arc<Lora<G<B>>>> {
        let dt = self.model.spec().dtype;
        let snap = self.lora.map(|t| {
            let t = if t.dtype() == dt { lower(t) } else { lower(t).cast(dt)? };
            Ok(Tensor::from_inner(GTensor::constant(t.into_inner())))
        })?;
        Ok(Arc::new(snap))
    }

    pub fn save(&self, dir: &Path) -> Result<()> {
        self.lora()?.save_peft(dir)?;
        let state =
            TrainerState { version: self.version, optimizer_steps: self.optim.steps(), config: self.cfg.clone() };
        write_atomic(&dir.join("trainer_state.json"), &serde_json::to_vec_pretty(&state)?)?;
        if self.optim.has_state() {
            self.optim.save_state(&dir.join("optimizer_state.safetensors"))?;
        }
        Ok(())
    }

    pub fn saved_version(dir: &Path) -> Result<u64> {
        let state: TrainerState = serde_json::from_slice(&std::fs::read(dir.join("trainer_state.json"))?)?;
        Ok(state.version)
    }

    pub fn saved_optimizer_steps(dir: &Path) -> Result<u64> {
        let state: TrainerState = serde_json::from_slice(&std::fs::read(dir.join("trainer_state.json"))?)?;
        Ok(state.optimizer_steps)
    }

    pub fn restore_saved(&mut self, dir: &Path) -> Result<u64> {
        let state: TrainerState = serde_json::from_slice(&std::fs::read(dir.join("trainer_state.json"))?)?;
        self.version = state.version;
        let opt_path = dir.join("optimizer_state.safetensors");
        if opt_path.is_file() {
            self.optim.load_state(&opt_path, state.optimizer_steps)?;
        } else {
            self.optim.set_steps(state.optimizer_steps);
        }
        Ok(state.version)
    }

    pub fn optimizer_steps(&self) -> u64 {
        self.optim.steps()
    }

    pub fn set_version(&mut self, version: u64) {
        self.version = version;
    }

    fn layered(&self) -> &dyn Layered<G<B>> {
        self.model.layered().expect("checked in new")
    }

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
        {
            let shared = self.vision_cache.lock().unwrap_or_else(|p| p.into_inner());
            for m in seqs.iter().flat_map(|s| &s.s.media) {
                if cache.contains_key(&m.hash) {
                    continue;
                }
                if let Some(e) = shared.get(&m.hash) {
                    cache.insert(m.hash, e.clone());
                } else if !todo.iter().any(|t| t.hash == m.hash) {
                    todo.push(m);
                }
            }
        }
        if todo.is_empty() {
            return Ok(());
        }
        let embeds = self.model.encode_media(&todo.iter().map(|m| &*m.input).collect::<Vec<_>>())?;
        let all: Vec<&B::Tensor> =
            embeds.iter().flat_map(|e| [&e.embeds].into_iter().chain(&e.extra)).map(|t| t.inner().value()).collect();
        B::eval(&all)?;
        let mut shared = self.vision_cache.lock().unwrap_or_else(|p| p.into_inner());
        for (m, e) in todo.iter().zip(embeds) {
            let e = Arc::new(e);
            shared.insert(m.hash, e.clone());
            cache.insert(m.hash, e);
        }
        Ok(())
    }

    fn saved_tail_layers(&self, total_tokens: usize) -> usize {
        let budget = self.cfg.checkpoint_budget_bytes;
        if budget == 0 || total_tokens == 0 {
            return 0;
        }
        let spec = self.model.spec();
        let bytes_per_layer =
            total_tokens.saturating_mul(spec.hidden_size).saturating_mul(spec.dtype.size()).saturating_mul(18).max(1);
        (budget / bytes_per_layer).min(self.layered().num_layers())
    }

    fn forward_layers(
        &self,
        chunks: &[SeqChunk<'_, G<B>>],
        adapter: Option<&dyn Adapter<G<B>>>,
        keep: bool,
    ) -> Result<ForwardOut<B>> {
        let layered = self.layered();
        let lens: Vec<usize> = chunks.iter().map(|c| c.tokens.len()).collect();
        let total_tokens: usize = lens.iter().sum();
        let n_layers = layered.num_layers();
        let split = if keep { n_layers.saturating_sub(self.saved_tail_layers(total_tokens)) } else { n_layers };
        let emb = layered.embed(chunks)?;
        let mut carries = vec![emb.carry];
        let mut saved = Vec::with_capacity(n_layers - split);
        let mut store = PackedCausal::new(lens);
        for i in 0..n_layers {
            if keep && i >= split {
                let input = carries.last().expect("nonempty");
                let tape = Tape::<B>::start()?;
                let tracked: Vec<GTensor<B>> = if i == 0 {
                    Vec::new()
                } else {
                    input.iter().map(|t| tape.input(t.inner().value().clone())).collect::<Result<_>>()?
                };
                let carry: Vec<Tensor<G<B>>> = if i == 0 {
                    input.clone()
                } else {
                    tracked.iter().map(|t| Tensor::from_inner(t.clone())).collect()
                };
                let next = layered.layer(i, &carry, &emb.consts, &mut store, adapter)?;
                eval_all(&next)?;
                let tape = tape.finish()?;
                let detached: Vec<Tensor<G<B>>> = next.iter().map(|t| Tensor::from_inner(t.inner().detach())).collect();
                saved.push(SavedLayer { tracked, out: next, tape });
                carries.push(detached);
            } else {
                let next = layered.layer(i, carries.last().expect("nonempty"), &emb.consts, &mut store, adapter)?;
                if keep {
                    eval_all(&next)?;
                } else {
                    carries.clear();
                    if (i + 1) % FORWARD_EVAL_STRIDE == 0 {
                        eval_all(&next)?;
                    }
                }
                carries.push(next);
            }
        }
        Ok(ForwardOut { carries, consts: emb.consts, saved })
    }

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

    fn layers_backward(
        &self,
        mut carries: Vec<Vec<Tensor<G<B>>>>,
        mut saved: Vec<SavedLayer<B>>,
        consts: &[Tensor<G<B>>],
        lens: &[usize],
        mut g: Vec<Tensor<B>>,
        grads: &mut HashMap<ParamId, Tensor<B>>,
    ) -> Result<()> {
        let layered = self.layered();
        let adapter: &dyn Adapter<G<B>> = &self.lora;
        let n_layers = layered.num_layers();
        let split = n_layers.saturating_sub(saved.len());
        for i in (0..n_layers).rev() {
            carries.truncate(i + 1);
            let input = carries.pop().expect("one carry per layer");
            let (tracked, out, back) = if i >= split {
                let s = saved.pop().expect("saved layer");
                if s.out.len() != g.len() {
                    return Err(Error::invalid(format!(
                        "layer {i} returned {} carries, expected {}",
                        s.out.len(),
                        g.len()
                    )));
                }
                let seeds: Vec<(&GTensor<B>, B::Tensor)> =
                    s.out.iter().zip(&g).map(|(o, g)| (o.inner(), g.inner().clone())).collect();
                let back = s.tape.backward(&seeds)?;
                (s.tracked, s.out, back)
            } else {
                let tape = Tape::<B>::start()?;
                let tracked: Vec<GTensor<B>> = if i == 0 {
                    Vec::new()
                } else {
                    input.iter().map(|t| tape.input(t.inner().value().clone())).collect::<Result<_>>()?
                };
                let carry: Vec<Tensor<G<B>>> = if i == 0 {
                    input.clone()
                } else {
                    tracked.iter().map(|t| Tensor::from_inner(t.clone())).collect()
                };
                let mut store = PackedCausal::new(lens.to_vec());
                let out = layered.layer(i, &carry, consts, &mut store, Some(adapter))?;
                if out.len() != g.len() {
                    return Err(Error::invalid(format!(
                        "layer {i} returned {} carries, expected {}",
                        out.len(),
                        g.len()
                    )));
                }
                let seeds: Vec<(&GTensor<B>, B::Tensor)> =
                    out.iter().zip(&g).map(|(o, g)| (o.inner(), g.inner().clone())).collect();
                let back = tape.backward(&seeds)?;
                (tracked, out, back)
            };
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
            let mut live: Vec<Tensor<B>> = Vec::new();
            for (id, gp) in back.into_params() {
                let gp = Tensor::<B>::from_inner(gp);
                let sum = match grads.remove(&id) {
                    Some(prev) => prev.add(&gp)?,
                    None => gp,
                };
                live.push(sum.clone());
                grads.insert(id, sum);
            }
            if i > 0 {
                live.extend(g.iter().cloned());
            }
            eval_all(&live)?;
        }
        Ok(())
    }

    pub fn logprobs(&self, samples: &[Sample]) -> Result<Vec<Vec<f32>>> {
        self.logprobs_with(samples, Some(&self.lora))
    }

    pub fn reference_logprobs(&self, samples: &[Sample]) -> Result<Vec<Vec<f32>>> {
        let ref_ad: Option<&dyn Adapter<G<B>>> = self.ref_adapter.as_deref().map(|a| a as &dyn Adapter<G<B>>);
        self.logprobs_with(samples, ref_ad)
    }

    fn logprobs_with(&self, samples: &[Sample], adapter: Option<&dyn Adapter<G<B>>>) -> Result<Vec<Vec<f32>>> {
        let layouts = self.prepare(samples)?;
        let seqs = seqs(samples, &layouts, 0);
        let mut cache = MediaCache::<B>::new();
        let mut out = Vec::with_capacity(seqs.len());
        for r in self.micro_batches(&seqs) {
            let mb = &seqs[r];
            self.encode(&mut cache, mb)?;
            let refs = media_refs(&cache, mb);
            let chunks = chunks(mb, &refs);
            let fwd = self.forward_layers(&chunks, adapter, false)?;
            let (rows, spans) = packed_rows(mb);
            let lp = self.score(fwd.carries.last().expect("last carry"), &rows)?;
            out.extend(spans.into_iter().map(|r| lp[r].to_vec()));
            drop(fwd);
            drop(chunks);
            drop(refs);
        }
        B::clear_cache()?;
        Ok(out)
    }

    pub fn mean_kl(&self, samples: &[Sample]) -> Result<f64> {
        self.mean_kl_with_ref(samples, None, 0)
    }

    pub fn mean_kl_with_ref(
        &self,
        samples: &[Sample],
        ref_logprobs: Option<&[Vec<f32>]>,
        max_samples: usize,
    ) -> Result<f64> {
        if samples.is_empty() {
            return Ok(0.0);
        }
        if let Some(rfs) = ref_logprobs
            && rfs.len() != samples.len()
        {
            return Err(Error::invalid(format!(
                "ref_logprobs has {} entries for {} samples",
                rfs.len(),
                samples.len()
            )));
        }
        let indices: Vec<usize> = if max_samples > 0 && max_samples < samples.len() {
            (0..max_samples).map(|i| i * samples.len() / max_samples).collect()
        } else {
            (0..samples.len()).collect()
        };
        let sub: Vec<Sample> = indices.iter().map(|&i| samples[i].clone()).collect();
        let lp = self.logprobs(&sub)?;
        let rf_owned;
        let rf: Vec<&[f32]> = match ref_logprobs {
            Some(rfs) => indices.iter().map(|&i| rfs[i].as_slice()).collect(),
            None => {
                rf_owned = self.reference_logprobs(&sub)?;
                rf_owned.iter().map(Vec::as_slice).collect()
            }
        };
        let (mut kl_sum, mut tok_sum) = (0.0f64, 0.0f64);
        for ((s, lps), rfs) in sub.iter().zip(&lp).zip(&rf) {
            for ((&m, &l), &r) in s.mask.iter().zip(lps).zip(*rfs) {
                let mf = f64::from(m);
                if mf != 0.0 {
                    let lr = f64::from(r) - f64::from(l);
                    kl_sum += (lr.exp() - lr - 1.0) * mf;
                    tok_sum += mf;
                }
            }
        }
        Ok(kl_sum / tok_sum.max(1.0))
    }

    pub fn begin(&self, samples: Vec<Sample>) -> Result<Accumulation<B>> {
        self.begin_with_loss(samples, self.cfg.loss.clone())
    }

    pub fn begin_with_loss(&self, samples: Vec<Sample>, cfg: LossConfig) -> Result<Accumulation<B>> {
        if samples.is_empty() {
            return Err(Error::invalid("a training step needs at least one sample"));
        }
        let layouts = self.prepare(&samples)?;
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
        let n_samples = samples.len();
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
            ref_logprobs: vec![None; n_samples],
            sums: Sums::default(),
            timing: StepTiming::default(),
        })
    }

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

        let reference = if cfg.kl_coef != 0.0 {
            let t = Instant::now();
            let ref_ad: Option<&dyn Adapter<G<B>>> = self.ref_adapter.as_deref().map(|a| a as &dyn Adapter<G<B>>);
            let base = self.forward_layers(&chunks, ref_ad, false)?;
            let r = self.score(base.carries.last().expect("last carry"), &rows)?;
            drop(base);
            acc.timing.head_s += t.elapsed().as_secs_f64();
            Some(r)
        } else {
            None
        };

        let t = Instant::now();
        let ForwardOut { carries, consts, saved } = self.forward_layers(&chunks, Some(&self.lora), true)?;
        acc.timing.forward_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let lp = self.score(carries.last().expect("last carry"), &rows)?;
        acc.timing.head_s += t.elapsed().as_secs_f64();

        let sums = &mut acc.sums;
        let mut w = Vec::with_capacity(rows.len());
        for (s, span) in mb.iter().zip(&spans) {
            if let Some(ref_all) = &reference {
                acc.ref_logprobs[s.idx] = Some(ref_all[span.clone()].to_vec());
            }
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
            self.layers_backward(carries, saved, &consts, &lens, g, &mut acc.grads)?;
            acc.timing.backward_s += t.elapsed().as_secs_f64();
        } else {
            drop(saved);
            drop(carries);
        }
        drop(consts);
        drop(chunks);
        drop(refs);
        acc.cache.retain(|h, _| acc.last_use.get(h).is_some_and(|&l| l > b));
        acc.next += 1;
        if acc.next >= acc.batches.len() {
            B::clear_cache()?;
        }
        Ok(acc.next < acc.batches.len())
    }

    pub fn gradients(&self, mut acc: Accumulation<B>) -> Result<LossGrads<B>> {
        while self.accumulate(&mut acc)? {}
        let loss = acc.sums.loss;
        if !loss.is_finite() {
            return Err(Error::invalid(format!("non-finite loss {loss}")));
        }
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
        let ref_logprobs = acc.ref_logprobs.into_iter().collect::<Option<Vec<_>>>();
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
            ref_logprobs,
            timing: acc.timing,
        })
    }

    pub fn loss_and_grads(&self, samples: &[Sample]) -> Result<LossGrads<B>> {
        self.gradients(self.begin(samples.to_vec())?)
    }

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

    pub fn blend_grads(mut rl: LossGrads<B>, sft: LossGrads<B>, sft_ratio: f64) -> Result<LossGrads<B>> {
        if !(0.0..=1.0).contains(&sft_ratio) {
            return Err(Error::config(format!("sft_ratio {sft_ratio} must be in [0, 1]")));
        }
        if rl.version != sft.version || rl.grads.len() != sft.grads.len() {
            return Err(Error::invalid("cannot blend gradients from mismatched versions or parameter counts"));
        }
        let w_rl = 1.0 - sft_ratio;
        let grads = rl
            .grads
            .iter()
            .zip(&sft.grads)
            .map(|(a, b)| a.mul_scalar(w_rl)?.add(&b.mul_scalar(sft_ratio)?))
            .collect::<Result<Vec<_>>>()?;
        eval_all(&grads)?;
        rl.grads = grads;
        rl.micro_batches += sft.micro_batches;
        rl.timing.encode_s += sft.timing.encode_s;
        rl.timing.forward_s += sft.timing.forward_s;
        rl.timing.head_s += sft.timing.head_s;
        rl.timing.backward_s += sft.timing.backward_s;
        Ok(rl)
    }

    pub fn step(&mut self, samples: &[Sample]) -> Result<StepReport> {
        let t0 = Instant::now();
        let g = self.loss_and_grads(samples)?;
        let mut report = self.apply(g)?;
        self.clear_vision_cache();
        B::clear_cache()?;
        report.timing.total_s = t0.elapsed().as_secs_f64();
        Ok(report)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    loss: f64,
    kl: f64,
    ratio: f64,
    abs: f64,
    abs_max: f64,
    abs_n: usize,
}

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
    ref_logprobs: Vec<Option<Vec<f32>>>,
    sums: Sums,
    timing: StepTiming,
}

impl<B: Backend> Accumulation<B> {
    pub fn progress(&self) -> (usize, usize) {
        (self.next, self.batches.len())
    }

    pub fn samples(&self) -> &[Sample] {
        &self.samples
    }
}

pub struct LossGrads<B: Backend> {
    pub loss: LossStats,
    pub grads: Vec<Tensor<B>>,
    pub version: u64,
    pub sequences: usize,
    pub tokens: usize,
    pub scored: usize,
    pub micro_batches: usize,
    pub behavior_mae: Option<f64>,
    pub behavior_max: Option<f64>,
    pub ref_logprobs: Option<Vec<Vec<f32>>>,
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
    seqs.iter().map(|s| s.s.media.iter().map(|m| cache[&m.hash].as_ref()).collect()).collect()
}

fn chunks<'a, B: Backend>(seqs: &'a [Seq<'_>], refs: &'a [Vec<&'a MediaEmbedding<G<B>>>]) -> Vec<SeqChunk<'a, G<B>>> {
    seqs.iter()
        .zip(refs)
        .map(|(s, r)| SeqChunk { tokens: &s.s.tokens, layout: s.layout, media: r, logits: LogitsRows::All })
        .collect()
}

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
