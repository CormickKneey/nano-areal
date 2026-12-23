//! The synchronous engine: request queue, scheduler and step execution.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use archon_core::{
    Adapter, Backend, DType, Error, KvStore, LogitsRows, MediaEmbedding, MediaInput, Modality, Model, Result,
    RowMasked, SeqChunk, SeqId, SequenceLayout, Tensor, forward_step,
};
use archon_nn::{BlockHash, PagedConfig, PagedStore, PrefixHit};

use crate::config::{EngineConfig, Flaw};
use crate::encode_cache::EncodeCache;
use crate::hash::{MediaHash, chain_root, extend_chain};
use crate::request::{Event, FinishReason, MediaItem, Output, Request, RequestId, TokenOutput, Usage, Weights};
use rayon::prelude::*;

use crate::sampling::{SamplingParams, sample};

/// Static facts about a loaded engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineInfo {
    pub model_type: String,
    pub vocab_size: usize,
    pub eos: Vec<u32>,
    /// Longest request (prompt + output tokens).
    pub max_model_len: usize,
    pub block_size: usize,
    pub num_blocks: usize,
}

/// Counters since start and current gauges.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EngineStats {
    /// Forward steps run.
    pub steps: u64,
    pub running: usize,
    pub waiting: usize,
    pub kv_blocks_total: usize,
    /// Blocks referenced by sequences (cached-but-unreferenced blocks are
    /// available, so this is 0 when idle).
    pub kv_blocks_used: usize,
    /// Blocks registered in the prefix cache (referenced or evictable).
    pub kv_blocks_cached: usize,
    pub prompt_tokens: u64,
    /// Prompt tokens served from the prefix cache at first admission.
    pub cached_tokens: u64,
    /// Tokens run through the model (prefill chunks, decodes, recompute).
    pub forward_tokens: u64,
    pub generated_tokens: u64,
    pub preemptions: u64,
    /// Media items run through the encoder.
    pub media_encoded: u64,
    /// Media items served from the encoder cache.
    pub encode_cache_hits: u64,
    pub encode_cache_bytes: usize,
    /// Cumulative wall time per step phase.
    pub time: StepTimes,
    /// Version of the adapter being served (0 = base model).
    pub policy_version: u64,
    /// Adapter swaps ([`Engine::set_adapter`]).
    pub adapter_swaps: u64,
}

/// Cumulative engine-thread wall time (microseconds) per step phase.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepTimes {
    /// Scheduling and prefix-cache bookkeeping.
    pub schedule_us: u64,
    /// Media encoding (graph build and evaluation).
    pub encode_us: u64,
    /// Building the forward graph.
    pub build_us: u64,
    /// Evaluating the forward graph and reading back the logits.
    pub eval_us: u64,
    /// Sampling and committing results.
    pub sample_us: u64,
}

/// A continuous-batching engine over one model.
///
/// Each [`step`](Self::step) schedules a token budget across running
/// requests (decodes first, then prefill chunks, then new admissions in
/// arrival order), encodes the media the step's chunks reach, runs one packed
/// forward over the paged KV pool and samples every request whose chunk
/// reached its last token. Requests that do not fit the KV pool preempt the
/// most recently admitted ones, which are recomputed later (from the prefix
/// cache where their blocks survive).
///
/// Invariants (checked by `archon-conformance`'s engine suite): a request's
/// output does not depend on which requests share its steps, how its prompt
/// is chunked, prefix-cache hits or preemption (bit-exact on a
/// batch-invariant backend); every KV block is released when no request
/// holds it.
pub struct Engine<B: Backend> {
    model: Arc<dyn Model<B>>,
    cfg: EngineConfig,
    store: PagedStore<B>,
    encoder: EncodeCache<B>,
    eos: Vec<u32>,
    /// Media placeholder ids: never sampled.
    never: Vec<u32>,
    vocab: usize,
    max_model_len: usize,
    waiting: VecDeque<Seq<B>>,
    running: Vec<Seq<B>>,
    arrivals: u64,
    stats: EngineStats,
    adapter: Option<Arc<dyn Adapter<B>>>,
    policy_version: u64,
}

struct Seq<B: Backend> {
    id: RequestId,
    /// Prompt then generated tokens; the last generated one is not in KV yet.
    tokens: Vec<u32>,
    prompt_len: usize,
    layout: SequenceLayout,
    media: Vec<MediaItem>,
    media_hashes: Vec<MediaHash>,
    /// Embedding rows of each item.
    media_rows: Vec<usize>,
    /// Token index after the item's last placeholder.
    media_end: Vec<usize>,
    /// Encoder outputs pinned while their placeholders are being prefilled.
    embeds: Vec<Option<Arc<MediaEmbedding<B>>>>,
    root: BlockHash,
    /// Block hash chain over the full blocks of `tokens` (prefix caching).
    hashes: Vec<BlockHash>,
    kv: Option<SeqId>,
    /// Tokens in KV.
    computed: usize,
    /// Prefix-cache hit at first admission.
    cached: Option<usize>,
    sampling: SamplingParams,
    seed: u64,
    weights: Weights,
}

impl<B: Backend> Seq<B> {
    fn remaining(&self) -> usize {
        self.tokens.len() - self.computed
    }

    fn generated(&self) -> usize {
        self.tokens.len() - self.prompt_len
    }

    fn usage(&self) -> Usage {
        Usage {
            prompt_tokens: self.prompt_len,
            completion_tokens: self.generated(),
            cached_tokens: self.cached.unwrap_or(0),
        }
    }

    fn extend_hashes(&mut self, block_size: usize, with_media: bool) {
        let spans = &self.layout.spans;
        extend_chain(&mut self.hashes, &self.root, &self.tokens, spans, &self.media_hashes, block_size, with_media);
    }

    fn reset(&mut self) {
        self.kv = None;
        self.computed = 0;
        self.embeds.iter_mut().for_each(|e| *e = None);
    }
}

/// Media the step encodes, each content hash once.
#[derive(Default)]
struct EncodePlan {
    order: Vec<(MediaHash, Arc<MediaInput>)>,
    index: HashSet<MediaHash>,
    rows: usize,
}

impl EncodePlan {
    fn add<B: Backend>(&mut self, s: &Seq<B>, items: &[usize]) {
        for &m in items {
            if self.index.insert(s.media_hashes[m]) {
                self.order.push((s.media_hashes[m], s.media[m].input.clone()));
                self.rows += s.media_rows[m];
            }
        }
    }
}

struct Schedule {
    /// `(running index, tokens)` in step order.
    plan: Vec<(usize, usize)>,
    encode: EncodePlan,
    /// By running index (admissions are never preempted).
    preempted: Vec<bool>,
}

/// How far a chunk `start..start + n` of `s` may run under the encoder
/// budget, and which of its media items the step must encode. Items pinned
/// by the request, found in the encoder cache (pinned now) or already in
/// `plan` are free; an item that would overflow `budget` cuts the chunk
/// before its first placeholder unless the step encodes nothing else.
fn media_cut<B: Backend>(
    s: &mut Seq<B>,
    cache: &mut EncodeCache<B>,
    plan: &EncodePlan,
    (start, n): (usize, usize),
    budget: usize,
    hits: &mut u64,
) -> (usize, Vec<usize>) {
    let end = start + n;
    let (mut new, mut rows) = (Vec::new(), 0);
    for sp in &s.layout.spans {
        if sp.start >= end {
            break;
        }
        let m = sp.media;
        if sp.start + sp.len <= start || s.embeds[m].is_some() {
            continue;
        }
        let h = s.media_hashes[m];
        if let Some(e) = cache.get(&h) {
            s.embeds[m] = Some(e);
            *hits += 1;
            continue;
        }
        if plan.index.contains(&h) || new.iter().any(|&k| s.media_hashes[k] == h) {
            continue;
        }
        let cost = s.media_rows[m];
        if plan.rows + rows + cost > budget && !(plan.order.is_empty() && new.is_empty()) {
            return (sp.start.max(start) - start, new);
        }
        rows += cost;
        new.push(m);
    }
    (n, new)
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The same error for every request of a failed step.
fn replicate(e: &Error) -> Error {
    let msg = e.to_string();
    match e {
        Error::Shape(m) => Error::Shape(m.clone()),
        Error::DType(m) => Error::DType(m.clone()),
        Error::Backend { backend, msg } => Error::Backend { backend, msg: msg.clone() },
        Error::Weights(m) => Error::Weights(m.clone()),
        Error::Config(m) => Error::Config(m.clone()),
        Error::Unsupported(m) => Error::Unsupported(m.clone()),
        Error::Invalid(m) => Error::Invalid(m.clone()),
        Error::Capacity(m) => Error::Capacity(m.clone()),
        Error::Io(_) | Error::Json(_) => Error::invalid(msg),
    }
}

fn finish_reason<B: Backend>(s: &Seq<B>, eos: &[u32], max_model_len: usize) -> Option<FinishReason> {
    let t = *s.tokens.last()?;
    let p = &s.sampling;
    if p.stop_token_ids.contains(&t) || (!p.ignore_eos && eos.contains(&t)) {
        Some(FinishReason::Stop(t))
    } else if s.generated() >= p.max_tokens || s.tokens.len() >= max_model_len {
        Some(FinishReason::Length)
    } else {
        None
    }
}

impl<B: Backend> Engine<B> {
    pub fn new(model: Arc<dyn Model<B>>, cfg: EngineConfig) -> Result<Self> {
        if cfg.block_size == 0 || cfg.max_num_seqs == 0 || cfg.max_batched_tokens == 0 {
            return Err(Error::config(format!("engine {cfg:?}")));
        }
        let spec = model.spec();
        let pool = PagedConfig::for_model(spec, cfg.block_size, cfg.num_blocks.unwrap_or(0));
        let pool = if cfg.num_blocks.is_some() { pool } else { pool.with_budget(cfg.kv_cache_bytes) };
        let store = PagedStore::new(pool)?;
        let pool_tokens = pool.num_blocks * pool.block_size;
        let max_model_len = cfg.max_model_len.map_or(pool_tokens, |m| m.min(pool_tokens));
        let mut eos = spec.special.eos.clone();
        for &t in &cfg.extra_eos {
            if t as usize >= spec.vocab_size {
                return Err(Error::config(format!("extra eos {t} outside vocab {}", spec.vocab_size)));
            }
            if !eos.contains(&t) {
                eos.push(t);
            }
        }
        let never = [Modality::Image, Modality::Video, Modality::Audio]
            .into_iter()
            .filter_map(|m| spec.special.placeholder(m))
            .collect();
        Ok(Self {
            eos,
            never,
            vocab: spec.vocab_size,
            encoder: EncodeCache::new(cfg.encoder_cache_bytes),
            model,
            cfg,
            store,
            max_model_len,
            waiting: VecDeque::new(),
            running: Vec::new(),
            arrivals: 0,
            stats: EngineStats::default(),
            adapter: None,
            policy_version: 0,
        })
    }

    pub fn model(&self) -> &Arc<dyn Model<B>> {
        &self.model
    }

    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    pub fn info(&self) -> EngineInfo {
        EngineInfo {
            model_type: self.model.spec().model_type.clone(),
            vocab_size: self.vocab,
            eos: self.eos.clone(),
            max_model_len: self.max_model_len,
            block_size: self.store.block_size(),
            num_blocks: self.store.config().num_blocks,
        }
    }

    pub fn stats(&self) -> EngineStats {
        let total = self.store.config().num_blocks;
        EngineStats {
            running: self.running.len(),
            waiting: self.waiting.len(),
            kv_blocks_total: total,
            kv_blocks_used: total - self.store.num_available(),
            kv_blocks_cached: self.store.allocator().num_cached(),
            encode_cache_bytes: self.encoder.bytes(),
            policy_version: self.policy_version,
            ..self.stats.clone()
        }
    }

    /// Requests queued or running.
    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    /// Queue a request. Fails (and queues nothing) when `id` is live or the
    /// request is invalid for the model: empty prompt, ids outside the vocab,
    /// placeholders not matching `media`, bad sampling parameters, or
    /// `prompt + max_tokens` beyond the model length.
    pub fn add_request(&mut self, id: RequestId, req: Request) -> Result<()> {
        if self.waiting.iter().chain(&self.running).any(|s| s.id == id) {
            return Err(Error::invalid(format!("request {id:?} is already live")));
        }
        let Request { prompt, media, sampling, cache_salt, weights } = req;
        if prompt.is_empty() {
            return Err(Error::invalid("empty prompt"));
        }
        if let Some(t) = prompt.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(Error::invalid(format!("prompt token {t} outside vocab {}", self.vocab)));
        }
        sampling.validate(self.vocab)?;
        if prompt.len() + sampling.max_tokens > self.max_model_len {
            return Err(Error::invalid(format!(
                "prompt {} + max_tokens {} exceeds the model length {}",
                prompt.len(),
                sampling.max_tokens,
                self.max_model_len
            )));
        }
        let metas: Vec<_> = media.iter().map(|m| m.input.meta).collect();
        let layout = self.model.layout(&prompt, &metas)?;
        if layout.len() != prompt.len() {
            return Err(Error::invalid(format!(
                "layout of {} tokens for a {}-token prompt",
                layout.len(),
                prompt.len()
            )));
        }
        let media_rows = metas.iter().map(|m| self.model.media_tokens(m)).collect::<Result<Vec<_>>>()?;
        let mut media_end = vec![0; media.len()];
        for sp in &layout.spans {
            media_end[sp.media] = media_end[sp.media].max(sp.start + sp.len);
        }
        let arrival = self.arrivals;
        self.arrivals += 1;
        let seed = sampling.seed.unwrap_or_else(|| splitmix64(self.cfg.seed ^ splitmix64(arrival)));
        let mut seq = Seq {
            id,
            prompt_len: prompt.len(),
            tokens: prompt,
            layout,
            media_hashes: media.iter().map(|m| m.hash).collect(),
            embeds: vec![None; media.len()],
            media,
            media_rows,
            media_end,
            root: chain_root(cache_salt.as_deref(), weights),
            hashes: Vec::new(),
            kv: None,
            computed: 0,
            cached: None,
            sampling,
            seed,
            weights,
        };
        if self.cfg.prefix_caching {
            seq.extend_hashes(self.store.block_size(), !self.cfg.has(Flaw::PrefixIgnoresMedia));
        }
        self.stats.prompt_tokens += seq.prompt_len as u64;
        self.waiting.push_back(seq);
        Ok(())
    }

    /// Drop a live request, releasing its KV blocks; returns its
    /// [`FinishReason::Abort`] event, or `None` for an unknown id.
    pub fn abort(&mut self, id: RequestId) -> Option<Output> {
        let seq = if let Some(i) = self.waiting.iter().position(|s| s.id == id) {
            self.waiting.remove(i)?
        } else {
            let i = self.running.iter().position(|s| s.id == id)?;
            self.running.remove(i)
        };
        if let Some(kv) = seq.kv {
            // Live sequences are known to the store; nothing to recover otherwise.
            let _ = self.store.remove_seq(kv);
        }
        Some(Output { id, event: Event::Finished { reason: FinishReason::Abort, usage: seq.usage() } })
    }

    /// Abort every live request.
    pub fn abort_all(&mut self) -> Vec<Output> {
        let ids: Vec<RequestId> = self.running.iter().chain(&self.waiting).map(|s| s.id).collect();
        ids.into_iter().filter_map(|id| self.abort(id)).collect()
    }

    /// Version of the policy being served (0 = base model).
    pub fn policy_version(&self) -> u64 {
        self.policy_version
    }

    /// Serve `adapter` (`None`: the base model) as policy `version` from the
    /// next step on. The base weights are untouched. KV computed under the
    /// previous policy is dropped: the prefix cache is reset and running
    /// requests are recomputed (their tokens so far are kept), so every
    /// later token is sampled from — and its logprob is exactly that of —
    /// the new policy alone. Media encodings are kept (encoders take no
    /// adapter). Fails (changing nothing) when `adapter` was built for
    /// another site list.
    pub fn set_adapter(&mut self, adapter: Option<Arc<dyn Adapter<B>>>, version: u64) -> Result<()> {
        let sites = self.model.adapter_sites().len();
        if let Some(a) = &adapter
            && (a.num_sites() != sites || sites == 0)
        {
            return Err(Error::invalid(format!(
                "adapter built for {} sites, {} has {sites}",
                a.num_sites(),
                self.model.spec().model_type
            )));
        }
        for s in std::mem::take(&mut self.running).into_iter().rev() {
            let mut s = s;
            if let Some(kv) = s.kv {
                self.store.remove_seq(kv)?;
            }
            s.reset();
            self.waiting.push_front(s);
        }
        self.store.reset_prefix_cache();
        self.adapter = adapter;
        self.policy_version = version;
        self.stats.adapter_swaps += 1;
        Ok(())
    }

    /// Forget cached KV blocks and encoder outputs (e.g. after a weight
    /// update).
    pub fn reset_caches(&mut self) {
        self.store.reset_prefix_cache();
        self.encoder.clear();
    }

    /// Run one step and return its events. Request failures (a failed
    /// forward, a request that cannot fit the pool) come back as
    /// [`Event::Error`]; `Err` means the engine's own state is broken.
    pub fn step(&mut self) -> Result<Vec<Output>> {
        let mut out = Vec::new();
        let t0 = Instant::now();
        let sched = self.schedule()?;
        self.stats.time.schedule_us += t0.elapsed().as_micros() as u64;
        let mut gone = vec![false; self.running.len()];
        if sched.plan.is_empty() {
            let preempted = sched.preempted.iter().any(|&p| p);
            if !preempted
                && self.running.is_empty()
                && let Some(s) = self.waiting.pop_front()
            {
                let msg = format!("request {:?} does not fit the KV pool", s.id);
                out.push(Output { id: s.id, event: Event::Error(Error::capacity(msg)) });
            }
        } else {
            self.stats.steps += 1;
            self.stats.forward_tokens += sched.plan.iter().map(|p| p.1 as u64).sum::<u64>();
            match self.run(&sched) {
                Ok(rows) => {
                    let t = Instant::now();
                    self.advance(&sched, &rows, &mut gone, &mut out)?;
                    self.stats.time.sample_us += t.elapsed().as_micros() as u64;
                }
                Err(e) => {
                    for &(i, _) in &sched.plan {
                        let s = &mut self.running[i];
                        if let Some(kv) = s.kv.take() {
                            self.store.remove_seq(kv)?;
                        }
                        gone[i] = true;
                        out.push(Output { id: s.id, event: Event::Error(replicate(&e)) });
                    }
                }
            }
        }
        let old = std::mem::take(&mut self.running);
        let mut victims = Vec::new();
        for (i, s) in old.into_iter().enumerate() {
            if sched.preempted.get(i).copied().unwrap_or(false) {
                victims.push(s);
            } else if !gone[i] {
                self.running.push(s);
            }
        }
        for s in victims.into_iter().rev() {
            self.waiting.push_front(s);
        }
        Ok(out)
    }

    fn preempt(&mut self, i: usize) -> Result<()> {
        let s = &mut self.running[i];
        if let Some(kv) = s.kv
            && !self.cfg.has(Flaw::LeakOnPreempt)
        {
            self.store.remove_seq(kv)?;
        }
        s.reset();
        self.stats.preemptions += 1;
        Ok(())
    }

    fn schedule(&mut self) -> Result<Schedule> {
        let bs = self.store.block_size();
        let enc_budget = self.cfg.max_encoder_tokens;
        let mut budget = self.cfg.max_batched_tokens;
        let mut encode = EncodePlan::default();
        let mut plan = Vec::new();
        let mut planned_blocks = 0;
        let n_run = self.running.len();
        let (mut planned, mut preempted) = (vec![false; n_run], vec![false; n_run]);

        let (decodes, prefills): (Vec<usize>, Vec<usize>) = (0..n_run).partition(|&i| self.running[i].remaining() == 1);
        for i in decodes.into_iter().chain(prefills) {
            if budget == 0 {
                break;
            }
            if preempted[i] {
                continue;
            }
            let s = &mut self.running[i];
            let (start, kv) = (s.computed, s.kv.expect("running requests hold kv"));
            let want = (start, s.remaining().min(budget));
            let (mut n, _) =
                media_cut(s, &mut self.encoder, &encode, want, enc_budget, &mut self.stats.encode_cache_hits);
            if n == 0 {
                continue;
            }
            let need = loop {
                let avail = self.store.num_available().saturating_sub(planned_blocks);
                let need = self.store.blocks_to_grow(kv, n)?;
                if need <= avail {
                    break Some(need);
                }
                let fit = ((self.store.blocks(kv)?.len() + avail) * bs).saturating_sub(start).min(n);
                if fit > 0 {
                    n = fit;
                    continue;
                }
                let victim = (0..n_run).rev().find(|&j| j != i && !planned[j] && !preempted[j]).unwrap_or(i);
                self.preempt(victim)?;
                preempted[victim] = true;
                if victim == i {
                    break None;
                }
            };
            let Some(need) = need else { continue };
            let s = &mut self.running[i];
            let (_, new) =
                media_cut(s, &mut self.encoder, &encode, (start, n), enc_budget, &mut self.stats.encode_cache_hits);
            encode.add(s, &new);
            planned_blocks += need;
            budget -= n;
            planned[i] = true;
            plan.push((i, n));
        }

        if preempted.iter().any(|&p| p) {
            return Ok(Schedule { plan, encode, preempted });
        }
        let with_media = !self.cfg.has(Flaw::PrefixIgnoresMedia);
        let mut w = 0;
        while w < self.waiting.len() && budget > 0 && self.running.len() < self.cfg.max_num_seqs {
            let s = &mut self.waiting[w];
            let mut hit = PrefixHit::default();
            if self.cfg.prefix_caching {
                s.extend_hashes(bs, with_media);
                // Leave at least the last token to compute: it yields the logits.
                let cap = ((s.tokens.len() - 1) / bs).min(s.hashes.len());
                hit = self.store.prefix_hit(&s.hashes[..cap]);
                // Wait for a running request that is computing our next block.
                if hit.blocks < cap {
                    let next = s.hashes[hit.blocks];
                    let pending =
                        |r: &Seq<B>| r.kv.is_some() && r.hashes.iter().skip(r.computed / bs).any(|h| *h == next);
                    if self.running.iter().any(pending) {
                        w += 1;
                        continue;
                    }
                }
            }
            let hit_len = hit.blocks * bs;
            let want = (hit_len, (s.tokens.len() - hit_len).min(budget));
            let (n, _) = media_cut(s, &mut self.encoder, &encode, want, enc_budget, &mut self.stats.encode_cache_hits);
            let avail = self.store.num_available().saturating_sub(planned_blocks + hit.evictable);
            let n = n.min(((hit.blocks + avail) * bs).saturating_sub(hit_len));
            if n == 0 {
                break;
            }
            let (_, new) =
                media_cut(s, &mut self.encoder, &encode, (hit_len, n), enc_budget, &mut self.stats.encode_cache_hits);
            let mut s = self.waiting.remove(w).expect("index in range");
            let (kv, len) = if self.cfg.prefix_caching {
                self.store.add_seq_cached(&s.hashes[..hit.blocks])?
            } else {
                (self.store.add_seq(), 0)
            };
            if len != hit_len {
                return Err(Error::invalid(format!("prefix hit of {hit_len} tokens admitted {len}")));
            }
            encode.add(&s, &new);
            s.kv = Some(kv);
            s.computed = len;
            if s.cached.is_none() {
                s.cached = Some(len);
                self.stats.cached_tokens += len as u64;
            }
            planned_blocks += (hit_len + n).div_ceil(bs) - hit.blocks;
            budget -= n;
            self.running.push(s);
            plan.push((self.running.len() - 1, n));
        }
        Ok(Schedule { plan, encode, preempted })
    }

    /// Encode, forward and read back the logits rows of a scheduled step.
    fn run(&mut self, sched: &Schedule) -> Result<Vec<Option<Vec<f32>>>> {
        if !sched.encode.order.is_empty() {
            let t = Instant::now();
            let inputs: Vec<&MediaInput> = sched.encode.order.iter().map(|(_, x)| &**x).collect();
            let embeds = self.model.encode_media(&inputs)?;
            let ts: Vec<&B::Tensor> =
                embeds.iter().flat_map(|e| std::iter::once(&e.embeds).chain(&e.extra)).map(|t| t.inner()).collect();
            B::eval(&ts)?;
            self.stats.time.encode_us += t.elapsed().as_micros() as u64;
            if embeds.len() != inputs.len() {
                return Err(Error::invalid(format!("{} media encoded into {}", inputs.len(), embeds.len())));
            }
            self.stats.media_encoded += embeds.len() as u64;
            let fresh: HashMap<MediaHash, Arc<MediaEmbedding<B>>> =
                sched.encode.order.iter().zip(embeds).map(|((h, _), e)| (*h, Arc::new(e))).collect();
            for (h, e) in &fresh {
                self.encoder.insert(*h, e.clone());
            }
            for &(i, n) in &sched.plan {
                let s = &mut self.running[i];
                let (a, b) = (s.computed, s.computed + n);
                for sp in s.layout.spans.iter().filter(|sp| sp.start < b && sp.start + sp.len > a) {
                    if s.embeds[sp.media].is_none() {
                        s.embeds[sp.media] = fresh.get(&s.media_hashes[sp.media]).cloned();
                    }
                }
            }
        }

        // Each chunk's spans index a compact list of the embeddings it uses.
        let t_build = Instant::now();
        let running = &self.running;
        let mut layouts = Vec::with_capacity(sched.plan.len());
        let mut refs: Vec<Vec<&MediaEmbedding<B>>> = Vec::with_capacity(sched.plan.len());
        for &(i, n) in &sched.plan {
            let s = &running[i];
            let mut layout = s.layout.slice(s.computed, s.computed + n)?;
            let mut used: Vec<usize> = Vec::new();
            for sp in &mut layout.spans {
                sp.media = used.iter().position(|&m| m == sp.media).unwrap_or_else(|| {
                    used.push(sp.media);
                    used.len() - 1
                });
            }
            let media = used
                .iter()
                .map(|&m| s.embeds[m].as_deref().ok_or_else(|| Error::invalid(format!("media {m} not encoded"))))
                .collect::<Result<_>>()?;
            layouts.push(layout);
            refs.push(media);
        }
        let chunks: Vec<SeqChunk<'_, B>> = sched
            .plan
            .iter()
            .zip(layouts.iter().zip(&refs))
            .map(|(&(i, n), (layout, media))| {
                let s = &running[i];
                let end = s.computed + n;
                let logits = if end == s.tokens.len() { LogitsRows::Last } else { LogitsRows::None };
                SeqChunk { tokens: &s.tokens[s.computed..end], layout, media, logits }
            })
            .collect();
        let seqs: Vec<SeqId> =
            sched.plan.iter().map(|&(i, _)| running[i].kv.expect("planned requests hold kv")).collect();
        // Base-weight requests ride in the same forward with the adapter
        // masked off on their rows.
        let base = |&(i, _): &(usize, usize)| running[i].weights == Weights::Base;
        let masked;
        let adapter: Option<&dyn Adapter<B>> = match self.adapter.as_deref() {
            Some(_) if sched.plan.iter().all(base) => None,
            Some(a) if sched.plan.iter().any(base) => {
                let rows: Vec<bool> = sched.plan.iter().flat_map(|p| std::iter::repeat_n(!base(p), p.1)).collect();
                masked = RowMasked::new(a, &rows);
                Some(&masked)
            }
            a => a,
        };
        let logits = forward_step(&*self.model, &mut self.store, &seqs, &chunks, adapter)?;
        let t_eval = Instant::now();
        self.stats.time.build_us += (t_eval - t_build).as_micros() as u64;

        // Every sampled row as one f32 matrix, evaluated with this step's KV
        // writes and read back in one copy (a per-row cast would cost lazy
        // backends one more device round trip per request).
        let vocab = self.vocab;
        let picked = logits
            .iter()
            .flatten()
            .map(|t| match t.numel() == vocab {
                true => t.reshape(&[1, vocab]),
                false => Err(Error::shape(format!("logits {:?} for vocab {vocab}", t.shape()))),
            })
            .collect::<Result<Vec<_>>>()?;
        let host = match picked.is_empty() {
            true => None,
            false => Some(Tensor::concat(&picked.iter().collect::<Vec<_>>(), 0)?.cast(DType::F32)?),
        };
        let mut ts: Vec<&B::Tensor> = self.store.pools().map(|t| t.inner()).collect();
        ts.extend(host.iter().map(|t| t.inner()));
        B::eval(&ts)?;
        let flat = host.map(|t| t.to_vec_f32()).transpose()?.unwrap_or_default();
        let mut split = flat.chunks_exact(vocab);
        let rows = logits.iter().map(|l| l.as_ref().and_then(|_| split.next()).map(<[f32]>::to_vec)).collect();
        self.stats.time.eval_us += t_eval.elapsed().as_micros() as u64;
        Ok(rows)
    }

    /// Commit a step's progress: cache full blocks, release media no longer
    /// needed, sample, and finish requests.
    fn advance(
        &mut self,
        sched: &Schedule,
        rows: &[Option<Vec<f32>>],
        gone: &mut [bool],
        out: &mut Vec<Output>,
    ) -> Result<()> {
        let bs = self.store.block_size();
        let with_media = !self.cfg.has(Flaw::PrefixIgnoresMedia);
        let by_slot = self.cfg.has(Flaw::RngBySlot);
        let jobs: Vec<_> = sched
            .plan
            .iter()
            .zip(rows)
            .enumerate()
            .filter_map(|(k, (&(i, _), row))| {
                let s = &self.running[i];
                let draw = if by_slot { k } else { s.generated() };
                row.as_deref().map(|row| (row, &s.sampling, s.generated(), (s.seed, draw as u64)))
            })
            .collect();
        let (eos, never, version) = (&self.eos[..], &self.never[..], self.policy_version);
        let pick = |&(row, p, generated, rng): &(&[f32], &SamplingParams, usize, (u64, u64))| {
            sample(row, p, (eos, never), generated, rng)
        };
        // Rows are independent; a draw depends only on its own row and stream.
        let mut picks = match jobs.len() {
            0 | 1 => jobs.iter().map(pick).collect::<Vec<_>>(),
            _ => jobs.par_iter().map(pick).collect(),
        }
        .into_iter();
        for (&(i, n), row) in sched.plan.iter().zip(rows) {
            let s = &mut self.running[i];
            let kv = s.kv.expect("planned requests hold kv");
            s.computed += n;
            for (e, &end) in s.embeds.iter_mut().zip(&s.media_end) {
                if s.computed >= end {
                    *e = None;
                }
            }
            if self.cfg.prefix_caching {
                s.extend_hashes(bs, with_media);
                self.store.cache_blocks(kv, &s.hashes)?;
            }
            if row.is_none() {
                continue;
            }
            let event = match picks.next().expect("one pick per sampled row") {
                Ok(x) => {
                    s.tokens.push(x.token);
                    s.layout.push_text(1);
                    self.stats.generated_tokens += 1;
                    out.push(Output {
                        id: s.id,
                        event: Event::Token(TokenOutput {
                            id: x.token,
                            logprob: x.logprob,
                            top: x.top,
                            policy_version: if s.weights == Weights::Base { 0 } else { version },
                        }),
                    });
                    match finish_reason(s, &self.eos, self.max_model_len) {
                        Some(reason) => Event::Finished { reason, usage: s.usage() },
                        None => continue,
                    }
                }
                Err(e) => Event::Error(e),
            };
            self.store.remove_seq(kv)?;
            s.kv = None;
            gone[i] = true;
            out.push(Output { id: s.id, event });
        }
        Ok(())
    }
}
