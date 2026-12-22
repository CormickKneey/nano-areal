//! Engine conformance: continuous batching must not change any request's
//! output, and must give back every KV block.
//!
//! Each fixture prompt (with its real media) gets an *oracle*: a solo greedy
//! decode on a [`DenseStore`], one prefill then one token per step. The
//! engine then serves the same requests in scenarios that stress its
//! scheduler, and each request's tokens must equal its oracle's (logprobs:
//! the oracle's `log_softmax`):
//!
//! * `solo` — one request per engine, pool exactly its size.
//! * `concurrent` — staggered arrivals, a waiting queue, prefill chunks that
//!   split media spans and run beside decodes, and an encoder budget smaller
//!   than one image (media deferred to later steps).
//! * `preempt` — a pool barely larger than the largest request: requests are
//!   preempted and recomputed (with and without the prefix cache).
//! * `prefix` — repeats hit the prefix cache and still match; the same
//!   tokens with *other pixels* must not reuse KV past the first media token
//!   and must match their own oracle.
//! * `group` — four identical media requests at once: the media is encoded
//!   once (through the prefix cache, or deduplicated within a step).
//! * `abort` — aborting mid-prefill, mid-decode and while waiting.
//! * `sampling` (exact only) — seeded sampled requests produce the same
//!   tokens and logprobs alone and in a crowd.
//!
//! After every scenario no block may stay referenced. With `exact` (a
//! batch-invariant backend such as the reference) outputs must be
//! bit-identical; otherwise a token may differ only where the oracle's top-2
//! margin is within the fixture's logits tolerance, and the comparison of that
//! request stops there.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::Arc;

use archon_core::{
    Backend, Error, HostTensor, KvStore, LogitsRows, MediaEmbedding, MediaInput, MediaMeta, Model, Result,
    SafetensorsStore, SeqChunk, forward_step,
};
use archon_engine::sampling::log_softmax_at;
use archon_engine::{
    Engine, EngineConfig, Event, FinishReason, MediaItem, Output, Request, RequestId, SamplingParams, TokenOutput,
    Usage,
};
use archon_nn::DenseStore;

use crate::model::{FixtureTol, load_fixture, read_f32, read_i32};
use crate::{Report, Tol};

/// Tokens per KV block in every scenario: small, so prompts span many blocks
/// and chunks straddle them.
pub const BLOCK: usize = 4;
const STEP_LIMIT: usize = 20_000;
const EXACT: Tol = Tol { atol: 0.0, rtol: 0.0 };

#[derive(Clone, Debug)]
pub struct Settings {
    /// Outputs must equal the oracle bit for bit (and run `sampling`).
    pub exact: bool,
    /// Tokens generated per request.
    pub max_new: usize,
    /// Starting configuration; scenarios set the pool, block size and
    /// budgets.
    pub base: EngineConfig,
}

impl Settings {
    pub fn new(exact: bool) -> Self {
        Self { exact, max_new: 6, base: EngineConfig::default() }
    }
}

struct Case {
    name: String,
    prompt: Vec<u32>,
    media: Vec<MediaItem>,
    /// First placeholder token.
    media_start: Option<usize>,
    oracle: Oracle,
}

struct Oracle {
    tokens: Vec<u32>,
    /// The logits row each token was chosen from.
    logits: Vec<Vec<f32>>,
}

#[derive(Default)]
struct Got {
    tokens: Vec<TokenOutput>,
    end: Option<std::result::Result<(FinishReason, Usage), String>>,
}

type Outputs = HashMap<RequestId, Got>;

fn record(got: &mut Outputs, o: Output) {
    let g = got.entry(o.id).or_default();
    if g.end.is_some() {
        g.end = Some(Err(format!("event after the last one: {:?}", o.event)));
        return;
    }
    match o.event {
        Event::Token(t) => g.tokens.push(t),
        Event::Finished { reason, usage } => g.end = Some(Ok((reason, usage))),
        Event::Error(e) => g.end = Some(Err(e.to_string())),
    }
}

fn cached_tokens(got: &Outputs, id: RequestId) -> Option<usize> {
    match got.get(&id)?.end {
        Some(Ok((_, usage))) => Some(usage.cached_tokens),
        _ => None,
    }
}

/// Lowest id among the maxima (as the engine's greedy sampler).
fn argmax(row: &[f32]) -> u32 {
    row.iter().enumerate().fold(0, |b, (j, &v)| if v > row[b] { j } else { b }) as u32
}

fn oracle<B: Backend>(model: &dyn Model<B>, prompt: &[u32], media: &[MediaItem], max_new: usize) -> Result<Oracle> {
    let metas: Vec<MediaMeta> = media.iter().map(|m| m.input.meta).collect();
    let mut layout = model.layout(prompt, &metas)?;
    let embeds = model.encode_media(&media.iter().map(|m| &*m.input).collect::<Vec<_>>())?;
    let refs: Vec<&MediaEmbedding<B>> = embeds.iter().collect();
    let mut store = DenseStore::<B>::new(model.spec().num_layers);
    let seq = store.add_seq();
    let mut tokens = prompt.to_vec();
    let mut out = Oracle { tokens: Vec::new(), logits: Vec::new() };
    let mut start = 0;
    for _ in 0..max_new {
        let l = layout.slice(start, tokens.len())?;
        let chunk = SeqChunk { tokens: &tokens[start..], layout: &l, media: &refs, logits: LogitsRows::Last };
        let row = forward_step(model, &mut store, &[seq], &[chunk], None)?.pop().flatten();
        let row = row.ok_or_else(|| Error::invalid("oracle step returned no logits"))?.to_vec_f32()?;
        let t = argmax(&row);
        start = tokens.len();
        tokens.push(t);
        layout.push_text(1);
        out.tokens.push(t);
        out.logits.push(row);
    }
    Ok(out)
}

fn greedy(max_new: usize) -> SamplingParams {
    SamplingParams { ignore_eos: true, logprobs: 2, ..SamplingParams::greedy(max_new) }
}

fn request(c: &Case, sampling: &SamplingParams) -> Request {
    Request::new(c.prompt.clone(), c.media.clone(), sampling.clone())
}

fn step<B: Backend>(engine: &mut Engine<B>, got: &mut Outputs) -> Result<()> {
    for o in engine.step()? {
        record(got, o);
    }
    Ok(())
}

/// Serve `arrivals` (`(step, id, request)`) to completion.
fn run<B: Backend>(engine: &mut Engine<B>, mut arrivals: Vec<(usize, RequestId, Request)>) -> Result<Outputs> {
    arrivals.sort_by_key(|a| a.0);
    let mut arrivals = VecDeque::from(arrivals);
    let mut got = Outputs::new();
    let mut n = 0;
    while engine.has_work() || !arrivals.is_empty() {
        while arrivals.front().is_some_and(|a| a.0 <= n) {
            let (_, id, req) = arrivals.pop_front().expect("front exists");
            if let Err(e) = engine.add_request(id, req) {
                got.entry(id).or_default().end = Some(Err(e.to_string()));
            }
        }
        step(engine, &mut got)?;
        n += 1;
        if n > STEP_LIMIT {
            return Err(Error::invalid(format!("engine still busy after {STEP_LIMIT} steps")));
        }
    }
    Ok(got)
}

struct Checker {
    exact: bool,
    /// Logits tolerance (`EXACT` in exact mode).
    tol: Tol,
    report: Report,
}

impl Checker {
    fn expect(&mut self, name: String, ok: bool, why: impl FnOnce() -> String) {
        if ok { self.report.pass(name, 0.0, EXACT) } else { self.report.fail(name, f32::INFINITY, EXACT, why()) }
    }

    /// `got` is `want`'s greedy continuation of a `prompt_len`-token prompt.
    fn output(&mut self, name: String, got: Option<&Got>, want: &Oracle, prompt_len: usize) {
        let fail = |c: &mut Self, why: String| c.report.fail(name.clone(), f32::INFINITY, EXACT, why);
        let Some(g) = got else { return fail(self, "no events".into()) };
        let (reason, usage) = match &g.end {
            None => return fail(self, "never finished".into()),
            Some(Err(e)) => return fail(self, e.clone()),
            Some(Ok(end)) => *end,
        };
        let (mut lp_got, mut lp_want) = (Vec::new(), Vec::new());
        let mut tied = false;
        for (k, (t, &w)) in g.tokens.iter().zip(&want.tokens).enumerate() {
            let row = &want.logits[k];
            if t.id != w {
                let a = row[w as usize];
                let b = row.get(t.id as usize).copied().unwrap_or(f32::NEG_INFINITY);
                let bound = 2.0 * (self.tol.atol + self.tol.rtol * a.abs().max(b.abs()));
                if self.exact || a - b > bound {
                    return fail(self, format!("token {k}: {} vs oracle {w} (oracle margin {})", t.id, a - b));
                }
                tied = true;
                break;
            }
            lp_got.push(t.logprob);
            lp_want.push(log_softmax_at(row, 1.0, w as usize));
        }
        let n = want.tokens.len();
        let counts = usage.prompt_tokens == prompt_len && usage.completion_tokens == g.tokens.len();
        if !counts || (!tied && (g.tokens.len() != n || reason != FinishReason::Length)) {
            let len = g.tokens.len();
            return fail(self, format!("{len} tokens, {reason:?}, {usage:?}; want {n} of a {prompt_len}-token prompt"));
        }
        // log_softmax moves by at most twice the logits' error.
        let tol = Tol::new(2.0 * self.tol.atol, 2.0 * self.tol.rtol);
        self.report.compare(name, &lp_got, &lp_want, tol);
    }

    fn released<B: Backend>(&mut self, scenario: &str, engine: &Engine<B>) {
        let s = engine.stats();
        let ok = s.kv_blocks_used == 0 && s.running == 0 && s.waiting == 0;
        self.expect(format!("{scenario}: kv released"), ok, || {
            format!(
                "{} of {} blocks referenced, {} running, {} waiting",
                s.kv_blocks_used, s.kv_blocks_total, s.running, s.waiting
            )
        });
    }
}

struct Suite<'a, B: Backend> {
    model: Arc<dyn Model<B>>,
    cases: Vec<Case>,
    settings: &'a Settings,
    ck: Checker,
}

impl<B: Backend> Suite<'_, B> {
    fn engine(&self, edit: impl FnOnce(&mut EngineConfig)) -> Result<Engine<B>> {
        let mut cfg = self.settings.base.clone();
        cfg.block_size = BLOCK;
        cfg.num_blocks = Some(self.roomy());
        cfg.max_model_len = None;
        edit(&mut cfg);
        Engine::new(self.model.clone(), cfg)
    }

    fn blocks(&self, c: &Case) -> usize {
        (c.prompt.len() + self.settings.max_new).div_ceil(BLOCK)
    }

    /// Room for every case at once.
    fn roomy(&self) -> usize {
        self.cases.iter().map(|c| self.blocks(c)).sum::<usize>() + 4
    }

    /// Every case at step 0 as ids `id0..`.
    fn all(&self, sampling: &SamplingParams, id0: u64) -> Vec<(usize, RequestId, Request)> {
        self.cases.iter().enumerate().map(|(i, c)| (0, RequestId(id0 + i as u64), request(c, sampling))).collect()
    }

    fn outputs(&mut self, scenario: &str, got: &Outputs, id0: u64) {
        for (i, c) in self.cases.iter().enumerate() {
            let name = format!("{scenario}: {}", c.name);
            self.ck.output(name, got.get(&RequestId(id0 + i as u64)), &c.oracle, c.prompt.len());
        }
    }

    fn solo(&mut self) -> Result<()> {
        let sampling = greedy(self.settings.max_new);
        for i in 0..self.cases.len() {
            let blocks = self.blocks(&self.cases[i]);
            let mut e = self.engine(|cfg| cfg.num_blocks = Some(blocks))?;
            let got = run(&mut e, vec![(0, RequestId(0), request(&self.cases[i], &sampling))])?;
            let c = &self.cases[i];
            self.ck.output(format!("solo: {}", c.name), got.get(&RequestId(0)), &c.oracle, c.prompt.len());
            self.ck.released(&format!("solo {}", c.name), &e);
        }
        Ok(())
    }

    fn concurrent(&mut self) -> Result<()> {
        let mut e = self.engine(|cfg| {
            cfg.max_batched_tokens = 16;
            cfg.max_encoder_tokens = 8;
            cfg.max_num_seqs = 3;
        })?;
        let mut arrivals = self.all(&greedy(self.settings.max_new), 0);
        for (i, a) in arrivals.iter_mut().enumerate() {
            a.0 = i / 2;
        }
        let got = run(&mut e, arrivals)?;
        self.outputs("concurrent", &got, 0);
        self.ck.released("concurrent", &e);
        Ok(())
    }

    fn preempt(&mut self) -> Result<()> {
        let tight = self.cases.iter().map(|c| self.blocks(c)).max().unwrap_or(1) + 1;
        for prefix in [true, false] {
            let scenario = if prefix { "preempt" } else { "preempt (no prefix cache)" };
            let mut e = self.engine(|cfg| {
                cfg.num_blocks = Some(tight);
                cfg.max_batched_tokens = 16;
                cfg.prefix_caching = prefix;
            })?;
            let got = run(&mut e, self.all(&greedy(self.settings.max_new), 0))?;
            self.outputs(scenario, &got, 0);
            let n = e.stats().preemptions;
            self.ck.expect(format!("{scenario}: preempted"), n > 0, || "no request was preempted".into());
            self.ck.released(scenario, &e);
        }
        Ok(())
    }

    fn prefix(&mut self) -> Result<()> {
        let sampling = greedy(self.settings.max_new);
        // Twice the room: repeats allocate from free blocks, never evict.
        let room = 2 * self.roomy();
        let mut e = self.engine(|cfg| cfg.num_blocks = Some(room))?;
        let got = run(&mut e, self.all(&sampling, 0))?;
        self.outputs("prefix: first", &got, 0);
        let got = run(&mut e, self.all(&sampling, 100))?;
        self.outputs("prefix: repeat", &got, 100);
        for (i, c) in self.cases.iter().enumerate() {
            let want = (c.prompt.len() - 1) / BLOCK * BLOCK;
            let cached = cached_tokens(&got, RequestId(100 + i as u64));
            let why = || format!("{cached:?} cached tokens, want {want}");
            self.ck.expect(format!("prefix: repeat {} hit", c.name), cached == Some(want), why);
        }
        self.ck.released("prefix", &e);

        // Same token ids, other pixels: KV is reused only before the media.
        for i in 0..self.cases.len() {
            let Some(start) = self.cases[i].media_start else { continue };
            let c = &self.cases[i];
            let media = c
                .media
                .iter()
                .map(|m| {
                    let data = m.input.data.data.iter().map(|v| v * 0.5 + 0.1).collect();
                    let data = HostTensor::new(m.input.data.shape.clone(), data)?;
                    Ok(MediaItem::new(MediaInput { meta: m.input.meta, data }))
                })
                .collect::<Result<Vec<_>>>()?;
            let want = oracle(self.model.as_ref(), &c.prompt, &media, self.settings.max_new)?;
            let id = RequestId(200 + i as u64);
            let got = run(&mut e, vec![(0, id, Request::new(c.prompt.clone(), media, sampling.clone()))])?;
            let name = format!("prefix: other pixels {}", c.name);
            self.ck.output(name.clone(), got.get(&id), &want, c.prompt.len());
            let cached = cached_tokens(&got, id);
            let ok = cached.is_some_and(|n| n <= start / BLOCK * BLOCK);
            self.ck.expect(format!("{name} hit"), ok, || {
                format!("{cached:?} cached tokens but the media starts at token {start}")
            });
        }
        self.ck.released("prefix: other pixels", &e);
        Ok(())
    }

    fn group(&mut self) -> Result<()> {
        let Some(ci) = self.cases.iter().position(|c| !c.media.is_empty()) else { return Ok(()) };
        let distinct = self.cases[ci].media.iter().map(|m| m.hash).collect::<HashSet<_>>().len() as u64;
        let sampling = greedy(self.settings.max_new);
        let (blocks, prompt) = (self.blocks(&self.cases[ci]), self.cases[ci].prompt.len());
        for caches in [true, false] {
            let scenario = if caches { "group" } else { "group (no caches)" };
            let mut e = self.engine(|cfg| {
                cfg.num_blocks = Some(4 * blocks + 1);
                cfg.max_batched_tokens = 4 * prompt;
                if !caches {
                    cfg.prefix_caching = false;
                    cfg.encoder_cache_bytes = 0;
                }
            })?;
            let arrivals = (0..4).map(|i| (0, RequestId(i), request(&self.cases[ci], &sampling))).collect();
            let got = run(&mut e, arrivals)?;
            let c = &self.cases[ci];
            for i in 0..4 {
                self.ck.output(format!("{scenario}: {} #{i}", c.name), got.get(&RequestId(i)), &c.oracle, prompt);
            }
            let encoded = e.stats().media_encoded;
            self.ck.expect(format!("{scenario}: encoded once"), encoded == distinct, || {
                format!("{encoded} encodes of {distinct} distinct items")
            });
            if caches {
                let hits = (1..4).filter(|&i| cached_tokens(&got, RequestId(i)).is_some_and(|n| n > 0)).count();
                self.ck.expect(format!("{scenario}: shared prefix"), hits == 3, || format!("{hits} of 3 copies hit"));
            }
            self.ck.released(scenario, &e);
        }
        Ok(())
    }

    fn abort(&mut self) -> Result<()> {
        let sampling = greedy(self.settings.max_new);
        let mut e = self.engine(|cfg| {
            cfg.max_batched_tokens = 8;
            cfg.max_num_seqs = 2;
        })?;
        let case = |i: usize| &self.cases[i % self.cases.len()];
        for i in 0..4 {
            e.add_request(RequestId(i as u64), request(case(i), &sampling))?;
        }
        let mut got = Outputs::new();
        // Request 0 is mid-prefill (its first 8 tokens); 1..=3 wait.
        step(&mut e, &mut got)?;
        let mut aborted: Vec<Output> = [0, 3].into_iter().filter_map(|i| e.abort(RequestId(i))).collect();
        let mut n = 0;
        while got.get(&RequestId(1)).is_none_or(|g| g.tokens.is_empty()) && n < STEP_LIMIT {
            step(&mut e, &mut got)?;
            n += 1;
        }
        aborted.extend(e.abort(RequestId(1)));
        let unknown = e.abort(RequestId(99));
        while e.has_work() && n < STEP_LIMIT {
            step(&mut e, &mut got)?;
            n += 1;
        }
        let ids: Vec<u64> = aborted.iter().map(|o| o.id.0).collect();
        let ok = unknown.is_none()
            && ids == [0, 3, 1]
            && aborted.iter().all(|o| matches!(o.event, Event::Finished { reason: FinishReason::Abort, .. }));
        self.ck.expect("abort: finish events".into(), ok, || format!("{aborted:?}; unknown id: {unknown:?}"));
        let quiet = !got.contains_key(&RequestId(0)) && !got.contains_key(&RequestId(3));
        let late = got.get(&RequestId(1)).is_some_and(|g| g.tokens.len() != 1 || g.end.is_some());
        self.ck.expect("abort: silent after abort".into(), quiet && !late, || "events after an abort".into());
        let c = case(2);
        self.ck.output("abort: survivor".into(), got.get(&RequestId(2)), &c.oracle, c.prompt.len());
        self.ck.released("abort", &e);
        Ok(())
    }

    /// Seeded sampled requests: the same tokens alone and in a crowd.
    fn sampling(&mut self) -> Result<()> {
        let max_new = self.settings.max_new;
        let params = |i: usize| SamplingParams {
            temperature: 0.9,
            top_p: 0.95,
            top_k: 50,
            seed: Some(7 + i as u64),
            max_tokens: max_new,
            ignore_eos: true,
            logprobs: 2,
            ..SamplingParams::default()
        };
        let mut alone = Vec::new();
        for i in 0..self.cases.len() {
            let blocks = self.blocks(&self.cases[i]);
            let mut e = self.engine(|cfg| cfg.num_blocks = Some(blocks))?;
            let mut got = run(&mut e, vec![(0, RequestId(0), request(&self.cases[i], &params(i)))])?;
            alone.push(got.remove(&RequestId(0)).unwrap_or_default());
        }
        let mut e = self.engine(|cfg| {
            cfg.max_batched_tokens = 16;
            cfg.max_num_seqs = 3;
        })?;
        let arrivals =
            (0..self.cases.len()).map(|i| (i / 2, RequestId(i as u64), request(&self.cases[i], &params(i)))).collect();
        let crowd = run(&mut e, arrivals)?;
        let flat = |g: &Got| -> Vec<f32> {
            let ids = g.tokens.iter().map(|t| t.id as f32);
            ids.chain(g.tokens.iter().map(|t| t.logprob)).collect()
        };
        for (i, a) in alone.iter().enumerate() {
            let name = format!("sampling: {}", self.cases[i].name);
            let together = crowd.get(&RequestId(i as u64));
            let full = |g: &Got| g.tokens.len() == max_new && matches!(g.end, Some(Ok(_)));
            match together {
                Some(t) if full(a) && full(t) => self.ck.report.compare(name, &flat(t), &flat(a), EXACT),
                _ => {
                    let len = |g: Option<&Got>| g.map(|g| (g.tokens.len(), g.end.clone()));
                    let why = format!("alone {:?}, in a crowd {:?}", len(Some(a)), len(together));
                    self.ck.report.fail(name, f32::INFINITY, EXACT, why);
                }
            }
        }
        self.ck.released("sampling", &e);
        Ok(())
    }
}

/// Run every scenario on the fixture in `dir`: its prompts and media, each
/// continued for `settings.max_new` greedy tokens.
pub fn check_fixture<B: Backend>(dir: impl AsRef<Path>, settings: &Settings) -> Result<Report> {
    let dir = dir.as_ref();
    let (manifest, model) = load_fixture::<B>(dir)?;
    manifest.verify(dir)?;
    let model: Arc<dyn Model<B>> = Arc::from(model);
    let mut cases = Vec::new();
    for spec in &manifest.cases {
        let store = SafetensorsStore::open(dir.join(&spec.file))?;
        let ids = read_i32(&store, "input_ids")?;
        let prompt: Vec<u32> = ids[..spec.prompt_len].iter().map(|&t| t as u32).collect();
        let media = spec
            .media
            .iter()
            .enumerate()
            .map(|(i, meta)| {
                let (shape, data) = read_f32(&store, &format!("media.{i}.pixels"))?;
                Ok(MediaItem::new(MediaInput { meta: *meta, data: HostTensor::new(shape, data)? }))
            })
            .collect::<Result<Vec<_>>>()?;
        let media_start = model.layout(&prompt, &spec.media)?.spans.first().map(|s| s.start);
        let oracle = oracle(model.as_ref(), &prompt, &media, settings.max_new)?;
        cases.push(Case { name: spec.name.clone(), prompt, media, media_start, oracle });
    }
    let tol = if settings.exact { EXACT } else { FixtureTol::for_manifest(&manifest).logits };
    let report = Report::new(format!("engine {} on {}", manifest.family, B::NAME));
    let ck = Checker { exact: settings.exact, tol, report };
    let mut suite = Suite { model, cases, settings, ck };
    suite.solo()?;
    suite.concurrent()?;
    suite.preempt()?;
    suite.prefix()?;
    suite.group()?;
    suite.abort()?;
    if settings.exact {
        suite.sampling()?;
    }
    Ok(suite.ck.report)
}
