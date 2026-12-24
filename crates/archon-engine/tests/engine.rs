use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use archon_core::{
    Adapter, DType, Error, HostTensor, KvStore, LogitsRows, MediaEmbedding, MediaInput, MediaMeta, Modality, Model,
    Result, SeqChunk, Tensor, forward_step,
};
use archon_engine::sampling::log_softmax_at;
use archon_engine::{
    Engine, EngineConfig, Event, FinishReason, MediaItem, Output, Request, RequestId, SamplingParams, TokenOutput,
    Usage, Weights,
};
use archon_models::LoadOptions;
use archon_nn::DenseStore;
use archon_reference::Reference;

type B = Reference;

const BLOCK: usize = 4;
const MAX_NEW: usize = 6;
const POOL_BLOCKS: usize = 64;
const PATCH_VALUES: usize = 384;

fn model() -> Arc<dyn Model<B>> {
    static MODEL: OnceLock<Arc<dyn Model<B>>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl");
            archon_models::load::<B>(dir, &LoadOptions { dtype: DType::F32 }).map(Arc::from).unwrap()
        })
        .clone()
}

fn config(edit: impl FnOnce(&mut EngineConfig)) -> EngineConfig {
    let mut cfg = EngineConfig {
        block_size: BLOCK,
        num_blocks: Some(POOL_BLOCKS),
        max_batched_tokens: 24,
        ..EngineConfig::default()
    };
    edit(&mut cfg);
    cfg
}

fn engine(edit: impl FnOnce(&mut EngineConfig)) -> Engine<B> {
    Engine::new(model(), config(edit)).unwrap()
}

fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams { ignore_eos: true, logprobs: 2, ..SamplingParams::greedy(max_tokens) }
}

fn text(seed: u32, len: u32) -> Vec<u32> {
    (1..=len).map(|t| (t * 37 + seed) % 490).collect()
}

fn image(h: usize, w: usize, phase: f32) -> MediaItem {
    let n = h * w * PATCH_VALUES;
    let data = (0..n).map(|k| (k as f32 * 0.013 + phase).sin()).collect();
    let meta = MediaMeta { modality: Modality::Image, grid: [1, h, w] };
    MediaItem::new(MediaInput { meta, data: HostTensor::new(vec![h * w, PATCH_VALUES], data).unwrap() })
}

fn media_prompt(seed: u32, lead: u32, items: &[MediaItem]) -> Vec<u32> {
    let m = model();
    let special = &m.spec().special;
    let mut prompt = text(seed, lead);
    for item in items {
        prompt.push(special.vision_start.unwrap());
        let n = m.media_tokens(&item.input.meta).unwrap();
        prompt.extend(std::iter::repeat_n(special.image.unwrap(), n));
        prompt.push(special.vision_end.unwrap());
        prompt.extend(text(seed + 1, 4));
    }
    prompt
}

fn text_request(seed: u32, len: u32) -> Request {
    Request::new(text(seed, len), Vec::new(), greedy(MAX_NEW))
}

fn media_request(seed: u32, lead: u32, items: Vec<MediaItem>) -> Request {
    Request::new(media_prompt(seed, lead, &items), items, greedy(MAX_NEW))
}

fn cases() -> Vec<Request> {
    vec![
        text_request(0, 13),
        text_request(1, 18),
        media_request(2, 3, vec![image(4, 4, 0.0)]),
        text_request(3, 9),
        media_request(4, 5, vec![image(4, 4, 1.0), image(4, 8, 2.0)]),
    ]
}

fn blocks_for(r: &Request) -> usize {
    (r.prompt.len() + r.sampling.max_tokens).div_ceil(BLOCK)
}

fn argmax(row: &[f32], never: &[u32]) -> u32 {
    let allowed = |j: usize| !never.contains(&(j as u32));
    let first = (0..row.len()).find(|&j| allowed(j)).unwrap();
    (0..row.len()).filter(|&j| allowed(j)).fold(first, |b, j| if row[j] > row[b] { j } else { b }) as u32
}

fn placeholders() -> Vec<u32> {
    let m = model();
    [Modality::Image, Modality::Video, Modality::Audio]
        .into_iter()
        .filter_map(|x| m.spec().special.placeholder(x))
        .collect()
}

fn oracle(r: &Request, adapter: Option<&dyn Adapter<B>>) -> Vec<(u32, f32)> {
    greedy_decode(r, adapter, &placeholders())
}

fn greedy_decode(r: &Request, adapter: Option<&dyn Adapter<B>>, never: &[u32]) -> Vec<(u32, f32)> {
    let m = model();
    let metas: Vec<MediaMeta> = r.media.iter().map(|x| x.input.meta).collect();
    let mut layout = m.layout(&r.prompt, &metas).unwrap();
    let inputs: Vec<&MediaInput> = r.media.iter().map(|x| &*x.input).collect();
    let embeds = m.encode_media(&inputs).unwrap();
    let refs: Vec<&MediaEmbedding<B>> = embeds.iter().collect();
    let mut store = DenseStore::<B>::new(m.spec().num_layers);
    let seq = store.add_seq();
    let mut tokens = r.prompt.clone();
    let (mut start, mut out) = (0, Vec::new());
    for _ in 0..r.sampling.max_tokens {
        let l = layout.slice(start, tokens.len()).unwrap();
        let chunk = SeqChunk { tokens: &tokens[start..], layout: &l, media: &refs, logits: LogitsRows::Last };
        let row = forward_step(&*m, &mut store, &[seq], &[chunk], adapter).unwrap().pop().flatten().unwrap();
        let row = row.to_vec_f32().unwrap();
        let t = argmax(&row, never);
        out.push((t, log_softmax_at(&row, 1.0, t as usize)));
        start = tokens.len();
        tokens.push(t);
        layout.push_text(1);
    }
    out
}

#[derive(Debug, Default)]
struct Got {
    tokens: Vec<TokenOutput>,
    end: Option<std::result::Result<(FinishReason, Usage), String>>,
}

impl Got {
    fn picks(&self) -> Vec<(u32, f32)> {
        self.tokens.iter().map(|t| (t.id, t.logprob)).collect()
    }

    fn ids(&self) -> Vec<u32> {
        self.tokens.iter().map(|t| t.id).collect()
    }

    fn finished(&self) -> (FinishReason, Usage) {
        match &self.end {
            Some(Ok(end)) => *end,
            other => panic!("request did not finish: {other:?}"),
        }
    }
}

type Outputs = HashMap<RequestId, Got>;

fn record(got: &mut Outputs, o: Output) {
    let g = got.entry(o.id).or_default();
    assert!(g.end.is_none(), "{:?} after the last event of {:?}", o.event, o.id);
    match o.event {
        Event::Token(t) => g.tokens.push(t),
        Event::Finished { reason, usage } => g.end = Some(Ok((reason, usage))),
        Event::Error(e) => g.end = Some(Err(e.to_string())),
    }
}

fn step(e: &mut Engine<B>, got: &mut Outputs) {
    for o in e.step().unwrap() {
        record(got, o);
    }
}

fn run(e: &mut Engine<B>, mut arrivals: Vec<(usize, RequestId, Request)>) -> Outputs {
    arrivals.sort_by_key(|a| a.0);
    let mut arrivals = VecDeque::from(arrivals);
    let mut got = Outputs::new();
    let mut n = 0;
    while e.has_work() || !arrivals.is_empty() {
        while arrivals.front().is_some_and(|a| a.0 <= n) {
            let (_, id, r) = arrivals.pop_front().unwrap();
            e.add_request(id, r).unwrap();
        }
        step(e, &mut got);
        n += 1;
        assert!(n < 20_000, "engine still busy after {n} steps");
    }
    got
}

fn all_at_once(requests: &[Request], id0: u64) -> Vec<(usize, RequestId, Request)> {
    requests.iter().enumerate().map(|(i, r)| (0, RequestId(id0 + i as u64), r.clone())).collect()
}

fn solo(r: &Request) -> Got {
    let mut e = engine(|_| {});
    run(&mut e, vec![(0, RequestId(0), r.clone())]).remove(&RequestId(0)).unwrap()
}

fn assert_matches_oracle(scenario: &str, got: Option<&Got>, r: &Request, want: &[(u32, f32)]) {
    let got = got.unwrap_or_else(|| panic!("{scenario}: no events"));
    assert_eq!(got.picks(), want, "{scenario}");
    let (reason, usage) = got.finished();
    assert_eq!(reason, FinishReason::Length, "{scenario}");
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (r.prompt.len(), want.len()), "{scenario}");
}

fn assert_released(scenario: &str, e: &Engine<B>) {
    let s = e.stats();
    assert!(!e.has_work(), "{scenario}");
    assert_eq!((s.kv_blocks_used, s.running, s.waiting), (0, 0, 0), "{scenario}: {s:?}");
}

fn cached(got: &Outputs, id: u64) -> usize {
    got[&RequestId(id)].finished().1.cached_tokens
}

struct ConstantDelta {
    sites: Vec<usize>,
    value: f64,
}

impl ConstantDelta {
    fn new(value: f64) -> Self {
        Self { sites: model().adapter_sites().iter().map(|s| s.d_out).collect(), value }
    }
}

impl Adapter<B> for ConstantDelta {
    fn num_sites(&self) -> usize {
        self.sites.len()
    }

    fn delta(&self, site: usize, x: &Tensor<B>) -> Result<Option<Tensor<B>>> {
        let mut shape = x.shape();
        *shape.last_mut().unwrap() = self.sites[site];
        Tensor::full(&shape, self.value, x.dtype()).map(Some)
    }
}

struct WrongSites;

impl Adapter<B> for WrongSites {
    fn num_sites(&self) -> usize {
        1
    }

    fn delta(&self, _: usize, _: &Tensor<B>) -> Result<Option<Tensor<B>>> {
        Ok(None)
    }
}

fn message(e: Error) -> String {
    match e {
        Error::Invalid(m) | Error::Config(m) => m,
        other => panic!("unexpected error kind: {other:?}"),
    }
}

#[test]
fn new_rejects_zero_sized_configs_and_out_of_vocab_extra_eos() {
    let zero: [fn(&mut EngineConfig); 3] = [|c| c.block_size = 0, |c| c.max_num_seqs = 0, |c| c.max_batched_tokens = 0];
    for edit in zero {
        assert!(matches!(Engine::new(model(), config(edit)), Err(Error::Config(_))));
    }
    let err = Engine::new(model(), config(|c| c.extra_eos = vec![3, 512])).err().unwrap();
    assert!(matches!(&err, Error::Config(_)), "{err:?}");
    assert_eq!(message(err), "extra eos 512 outside vocab 512");
}

#[test]
fn info_reports_the_model_and_its_kv_pool() {
    let spec_eos = model().spec().special.eos.clone();
    let e = engine(|c| c.extra_eos = vec![7, 7, 511]);
    let info = e.info();
    assert_eq!(info.model_type, "qwen3_vl");
    assert_eq!(info.vocab_size, 512);
    assert_eq!((info.block_size, info.num_blocks), (BLOCK, POOL_BLOCKS));
    assert_eq!(info.max_model_len, BLOCK * POOL_BLOCKS);
    let mut want = spec_eos;
    for t in [7, 511] {
        if !want.contains(&t) {
            want.push(t);
        }
    }
    assert_eq!(info.eos, want);
    assert_eq!(e.config().extra_eos, [7, 7, 511]);
    assert_eq!(e.model().spec().vocab_size, 512);
    assert_eq!(engine(|c| c.max_model_len = Some(100)).info().max_model_len, 100);
    assert_eq!(engine(|c| c.max_model_len = Some(10_000)).info().max_model_len, BLOCK * POOL_BLOCKS);
    let s = e.stats();
    assert_eq!((s.kv_blocks_total, s.kv_blocks_used, s.steps, s.policy_version), (POOL_BLOCKS, 0, 0, 0));
}

#[test]
fn add_request_rejects_invalid_requests_and_keeps_serving() {
    let mut e = engine(|_| {});
    let len = BLOCK * POOL_BLOCKS;
    let image_without_media = {
        let r = media_request(0, 3, vec![image(4, 4, 0.0)]);
        Request::new(r.prompt, Vec::new(), greedy(2))
    };
    let cases = [
        (Request::new(Vec::new(), Vec::new(), greedy(2)), Some("empty prompt".to_string())),
        (Request::new(vec![1, 512], Vec::new(), greedy(2)), Some("prompt token 512 outside vocab 512".into())),
        (
            Request::new(vec![1], Vec::new(), SamplingParams { top_p: 0.0, ..greedy(2) }),
            Some("sampling: top_p 0 not in (0, 1]".into()),
        ),
        (
            Request::new(vec![1], Vec::new(), SamplingParams { stop_token_ids: vec![600], ..greedy(2) }),
            Some("sampling: token 600 outside vocab 512".into()),
        ),
        (
            Request::new(text(0, 10), Vec::new(), greedy(len - 9)),
            Some(format!("prompt 10 + max_tokens {} exceeds the model length {len}", len - 9)),
        ),
        (image_without_media, None),
    ];
    for (i, (r, want)) in cases.into_iter().enumerate() {
        let err = e.add_request(RequestId(i as u64), r).unwrap_err();
        if let Some(want) = want {
            assert_eq!(message(err), want);
        }
    }
    assert!(!e.has_work());
    assert_eq!(e.stats().prompt_tokens, 0);

    e.add_request(RequestId(0), Request::new(text(0, 10), Vec::new(), greedy(len - 10))).unwrap();
    assert!(e.abort(RequestId(0)).is_some());
    let r = text_request(0, 13);
    e.add_request(RequestId(1), r.clone()).unwrap();
    let dup = e.add_request(RequestId(1), r.clone()).unwrap_err();
    assert_eq!(message(dup), "request RequestId(1) is already live");
    let got = run(&mut e, Vec::new());
    assert_matches_oracle("after rejections", got.get(&RequestId(1)), &r, &oracle(&r, None));
    let again = run(&mut e, vec![(0, RequestId(1), r.clone())]);
    assert_eq!(again[&RequestId(1)].picks(), oracle(&r, None));
    assert_released("after rejections", &e);
}

#[test]
fn greedy_output_is_the_solo_dense_decode() {
    for (i, r) in cases().iter().enumerate() {
        let got = solo(r);
        assert_matches_oracle(&format!("case {i}"), Some(&got), r, &oracle(r, None));
        assert_eq!(got.finished().1.cached_tokens, 0);
        assert!(got.tokens.iter().all(|t| t.top.len() == 2 && t.top[0].0 == t.id && t.policy_version == 0));
    }
}

#[test]
fn output_is_independent_of_batch_composition_and_chunking() {
    let cases = cases();
    let want: Vec<_> = cases.iter().map(|r| oracle(r, None)).collect();
    for (budget, seqs) in [(5, 3), (16, 2), (64, 16)] {
        let mut e = engine(|c| {
            c.max_batched_tokens = budget;
            c.max_num_seqs = seqs;
            c.max_encoder_tokens = 8;
        });
        let mut arrivals = all_at_once(&cases, 0);
        for (i, a) in arrivals.iter_mut().enumerate() {
            a.0 = i / 2;
        }
        let got = run(&mut e, arrivals);
        for (i, r) in cases.iter().enumerate() {
            let scenario = format!("budget {budget}, {seqs} seqs: case {i}");
            assert_matches_oracle(&scenario, got.get(&RequestId(i as u64)), r, &want[i]);
        }
        assert_released("batched", &e);
    }
}

#[test]
fn output_is_independent_of_preemption() {
    let cases = cases();
    let tight = cases.iter().map(blocks_for).max().unwrap() + 1;
    for prefix_caching in [true, false] {
        let mut e = engine(|c| {
            c.num_blocks = Some(tight);
            c.max_batched_tokens = 16;
            c.prefix_caching = prefix_caching;
        });
        let got = run(&mut e, all_at_once(&cases, 0));
        for (i, r) in cases.iter().enumerate() {
            let scenario = format!("preempt (prefix caching {prefix_caching}): case {i}");
            assert_matches_oracle(&scenario, got.get(&RequestId(i as u64)), r, &oracle(r, None));
        }
        assert!(e.stats().preemptions > 0, "no request was preempted");
        assert_released("preempt", &e);
    }
}

#[test]
fn repeated_prompts_reuse_their_whole_cached_blocks() {
    let cases = cases();
    let mut e = engine(|_| {});
    let first = run(&mut e, all_at_once(&cases, 0));
    let repeat = run(&mut e, all_at_once(&cases, 100));
    let mut hit = 0;
    for (i, r) in cases.iter().enumerate() {
        let want = oracle(r, None);
        assert_matches_oracle("prefix: first", first.get(&RequestId(i as u64)), r, &want);
        assert_matches_oracle("prefix: repeat", repeat.get(&RequestId(100 + i as u64)), r, &want);
        let full = (r.prompt.len() - 1) / BLOCK * BLOCK;
        assert_eq!(cached(&repeat, 100 + i as u64), full, "case {i}");
        hit += full as u64;
    }
    assert_eq!(e.stats().cached_tokens, hit + (0..cases.len() as u64).map(|i| cached(&first, i) as u64).sum::<u64>());
    assert_released("prefix", &e);

    let mut off = engine(|c| c.prefix_caching = false);
    run(&mut off, all_at_once(&cases, 0));
    let repeat = run(&mut off, all_at_once(&cases, 100));
    assert!((0..cases.len() as u64).all(|i| cached(&repeat, 100 + i) == 0));
    assert_eq!(off.stats().cached_tokens, 0);
}

#[test]
fn prefix_hits_are_keyed_by_salt_weights_and_media_content() {
    let r = media_request(5, 9, vec![image(4, 4, 0.5)]);
    let full = (r.prompt.len() - 1) / BLOCK * BLOCK;
    let want = oracle(&r, None);
    let salted = Request { cache_salt: Some("tenant".into()), ..r.clone() };
    let base = Request { weights: Weights::Base, ..r.clone() };
    let pixels = Request { media: vec![image(4, 4, 3.0)], ..r.clone() };
    let mut e = engine(|_| {});
    let scenarios = [
        (r.clone(), 0, want.clone()),
        (salted.clone(), 0, want.clone()),
        (base.clone(), 0, want.clone()),
        (pixels.clone(), 8, oracle(&pixels, None)),
        (r.clone(), full, want.clone()),
        (salted, full, want.clone()),
        (base, full, want),
    ];
    for (i, (req, hit, want)) in scenarios.into_iter().enumerate() {
        let got = run(&mut e, vec![(0, RequestId(i as u64), req.clone())]);
        assert_matches_oracle(&format!("scenario {i}"), got.get(&RequestId(i as u64)), &req, &want);
        assert_eq!(cached(&got, i as u64), hit, "scenario {i}");
    }
    e.reset_caches();
    let got = run(&mut e, vec![(0, RequestId(9), r.clone())]);
    assert_eq!(cached(&got, 9), 0, "reset_caches keeps prefixes");
    assert_released("prefix keys", &e);
}

#[test]
fn identical_media_is_encoded_once() {
    let r = media_request(6, 3, vec![image(4, 8, 0.25)]);
    let want = oracle(&r, None);
    for caches in [true, false] {
        let mut e = engine(|c| {
            c.max_batched_tokens = 4 * r.prompt.len();
            if !caches {
                c.prefix_caching = false;
                c.encoder_cache_bytes = 0;
            }
        });
        let got = run(&mut e, (0..4).map(|i| (0, RequestId(i), r.clone())).collect());
        for i in 0..4 {
            assert_matches_oracle(&format!("group (caches {caches}) #{i}"), got.get(&RequestId(i)), &r, &want);
        }
        assert_eq!(e.stats().media_encoded, 1, "caches {caches}");
        if caches {
            assert!((1..4).all(|i| cached(&got, i) > 0));
            assert!(e.stats().encode_cache_bytes > 0);
        } else {
            assert_eq!(e.stats().encode_cache_bytes, 0);
        }
    }
}

#[test]
fn the_encoder_cache_serves_media_across_requests() {
    let r = media_request(7, 3, vec![image(4, 4, 0.75)]);
    let want = oracle(&r, None);
    for (budget, encoded) in [(512 << 20, 1), (0, 2)] {
        let mut e = engine(|c| {
            c.prefix_caching = false;
            c.encoder_cache_bytes = budget;
        });
        for i in 0..2 {
            let got = run(&mut e, vec![(0, RequestId(i), r.clone())]);
            assert_matches_oracle("encoder cache", got.get(&RequestId(i)), &r, &want);
        }
        let s = e.stats();
        assert_eq!(s.media_encoded, encoded, "budget {budget}");
        assert_eq!(s.encode_cache_hits > 0, encoded == 1, "budget {budget}");
        e.reset_caches();
        assert_eq!(e.stats().encode_cache_bytes, 0);
    }
}

#[test]
fn seeded_sampling_is_independent_of_batch_position() {
    let cases = cases();
    let params = |i: usize| SamplingParams {
        temperature: 0.9,
        top_p: 0.95,
        top_k: 50,
        seed: Some(7 + i as u64),
        max_tokens: MAX_NEW,
        ignore_eos: true,
        logprobs: 2,
        ..SamplingParams::default()
    };
    let requests: Vec<Request> =
        cases.into_iter().enumerate().map(|(i, r)| Request { sampling: params(i), ..r }).collect();
    let alone: Vec<Got> = requests.iter().map(solo).collect();
    let mut e = engine(|c| {
        c.max_batched_tokens = 16;
        c.max_num_seqs = 3;
    });
    let arrivals = requests.iter().enumerate().map(|(i, r)| (i / 2, RequestId(i as u64), r.clone())).collect();
    let crowd = run(&mut e, arrivals);
    for (i, a) in alone.iter().enumerate() {
        let together = &crowd[&RequestId(i as u64)];
        assert_eq!(together.tokens, a.tokens, "case {i}");
        assert_eq!(a.tokens.len(), MAX_NEW);
        assert_eq!(together.finished().0, FinishReason::Length);
    }
}

#[test]
fn unseeded_requests_draw_from_the_engine_seed_and_their_arrival_order() {
    let r =
        Request { sampling: SamplingParams { ignore_eos: true, ..SamplingParams::default() }, ..text_request(8, 11) };
    let draws = |seed: u64, rejected_first: bool| -> Vec<Vec<u32>> {
        let mut e = engine(|c| c.seed = seed);
        if rejected_first {
            assert!(e.add_request(RequestId(9), Request::new(Vec::new(), Vec::new(), greedy(1))).is_err());
        }
        let got = run(&mut e, all_at_once(&[r.clone(), r.clone()], 0));
        (0..2).map(|i| got[&RequestId(i)].ids()).collect()
    };
    let a = draws(0, false);
    assert_ne!(a[0], a[1], "two arrivals drew the same tokens");
    assert_eq!(draws(0, false), a);
    assert_eq!(draws(0, true), a);
    assert_ne!(draws(1, false), a);
}

#[test]
fn requests_finish_on_stop_ids_eos_or_length() {
    let r = text_request(20, 14);
    let want: Vec<u32> = oracle(&r, None).into_iter().map(|p| p.0).collect();
    let k = (2..want.len()).find(|&k| !want[..k].contains(&want[k])).unwrap();
    let stop = want[k];
    let finish = |edit: &dyn Fn(&mut EngineConfig), sampling: SamplingParams| {
        let mut e = engine(edit);
        let mut got = run(&mut e, vec![(0, RequestId(0), Request { sampling, ..r.clone() })]);
        assert_released("finish", &e);
        got.remove(&RequestId(0)).unwrap()
    };
    let none = |_: &mut EngineConfig| {};
    let eos = move |c: &mut EngineConfig| c.extra_eos = vec![stop];

    let got = finish(&none, SamplingParams { stop_token_ids: vec![stop], ..greedy(MAX_NEW) });
    assert_eq!(got.ids(), want[..=k]);
    assert_eq!(got.finished().0, FinishReason::Stop(stop));
    assert_eq!(got.finished().1.completion_tokens, k + 1);

    let got = finish(&eos, SamplingParams::greedy(MAX_NEW));
    assert_eq!(got.ids(), want[..=k]);
    assert_eq!(got.finished().0, FinishReason::Stop(stop));

    let got = finish(&eos, greedy(MAX_NEW));
    assert_eq!(got.ids(), want);
    assert_eq!(got.finished().0, FinishReason::Length);

    let got = finish(&none, greedy(k));
    assert_eq!(got.ids(), want[..k]);
    assert_eq!(
        got.finished(),
        (FinishReason::Length, Usage { prompt_tokens: 14, completion_tokens: k, cached_tokens: 0 })
    );

    let first = want[0];
    let got = finish(&none, SamplingParams { stop_token_ids: vec![first], min_tokens: 1, ..greedy(MAX_NEW) });
    assert_ne!(got.ids()[0], first);
    assert!(got.tokens.len() >= 2);
    match got.finished().0 {
        FinishReason::Stop(t) => assert_eq!((t, got.tokens.last().unwrap().id), (first, first)),
        reason => assert_eq!((reason, got.tokens.len()), (FinishReason::Length, MAX_NEW)),
    }
}

#[test]
fn aborted_requests_finish_with_their_usage_and_fall_silent() {
    let cases = cases();
    let mut e = engine(|c| {
        c.max_batched_tokens = 8;
        c.max_num_seqs = 2;
    });
    for (i, r) in cases.iter().take(4).enumerate() {
        e.add_request(RequestId(i as u64), r.clone()).unwrap();
    }
    let mut got = Outputs::new();
    step(&mut e, &mut got);
    let waiting = e.abort(RequestId(3)).unwrap();
    assert_eq!(waiting.id, RequestId(3));
    let usage = Usage { prompt_tokens: cases[3].prompt.len(), completion_tokens: 0, cached_tokens: 0 };
    assert!(matches!(waiting.event, Event::Finished { reason: FinishReason::Abort, usage: u } if u == usage));
    while got.get(&RequestId(0)).is_none_or(|g| g.tokens.len() < 2) {
        step(&mut e, &mut got);
    }
    let running = e.abort(RequestId(0)).unwrap();
    let usage = Usage { prompt_tokens: cases[0].prompt.len(), completion_tokens: 2, cached_tokens: 0 };
    assert!(matches!(running.event, Event::Finished { reason: FinishReason::Abort, usage: u } if u == usage));
    assert!(e.abort(RequestId(0)).is_none());
    assert!(e.abort(RequestId(99)).is_none());
    while e.has_work() {
        step(&mut e, &mut got);
    }
    assert!(!got.contains_key(&RequestId(3)));
    assert_eq!(got[&RequestId(0)].tokens.len(), 2);
    assert!(got[&RequestId(0)].end.is_none());
    for i in [1, 2] {
        assert_matches_oracle("abort survivor", got.get(&RequestId(i as u64)), &cases[i], &oracle(&cases[i], None));
    }
    assert_released("abort", &e);

    for (i, r) in cases.iter().take(3).enumerate() {
        e.add_request(RequestId(10 + i as u64), r.clone()).unwrap();
    }
    step(&mut e, &mut got);
    let mut ids: Vec<u64> = e.abort_all().into_iter().map(|o| o.id.0).collect();
    ids.sort();
    assert_eq!(ids, [10, 11, 12]);
    assert_released("abort_all", &e);
    assert!(e.step().unwrap().is_empty());
}

#[test]
fn stats_count_the_work_done() {
    let cases = cases();
    let mut e = engine(|_| {});
    assert!(e.step().unwrap().is_empty());
    assert_eq!(e.stats().steps, 0);
    for (i, r) in cases.iter().enumerate() {
        e.add_request(RequestId(i as u64), r.clone()).unwrap();
    }
    let s = e.stats();
    assert_eq!((s.waiting, s.running), (cases.len(), 0));
    let mut got = Outputs::new();
    step(&mut e, &mut got);
    assert!(e.stats().kv_blocks_used > 0);
    while e.has_work() {
        step(&mut e, &mut got);
    }
    let s = e.stats();
    let prompt: u64 = cases.iter().map(|r| r.prompt.len() as u64).sum();
    assert_eq!(s.prompt_tokens, prompt);
    assert_eq!(s.generated_tokens, (cases.len() * MAX_NEW) as u64);
    assert_eq!(s.forward_tokens, prompt - s.cached_tokens + (cases.len() * (MAX_NEW - 1)) as u64);
    assert_eq!(s.media_encoded, 3);
    assert!(s.steps >= MAX_NEW as u64);
    assert_eq!(s.preemptions, 0);
    assert_released("stats", &e);
}

#[test]
fn adapters_must_match_the_model_sites() {
    let mut e = engine(|_| {});
    let sites = model().adapter_sites().len();
    assert!(sites > 1);
    let err = e.set_adapter(Some(Arc::new(WrongSites)), 4).unwrap_err();
    assert_eq!(message(err), format!("adapter built for 1 sites, qwen3_vl has {sites}"));
    assert_eq!(e.policy_version(), 0);
    e.set_adapter(Some(Arc::new(ConstantDelta::new(0.0))), 4).unwrap();
    assert_eq!((e.policy_version(), e.stats().adapter_swaps), (4, 1));
    e.set_adapter(None, 5).unwrap();
    assert_eq!((e.policy_version(), e.stats().policy_version, e.stats().adapter_swaps), (5, 5, 2));
}

#[test]
fn policy_requests_decode_through_the_adapter_and_base_requests_bypass_it() {
    let adapter = ConstantDelta::new(0.05);
    let cases = cases();
    let mut e = engine(|c| c.max_batched_tokens = 16);
    e.set_adapter(Some(Arc::new(ConstantDelta::new(0.05))), 3).unwrap();
    let mut arrivals = all_at_once(&cases, 0);
    arrivals.extend(
        cases
            .iter()
            .enumerate()
            .map(|(i, r)| (0, RequestId(100 + i as u64), Request { weights: Weights::Base, ..r.clone() })),
    );
    let got = run(&mut e, arrivals);
    let mut differs = false;
    for (i, r) in cases.iter().enumerate() {
        let adapted = oracle(r, Some(&adapter));
        let plain = oracle(r, None);
        differs |= adapted != plain;
        let (policy, base) = (&got[&RequestId(i as u64)], &got[&RequestId(100 + i as u64)]);
        assert_matches_oracle(&format!("policy case {i}"), Some(policy), r, &adapted);
        assert_matches_oracle(&format!("base case {i}"), Some(base), r, &plain);
        assert!(policy.tokens.iter().all(|t| t.policy_version == 3));
        assert!(base.tokens.iter().all(|t| t.policy_version == 0));
    }
    assert!(differs, "the adapter changed no output");
    assert_released("adapter", &e);
}

#[test]
fn an_adapter_swap_requeues_running_requests_under_the_new_version() {
    let r = text_request(10, 12);
    let want = oracle(&r, None);
    let mut e = engine(|_| {});
    e.add_request(RequestId(0), r.clone()).unwrap();
    let mut got = Outputs::new();
    while got.get(&RequestId(0)).is_none_or(|g| g.tokens.len() < 2) {
        step(&mut e, &mut got);
    }
    e.set_adapter(Some(Arc::new(ConstantDelta::new(0.0))), 7).unwrap();
    let s = e.stats();
    assert_eq!((s.running, s.waiting, s.kv_blocks_used), (0, 1, 0));
    while e.has_work() {
        step(&mut e, &mut got);
    }
    let g = &got[&RequestId(0)];
    assert_matches_oracle("swap", Some(g), &r, &want);
    let versions: Vec<u64> = g.tokens.iter().map(|t| t.policy_version).collect();
    assert_eq!(versions, [0, 0, 7, 7, 7, 7]);
    assert_released("swap", &e);
}

#[test]
fn media_placeholders_are_never_generated() {
    let never = placeholders();
    assert_eq!(never.len(), 2);
    let r = text_request(4, 6);
    let unmasked = greedy_decode(&r, None, &[]);
    assert!(never.contains(&unmasked[1].0), "{unmasked:?}");
    let got = solo(&r);
    assert!(got.tokens.iter().all(|t| !never.contains(&t.id)));
    assert_matches_oracle("placeholders", Some(&got), &r, &oracle(&r, None));
    assert_eq!(got.picks()[0], unmasked[0]);
}
