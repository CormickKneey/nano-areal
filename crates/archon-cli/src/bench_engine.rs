//! `archon bench engine`: the engine in-process (no HTTP), with a per-phase
//! breakdown of the engine thread's time.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use archon_bench::corpus::Corpus;
use archon_core::{Backend, Media};
use archon_engine::{Engine, EngineConfig, EngineStats, Event, MediaItem, Request, RequestId, SamplingParams};
use archon_models::{LoadOptions, ProcessorOptions};
use archon_tokenizer::RenderOptions;
use clap::Args;
use serde_json::json;

use crate::backends::{BackendKind, WithBackend, dispatch};
use crate::serve::Precision;

#[derive(Args, Debug)]
pub struct EngineArgs {
    /// Checkpoint directory, or an HF repo id already in the hub cache.
    #[arg(long)]
    model: String,
    #[arg(long, value_enum, default_value_t = BackendKind::Mlx)]
    backend: BackendKind,
    #[arg(long, value_enum, default_value_t = Precision::Bf16)]
    dtype: Precision,
    #[arg(long, value_delimiter = ',', default_value = "1,4,8")]
    concurrency: Vec<usize>,
    /// Image size WIDTHxHEIGHT, or `none` for text-only prompts.
    #[arg(long, default_value = "1280x720")]
    image: String,
    #[arg(long, default_value = "Describe this image in detail.")]
    prompt: String,
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,
    /// 0 = greedy.
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    #[arg(long, default_value_t = 2.0)]
    kv_cache_gib: f64,
    #[arg(long, default_value_t = 2048)]
    max_batched_tokens: usize,
    #[arg(long, default_value_t = 16)]
    block_size: usize,
    #[arg(long, default_value_t = 0x5EED)]
    seed: u64,
}

pub fn run(a: EngineArgs) -> Result<()> {
    dispatch(a.backend, false, Bench(a))
}

struct Bench(EngineArgs);

impl WithBackend for Bench {
    type Output = Result<()>;
    fn run<B: Backend>(self) -> Result<()> {
        bench::<B>(self.0)
    }
}

fn bench<B: Backend>(a: EngineArgs) -> Result<()> {
    let dir = archon_models::checkpoint::resolve(&a.model)?;
    let processor = archon_models::load_processor(&dir, &ProcessorOptions::default())?;
    let t = Instant::now();
    let model: Arc<dyn archon_core::Model<B>> =
        Arc::from(archon_models::load::<B>(&dir, &LoadOptions { dtype: a.dtype.into() })?);
    eprintln!("loaded in {:.1}s", t.elapsed().as_secs_f64());
    let max_c = a.concurrency.iter().copied().max().unwrap_or(1);
    let cfg = EngineConfig {
        block_size: a.block_size,
        kv_cache_bytes: (a.kv_cache_gib * (1u64 << 30) as f64) as usize,
        max_num_seqs: max_c.max(1),
        max_batched_tokens: a.max_batched_tokens,
        prefix_caching: false,
        encoder_cache_bytes: 0,
        ..EngineConfig::default()
    };
    let mut engine = Engine::new(model, cfg)?;
    let size = match a.image.as_str() {
        "none" => None,
        s => {
            let (w, h) = s.split_once('x').ok_or_else(|| anyhow::anyhow!("--image {s}: expected WxH or none"))?;
            Some((w.parse()?, h.parse()?))
        }
    };
    let n_total = 1 + a.concurrency.iter().sum::<usize>();
    let corpus = size.map(|(w, h)| Corpus::generate(n_total, w, h, a.seed));
    let mut next = 0usize;
    let mut make = |max_tokens: usize| -> Result<Request> {
        let mut content = Vec::new();
        let mut media = Vec::new();
        if let Some(c) = &corpus {
            media.push(Media::Image(archon_media::decode_image(&c.pngs[next])?));
            content.push(json!({"type": "image"}));
        }
        content.push(json!({"type": "text", "text": a.prompt}));
        next += 1;
        let messages = json!([{"role": "user", "content": content}]);
        let render = RenderOptions { add_generation_prompt: true, ..Default::default() };
        let p = processor.prepare(&messages, &render, &media)?;
        let mut s = SamplingParams { max_tokens, ignore_eos: true, temperature: a.temperature, ..Default::default() };
        if a.temperature == 0.0 {
            s = SamplingParams { ignore_eos: true, ..SamplingParams::greedy(max_tokens) };
        }
        s.seed = Some(next as u64);
        Ok(Request::new(p.ids, p.media.into_iter().map(|m| MediaItem::new(m.input)).collect(), s))
    };

    // Warm up: compile kernels for prefill and decode.
    run_batch(&mut engine, vec![make(8)?])?;
    println!(
        "| c | prompt | TTFT p50 (s) | decode tok/s/req | output tok/s | step ms (decode) | schedule | encode | build | eval | sample | peak GiB |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for &c in &a.concurrency {
        let reqs = (0..c).map(|_| make(a.max_tokens)).collect::<Result<Vec<_>>>()?;
        let prompt = reqs[0].prompt.len();
        let _ = archon_mlx::reset_peak_memory();
        let before = engine.stats();
        let r = run_batch(&mut engine, reqs)?;
        let after = engine.stats();
        let peak = archon_mlx::memory_stats().map(|m| m.peak as f64 / (1u64 << 30) as f64).unwrap_or(0.0);
        let d = delta(&before, &after);
        let ms = |us: u64| us as f64 / 1e3 / d.steps.max(1) as f64;
        println!(
            "| {c} | {prompt} | {:.3} | {:.1} | {:.1} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {peak:.2} |",
            r.ttft_p50,
            r.decode_tps_p50,
            r.output_tps,
            r.decode_step_ms,
            ms(d.time.schedule_us),
            ms(d.time.encode_us),
            ms(d.time.build_us),
            ms(d.time.eval_us),
            ms(d.time.sample_us),
        );
    }
    Ok(())
}

struct BatchResult {
    ttft_p50: f64,
    decode_tps_p50: f64,
    output_tps: f64,
    /// Mean wall time of steps after every request produced its first token.
    decode_step_ms: f64,
}

fn run_batch<B: Backend>(engine: &mut Engine<B>, reqs: Vec<Request>) -> Result<BatchResult> {
    let t0 = Instant::now();
    let n = reqs.len();
    for (i, r) in reqs.into_iter().enumerate() {
        engine.add_request(RequestId(i as u64), r)?;
    }
    let mut first: HashMap<RequestId, f64> = HashMap::new();
    let mut last: HashMap<RequestId, (f64, usize)> = HashMap::new();
    let (mut decode_steps, mut decode_time) = (0usize, 0.0);
    while engine.has_work() {
        let ts = Instant::now();
        let all_started = first.len() == n;
        let out = engine.step()?;
        if all_started {
            decode_steps += 1;
            decode_time += ts.elapsed().as_secs_f64();
        }
        let now = t0.elapsed().as_secs_f64();
        for o in out {
            match o.event {
                Event::Token(_) => {
                    first.entry(o.id).or_insert(now);
                    let e = last.entry(o.id).or_insert((now, 0));
                    *e = (now, e.1 + 1);
                }
                Event::Error(e) => bail!("request {:?}: {e}", o.id),
                _ => {}
            }
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let mut ttft: Vec<f64> = first.values().copied().collect();
    let mut tps: Vec<f64> =
        last.iter().map(|(id, &(t, k))| (k.saturating_sub(1)) as f64 / (t - first[id]).max(1e-9)).collect();
    let total: usize = last.values().map(|v| v.1).sum();
    Ok(BatchResult {
        ttft_p50: median(&mut ttft),
        decode_tps_p50: median(&mut tps),
        output_tps: total as f64 / wall,
        decode_step_ms: decode_time * 1e3 / decode_steps.max(1) as f64,
    })
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn delta(a: &EngineStats, b: &EngineStats) -> EngineStats {
    let mut d = b.clone();
    d.steps -= a.steps;
    d.time.schedule_us -= a.time.schedule_us;
    d.time.encode_us -= a.time.encode_us;
    d.time.build_us -= a.time.build_us;
    d.time.eval_us -= a.time.eval_us;
    d.time.sample_us -= a.time.sample_us;
    d
}
