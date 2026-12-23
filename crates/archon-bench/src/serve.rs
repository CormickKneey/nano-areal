//! Closed-loop serving benchmark: for each concurrency level `c`, `c` workers
//! issue streaming image requests back to back until the level's request
//! budget is spent.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::client::{Sample, stream_chat};
use crate::corpus::Corpus;
use crate::mem::{Sampler, tree_footprint};

#[derive(Clone, Debug)]
pub struct ServeConfig {
    /// Server base URL, e.g. `http://127.0.0.1:8101`.
    pub url: String,
    pub model: String,
    /// Engine label for the report.
    pub label: String,
    pub concurrency: Vec<usize>,
    /// Requests per level; default `max(4, 2c)`.
    pub requests: Option<usize>,
    pub warmup: usize,
    pub width: u32,
    pub height: u32,
    pub prompt: String,
    pub max_tokens: u32,
    /// Extra request-body fields (e.g. `{"ignore_eos": true}`).
    pub extra: Map<String, Value>,
    /// Server process to sample memory from (its whole process tree).
    pub pid: Option<i32>,
    pub seed: u64,
    pub timeout: Duration,
}

impl ServeConfig {
    pub fn requests_at(&self, c: usize) -> usize {
        self.requests.unwrap_or((2 * c).max(4))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Level {
    pub concurrency: usize,
    pub requests: usize,
    pub errors: usize,
    pub wall_s: f64,
    pub ttft_p50_s: f64,
    pub ttft_p95_s: f64,
    pub ttft_mean_s: f64,
    pub e2e_p50_s: f64,
    /// Median per-request decode rate (tokens after the first / their span).
    pub decode_tps_p50: Option<f64>,
    /// Output tokens of all requests / level wall time.
    pub output_tps: f64,
    pub prompt_tokens_mean: Option<f64>,
    pub output_tokens_mean: f64,
    pub peak_footprint_bytes: Option<u64>,
    pub first_error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ServeReport {
    pub label: String,
    pub model: String,
    pub url: String,
    pub device: Option<String>,
    pub image: String,
    pub corpus_sha256: String,
    pub prompt: String,
    pub max_tokens: u32,
    pub extra: Map<String, Value>,
    pub idle_footprint_bytes: Option<u64>,
    pub peak_footprint_bytes: Option<u64>,
    pub sample_head: String,
    pub levels: Vec<Level>,
}

pub fn run_serve(cfg: &ServeConfig) -> Result<ServeReport> {
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(run(cfg))
}

fn body(cfg: &ServeConfig, png: &[u8]) -> Vec<u8> {
    let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png));
    let mut b = json!({
        "model": cfg.model,
        "stream": true,
        "stream_options": {"include_usage": true},
        "max_tokens": cfg.max_tokens,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": cfg.prompt},
        ]}],
    });
    b.as_object_mut().unwrap().extend(cfg.extra.clone());
    serde_json::to_vec(&b).unwrap()
}

async fn run(cfg: &ServeConfig) -> Result<ServeReport> {
    if cfg.concurrency.is_empty() || cfg.concurrency.contains(&0) {
        bail!("concurrency levels must be >= 1");
    }
    let total = cfg.warmup + cfg.concurrency.iter().map(|&c| cfg.requests_at(c)).sum::<usize>();
    let corpus = Corpus::generate(total, cfg.width, cfg.height, cfg.seed);
    let bodies: Vec<Arc<Vec<u8>>> = corpus.pngs.iter().map(|p| Arc::new(body(cfg, p))).collect();
    let client = reqwest::Client::builder().no_proxy().timeout(cfg.timeout).build()?;

    let mut next = 0;
    let mut head = String::new();
    for _ in 0..cfg.warmup {
        let s = stream_chat(&client, &cfg.url, bodies[next].to_vec()).await.context("warmup request")?;
        head = s.head;
        next += 1;
    }
    let idle = cfg.pid.and_then(tree_footprint);
    let sampler = cfg.pid.map(|p| Sampler::start(p, Duration::from_millis(50)));

    let mut levels = Vec::new();
    for &c in &cfg.concurrency {
        let n = cfg.requests_at(c);
        let level_bodies = Arc::new(bodies[next..next + n].to_vec());
        next += n;
        if let Some(s) = &sampler {
            s.take_peak();
        }
        let cursor = Arc::new(AtomicUsize::new(0));
        let start = Instant::now();
        let workers: Vec<_> = (0..c)
            .map(|_| {
                let (client, url, bodies, cursor) =
                    (client.clone(), cfg.url.clone(), level_bodies.clone(), cursor.clone());
                tokio::spawn(async move {
                    let mut out = Vec::new();
                    loop {
                        let i = cursor.fetch_add(1, Ordering::Relaxed);
                        if i >= bodies.len() {
                            return out;
                        }
                        out.push(stream_chat(&client, &url, bodies[i].to_vec()).await);
                    }
                })
            })
            .collect();
        let mut results = Vec::new();
        for w in workers {
            results.extend(w.await?);
        }
        let wall = start.elapsed().as_secs_f64();
        let peak = sampler.as_ref().map(|s| s.take_peak()).filter(|&p| p > 0);
        let (ok, errs): (Vec<_>, Vec<_>) = results.into_iter().partition(|r| r.is_ok());
        let ok: Vec<Sample> = ok.into_iter().map(Result::unwrap).collect();
        let first_error = errs.first().map(|e| format!("{:#}", e.as_ref().unwrap_err()));
        if ok.is_empty() {
            bail!("all {n} requests failed at concurrency {c}: {}", first_error.unwrap_or_default());
        }
        if head.is_empty() {
            head = ok[0].head.clone();
        }
        levels.push(summarize(c, n, errs.len(), wall, &ok, peak, first_error));
    }
    drop(sampler);
    let peak = levels.iter().filter_map(|l| l.peak_footprint_bytes).max();
    Ok(ServeReport {
        label: cfg.label.clone(),
        model: cfg.model.clone(),
        url: cfg.url.clone(),
        device: None,
        image: format!("{}x{} png", cfg.width, cfg.height),
        corpus_sha256: corpus.sha256,
        prompt: cfg.prompt.clone(),
        max_tokens: cfg.max_tokens,
        extra: cfg.extra.clone(),
        idle_footprint_bytes: idle,
        peak_footprint_bytes: peak,
        sample_head: head,
        levels,
    })
}

fn summarize(
    c: usize,
    n: usize,
    errors: usize,
    wall: f64,
    ok: &[Sample],
    peak: Option<u64>,
    first_error: Option<String>,
) -> Level {
    let ttft: Vec<f64> = ok.iter().map(|s| s.ttft).collect();
    let e2e: Vec<f64> = ok.iter().map(|s| s.e2e).collect();
    let decode: Vec<f64> = ok.iter().filter_map(Sample::decode_tps).collect();
    let prompts: Vec<f64> = ok.iter().filter_map(|s| s.prompt_tokens.map(|p| p as f64)).collect();
    let outputs: u64 = ok.iter().map(Sample::output_tokens).sum();
    Level {
        concurrency: c,
        requests: n,
        errors,
        wall_s: wall,
        ttft_p50_s: percentile(&ttft, 50.0),
        ttft_p95_s: percentile(&ttft, 95.0),
        ttft_mean_s: mean(&ttft),
        e2e_p50_s: percentile(&e2e, 50.0),
        decode_tps_p50: (!decode.is_empty()).then(|| percentile(&decode, 50.0)),
        output_tps: outputs as f64 / wall,
        prompt_tokens_mean: (!prompts.is_empty()).then(|| mean(&prompts)),
        output_tokens_mean: outputs as f64 / ok.len() as f64,
        peak_footprint_bytes: peak,
        first_error,
    }
}

/// Nearest-rank percentile.
pub fn percentile(xs: &[f64], p: f64) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let rank = ((p / 100.0) * v.len() as f64).ceil().max(1.0) as usize;
    v[rank.min(v.len()) - 1]
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// Markdown table over one or more reports.
pub fn markdown(reports: &[ServeReport]) -> String {
    let mut s = String::from(
        "| engine | c | n | TTFT p50 (s) | TTFT p95 (s) | decode tok/s/req p50 | output tok/s | prompt tok | out tok | peak mem (GiB) | errors |\n\
         |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    let gib = |b: Option<u64>| b.map_or("–".into(), |b| format!("{:.2}", b as f64 / (1u64 << 30) as f64));
    let opt = |x: Option<f64>, prec: usize| x.map_or("–".into(), |x| format!("{x:.prec$}"));
    for r in reports {
        for l in &r.levels {
            s += &format!(
                "| {} | {} | {} | {:.3} | {:.3} | {} | {:.1} | {} | {:.0} | {} | {} |\n",
                r.label,
                l.concurrency,
                l.requests,
                l.ttft_p50_s,
                l.ttft_p95_s,
                opt(l.decode_tps_p50, 1),
                l.output_tps,
                opt(l.prompt_tokens_mean, 0),
                l.output_tokens_mean,
                gib(l.peak_footprint_bytes),
                l.errors,
            );
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank() {
        let xs = [5.0, 1.0, 3.0, 2.0, 4.0];
        assert_eq!(percentile(&xs, 50.0), 3.0);
        assert_eq!(percentile(&xs, 95.0), 5.0);
        assert_eq!(percentile(&xs, 0.0), 1.0);
        assert_eq!(percentile(&[7.0], 95.0), 7.0);
    }
}
