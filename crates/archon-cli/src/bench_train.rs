use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use archon_bench::corpus::Corpus;
use archon_core::{Backend, Media, Model};
use archon_engine::MediaItem;
use archon_models::{LoadOptions, ProcessorOptions};
use archon_tokenizer::RenderOptions;
use archon_train::{
    AdamWConfig, Grad, Lora, LoraConfig, LossConfig, LossKind, Sample, StepReport, TrainConfig, Trainer,
};
use clap::Args;
use serde_json::json;

use crate::backends::{BackendKind, WithBackend, dispatch};
use crate::serve::Precision;

#[derive(Args, Debug)]
pub struct TrainArgs {
    #[arg(long)]
    #[arg(help = "Checkpoint directory, or an HF repo id already in the hub cache")]
    model: String,
    #[arg(long, value_enum, default_value_t = BackendKind::Mlx)]
    backend: BackendKind,
    #[arg(long, value_enum, default_value_t = Precision::Bf16)]
    dtype: Precision,
    #[arg(long, default_value_t = 18)]
    sequences: usize,
    #[arg(long, default_value_t = 1177)]
    #[arg(help = "Sequence lengths, spread evenly over MIN..=MAX tokens")]
    min_len: usize,
    #[arg(long, default_value_t = 1898)]
    max_len: usize,
    #[arg(long, default_value_t = 0.5)]
    #[arg(help = "Fraction of each sequence that is completion (scored)")]
    completion: f64,
    #[arg(long, default_value = "none")]
    #[arg(help = "Image per sequence WIDTHxHEIGHT, or `none` (text-only, as v0.2 S4)")]
    image: String,
    #[arg(long, default_value_t = 16)]
    rank: usize,
    #[arg(long, default_value_t = 0.01)]
    kl_coef: f64,
    #[arg(long, default_value_t = 4096)]
    micro_batch_tokens: usize,
    #[arg(long, default_value_t = 512)]
    head_rows: usize,
    #[arg(long, default_value_t = 0.0)]
    #[arg(help = "Activation tape budget in GiB for tail-layer checkpoint skipping (0 disables)")]
    checkpoint_budget_gib: f64,
    #[arg(long, default_value_t = 1.0)]
    #[arg(help = "MLX Metal cache limit in GiB")]
    mlx_cache_gib: f64,
    #[arg(long, default_value_t = 0)]
    #[arg(help = "Optional subsample size for post-step mean_kl benchmark (0: full batch)")]
    post_kl_samples: usize,
    #[arg(long, default_value_t = 2)]
    #[arg(help = "Updates to time (the first also compiles kernels)")]
    steps: usize,
    #[arg(long, default_value_t = 0x5EED)]
    seed: u64,
    #[arg(long)]
    #[arg(
        help = "After the timed steps, run one more with per-rule backward timing (serialized, so slower) and print the hottest rules"
    )]
    profile: bool,
    #[arg(long)]
    #[arg(help = "Write the JSON report here")]
    out: Option<std::path::PathBuf>,
}

pub fn run(a: TrainArgs) -> Result<()> {
    if a.backend == BackendKind::Mlx {
        archon_mlx::set_cache_limit((a.mlx_cache_gib * (1u64 << 30) as f64) as usize)?;
    }
    dispatch(a.backend, false, Bench(a))
}

struct Bench(TrainArgs);

impl WithBackend for Bench {
    type Output = Result<()>;
    fn run<B: Backend>(self) -> Result<()> {
        bench::<B>(self.0)
    }
}

fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn samples(a: &TrainArgs, processor: &archon_models::Processor, vocab: usize) -> Result<Vec<Sample>> {
    if a.min_len > a.max_len || a.min_len < 16 || a.sequences == 0 {
        bail!("need 16 <= --min-len <= --max-len and --sequences > 0");
    }
    let corpus = match a.image.as_str() {
        "none" => None,
        s => {
            let (w, h) = s.split_once('x').ok_or_else(|| anyhow::anyhow!("--image {s}: expected WxH or none"))?;
            Some(Corpus::generate(a.sequences, w.parse()?, h.parse()?, a.seed))
        }
    };
    let mut rng = archon_conformance::Rng::new(a.seed);
    let text_vocab = (vocab - 2048) as u64;
    (0..a.sequences)
        .map(|i| {
            let len = a.min_len + (a.max_len - a.min_len) * i / (a.sequences - 1).max(1);
            let completion = ((len as f64 * a.completion) as usize).clamp(1, len - 1);
            let (mut tokens, media) = match &corpus {
                None => (Vec::new(), Vec::new()),
                Some(c) => {
                    let image = Media::Image(archon_media::decode_image(&c.pngs[i])?);
                    let messages =
                        json!([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Play."}]}]);
                    let p = processor.prepare(&messages, &RenderOptions::default(), &[image])?;
                    (p.ids, p.media.into_iter().map(|m| MediaItem::new(m.input)).collect())
                }
            };
            let prompt_len = (len - completion).max(tokens.len());
            while tokens.len() < prompt_len + completion {
                tokens.push((rng.next_u64() % text_vocab) as u32);
            }
            Ok(Sample {
                tokens,
                media,
                prompt_len,
                mask: vec![1.0; completion],
                behavior: None,
                reward: f64::from((i % 2 == 0) as u8),
                group: Some(format!("g{}", i / 2)),
                advantage: None,
            })
        })
        .collect()
}

fn bench<B: Backend>(a: TrainArgs) -> Result<()> {
    let dir = archon_models::checkpoint::resolve(&a.model)?;
    let processor = archon_models::load_processor(&dir, &ProcessorOptions::default())?;
    let t = Instant::now();
    let model: Arc<dyn Model<Grad<B>>> =
        Arc::from(archon_models::load::<Grad<B>>(&dir, &LoadOptions { dtype: a.dtype.into() })?);
    let load_s = t.elapsed().as_secs_f64();
    let weights = archon_mlx::memory_stats().map(|m| m.active).unwrap_or(0);
    let batch = samples(&a, &processor, model.spec().vocab_size)?;
    let tokens: usize = batch.iter().map(|s| s.tokens.len()).sum();
    let scored: usize = batch.iter().map(Sample::completion_len).sum();
    let lora_cfg = LoraConfig { rank: a.rank, alpha: 2.0 * a.rank as f32, ..LoraConfig::default() };
    let lora = Lora::<B>::init(lora_cfg, &model.adapter_sites(), a.seed)?;
    let params: usize = lora.tensors().map(|t| t.shape().iter().product::<usize>()).sum();
    let cfg = TrainConfig {
        loss: LossConfig { kind: LossKind::Grpo, kl_coef: a.kl_coef, ..LossConfig::default() },
        optim: AdamWConfig { lr: 1e-5, ..AdamWConfig::default() },
        temperature: 1.0,
        micro_batch_tokens: a.micro_batch_tokens,
        head_rows: a.head_rows,
        checkpoint_budget_bytes: (a.checkpoint_budget_gib * (1u64 << 30) as f64) as usize,
    };
    let mut trainer = Trainer::new(model, lora, cfg)?;
    eprintln!(
        "loaded in {load_s:.1}s ({:.2} GiB); {} sequences, {tokens} tokens ({scored} scored); LoRA rank {} = {:.1}M params",
        gib(weights),
        batch.len(),
        a.rank,
        params as f64 / 1e6
    );
    println!(
        "| step | total s | encode | forward | head (+ref) | backward | optim | micro-batches | loss | grad norm | peak GiB |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut reports: Vec<(StepReport, f64)> = Vec::new();
    for step in 0..a.steps {
        let _ = archon_mlx::reset_peak_memory();
        let t0 = Instant::now();
        let g = trainer.loss_and_grads(&batch)?;
        let ref_lps = g.ref_logprobs.clone();
        let mut r = trainer.apply(g)?;
        let post_kl_s = if a.kl_coef > 0.0 {
            let tk = Instant::now();
            let _ = trainer.mean_kl_with_ref(&batch, ref_lps.as_deref(), a.post_kl_samples)?;
            tk.elapsed().as_secs_f64()
        } else {
            0.0
        };
        trainer.clear_vision_cache();
        let _ = B::clear_cache();
        r.timing.total_s = t0.elapsed().as_secs_f64();
        let peak = archon_mlx::memory_stats().map(|m| gib(m.peak)).unwrap_or(0.0);
        let t = &r.timing;
        println!(
            "| {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} (post_kl {:.2}) | {} | {:.4} | {:.3e} | {peak:.2} |",
            step + 1,
            t.total_s,
            t.encode_s,
            t.forward_s,
            t.head_s,
            t.backward_s,
            t.optim_s,
            post_kl_s,
            r.micro_batches,
            r.loss.loss,
            r.optim.grad_norm,
        );
        reports.push((r, peak));
    }
    if a.profile {
        archon_train::grad::profile::enable();
        let r = trainer.step(&batch)?;
        let rules = archon_train::grad::profile::take();
        let total: f64 = rules.iter().map(|r| r.1).sum();
        println!(
            "profiled step: backward {:.2}s, of which rules {total:.2}s (rest: recompute forward, head)",
            r.timing.backward_s
        );
        for (site, secs, calls) in rules.iter().take(20) {
            println!("  {secs:8.2}s {calls:7} {site}");
        }
    }
    let t = Instant::now();
    let lps = trainer.logprobs(&batch)?;
    let logprobs_s = t.elapsed().as_secs_f64();
    let finite = lps.iter().flatten().all(|x| x.is_finite());
    println!("scoring pass (logprobs only): {logprobs_s:.2}s, finite: {finite}");
    if let Some(out) = a.out {
        if let Some(dir) = out.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let device = archon_mlx::device_info().ok().map(|d| format!("{} ({})", d.name, d.architecture));
        let report = json!({
            "model": a.model,
            "backend": format!("{:?}", a.backend),
            "device": device,
            "sequences": batch.len(),
            "tokens": tokens,
            "scored": scored,
            "lengths": [a.min_len, a.max_len],
            "image": a.image,
            "rank": a.rank,
            "lora_params": params,
            "kl_coef": a.kl_coef,
            "micro_batch_tokens": a.micro_batch_tokens,
            "weights_gib": gib(weights),
            "load_s": load_s,
            "logprobs_s": logprobs_s,
            "steps": reports.iter().map(|(r, peak)| json!({
                "timing": r.timing,
                "micro_batches": r.micro_batches,
                "loss": r.loss.loss,
                "grad_norm": r.optim.grad_norm,
                "peak_gib": peak,
            })).collect::<Vec<_>>(),
        });
        std::fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")?;
        println!("wrote {}", out.display());
    }
    Ok(())
}
