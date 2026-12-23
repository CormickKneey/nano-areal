//! `archon serve`: the OpenAI/Anthropic-compatible server over one engine.
//! With `--train`, it also trains a LoRA policy online on an agent's
//! rewarded episodes (`/v1/rl/*`, docs/CONTRACTS.md §2j) and serves each
//! update as soon as it is made.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use archon_core::{Backend, DType, Media, Model, RgbImage};
use archon_engine::{EngineConfig, EngineHandle, MediaItem, Request, SamplingParams};
use archon_models::{GenerationConfig, LoadOptions, Processor, ProcessorOptions};
use archon_rl::{AgentApi, EpisodeRecorder, RecorderConfig, RunConfig, Truncation};
use archon_server::{AppState, InteractionSink, MediaPolicy, SamplingDefaults, ServerConfig};
use archon_tokenizer::RenderOptions;
use archon_train::{AdamWConfig, Grad, Lora, LoraConfig, LossConfig, TrainConfig, Trainer};
use clap::{Args, ValueEnum};
use serde_json::json;
use tokio::sync::watch;

use crate::backends::{BackendKind, WithBackend, dispatch};
use crate::rl::LossArg;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum Precision {
    Bf16,
    F16,
    F32,
}

impl From<Precision> for DType {
    fn from(p: Precision) -> Self {
        match p {
            Precision::Bf16 => DType::BF16,
            Precision::F16 => DType::F16,
            Precision::F32 => DType::F32,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum GenerationDefaults {
    /// Sampling defaults and extra eos ids from `generation_config.json`.
    Auto,
    /// OpenAI defaults (temperature 1, top_p 1) and the model config's eos.
    None,
}

#[derive(Args, Debug)]
pub struct ServeArgs {
    /// Checkpoint directory, or an HF repo id already in the hub cache.
    #[arg(long)]
    model: String,
    #[arg(long, value_enum, default_value_t = BackendKind::Mlx)]
    backend: BackendKind,
    /// Compute dtype of unquantized weights and activations.
    #[arg(long, value_enum, default_value_t = Precision::Bf16)]
    dtype: Precision,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Model id reported by the API (default: --model).
    #[arg(long)]
    served_model_name: Option<String>,
    /// Required as `Authorization: Bearer` or `x-api-key` on API routes.
    #[arg(long)]
    api_key: Option<String>,
    #[arg(long, default_value_t = 16)]
    max_num_seqs: usize,
    /// KV pool size.
    #[arg(long, default_value_t = 2.0)]
    kv_cache_gib: f64,
    /// Tokens per engine step (decodes + prefill chunks).
    #[arg(long, default_value_t = 2048)]
    max_batched_tokens: usize,
    /// Longest request, prompt + output (default and cap: the KV pool).
    #[arg(long)]
    max_model_len: Option<usize>,
    #[arg(long, default_value_t = 16)]
    block_size: usize,
    /// Media embedding rows encoded per step.
    #[arg(long, default_value_t = 2048)]
    max_encoder_tokens: usize,
    /// Encoder output cache (0 disables it).
    #[arg(long, default_value_t = 512)]
    encoder_cache_mib: usize,
    #[arg(long)]
    no_prefix_caching: bool,
    /// Sampling seed of requests without one.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, value_enum, default_value_t = GenerationDefaults::Auto)]
    generation_config: GenerationDefaults,
    /// Let requests reference http(s) media (off: SSRF).
    #[arg(long)]
    allow_remote_media: bool,
    /// Let requests reference local files under this directory.
    #[arg(long)]
    allowed_local_media_path: Option<PathBuf>,
    /// Skip the startup request that compiles the kernels.
    #[arg(long)]
    no_warmup: bool,
    /// MLX keeps freed GPU buffers for reuse up to this much (MLX's default,
    /// the device's memory limit, lets the footprint grow far past the live
    /// working set).
    #[arg(long, default_value_t = 1.0)]
    mlx_cache_gib: f64,
    #[command(flatten)]
    rl: TrainArgs,
}

/// Online RL for an agent (`--train`).
#[derive(Args, Debug)]
pub struct TrainArgs {
    /// Serve a LoRA policy and train it on the episodes the agent rewards
    /// over `/v1/rl/groups`.
    #[arg(long)]
    train: bool,
    /// Run directory: config, metrics.jsonl, trajectories, adapter.
    #[arg(long, requires = "train")]
    out: Option<PathBuf>,
    /// Continue the policy saved in `<out>/adapter` (weights and version;
    /// optimizer moments restart).
    #[arg(long, requires = "train", conflicts_with = "init_adapter")]
    resume: bool,
    /// Start from this PEFT LoRA adapter (e.g. an SFT one) at version 0.
    #[arg(long, requires = "train")]
    init_adapter: Option<PathBuf>,
    /// Updates before exiting (0: until stopped; the adapter is saved either way).
    #[arg(long, default_value_t = 0)]
    steps: u64,
    /// Submitted groups per update.
    #[arg(long, default_value_t = 1)]
    groups_per_step: usize,
    /// Max policy versions between sampling and training.
    #[arg(long, default_value_t = 1)]
    max_offpolicyness: u64,
    /// The agent's sampling temperature: requests sampled at another one
    /// (greedy included) are not trained on.
    #[arg(long, default_value_t = 1.0)]
    train_temperature: f32,
    #[arg(long, value_enum, default_value_t = LossArg::Grpo)]
    loss: LossArg,
    #[arg(long, default_value_t = 2e-5)]
    lr: f64,
    #[arg(long, default_value_t = 0.0)]
    kl_coef: f64,
    #[arg(long, default_value_t = 16)]
    rank: usize,
    #[arg(long, default_value_t = 4096)]
    micro_batch_tokens: usize,
    /// Keep the reward of completions cut at max_tokens (default: 0).
    #[arg(long)]
    keep_truncated: bool,
    /// Save the adapter every N updates (and at the end).
    #[arg(long, default_value_t = 10)]
    save_every: u64,
    /// A training micro-batch waits at most this long for an idle engine.
    #[arg(long, default_value_t = 2.0)]
    train_max_wait_s: f64,
    /// Episodes recorded but not yet rewarded, at most (each holds its
    /// prompt's media); the oldest are dropped.
    #[arg(long, default_value_t = 1024)]
    max_open_episodes: usize,
    /// Rewarded groups waiting for the trainer before submissions block
    /// (default: --groups-per-step).
    #[arg(long)]
    max_queued_groups: Option<usize>,
    /// Also store the trajectories' preprocessed media (large).
    #[arg(long)]
    record_media: bool,
}

pub fn run(a: ServeArgs) -> Result<()> {
    if a.rl.train && a.rl.out.is_none() {
        bail!("--train needs --out");
    }
    if a.backend == BackendKind::Mlx {
        archon_mlx::set_cache_limit((a.mlx_cache_gib * (1u64 << 30) as f64) as usize)?;
    }
    dispatch(a.backend, false, Serve(a))
}

struct Serve(ServeArgs);

impl WithBackend for Serve {
    type Output = Result<()>;
    fn run<B: Backend>(self) -> Result<()> {
        serve::<B>(self.0)
    }
}

fn serve<B: Backend>(a: ServeArgs) -> Result<()> {
    let dir = archon_models::checkpoint::resolve(&a.model)?;
    let generation = match a.generation_config {
        GenerationDefaults::Auto => GenerationConfig::read(&dir)?,
        GenerationDefaults::None => GenerationConfig::default(),
    };
    if generation.repetition_penalty.is_some_and(|p| p != 1.0) {
        eprintln!("warning: generation_config repetition_penalty is not implemented and is ignored");
    }
    let processor = Arc::new(archon_models::load_processor(&dir, &ProcessorOptions::default())?);
    let cfg = EngineConfig {
        block_size: a.block_size,
        kv_cache_bytes: (a.kv_cache_gib * (1u64 << 30) as f64) as usize,
        max_num_seqs: a.max_num_seqs,
        max_batched_tokens: a.max_batched_tokens,
        max_model_len: a.max_model_len,
        max_encoder_tokens: a.max_encoder_tokens,
        encoder_cache_bytes: a.encoder_cache_mib << 20,
        prefix_caching: !a.no_prefix_caching,
        seed: a.seed,
        extra_eos: generation.eos_token_ids.clone(),
        ..EngineConfig::default()
    };
    let t0 = Instant::now();
    let opts = LoadOptions { dtype: a.dtype.into() };
    let engine =
        if a.rl.train { spawn::<Grad<B>>(cfg, dir.clone(), opts)? } else { spawn::<B>(cfg, dir.clone(), opts)? };
    let info = engine.info();
    eprintln!(
        "loaded {} ({}, {:?}) in {:.1}s: max_model_len {}, {} KV blocks x {} tokens, eos {:?}",
        dir.display(),
        info.model_type,
        a.backend,
        t0.elapsed().as_secs_f64(),
        info.max_model_len,
        info.num_blocks,
        info.block_size,
        info.eos,
    );
    if !a.no_warmup {
        let t = Instant::now();
        warmup(&engine, &processor)?;
        eprintln!("warmed up in {:.1}s", t.elapsed().as_secs_f64());
    }

    let mut media = MediaPolicy { allow_remote: a.allow_remote_media, ..MediaPolicy::default() };
    if let Some(root) = &a.allowed_local_media_path {
        media =
            media.with_local_root(root).with_context(|| format!("--allowed-local-media-path {}", root.display()))?;
    }
    let defaults = SamplingDefaults::from_generation_config(&generation);
    if a.rl.train
        && (defaults.top_p.is_some_and(|p| p < 1.0)
            || defaults.top_k.is_some_and(|k| k > 0)
            || defaults.min_p.is_some_and(|p| p > 0.0))
    {
        eprintln!(
            "warning: generation_config truncates sampling ({defaults:?}): the behavior policy is not the trained \
             one; consider --generation-config none"
        );
    }
    let config = ServerConfig {
        model_name: a.served_model_name.clone().unwrap_or_else(|| a.model.clone()),
        api_key: a.api_key.clone(),
        media,
        defaults,
        ..ServerConfig::default()
    };
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind((a.host.as_str(), a.port))
            .await
            .with_context(|| format!("binding {}:{}", a.host, a.port))?;
        let addr = listener.local_addr()?;
        if a.rl.train {
            return serve_train::<B>(listener, engine, processor, config, &a).await;
        }
        let state = AppState::new(engine, processor, config)?;
        eprintln!("serving {} on http://{addr}", state.config.model_name);
        archon_server::serve(listener, state, shutdown_signal()).await?;
        eprintln!("stopped");
        Ok(())
    })
}

fn spawn<E: Backend>(cfg: EngineConfig, dir: PathBuf, opts: LoadOptions) -> Result<EngineHandle> {
    Ok(EngineHandle::spawn::<E, _>(cfg, move || {
        archon_models::load::<E>(&dir, &opts).map(|m| Arc::from(m) as Arc<dyn Model<E>>)
    })?)
}

/// Serve and train until the steps are done or a shutdown signal: the run
/// then finishes its step and saves the adapter, and the server drains.
async fn serve_train<B: Backend>(
    listener: tokio::net::TcpListener,
    engine: EngineHandle,
    processor: Arc<Processor>,
    config: ServerConfig,
    a: &ServeArgs,
) -> Result<()> {
    let t = &a.rl;
    let out = t.out.clone().context("--train needs --out")?;
    let recorder = Arc::new(EpisodeRecorder::with_config(RecorderConfig {
        untagged: true,
        temperature: Some(t.train_temperature),
        capacity: Some(t.max_open_episodes),
    }));
    let api = AgentApi::new(engine.clone(), recorder.clone(), t.max_queued_groups.unwrap_or(t.groups_per_step));
    let sink: Arc<dyn InteractionSink> = recorder;
    let state = AppState::with_sink(engine.clone(), processor, config, Some(sink))?;

    let train_cfg = TrainConfig {
        loss: LossConfig { kind: t.loss.into(), kl_coef: t.kl_coef, ..LossConfig::default() },
        optim: AdamWConfig { lr: t.lr, ..AdamWConfig::default() },
        temperature: t.train_temperature,
        micro_batch_tokens: t.micro_batch_tokens,
        ..TrainConfig::default()
    };
    let (rank, seed) = (t.rank, a.seed);
    let start = match (t.resume, &t.init_adapter) {
        (true, _) => Some((out.join("adapter"), true)),
        (false, Some(dir)) => Some((dir.clone(), false)),
        (false, None) => None,
    };
    if let Some((dir, _)) = &start
        && !dir.join("adapter_model.safetensors").is_file()
    {
        bail!("no adapter to start from in {}", dir.display());
    }
    let init = move |m: &Arc<dyn Model<Grad<B>>>| {
        let Some((dir, resume)) = start else {
            let lora = LoraConfig { rank, alpha: 2.0 * rank as f32, ..LoraConfig::default() };
            return Trainer::new(m.clone(), Lora::<B>::init(lora, &m.adapter_sites(), seed)?, train_cfg);
        };
        let mut trainer = Trainer::new(m.clone(), Lora::<B>::load_peft(&dir, &m.adapter_sites())?, train_cfg)?;
        if resume {
            trainer.set_version(Trainer::<B>::saved_version(&dir)?);
        }
        Ok(trainer)
    };
    let run = RunConfig {
        steps: if t.steps == 0 { u64::MAX } else { t.steps },
        groups_per_step: t.groups_per_step,
        max_offpolicyness: t.max_offpolicyness,
        max_inflight: t.groups_per_step * (t.max_offpolicyness as usize + 1),
        train_max_wait_s: Some(t.train_max_wait_s),
        truncation: if t.keep_truncated { Truncation::Keep } else { Truncation::ZeroReward },
        eval_every: 0,
        save_every: t.save_every,
        seed: a.seed,
        out: Some(out.clone()),
        record_trajectories: true,
        record_media: t.record_media,
        log: true,
    };
    std::fs::create_dir_all(&out)?;
    let device = archon_mlx::device_info().ok().map(|d| format!("{} ({})", d.name, d.architecture));
    let meta = json!({
        "mode": "serve --train", "model": a.model, "backend": format!("{:?}", a.backend), "device": device,
        "temperature": t.train_temperature, "loss": format!("{:?}", t.loss), "lr": t.lr, "kl_coef": t.kl_coef,
        "rank": t.rank, "resume": t.resume, "init_adapter": t.init_adapter,
    });
    std::fs::write(out.join("run.json"), serde_json::to_string_pretty(&meta)? + "\n")?;

    let (stop, stopped) = watch::channel(false);
    let until_stopped = move || {
        let mut s = stopped.clone();
        async move {
            let _ = s.wait_for(|&v| v).await;
        }
    };
    tokio::spawn({
        let stop = stop.clone();
        async move {
            shutdown_signal().await;
            stop.send_replace(true);
        }
    });
    eprintln!(
        "serving {} on http://{} and training on rewards posted to /v1/rl/groups (sampled at temperature {}); run in {}",
        state.config.model_name,
        listener.local_addr()?,
        t.train_temperature,
        out.display()
    );
    let hooks = api.hooks(Some(Box::pin(until_stopped())));
    let runner = tokio::spawn(archon_rl::run_with::<B, _>(engine, init, api.clone(), None, run, hooks));
    let server = tokio::spawn(archon_server::serve_with(listener, state, api.router(), until_stopped()));
    let summary = runner.await.context("trainer panicked")?;
    api.close();
    stop.send_replace(true);
    server.await.context("server panicked")??;
    let summary = summary?;
    eprintln!(
        "stopped: {} updates in {:.0}s (policy v{}); adapter in {}",
        summary.steps.len(),
        summary.seconds,
        summary.version,
        out.join("adapter").display()
    );
    Ok(())
}

/// One small image request, so the first client does not pay for kernel
/// compilation.
fn warmup(engine: &EngineHandle, processor: &archon_models::Processor) -> Result<()> {
    let image = RgbImage::new(224, 224, vec![127; 224 * 224 * 3])?;
    let messages = json!([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hi"}]}]);
    let render = RenderOptions { add_generation_prompt: true, ..Default::default() };
    let prompt = processor.prepare(&messages, &render, &[Media::Image(image)])?;
    let media = prompt.media.into_iter().map(|m| MediaItem::new(m.input)).collect();
    let mut req = Request::new(prompt.ids, media, SamplingParams::greedy(2));
    req.cache_salt = Some("archon-warmup".into());
    engine.submit(req).blocking_collect()?;
    Ok(())
}

/// Ctrl-C or SIGTERM starts a graceful shutdown; a second one exits at once.
async fn shutdown_signal() {
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("SIGTERM handler");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
    }
    eprintln!("shutting down (again to force)");
    tokio::spawn(async {
        let _ = tokio::signal::ctrl_c().await;
        std::process::exit(130);
    });
}
