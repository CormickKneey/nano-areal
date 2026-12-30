use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use archon_core::{Backend, DType, Media, Model, RgbImage};
use archon_engine::{EngineConfig, EngineHandle, MediaItem, Request, SamplingParams};
use archon_jepa::{JepaApi, JepaConfig, JepaWorldModel, LossWeights};
use archon_models::{GenerationConfig, LoadOptions, Processor, ProcessorOptions};
use archon_rl::{
    AgentApi, EpisodeRecorder, RecorderConfig, ReloadingSftDataset, RunConfig, SftReplaySource, Truncation,
    read_resume_metrics,
};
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
pub enum KlRef {
    #[value(help = "Anchor KL to raw base weights (adapter off)")]
    Base,
    #[value(help = "Anchor KL to the frozen `--init-adapter` (or resumed initial adapter)")]
    Init,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum GenerationDefaults {
    #[value(help = "Sampling defaults and extra eos ids from `generation_config.json`")]
    Auto,
    #[value(help = "OpenAI defaults (temperature 1, top_p 1) and the model config's eos")]
    None,
}

#[derive(Args, Debug)]
pub struct ServeArgs {
    #[arg(long)]
    #[arg(help = "Checkpoint directory, or an HF repo id already in the hub cache")]
    model: String,
    #[arg(long, value_enum, default_value_t = BackendKind::Mlx)]
    backend: BackendKind,
    #[arg(long, value_enum, default_value_t = Precision::Bf16)]
    #[arg(help = "Compute dtype of unquantized weights and activations")]
    dtype: Precision,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    #[arg(long)]
    #[arg(help = "Model id reported by the API (default: --model)")]
    served_model_name: Option<String>,
    #[arg(long)]
    #[arg(help = "Required as `Authorization: Bearer` or `x-api-key` on API routes")]
    api_key: Option<String>,
    #[arg(long, default_value_t = 16)]
    max_num_seqs: usize,
    #[arg(long, default_value_t = 2.0)]
    #[arg(help = "KV pool size")]
    kv_cache_gib: f64,
    #[arg(long, default_value_t = 2048)]
    #[arg(help = "Tokens per engine step (decodes + prefill chunks)")]
    max_batched_tokens: usize,
    #[arg(long)]
    #[arg(help = "Longest request, prompt + output (default and cap: the KV pool)")]
    max_model_len: Option<usize>,
    #[arg(long, default_value_t = 16)]
    block_size: usize,
    #[arg(long, default_value_t = 2048)]
    #[arg(help = "Media embedding rows encoded per step")]
    max_encoder_tokens: usize,
    #[arg(long, default_value_t = 512)]
    #[arg(help = "Encoder output cache (0 disables it)")]
    encoder_cache_mib: usize,
    #[arg(long)]
    no_prefix_caching: bool,
    #[arg(long, default_value_t = 0)]
    #[arg(help = "Sampling seed of requests without one")]
    seed: u64,
    #[arg(long, value_enum, default_value_t = GenerationDefaults::Auto)]
    generation_config: GenerationDefaults,
    #[arg(long)]
    #[arg(help = "Let requests reference http(s) media (off: SSRF)")]
    allow_remote_media: bool,
    #[arg(long)]
    #[arg(help = "Let requests reference local files under this directory")]
    allowed_local_media_path: Option<PathBuf>,
    #[arg(long)]
    #[arg(help = "Skip the startup request that compiles the kernels")]
    no_warmup: bool,
    #[arg(long, default_value_t = 1.0)]
    #[arg(
        help = "MLX keeps freed GPU buffers for reuse up to this much (MLX's default, the device's memory limit, lets the footprint grow far past the live working set)"
    )]
    mlx_cache_gib: f64,
    #[arg(long)]
    #[arg(help = "Enable System 1 JEPA HTTP routes (/v1/jepa/*) sharing the Engine frozen ViT encoder")]
    enable_jepa: bool,
    #[arg(long)]
    #[arg(help = "Load System 1 JEPA checkpoint directory and mount /v1/jepa/* routes")]
    jepa_checkpoint: Option<PathBuf>,
    #[command(flatten)]
    rl: TrainArgs,
}

#[derive(Args, Debug)]
#[command(about = "Online RL for an agent (`--train`)")]
pub struct TrainArgs {
    #[arg(long)]
    #[arg(help = "Serve a LoRA policy and train it on the episodes the agent rewards over `/v1/rl/groups`")]
    train: bool,
    #[arg(long, alias = "rl-output-dir", requires = "train")]
    #[arg(help = "Run directory: config, metrics.jsonl, trajectories, adapter")]
    out: Option<PathBuf>,
    #[arg(long, requires = "train")]
    #[arg(
        help = "Continue the policy saved in `<out>/adapter` (weights, version, and optimizer state); with `--init-adapter` and `--kl-ref init`, KL stays anchored to `--init-adapter`"
    )]
    resume: bool,
    #[arg(long, requires = "train")]
    #[arg(help = "Start from this PEFT LoRA adapter (e.g. an SFT one) at version 0")]
    init_adapter: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    #[arg(help = "Updates before exiting (0: until stopped; the adapter is saved either way)")]
    steps: u64,
    #[arg(long, default_value_t = 1)]
    #[arg(help = "Submitted groups per update")]
    groups_per_step: usize,
    #[arg(long, default_value_t = 1)]
    #[arg(help = "Max policy versions between sampling and training")]
    max_offpolicyness: u64,
    #[arg(long, default_value_t = 1.0)]
    #[arg(
        help = "The agent's sampling temperature: requests sampled at another one (greedy included) are not trained on"
    )]
    train_temperature: f32,
    #[arg(long, value_enum, default_value_t = LossArg::Grpo)]
    loss: LossArg,
    #[arg(long, default_value_t = 2e-5)]
    lr: f64,
    #[arg(long, default_value_t = 0.0)]
    kl_coef: f64,
    #[arg(long, value_enum, default_value_t = KlRef::Base)]
    #[arg(help = "Reference policy for KL anchoring (`base` = raw weights, `init` = frozen `--init-adapter`)")]
    kl_ref: KlRef,
    #[arg(long)]
    #[arg(help = "Optional post-step KL rollback guard (e.g. `0.12`): restores pre-step LoRA if exceeded")]
    max_kl: Option<f64>,
    #[arg(long, default_value_t = 0)]
    #[arg(help = "Optional deterministic subsample size for post-step KL check (0: full batch)")]
    post_kl_samples: usize,
    #[arg(long, default_value_t = 1)]
    #[arg(help = "Optimizer mini-epochs per collected rollout batch")]
    mini_epochs: usize,
    #[arg(long, requires = "train")]
    #[arg(help = "Optional multimodal SFT JSONL file for replay mixing during RL steps")]
    sft_replay_jsonl: Option<PathBuf>,
    #[arg(long, requires = "sft_replay_jsonl")]
    #[arg(help = "Base directory for relative image paths in `--sft-replay-jsonl`")]
    sft_replay_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 0.0)]
    #[arg(help = "Gradient blend ratio in `[0, 1]` for SFT replay mixing (e.g. `0.15`)")]
    sft_replay_ratio: f64,
    #[arg(long, default_value_t = 2048)]
    #[arg(help = "Max sequence length for SFT replay samples")]
    sft_replay_max_seq_len: usize,
    #[arg(long, default_value_t = 16)]
    rank: usize,
    #[arg(long, default_value_t = 4096)]
    micro_batch_tokens: usize,
    #[arg(long, default_value_t = 0.0)]
    #[arg(help = "Activation tape budget in GiB for tail-layer checkpoint skipping (0: full recompute)")]
    checkpoint_budget_gib: f64,
    #[arg(long)]
    #[arg(help = "Keep the reward of completions cut at max_tokens (default: 0)")]
    keep_truncated: bool,
    #[arg(long, default_value_t = 10)]
    #[arg(help = "Save the adapter every N updates (and at the end)")]
    save_every: u64,
    #[arg(long, default_value_t = 2.0)]
    #[arg(help = "A training micro-batch waits at most this long for an idle engine")]
    train_max_wait_s: f64,
    #[arg(long, default_value_t = 1024)]
    #[arg(
        help = "Episodes recorded but not yet rewarded, at most (each holds its prompt's media); the oldest are dropped"
    )]
    max_open_episodes: usize,
    #[arg(long)]
    #[arg(help = "Rewarded groups waiting for the trainer before submissions block (default: --groups-per-step)")]
    max_queued_groups: Option<usize>,
    #[arg(long)]
    #[arg(help = "Also store the trajectories' preprocessed media (large)")]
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
        let jepa_api = build_jepa_api::<B>(&a, engine.clone(), processor.clone(), false, None)?;
        let jepa_router = jepa_api.as_ref().map_or_else(axum::Router::new, |j| j.router());
        let state = AppState::new(engine, processor, config)?;
        eprintln!("serving {} on http://{addr}", state.config.model_name);
        archon_server::serve_with(listener, state, jepa_router, shutdown_signal()).await?;
        if let Some(j) = jepa_api {
            let _ = j.save_checkpoint();
        }
        eprintln!("stopped");
        Ok(())
    })
}

fn build_jepa_api<B: Backend>(
    a: &ServeArgs,
    engine: EngineHandle,
    processor: Arc<Processor>,
    engine_uses_grad: bool,
    save_dir: Option<PathBuf>,
) -> Result<Option<Arc<JepaApi<B>>>> {
    if !a.enable_jepa && a.jepa_checkpoint.is_none() {
        return Ok(None);
    }
    let resumed_dir =
        save_dir.as_ref().filter(|d| a.rl.resume && d.join("jepa_weights.safetensors").is_file()).cloned();
    let load_dir = resumed_dir.as_ref().or(a.jepa_checkpoint.as_ref());
    let model = match load_dir {
        Some(dir) => JepaWorldModel::<B>::load_checkpoint(dir)?,
        None => JepaWorldModel::<B>::new(JepaConfig::system1_default(), a.seed)?,
    };
    let api = JepaApi::with_shared_vit(
        model,
        AdamWConfig { lr: 5e-5, weight_decay: 1e-2, ..AdamWConfig::default() },
        LossWeights::default(),
        engine,
        processor,
        engine_uses_grad,
    )?;
    if let Some(dir) = load_dir
        && let Some(meta) = JepaApi::<B>::read_checkpoint_meta(dir)
    {
        api.seed_progress(meta.steps, meta.last_step);
    }
    if let Some(dir) = save_dir {
        api.configure_persistence(dir, 1);
    }
    Ok(Some(api))
}

fn spawn<E: Backend>(cfg: EngineConfig, dir: PathBuf, opts: LoadOptions) -> Result<EngineHandle> {
    Ok(EngineHandle::spawn::<E, _>(cfg, move || {
        archon_models::load::<E>(&dir, &opts).map(|m| Arc::from(m) as Arc<dyn Model<E>>)
    })?)
}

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
    let sft_replay: Option<Arc<dyn SftReplaySource>> = match &t.sft_replay_jsonl {
        Some(path) => Some(Arc::new(ReloadingSftDataset::open(
            path,
            t.sft_replay_dir.clone(),
            processor.clone(),
            Some(t.sft_replay_max_seq_len),
        )?)),
        None if t.sft_replay_ratio > 0.0 => bail!("--sft-replay-ratio > 0 requires --sft-replay-jsonl"),
        None => None,
    };
    let jepa_api = build_jepa_api::<B>(a, engine.clone(), processor.clone(), true, Some(out.join("jepa")))?;
    let jepa_router = jepa_api.as_ref().map_or_else(axum::Router::new, |j| j.router());
    let state = AppState::with_sink(engine.clone(), processor, config, Some(sink))?;

    let train_cfg = TrainConfig {
        loss: LossConfig { kind: t.loss.into(), kl_coef: t.kl_coef, ..LossConfig::default() },
        optim: AdamWConfig { lr: t.lr, ..AdamWConfig::default() },
        temperature: t.train_temperature,
        micro_batch_tokens: t.micro_batch_tokens,
        checkpoint_budget_bytes: (t.checkpoint_budget_gib * (1u64 << 30) as f64) as usize,
        ..TrainConfig::default()
    };
    let (rank, seed, kl_ref) = (t.rank, a.seed, t.kl_ref);
    let resume_dir = out.join("adapter");
    let has_saved = t.resume && resume_dir.join("adapter_model.safetensors").is_file();
    if t.resume && !has_saved && t.init_adapter.is_none() {
        bail!("no adapter to resume from in {}", resume_dir.display());
    }
    if let Some(dir) = &t.init_adapter
        && !dir.join("adapter_model.safetensors").is_file()
    {
        bail!("no adapter to start from in {}", dir.display());
    }
    let policy_start: Option<(PathBuf, bool)> =
        if has_saved { Some((resume_dir.clone(), true)) } else { t.init_adapter.clone().map(|dir| (dir, false)) };
    let ref_start: Option<PathBuf> = if kl_ref == KlRef::Init {
        let r = t.init_adapter.clone().or_else(|| has_saved.then(|| resume_dir.clone()));
        if r.is_none() {
            bail!("--kl-ref init requires --init-adapter or --resume");
        }
        r
    } else {
        None
    };
    let (resumed_steps, resumed_last) = if has_saved {
        let (steps, last) = read_resume_metrics(&out)?;
        let saved_ver = Trainer::<B>::saved_version(&resume_dir).unwrap_or(0);
        let steps = steps.max(saved_ver);
        api.seed_progress(steps, last.clone());
        (steps, last)
    } else {
        (0, None)
    };
    let init = move |m: &Arc<dyn Model<Grad<B>>>| {
        let Some((dir, resuming)) = policy_start else {
            let lora = LoraConfig { rank, alpha: 2.0 * rank as f32, ..LoraConfig::default() };
            return Trainer::new(m.clone(), Lora::<B>::init(lora, &m.adapter_sites(), seed)?, train_cfg);
        };
        let loaded = Lora::<B>::load_peft(&dir, &m.adapter_sites())?;
        let ref_lora = match &ref_start {
            Some(ref_dir) if ref_dir == &dir => Some(loaded.clone()),
            Some(ref_dir) => Some(Lora::<B>::load_peft(ref_dir, &m.adapter_sites())?),
            None => None,
        };
        let mut trainer = Trainer::new(m.clone(), loaded, train_cfg)?;
        if let Some(ref_ad) = ref_lora {
            trainer.set_ref_adapter(Some(ref_ad))?;
        }
        if resuming {
            trainer.restore_saved(&dir)?;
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
        mini_epochs: t.mini_epochs,
        max_kl: t.max_kl,
        post_kl_samples: t.post_kl_samples,
        sft_replay_ratio: t.sft_replay_ratio,
        start_step: resumed_steps,
    };
    std::fs::create_dir_all(&out)?;
    let device = archon_mlx::device_info().ok().map(|d| format!("{} ({})", d.name, d.architecture));
    let meta = json!({
        "mode": "serve --train", "model": a.model, "backend": format!("{:?}", a.backend), "device": device,
        "temperature": t.train_temperature, "loss": format!("{:?}", t.loss), "lr": t.lr, "kl_coef": t.kl_coef,
        "kl_ref": format!("{:?}", t.kl_ref), "max_kl": t.max_kl, "post_kl_samples": t.post_kl_samples,
        "mini_epochs": t.mini_epochs, "sft_replay_jsonl": t.sft_replay_jsonl, "sft_replay_ratio": t.sft_replay_ratio,
        "rank": t.rank, "resume": t.resume, "resumed_steps": resumed_steps, "has_resumed_last": resumed_last.is_some(),
        "init_adapter": t.init_adapter,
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
    let mut hooks = api.hooks(Some(Box::pin(until_stopped())));
    hooks.sft_replay = sft_replay;
    let extra = api.router().merge(jepa_router);
    let runner = tokio::spawn(archon_rl::run_with::<B, _>(engine, init, api.clone(), None, run, hooks));
    let server = tokio::spawn(archon_server::serve_with(listener, state, extra, until_stopped()));
    let summary = runner.await.context("trainer panicked")?;
    api.close();
    stop.send_replace(true);
    server.await.context("server panicked")??;
    if let Some(j) = jepa_api {
        let _ = j.save_checkpoint();
    }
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
