use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use archon_core::{Backend, DType, Tensor};
use archon_jepa::{
    ActionInput, JEPA_HUD_DIM, JepaConfig, JepaTrainer, JepaWorldModel, LossWeights, ScoreWeights, evaluate_model,
    load_transitions_jsonl,
};
use archon_train::AdamWConfig;
use clap::{Args, Subcommand};
use serde_json::json;

use crate::backends::{BackendKind, WithBackend, dispatch};

#[derive(Subcommand, Debug)]
pub enum JepaCmd {
    #[command(about = "Train System 1 Action-Conditioned JEPA from pure-vision transitions JSONL")]
    Train(TrainJepaArgs),
    #[command(about = "Evaluate a JEPA checkpoint on held-out pure-vision transitions JSONL")]
    Eval(EvalJepaArgs),
    #[command(about = "Benchmark System 1 JEPA candidate scoring latency and memory footprint")]
    Bench(BenchJepaArgs),
}

#[derive(Args, Debug)]
pub struct TrainJepaArgs {
    #[arg(long)]
    #[arg(help = "Training transitions JSONL file")]
    train_jsonl: PathBuf,
    #[arg(long)]
    #[arg(help = "Optional held-out validation transitions JSONL file")]
    val_jsonl: Option<PathBuf>,
    #[arg(long)]
    #[arg(help = "Output directory for checkpoint, metrics.jsonl, and summary.json")]
    out: PathBuf,
    #[arg(long)]
    #[arg(help = "Optional checkpoint directory to resume from")]
    resume: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = BackendKind::Mlx)]
    backend: BackendKind,
    #[arg(long, default_value_t = 20)]
    epochs: usize,
    #[arg(long, default_value_t = 64)]
    batch_size: usize,
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    #[arg(long, default_value_t = 1e-4)]
    weight_decay: f64,
    #[arg(long, default_value_t = 1.0)]
    max_grad_norm: f64,
    #[arg(long)]
    #[arg(help = "Visual feature dimension (default: inferred from first transition)")]
    vision_dim: Option<usize>,
    #[arg(long, default_value_t = 512)]
    latent_dim: usize,
    #[arg(long, default_value_t = 1536)]
    hidden_dim: usize,
    #[arg(long, default_value_t = 512)]
    head_hidden_dim: usize,
    #[arg(long, default_value_t = 2)]
    encoder_blocks: usize,
    #[arg(long, default_value_t = 2)]
    predictor_blocks: usize,
    #[arg(long, default_value_t = 0.996)]
    ema_tau: f64,
    #[arg(long, default_value_t = 1.0)]
    lambda_var: f64,
    #[arg(long, default_value_t = 0.1)]
    lambda_cov: f64,
    #[arg(long, default_value_t = 1.0)]
    lambda_causal: f64,
    #[arg(long, default_value_t = 1.0)]
    lambda_value: f64,
    #[arg(long, default_value_t = 0.25)]
    lambda_policy: f64,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 1.0)]
    mlx_cache_gib: f64,
}

#[derive(Args, Debug)]
pub struct EvalJepaArgs {
    #[arg(long)]
    checkpoint: PathBuf,
    #[arg(long)]
    data: PathBuf,
    #[arg(long, value_enum, default_value_t = BackendKind::Mlx)]
    backend: BackendKind,
    #[arg(long)]
    out_json: Option<PathBuf>,
    #[arg(long, default_value_t = 1.0)]
    mlx_cache_gib: f64,
}

#[derive(Args, Debug)]
pub struct BenchJepaArgs {
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = BackendKind::Mlx)]
    backend: BackendKind,
    #[arg(long, default_value_t = 16)]
    candidates: usize,
    #[arg(long, default_value_t = 50)]
    iters: usize,
    #[arg(long, default_value_t = 3584)]
    vision_dim: usize,
    #[arg(long)]
    out_json: Option<PathBuf>,
    #[arg(long, default_value_t = 1.0)]
    mlx_cache_gib: f64,
}

pub fn run(cmd: JepaCmd) -> Result<()> {
    match cmd {
        JepaCmd::Train(a) => {
            if a.backend == BackendKind::Mlx {
                archon_mlx::set_cache_limit((a.mlx_cache_gib * (1u64 << 30) as f64) as usize)?;
            }
            dispatch(a.backend, false, RunTrain(a))
        }
        JepaCmd::Eval(a) => {
            if a.backend == BackendKind::Mlx {
                archon_mlx::set_cache_limit((a.mlx_cache_gib * (1u64 << 30) as f64) as usize)?;
            }
            dispatch(a.backend, false, RunEval(a))
        }
        JepaCmd::Bench(a) => {
            if a.backend == BackendKind::Mlx {
                archon_mlx::set_cache_limit((a.mlx_cache_gib * (1u64 << 30) as f64) as usize)?;
            }
            dispatch(a.backend, false, RunBench(a))
        }
    }
}

struct RunTrain(TrainJepaArgs);
struct RunEval(EvalJepaArgs);
struct RunBench(BenchJepaArgs);

impl WithBackend for RunTrain {
    type Output = Result<()>;
    fn run<B: Backend>(self) -> Result<()> {
        train_jepa::<B>(self.0)
    }
}

impl WithBackend for RunEval {
    type Output = Result<()>;
    fn run<B: Backend>(self) -> Result<()> {
        eval_jepa::<B>(self.0)
    }
}

impl WithBackend for RunBench {
    type Output = Result<()>;
    fn run<B: Backend>(self) -> Result<()> {
        bench_jepa::<B>(self.0)
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn shuffle_indices(n: usize, seed: u64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    let mut rng = splitmix64(seed);
    for i in (1..n).rev() {
        rng = splitmix64(rng);
        let j = (rng as usize) % (i + 1);
        idx.swap(i, j);
    }
    idx
}

fn train_jepa<B: Backend>(a: TrainJepaArgs) -> Result<()> {
    let train_data =
        load_transitions_jsonl(&a.train_jsonl).with_context(|| format!("loading {}", a.train_jsonl.display()))?;
    if train_data.is_empty() {
        bail!("training dataset {} is empty", a.train_jsonl.display());
    }
    let val_data = match &a.val_jsonl {
        Some(p) => load_transitions_jsonl(p).with_context(|| format!("loading {}", p.display()))?,
        None => Vec::new(),
    };

    let inferred_vis = a.vision_dim.unwrap_or(train_data[0].vision_t.len());
    let inferred_hud = train_data[0].hud_t.len().max(JEPA_HUD_DIM);
    let optim_cfg = AdamWConfig {
        lr: a.lr,
        weight_decay: a.weight_decay,
        max_grad_norm: Some(a.max_grad_norm),
        ..AdamWConfig::default()
    };
    let loss_weights = LossWeights {
        lambda_var: a.lambda_var,
        lambda_cov: a.lambda_cov,
        lambda_causal: a.lambda_causal,
        lambda_value: a.lambda_value,
        lambda_policy: a.lambda_policy,
        ..LossWeights::default()
    };

    let model = if let Some(dir) = &a.resume {
        JepaWorldModel::<B>::load_checkpoint(dir)?
    } else {
        let cfg = JepaConfig {
            vision_dim: inferred_vis,
            hud_dim: inferred_hud,
            latent_dim: a.latent_dim,
            hidden_dim: a.hidden_dim,
            head_hidden_dim: a.head_hidden_dim,
            num_encoder_blocks: a.encoder_blocks,
            num_predictor_blocks: a.predictor_blocks,
            ema_tau: a.ema_tau,
            ..JepaConfig::system1_default()
        };
        JepaWorldModel::<B>::new(cfg, a.seed)?
    };
    let trainable_params = model.trainable_param_count();
    let total_params = model.total_param_count();
    let mut trainer = JepaTrainer::new(model, optim_cfg, loss_weights)?;

    std::fs::create_dir_all(&a.out)?;
    let metrics_path = a.out.join("metrics.jsonl");
    let mut metrics_lines = Vec::new();
    let t0 = Instant::now();
    let mut first_loss = None;
    let mut last_metrics = None;
    let bs = a.batch_size.max(2);

    eprintln!(
        "jepa train ({:?}): {} train, {} val, {:.2}M trainable ({:.2}M total) params, {} epochs, bs={}",
        a.backend,
        train_data.len(),
        val_data.len(),
        trainable_params as f64 / 1e6,
        total_params as f64 / 1e6,
        a.epochs,
        bs
    );

    let total_expected_steps = (train_data.len() / bs).max(1) * a.epochs.max(1);
    let mut global_step = 0usize;

    for epoch in 0..a.epochs {
        let order = shuffle_indices(train_data.len(), a.seed.wrapping_add(epoch as u64 * 1009));
        let mut ep_loss = 0.0;
        let mut ep_mse = 0.0;
        let mut ep_causal = 0.0;
        let mut ep_val = 0.0;
        let mut ep_std = 0.0;
        let mut ep_batches = 0usize;

        for chunk in order.chunks(bs) {
            if chunk.len() < 2 {
                continue;
            }
            let prog = (global_step as f64 / total_expected_steps.max(1) as f64).min(1.0);
            let lr_cur = a.lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()));
            trainer.optim.set_lr(lr_cur);
            global_step += 1;
            let batch: Vec<_> = chunk.iter().map(|&i| train_data[i].clone()).collect();
            let m = trainer.train_step(&batch)?;
            if first_loss.is_none() {
                first_loss = Some(m.total_loss);
            }
            last_metrics = Some(m);
            ep_loss += m.total_loss;
            ep_mse += m.jepa_mse;
            ep_causal += m.causal_bce;
            ep_val += m.value_loss;
            ep_std += m.latent_std_mean;
            ep_batches += 1;
            metrics_lines.push(serde_json::to_string(&m)?);
        }
        if ep_batches > 0 {
            let n = ep_batches as f64;
            eprintln!(
                "epoch {:02}/{:02}: loss={:.4} mse={:.4} causal={:.4} val={:.4} std={:.3}",
                epoch + 1,
                a.epochs,
                ep_loss / n,
                ep_mse / n,
                ep_causal / n,
                ep_val / n,
                ep_std / n
            );
        }
    }

    std::fs::write(&metrics_path, metrics_lines.join("\n") + "\n")?;
    let ckpt_dir = a.out.join("checkpoint");
    trainer.model.save_checkpoint(&ckpt_dir)?;
    let val_eval = if !val_data.is_empty() { Some(trainer.evaluate(&val_data)?) } else { None };
    let train_eval = trainer.evaluate(&train_data[..train_data.len().min(512)])?;
    let peak_ram_gib = archon_mlx::memory_stats().ok().map(|m| m.peak as f64 / (1u64 << 30) as f64);

    let summary = json!({
        "backend": format!("{:?}", a.backend),
        "train_count": train_data.len(),
        "val_count": val_data.len(),
        "epochs": a.epochs,
        "steps": trainer.steps(),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "initial_loss": first_loss,
        "last_step": last_metrics,
        "train_eval": train_eval,
        "val_eval": val_eval,
        "peak_mlx_gib": peak_ram_gib,
        "elapsed_s": t0.elapsed().as_secs_f64(),
        "checkpoint_dir": ckpt_dir.display().to_string(),
    });
    let summary_text = serde_json::to_string_pretty(&summary)? + "\n";
    std::fs::write(a.out.join("summary.json"), &summary_text)?;
    println!("{summary_text}");
    Ok(())
}

fn eval_jepa<B: Backend>(a: EvalJepaArgs) -> Result<()> {
    let model = JepaWorldModel::<B>::load_checkpoint(&a.checkpoint)?;
    let data = load_transitions_jsonl(&a.data)?;
    let metrics = evaluate_model(&model, &data)?;
    let peak_ram_gib = archon_mlx::memory_stats().ok().map(|m| m.peak as f64 / (1u64 << 30) as f64);
    let report = json!({
        "backend": format!("{:?}", a.backend),
        "checkpoint": a.checkpoint.display().to_string(),
        "data": a.data.display().to_string(),
        "trainable_params": model.trainable_param_count(),
        "total_params": model.total_param_count(),
        "metrics": metrics,
        "peak_mlx_gib": peak_ram_gib,
    });
    let text = serde_json::to_string_pretty(&report)? + "\n";
    if let Some(p) = a.out_json {
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(p, &text)?;
    }
    println!("{text}");
    Ok(())
}

fn bench_jepa<B: Backend>(a: BenchJepaArgs) -> Result<()> {
    let model = match &a.checkpoint {
        Some(dir) => JepaWorldModel::<B>::load_checkpoint(dir)?,
        None => {
            let cfg = JepaConfig { vision_dim: a.vision_dim, ..JepaConfig::system1_default() };
            JepaWorldModel::<B>::new(cfg, 42)?
        }
    };
    let z = Tensor::<B>::zeros(&[1, model.cfg.latent_dim], DType::F32)?;
    z.eval()?;
    let cands: Vec<ActionInput> = (0..a.candidates.max(1))
        .map(|k| ActionInput {
            op: if k % 3 == 0 {
                "BUY".into()
            } else if k % 3 == 1 {
                "PLAY".into()
            } else {
                "REFRESH".into()
            },
            slot_index: (k % 7) as i32,
            target_slot_index: 0,
            x1: 0.3 + 0.03 * (k as f32),
            y1: 0.36,
            x2: 0.5,
            y2: 0.55,
            is_drag: k % 3 != 2,
            label: format!("cand-{k}"),
        })
        .collect();
    let weights = ScoreWeights::default();
    for _ in 0..5 {
        let _ = model.score_candidates(&z, &cands, None, &weights)?;
    }
    let mut times = Vec::with_capacity(a.iters.max(1));
    for _ in 0..a.iters.max(1) {
        let t = Instant::now();
        let _ = model.score_candidates(&z, &cands, None, &weights)?;
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|x, y| x.total_cmp(y));
    let mean_ms = times.iter().sum::<f64>() / times.len() as f64;
    let p50_ms = times[times.len() / 2];
    let p95_ms = times[((times.len() as f64 * 0.95) as usize).min(times.len() - 1)];
    let peak_mlx_gib = archon_mlx::memory_stats().ok().map(|m| m.peak as f64 / (1u64 << 30) as f64);
    let report = json!({
        "backend": format!("{:?}", a.backend),
        "candidates": cands.len(),
        "iters": times.len(),
        "trainable_params": model.trainable_param_count(),
        "total_params": model.total_param_count(),
        "mean_ms": mean_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "peak_mlx_gib": peak_mlx_gib,
    });
    let text = serde_json::to_string_pretty(&report)? + "\n";
    if let Some(p) = a.out_json {
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(p, &text)?;
    }
    println!("{text}");
    Ok(())
}
