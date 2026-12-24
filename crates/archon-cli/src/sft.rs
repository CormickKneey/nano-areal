use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use archon_core::{Backend, Model};
use archon_models::{LoadOptions, ProcessorOptions};
use archon_rl::{SftConfig, SftDataset, run_sft};
use archon_train::Grad;
use clap::Args;

use crate::backends::{BackendKind, WithBackend, dispatch};
use crate::serve::Precision;

#[derive(Args, Debug)]
pub struct SftArgs {
    #[arg(long)]
    #[arg(help = "Checkpoint directory, or an HF repo id already in the hub cache")]
    model: String,
    #[arg(long, value_enum, default_value_t = BackendKind::Mlx)]
    backend: BackendKind,
    #[arg(long, value_enum, default_value_t = Precision::Bf16)]
    #[arg(help = "Compute dtype of unquantized weights and activations")]
    dtype: Precision,
    #[arg(long)]
    #[arg(help = "Multimodal JSONL training file (`messages` + optional `images`)")]
    data: PathBuf,
    #[arg(long)]
    #[arg(help = "Base directory for relative image paths in `--data` (default: parent of `--data`)")]
    dataset_dir: Option<PathBuf>,
    #[arg(long)]
    #[arg(help = "Output directory (`<out>/adapter/` PEFT files + `sft_summary.json`)")]
    out: PathBuf,
    #[arg(long)]
    #[arg(help = "Optional PEFT LoRA adapter to initialize from")]
    init_adapter: Option<PathBuf>,
    #[arg(long, default_value_t = 2)]
    epochs: usize,
    #[arg(long, default_value_t = 5e-5)]
    lr: f64,
    #[arg(long = "lora-rank", alias = "rank", default_value_t = 16)]
    lora_rank: usize,
    #[arg(long)]
    #[arg(help = "LoRA alpha (default: `2 * lora_rank`)")]
    lora_alpha: Option<f32>,
    #[arg(long, default_value_t = 2048)]
    max_seq_len: usize,
    #[arg(long, default_value_t = 4)]
    #[arg(help = "Sequences accumulated per optimizer update")]
    grad_accum: usize,
    #[arg(long, default_value_t = 4096)]
    micro_batch_tokens: usize,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value_t = 1.0)]
    mlx_cache_gib: f64,
}

pub fn run(a: SftArgs) -> Result<()> {
    if a.backend == BackendKind::Mlx {
        archon_mlx::set_cache_limit((a.mlx_cache_gib * (1u64 << 30) as f64) as usize)?;
    }
    dispatch(a.backend, false, Sft(a))
}

struct Sft(SftArgs);

impl WithBackend for Sft {
    type Output = Result<()>;
    fn run<B: Backend>(self) -> Result<()> {
        sft::<B>(self.0)
    }
}

fn sft<B: Backend>(a: SftArgs) -> Result<()> {
    let dir = archon_models::checkpoint::resolve(&a.model)?;
    let processor = Arc::new(archon_models::load_processor(&dir, &ProcessorOptions::default())?);
    let dataset = SftDataset::load(&a.data, a.dataset_dir.clone(), processor, Some(a.max_seq_len))?;
    let opts = LoadOptions { dtype: a.dtype.into() };
    let model: Arc<dyn Model<Grad<B>>> = Arc::from(archon_models::load::<Grad<B>>(&dir, &opts)?);
    let cfg = SftConfig {
        epochs: a.epochs,
        lr: a.lr,
        rank: a.lora_rank,
        alpha: a.lora_alpha.unwrap_or(2.0 * a.lora_rank as f32),
        max_seq_len: Some(a.max_seq_len),
        grad_accum: a.grad_accum,
        micro_batch_tokens: a.micro_batch_tokens,
        seed: a.seed,
        init_adapter: a.init_adapter,
        out: a.out,
        log: true,
    };
    let summary = run_sft::<B>(model, &dataset, &cfg)?;
    eprintln!(
        "sft done: {} steps across {} epochs, loss {:.4} -> {:.4} in {:.1}s; adapter in {}",
        summary.total_steps,
        summary.epochs.len(),
        summary.initial_loss,
        summary.final_loss,
        summary.seconds,
        summary.adapter_dir.display()
    );
    Ok(())
}
