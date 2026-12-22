//! `archon rl`: single-turn GRPO with a verifiable reward on a parquet
//! dataset of (prompt, answer, images) rows, rolling out and training in one
//! process on the serving checkpoint. Defaults are CLEVR-count
//! (`leonardPKU/clevr_cogen_a_train` layout: `problem` with an `<image>`
//! marker, `answer`, `images: [{bytes, path}]`).

use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use archon_core::{Backend, Media, Model};
use archon_engine::{EngineConfig, EngineHandle, MediaItem, SamplingParams};
use archon_models::{LoadOptions, Processor, ProcessorOptions};
use archon_rl::{ChoiceMatch, NumberMatch, Reward, RunConfig, SingleTurn, SingleTurnEval, Task, Tasks, Truncation};
use archon_tokenizer::RenderOptions;
use archon_train::{AdamWConfig, Grad, Lora, LoraConfig, LossConfig, LossKind, TrainConfig, Trainer};
use clap::{Args, ValueEnum};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::{Field, Row};
use serde_json::json;

use crate::backends::{BackendKind, WithBackend, dispatch};
use crate::serve::Precision;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum RewardKind {
    /// The `<answer>` tag holds the reference number.
    Number,
    /// The `<answer>` tag picks the reference option letter.
    Choice,
}

#[derive(Args, Debug)]
pub struct RlArgs {
    /// Checkpoint directory, or an HF repo id already in the hub cache.
    #[arg(long)]
    model: String,
    #[arg(long, value_enum, default_value_t = BackendKind::Mlx)]
    backend: BackendKind,
    #[arg(long, value_enum, default_value_t = Precision::Bf16)]
    dtype: Precision,
    /// Training rows (parquet).
    #[arg(long)]
    train: PathBuf,
    /// Evaluation rows (parquet); no evaluation without.
    #[arg(long)]
    test: Option<PathBuf>,
    /// Rows read from --train (the shuffle visits them all each epoch).
    #[arg(long, default_value_t = 1024)]
    train_limit: usize,
    /// Rows evaluated from --test (greedy, one sample each).
    #[arg(long, default_value_t = 200)]
    test_limit: usize,
    #[arg(long, default_value = "problem")]
    prompt_column: String,
    #[arg(long, default_value = "answer")]
    answer_column: String,
    #[arg(long, default_value = "images")]
    image_column: String,
    /// Appended to every prompt.
    #[arg(
        long,
        default_value = " Output the thinking process in <think> </think> and final answer (number) in <answer> </answer> tags."
    )]
    instruction: String,
    #[arg(long, value_enum, default_value_t = RewardKind::Number)]
    reward: RewardKind,
    /// Updates (0: evaluate the base policy only).
    #[arg(long, default_value_t = 30)]
    steps: u64,
    /// Prompts per update.
    #[arg(long, default_value_t = 8)]
    groups_per_step: usize,
    /// Samples per prompt (the GRPO group).
    #[arg(long, default_value_t = 8)]
    group_size: usize,
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,
    #[arg(long, default_value_t = 1.0)]
    temperature: f32,
    /// Max policy versions between sampling and training (0: synchronous).
    #[arg(long, default_value_t = 1)]
    max_offpolicyness: u64,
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
    /// Keep the reward of completions cut at --max-tokens (default: 0).
    #[arg(long)]
    keep_truncated: bool,
    #[arg(long, default_value_t = 5)]
    eval_every: u64,
    /// Save the adapter every N updates (and at the end).
    #[arg(long, default_value_t = 10)]
    save_every: u64,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Run directory: config, metrics.jsonl, evals.jsonl, trajectories, adapter.
    #[arg(long)]
    out: PathBuf,
    /// Also store the rollouts' preprocessed media (large).
    #[arg(long)]
    record_media: bool,
    #[arg(long, default_value_t = 32)]
    max_num_seqs: usize,
    #[arg(long, default_value_t = 4.0)]
    kv_cache_gib: f64,
    #[arg(long, default_value_t = 2048)]
    max_batched_tokens: usize,
    #[arg(long, default_value_t = 1.0)]
    mlx_cache_gib: f64,
    /// Print the first N prepared tasks and exit.
    #[arg(long)]
    inspect: Option<usize>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum LossArg {
    Grpo,
    Drgrpo,
    Cispo,
    Gspo,
}

impl From<LossArg> for LossKind {
    fn from(l: LossArg) -> Self {
        match l {
            LossArg::Grpo => LossKind::Grpo,
            LossArg::Drgrpo => LossKind::DrGrpo,
            LossArg::Cispo => LossKind::Cispo,
            LossArg::Gspo => LossKind::Gspo,
        }
    }
}

pub fn run(a: RlArgs) -> Result<()> {
    if a.backend == BackendKind::Mlx {
        archon_mlx::set_cache_limit((a.mlx_cache_gib * (1u64 << 30) as f64) as usize)?;
    }
    dispatch(a.backend, false, Rl(a))
}

struct Rl(RlArgs);

impl WithBackend for Rl {
    type Output = Result<()>;
    fn run<B: Backend>(self) -> Result<()> {
        rl::<B>(self.0)
    }
}

/// One dataset row, media still encoded.
struct RowData {
    id: String,
    prompt: String,
    answer: String,
    images: Vec<Vec<u8>>,
}

/// Parquet rows rendered with the model's processor on demand (decoding and
/// resizing happen on the rollout's blocking thread, not up front).
struct ParquetTasks {
    rows: Vec<RowData>,
    processor: Arc<Processor>,
    instruction: String,
}

fn text_of(f: &Field) -> Option<String> {
    match f {
        Field::Str(s) => Some(s.clone()),
        Field::Bytes(b) => std::str::from_utf8(b.data()).ok().map(str::to_string),
        Field::Byte(_) | Field::Short(_) | Field::Int(_) | Field::Long(_) => Some(f.to_string()),
        Field::UByte(_) | Field::UShort(_) | Field::UInt(_) | Field::ULong(_) => Some(f.to_string()),
        Field::Float(_) | Field::Double(_) => Some(f.to_string()),
        _ => None,
    }
}

/// Encoded images of a column: a list of `{bytes, path}` structs, a single
/// struct, or raw bytes.
fn images_of(f: &Field, out: &mut Vec<Vec<u8>>) {
    match f {
        Field::Bytes(b) => out.push(b.data().to_vec()),
        Field::Group(row) => {
            if let Some((_, Field::Bytes(b))) = row.get_column_iter().find(|(n, _)| *n == "bytes") {
                out.push(b.data().to_vec());
            }
        }
        Field::ListInternal(list) => list.elements().iter().for_each(|e| images_of(e, out)),
        _ => {}
    }
}

fn column<'a>(row: &'a Row, name: &str) -> Option<&'a Field> {
    row.get_column_iter().find(|(n, _)| *n == name).map(|(_, f)| f)
}

fn read_rows(path: &PathBuf, limit: usize, a: &RlArgs) -> Result<Vec<RowData>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let reader = SerializedFileReader::new(file).with_context(|| format!("reading {}", path.display()))?;
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut rows = Vec::new();
    for (i, row) in reader.get_row_iter(None)?.take(limit).enumerate() {
        let row = row?;
        let field =
            |name: &str| column(&row, name).ok_or_else(|| anyhow::anyhow!("{}: no column {name}", path.display()));
        let prompt = text_of(field(&a.prompt_column)?).context("prompt column is not text")?;
        let answer = text_of(field(&a.answer_column)?).context("answer column is not text")?;
        let mut images = Vec::new();
        if let Some(f) = column(&row, &a.image_column) {
            images_of(f, &mut images);
        }
        rows.push(RowData { id: format!("{stem}:{i}"), prompt, answer, images });
    }
    if rows.is_empty() {
        bail!("{}: no rows", path.display());
    }
    Ok(rows)
}

impl Tasks for ParquetTasks {
    fn len(&self) -> usize {
        self.rows.len()
    }

    fn get(&self, i: usize) -> archon_core::Result<Task> {
        let r = self.rows.get(i).ok_or_else(|| archon_core::Error::invalid(format!("no task {i}")))?;
        let media: Vec<Media> = r
            .images
            .iter()
            .map(|b| archon_media::decode_image(b).map(Media::Image))
            .collect::<archon_core::Result<_>>()?;
        let text = r.prompt.replace("<image>", "").trim().to_string() + &self.instruction;
        let mut content: Vec<serde_json::Value> = media.iter().map(|_| json!({"type": "image"})).collect();
        content.push(json!({"type": "text", "text": text}));
        let messages = json!([{"role": "user", "content": content}]);
        let opts = RenderOptions { add_generation_prompt: true, ..RenderOptions::default() };
        let p = self.processor.prepare(&messages, &opts, &media)?;
        Ok(Task {
            id: r.id.clone(),
            prompt: p.ids,
            media: p.media.into_iter().map(|m| MediaItem::new(m.input)).collect(),
            answer: r.answer.clone(),
        })
    }
}

fn rl<B: Backend>(a: RlArgs) -> Result<()> {
    let dir = archon_models::checkpoint::resolve(&a.model)?;
    let processor = Arc::new(archon_models::load_processor(&dir, &ProcessorOptions::default())?);
    let train: Arc<dyn Tasks> = Arc::new(ParquetTasks {
        rows: read_rows(&a.train, a.train_limit, &a)?,
        processor: processor.clone(),
        instruction: a.instruction.clone(),
    });
    let test: Option<Arc<dyn Tasks>> = match &a.test {
        Some(p) => Some(Arc::new(ParquetTasks {
            rows: read_rows(p, a.test_limit, &a)?,
            processor: processor.clone(),
            instruction: a.instruction.clone(),
        })),
        None => None,
    };
    if let Some(n) = a.inspect {
        for i in 0..n.min(train.len()) {
            let t = train.get(i)?;
            let grids: Vec<_> = t.media.iter().map(|m| m.input.meta.grid).collect();
            let text = processor.chat().tokenizer().decode(&t.prompt, false)?;
            let text = text.replace("<|image_pad|>", "");
            println!("{} answer {:?}: {} prompt tokens, media {grids:?}\n{text}\n", t.id, t.answer, t.prompt.len());
        }
        return Ok(());
    }
    let reward: Arc<dyn Reward> = match a.reward {
        RewardKind::Number => Arc::new(NumberMatch),
        RewardKind::Choice => Arc::new(ChoiceMatch),
    };
    let tok = processor.clone();
    let decode = Arc::new(move |ids: &[u32]| tok.chat().tokenizer().decode(ids, true).unwrap_or_default());
    let sampling = SamplingParams { temperature: a.temperature, max_tokens: a.max_tokens, ..SamplingParams::default() };
    let env = Arc::new(SingleTurn {
        tasks: train,
        reward: reward.clone(),
        decode: decode.clone(),
        group_size: a.group_size,
        sampling: sampling.clone(),
    });
    let evaluator = test.map(|tasks| {
        Arc::new(SingleTurnEval {
            tasks,
            reward,
            decode,
            sampling: SamplingParams::greedy(a.max_tokens),
            limit: None,
            concurrency: a.max_num_seqs,
            examples: 8,
        }) as Arc<dyn archon_rl::Evaluator>
    });

    let cfg = EngineConfig {
        kv_cache_bytes: (a.kv_cache_gib * (1u64 << 30) as f64) as usize,
        max_num_seqs: a.max_num_seqs,
        max_batched_tokens: a.max_batched_tokens,
        ..EngineConfig::default()
    };
    let opts = LoadOptions { dtype: a.dtype.into() };
    let model_dir = dir.clone();
    let engine = EngineHandle::spawn::<Grad<B>, _>(cfg, move || {
        archon_models::load::<Grad<B>>(&model_dir, &opts).map(|m| Arc::from(m) as Arc<dyn Model<Grad<B>>>)
    })?;
    let train_cfg = TrainConfig {
        loss: LossConfig { kind: a.loss.into(), kl_coef: a.kl_coef, ..LossConfig::default() },
        optim: AdamWConfig { lr: a.lr, ..AdamWConfig::default() },
        temperature: a.temperature,
        micro_batch_tokens: a.micro_batch_tokens,
        ..TrainConfig::default()
    };
    let (rank, seed) = (a.rank, a.seed);
    let init = move |m: &Arc<dyn Model<Grad<B>>>| {
        let lora = LoraConfig { rank, alpha: 2.0 * rank as f32, ..LoraConfig::default() };
        Trainer::new(m.clone(), Lora::<B>::init(lora, &m.adapter_sites(), seed)?, train_cfg)
    };
    let run = RunConfig {
        steps: a.steps,
        groups_per_step: a.groups_per_step,
        max_offpolicyness: a.max_offpolicyness,
        max_inflight: a.groups_per_step * (a.max_offpolicyness as usize + 1),
        train_max_wait_s: None,
        truncation: if a.keep_truncated { Truncation::Keep } else { Truncation::ZeroReward },
        eval_every: a.eval_every,
        save_every: a.save_every,
        seed: a.seed,
        out: Some(a.out.clone()),
        record_trajectories: true,
        record_media: a.record_media,
        log: true,
    };
    std::fs::create_dir_all(&a.out)?;
    let device = archon_mlx::device_info().ok().map(|d| format!("{} ({})", d.name, d.architecture));
    let meta = json!({
        "model": a.model, "backend": format!("{:?}", a.backend), "device": device,
        "train": a.train, "train_rows": a.train_limit, "test": a.test, "test_rows": a.test_limit,
        "group_size": a.group_size, "max_tokens": a.max_tokens, "temperature": a.temperature,
        "loss": format!("{:?}", a.loss), "lr": a.lr, "kl_coef": a.kl_coef, "rank": a.rank,
        "instruction": a.instruction,
    });
    std::fs::write(a.out.join("run.json"), serde_json::to_string_pretty(&meta)? + "\n")?;
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build()?;
    let summary = rt.block_on(archon_rl::run::<B, _>(engine, init, env, evaluator, run))?;
    let first = summary.evals.first().map(|e| e.reward);
    let last = summary.evals.last().map(|e| e.reward);
    eprintln!(
        "done: {} updates in {:.0}s; eval {first:?} -> {last:?}; buffer {:?}",
        summary.steps.len(),
        summary.seconds,
        summary.buffer
    );
    Ok(())
}
