//! `omni-rl`: generate, evaluate and train on the AV-QA tasks.
//!
//! * `gen` — write tasks for inspection: `<id>.wav`, each `sync` segment's
//!   first frame as PNG, and `tasks.jsonl` (with `--model`, also prompt
//!   tokens and media grids from that checkpoint's processor).
//! * `eval` — greedy accuracy per family on the test seeds (`--adapter` for
//!   a trained adapter).
//! * `train` — GRPO on the train seeds: rollouts and LoRA updates in one
//!   process, the adapter hot-swapped into the engine, per-family eval.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, bail};
use archon_core::{Backend, DType, Media, Model};
use archon_engine::{Engine, EngineConfig, EngineHandle, SamplingParams};
use archon_mlx::Mlx;
use archon_models::{LoadOptions, Processor, ProcessorOptions};
use archon_reference::Reference;
use archon_rl::{Detokenize, Evaluator, Reward, RunConfig, SingleTurn, SingleTurnEval, Truncation};
use archon_train::{AdamWConfig, Grad, Lora, LoraConfig, LossConfig, LossKind, TrainConfig, Trainer};
use clap::{Args, Parser, Subcommand, ValueEnum};
use omni_rl::{
    AvQa, AvQaTasks, ChoiceWithPicks, DEFAULT_INSTRUCTION, Kind, PerKindEval, PromptStyle, SAMPLE_RATE, SynthConfig,
    TEST_SEED, write_wav,
};
use serde_json::json;

#[derive(Parser)]
#[command(name = "omni-rl", about = "Full-modal RL (audio, video + soundtrack) on archon")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Write tasks for inspection (WAV, PNG, tasks.jsonl).
    Gen(GenArgs),
    /// Accuracy per family on the test seeds.
    Eval(EvalArgs),
    /// GRPO on the train seeds.
    Train(TrainArgs),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum BackendArg {
    Mlx,
    Reference,
}

#[derive(Args, Clone, Debug)]
struct ModelArgs {
    /// Checkpoint directory, or an HF repo id in the hub cache.
    #[arg(long, default_value = "Qwen/Qwen2.5-Omni-3B")]
    model: String,
    #[arg(long, value_enum, default_value_t = BackendArg::Mlx)]
    backend: BackendArg,
    #[arg(long, default_value_t = 192)]
    max_tokens: usize,
    /// System message (default: the chat template's).
    #[arg(long)]
    system: Option<String>,
    /// Appended after the options.
    #[arg(long, default_value = DEFAULT_INSTRUCTION)]
    instruction: String,
    #[arg(long, value_delimiter = ',', default_value = "count,pitch,sync")]
    kinds: Vec<Kind>,
    /// Test tasks per family (seeds from 1000000).
    #[arg(long, default_value_t = 32)]
    eval_per_kind: usize,
    #[arg(long, default_value_t = 16)]
    max_num_seqs: usize,
    #[arg(long, default_value_t = 4.0)]
    kv_cache_gib: f64,
    #[arg(long, default_value_t = 2048)]
    max_batched_tokens: usize,
    #[arg(long, default_value_t = 1.0)]
    mlx_cache_gib: f64,
}

impl ModelArgs {
    fn style(&self) -> PromptStyle {
        PromptStyle { system: self.system.clone(), instruction: self.instruction.clone() }
    }
}

#[derive(Args, Debug)]
struct GenArgs {
    #[arg(long)]
    out: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = "count,pitch,sync")]
    kinds: Vec<Kind>,
    /// Tasks per family.
    #[arg(long, default_value_t = 4)]
    n: usize,
    /// First seed (default: the first test tasks).
    #[arg(long, default_value_t = TEST_SEED)]
    seed: u64,
    /// Render the prompts with this checkpoint's processor.
    #[arg(long)]
    model: Option<String>,
}

#[derive(Args, Debug)]
struct EvalArgs {
    #[command(flatten)]
    m: ModelArgs,
    /// A saved adapter (PEFT layout) to evaluate.
    #[arg(long)]
    adapter: Option<PathBuf>,
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    /// Write the evaluation (with every example) as JSON.
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct TrainArgs {
    #[command(flatten)]
    m: ModelArgs,
    /// Train tasks (seeds 0..), visited in a seeded shuffle per epoch.
    #[arg(long, default_value_t = 4096)]
    train_tasks: usize,
    #[arg(long, default_value_t = 30)]
    steps: u64,
    #[arg(long, default_value_t = 4)]
    group_size: usize,
    #[arg(long, default_value_t = 16)]
    groups_per_step: usize,
    /// Every sample of a group sees the same option order (default: sample
    /// `j` sees the options rotated by `j mod 4`, so a group of 4 has the
    /// right answer under every letter once).
    #[arg(long)]
    fixed_options: bool,
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    /// Max policy versions between sampling and training (0: synchronous).
    #[arg(long, default_value_t = 1)]
    max_offpolicyness: u64,
    #[arg(long, default_value_t = 2e-5)]
    lr: f64,
    /// KL to the base model (the adapter-free forward).
    #[arg(long, default_value_t = 0.02)]
    kl_coef: f64,
    #[arg(long, default_value_t = 16)]
    rank: usize,
    #[arg(long, default_value_t = 4096)]
    micro_batch_tokens: usize,
    #[arg(long, default_value_t = 5)]
    eval_every: u64,
    /// Save the adapter every N updates (and at the end).
    #[arg(long, default_value_t = 10)]
    save_every: u64,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Run directory: run.json, metrics.jsonl, evals.jsonl, trajectories, adapter.
    #[arg(long)]
    out: PathBuf,
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Gen(a) => generate(&a),
        Cmd::Eval(a) => match a.m.backend {
            BackendArg::Mlx => eval::<Mlx>(&a),
            BackendArg::Reference => eval::<Reference>(&a),
        },
        Cmd::Train(a) => match a.m.backend {
            BackendArg::Mlx => train::<Mlx>(&a),
            BackendArg::Reference => train::<Reference>(&a),
        },
    }
}

fn runtime() -> Result<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build()?)
}

fn processor(dir: &Path) -> Result<Arc<Processor>> {
    Ok(Arc::new(archon_models::load_processor(dir, &ProcessorOptions::default())?))
}

fn generate(a: &GenArgs) -> Result<()> {
    std::fs::create_dir_all(&a.out)?;
    let synth = SynthConfig::default();
    let tasks = match &a.model {
        Some(m) => {
            let dir = archon_models::checkpoint::resolve(m)?;
            Some(AvQaTasks {
                processor: processor(&dir)?,
                kinds: Vec::new(),
                base_seed: 0,
                len: 0,
                synth: synth.clone(),
                style: PromptStyle::default(),
                rotate_groups: false,
            })
        }
        None => None,
    };
    let mut rows = String::new();
    for &kind in &a.kinds {
        let mut letters = [0usize; 4];
        for i in 0..a.n {
            let qa = AvQa::generate(kind, a.seed + i as u64, &synth)?;
            letters[(qa.answer as u8 - b'A') as usize] += 1;
            if let Some(audio) = qa.audio() {
                write_wav(&a.out.join(format!("{}.wav", qa.id)), &audio.samples, SAMPLE_RATE)?;
            }
            if let Media::Video(v) = &qa.media {
                let per = (synth.segment_seconds * synth.fps).round() as usize;
                for (j, f) in v.frames.iter().step_by(per.max(1)).enumerate() {
                    image::RgbImage::from_raw(f.width as u32, f.height as u32, f.data.clone())
                        .expect("frame size")
                        .save(a.out.join(format!("{}-{j}.png", qa.id)))?;
                }
            }
            let mut row = json!({
                "id": qa.id, "kind": kind, "seed": qa.seed, "seconds": qa.seconds(),
                "question": qa.question, "options": qa.options, "answer": qa.answer.to_string(),
            });
            if let Some(t) = &tasks {
                let task = t.render(&qa)?;
                row["prompt_tokens"] = json!(task.prompt.len());
                row["media"] = json!(task.media.iter().map(|m| m.input.meta.grid).collect::<Vec<_>>());
            }
            rows.push_str(&(row.to_string() + "\n"));
        }
        println!("{kind}: {} tasks, answers A/B/C/D = {letters:?}", a.n);
    }
    std::fs::write(a.out.join("tasks.jsonl"), rows)?;
    println!("wrote {}", a.out.display());
    Ok(())
}

fn engine_config(m: &ModelArgs) -> EngineConfig {
    EngineConfig {
        kv_cache_bytes: (m.kv_cache_gib * (1u64 << 30) as f64) as usize,
        max_num_seqs: m.max_num_seqs,
        max_batched_tokens: m.max_batched_tokens,
        ..EngineConfig::default()
    }
}

fn set_mlx_cache(m: &ModelArgs) -> Result<()> {
    if m.backend == BackendArg::Mlx {
        archon_mlx::set_cache_limit((m.mlx_cache_gib * (1u64 << 30) as f64) as usize)?;
    }
    Ok(())
}

fn decoder(processor: &Arc<Processor>) -> Arc<dyn Detokenize> {
    let p = processor.clone();
    Arc::new(move |ids: &[u32]| p.chat().tokenizer().decode(ids, true).unwrap_or_default())
}

/// Greedy-by-default evaluation of every family on its test seeds.
fn evaluator(m: &ModelArgs, processor: &Arc<Processor>, sampling: SamplingParams) -> PerKindEval {
    let (reward, decode): (Arc<dyn Reward>, _) = (Arc::new(ChoiceWithPicks), decoder(processor));
    let concurrency = m.max_num_seqs.div_ceil(m.kinds.len().max(1));
    let evals = m
        .kinds
        .iter()
        .map(|&kind| {
            let tasks = AvQaTasks {
                processor: processor.clone(),
                kinds: vec![kind],
                base_seed: TEST_SEED,
                len: m.eval_per_kind,
                synth: SynthConfig::default(),
                style: m.style(),
                rotate_groups: false,
            };
            let e = SingleTurnEval {
                tasks: Arc::new(tasks),
                reward: reward.clone(),
                decode: decode.clone(),
                sampling: sampling.clone(),
                limit: None,
                concurrency,
                examples: 4,
            };
            (kind, e)
        })
        .collect();
    PerKindEval { evals }
}

fn print_eval(e: &archon_rl::Eval, kinds: &[Kind]) {
    let g = |k: &str| e.info.get(k).copied().unwrap_or(0.0);
    for k in kinds {
        let picks: Vec<String> = ['A', 'B', 'C', 'D'].map(|l| format!("{:.2}", g(&format!("{k}/pick_{l}")))).into();
        println!(
            "{k:>6}: correct {:.3}  formatted {:.3}  picks A/B/C/D {}",
            g(&format!("{k}/correct")),
            g(&format!("{k}/formatted")),
            picks.join("/")
        );
    }
    println!(" total: correct {:.3}  formatted {:.3}  (n {}, {:.0}s)", g("correct"), g("formatted"), e.n, e.seconds);
}

fn eval<B: Backend>(a: &EvalArgs) -> Result<()> {
    set_mlx_cache(&a.m)?;
    let dir = archon_models::checkpoint::resolve(&a.m.model)?;
    let processor = processor(&dir)?;
    let (d, opts) = (dir.clone(), LoadOptions { dtype: DType::BF16 });
    let engine = EngineHandle::spawn::<B, _>(engine_config(&a.m), move || {
        archon_models::load::<B>(&d, &opts).map(|m| Arc::from(m) as Arc<dyn Model<B>>)
    })?;
    if let Some(adapter) = a.adapter.clone() {
        let version = Trainer::<B>::saved_version(&adapter).unwrap_or(1);
        engine
            .job(move |e: &mut Engine<B>| -> archon_core::Result<()> {
                let sites = e.model().adapter_sites();
                let lora = Lora::<B>::load_peft(&adapter, &sites)?.cast(e.model().spec().dtype)?;
                e.set_adapter(Some(Arc::new(lora)), version)
            })
            .blocking_wait()??;
    }
    let sampling = if a.temperature > 0.0 {
        SamplingParams { temperature: a.temperature, max_tokens: a.m.max_tokens, ..SamplingParams::default() }
    } else {
        SamplingParams::greedy(a.m.max_tokens)
    };
    let mut ev = evaluator(&a.m, &processor, sampling);
    for (_, e) in &mut ev.evals {
        e.examples = usize::MAX;
    }
    let result = runtime()?.block_on(ev.evaluate(&engine))?;
    for x in result.examples.iter().take(6) {
        println!("{} [{}] reward {:.0}: {:?}", x.task, x.answer, x.reward, x.text);
    }
    print_eval(&result, &a.m.kinds);
    if let Some(out) = &a.out {
        let doc = json!({"model": a.m.model, "adapter": a.adapter, "temperature": a.temperature, "eval": result});
        std::fs::write(out, serde_json::to_string_pretty(&doc)? + "\n")?;
    }
    Ok(())
}

fn train<B: Backend>(a: &TrainArgs) -> Result<()> {
    if a.m.kinds.is_empty() {
        bail!("--kinds is empty");
    }
    set_mlx_cache(&a.m)?;
    let dir = archon_models::checkpoint::resolve(&a.m.model)?;
    let processor = processor(&dir)?;
    let train_tasks = AvQaTasks {
        processor: processor.clone(),
        kinds: a.m.kinds.clone(),
        base_seed: 0,
        len: a.train_tasks.min(TEST_SEED as usize),
        synth: SynthConfig::default(),
        style: a.m.style(),
        rotate_groups: !a.fixed_options,
    };
    let env = Arc::new(SingleTurn {
        tasks: Arc::new(train_tasks),
        reward: Arc::new(ChoiceWithPicks),
        decode: decoder(&processor),
        group_size: a.group_size,
        sampling: SamplingParams {
            temperature: a.temperature,
            max_tokens: a.m.max_tokens,
            ..SamplingParams::default()
        },
    });
    let evaluator = (a.m.eval_per_kind > 0)
        .then(|| Arc::new(evaluator(&a.m, &processor, SamplingParams::greedy(a.m.max_tokens))) as Arc<dyn Evaluator>);
    let (d, opts) = (dir.clone(), LoadOptions { dtype: DType::BF16 });
    let engine = EngineHandle::spawn::<Grad<B>, _>(engine_config(&a.m), move || {
        archon_models::load::<Grad<B>>(&d, &opts).map(|m| Arc::from(m) as Arc<dyn Model<Grad<B>>>)
    })?;
    let train_cfg = TrainConfig {
        loss: LossConfig { kind: LossKind::Grpo, kl_coef: a.kl_coef, ..LossConfig::default() },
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
        truncation: Truncation::ZeroReward,
        eval_every: a.eval_every,
        save_every: a.save_every,
        seed: a.seed,
        out: Some(a.out.clone()),
        record_trajectories: true,
        record_media: false,
        log: true,
    };
    std::fs::create_dir_all(&a.out)?;
    let device = archon_mlx::device_info().ok().map(|d| format!("{} ({})", d.name, d.architecture));
    let meta = json!({
        "model": a.m.model, "backend": format!("{:?}", a.m.backend), "device": device,
        "kinds": a.m.kinds, "train_tasks": a.train_tasks, "eval_per_kind": a.m.eval_per_kind,
        "synth": SynthConfig::default(), "prompt": a.m.style(), "max_tokens": a.m.max_tokens,
        "group_size": a.group_size, "groups_per_step": a.groups_per_step, "rotate_groups": !a.fixed_options,
        "temperature": a.temperature,
        "max_offpolicyness": a.max_offpolicyness, "loss": "Grpo", "lr": a.lr, "kl_coef": a.kl_coef,
        "rank": a.rank, "micro_batch_tokens": a.micro_batch_tokens, "seed": a.seed,
    });
    std::fs::write(a.out.join("run.json"), serde_json::to_string_pretty(&meta)? + "\n")?;
    let summary = runtime()?.block_on(archon_rl::run::<B, _>(engine, init, env, evaluator, run))?;
    if let (Some(first), Some(last)) = (summary.evals.first(), summary.evals.last()) {
        println!("eval v{}:", first.version);
        print_eval(first, &a.m.kinds);
        println!("eval v{}:", last.version);
        print_eval(last, &a.m.kinds);
    }
    eprintln!("done: {} updates in {:.0}s", summary.steps.len(), summary.seconds);
    Ok(())
}
