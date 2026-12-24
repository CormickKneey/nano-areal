use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use archon_bench::{ServeConfig, ServeReport, gate, markdown, run_serve};
use clap::{Args, Subcommand};
use serde_json::{Map, Value};

#[derive(Subcommand, Debug)]
pub enum BenchCmd {
    #[command(about = "Load an OpenAI-compatible streaming server with image requests")]
    Serve(Box<ServeArgs>),
    #[command(about = "Run the engine in-process (no HTTP) with a per-phase step breakdown")]
    Engine(Box<crate::bench_engine::EngineArgs>),
    #[command(about = "One policy-gradient update on a fixed synthetic group (QLoRA)")]
    Train(Box<crate::bench_train::TrainArgs>),
    #[command(about = "Render saved `serve` reports as one markdown table")]
    Table {
        #[arg(required = true)]
        #[arg(help = "Report JSON files")]
        reports: Vec<PathBuf>,
    },
    #[command(about = "Check a `serve` report against the per-concurrency best of baseline reports")]
    Gate {
        #[arg(help = "Report JSON file to check")]
        report: PathBuf,
        #[arg(long, required = true, num_args = 1..)]
        #[arg(help = "Baseline report JSON files (target: min TTFT p50, max decode tok/s/req p50, max output tok/s)")]
        baseline: Vec<PathBuf>,
        #[arg(long, help = "Exit non-zero when a check misses its target (default: print the table and warn)")]
        strict: bool,
    },
}

#[derive(Args, Debug)]
pub struct ServeArgs {
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    url: String,
    #[arg(long)]
    #[arg(help = "Value of the request's `model` field")]
    model: String,
    #[arg(long)]
    #[arg(help = "Engine label in the report (default: the model)")]
    label: Option<String>,
    #[arg(long, value_delimiter = ',', default_value = "1,4,8")]
    concurrency: Vec<usize>,
    #[arg(long)]
    #[arg(help = "Requests per concurrency level (default: max(4, 2c))")]
    requests: Option<usize>,
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    #[arg(long, default_value = "1280x720")]
    #[arg(help = "Image size WIDTHxHEIGHT (1280x720 = a mini-skydive game frame)")]
    image: String,
    #[arg(long, default_value = "Describe this image in detail.")]
    prompt: String,
    #[arg(long, default_value_t = 256)]
    max_tokens: u32,
    #[arg(long)]
    #[arg(help = "Extra JSON object merged into every request body")]
    extra: Option<String>,
    #[arg(long)]
    #[arg(help = "Server PID; its process tree's physical footprint is sampled")]
    pid: Option<i32>,
    #[arg(long, default_value_t = 0x5EED)]
    seed: u64,
    #[arg(long, default_value_t = 900)]
    timeout_s: u64,
    #[arg(long)]
    #[arg(help = "Write the JSON report here")]
    out: Option<PathBuf>,
}

pub fn run(cmd: BenchCmd) -> Result<()> {
    match cmd {
        BenchCmd::Serve(a) => serve(*a),
        BenchCmd::Engine(a) => crate::bench_engine::run(*a),
        BenchCmd::Train(a) => crate::bench_train::run(*a),
        BenchCmd::Table { reports } => {
            print!("{}", markdown(&read_reports(&reports)?));
            Ok(())
        }
        BenchCmd::Gate { report, baseline, strict } => {
            let report = read_reports(std::slice::from_ref(&report))?.remove(0);
            let result = gate(&report, &read_reports(&baseline)?)?;
            print!("{}", result.markdown());
            if !result.passed() {
                let msg = format!("{}: {} of {} checks failed", report.label, result.failures(), result.verdicts.len());
                if strict {
                    bail!(msg);
                }
                eprintln!("warning: {msg}");
            }
            Ok(())
        }
    }
}

fn read_reports(paths: &[PathBuf]) -> Result<Vec<ServeReport>> {
    paths
        .iter()
        .map(|p| -> Result<ServeReport> {
            let text = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            serde_json::from_str(&text).with_context(|| format!("parsing {}", p.display()))
        })
        .collect()
}

fn serve(a: ServeArgs) -> Result<()> {
    let (width, height) = parse_size(&a.image)?;
    let extra = match &a.extra {
        None => Map::new(),
        Some(s) => match serde_json::from_str(s).context("--extra")? {
            Value::Object(m) => m,
            _ => bail!("--extra must be a JSON object"),
        },
    };
    let cfg = ServeConfig {
        url: a.url,
        label: a.label.unwrap_or_else(|| a.model.clone()),
        model: a.model,
        concurrency: a.concurrency,
        requests: a.requests,
        warmup: a.warmup,
        width,
        height,
        prompt: a.prompt,
        max_tokens: a.max_tokens,
        extra,
        pid: a.pid,
        seed: a.seed,
        timeout: Duration::from_secs(a.timeout_s),
    };
    let mut report = run_serve(&cfg)?;
    report.device = archon_mlx::device_info().ok().map(|d| format!("{} ({})", d.name, d.architecture));
    print!("{}", markdown(std::slice::from_ref(&report)));
    println!("sample: {:?}", report.sample_head);
    if let Some(out) = a.out {
        if let Some(dir) = out.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")?;
        println!("wrote {}", out.display());
    }
    Ok(())
}

fn parse_size(s: &str) -> Result<(u32, u32)> {
    let (w, h) = s.split_once('x').context("--image must be WIDTHxHEIGHT")?;
    let (w, h) = (w.parse()?, h.parse()?);
    if w < 64 || h < 64 {
        bail!("--image must be at least 64x64");
    }
    Ok((w, h))
}
