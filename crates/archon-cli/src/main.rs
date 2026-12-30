mod backends;
mod bench;
mod bench_engine;
mod bench_train;
mod jepa;
mod parity;
mod probe;
mod rl;
mod serve;
mod sft;

use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(name = "archon", version, about = "nano-areal train+infer runtime for Apple silicon")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    #[command(about = "Report the GPU (NAX, memory budget), MLX build and precision settings")]
    Probe(probe::ProbeArgs),
    #[command(about = "Run the conformance suites (operators, HF fixtures) on a backend")]
    Parity(parity::ParityArgs),
    #[command(subcommand)]
    #[command(about = "Benchmarks (serving load generator, report tables)")]
    Bench(bench::BenchCmd),
    #[command(about = "Serve a model over OpenAI- and Anthropic-compatible HTTP APIs")]
    Serve(Box<serve::ServeArgs>),
    #[command(about = "GRPO with a verifiable reward on a parquet dataset (rollouts and training in one process)")]
    Rl(Box<rl::RlArgs>),
    #[command(about = "Multimodal cold-start Supervised Fine-Tuning (JSONL -> PEFT LoRA adapter)")]
    Sft(Box<sft::SftArgs>),
    #[command(subcommand)]
    #[command(about = "System 1 Action-Conditioned JEPA world model (train, eval, bench)")]
    Jepa(Box<jepa::JepaCmd>),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::Probe(a) => probe::run(a),
        Cmd::Parity(a) => parity::run(a),
        Cmd::Bench(c) => bench::run(c),
        Cmd::Serve(a) => serve::run(*a),
        Cmd::Rl(a) => rl::run(*a),
        Cmd::Sft(a) => sft::run(*a),
        Cmd::Jepa(c) => jepa::run(*c),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
