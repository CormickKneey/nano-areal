//! `archon`: one binary for probing the machine, checking backend/model
//! conformance, benchmarking, serving and RL training.

mod backends;
mod bench;
mod bench_engine;
mod bench_train;
mod parity;
mod probe;
mod rl;
mod serve;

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
    /// Report the GPU (NAX, memory budget), MLX build and precision settings.
    Probe(probe::ProbeArgs),
    /// Run the conformance suites (operators, HF fixtures) on a backend.
    Parity(parity::ParityArgs),
    /// Benchmarks (serving load generator, report tables).
    #[command(subcommand)]
    Bench(bench::BenchCmd),
    /// Serve a model over OpenAI- and Anthropic-compatible HTTP APIs.
    Serve(Box<serve::ServeArgs>),
    /// GRPO with a verifiable reward on a parquet dataset (rollouts and
    /// training in one process).
    Rl(Box<rl::RlArgs>),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::Probe(a) => probe::run(a),
        Cmd::Parity(a) => parity::run(a),
        Cmd::Bench(c) => bench::run(c),
        Cmd::Serve(a) => serve::run(*a),
        Cmd::Rl(a) => rl::run(*a),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
