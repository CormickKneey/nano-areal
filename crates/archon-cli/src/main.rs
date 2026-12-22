//! `archon`: one binary for probing the machine, checking backend/model
//! conformance, benchmarking and (from M1 on) serving and training.

mod backends;
mod bench;
mod parity;
mod probe;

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
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::Probe(a) => probe::run(a),
        Cmd::Parity(a) => parity::run(a),
        Cmd::Bench(c) => bench::run(c),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
