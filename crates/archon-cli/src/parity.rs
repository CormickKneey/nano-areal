//! `archon parity`: run the conformance suites on a chosen backend.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use archon_conformance::{Report, backend, engine, fixture_dir, grad, kv, model, processor, rl, train};
use archon_core::Backend;
use clap::{Args, ValueEnum};

use crate::backends::{BackendKind, WithBackend, dispatch};

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum Suite {
    /// Every backend operator vs the reference on seeded random inputs.
    Ops,
    /// Paged KV store vs the dense store on seeded random step schedules
    /// (plus batch invariance, block accounting and capacity).
    Kv,
    /// Model families vs HF golden fixtures.
    Model,
    /// The serving engine on each model fixture's prompts: batching,
    /// chunking, preemption, caches and aborts vs a solo dense decode
    /// (bit-exact on batch-invariant backends).
    Engine,
    /// Request processors (media, chat template, expansion, ids) vs HF
    /// processor fixtures. Backend-independent.
    Processor,
    /// The autodiff backend: forward vs the reference, every backward rule
    /// vs finite differences, LoRA gradients through each model fixture.
    Grad,
    /// The trainer on each model fixture: on-policy logprobs vs the engine
    /// (bit-exact on batch-invariant backends), partial rollout across an
    /// adapter swap, a GRPO step that learns, PEFT save/load.
    Train,
    /// The RL runtime on each model fixture: off-policy filter and
    /// truncation contracts, sync runs on-policy (bit-exact on
    /// batch-invariant backends) and reproducible, async runs within the
    /// staleness bound, a toy reward that rises.
    Rl,
    All,
}

#[derive(Args, Debug)]
pub struct ParityArgs {
    #[arg(long, value_enum, default_value_t = BackendKind::Mlx)]
    backend: BackendKind,
    #[arg(long, value_enum, default_value_t = Suite::All)]
    suite: Suite,
    /// Fixture name under `fixtures/` or a directory path (repeatable;
    /// default: `fixtures/*` and `fixtures/processor/*`). Directories with a
    /// `cases.json` are processor fixtures, the others model fixtures.
    #[arg(long)]
    fixture: Vec<String>,
    /// Tokens generated per request in the engine suite.
    #[arg(long, default_value_t = 6)]
    max_new: usize,
    /// Seed for the operator and kv suites' random inputs.
    #[arg(long, default_value_t = 0x00A2_C0DE)]
    seed: u64,
    /// Bypass the backend's fused-operator overrides (default compositions).
    #[arg(long)]
    composed: bool,
    /// Print every check with its max error.
    #[arg(short, long)]
    verbose: bool,
}

pub fn run(args: ParityArgs) -> Result<()> {
    let (processors, models): (Vec<_>, Vec<_>) =
        resolve_fixtures(&args.fixture)?.into_iter().partition(|d| is_processor_fixture(d));
    let mut reports = Vec::new();
    if args.suite != Suite::Processor {
        reports = dispatch(args.backend, args.composed, Run { args: &args, fixtures: &models })?;
    }
    if matches!(args.suite, Suite::Processor | Suite::All) {
        for dir in &processors {
            let t = Instant::now();
            let report = processor::check_fixture(dir).with_context(|| format!("fixture {}", dir.display()))?;
            reports.push(show(report, t, args.verbose));
        }
    }
    if reports.is_empty() {
        bail!("no fixtures for --suite {}", format!("{:?}", args.suite).to_lowercase());
    }
    let failed = reports.iter().filter(|r| !r.is_ok()).count();
    if failed > 0 {
        bail!("{failed} of {} suites failed", reports.len());
    }
    Ok(())
}

struct Run<'a> {
    args: &'a ParityArgs,
    fixtures: &'a [PathBuf],
}

impl WithBackend for Run<'_> {
    type Output = Result<Vec<Report>>;

    fn run<B: Backend>(self) -> Self::Output {
        let mut reports = Vec::new();
        if matches!(self.args.suite, Suite::Ops | Suite::All) {
            let t = Instant::now();
            reports.push(show(backend::check_all_seeded::<B>(self.args.seed), t, self.args.verbose));
        }
        if matches!(self.args.suite, Suite::Kv | Suite::All) {
            let t = Instant::now();
            reports.push(show(kv::check_all_seeded::<B>(self.args.seed), t, self.args.verbose));
        }
        if matches!(self.args.suite, Suite::Model | Suite::All) {
            for dir in self.fixtures {
                let t = Instant::now();
                let mut report =
                    model::check_fixture::<B>(dir).with_context(|| format!("fixture {}", dir.display()))?;
                if self.args.composed {
                    report.subject = format!("{} ({:?} primitives)", report.subject, self.args.backend);
                }
                reports.push(show(report, t, self.args.verbose));
            }
        }
        if matches!(self.args.suite, Suite::Grad | Suite::All) {
            let t = Instant::now();
            reports.push(show(
                backend::check_all_seeded::<archon_train::Grad<B>>(self.args.seed),
                t,
                self.args.verbose,
            ));
            let t = Instant::now();
            reports.push(show(grad::check_ops_seeded::<B>(self.args.seed), t, self.args.verbose));
            for dir in self.fixtures {
                let t = Instant::now();
                let report =
                    grad::check_model::<B>(dir).with_context(|| format!("grad on fixture {}", dir.display()))?;
                reports.push(show(report, t, self.args.verbose));
            }
        }
        if matches!(self.args.suite, Suite::Train | Suite::All) {
            let settings = train::Settings {
                max_new: self.args.max_new,
                ..train::Settings::new(self.args.backend.batch_invariant())
            };
            for dir in self.fixtures {
                let t = Instant::now();
                let report = train::check_fixture::<B>(dir, &settings)
                    .with_context(|| format!("train on fixture {}", dir.display()))?;
                reports.push(show(report, t, self.args.verbose));
            }
        }
        if matches!(self.args.suite, Suite::Rl | Suite::All) {
            let settings =
                rl::Settings { max_new: self.args.max_new, ..rl::Settings::new(self.args.backend.batch_invariant()) };
            for dir in self.fixtures {
                let t = Instant::now();
                let report = rl::check_fixture::<B>(dir, &settings)
                    .with_context(|| format!("rl on fixture {}", dir.display()))?;
                reports.push(show(report, t, self.args.verbose));
            }
        }
        if matches!(self.args.suite, Suite::Engine | Suite::All) {
            let settings = engine::Settings {
                max_new: self.args.max_new,
                ..engine::Settings::new(self.args.backend.batch_invariant())
            };
            for dir in self.fixtures {
                let t = Instant::now();
                let mut report = engine::check_fixture::<B>(dir, &settings)
                    .with_context(|| format!("engine on fixture {}", dir.display()))?;
                if self.args.composed {
                    report.subject = format!("{} ({:?} primitives)", report.subject, self.args.backend);
                }
                reports.push(show(report, t, self.args.verbose));
            }
        }
        Ok(reports)
    }
}

fn show(report: Report, start: Instant, verbose: bool) -> Report {
    let secs = start.elapsed().as_secs_f64();
    if verbose {
        print!("{}", report.details());
    }
    if report.is_ok() {
        let max = report.checks.iter().map(|c| c.max_abs).fold(0.0f32, f32::max);
        println!("ok   {}: {} checks, max|err| {max:.3e} ({secs:.2}s)", report.subject, report.checks.len());
    } else {
        print!("FAIL {report}");
    }
    report
}

fn is_processor_fixture(dir: &Path) -> bool {
    dir.join("cases.json").is_file()
}

/// Names resolve under the repository's `fixtures/`; existing paths are used
/// as is. The default skips `fixtures/hf/*`, which need full checkpoints.
fn resolve_fixtures(names: &[String]) -> Result<Vec<PathBuf>> {
    if names.is_empty() {
        let mut all = Vec::new();
        for root in [fixture_dir(""), fixture_dir("processor")] {
            let entries = std::fs::read_dir(&root).with_context(|| format!("listing {}", root.display()))?;
            let mut found: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.join("MANIFEST.json").is_file())
                .collect();
            found.sort();
            all.extend(found);
        }
        return Ok(all);
    }
    names
        .iter()
        .map(|n| {
            let p = Path::new(n);
            let dir = if p.is_dir() { p.to_path_buf() } else { fixture_dir(n) };
            if !dir.join("MANIFEST.json").is_file() {
                bail!("{n}: no MANIFEST.json (looked in {})", dir.display());
            }
            Ok(dir)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_fixtures() {
        let all = resolve_fixtures(&[]).unwrap();
        assert!(all.iter().any(|p| p.ends_with("tiny-qwen3-vl") && !is_processor_fixture(p)), "{all:?}");
        assert!(all.iter().any(|p| p.ends_with("processor/qwen3-vl") && is_processor_fixture(p)), "{all:?}");
        assert!(!all.iter().any(|p| p.starts_with(fixture_dir("hf"))), "{all:?}");
        let by_name = resolve_fixtures(&["tiny-qwen3-vl".into()]).unwrap();
        let by_path = resolve_fixtures(&[by_name[0].display().to_string()]).unwrap();
        assert_eq!(by_name, by_path);
        assert!(resolve_fixtures(&["no-such-fixture".into()]).is_err());
    }
}
