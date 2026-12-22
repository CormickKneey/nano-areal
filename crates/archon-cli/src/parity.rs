//! `archon parity`: run the conformance suites on a chosen backend.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use archon_conformance::{Report, backend, fixture_dir, model};
use archon_core::Backend;
use clap::{Args, ValueEnum};

use crate::backends::{BackendKind, WithBackend, dispatch};

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum Suite {
    /// Every backend operator vs the reference on seeded random inputs.
    Ops,
    /// Model families vs HF golden fixtures.
    Model,
    All,
}

#[derive(Args, Debug)]
pub struct ParityArgs {
    #[arg(long, value_enum, default_value_t = BackendKind::Mlx)]
    backend: BackendKind,
    #[arg(long, value_enum, default_value_t = Suite::All)]
    suite: Suite,
    /// Fixture name under `fixtures/` or a directory path (repeatable;
    /// default: every fixture in the repository).
    #[arg(long)]
    fixture: Vec<String>,
    /// Seed for the operator suite's random inputs.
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
    let fixtures = resolve_fixtures(&args.fixture)?;
    let reports = dispatch(args.backend, args.composed, Run { args: &args, fixtures: &fixtures })?;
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

/// Names resolve under the repository's `fixtures/`; existing paths are used as is.
fn resolve_fixtures(names: &[String]) -> Result<Vec<PathBuf>> {
    if names.is_empty() {
        let root = fixture_dir("");
        let mut all: Vec<PathBuf> = std::fs::read_dir(&root)
            .with_context(|| format!("listing {}", root.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("MANIFEST.json").is_file())
            .collect();
        all.sort();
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
        assert!(all.iter().any(|p| p.ends_with("tiny-qwen3-vl")), "{all:?}");
        let by_name = resolve_fixtures(&["tiny-qwen3-vl".into()]).unwrap();
        let by_path = resolve_fixtures(&[by_name[0].display().to_string()]).unwrap();
        assert_eq!(by_name, by_path);
        assert!(resolve_fixtures(&["no-such-fixture".into()]).is_err());
    }
}
