use anyhow::{Result, bail, ensure};

use crate::serve::ServeReport;

#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub concurrency: usize,
    pub ttft_p50_s: f64,
    pub decode_tps_p50: Option<f64>,
    pub output_tps: f64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Metric {
    Errors,
    TtftP50,
    DecodeTpsP50,
    OutputTps,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub concurrency: usize,
    pub metric: Metric,
    pub got: Option<f64>,
    pub bound: f64,
    pub pass: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Gate {
    pub targets: Vec<Target>,
    pub verdicts: Vec<Verdict>,
}

impl Gate {
    pub fn passed(&self) -> bool {
        self.verdicts.iter().all(|v| v.pass)
    }

    pub fn failures(&self) -> usize {
        self.verdicts.iter().filter(|v| !v.pass).count()
    }

    pub fn markdown(&self) -> String {
        let mut s = String::from("| c | metric | got | bound | pass |\n|---:|---|---:|---:|---|\n");
        for v in &self.verdicts {
            let (op, prec) = match v.metric {
                Metric::Errors => ("=", 0),
                Metric::TtftP50 => ("≤", 3),
                Metric::DecodeTpsP50 | Metric::OutputTps => ("≥", 1),
            };
            let got = v.got.map_or("–".into(), |g| format!("{g:.prec$}"));
            s += &format!(
                "| {} | {:?} | {} | {op} {:.prec$} | {} |\n",
                v.concurrency,
                v.metric,
                got,
                v.bound,
                if v.pass { "pass" } else { "FAIL" }
            );
        }
        s
    }
}

pub fn targets(baselines: &[ServeReport]) -> Result<Vec<Target>> {
    let Some(first) = baselines.first() else { bail!("no baseline reports") };
    let mut out: Vec<Target> = Vec::new();
    for b in baselines {
        same_protocol(first, b)?;
        for l in &b.levels {
            ensure!(l.errors == 0, "baseline {} c={} has {} failed requests", b.label, l.concurrency, l.errors);
            match out.iter_mut().find(|t| t.concurrency == l.concurrency) {
                Some(t) => {
                    t.ttft_p50_s = t.ttft_p50_s.min(l.ttft_p50_s);
                    t.decode_tps_p50 = match (t.decode_tps_p50, l.decode_tps_p50) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        (a, b) => a.or(b),
                    };
                    t.output_tps = t.output_tps.max(l.output_tps);
                }
                None => out.push(Target {
                    concurrency: l.concurrency,
                    ttft_p50_s: l.ttft_p50_s,
                    decode_tps_p50: l.decode_tps_p50,
                    output_tps: l.output_tps,
                }),
            }
        }
    }
    out.sort_by_key(|t| t.concurrency);
    Ok(out)
}

pub fn gate(report: &ServeReport, baselines: &[ServeReport]) -> Result<Gate> {
    let targets = targets(baselines)?;
    same_protocol(&baselines[0], report)?;
    let mut verdicts = Vec::new();
    for t in &targets {
        let level = report.levels.iter().find(|l| l.concurrency == t.concurrency);
        let c = t.concurrency;
        let errors = level.map(|l| l.errors as f64);
        verdicts.push(Verdict {
            concurrency: c,
            metric: Metric::Errors,
            got: errors,
            bound: 0.0,
            pass: errors == Some(0.0),
        });
        let ttft = level.map(|l| l.ttft_p50_s);
        verdicts.push(Verdict {
            concurrency: c,
            metric: Metric::TtftP50,
            got: ttft,
            bound: t.ttft_p50_s,
            pass: ttft.is_some_and(|g| g <= t.ttft_p50_s),
        });
        if let Some(bound) = t.decode_tps_p50 {
            let decode = level.and_then(|l| l.decode_tps_p50);
            verdicts.push(Verdict {
                concurrency: c,
                metric: Metric::DecodeTpsP50,
                got: decode,
                bound,
                pass: decode.is_some_and(|g| g >= bound),
            });
        }
        let output = level.map(|l| l.output_tps);
        verdicts.push(Verdict {
            concurrency: c,
            metric: Metric::OutputTps,
            got: output,
            bound: t.output_tps,
            pass: output.is_some_and(|g| g >= t.output_tps),
        });
    }
    Ok(Gate { targets, verdicts })
}

fn same_protocol(want: &ServeReport, got: &ServeReport) -> Result<()> {
    let fields = [
        ("corpus_sha256", want.corpus_sha256 == got.corpus_sha256),
        ("image", want.image == got.image),
        ("prompt", want.prompt == got.prompt),
        ("max_tokens", want.max_tokens == got.max_tokens),
        ("extra", want.extra == got.extra),
    ];
    for (field, equal) in fields {
        ensure!(equal, "{} and {} differ in protocol field `{field}`", want.label, got.label);
    }
    Ok(())
}
