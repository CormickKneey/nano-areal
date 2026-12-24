use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use archon_bench::{Level, ServeReport, markdown};
use archon_conformance::fixture_dir;
use serde_json::{Map, Value};

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

fn archon(args: &[&str]) -> Run {
    let Output { status, stdout, stderr } = Command::new(env!("CARGO_BIN_EXE_archon")).args(args).output().unwrap();
    let (stdout, stderr) = (String::from_utf8(stdout).unwrap(), String::from_utf8(stderr).unwrap());
    Run { code: status.code().expect("archon exited by signal"), stdout, stderr }
}

impl Run {
    #[track_caller]
    fn succeeded(self) -> Self {
        assert_eq!(self.code, 0, "stdout:\n{}\nstderr:\n{}", self.stdout, self.stderr);
        self
    }

    #[track_caller]
    fn failed_with(self, code: i32, stderr_has: &str) -> Self {
        assert_eq!(self.code, code, "stdout:\n{}\nstderr:\n{}", self.stdout, self.stderr);
        assert!(self.stderr.contains(stderr_has), "stderr lacks {stderr_has:?}:\n{}", self.stderr);
        self
    }

    fn summaries(&self) -> Vec<String> {
        self.stdout
            .lines()
            .filter(|l| l.starts_with("ok   ") || l.starts_with("FAIL "))
            .map(|l| l.split(" max|err|").next().unwrap().to_string())
            .collect()
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-cli").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn tiny_copy(name: &str, edit_config: impl FnOnce(&mut Value), edit_manifest: impl FnOnce(&mut Value)) -> PathBuf {
    let (src, dst) = (fixture_dir("tiny-qwen3-vl"), scratch(name));
    for entry in std::fs::read_dir(&src).unwrap() {
        let path = entry.unwrap().path();
        std::fs::copy(&path, dst.join(path.file_name().unwrap())).unwrap();
    }
    edit_json(&dst.join("config.json"), edit_config);
    edit_json(&dst.join("MANIFEST.json"), edit_manifest);
    dst
}

fn edit_json(path: &Path, edit: impl FnOnce(&mut Value)) {
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    edit(&mut v);
    std::fs::write(path, v.to_string()).unwrap();
}

fn wrong_rope_theta(config: &mut Value) {
    config["text_config"]["rope_parameters"]["rope_theta"] = 10000.0.into();
}

#[test]
fn help_lists_every_command() {
    let run = archon(&["--help"]).succeeded();
    for cmd in ["probe", "parity", "bench", "serve", "rl"] {
        assert!(run.stdout.lines().any(|l| l.trim_start().starts_with(&format!("{cmd} "))), "{cmd}:\n{}", run.stdout);
    }
}

#[test]
fn bench_help_lists_every_bench_command() {
    let run = archon(&["bench", "--help"]).succeeded();
    for cmd in ["serve", "engine", "train", "table", "gate"] {
        assert!(run.stdout.lines().any(|l| l.trim_start().starts_with(&format!("{cmd} "))), "{cmd}:\n{}", run.stdout);
    }
}

#[test]
fn version_is_the_package_version() {
    assert_eq!(archon(&["--version"]).succeeded().stdout.trim(), format!("archon {}", env!("CARGO_PKG_VERSION")));
}

#[test]
fn usage_errors_exit_with_status_2() {
    let cases: [(&[&str], &str); 7] = [
        (&[], "Usage: archon <COMMAND>"),
        (&["frobnicate"], "unrecognized subcommand"),
        (&["bench"], "Usage: archon bench <COMMAND>"),
        (&["bench", "table"], "<REPORTS>..."),
        (&["serve"], "--model <MODEL>"),
        (&["parity", "--backend", "cuda"], "invalid value 'cuda' for '--backend <BACKEND>'"),
        (&["parity", "--suite", "everything"], "invalid value 'everything' for '--suite <SUITE>'"),
    ];
    for (args, stderr_has) in cases {
        archon(args).failed_with(2, stderr_has);
    }
}

#[test]
fn probe_json_reports_the_metal_device_with_tf32_off() {
    let run = archon(&["probe", "--json"]).succeeded();
    let report: Value = serde_json::from_str(&run.stdout).unwrap();
    assert_eq!(report["metal"], true);
    assert_eq!(report["tf32"], false);
    assert!(report["device"].as_str().is_some_and(|d| d.starts_with("Apple")), "{report}");
    assert!(report["mlx_version"].is_string() && report["memory_bytes"].as_u64().is_some_and(|b| b > 0), "{report}");
    assert_eq!((&report["gemm_tflops"], &report["bandwidth_gbs"]), (&Value::Null, &Value::Null));
}

#[test]
fn parity_defaults_to_the_top_level_model_fixtures() {
    let run = archon(&["parity", "--backend", "reference", "--suite", "model"]).succeeded();
    assert_eq!(
        run.summaries(),
        ["ok   qwen2_5_omni on reference: 105 checks,", "ok   qwen3_vl on reference: 75 checks,"]
    );
}

#[test]
fn parity_defaults_to_every_processor_fixture() {
    let run = archon(&["parity", "--suite", "processor"]).succeeded();
    assert_eq!(run.summaries(), ["ok   processor qwen2.5-omni: 45 checks,", "ok   processor qwen3-vl: 55 checks,"]);
}

#[test]
fn parity_resolves_fixtures_by_name_or_directory() {
    let by_name = archon(&["parity", "--backend", "reference", "--suite", "model", "--fixture", "tiny-qwen3-vl"]);
    let path = fixture_dir("tiny-qwen3-vl").display().to_string();
    let by_path = archon(&["parity", "--backend", "reference", "--suite", "model", "--fixture", &path]);
    assert_eq!(by_name.succeeded().summaries(), ["ok   qwen3_vl on reference: 75 checks,"]);
    assert_eq!(by_path.succeeded().summaries(), ["ok   qwen3_vl on reference: 75 checks,"]);
    let processor = archon(&["parity", "--suite", "processor", "--fixture", "processor/qwen3-vl"]).succeeded();
    assert_eq!(processor.summaries(), ["ok   processor qwen3-vl: 55 checks,"]);
}

#[test]
fn parity_rejects_fixtures_without_a_manifest() {
    archon(&["parity", "--suite", "kv", "--fixture", "no-such-fixture"])
        .failed_with(1, "error: no-such-fixture: no MANIFEST.json (looked in ");
    let empty = scratch("empty-fixture").display().to_string();
    let run = archon(&["parity", "--suite", "kv", "--fixture", &empty]).failed_with(1, "no MANIFEST.json (looked in ");
    assert!(run.stderr.contains(&empty), "{}", run.stderr);
    assert!(run.stdout.is_empty(), "{}", run.stdout);
}

#[test]
fn parity_processor_suite_needs_a_processor_fixture() {
    archon(&["parity", "--suite", "processor", "--fixture", "tiny-qwen3-vl"])
        .failed_with(1, "error: no fixtures for --suite processor");
}

#[test]
fn parity_engine_suite_on_the_reference_backend_is_exact() {
    let run = archon(&["parity", "--backend", "reference", "--suite", "engine", "--fixture", "tiny-qwen3-vl"]);
    let run = run.succeeded();
    assert_eq!(run.summaries(), ["ok   engine qwen3_vl on reference: 78 checks,"]);
    assert!(run.stdout.contains("max|err| 0.000e0"), "{}", run.stdout);
}

#[test]
fn parity_verbose_prints_every_check() {
    let run = archon(&["parity", "--backend", "reference", "--suite", "model", "--fixture", "tiny-qwen3-vl", "-v"]);
    let run = run.succeeded();
    assert_eq!(run.stdout.lines().filter(|l| l.starts_with("  ok   ")).count(), 75);
    assert!(run.stdout.lines().any(|l| l.starts_with("  ok   text: logits full")), "{}", run.stdout);
}

#[test]
fn parity_fails_when_a_suite_fails() {
    let dir = tiny_copy("wrong-rope-theta", wrong_rope_theta, |m| {
        m["sha256"].as_object_mut().unwrap().remove("config.json");
    });
    let dir = dir.display().to_string();
    let run = archon(&["parity", "--backend", "reference", "--suite", "model", "--fixture", &dir]);
    let run = run.failed_with(1, "error: 1 of 1 suites failed");
    assert!(run.stdout.starts_with("FAIL qwen3_vl on reference: 75 checks, "), "{}", run.stdout);
    assert!(run.stdout.contains("  FAIL text: logits full: max |err|"), "{}", run.stdout);
}

#[test]
fn parity_rejects_fixtures_that_fail_their_digest() {
    let dir = tiny_copy("stale-digest", wrong_rope_theta, |_| {});
    let dir = dir.display().to_string();
    archon(&["parity", "--backend", "reference", "--suite", "model", "--fixture", &dir])
        .failed_with(1, "config.json: sha256 ");
}

fn report(label: &str, concurrency: &[usize]) -> ServeReport {
    let level = |c: usize| Level {
        concurrency: c,
        requests: 2 * c,
        errors: 0,
        wall_s: 1.5,
        ttft_p50_s: 0.25,
        ttft_p95_s: 0.5,
        ttft_mean_s: 0.3,
        e2e_p50_s: 1.0,
        decode_tps_p50: Some(40.0),
        output_tps: 80.0 * c as f64,
        prompt_tokens_mean: Some(900.0),
        output_tokens_mean: 64.0,
        peak_footprint_bytes: Some(1 << 30),
        first_error: None,
    };
    ServeReport {
        label: label.into(),
        model: "m".into(),
        url: "http://127.0.0.1:8000".into(),
        device: Some("Apple M5".into()),
        image: "640x480 png".into(),
        corpus_sha256: "0".into(),
        prompt: "p".into(),
        max_tokens: 64,
        extra: Map::new(),
        idle_footprint_bytes: None,
        peak_footprint_bytes: Some(1 << 30),
        sample_head: String::new(),
        levels: concurrency.iter().map(|&c| level(c)).collect(),
    }
}

#[test]
fn bench_table_renders_saved_reports_in_order() {
    let dir = scratch("bench-table");
    let reports = [report("archon", &[1, 4]), report("baseline", &[1])];
    let paths: Vec<String> = reports
        .iter()
        .map(|r| {
            let path = dir.join(format!("{}.json", r.label));
            std::fs::write(&path, serde_json::to_string(r).unwrap()).unwrap();
            path.display().to_string()
        })
        .collect();
    let run = archon(&[vec!["bench", "table"], paths.iter().map(String::as_str).collect()].concat());
    assert_eq!(run.succeeded().stdout, markdown(&reports));
}

#[test]
fn bench_gate_warns_by_default_and_fails_when_strict() {
    let dir = scratch("bench-gate");
    let write = |r: &ServeReport| {
        let path = dir.join(format!("{}.json", r.label));
        std::fs::write(&path, serde_json::to_string(r).unwrap()).unwrap();
        path.display().to_string()
    };
    let base = write(&report("baseline", &[1, 4]));
    let mut slow = report("archon", &[1, 4]);
    slow.levels[1].output_tps /= 2.0;
    let slow = write(&slow);
    let soft = archon(&["bench", "gate", &slow, "--baseline", &base]).succeeded();
    assert!(soft.stdout.contains("| 4 | OutputTps | 160.0 | ≥ 320.0 | FAIL |"), "{}", soft.stdout);
    assert!(soft.stderr.contains("warning: archon: 1 of 8 checks failed"), "{}", soft.stderr);
    archon(&["bench", "gate", &slow, "--baseline", &base, "--strict"]).failed_with(1, "archon: 1 of 8 checks failed");
    let pass = archon(&["bench", "gate", &base, "--baseline", &base, "--strict"]).succeeded();
    assert!(!pass.stdout.contains("FAIL") && pass.stderr.is_empty(), "{}\n{}", pass.stdout, pass.stderr);
}

#[test]
fn bench_table_rejects_unreadable_reports() {
    let dir = scratch("bench-table-bad");
    let bad = dir.join("bad.json");
    std::fs::write(&bad, "{}").unwrap();
    let missing = dir.join("missing.json").display().to_string();
    archon(&["bench", "table", &missing]).failed_with(1, "error: reading ");
    archon(&["bench", "table", &bad.display().to_string()]).failed_with(1, "error: parsing ");
}
