use std::path::PathBuf;

use archon_bench::{Level, Metric, ServeReport, gate, gate::targets};
use serde_json::{Map, Value, json};

fn level(concurrency: usize, ttft: f64, decode: Option<f64>, output: f64) -> Level {
    Level {
        concurrency,
        requests: 2 * concurrency,
        errors: 0,
        wall_s: 1.0,
        ttft_p50_s: ttft,
        ttft_p95_s: ttft,
        ttft_mean_s: ttft,
        e2e_p50_s: 1.0,
        decode_tps_p50: decode,
        output_tps: output,
        prompt_tokens_mean: Some(896.0),
        output_tokens_mean: 256.0,
        peak_footprint_bytes: None,
        first_error: None,
    }
}

fn report(label: &str, levels: Vec<Level>) -> ServeReport {
    let extra: Map<String, Value> = json!({"ignore_eos": true}).as_object().cloned().unwrap();
    ServeReport {
        label: label.into(),
        model: label.into(),
        url: "http://127.0.0.1:8000".into(),
        device: None,
        image: "1280x720 png".into(),
        corpus_sha256: "c0ffee".into(),
        prompt: "Describe this image in detail.".into(),
        max_tokens: 256,
        extra,
        idle_footprint_bytes: None,
        peak_footprint_bytes: None,
        sample_head: String::new(),
        levels,
    }
}

type Mutation = (&'static str, fn(&mut ServeReport));

fn baselines() -> Vec<ServeReport> {
    vec![
        report("a", vec![level(1, 0.6, Some(90.0), 70.0), level(4, 1.8, Some(55.0), 160.0)]),
        report("b", vec![level(1, 0.5, Some(80.0), 75.0), level(4, 2.0, Some(63.0), 150.0)]),
    ]
}

fn results(file: &str) -> ServeReport {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/results").join(file);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn failing(g: &archon_bench::Gate) -> Vec<(usize, Metric)> {
    g.verdicts.iter().filter(|v| !v.pass).map(|v| (v.concurrency, v.metric)).collect()
}

#[test]
fn target_is_best_baseline_per_concurrency() {
    let t = targets(&baselines()).unwrap();
    assert_eq!(t.len(), 2);
    assert_eq!((t[0].concurrency, t[0].ttft_p50_s, t[0].decode_tps_p50, t[0].output_tps), (1, 0.5, Some(90.0), 75.0));
    assert_eq!((t[1].concurrency, t[1].ttft_p50_s, t[1].decode_tps_p50, t[1].output_tps), (4, 1.8, Some(63.0), 160.0));
}

#[test]
fn target_concurrencies_are_the_union_sorted() {
    let b = vec![report("a", vec![level(8, 3.0, None, 200.0)]), report("b", vec![level(2, 1.0, None, 90.0)])];
    let c: Vec<usize> = targets(&b).unwrap().iter().map(|t| t.concurrency).collect();
    assert_eq!(c, [2, 8]);
}

#[test]
fn target_decode_uses_only_measured_baselines() {
    let b = vec![report("a", vec![level(1, 0.5, None, 70.0)]), report("b", vec![level(1, 0.6, Some(40.0), 60.0)])];
    assert_eq!(targets(&b).unwrap()[0].decode_tps_p50, Some(40.0));
    let none = vec![report("a", vec![level(1, 0.5, None, 70.0)])];
    assert_eq!(targets(&none).unwrap()[0].decode_tps_p50, None);
}

#[test]
fn target_rejects_empty_baselines() {
    assert!(targets(&[]).is_err());
    assert!(gate(&report("r", vec![]), &[]).is_err());
}

#[test]
fn target_rejects_baseline_with_failed_requests() {
    let mut b = baselines();
    b[1].levels[0].errors = 1;
    assert!(targets(&b).unwrap_err().to_string().contains("failed requests"));
}

#[test]
fn protocol_must_match_across_baselines_and_report() {
    let mutations: [Mutation; 5] = [
        ("corpus_sha256", |r| r.corpus_sha256 = "other".into()),
        ("image", |r| r.image = "640x480 png".into()),
        ("prompt", |r| r.prompt = "Count.".into()),
        ("max_tokens", |r| r.max_tokens = 128),
        ("extra", |r| r.extra = Map::new()),
    ];
    for (field, mutate) in mutations {
        let mut b = baselines();
        mutate(&mut b[1]);
        assert!(targets(&b).unwrap_err().to_string().contains(field), "{field}");
        let mut r = report("r", vec![level(1, 0.1, Some(100.0), 100.0), level(4, 0.1, Some(100.0), 200.0)]);
        mutate(&mut r);
        assert!(gate(&r, &baselines()).unwrap_err().to_string().contains(field), "{field}");
    }
    let mut renamed = report("r", vec![level(1, 0.1, Some(100.0), 100.0), level(4, 0.1, Some(100.0), 200.0)]);
    renamed.model = "other-model".into();
    renamed.url = "http://127.0.0.1:9000".into();
    assert!(gate(&renamed, &baselines()).unwrap().passed());
}

#[test]
fn gate_passes_at_exact_bounds() {
    let r = report("r", vec![level(1, 0.5, Some(90.0), 75.0), level(4, 1.8, Some(63.0), 160.0)]);
    let g = gate(&r, &baselines()).unwrap();
    assert!(g.passed());
    assert_eq!(g.failures(), 0);
    assert_eq!(g.verdicts.len(), 8);
    assert!(g.markdown().lines().skip(2).all(|l| l.ends_with("| pass |")));
}

#[test]
fn gate_checks_each_metric_in_its_direction() {
    let cases: [(Level, Metric); 4] = [
        (level(1, 0.5 + 1e-9, Some(90.0), 75.0), Metric::TtftP50),
        (level(1, 0.5, Some(90.0 - 1e-9), 75.0), Metric::DecodeTpsP50),
        (level(1, 0.5, None, 75.0), Metric::DecodeTpsP50),
        (level(1, 0.5, Some(90.0), 75.0 - 1e-9), Metric::OutputTps),
    ];
    for (l1, metric) in cases {
        let r = report("r", vec![l1, level(4, 1.0, Some(70.0), 170.0)]);
        let g = gate(&r, &baselines()).unwrap();
        assert_eq!(failing(&g), [(1, metric)]);
        assert!(!g.passed());
        assert!(g.markdown().contains("| FAIL |"));
    }
}

#[test]
fn gate_fails_levels_with_errors() {
    let mut r = report("r", vec![level(1, 0.1, Some(100.0), 100.0), level(4, 0.1, Some(100.0), 200.0)]);
    r.levels[1].errors = 2;
    let g = gate(&r, &baselines()).unwrap();
    assert_eq!(failing(&g), [(4, Metric::Errors)]);
}

#[test]
fn gate_fails_every_metric_of_a_missing_level() {
    let r = report("r", vec![level(1, 0.1, Some(100.0), 100.0), level(16, 0.1, Some(100.0), 100.0)]);
    let g = gate(&r, &baselines()).unwrap();
    assert_eq!(
        failing(&g),
        [(4, Metric::Errors), (4, Metric::TtftP50), (4, Metric::DecodeTpsP50), (4, Metric::OutputTps)]
    );
    assert!(g.verdicts.iter().filter(|v| v.concurrency == 4).all(|v| v.got.is_none()));
    assert!(g.verdicts.iter().all(|v| v.concurrency != 16));
}

#[test]
fn m0_baselines_give_the_recorded_targets() {
    let t = targets(&[results("m0/mlx-vlm.json"), results("m0/vllm-metal.json")]).unwrap();
    let rounded: Vec<(usize, i64, i64, i64)> = t
        .iter()
        .map(|t| {
            let r = |x: f64, s: f64| (x * s).round() as i64;
            (t.concurrency, r(t.ttft_p50_s, 1e3), r(t.decode_tps_p50.unwrap(), 10.0), r(t.output_tps, 10.0))
        })
        .collect();
    assert_eq!(rounded, [(1, 516, 914, 766), (4, 1783, 630, 1672), (8, 3408, 477, 2347)]);
}

#[test]
fn recorded_archon_results_against_m0() {
    let m0 = [results("m0/mlx-vlm.json"), results("m0/vllm-metal.json")];
    let m1 = gate(&results("m1/archon.json"), &m0).unwrap();
    assert_eq!(failing(&m1), [(4, Metric::DecodeTpsP50), (8, Metric::DecodeTpsP50)]);
    let m6 = gate(&results("m6/archon.json"), &m0).unwrap();
    assert_eq!(failing(&m6), [(8, Metric::DecodeTpsP50)]);
}
