use std::path::{Path, PathBuf};

use archon_conformance::model::{FixtureTol, check_model};
use archon_conformance::{Report, fixture_dir};
use archon_core::{DType, KvStore, LogitsRows, Model, SafetensorsStore, SeqChunk, SeqId, WeightSource, forward_step};
use archon_models::LoadOptions;
use archon_nn::DenseStore;
use archon_reference::Reference;
use serde_json::json;

const DECODE_STEPS: usize = 4;
const FORCED_STEP: usize = 2;

fn tiny_model() -> Box<dyn Model<Reference>> {
    archon_models::load::<Reference>(fixture_dir("tiny-qwen3-vl"), &LoadOptions { dtype: DType::F32 }).unwrap()
}

fn tiny_text_prompt() -> Vec<u32> {
    let store = SafetensorsStore::open(fixture_dir("tiny-qwen3-vl").join("case_text.safetensors")).unwrap();
    let ids = store.view("input_ids").unwrap().host().to_f32().unwrap();
    ids[..17].iter().map(|&t| t as u32).collect()
}

fn logits(model: &dyn Model<Reference>, tokens: &[u32], rows: LogitsRows) -> Vec<f32> {
    let layout = model.layout(tokens, &[]).unwrap();
    let mut store = DenseStore::<Reference>::new(model.spec().num_layers);
    store.add_seq();
    let chunk = SeqChunk { tokens, layout: &layout, media: &[], logits: rows };
    let out = forward_step(model, &mut store, &[SeqId(0)], &[chunk], None).unwrap();
    out.into_iter().next().flatten().unwrap().to_vec_f32().unwrap()
}

fn ranked(row: &[f32]) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    ids.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
    ids
}

fn decode(model: &dyn Model<Reference>, pick: impl Fn(usize, &[u32]) -> u32) -> Vec<u32> {
    let mut tokens = tiny_text_prompt();
    for step in 0..DECODE_STEPS {
        let last = logits(model, &tokens, LogitsRows::Last);
        tokens.push(pick(step, &ranked(&last)));
    }
    tokens
}

fn write_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(name.to_string(), json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}));
    }
    let mut header = serde_json::Value::Object(header).to_string();
    header.push_str(&" ".repeat((8 - header.len() % 8) % 8));
    let bytes = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &data].concat();
    std::fs::write(path, bytes).unwrap();
}

fn greedy_fixture(name: &str, model: &dyn Model<Reference>, tokens: &[u32], oracle: &[f32]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-conformance-greedy").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (n, vocab) = (tokens.len(), model.spec().vocab_size);
    let layout = model.layout(tokens, &[]).unwrap();
    let positions = (0..3).flat_map(|a| layout.positions.iter().map(move |p| p[a] as f32)).collect();
    write_safetensors(
        &dir.join("case_greedy.safetensors"),
        &[
            ("input_ids", vec![n], tokens.iter().map(|&t| t as f32).collect()),
            ("position_ids", vec![3, n], positions),
            ("rope_delta", vec![1], vec![(layout.next_position - n as i32) as f32]),
            ("logits", vec![n, vocab], oracle.to_vec()),
        ],
    );
    let manifest = json!({
        "family": "qwen3_vl",
        "cases": [{
            "name": "text",
            "file": "case_greedy.safetensors",
            "prompt_len": n - DECODE_STEPS,
            "total_len": n,
            "media": [],
            "decode": "greedy",
        }],
    });
    std::fs::write(dir.join("MANIFEST.json"), manifest.to_string()).unwrap();
    dir
}

fn greedy_check(report: &Report) -> Option<String> {
    let mut greedy = report.checks.iter().filter(|c| c.name == "text: greedy");
    let check = greedy.next().unwrap_or_else(|| panic!("no greedy check:\n{report}"));
    assert!(greedy.next().is_none());
    check.failure.clone()
}

fn non_greedy_failures(report: &Report) -> Vec<String> {
    report.failures().filter(|c| c.name != "text: greedy").map(|c| c.name.clone()).collect()
}

struct Forced {
    model: Box<dyn Model<Reference>>,
    tokens: Vec<u32>,
    oracle: Vec<f32>,
    row: usize,
    top: usize,
    forced: usize,
}

fn forced_runner_up() -> Forced {
    let model = tiny_model();
    let tokens = decode(model.as_ref(), |step, ranked| if step == FORCED_STEP { ranked[1] } else { ranked[0] });
    let oracle = logits(model.as_ref(), &tokens, LogitsRows::All);
    let vocab = model.spec().vocab_size;
    let row = tokens.len() - DECODE_STEPS + FORCED_STEP - 1;
    let top = ranked(&oracle[row * vocab..(row + 1) * vocab])[0] as usize;
    let forced = tokens[row + 1] as usize;
    assert_ne!(top, forced);
    Forced { model, tokens, oracle, row, top, forced }
}

impl Forced {
    fn bound(&self) -> f32 {
        let tol = FixtureTol::F32.logits;
        let top = self.oracle[self.row * self.model.spec().vocab_size + self.top];
        2.0 * (tol.atol + tol.rtol * top.abs())
    }

    fn check_with_forced_margin(&self, name: &str, margin_in_bounds: f32) -> Report {
        let vocab = self.model.spec().vocab_size;
        let mut oracle = self.oracle.clone();
        let row = &mut oracle[self.row * vocab..(self.row + 1) * vocab];
        row[self.forced] = row[self.top] + margin_in_bounds * self.bound();
        let dir = greedy_fixture(name, self.model.as_ref(), &self.tokens, &oracle);
        check_model(&dir, self.model.as_ref(), FixtureTol::F32).unwrap()
    }
}

#[test]
fn greedy_case_passes_when_the_model_reproduces_the_oracle_picks() {
    let model = tiny_model();
    let tokens = decode(model.as_ref(), |_, ranked| ranked[0]);
    let oracle = logits(model.as_ref(), &tokens, LogitsRows::All);
    let dir = greedy_fixture("reproduced", model.as_ref(), &tokens, &oracle);
    let report = check_model(&dir, model.as_ref(), FixtureTol::F32).unwrap();
    report.assert_ok();
    assert_eq!(greedy_check(&report), None);
}

#[test]
fn random_decode_cases_have_no_greedy_check() {
    let report = check_model(&fixture_dir("tiny-qwen3-vl"), tiny_model().as_ref(), FixtureTol::F32).unwrap();
    report.assert_ok();
    assert!(!report.checks.iter().any(|c| c.name.ends_with(": greedy")), "{report}");
}

#[test]
fn greedy_case_fails_when_the_model_picks_another_decided_token() {
    let forced = forced_runner_up();
    let report = forced.check_with_forced_margin("decided", 3.0);
    let why = greedy_check(&report).expect("a decided step picked another token");
    assert_eq!(why, format!("decode steps [{FORCED_STEP}] pick another token (0 ties)"));
}

#[test]
fn greedy_case_skips_oracle_ties_within_twice_the_logits_tolerance() {
    let forced = forced_runner_up();
    for (name, margin) in [("tie-above", 0.5), ("tie-exact", 0.0), ("tie-below", -0.5)] {
        let report = forced.check_with_forced_margin(name, margin);
        assert_eq!(greedy_check(&report), None, "{name}:\n{report}");
    }
}

#[test]
fn greedy_case_rejects_fixtures_whose_oracle_does_not_pick_the_decode_token() {
    let forced = forced_runner_up();
    let report = forced.check_with_forced_margin("not-picked", -3.0);
    let step = forced.tokens.len() - DECODE_STEPS + FORCED_STEP;
    assert_eq!(greedy_check(&report), Some(format!("fixture: oracle logits do not pick decode token {step}")));

    let unedited = greedy_fixture("runner-up", forced.model.as_ref(), &forced.tokens, &forced.oracle);
    let report = check_model(&unedited, forced.model.as_ref(), FixtureTol::F32).unwrap();
    assert_eq!(greedy_check(&report), Some(format!("fixture: oracle logits do not pick decode token {step}")));
    assert!(non_greedy_failures(&report).is_empty(), "{report}");
}
