use std::path::PathBuf;

use archon_tokenizer::StopMatcher;
use serde_json::Value;

fn vectors(module: &str) -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../formal/vectors").join(format!("{module}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).expect("vector file is a JSON list of cases")
}

fn cases(name: &str) -> Vec<(Value, Value)> {
    let found: Vec<_> = vectors("text")
        .into_iter()
        .filter(|c| c["input"]["fn"] == name)
        .map(|c| (c["input"].clone(), c["output"].clone()))
        .collect();
    assert!(!found.is_empty(), "no {name} cases");
    found
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().expect("string list").iter().map(|s| s.as_str().expect("string").to_owned()).collect()
}

fn matcher(input: &Value) -> StopMatcher {
    StopMatcher::new(strings(&input["stops"]), input["include"].as_bool().expect("include flag"))
}

struct Run {
    pushes: Vec<String>,
    flush: String,
    hit: Option<String>,
}

fn run(mut m: StopMatcher, chunks: &[String]) -> Run {
    let pushes = chunks.iter().map(|c| m.push(c)).collect();
    let flush = m.flush();
    Run { pushes, flush, hit: m.hit().map(str::to_owned) }
}

fn hit(v: &Value) -> Option<String> {
    v.as_str().map(str::to_owned)
}

#[test]
fn push_emits_spec_text_per_chunk() {
    for (input, output) in cases("stop") {
        let got = run(matcher(&input), &strings(&input["chunks"]));
        assert_eq!(got.pushes, strings(&output["pushes"]), "{input}");
    }
}

#[test]
fn flush_releases_spec_held_text() {
    for (input, output) in cases("stop") {
        let got = run(matcher(&input), &strings(&input["chunks"]));
        assert_eq!(got.flush, output["flush"].as_str().expect("flush text"), "{input}");
    }
}

#[test]
fn hit_reports_the_spec_stop() {
    for (input, output) in cases("stop") {
        let got = run(matcher(&input), &strings(&input["chunks"]));
        assert_eq!(got.hit, hit(&output["hit"]), "{input}");
    }
}

#[test]
fn whole_text_in_one_push_matches_spec() {
    for (input, output) in cases("stop") {
        let whole = strings(&input["chunks"]).concat();
        let got = run(matcher(&input), &[whole]);
        let text = got.pushes.concat() + &got.flush;
        assert_eq!(text, output["whole"]["text"].as_str().expect("whole text"), "{input}");
        assert_eq!(got.hit, hit(&output["whole"]["hit"]), "{input}");
    }
}
