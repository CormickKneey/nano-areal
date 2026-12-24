use std::path::PathBuf;

use archon_core::Error;
use archon_train::loss::{AdvantageStats, Incomplete, group_advantages, is_offpolicy};
use serde_json::Value;

const ADVANTAGE_TOLERANCE: f64 = 1e-12;

fn vectors(module: &str) -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../formal/vectors").join(format!("{module}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).expect("vector file is a JSON list of cases")
}

fn cases(name: &str) -> Vec<(Value, Value)> {
    let found: Vec<_> = vectors("rl")
        .into_iter()
        .filter(|c| c["input"]["fn"] == name)
        .map(|c| (c["input"].clone(), c["output"].clone()))
        .collect();
    assert!(!found.is_empty(), "no {name} cases");
    found
}

fn ints(v: &Value) -> Vec<i64> {
    v.as_array().expect("integer list").iter().map(|x| x.as_i64().expect("integer")).collect()
}

struct Computed {
    advantages: Vec<f64>,
    stats: AdvantageStats,
}

fn compute(input: &Value) -> Result<Computed, String> {
    let rewards: Vec<f64> = ints(&input["rewards"]).into_iter().map(|r| r as f64).collect();
    let group_size = input["group_size"].as_u64().map(|g| g as usize);
    let scale = input["scale"].as_bool().expect("scale flag");
    let on_incomplete = match input["on_incomplete"].as_str().expect("on_incomplete") {
        "batch" => Incomplete::Batch,
        "zeros" => Incomplete::Zeros,
        other => panic!("unknown on_incomplete {other}"),
    };
    let ids: Option<Vec<String>> =
        input["group_ids"].as_array().map(|a| a.iter().map(|s| s.as_str().expect("group id").to_owned()).collect());
    match group_advantages(&rewards, group_size, scale, on_incomplete, ids.as_deref()) {
        Ok((advantages, stats)) => Ok(Computed { advantages, stats }),
        Err(Error::Invalid(msg)) => Err(msg),
        Err(e) => panic!("unexpected error kind: {e}"),
    }
}

fn computed_cases() -> Vec<(Value, Value, Computed)> {
    cases("group_advantages")
        .into_iter()
        .filter(|(_, out)| out.get("error").is_none())
        .map(|(input, out)| {
            let got = compute(&input).unwrap_or_else(|e| panic!("{input}: unexpected error {e}"));
            (input, out, got)
        })
        .collect()
}

fn exact(out: &Value) -> Vec<(i64, i64)> {
    ints(&out["numerators"]).into_iter().zip(ints(&out["denominators"])).collect()
}

#[test]
fn unscaled_advantages_are_the_exact_centered_rewards() {
    for (input, out, got) in computed_cases().into_iter().filter(|(i, _, _)| i["scale"] == false) {
        let want = exact(&out);
        assert_eq!(got.advantages.len(), want.len(), "{input}");
        for (a, (num, den)) in got.advantages.iter().zip(want) {
            let w = num as f64 / den as f64;
            assert!((a - w).abs() <= ADVANTAGE_TOLERANCE, "{input}: {a} vs {num}/{den}");
        }
    }
}

#[test]
fn scaled_advantages_keep_the_sign_and_zeros_of_the_centered_rewards() {
    for (input, out, got) in computed_cases().into_iter().filter(|(i, _, _)| i["scale"] == true) {
        let want = exact(&out);
        assert_eq!(got.advantages.len(), want.len(), "{input}");
        for (a, (num, _)) in got.advantages.iter().zip(want) {
            assert!(a.is_finite(), "{input}: {a}");
            let sign = i64::from(*a > 0.0) - i64::from(*a < 0.0);
            assert_eq!(sign, num.signum(), "{input}: {a} vs numerator {num}");
        }
    }
}

#[test]
fn advantage_stats_match_the_spec() {
    for (input, out, got) in computed_cases() {
        let want = AdvantageStats {
            incomplete_groups: out["incomplete_groups"].as_u64().expect("incomplete_groups") as usize,
            skipped_groups: out["skipped_groups"].as_u64().expect("skipped_groups") as usize,
            scope: out["scope"].as_str().expect("scope").to_owned(),
        };
        assert_eq!(got.stats, want, "{input}");
    }
}

#[test]
fn mismatched_group_ids_are_rejected() {
    let rejected: Vec<_> =
        cases("group_advantages").into_iter().filter(|(_, out)| out.get("error").is_some()).collect();
    assert!(!rejected.is_empty());
    for (input, out) in rejected {
        let err = compute(&input).err().unwrap_or_else(|| panic!("{input}: accepted"));
        assert_eq!(err, out["error"].as_str().expect("error message"), "{input}");
    }
}

#[test]
fn offpolicy_iff_gap_outside_zero_to_max() {
    for (input, out) in cases("is_offpolicy") {
        let gap = input["version_gap"].as_i64().expect("version_gap");
        let max = input["max"].as_i64().expect("max");
        assert_eq!(is_offpolicy(gap, max), out.as_bool().expect("verdict"), "{input}");
    }
}
