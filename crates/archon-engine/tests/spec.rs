use std::path::PathBuf;

use archon_core::MediaSpan;
use archon_engine::hash::{chain_root, extend_chain};
use archon_engine::sampling::{philox4x32_10, uniform};
use archon_engine::{MediaHash, Weights};
use archon_nn::BlockHash;
use serde_json::Value;

const UNIT: f64 = (1u64 << 53) as f64;

fn vectors(module: &str) -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../formal/vectors").join(format!("{module}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).expect("vector file is a JSON list of cases")
}

fn cases(name: &str) -> Vec<(Value, Value)> {
    let found: Vec<_> = vectors("sampler")
        .into_iter()
        .filter(|c| c["input"]["fn"] == name)
        .map(|c| (c["input"].clone(), c["output"].clone()))
        .collect();
    assert!(!found.is_empty(), "no {name} cases");
    found
}

fn num(v: &Value) -> u64 {
    v.as_u64().unwrap_or_else(|| panic!("{v} is not a u64"))
}

fn words<const N: usize>(v: &Value) -> [u32; N] {
    let list: Vec<u32> = v.as_array().expect("word list").iter().map(|w| u32::try_from(num(w)).unwrap()).collect();
    list.try_into().unwrap_or_else(|_| panic!("{v} has not {N} words"))
}

fn bits(seed: u64, draw: u64) -> u64 {
    let u = uniform(seed, draw);
    assert!((0.0..1.0).contains(&u), "uniform({seed}, {draw}) = {u}");
    let scaled = u * UNIT;
    assert_eq!(scaled.fract(), 0.0, "uniform({seed}, {draw}) is not a multiple of 2^-53");
    scaled as u64
}

#[test]
fn philox4x32_10_matches_spec_bit_exactly() {
    for (input, output) in cases("philox4x32_10") {
        let got = philox4x32_10(words(&input["ctr"]), words(&input["key"]));
        assert_eq!(got, words::<4>(&output), "{input}");
    }
}

#[test]
fn uniform_is_spec_bits_over_two_pow_53() {
    for (input, output) in cases("uniform") {
        let (seed, draw) = (num(&input["seed"]), num(&input["draw"]));
        assert_eq!(bits(seed, draw), num(&output["bits"]), "{input}");
    }
}

#[test]
fn batch_draw_is_keyed_by_seed_and_tokens_generated_only() {
    for (input, output) in cases("batch") {
        let got: Vec<Value> = input["rows"]
            .as_array()
            .expect("rows")
            .iter()
            .map(|row| bits(num(&row["seed"]), num(&row["generated"])).into())
            .collect();
        assert_eq!(Value::Array(got), output, "{input}");
    }
}

fn index(v: &Value) -> usize {
    usize::try_from(num(v)).unwrap()
}

fn salt(v: &Value) -> Option<&str> {
    if v.is_null() { None } else { Some(v.as_str().expect("salt is a string or null")) }
}

fn weights(v: &Value) -> Weights {
    match v.as_str() {
        Some("policy") => Weights::Policy,
        Some("base") => Weights::Base,
        _ => panic!("{v} is not a weights name"),
    }
}

fn chain_of(side: &Value, block_size: usize, with_media: bool) -> Vec<BlockHash> {
    let root = chain_root(salt(&side["salt"]), weights(&side["weights"]));
    let tokens: Vec<u32> =
        side["tokens"].as_array().expect("tokens").iter().map(|t| u32::try_from(num(t)).unwrap()).collect();
    let spans: Vec<MediaSpan> = side["spans"]
        .as_array()
        .expect("spans")
        .iter()
        .map(|s| MediaSpan {
            start: index(&s["start"]),
            len: index(&s["len"]),
            media: index(&s["media"]),
            offset: index(&s["offset"]),
        })
        .collect();
    let media: Vec<MediaHash> = side["media"]
        .as_array()
        .expect("media")
        .iter()
        .map(|m| MediaHash([u8::try_from(num(m)).unwrap(); 32]))
        .collect();
    let mut chain = Vec::new();
    extend_chain(&mut chain, &root, &tokens, &spans, &media, block_size, with_media);
    chain
}

fn prefix_cases() -> Vec<(Value, Vec<BlockHash>, Vec<BlockHash>)> {
    vectors("prefix_cache")
        .into_iter()
        .map(|c| {
            let input = &c["input"];
            let block_size = index(&input["block_size"]);
            let with_media = input["with_media"].as_bool().expect("with_media");
            let a = chain_of(&input["a"], block_size, with_media);
            let b = chain_of(&input["b"], block_size, with_media);
            (c, a, b)
        })
        .collect()
}

#[test]
fn chain_has_one_hash_per_whole_block() {
    for (case, a, b) in prefix_cases() {
        assert_eq!(a.len() as u64, num(&case["output"]["blocks_a"]), "{}", case["input"]);
        assert_eq!(b.len() as u64, num(&case["output"]["blocks_b"]), "{}", case["input"]);
    }
}

#[test]
fn hashes_agree_iff_root_and_block_prefix_agree() {
    for (case, a, b) in prefix_cases() {
        let got: Vec<Value> = a.iter().zip(&b).map(|(x, y)| (x == y).into()).collect();
        assert_eq!(Value::Array(got), case["output"]["shared"], "{}", case["input"]);
    }
}
