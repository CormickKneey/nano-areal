use std::path::{Path, PathBuf};

use archon_core::Error;
use archon_models::GenerationConfig;
use archon_models::checkpoint::resolve;

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-models-checkpoint").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl")
}

#[test]
fn generation_config_reads_sampling_defaults() {
    let g = GenerationConfig::parse(
        r#"{"eos_token_id": [151645, 151643], "top_k": 20, "temperature": 0.7, "top_p": 0.8, "min_p": 0.0, "repetition_penalty": 1.05, "do_sample": true}"#,
    )
    .unwrap();
    assert_eq!(
        g,
        GenerationConfig {
            eos_token_ids: vec![151645, 151643],
            temperature: Some(0.7),
            top_p: Some(0.8),
            top_k: Some(20),
            min_p: Some(0.0),
            repetition_penalty: Some(1.05),
        }
    );
}

#[test]
fn generation_config_eos_is_a_scalar_a_list_or_absent() {
    for (json, eos) in [
        (r#"{"eos_token_id": 7}"#, vec![7]),
        (r#"{"eos_token_id": [1, 2, 3]}"#, vec![1, 2, 3]),
        (r#"{"eos_token_id": []}"#, vec![]),
        (r#"{"eos_token_id": null}"#, vec![]),
        ("{}", vec![]),
        (r#"{"eos_token_id": 4294967295}"#, vec![u32::MAX]),
    ] {
        assert_eq!(GenerationConfig::parse(json).unwrap().eos_token_ids, eos, "{json}");
    }
}

#[test]
fn generation_config_ignores_mistyped_sampling_fields() {
    let g = GenerationConfig::parse(r#"{"temperature": "hot", "top_k": -1, "top_p": null}"#).unwrap();
    assert_eq!(g, GenerationConfig::default());
}

#[test]
fn generation_config_rejects_invalid_eos_ids() {
    for json in [
        r#"{"eos_token_id": "x"}"#,
        r#"{"eos_token_id": -1}"#,
        r#"{"eos_token_id": 4294967296}"#,
        r#"{"eos_token_id": [1, "x"]}"#,
        r#"{"eos_token_id": 1.5}"#,
    ] {
        assert!(matches!(GenerationConfig::parse(json), Err(Error::Config(_))), "{json}");
    }
    assert!(matches!(GenerationConfig::parse("{"), Err(Error::Json(_))));
}

#[test]
fn generation_config_read_defaults_when_the_file_is_absent() {
    assert_eq!(GenerationConfig::read(&tiny()).unwrap(), GenerationConfig::default());
    assert_eq!(GenerationConfig::read(&scratch("absent")).unwrap(), GenerationConfig::default());
}

#[test]
fn generation_config_read_parses_the_file_and_names_it_on_error() {
    let dir = scratch("present");
    std::fs::write(dir.join("generation_config.json"), r#"{"eos_token_id": 5, "top_k": 3}"#).unwrap();
    let g = GenerationConfig::read(&dir).unwrap();
    assert_eq!((g.eos_token_ids, g.top_k), (vec![5], Some(3)));
    for body in ["{", r#"{"eos_token_id": "x"}"#] {
        std::fs::write(dir.join("generation_config.json"), body).unwrap();
        let err = GenerationConfig::read(&dir).unwrap_err();
        assert!(matches!(&err, Error::Config(m) if m.contains("generation_config.json")), "{err:?}");
    }
}

#[test]
fn resolve_returns_existing_directories_unchanged() {
    assert_eq!(resolve(tiny().to_str().unwrap()).unwrap(), tiny());
    assert_eq!(resolve(".").unwrap(), PathBuf::from("."));
}

#[test]
fn resolve_rejects_unknown_paths_and_repos() {
    for spec in ["no-such-dir", "./no/such", "/no/such/dir", "a/b/c", "no-such-org/no-such-model", "org/model@rev"] {
        let err = resolve(spec).unwrap_err();
        assert!(matches!(&err, Error::Config(m) if m.starts_with(spec)), "{spec}: {err:?}");
    }
    let file = tiny().join("config.json");
    assert!(matches!(resolve(file.to_str().unwrap()), Err(Error::Config(_))));
}
