use std::path::{Path, PathBuf};

use archon_core::{DType, Error, MemoryWeights, Modality, RgbImage, SafetensorsStore};
use archon_models::{FAMILIES, LoadOptions, ProcessorOptions, family, load, load_processor, load_source};
use archon_reference::Reference;
use serde_json::{Value, json};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures").join(name)
}

fn scratch(name: &str, config: Option<&Value>) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-models-registry").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    if let Some(config) = config {
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    }
    dir
}

fn f32_opts() -> LoadOptions {
    LoadOptions { dtype: DType::F32 }
}

fn tiny_config(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(name).join("config.json")).unwrap()).unwrap()
}

fn load_config(config: &Value) -> archon_core::Result<()> {
    load_source::<Reference>(&config.to_string(), &MemoryWeights::new(), &f32_opts()).map(|_| ())
}

#[test]
fn every_model_type_belongs_to_exactly_one_family() {
    let names: Vec<&str> = FAMILIES.iter().map(|f| f.name).collect();
    assert_eq!(names, ["qwen3_vl", "qwen2_5_omni"]);
    for f in FAMILIES {
        assert!(!f.model_types.is_empty(), "{}", f.name);
        for t in f.model_types {
            assert_eq!(family(t), Some(*f), "{t}");
        }
    }
}

#[test]
fn family_resolves_hf_model_types() {
    assert_eq!(family("qwen3_vl").map(|f| f.name), Some("qwen3_vl"));
    for t in ["qwen2_5_omni", "qwen2_5_omni_thinker"] {
        assert_eq!(family(t).map(|f| f.name), Some("qwen2_5_omni"));
    }
    for t in ["llama", "", "Qwen3_VL", "qwen3_vl_text", "qwen2_5_vl"] {
        assert!(family(t).is_none(), "{t}");
    }
}

#[test]
fn load_options_default_to_bf16() {
    assert_eq!(LoadOptions::default().dtype, DType::BF16);
}

#[test]
fn load_dispatches_tiny_checkpoints_to_their_family() {
    for (name, model_type, modalities) in [
        ("tiny-qwen3-vl", "qwen3_vl", vec![Modality::Text, Modality::Image, Modality::Video]),
        ("tiny-qwen2.5-omni", "qwen2_5_omni", vec![Modality::Text, Modality::Image, Modality::Video, Modality::Audio]),
    ] {
        let model = load::<Reference>(fixture(name), &f32_opts()).unwrap();
        let spec = model.spec();
        assert_eq!(spec.model_type, model_type);
        assert_eq!(spec.modalities, modalities);
        assert_eq!(spec.dtype, DType::F32);
        assert_eq!((spec.vocab_size, spec.hidden_size, spec.num_layers), (512, 96, 3), "{name}");
    }
}

#[test]
fn load_source_equals_load_from_the_directory() {
    let dir = fixture("tiny-qwen3-vl");
    let store = SafetensorsStore::open(&dir).unwrap();
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let a = load_source::<Reference>(&config, &store, &f32_opts()).unwrap();
    let b = load::<Reference>(&dir, &f32_opts()).unwrap();
    assert_eq!(a.spec(), b.spec());
}

#[test]
fn unknown_model_types_are_unsupported_and_list_the_supported_ones() {
    let err = load_config(&json!({"model_type": "llama"})).unwrap_err();
    let Error::Unsupported(msg) = &err else { panic!("{err:?}") };
    for t in FAMILIES.iter().flat_map(|f| f.model_types) {
        assert!(msg.contains(t), "{msg}");
    }
    let dir = scratch("llama", Some(&json!({"model_type": "llama"})));
    assert!(matches!(load_processor(&dir, &ProcessorOptions::default()), Err(Error::Unsupported(_))));
}

#[test]
fn configs_without_a_model_type_are_config_errors() {
    for config in [json!({}), json!({"model_type": null}), json!({"model_type": 3})] {
        assert!(matches!(load_config(&config), Err(Error::Config(_))), "{config}");
        let dir = scratch("no-model-type", Some(&config));
        assert!(matches!(load_processor(&dir, &ProcessorOptions::default()), Err(Error::Config(_))), "{config}");
    }
}

#[test]
fn malformed_config_json_is_a_json_error() {
    let err = load_source::<Reference>("{", &MemoryWeights::new(), &f32_opts()).err().unwrap();
    assert!(matches!(err, Error::Json(_)), "{err:?}");
    let dir = scratch("bad-json", None);
    std::fs::write(dir.join("config.json"), "{").unwrap();
    assert!(matches!(load_processor(&dir, &ProcessorOptions::default()), Err(Error::Json(_))));
}

#[test]
fn foreign_quantization_methods_are_unsupported() {
    for key in ["quantization", "quantization_config"] {
        for q in [json!({"quant_method": "gptq", "bits": 4}), json!({"quant_method": "awq"}), json!({"mode": "mxfp4"})]
        {
            let mut config = tiny_config("tiny-qwen3-vl");
            config[key] = q.clone();
            let err = load_config(&config).unwrap_err();
            assert!(matches!(err, Error::Unsupported(_)), "{key} {q}: {err:?}");
        }
    }
}

#[test]
fn mlx_affine_quantization_passes_the_check() {
    for q in [json!({"group_size": 64, "bits": 4}), json!({"group_size": 64, "bits": 4, "mode": "affine"}), json!(4)] {
        let mut config = tiny_config("tiny-qwen3-vl");
        config["quantization"] = q.clone();
        let err = load_config(&config).unwrap_err();
        assert!(matches!(err, Error::Weights(_)), "{q}: {err:?}");
    }
}

#[test]
fn missing_weights_are_weights_errors() {
    for name in ["tiny-qwen3-vl", "tiny-qwen2.5-omni"] {
        let err = load_config(&tiny_config(name)).unwrap_err();
        assert!(matches!(err, Error::Weights(_)), "{name}: {err:?}");
    }
}

#[test]
fn load_needs_a_config_and_weights() {
    let missing = load::<Reference>(fixture("no-such-checkpoint"), &f32_opts()).err().unwrap();
    assert!(matches!(&missing, Error::Config(m) if m.contains("config.json")), "{missing:?}");
    let dir = scratch("config-only", Some(&tiny_config("tiny-qwen3-vl")));
    assert!(load::<Reference>(&dir, &f32_opts()).is_err());
}

#[test]
fn load_processor_dispatches_tiny_checkpoints_to_their_family() {
    let image = archon_core::Media::Image(RgbImage::new(40, 24, vec![128; 40 * 24 * 3]).unwrap());
    for (name, modalities, tool_parser) in [
        ("tiny-qwen3-vl", &[Modality::Image, Modality::Video][..], "hermes"),
        ("tiny-qwen2.5-omni", &[Modality::Image, Modality::Video, Modality::Audio][..], "none"),
    ] {
        let p = load_processor(fixture(name), &ProcessorOptions::default()).unwrap();
        assert_eq!(p.media().modalities(), modalities, "{name}");
        assert_eq!(p.chat().tool_parser().name(), tool_parser, "{name}");
        assert_eq!(p.media().process(&image).unwrap().input.meta.modality, Modality::Image, "{name}");
    }
}

#[test]
fn load_processor_needs_config_and_tokenizer() {
    let err = load_processor(Path::new(env!("CARGO_MANIFEST_DIR")), &ProcessorOptions::default()).err().unwrap();
    assert!(matches!(&err, Error::Config(m) if m.contains("config.json")), "{err:?}");
    let processor_only = fixture("processor/qwen3-vl/processor");
    let err = load_processor(processor_only, &ProcessorOptions::default()).err().unwrap();
    assert!(err.to_string().contains("tokenizer.json"), "{err}");
}
