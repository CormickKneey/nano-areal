//! `archon-models`: model families written once against `archon-core`, and
//! the registry that maps an HF checkpoint directory to a `Box<dyn Model<B>>`
//! and a request [`Processor`].
//!
//! Adding a family = a module with a type implementing [`Family`] (model:
//! config, weight names, host-side positions, towers; processor: media
//! preprocessing, prompt expansion, tool-call format) + one entry in the
//! `families!` list below + fixtures checked by `archon-conformance`
//! (`tools/fixtures/gen_fixtures.py`, `gen_processor_fixtures.py`).
//! Models address weights by canonical HF names; a family maps other
//! checkpoint dialects (e.g. mlx-community) with a [`archon_core::WeightNaming`].
//! Quantized linears / embeddings are detected per tensor by `archon-nn`.

use std::path::Path;

use archon_core::{Backend, DType, Error, Model, QuantMode, Result, SafetensorsStore, WeightSource};
use serde_json::Value;

pub mod checkpoint;
pub mod family;
#[cfg(feature = "flaws")]
pub mod flaws;
pub mod qwen2_5_omni;
pub mod qwen3_vl;

pub use checkpoint::GenerationConfig;
pub use family::{Family, FamilyInfo, Processor, ProcessorOptions};

/// The registry: generates [`FAMILIES`] and the `model_type` dispatch.
macro_rules! families {
    ($($family:ty),+ $(,)?) => {
        /// Every registered family.
        pub const FAMILIES: &[FamilyInfo] =
            &[$(FamilyInfo { name: <$family as Family>::NAME, model_types: <$family as Family>::MODEL_TYPES }),+];

        fn dispatch_model<B: Backend>(
            model_type: &str,
            config: &str,
            weights: &dyn WeightSource,
            opts: &LoadOptions,
        ) -> Result<Box<dyn Model<B>>> {
            $(if <$family as Family>::MODEL_TYPES.contains(&model_type) {
                return <$family as Family>::load_model::<B>(config, weights, opts);
            })+
            Err(unknown(model_type))
        }

        fn dispatch_processor(model_type: &str, dir: &Path, opts: &ProcessorOptions) -> Result<Processor> {
            $(if <$family as Family>::MODEL_TYPES.contains(&model_type) {
                return <$family as Family>::processor(dir, opts);
            })+
            Err(unknown(model_type))
        }
    };
}

families!(qwen3_vl::Qwen3VlFamily, qwen2_5_omni::Qwen25OmniFamily);

/// The family that loads `model_type`.
pub fn family(model_type: &str) -> Option<FamilyInfo> {
    FAMILIES.iter().copied().find(|f| f.model_types.contains(&model_type))
}

fn unknown(model_type: &str) -> Error {
    let supported: Vec<&str> = FAMILIES.iter().flat_map(|f| f.model_types.iter().copied()).collect();
    Error::unsupported(format!("model_type {model_type} (supported: {supported:?})"))
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// Compute dtype for floating weights and activations.
    pub dtype: DType,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { dtype: DType::BF16 }
    }
}

/// Load an HF-format checkpoint directory (`config.json` + `*.safetensors`).
pub fn load<B: Backend>(dir: impl AsRef<Path>, opts: &LoadOptions) -> Result<Box<dyn Model<B>>> {
    let dir = dir.as_ref();
    let config = read_config(dir)?;
    let store = SafetensorsStore::open(dir)?;
    load_source(&config, &store, opts)
}

/// Load the request processor of an HF checkpoint directory.
pub fn load_processor(dir: impl AsRef<Path>, opts: &ProcessorOptions) -> Result<Processor> {
    let dir = dir.as_ref();
    let config: Value = serde_json::from_str(&read_config(dir)?)?;
    dispatch_processor(model_type(&config)?, dir, opts)
}

fn read_config(dir: &Path) -> Result<String> {
    let path = dir.join("config.json");
    std::fs::read_to_string(&path).map_err(|e| Error::config(format!("{}: {e}", path.display())))
}

fn model_type(config: &Value) -> Result<&str> {
    config["model_type"].as_str().ok_or_else(|| Error::config("config.json has no model_type"))
}

/// Load from an in-memory `config.json` string and any weight source.
pub fn load_source<B: Backend>(
    config: &str,
    weights: &dyn WeightSource,
    opts: &LoadOptions,
) -> Result<Box<dyn Model<B>>> {
    let v: Value = serde_json::from_str(config)?;
    check_quantization(&v)?;
    dispatch_model::<B>(model_type(&v)?, config, weights, opts)
}

/// MLX checkpoints declare `quantization {bits, group_size, mode}`; bits and
/// group size are re-derived per tensor from shapes, so only the mode is
/// checked here. HF quantizers (`quant_method`: AWQ, GPTQ, ...) use other
/// tensor layouts and are rejected up front.
fn check_quantization(config: &Value) -> Result<()> {
    for key in ["quantization", "quantization_config"] {
        let Some(q) = config.get(key).filter(|q| q.is_object()) else { continue };
        if let Some(method) = q.get("quant_method").and_then(Value::as_str) {
            return Err(Error::unsupported(format!("{key}.quant_method {method:?} (supported: MLX affine)")));
        }
        if let Some(mode) = q.get("mode").and_then(Value::as_str) {
            QuantMode::parse(mode)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_resolves_model_types() {
        assert_eq!(family("qwen3_vl").map(|f| f.name), Some("qwen3_vl"));
        for t in ["qwen2_5_omni", "qwen2_5_omni_thinker"] {
            assert_eq!(family(t).map(|f| f.name), Some("qwen2_5_omni"));
        }
        assert!(family("llama").is_none());
        assert!(
            FAMILIES.iter().all(|f| f.model_types.iter().all(|t| family(t) == Some(*f))),
            "model_type claimed twice"
        );
    }

    #[test]
    fn processor_without_tokenizer_fails() {
        // The fixture processor directory has configs and a template but no
        // tokenizer.json: loading must fail, not degrade.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/processor/qwen3-vl/processor");
        let err = load_processor(dir, &ProcessorOptions::default()).err().expect("no tokenizer.json");
        assert!(err.to_string().contains("tokenizer.json"), "{err}");
        let err = load_processor(Path::new(env!("CARGO_MANIFEST_DIR")), &ProcessorOptions::default()).err().unwrap();
        assert!(err.to_string().contains("config.json"), "{err}");
    }

    #[test]
    fn tiny_fixture_is_servable() {
        // `tools/fixtures/gen_tiny_serving.py`: byte-level tokenizer, the real
        // Qwen3-VL template and processor configs scaled to the tiny ViT.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl");
        let p = load_processor(&dir, &ProcessorOptions::default()).unwrap();
        let img = archon_core::RgbImage::new(40, 24, vec![128; 40 * 24 * 3]).unwrap();
        let messages =
            serde_json::json!([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hé?"}]}]);
        let opts = archon_tokenizer::RenderOptions { add_generation_prompt: true, ..Default::default() };
        let prompt = p.prepare(&messages, &opts, &[archon_core::Media::Image(img)]).unwrap();
        let pads = prompt.media[0].input.meta.grid.iter().product::<usize>() / 4;
        assert_eq!(prompt.ids.iter().filter(|&&t| t == 500).count(), pads);
        assert!(prompt.text.ends_with("hé?<|im_end|>\n<|im_start|>assistant\n"), "{}", prompt.text);
        let tok = p.chat().tokenizer();
        assert_eq!(tok.decode(&prompt.ids, false).unwrap(), prompt.text);
        assert_eq!(&prompt.ids[..3], &[257, b'u'.into(), b's'.into()]);
    }
}
