//! `archon-models`: model families written once against `archon-core` and the
//! registry that maps an HF checkpoint directory to a `Box<dyn Model<B>>`.
//!
//! Adding a family = a module implementing [`Model`] (config, weight names,
//! host-side positions, towers) + one arm in [`load_source`] + tiny fixtures
//! from `tools/fixtures/gen_fixtures.py` checked by `archon-conformance`.
//! Models address weights by canonical HF names; a family maps other
//! checkpoint dialects (e.g. mlx-community) with a [`archon_core::WeightNaming`].
//! Quantized linears / embeddings are detected per tensor by `archon-nn`.

use std::path::Path;

use archon_core::{Backend, DType, Error, Model, QuantMode, Result, SafetensorsStore, WeightSource};
use serde_json::Value;

pub mod qwen3_vl;

/// HF `model_type`s this build can load.
pub const FAMILIES: &[&str] = &["qwen3_vl"];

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
    let config = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| Error::config(format!("{}: {e}", dir.join("config.json").display())))?;
    let store = SafetensorsStore::open(dir)?;
    load_source(&config, &store, opts)
}

/// Load from an in-memory `config.json` string and any weight source.
pub fn load_source<B: Backend>(
    config: &str,
    weights: &dyn WeightSource,
    opts: &LoadOptions,
) -> Result<Box<dyn Model<B>>> {
    let v: Value = serde_json::from_str(config)?;
    check_quantization(&v)?;
    let model_type = v["model_type"].as_str().ok_or_else(|| Error::config("config.json has no model_type"))?;
    match model_type {
        "qwen3_vl" => Ok(Box::new(qwen3_vl::Qwen3Vl::<B>::load(config, weights, opts)?)),
        other => Err(Error::unsupported(format!("model_type {other} (supported: {FAMILIES:?})"))),
    }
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
