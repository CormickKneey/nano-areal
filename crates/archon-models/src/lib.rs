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

macro_rules! families {
    ($($family:ty),+ $(,)?) => {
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

pub fn family(model_type: &str) -> Option<FamilyInfo> {
    FAMILIES.iter().copied().find(|f| f.model_types.contains(&model_type))
}

fn unknown(model_type: &str) -> Error {
    let supported: Vec<&str> = FAMILIES.iter().flat_map(|f| f.model_types.iter().copied()).collect();
    Error::unsupported(format!("model_type {model_type} (supported: {supported:?})"))
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub dtype: DType,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { dtype: DType::BF16 }
    }
}

pub fn load<B: Backend>(dir: impl AsRef<Path>, opts: &LoadOptions) -> Result<Box<dyn Model<B>>> {
    let dir = dir.as_ref();
    let config = read_config(dir)?;
    let store = SafetensorsStore::open(dir)?;
    load_source(&config, &store, opts)
}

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

pub fn load_source<B: Backend>(
    config: &str,
    weights: &dyn WeightSource,
    opts: &LoadOptions,
) -> Result<Box<dyn Model<B>>> {
    let v: Value = serde_json::from_str(config)?;
    check_quantization(&v)?;
    dispatch_model::<B>(model_type(&v)?, config, weights, opts)
}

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
