//! Locating checkpoints and reading their generation defaults.

use std::path::{Path, PathBuf};

use archon_core::{Error, Result};
use serde_json::Value;

/// The local HF hub cache: `HF_HUB_CACHE`, else `HF_HOME/hub`, else
/// `~/.cache/huggingface/hub`.
pub fn hub_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("HF_HUB_CACHE") {
        return Some(dir.into());
    }
    let home = std::env::var_os("HF_HOME").map(PathBuf::from);
    let home = home.or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface")));
    home.map(|h| h.join("hub"))
}

/// The snapshot directory of `repo` (`org/name`) at `revision` (a commit, or
/// a ref such as `main` resolved through `refs/`) in the hub cache.
pub fn hub_snapshot(repo: &str, revision: &str) -> Option<PathBuf> {
    let root = hub_cache_dir()?.join(format!("models--{}", repo.replace('/', "--")));
    let commit = std::fs::read_to_string(root.join("refs").join(revision))
        .map(|c| c.trim().to_string())
        .unwrap_or_else(|_| revision.to_string());
    Some(root.join("snapshots").join(commit)).filter(|d| d.is_dir())
}

/// A checkpoint directory from a CLI argument: an existing directory, else
/// an HF repo id `org/name[@revision]` already in the hub cache (nothing is
/// downloaded).
pub fn resolve(spec: &str) -> Result<PathBuf> {
    let path = Path::new(spec);
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    let (repo, revision) = spec.split_once('@').unwrap_or((spec, "main"));
    if repo.split('/').count() == 2 && !repo.starts_with(['.', '/']) {
        if let Some(dir) = hub_snapshot(repo, revision) {
            return Ok(dir);
        }
        return Err(Error::config(format!(
            "{spec}: not a directory and not in the HF hub cache {:?} (download it first)",
            hub_cache_dir()
        )));
    }
    Err(Error::config(format!("{spec}: no such checkpoint directory")))
}

/// `generation_config.json`: the checkpoint's extra eos ids and default
/// sampling parameters (each `None` when unset).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GenerationConfig {
    pub eos_token_ids: Vec<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

impl GenerationConfig {
    /// Read `dir/generation_config.json`; a missing file is the default.
    pub fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("generation_config.json");
        match std::fs::read_to_string(&path) {
            Ok(text) => Self::parse(&text).map_err(|e| Error::config(format!("{}: {e}", path.display()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e.into()),
        }
    }

    pub fn parse(text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text)?;
        let f = |k: &str| v.get(k).and_then(Value::as_f64).map(|x| x as f32);
        let eos_token_ids = match v.get("eos_token_id") {
            None | Some(Value::Null) => vec![],
            Some(Value::Array(a)) => a.iter().map(as_id).collect::<Result<_>>()?,
            Some(x) => vec![as_id(x)?],
        };
        let top_k = v.get("top_k").and_then(Value::as_u64).map(|k| k as usize);
        Ok(Self {
            eos_token_ids,
            temperature: f("temperature"),
            top_p: f("top_p"),
            top_k,
            min_p: f("min_p"),
            repetition_penalty: f("repetition_penalty"),
        })
    }
}

fn as_id(v: &Value) -> Result<u32> {
    v.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| Error::config(format!("eos_token_id {v}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_config_fields() {
        let g =
            GenerationConfig::parse(r#"{"eos_token_id": [151645, 151643], "top_k": 20, "temperature": 0.7}"#).unwrap();
        assert_eq!(g.eos_token_ids, [151645, 151643]);
        assert_eq!((g.top_k, g.temperature, g.top_p), (Some(20), Some(0.7), None));
        assert_eq!(GenerationConfig::parse(r#"{"eos_token_id": 7}"#).unwrap().eos_token_ids, [7]);
        assert!(GenerationConfig::parse(r#"{"eos_token_id": "x"}"#).is_err());
        let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl");
        assert_eq!(GenerationConfig::read(&tiny).unwrap(), GenerationConfig::default());
        assert_eq!(resolve(tiny.to_str().unwrap()).unwrap(), tiny);
        assert!(resolve("no-such-org/no-such-model").is_err());
    }
}
