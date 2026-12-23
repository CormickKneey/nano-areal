//! Named weight tensors. [`SafetensorsStore`] memory-maps safetensors files
//! (single file, sharded `*.safetensors`, or a directory) with its own small
//! header parser. [`WeightNaming`] adapts one checkpoint dialect (e.g. an
//! mlx-community conversion) to the canonical HF names a model is written against.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde_json::Value;

use crate::host::HostData;
use crate::{DType, Error, Result};

/// A borrowed tensor in a weight source.
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub fn host(&self) -> HostData<'a> {
        HostData::Raw { dtype: self.dtype, bytes: self.data }
    }
}

pub trait WeightSource: Send + Sync {
    fn view(&self, name: &str) -> Result<TensorView<'_>>;
    fn contains(&self, name: &str) -> bool;
    fn names(&self) -> Vec<&str>;
}

/// A checkpoint dialect. Models address weights by their canonical (HF)
/// names and layouts; a dialect says where a converter stored each tensor
/// and how its stored layout differs. Sibling tensors of quantized weights
/// (`scales`, `biases`) follow the same renaming as `weight`.
pub trait WeightNaming: Send + Sync {
    /// Stored name of canonical tensor `name`.
    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str>;

    /// Axis permutation `p` with `canonical = stored.permute(p)`, for tensors
    /// stored in a different layout (e.g. channels-last conv kernels).
    fn layout(&self, _name: &str) -> Option<&[usize]> {
        None
    }
}

/// The canonical dialect: names and layouts as stored.
#[derive(Copy, Clone, Debug, Default)]
pub struct Canonical;

impl WeightNaming for Canonical {
    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        Cow::Borrowed(name)
    }
}

/// Prefix rewrites (first match wins) plus per-tensor layouts.
#[derive(Clone, Debug, Default)]
pub struct PrefixNaming {
    rules: Vec<(String, String)>,
    layouts: HashMap<String, Vec<usize>>,
}

impl PrefixNaming {
    pub fn new() -> Self {
        Self::default()
    }

    /// Canonical names starting with `canonical` are stored under `stored`.
    pub fn rename(mut self, canonical: &str, stored: &str) -> Self {
        self.rules.push((canonical.into(), stored.into()));
        self
    }

    /// Canonical tensor `name` is stored with `canonical = stored.permute(perm)`.
    pub fn permuted(mut self, name: &str, perm: &[usize]) -> Self {
        self.layouts.insert(name.into(), perm.to_vec());
        self
    }
}

impl WeightNaming for PrefixNaming {
    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        self.rules
            .iter()
            .find_map(|(from, to)| name.strip_prefix(from.as_str()).map(|rest| Cow::Owned(format!("{to}{rest}"))))
            .unwrap_or(Cow::Borrowed(name))
    }

    fn layout(&self, name: &str) -> Option<&[usize]> {
        self.layouts.get(name).map(Vec::as_slice)
    }
}

/// An owned in-memory checkpoint: weights built in code (tests, converters).
#[derive(Clone, Debug, Default)]
pub struct MemoryWeights {
    entries: BTreeMap<String, (DType, Vec<usize>, Vec<u8>)>,
}

impl MemoryWeights {
    pub fn new() -> Self {
        Self::default()
    }

    /// Store `data` with `shape` under `name`, replacing any previous tensor.
    pub fn insert(&mut self, name: impl Into<String>, data: HostData<'_>, shape: &[usize]) -> Result<()> {
        let name = name.into();
        if data.len() != shape.iter().product::<usize>() {
            return Err(Error::invalid(format!("{name}: {} elements for shape {shape:?}", data.len())));
        }
        let bytes = match data {
            HostData::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::U32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::Raw { bytes, .. } => bytes.to_vec(),
        };
        self.entries.insert(name, (data.dtype(), shape.to_vec(), bytes));
        Ok(())
    }
}

impl WeightSource for MemoryWeights {
    fn view(&self, name: &str) -> Result<TensorView<'_>> {
        let (dtype, shape, data) =
            self.entries.get(name).ok_or_else(|| Error::weights(format!("missing tensor {name}")))?;
        Ok(TensorView { dtype: *dtype, shape, data })
    }
    fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }
    fn names(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }
}

#[derive(Debug)]
struct Entry {
    file: usize,
    dtype: DType,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

#[derive(Debug, Default)]
pub struct SafetensorsStore {
    files: Vec<Mmap>,
    entries: BTreeMap<String, Entry>,
    metadata: BTreeMap<String, String>,
}

impl SafetensorsStore {
    /// Open a checkpoint: a single file, or a directory resolved like HF —
    /// the shards listed in `model.safetensors.index.json`, else
    /// `model.safetensors`, else every `*.safetensors` file (sorted).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_file() {
            return Self::open_files(&[path.to_path_buf()]);
        }
        let index = path.join("model.safetensors.index.json");
        if index.is_file() {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&index)?)?;
            let map = v["weight_map"]
                .as_object()
                .ok_or_else(|| Error::weights(format!("{}: no weight_map", index.display())))?;
            let mut shards: Vec<&str> = map.values().filter_map(Value::as_str).collect();
            shards.sort_unstable();
            shards.dedup();
            let shards: Vec<PathBuf> = shards.iter().map(|s| path.join(s)).collect();
            // A stale index (e.g. shards re-consolidated into one file) falls
            // through to the files present; missing tensors still fail at load.
            if shards.iter().all(|p| p.is_file()) {
                return Self::open_files(&shards);
            }
        }
        if path.join("model.safetensors").is_file() {
            return Self::open_files(&[path.join("model.safetensors")]);
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(Error::weights(format!("no .safetensors in {}", path.display())));
        }
        Self::open_files(&files)
    }

    pub fn open_files(paths: &[PathBuf]) -> Result<Self> {
        let mut store = Self::default();
        for p in paths {
            let f = File::open(p)?;
            // SAFETY: weight files are treated as immutable while mapped.
            let map = unsafe { Mmap::map(&f)? };
            store.add(map, p)?;
        }
        Ok(store)
    }

    fn add(&mut self, map: Mmap, path: &Path) -> Result<()> {
        let bad = |m: String| Error::weights(format!("{}: {m}", path.display()));
        if map.len() < 8 {
            return Err(bad("file too small".into()));
        }
        let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
        let header_end =
            8usize.checked_add(n).filter(|&e| e <= map.len()).ok_or_else(|| bad("bad header length".into()))?;
        let header: BTreeMap<String, Value> = serde_json::from_slice(&map[8..header_end])?;
        let data_len = map.len() - header_end;
        let file = self.files.len();
        for (name, v) in header {
            if name == "__metadata__" {
                if let Value::Object(m) = v {
                    for (k, v) in m {
                        if let Value::String(s) = v {
                            self.metadata.insert(k, s);
                        }
                    }
                }
                continue;
            }
            let dtype = DType::from_safetensors(v["dtype"].as_str().ok_or_else(|| bad(format!("{name}: dtype")))?)?;
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .ok_or_else(|| bad(format!("{name}: shape")))?
                .iter()
                .map(|d| d.as_u64().map(|d| d as usize))
                .collect::<Option<_>>()
                .ok_or_else(|| bad(format!("{name}: shape")))?;
            let off = v["data_offsets"].as_array().ok_or_else(|| bad(format!("{name}: offsets")))?;
            let (s, e) = match (off.first().and_then(Value::as_u64), off.get(1).and_then(Value::as_u64)) {
                (Some(s), Some(e)) => (s as usize, e as usize),
                _ => return Err(bad(format!("{name}: offsets"))),
            };
            let want = shape.iter().product::<usize>() * dtype.size();
            if s > e || e > data_len || e - s != want {
                return Err(bad(format!("{name}: offsets {s}..{e} invalid for {want} bytes")));
            }
            if self.entries.contains_key(&name) {
                return Err(bad(format!("duplicate tensor {name}")));
            }
            self.entries.insert(name, Entry { file, dtype, shape, start: header_end + s, end: header_end + e });
        }
        self.files.push(map);
        Ok(())
    }

    /// Merged `__metadata__` of all files.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }
}

impl WeightSource for SafetensorsStore {
    fn view(&self, name: &str) -> Result<TensorView<'_>> {
        let e = self.entries.get(name).ok_or_else(|| Error::weights(format!("missing tensor {name}")))?;
        Ok(TensorView { dtype: e.dtype, shape: &e.shape, data: &self.files[e.file][e.start..e.end] })
    }
    fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }
    fn names(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_naming_first_rule_wins_and_unmatched_pass_through() {
        let n = PrefixNaming::new()
            .rename("model.visual.", "vision_tower.")
            .rename("model.", "other.")
            .permuted("model.visual.patch.weight", &[0, 2, 1]);
        assert_eq!(n.stored("model.visual.blocks.0.weight"), "vision_tower.blocks.0.weight");
        assert_eq!(n.stored("model.norm.weight"), "other.norm.weight");
        assert_eq!(n.stored("lm_head.weight"), "lm_head.weight");
        assert_eq!(n.layout("model.visual.patch.weight"), Some(&[0, 2, 1][..]));
        assert_eq!(n.layout("vision_tower.patch.weight"), None);
    }

    /// Minimal safetensors file with one f32 tensor `name` of shape `[n]`.
    fn write_safetensors(path: &Path, name: &str, n: usize) {
        let header = format!(r#"{{"{name}":{{"dtype":"F32","shape":[{n}],"data_offsets":[0,{}]}}}}"#, 4 * n);
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + 4 * n, 0);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn stale_shard_index_falls_back_to_consolidated_file() {
        // mlx-community snapshots ship one model.safetensors next to an index
        // still listing the pre-consolidation shards.
        let dir = std::env::temp_dir().join(format!("archon-stale-index-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write_safetensors(&dir.join("model.safetensors"), "w", 3);
        let index = r#"{"weight_map":{"w":"model-00001-of-00002.safetensors","v":"model-00002-of-00002.safetensors"}}"#;
        std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        let store = SafetensorsStore::open(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        let store = store.unwrap();
        assert_eq!(store.names(), ["w"]);
        assert_eq!(store.view("w").unwrap().shape, [3]);
    }
}
