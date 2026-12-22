//! Named weight tensors. [`SafetensorsStore`] memory-maps safetensors files
//! (single file, sharded `*.safetensors`, or a directory) with its own small
//! header parser.

use std::collections::BTreeMap;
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
            return Self::open_files(&shards.iter().map(|s| path.join(s)).collect::<Vec<_>>());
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
