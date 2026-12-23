//! Persistence: `trajectories.jsonl` (one [`Record`] per line, in
//! consumption order) and `media/<sha256>.safetensors` (each media item once).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use archon_core::{Error, HostTensor, MediaInput, MediaMeta, Result};
use archon_engine::{MediaHash, MediaItem};
use safetensors::{Dtype, tensor::TensorView};

use crate::trajectory::{Record, Trajectory, hex};

/// Content-addressed pre-processed media.
#[derive(Clone, Debug)]
pub struct MediaDir {
    dir: PathBuf,
}

impl MediaDir {
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    fn path(&self, hash: &MediaHash) -> PathBuf {
        self.dir.join(format!("{}.safetensors", hex(hash)))
    }

    /// Store `item` unless present.
    pub fn put(&self, item: &MediaItem) -> Result<()> {
        let path = self.path(&item.hash);
        if path.exists() {
            return Ok(());
        }
        let data = &item.input.data;
        let bytes: Vec<u8> = data.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view =
            TensorView::new(Dtype::F32, data.shape.clone(), &bytes).map_err(|e| Error::invalid(e.to_string()))?;
        let meta = HashMap::from([("meta".to_string(), serde_json::to_string(&item.input.meta)?)]);
        let out = safetensors::serialize([("data", view)], Some(meta)).map_err(|e| Error::invalid(e.to_string()))?;
        // Write then rename: a crash never leaves a truncated file.
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, out)?;
        std::fs::rename(tmp, path)?;
        Ok(())
    }

    /// Load `hash`, checking the content against it.
    pub fn get(&self, hash: MediaHash) -> Result<MediaItem> {
        let path = self.path(&hash);
        let bytes = std::fs::read(&path)?;
        let bad = |e: String| Error::invalid(format!("{}: {e}", path.display()));
        let (_, header) = safetensors::SafeTensors::read_metadata(&bytes).map_err(|e| bad(e.to_string()))?;
        let meta: MediaMeta = header
            .metadata()
            .as_ref()
            .and_then(|m| m.get("meta"))
            .ok_or_else(|| bad("no media meta".into()))
            .and_then(|m| serde_json::from_str(m).map_err(|e| bad(e.to_string())))?;
        let st = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| bad(e.to_string()))?;
        let t = st.tensor("data").map_err(|e| bad(e.to_string()))?;
        let data = t.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let item = MediaItem::new(MediaInput { meta, data: HostTensor::new(t.shape().to_vec(), data)? });
        if item.hash != hash {
            return Err(bad("content does not match its hash".into()));
        }
        Ok(item)
    }
}

/// Append-only trajectory log of a run directory.
pub struct TrajectoryLog {
    file: BufWriter<File>,
    media: MediaDir,
    written: HashSet<MediaHash>,
}

impl TrajectoryLog {
    /// Append to `dir/trajectories.jsonl` (media under `dir/media`).
    pub fn open(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let file = File::options().create(true).append(true).open(dir.join("trajectories.jsonl"))?;
        Ok(Self { file: BufWriter::new(file), media: MediaDir::new(dir.join("media"))?, written: HashSet::new() })
    }

    /// Append `t` (consumed at `step`); `with_media` also stores its media
    /// (otherwise only their hashes are logged and replay needs them elsewhere).
    pub fn append(&mut self, t: &Trajectory, step: Option<u64>, with_media: bool) -> Result<()> {
        for m in t.media.iter().filter(|_| with_media) {
            if self.written.insert(m.hash) {
                self.media.put(m)?;
            }
        }
        serde_json::to_writer(&mut self.file, &t.record(step))?;
        self.file.write_all(b"\n")?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        Ok(self.file.flush()?)
    }
}

/// Replay a run directory's trajectories (media shared by content).
pub fn load_trajectories(dir: &Path) -> Result<Vec<(Option<u64>, Trajectory)>> {
    let media = MediaDir::new(dir.join("media"))?;
    let mut cache: HashMap<MediaHash, Arc<MediaInput>> = HashMap::new();
    let file = BufReader::new(File::open(dir.join("trajectories.jsonl"))?);
    let mut out = Vec::new();
    for line in file.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let r: Record = serde_json::from_str(&line)?;
        let step = r.step;
        let t = Trajectory::from_record(r, |h| {
            if let Some(input) = cache.get(&h) {
                return Ok(MediaItem::with_hash(input.clone(), h));
            }
            let item = media.get(h)?;
            cache.insert(h, item.input.clone());
            Ok(item)
        })?;
        out.push((step, t));
    }
    Ok(out)
}
