//! Model conformance against HF golden fixtures (see `tools/fixtures/`).
//!
//! For every case: host layout == HF `position_ids`/`rope_deltas`; media
//! encoder outputs (embeds + DeepStack) == HF; full-sequence logits == HF.
//! The same logits must also come out of the serving paths: prefill + one
//! token decode steps, chunked prefill split inside media spans, and packed
//! multi-sequence steps mixing prefill and decode across all cases.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use archon_core::{
    Backend, DType, Error, HostTensor, KvCache, LogitsRows, MediaEmbedding, MediaInput, MediaMeta, Model, Result,
    SafetensorsStore, SeqChunk, SequenceLayout, Tensor, WeightSource,
};
use archon_models::LoadOptions;
use archon_nn::DenseKvCache;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{Report, Tol};

#[derive(Clone, Debug, Deserialize)]
pub struct Manifest {
    pub family: String,
    pub cases: Vec<CaseSpec>,
    #[serde(default)]
    pub sha256: BTreeMap<String, String>,
    /// Real-checkpoint fixtures reference their weights instead of copying
    /// them; the fixture's `config.json` (e.g. text tower truncated) wins.
    #[serde(default)]
    pub checkpoint: Option<CheckpointRef>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CheckpointRef {
    pub repo: Option<String>,
    pub revision: Option<String>,
    pub path: PathBuf,
}

impl CheckpointRef {
    /// The checkpoint directory holding `file`: `path`, else the HF hub cache
    /// snapshot of `repo` at `revision` (`HF_HUB_CACHE`, `HF_HOME/hub`,
    /// `~/.cache/huggingface/hub`).
    pub fn locate(&self, file: &str) -> Option<PathBuf> {
        let hub = std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).or_else(|| {
            let home = std::env::var_os("HF_HOME").map(PathBuf::from);
            home.or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface")))
                .map(|h| h.join("hub"))
        });
        let cached = match (hub, &self.repo, &self.revision) {
            (Some(hub), Some(repo), Some(rev)) => {
                Some(hub.join(format!("models--{}", repo.replace('/', "--"))).join("snapshots").join(rev))
            }
            _ => None,
        };
        [Some(self.path.clone()), cached].into_iter().flatten().find(|d| d.join(file).is_file())
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct CaseSpec {
    pub name: String,
    pub file: String,
    pub prompt_len: usize,
    pub total_len: usize,
    pub media: Vec<MediaMeta>,
}

impl Manifest {
    pub fn read(dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("MANIFEST.json"))?;
        Ok(serde_json::from_str(&text)?)
    }

    /// Every listed file hashes to its recorded sha256.
    pub fn verify(&self, dir: &Path) -> Result<()> {
        for (file, want) in &self.sha256 {
            let got = format!("{:x}", Sha256::digest(std::fs::read(dir.join(file))?));
            if &got != want {
                return Err(Error::invalid(format!("{file}: sha256 {got} != manifest {want}")));
            }
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug)]
pub struct FixtureTol {
    pub media: Tol,
    pub logits: Tol,
}

impl FixtureTol {
    /// f32 compute against HF eager f32 on the tiny random-weight fixtures.
    pub const F32: Self = Self { media: Tol::new(1e-4, 1e-4), logits: Tol::new(1e-4, 1e-4) };

    /// f32 compute against an f32 oracle on a real checkpoint. Real weights
    /// (24-block vision tower, logits |v| ~25) amplify summation-order noise
    /// on media-token rows: the HF oracle itself, regenerated with `sdpa`
    /// instead of `eager` attention, moves media by up to 3.4e-4 and logits by
    /// up to 2.0e-3 (Qwen3-VL-4B, `gen_fixtures.py --attn sdpa`). These bounds
    /// are ~10x that floor; text-only rows stay at ~1e-4 regardless.
    pub const REAL_F32: Self = Self { media: Tol::new(3e-3, 1e-3), logits: Tol::new(2e-2, 1e-3) };

    /// The class for a fixture: real-checkpoint fixtures use [`Self::REAL_F32`].
    pub fn for_manifest(manifest: &Manifest) -> Self {
        if manifest.checkpoint.is_some() { Self::REAL_F32 } else { Self::F32 }
    }
}

/// Load the fixture's checkpoint on `B` in f32 and run [`check_model`].
pub fn check_fixture<B: Backend>(dir: impl AsRef<Path>) -> Result<Report> {
    let dir = dir.as_ref();
    let manifest = Manifest::read(dir)?;
    let opts = LoadOptions { dtype: DType::F32 };
    let model = match &manifest.checkpoint {
        None => archon_models::load::<B>(dir, &opts)?,
        Some(ck) => {
            let config = std::fs::read_to_string(dir.join("config.json"))?;
            let store = SafetensorsStore::open(&ck.path).map_err(|e| {
                let repo = ck.repo.as_deref().unwrap_or("?");
                Error::invalid(format!("fixture checkpoint {repo} at {}: {e}", ck.path.display()))
            })?;
            archon_models::load_source::<B>(&config, &store, &opts)?
        }
    };
    check_model(dir, model.as_ref(), FixtureTol::for_manifest(&manifest))
}

struct Loaded<B: Backend> {
    spec: CaseSpec,
    tokens: Vec<u32>,
    layout: SequenceLayout,
    media: Vec<MediaEmbedding<B>>,
    /// `(total_len, vocab)` row-major.
    logits: Vec<f32>,
}

fn read_f32(store: &SafetensorsStore, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let v = store.view(name)?;
    Ok((v.shape.to_vec(), v.host().to_f32()?))
}

fn read_i32(store: &SafetensorsStore, name: &str) -> Result<Vec<i32>> {
    Ok(read_f32(store, name)?.1.into_iter().map(|v| v as i32).collect())
}

/// Check `model` (already loaded on `B`) against the fixtures in `dir`.
pub fn check_model<B: Backend>(dir: &Path, model: &dyn Model<B>, tol: FixtureTol) -> Result<Report> {
    let manifest = Manifest::read(dir)?;
    manifest.verify(dir)?;
    let mut report = Report::new(format!("{} on {}", manifest.family, B::NAME));
    let vocab = model.spec().vocab_size;
    let exact = Tol::new(0.0, 0.0);

    let mut loaded = Vec::new();
    for spec in &manifest.cases {
        let store = SafetensorsStore::open(dir.join(&spec.file))?;
        let ids = read_i32(&store, "input_ids")?;
        let tokens: Vec<u32> = ids.iter().map(|&t| t as u32).collect();
        let n = spec.total_len;
        let c = &spec.name;

        // Host-side layout.
        let layout = model.layout(&tokens, &spec.media)?;
        let hf_pos = read_i32(&store, "position_ids")?;
        let ours: Vec<f32> = (0..3).flat_map(|a| layout.positions.iter().map(move |p| p[a] as f32)).collect();
        report.compare(format!("{c}: positions"), &ours, &hf_pos.iter().map(|&p| p as f32).collect::<Vec<_>>(), exact);
        let next = (n as i32 + read_i32(&store, "rope_delta")?[0]) as f32;
        report.compare(format!("{c}: next_position"), &[layout.next_position as f32], &[next], exact);
        for (i, m) in spec.media.iter().enumerate() {
            let n_tok = model.media_tokens(m)?;
            let placeholders = layout.spans.iter().filter(|s| s.media == i).map(|s| s.len).sum::<usize>();
            report.compare(format!("{c}: media {i} tokens"), &[placeholders as f32], &[n_tok as f32], exact);
        }

        // Media encoders.
        let inputs = spec
            .media
            .iter()
            .enumerate()
            .map(|(i, meta)| {
                let (shape, data) = read_f32(&store, &format!("media.{i}.pixels"))?;
                Ok(MediaInput { meta: *meta, data: HostTensor::new(shape, data)? })
            })
            .collect::<Result<Vec<_>>>()?;
        let media = model.encode_media(&inputs)?;
        for (i, emb) in media.iter().enumerate() {
            let (_, want) = read_f32(&store, &format!("media.{i}.embeds"))?;
            report.compare(format!("{c}: media {i} embeds"), &emb.embeds.to_vec_f32()?, &want, tol.media);
            let mut k = 0;
            while store.contains(&format!("media.{i}.deepstack.{k}")) {
                let (_, want) = read_f32(&store, &format!("media.{i}.deepstack.{k}"))?;
                match emb.extra.get(k) {
                    Some(got) => {
                        report.compare(format!("{c}: media {i} deepstack {k}"), &got.to_vec_f32()?, &want, tol.media)
                    }
                    None => report.fail(format!("{c}: media {i} deepstack {k}"), f32::INFINITY, tol.media, "missing"),
                }
                k += 1;
            }
            if emb.extra.len() != k {
                report.fail(
                    format!("{c}: media {i} deepstack count"),
                    f32::INFINITY,
                    exact,
                    format!("{} vs {k}", emb.extra.len()),
                );
            }
        }

        let (shape, logits) = read_f32(&store, "logits")?;
        if shape != [n, vocab] || tokens.len() != n {
            return Err(Error::invalid(format!("{c}: logits {shape:?}, {} tokens, total_len {n}", tokens.len())));
        }
        loaded.push(Loaded { spec: spec.clone(), tokens, layout, media, logits });
    }

    let layers = model.spec().num_layers;
    let rows = |l: &Loaded<B>, a: usize, b: usize| l.logits[a * vocab..b * vocab].to_vec();

    for l in &loaded {
        let c = &l.spec.name;
        let media: Vec<&MediaEmbedding<B>> = l.media.iter().collect();
        let step = |cache: &mut DenseKvCache<B>, a: usize, b: usize, logits: LogitsRows| -> Result<Option<Vec<f32>>> {
            let layout = l.layout.slice(a, b)?;
            let c = SeqChunk { tokens: &l.tokens[a..b], layout: &layout, media: &media, logits };
            let out = model.forward(&[c], &mut [cache as &mut dyn KvCache<B>])?;
            out.into_iter().next().flatten().map(|t| t.to_vec_f32()).transpose()
        };
        let (p, n) = (l.spec.prompt_len, l.spec.total_len);

        // Full sequence in one step.
        let mut cache = DenseKvCache::<B>::new(layers);
        let got = step(&mut cache, 0, n, LogitsRows::All)?.unwrap_or_default();
        report.compare(format!("{c}: logits full"), &got, &rows(l, 0, n), tol.logits);

        // Prefill (last row) + one-token decode steps.
        let mut cache = DenseKvCache::<B>::new(layers);
        let got = step(&mut cache, 0, p, LogitsRows::Last)?.unwrap_or_default();
        report.compare(format!("{c}: logits prefill last"), &got, &rows(l, p - 1, p), tol.logits);
        for i in p..n {
            let got = step(&mut cache, i, i + 1, LogitsRows::Last)?.unwrap_or_default();
            report.compare(format!("{c}: logits decode {}", i - p), &got, &rows(l, i, i + 1), tol.logits);
        }

        // Chunked prefill split inside the first media span (or mid-prompt),
        // then the decode tokens as one multi-token chunk.
        let split = l.layout.spans.first().map_or(p / 2, |s| s.start + s.len / 2).clamp(1, p - 1);
        let mut cache = DenseKvCache::<B>::new(layers);
        let mut got = step(&mut cache, 0, split, LogitsRows::All)?.unwrap_or_default();
        got.extend(step(&mut cache, split, p, LogitsRows::None)?.unwrap_or_default());
        got.extend(step(&mut cache, p, n, LogitsRows::All)?.unwrap_or_default());
        let mut want = rows(l, 0, split);
        want.extend(rows(l, p, n));
        report.compare(format!("{c}: logits chunked prefill @{split}"), &got, &want, tol.logits);
        if cache.len() != n {
            report.fail(format!("{c}: cache length"), f32::INFINITY, exact, format!("{} != {n}", cache.len()));
        }
    }

    check_packed(model, &loaded, vocab, tol, &mut report)?;
    Ok(report)
}

/// Continuous batching: case `i` joins at step `i` (prefill) while earlier
/// cases decode, all in one packed forward per step.
fn check_packed<B: Backend>(
    model: &dyn Model<B>,
    loaded: &[Loaded<B>],
    vocab: usize,
    tol: FixtureTol,
    report: &mut Report,
) -> Result<()> {
    let layers = model.spec().num_layers;
    let mut caches: Vec<DenseKvCache<B>> = loaded.iter().map(|_| DenseKvCache::new(layers)).collect();
    let mut pos = vec![0usize; loaded.len()];
    let medias: Vec<Vec<&MediaEmbedding<B>>> = loaded.iter().map(|l| l.media.iter().collect()).collect();
    let mut got: Vec<Vec<f32>> = vec![Vec::new(); loaded.len()];
    let mut want: Vec<Vec<f32>> = vec![Vec::new(); loaded.len()];
    for step in 0.. {
        let mut active = Vec::new();
        for (i, l) in loaded.iter().enumerate() {
            if i <= step && pos[i] < l.spec.total_len {
                let end = if pos[i] == 0 { l.spec.prompt_len } else { pos[i] + 1 };
                active.push((i, pos[i], end));
            }
        }
        if active.is_empty() {
            break;
        }
        let parts = active
            .iter()
            .map(|&(i, a, b)| Ok((loaded[i].tokens[a..b].to_vec(), loaded[i].layout.slice(a, b)?)))
            .collect::<Result<Vec<_>>>()?;
        let chunks: Vec<SeqChunk<'_, B>> = active
            .iter()
            .zip(&parts)
            .map(|(&(i, _, _), (tokens, layout))| SeqChunk {
                tokens,
                layout,
                media: &medias[i],
                logits: LogitsRows::Last,
            })
            .collect();
        let mut cache_refs: Vec<&mut dyn KvCache<B>> = Vec::new();
        let mut rest: &mut [DenseKvCache<B>] = &mut caches;
        let mut taken = 0;
        for &(i, _, _) in &active {
            let (_, tail) = std::mem::take(&mut rest).split_at_mut(i - taken);
            let (head, tail) = tail.split_first_mut().unwrap();
            cache_refs.push(head);
            rest = tail;
            taken = i + 1;
        }
        let out = model.forward(&chunks, &mut cache_refs)?;
        for (&(i, _, b), o) in active.iter().zip(out) {
            let o: Option<Tensor<B>> = o;
            got[i].extend(o.map(|t| t.to_vec_f32()).transpose()?.unwrap_or_default());
            want[i].extend_from_slice(&loaded[i].logits[(b - 1) * vocab..b * vocab]);
            pos[i] = b;
        }
    }
    for (i, l) in loaded.iter().enumerate() {
        report.compare(format!("{}: logits packed batch", l.spec.name), &got[i], &want[i], tol.logits);
    }
    Ok(())
}
