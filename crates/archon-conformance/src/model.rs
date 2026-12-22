//! Model conformance against HF golden fixtures (see `tools/fixtures/`).
//!
//! For every case: host layout == HF `position_ids`/`rope_deltas`; media
//! encoder outputs (embeds + DeepStack) == HF; full-sequence logits == HF.
//! The same logits must also come out of the serving paths: prefill + one
//! token decode steps, chunked prefill split inside media spans, and packed
//! multi-sequence steps mixing prefill and decode across all cases.
//!
//! Real-checkpoint fixtures also carry *request* cases: processor-fixture
//! chats with real media (`<case>: request` proves the inputs are exactly
//! HF's processor output, which the processor suite proves archon
//! reproduces), continued by the oracle's greedy decode (`<case>: greedy`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use archon_core::{
    Backend, DType, Error, HostTensor, KvStore, LogitsRows, MediaEmbedding, MediaInput, MediaMeta, Model, Result,
    SafetensorsStore, SeqChunk, SeqId, SequenceLayout, Tensor, WeightSource, forward_step,
};
use archon_models::LoadOptions;
use archon_nn::{DenseStore, PagedConfig, PagedStore};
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
    /// The processor-fixture chat whose HF output this case's prompt is.
    #[serde(default)]
    pub request: Option<RequestRef>,
    #[serde(default)]
    pub decode: DecodeKind,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RequestRef {
    /// Processor fixture, relative to `fixtures/`.
    pub fixture: String,
    pub chat: String,
}

/// How a case's decode tokens were chosen.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DecodeKind {
    /// Random ordinary-text ids (teacher forcing only).
    #[default]
    Random,
    /// The oracle's argmax continuation: archon's argmax must agree.
    Greedy,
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
    let (manifest, model) = load_fixture::<B>(dir)?;
    check_model(dir, model.as_ref(), FixtureTol::for_manifest(&manifest))
}

/// The fixture's manifest and its checkpoint loaded on `B` in f32.
pub fn load_fixture<B: Backend>(dir: &Path) -> Result<(Manifest, Box<dyn Model<B>>)> {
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
    Ok((manifest, model))
}

struct Loaded<B: Backend> {
    spec: CaseSpec,
    tokens: Vec<u32>,
    layout: SequenceLayout,
    media: Vec<MediaEmbedding<B>>,
    /// `(total_len, vocab)` row-major.
    logits: Vec<f32>,
}

pub(crate) fn read_f32(store: &SafetensorsStore, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let v = store.view(name)?;
    Ok((v.shape.to_vec(), v.host().to_f32()?))
}

pub(crate) fn read_i32(store: &SafetensorsStore, name: &str) -> Result<Vec<i32>> {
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
        if let Some(req) = &spec.request {
            check_request(&mut report, c, req, &tokens[..spec.prompt_len.min(tokens.len())], &store, &spec.media)?;
        }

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
        let media = model.encode_media(&inputs.iter().collect::<Vec<_>>())?;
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
        let step = |store: &mut DenseStore<B>, a: usize, b: usize, logits: LogitsRows| -> Result<Option<Vec<f32>>> {
            let layout = l.layout.slice(a, b)?;
            let c = SeqChunk { tokens: &l.tokens[a..b], layout: &layout, media: &media, logits };
            let out = forward_step(model, store, &[SeqId(0)], &[c])?;
            out.into_iter().next().flatten().map(|t| t.to_vec_f32()).transpose()
        };
        let fresh = || {
            let mut store = DenseStore::<B>::new(layers);
            store.add_seq();
            store
        };
        let (p, n) = (l.spec.prompt_len, l.spec.total_len);

        // Full sequence in one step.
        let mut cache = fresh();
        let got = step(&mut cache, 0, n, LogitsRows::All)?.unwrap_or_default();
        report.compare(format!("{c}: logits full"), &got, &rows(l, 0, n), tol.logits);
        if l.spec.decode == DecodeKind::Greedy {
            check_greedy(&mut report, l, &got, vocab, tol.logits);
        }

        // Prefill (last row) + one-token decode steps.
        let mut cache = fresh();
        let got = step(&mut cache, 0, p, LogitsRows::Last)?.unwrap_or_default();
        report.compare(format!("{c}: logits prefill last"), &got, &rows(l, p - 1, p), tol.logits);
        for i in p..n {
            let got = step(&mut cache, i, i + 1, LogitsRows::Last)?.unwrap_or_default();
            report.compare(format!("{c}: logits decode {}", i - p), &got, &rows(l, i, i + 1), tol.logits);
        }

        // Chunked prefill split inside the first media span (or mid-prompt),
        // then the decode tokens as one multi-token chunk.
        let split = l.layout.spans.first().map_or(p / 2, |s| s.start + s.len / 2).clamp(1, p - 1);
        let mut cache = fresh();
        let mut got = step(&mut cache, 0, split, LogitsRows::All)?.unwrap_or_default();
        got.extend(step(&mut cache, split, p, LogitsRows::None)?.unwrap_or_default());
        got.extend(step(&mut cache, p, n, LogitsRows::All)?.unwrap_or_default());
        let mut want = rows(l, 0, split);
        want.extend(rows(l, p, n));
        report.compare(format!("{c}: logits chunked prefill @{split}"), &got, &want, tol.logits);
        let len = cache.seq_len(SeqId(0))?;
        if len != n {
            report.fail(format!("{c}: cache length"), f32::INFINITY, exact, format!("{len} != {n}"));
        }
    }

    check_packed(model, &loaded, vocab, tol, &mut report, &mut DenseStore::new(layers), "packed batch")?;
    // Paged: an odd block size so chunks straddle blocks, and a shuffled
    // free list so block tables are scattered over the pool.
    let block_size = 5;
    let blocks = loaded.iter().map(|l| l.spec.total_len.div_ceil(block_size)).sum::<usize>() + 3;
    let mut paged = PagedStore::<B>::new(PagedConfig::for_model(model.spec(), block_size, blocks))?;
    paged.allocator_mut().permute_free(|free| crate::rng::Rng::new(0x9a6e).shuffle(free));
    check_packed(model, &loaded, vocab, tol, &mut report, &mut paged, "paged batch")?;
    let free = paged.allocator().num_free();
    if free == blocks {
        report.pass("paged blocks released", 0.0, exact);
    } else {
        report.fail("paged blocks released", f32::INFINITY, exact, format!("{free} of {blocks} free"));
    }
    Ok(report)
}

/// The case's prompt ids and media pixels are exactly the processor fixture's
/// HF output for `req.chat` (ids, grids, pixel-value sha256).
fn check_request(
    report: &mut Report,
    c: &str,
    req: &RequestRef,
    prompt: &[u32],
    store: &SafetensorsStore,
    media: &[MediaMeta],
) -> Result<()> {
    let exact = Tol::new(0.0, 0.0);
    match request_mismatch(req, prompt, store, media)? {
        None => report.pass(format!("{c}: request"), 0.0, exact),
        Some(why) => report.fail(format!("{c}: request"), f32::INFINITY, exact, why),
    }
    Ok(())
}

fn request_mismatch(
    req: &RequestRef,
    prompt: &[u32],
    store: &SafetensorsStore,
    media: &[MediaMeta],
) -> Result<Option<String>> {
    let want = match crate::processor::request_inputs(&crate::fixture_dir(&req.fixture), &req.chat) {
        Ok(want) => want,
        Err(e) => return Ok(Some(format!("{}/{}: {e}", req.fixture, req.chat))),
    };
    if prompt != want.ids {
        let (n, m) = (prompt.len(), want.ids.len());
        return Ok(Some(format!("prompt ids differ from {}/{} ({n} vs {m})", req.fixture, req.chat)));
    }
    if media.len() != want.media.len() {
        return Ok(Some(format!("{} media vs {}", media.len(), want.media.len())));
    }
    for (i, (meta, (grid, sha))) in media.iter().zip(&want.media).enumerate() {
        if meta.grid != *grid {
            return Ok(Some(format!("media {i} grid {:?} vs {grid:?}", meta.grid)));
        }
        let (_, pixels) = read_f32(store, &format!("media.{i}.pixels"))?;
        if crate::processor::f32_sha256(&pixels) != *sha {
            return Ok(Some(format!("media {i} pixel values differ (sha256)")));
        }
    }
    Ok(None)
}

/// archon's argmax reproduces the oracle's greedy decode tokens.
fn check_greedy<B: Backend>(report: &mut Report, l: &Loaded<B>, got: &[f32], vocab: usize, tol: Tol) {
    let name = format!("{}: greedy", l.spec.name);
    let exact = Tol::new(0.0, 0.0);
    match greedy_mismatches(&l.tokens, l.spec.prompt_len, &l.logits, got, vocab, tol) {
        Err(why) => report.fail(name, f32::INFINITY, exact, why),
        Ok(g) if g.differ.is_empty() => report.pass(name, 0.0, exact),
        Ok(g) => report.fail(
            name,
            f32::INFINITY,
            exact,
            format!("decode steps {:?} pick another token ({} ties)", g.differ, g.ties),
        ),
    }
}

#[derive(Debug, PartialEq)]
struct Greedy {
    /// Steps where the oracle's own margin is within the tolerance (unchecked).
    ties: usize,
    /// Decided steps (index from the prompt end) where `got` argmax differs.
    differ: Vec<usize>,
}

/// Compare decode steps `prompt_len..tokens.len()` (row `k - 1` predicts
/// token `k`). A step is a tie when the oracle's margin between its token and
/// the runner-up is within twice the tolerance; `Err` when the oracle's logits
/// clearly pick another token (an inconsistent fixture).
fn greedy_mismatches(
    tokens: &[u32],
    prompt_len: usize,
    want: &[f32],
    got: &[f32],
    vocab: usize,
    tol: Tol,
) -> std::result::Result<Greedy, String> {
    let argmax = |row: &[f32]| row.iter().enumerate().fold(0, |b, (j, &v)| if v > row[b] { j } else { b });
    let mut g = Greedy { ties: 0, differ: vec![] };
    for k in prompt_len.max(1)..tokens.len() {
        let target = tokens[k] as usize;
        let (want, got) =
            (&want[(k - 1) * vocab..k * vocab], got.get((k - 1) * vocab..k * vocab).ok_or("missing logits rows")?);
        let runner =
            want.iter().enumerate().filter(|&(j, _)| j != target).fold(f32::NEG_INFINITY, |m, (_, &v)| m.max(v));
        let margin = want[target] - runner;
        let bound = 2.0 * (tol.atol + tol.rtol * want[target].abs().max(runner.abs()));
        if margin < -bound {
            return Err(format!("fixture: oracle logits do not pick decode token {k}"));
        }
        if margin <= bound {
            g.ties += 1;
        } else if argmax(got) != target {
            g.differ.push(k - prompt_len);
        }
    }
    Ok(g)
}

/// Continuous batching: case `i` joins at step `i` (prefill) while earlier
/// cases decode, all in one packed forward per step over `store`, which
/// holds every case's sequence and frees them at the end.
fn check_packed<B: Backend>(
    model: &dyn Model<B>,
    loaded: &[Loaded<B>],
    vocab: usize,
    tol: FixtureTol,
    report: &mut Report,
    store: &mut dyn KvStore<B>,
    label: &str,
) -> Result<()> {
    let seqs: Vec<SeqId> = loaded.iter().map(|_| store.add_seq()).collect();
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
        let ids: Vec<SeqId> = active.iter().map(|&(i, _, _)| seqs[i]).collect();
        let out = forward_step(model, store, &ids, &chunks)?;
        for (&(i, _, b), o) in active.iter().zip(out) {
            let o: Option<Tensor<B>> = o;
            got[i].extend(o.map(|t| t.to_vec_f32()).transpose()?.unwrap_or_default());
            want[i].extend_from_slice(&loaded[i].logits[(b - 1) * vocab..b * vocab]);
            pos[i] = b;
        }
    }
    for (i, l) in loaded.iter().enumerate() {
        report.compare(format!("{}: logits {label}", l.spec.name), &got[i], &want[i], tol.logits);
    }
    seqs.into_iter().try_for_each(|s| store.remove_seq(s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_checks_decided_steps_and_skips_ties() {
        let tol = Tol::new(0.1, 0.0);
        // Prompt [0, 0]; decode tokens 1 (decided), 2 (oracle tie with 0), 0.
        let tokens = [0, 0, 1, 2, 0];
        let want = [
            0.0, 0.0, 0.0, /* -> 1 */ 0.0, 5.0, 0.0, /* -> 2 */ 1.0, 0.0, 1.1, /* -> 0 */ 3.0, 0.0, 0.0,
        ];
        let rows = |r: [[f32; 3]; 3]| [[0.0; 3]].iter().chain(&r).flatten().copied().collect::<Vec<_>>();
        let same = rows([[0.0, 5.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]);
        assert_eq!(greedy_mismatches(&tokens, 2, &want, &same, 3, tol), Ok(Greedy { ties: 1, differ: vec![] }));
        let off = rows([[0.0, 5.0, 0.0], [1.0, 0.0, 0.0], [0.0, 3.0, 0.0]]);
        assert_eq!(greedy_mismatches(&tokens, 2, &want, &off, 3, tol), Ok(Greedy { ties: 1, differ: vec![2] }));
        let bad_fixture = [&want[..9], &[0.0, 3.0, 0.0]].concat();
        assert!(greedy_mismatches(&tokens, 2, &bad_fixture, &same, 3, tol).is_err());
    }
}
