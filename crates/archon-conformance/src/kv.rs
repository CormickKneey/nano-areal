//! KV store conformance: [`PagedStore`] against [`DenseStore`] on seeded
//! random schedules — sequences joining, prefill, chunked prefill and decode
//! rows packed together, truncation, removal and aborted steps — over
//! several head layouts, block sizes and shuffled block assignments.
//!
//! Checks per configuration:
//! * `paged == dense`: every attention output of the schedule (on the
//!   reference backend bit-exact, elsewhere within [`tol_for`]).
//! * `batch invariant`: a second paged store with another block assignment
//!   that steps each sequence alone yields bit-identical rows.
//! * `blocks released`: removing every sequence returns every block.
//! * `capacity`: a step that does not fit fails with `Error::Capacity` and
//!   leaves the store unchanged.
//! * `prefix sharing`: a sequence started on another's cached blocks,
//!   truncated into a shared block (copy-on-write) and extended, and the
//!   owner extended afterwards, all match dense stores replaying the same
//!   rows; released cached blocks stay hit-able until the pool needs them.

use archon_core::{AttentionStore, Backend, DType, Error, KvStore, Result, SeqId, Tensor};
use archon_nn::{BlockHash, DenseStore, PagedConfig, PagedStore, PrefixHit};

use crate::backend::{EXACT, tol_for};
use crate::{Report, Rng};

const LAYERS: usize = 2;
const STEPS: usize = 28;
const MAX_LIVE: usize = 5;
const MAX_LEN: usize = 90;

pub fn check_all<B: Backend>() -> Report {
    check_all_seeded::<B>(0x6b76_5f73)
}

pub fn check_all_seeded<B: Backend>(seed: u64) -> Report {
    let mut report = Report::new(format!("kv stores on {}", B::NAME));
    let mut rng = Rng::new(seed);
    for dt in [DType::F32, DType::BF16, DType::F16] {
        for (hkv, rep, d, block_size) in [(2, 1, 16, 4), (2, 2, 32, 16), (1, 4, 64, 5), (1, 8, 128, 16)] {
            let cfg = PagedConfig {
                num_layers: LAYERS,
                num_blocks: MAX_LIVE * MAX_LEN.div_ceil(block_size) + 3,
                block_size,
                kv_heads: hkv,
                head_dim: d,
                dtype: dt,
            };
            let name = format!("{dt} hq{} hkv{hkv} D{d} bs{block_size}", hkv * rep);
            if let Err(e) = check_schedule::<B>(&mut report, &mut rng, &name, cfg, rep) {
                report.fail(format!("{name}: schedule"), f32::INFINITY, tol_for(dt), format!("error: {e}"));
            }
            if let Err(e) = check_prefix::<B>(&mut report, &mut rng, &name, cfg, rep) {
                report.fail(format!("{name}: prefix sharing"), f32::INFINITY, tol_for(dt), format!("error: {e}"));
            }
        }
    }
    report
}

/// One step's per-layer `q, k, v` as host rows (rounded to the store dtype
/// on upload).
struct StepData {
    rows: usize,
    layers: Vec<[Vec<f32>; 3]>,
}

impl StepData {
    fn random(r: &mut Rng, rows: usize, hq: usize, hkv: usize, d: usize) -> Self {
        let layers = (0..LAYERS)
            .map(|_| {
                [r.vec(rows * hq * d, -2.0, 2.0), r.vec(rows * hkv * d, -2.0, 2.0), r.vec(rows * hkv * d, -2.0, 2.0)]
            })
            .collect();
        Self { rows, layers }
    }

    /// Layer `l`'s `q, k, v` for rows `a..b`.
    fn upload<B: Backend>(&self, l: usize, a: usize, b: usize, cfg: &PagedConfig, hq: usize) -> Result<[Tensor<B>; 3]> {
        let (d, hkv, n) = (cfg.head_dim, cfg.kv_heads, b - a);
        let part = |v: &[f32], h: usize| Tensor::<B>::from_f32(&v[a * h * d..b * h * d], &[n, h, d])?.cast(cfg.dtype);
        let [q, k, v] = &self.layers[l];
        Ok([part(q, hq)?, part(k, hkv)?, part(v, hkv)?])
    }
}

/// Run every layer of an open step on `store`; returns the outputs per layer.
fn attend_all<B: Backend>(
    store: &mut dyn AttentionStore<B>,
    data: &StepData,
    a: usize,
    b: usize,
    cfg: &PagedConfig,
    hq: usize,
) -> Result<Vec<Vec<f32>>> {
    let scale = (cfg.head_dim as f32).powf(-0.5);
    (0..LAYERS)
        .map(|l| {
            let [q, k, v] = data.upload::<B>(l, a, b, cfg, hq)?;
            store.attend(l, &q, &k, &v, scale)?.to_vec_f32()
        })
        .collect()
}

fn check_schedule<B: Backend>(
    report: &mut Report,
    r: &mut Rng,
    name: &str,
    cfg: PagedConfig,
    rep: usize,
) -> Result<()> {
    let hq = cfg.kv_heads * rep;
    let row = hq * cfg.head_dim;
    let mut dense = DenseStore::<B>::new(LAYERS);
    let mut batched = PagedStore::<B>::new(cfg)?;
    let mut solo = PagedStore::<B>::new(cfg)?;
    for store in [&mut batched, &mut solo] {
        let mut shuffle = Rng::new(r.next_u64());
        store.allocator_mut().permute_free(|free| shuffle.shuffle(free));
    }
    let mut live: Vec<(SeqId, usize)> = Vec::new();
    let (mut got, mut want) = (Vec::new(), Vec::new());
    let (mut alone, mut together) = (Vec::new(), Vec::new());

    for _ in 0..STEPS {
        if live.len() < MAX_LIVE && (live.is_empty() || r.unit() < 0.35) {
            let id = dense.add_seq();
            if (batched.add_seq(), solo.add_seq()) != (id, id) {
                return Err(Error::invalid("stores disagree on sequence ids"));
            }
            live.push((id, 0));
        }
        let mut batch: Vec<(SeqId, usize)> = Vec::new();
        for &(id, len) in &live {
            let n = match len {
                0 => r.range(1, 24),
                _ if r.unit() < 0.25 => r.range(2, 10),
                _ => 1,
            };
            if r.unit() < 0.75 && len < MAX_LEN {
                batch.push((id, n.min(MAX_LEN - len)));
            }
        }
        if batch.is_empty() {
            continue;
        }
        r.shuffle(&mut batch);
        let rows: usize = batch.iter().map(|b| b.1).sum();
        let data = StepData::random(r, rows, hq, cfg.kv_heads, cfg.head_dim);

        if r.unit() < 0.12 {
            // An aborted step must leave no trace (later steps would disagree).
            let free = batched.allocator().num_free();
            for store in [&mut dense as &mut dyn KvStore<B>, &mut batched] {
                store.begin(&batch)?;
                attend_all::<B>(store, &data, 0, data.rows, &cfg, hq)?;
                store.abort();
            }
            if batched.allocator().num_free() != free {
                report.fail(format!("{name}: abort"), f32::INFINITY, EXACT, "blocks leaked by abort");
            }
            continue;
        }

        dense.begin(&batch)?;
        batched.begin(&batch)?;
        let d_out = attend_all::<B>(&mut dense, &data, 0, rows, &cfg, hq)?;
        let p_out = attend_all::<B>(&mut batched, &data, 0, rows, &cfg, hq)?;
        dense.commit()?;
        batched.commit()?;
        let mut s_out: Vec<Vec<f32>> = (0..LAYERS).map(|_| Vec::with_capacity(rows * row)).collect();
        let mut at = 0;
        for &entry in &batch {
            solo.begin(&[entry])?;
            for (l, o) in attend_all::<B>(&mut solo, &data, at, at + entry.1, &cfg, hq)?.into_iter().enumerate() {
                s_out[l].extend(o);
            }
            solo.commit()?;
            at += entry.1;
        }
        for l in 0..LAYERS {
            want.extend_from_slice(&d_out[l]);
            got.extend_from_slice(&p_out[l]);
            together.extend_from_slice(&p_out[l]);
            alone.extend_from_slice(&s_out[l]);
        }
        for (id, len) in live.iter_mut() {
            *len += batch.iter().find(|b| b.0 == *id).map_or(0, |b| b.1);
        }

        if r.unit() < 0.15 {
            let i = r.range(0, live.len());
            if live[i].1 > 1 {
                let keep = r.range(1, live[i].1);
                for store in [&mut dense as &mut dyn KvStore<B>, &mut batched, &mut solo] {
                    store.truncate(live[i].0, keep)?;
                }
                live[i].1 = keep;
            }
        }
        if r.unit() < 0.12 || live.iter().any(|l| l.1 == MAX_LEN) {
            let i = live.iter().position(|l| l.1 == MAX_LEN).unwrap_or_else(|| r.range(0, live.len()));
            let (id, _) = live.remove(i);
            for store in [&mut dense as &mut dyn KvStore<B>, &mut batched, &mut solo] {
                store.remove_seq(id)?;
            }
        }
    }
    for &(id, len) in &live {
        let lens = (dense.seq_len(id)?, batched.seq_len(id)?, solo.seq_len(id)?);
        if lens != (len, len, len) {
            report.fail(format!("{name}: lengths"), f32::INFINITY, EXACT, format!("{id:?}: {lens:?} vs {len}"));
        }
    }

    report.compare(format!("{name}: paged == dense"), &got, &want, tol_for(cfg.dtype));
    report.compare(format!("{name}: batch invariant"), &together, &alone, EXACT);
    check_capacity(report, name, &mut batched, &live)?;
    for &(id, _) in &live {
        batched.remove_seq(id)?;
        solo.remove_seq(id)?;
    }
    let free = (batched.allocator().num_free(), solo.allocator().num_free());
    let total = cfg.num_blocks;
    if free == (total, total) {
        report.pass(format!("{name}: blocks released"), 0.0, EXACT);
    } else {
        report.fail(format!("{name}: blocks released"), f32::INFINITY, EXACT, format!("{free:?} of {total} free"));
    }
    Ok(())
}

/// A step needing one block more than is free fails with `Capacity` and
/// changes nothing.
fn check_capacity<B: Backend>(
    report: &mut Report,
    name: &str,
    store: &mut PagedStore<B>,
    live: &[(SeqId, usize)],
) -> Result<()> {
    let check = format!("{name}: capacity");
    let bs = store.config().block_size;
    let id = store.add_seq();
    let n = (store.allocator().num_free() + 1) * bs;
    let before: Vec<usize> = live.iter().map(|l| store.seq_len(l.0)).collect::<Result<_>>()?;
    let free = store.allocator().num_free();
    let outcome = store.begin(&[(id, n)]);
    let after: Vec<usize> = live.iter().map(|l| store.seq_len(l.0)).collect::<Result<_>>()?;
    let unchanged = store.allocator().num_free() == free && before == after && store.query_lens().is_empty();
    match outcome {
        Err(Error::Capacity(_)) if unchanged => report.pass(check, 0.0, EXACT),
        Err(Error::Capacity(_)) => report.fail(check, f32::INFINITY, EXACT, "failed step changed the store"),
        Err(e) => report.fail(check, f32::INFINITY, EXACT, format!("error: {e}")),
        Ok(()) => {
            store.abort();
            report.fail(check, f32::INFINITY, EXACT, format!("{n} rows fit in {free} blocks of {bs}"));
        }
    }
    store.remove_seq(id)
}

/// Prefix sharing and copy-on-write against dense replays (see module docs).
fn check_prefix<B: Backend>(report: &mut Report, r: &mut Rng, name: &str, cfg: PagedConfig, rep: usize) -> Result<()> {
    let (hq, hkv, d, bs) = (cfg.kv_heads * rep, cfg.kv_heads, cfg.head_dim, cfg.block_size);
    let la = 3 * bs + 2;
    let [a_rows, b_rows, c_rows, a_next] = [la, 7, 4, 1].map(|n| StepData::random(r, n, hq, hkv, d));
    let hashes: Vec<BlockHash> = (0..3)
        .map(|_| {
            let mut h = [0u8; 32];
            h.iter_mut().for_each(|b| *b = r.next_u64() as u8);
            BlockHash(h)
        })
        .collect();
    let step = |store: &mut dyn KvStore<B>, seq: SeqId, data: &StepData| -> Result<Vec<Vec<f32>>> {
        store.begin(&[(seq, data.rows)])?;
        let out = attend_all::<B>(store, data, 0, data.rows, &cfg, hq)?;
        store.commit()?;
        Ok(out)
    };
    let mut paged = PagedStore::<B>::new(cfg)?;
    let mut shuffle = Rng::new(r.next_u64());
    paged.allocator_mut().permute_free(|free| shuffle.shuffle(free));
    let mut dense = DenseStore::<B>::new(LAYERS);
    let mut bad = Vec::new();

    // A computes 3 full blocks + 2 rows and caches the full blocks.
    let a = paged.add_seq();
    step(&mut paged, a, &a_rows)?;
    if paged.cache_blocks(a, &hashes)? != 3 {
        bad.push("A's 3 full blocks were not cached".to_string());
    }
    // B starts on A's first two blocks and extends them.
    let hit = paged.prefix_hit(&hashes[..2]);
    let (b, len) = paged.add_seq_cached(&hashes[..2])?;
    if (hit, len) != (PrefixHit { blocks: 2, evictable: 0 }, 2 * bs) {
        bad.push(format!("hit {hit:?} len {len}"));
    }
    let (mut got, mut want) = (Vec::new(), Vec::new());
    got.push(step(&mut paged, b, &b_rows)?);
    let db = dense.add_seq();
    let prefix = trim(&a_rows, 2 * bs, hq, hkv, d);
    step(&mut dense, db, &prefix)?;
    want.push(step(&mut dense, db, &b_rows)?);
    // B truncates into the second shared block (copy-on-write) and rewrites it.
    paged.truncate(b, 2 * bs - 3)?;
    dense.truncate(db, 2 * bs - 3)?;
    if paged.blocks(b)?[1] == paged.blocks(a)?[1] || paged.blocks(b)?[0] != paged.blocks(a)?[0] {
        bad.push("truncate into a shared block did not copy it (or copied the untouched one)".to_string());
    }
    got.push(step(&mut paged, b, &c_rows)?);
    want.push(step(&mut dense, db, &c_rows)?);
    // A's own blocks are untouched by B's writes.
    let da = dense.add_seq();
    step(&mut dense, da, &a_rows)?;
    got.push(step(&mut paged, a, &a_next)?);
    want.push(step(&mut dense, da, &a_next)?);
    let flat = |v: Vec<Vec<Vec<f32>>>| v.into_iter().flatten().flatten().collect::<Vec<f32>>();
    report.compare(format!("{name}: prefix sharing"), &flat(got), &flat(want), tol_for(cfg.dtype));

    // Released cached blocks stay hit-able until the pool needs them.
    paged.remove_seq(a)?;
    paged.remove_seq(b)?;
    let total = cfg.num_blocks;
    let parked = paged.prefix_hit(&hashes);
    if parked != (PrefixHit { blocks: 3, evictable: 3 }) || paged.num_available() != total {
        bad.push(format!("after release: hit {parked:?}, {} of {total} available", paged.num_available()));
    }
    let f = paged.add_seq();
    paged.begin(&[(f, total * bs)])?;
    paged.abort();
    paged.remove_seq(f)?;
    let after = (paged.prefix_hit(&hashes).blocks, paged.allocator().num_free());
    if after != (0, total) {
        bad.push(format!("filling the pool left {after:?} (hit blocks, free)"));
    }
    if bad.is_empty() {
        report.pass(format!("{name}: prefix cache"), 0.0, EXACT);
    } else {
        report.fail(format!("{name}: prefix cache"), f32::INFINITY, EXACT, bad.join("; "));
    }
    Ok(())
}

/// The first `n` rows of `data`.
fn trim(data: &StepData, n: usize, hq: usize, hkv: usize, d: usize) -> StepData {
    let layers = data
        .layers
        .iter()
        .map(|[q, k, v]| [q[..n * hq * d].to_vec(), k[..n * hkv * d].to_vec(), v[..n * hkv * d].to_vec()])
        .collect();
    StepData { rows: n, layers }
}
