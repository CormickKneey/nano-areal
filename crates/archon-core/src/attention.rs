//! Attention over cached context: the boundary between model code and KV
//! memory.
//!
//! Model code computes a layer's q/k/v for a packed step and calls
//! [`AttentionStore::attend`]; where keys and values live (dense
//! per-sequence tensors, a paged block pool, a packed training batch) is the
//! store's business. [`KvStore`] is the engine-facing side: sequences that
//! persist across steps, and the step protocol `begin → forward → commit |
//! abort`. [`PagedMeta`] describes one step over a paged pool to
//! [`Backend::paged_attention`].

use std::collections::HashSet;

use crate::backend::AttnMask;
use crate::{Backend, DType, Error, HostData, Result, Tensor};

/// One packed step's attention.
///
/// Rows of `q/k/v` are the step's tokens packed in sequence order, sequence
/// `s` contributing `query_lens()[s]` rows (the model's chunk `s`).
pub trait AttentionStore<B: Backend> {
    /// Rows each sequence contributes to the current step, in step order
    /// (empty outside a step).
    fn query_lens(&self) -> &[usize];

    /// requires: `q (T, Hq, D)` and `k, v (T, Hkv, D)` with
    /// `T = sum(query_lens)`, rope applied, `Hq % Hkv == 0`; each layer
    /// attended at most once per step.
    ///
    /// ensures: `k, v` become the keys/values of the rows' positions (after
    /// each sequence's cached tokens) and the result `(T, Hq, D)` is causal
    /// attention: row `i` of sequence `s` attends `s`'s cached tokens and
    /// `s`'s rows `<= i` of this step (bottom-right aligned), softmax in f32.
    /// Serving stores are batch-invariant: a sequence's rows are
    /// bit-identical whichever other sequences share the step.
    fn attend(&mut self, layer: usize, q: &Tensor<B>, k: &Tensor<B>, v: &Tensor<B>, scale: f32) -> Result<Tensor<B>>;
}

/// Sequence handle of a [`KvStore`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SeqId(pub u32);

/// KV memory for many sequences across steps (what the engine owns).
///
/// Step protocol: [`begin`](Self::begin) the batch, run
/// [`Model::forward`](crate::Model::forward) with the store as its
/// [`AttentionStore`] (one `attend` per layer), then
/// [`commit`](Self::commit) on success or [`abort`](Self::abort) on failure.
/// A committed step appends each sequence's rows; an aborted step leaves
/// every sequence's committed tokens as before `begin`.
pub trait KvStore<B: Backend>: AttentionStore<B> {
    fn num_layers(&self) -> usize;
    /// A new empty sequence.
    fn add_seq(&mut self) -> SeqId;
    /// Free a sequence's memory. requires: no open step.
    fn remove_seq(&mut self, seq: SeqId) -> Result<()>;
    /// Committed tokens of `seq`.
    fn seq_len(&self, seq: SeqId) -> Result<usize>;
    /// Keep the first `len` committed tokens (rollback / prefix reuse).
    /// requires: no open step.
    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()>;
    /// Open a step appending `n >= 1` rows to each listed (distinct)
    /// sequence. Fails with [`Error::Capacity`] when memory is short, leaving
    /// the store unchanged.
    fn begin(&mut self, batch: &[(SeqId, usize)]) -> Result<()>;
    /// Commit the open step. requires: every layer attended.
    fn commit(&mut self) -> Result<()>;
    /// Discard the open step (no-op without one).
    fn abort(&mut self);
}

/// Shared argument checks for [`AttentionStore::attend`] implementations:
/// returns `(T, Hq, Hkv, D)`.
pub fn check_attend<B: Backend>(
    q: &Tensor<B>,
    k: &Tensor<B>,
    v: &Tensor<B>,
    query_lens: &[usize],
) -> Result<(usize, usize, usize, usize)> {
    let (qs, ks) = (q.shape(), k.shape());
    let (&[t, hq, d], &[tk, hkv, dk]) = (&qs[..], &ks[..]) else {
        return Err(Error::shape(format!("attend q {qs:?} k {ks:?} must be (T, H, D)")));
    };
    let rows: usize = query_lens.iter().sum();
    if v.shape() != ks || tk != t || dk != d || t != rows || hkv == 0 || hq % hkv != 0 {
        return Err(Error::shape(format!("attend q {qs:?} k {ks:?} v {:?} for {rows} step rows", v.shape())));
    }
    Ok((t, hq, hkv, d))
}

/// One sequence of a paged step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PagedSeq {
    /// Rows this sequence contributes to the step (`>= 1`).
    pub q_len: usize,
    /// Keys after the step: cached tokens + `q_len`.
    pub kv_len: usize,
    /// Block table: logical block `b` holds positions `b*bs .. (b+1)*bs` in
    /// physical block `blocks[b]`, i.e. pool rows `blocks[b]*bs ..`.
    pub blocks: Vec<u32>,
}

/// Metadata of one packed step over a paged KV pool `(num_blocks *
/// block_size, Hkv, D)`, built once per step and shared by every layer.
/// Host fields drive control flow; device copies feed kernels.
pub struct PagedMeta<B: Backend> {
    block_size: usize,
    num_blocks: usize,
    seqs: Vec<PagedSeq>,
    cu_q: Vec<usize>,
    cu_kv: Vec<usize>,
    max_blocks: usize,
    block_tables: B::Tensor,
    kv_rows: B::Tensor,
    write_rows: B::Tensor,
}

impl<B: Backend> PagedMeta<B> {
    /// requires (checked): `block_size >= 1`; every sequence has
    /// `1 <= q_len <= kv_len <= blocks.len() * block_size` and block ids
    /// `< num_blocks`; the step's write rows are distinct.
    pub fn new(block_size: usize, num_blocks: usize, seqs: Vec<PagedSeq>) -> Result<Self> {
        let slots = block_size.checked_mul(num_blocks).filter(|&s| block_size > 0 && s <= i32::MAX as usize);
        let Some(slots) = slots else {
            return Err(Error::invalid(format!("paged pool of {num_blocks} blocks x {block_size}")));
        };
        if seqs.is_empty() {
            return Err(Error::invalid("paged step without sequences"));
        }
        let (mut cu_q, mut cu_kv) = (vec![0], vec![0]);
        let (mut kv_rows, mut write_rows) = (Vec::new(), Vec::new());
        let max_blocks = seqs.iter().map(|s| s.blocks.len()).max().unwrap_or(0).max(1);
        let mut tables = vec![0i32; seqs.len() * max_blocks];
        for (i, s) in seqs.iter().enumerate() {
            if s.q_len == 0 || s.q_len > s.kv_len || s.kv_len > s.blocks.len() * block_size {
                return Err(Error::invalid(format!(
                    "paged seq {i}: q_len {} kv_len {} with {} blocks of {block_size}",
                    s.q_len,
                    s.kv_len,
                    s.blocks.len()
                )));
            }
            if let Some(b) = s.blocks.iter().find(|&&b| b as usize >= num_blocks) {
                return Err(Error::invalid(format!("paged seq {i}: block {b} >= {num_blocks}")));
            }
            for (j, &b) in s.blocks.iter().enumerate() {
                tables[i * max_blocks + j] = b as i32;
            }
            let slot = |p: usize| (s.blocks[p / block_size] as usize * block_size + p % block_size) as i32;
            kv_rows.extend((0..s.kv_len).map(slot));
            write_rows.extend((s.kv_len - s.q_len..s.kv_len).map(slot));
            cu_q.push(cu_q[i] + s.q_len);
            cu_kv.push(cu_kv[i] + s.kv_len);
        }
        let mut seen = HashSet::with_capacity(write_rows.len());
        if let Some(r) = write_rows.iter().find(|&&r| !seen.insert(r)) {
            return Err(Error::invalid(format!("paged step writes pool row {r} twice")));
        }
        debug_assert!(kv_rows.iter().all(|&r| (r as usize) < slots));
        let up = |v: &[i32], shape: &[usize]| B::from_host(HostData::I32(v), shape);
        Ok(Self {
            block_tables: up(&tables, &[seqs.len(), max_blocks])?,
            kv_rows: up(&kv_rows, &[kv_rows.len()])?,
            write_rows: up(&write_rows, &[write_rows.len()])?,
            block_size,
            num_blocks,
            seqs,
            cu_q,
            cu_kv,
            max_blocks,
        })
    }

    /// The same step with its device tensors converted to backend `C`
    /// (wrapper backends forward paged attention to the backend they wrap).
    pub fn map<C: Backend>(&self, f: impl Fn(&B::Tensor) -> C::Tensor) -> PagedMeta<C> {
        PagedMeta {
            block_size: self.block_size,
            num_blocks: self.num_blocks,
            seqs: self.seqs.clone(),
            cu_q: self.cu_q.clone(),
            cu_kv: self.cu_kv.clone(),
            max_blocks: self.max_blocks,
            block_tables: f(&self.block_tables),
            kv_rows: f(&self.kv_rows),
            write_rows: f(&self.write_rows),
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }
    /// Pool rows: `num_blocks * block_size`.
    pub fn slots(&self) -> usize {
        self.num_blocks * self.block_size
    }
    pub fn seqs(&self) -> &[PagedSeq] {
        &self.seqs
    }
    /// Cumulative query rows `[0, q_0, q_0 + q_1, ..]` (`S + 1` entries).
    pub fn cu_q(&self) -> &[usize] {
        &self.cu_q
    }
    /// Cumulative keys `[0, kv_0, kv_0 + kv_1, ..]` (`S + 1` entries).
    pub fn cu_kv(&self) -> &[usize] {
        &self.cu_kv
    }
    /// Query rows of the step (`T`).
    pub fn rows(&self) -> usize {
        self.cu_q[self.seqs.len()]
    }
    /// Widest block table (columns of [`block_tables`](Self::block_tables)).
    pub fn max_blocks(&self) -> usize {
        self.max_blocks
    }
    /// `(S, max_blocks)` i32 block tables, zero-padded.
    pub fn block_tables(&self) -> &B::Tensor {
        &self.block_tables
    }
    /// `(sum kv_len,)` i32 pool row of every key, sequence by sequence.
    pub fn kv_rows(&self) -> &B::Tensor {
        &self.kv_rows
    }
    /// `(T,)` i32 pool row of every query row's own key/value (where the
    /// step's `k, v` are written).
    pub fn write_rows(&self) -> &B::Tensor {
        &self.write_rows
    }

    /// Validate `paged_attention` operands: returns `(Hq, Hkv, D)`.
    pub fn check(&self, q: &B::Tensor, k_pool: &B::Tensor, v_pool: &B::Tensor) -> Result<(usize, usize, usize)> {
        let (qs, ks) = (B::shape(q), B::shape(k_pool));
        let (&[t, hq, d], &[n, hkv, dk]) = (&qs[..], &ks[..]) else {
            return Err(Error::shape(format!("paged_attention q {qs:?} pool {ks:?} must be (T, H, D)")));
        };
        let dt = B::dtype(q);
        if B::shape(v_pool) != ks
            || t != self.rows()
            || n != self.slots()
            || dk != d
            || hkv == 0
            || hq % hkv != 0
            || B::dtype(k_pool) != dt
            || B::dtype(v_pool) != dt
            || !dt.is_float()
        {
            return Err(Error::shape(format!(
                "paged_attention q {qs:?}/{dt} pools {ks:?}/{} {:?}/{} for {} rows over {} slots",
                B::dtype(k_pool),
                B::shape(v_pool),
                B::dtype(v_pool),
                self.rows(),
                self.slots()
            )));
        }
        Ok((hq, hkv, d))
    }
}

/// Sequence `s` of a paged step by gathering its keys/values and running
/// causal [`Backend::sdpa`]: `(q_len, Hq, D)`. `k_flat/v_flat` are the pools
/// reshaped to `(slots, Hkv * D)`. This is the specification of
/// [`Backend::paged_attention`] and its default composition, exported so
/// backends can reuse it for the sequences their kernels do not cover.
pub fn paged_attention_seq<B: Backend>(
    q: &B::Tensor,
    k_flat: &B::Tensor,
    v_flat: &B::Tensor,
    meta: &PagedMeta<B>,
    s: usize,
    scale: f32,
    (hq, hkv, d): (usize, usize, usize),
) -> Result<B::Tensor> {
    let seq = &meta.seqs[s];
    let (q0, kv0) = (meta.cu_q[s], meta.cu_kv[s]);
    let heads_first = |t: &B::Tensor, n: usize, h: usize| B::reshape(&B::permute(t, &[1, 0, 2])?, &[1, h, n, d]);
    let rows = B::slice(&meta.kv_rows, 0, kv0, kv0 + seq.kv_len)?;
    let kv =
        |flat: &B::Tensor| heads_first(&B::reshape(&B::gather(flat, &rows)?, &[seq.kv_len, hkv, d])?, seq.kv_len, hkv);
    let qs = heads_first(&B::slice(q, 0, q0, q0 + seq.q_len)?, seq.q_len, hq)?;
    let o = B::sdpa(&qs, &kv(k_flat)?, &kv(v_flat)?, scale, AttnMask::Causal)?;
    B::permute(&B::reshape(&o, &[hq, seq.q_len, d])?, &[1, 0, 2])
}

/// The default [`Backend::paged_attention`]: [`paged_attention_seq`] for
/// every sequence, concatenated.
pub fn paged_attention_composed<B: Backend>(
    q: &B::Tensor,
    k_pool: &B::Tensor,
    v_pool: &B::Tensor,
    meta: &PagedMeta<B>,
    scale: f32,
) -> Result<B::Tensor> {
    let dims = meta.check(q, k_pool, v_pool)?;
    let flat = |p: &B::Tensor| B::reshape(p, &[meta.slots(), dims.1 * dims.2]);
    let (kf, vf) = (flat(k_pool)?, flat(v_pool)?);
    let mut outs = (0..meta.seqs.len())
        .map(|s| paged_attention_seq(q, &kf, &vf, meta, s, scale, dims))
        .collect::<Result<Vec<_>>>()?;
    if outs.len() == 1 { Ok(outs.pop().expect("one sequence")) } else { B::concat(&outs.iter().collect::<Vec<_>>(), 0) }
}

/// f32 elements per `(B, Hq, rows, S)` score block of [`sdpa_backward_composed`].
const SDPA_BLOCK: usize = 16 << 20;
/// Query rows per block at most (finer blocks skip more of a causal mask).
const SDPA_ROWS: usize = 256;

/// Shapes of a [`Backend::sdpa_backward`] call: `(b, hq, hkv, l, s, d)`.
pub fn check_sdpa_backward<B: Backend>(
    q: &B::Tensor,
    k: &B::Tensor,
    v: &B::Tensor,
    o: &B::Tensor,
    g: &B::Tensor,
    mask: AttnMask<'_>,
) -> Result<(usize, usize, usize, usize, usize, usize)> {
    let (qs, ks) = (B::shape(q), B::shape(k));
    let (&[b, hq, l, d], &[bk, hkv, s, dk]) = (&qs[..], &ks[..]) else {
        return Err(Error::shape(format!("sdpa backward q {qs:?} / k {ks:?} must be rank 4")));
    };
    let ok = bk == b
        && dk == d
        && B::shape(v) == ks
        && B::shape(o) == qs
        && B::shape(g) == qs
        && hkv != 0
        && hq % hkv == 0
        && !(mask == AttnMask::Causal && s < l);
    if !ok {
        return Err(Error::shape(format!(
            "sdpa backward q {qs:?} k {ks:?} v {:?} o {:?} g {:?} {mask:?}",
            B::shape(v),
            B::shape(o),
            B::shape(g)
        )));
    }
    Ok((b, hq, hkv, l, s, d))
}

/// The default [`Backend::sdpa_backward`]: recompute the probabilities in
/// f32 query-row blocks and accumulate `(dq, dk, dv)` in f32. A causal block
/// only multiplies the keys it can see, and its mask is zeros then one lower
/// triangle (built once). As in FlashAttention-2, the softmax row term
/// `rowsum(P * dP)` is taken as `rowsum(g * o)` from the forward output, and
/// the scale rides on the (small) `q` side, so each score block sees as few
/// elementwise passes as possible.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_backward_composed<B: Backend>(
    q: &B::Tensor,
    k: &B::Tensor,
    v: &B::Tensor,
    o: &B::Tensor,
    g: &B::Tensor,
    scale: f32,
    mask: AttnMask<'_>,
) -> Result<[B::Tensor; 3]> {
    type T<B> = Tensor<B>;
    let (b, hq, hkv, l, s, d) = check_sdpa_backward::<B>(q, k, v, o, g, mask)?;
    let f32 = |t: &B::Tensor| T::<B>::from_inner(t.clone()).cast(DType::F32);
    let rep = hq / hkv;
    let q5 = f32(q)?.mul_scalar(scale as f64)?.reshape(&[b, hkv, rep, l, d])?;
    let k5 = f32(k)?.reshape(&[b, hkv, 1, s, d])?;
    let v5 = f32(v)?.reshape(&[b, hkv, 1, s, d])?;
    let g5 = f32(g)?.reshape(&[b, hkv, rep, l, d])?;
    let rowsum = g5.mul(&f32(o)?.reshape(&[b, hkv, rep, l, d])?)?.sum(-1, true)?;
    let rows = (SDPA_BLOCK / (b * hq * s).max(1)).clamp(1, SDPA_ROWS).min(l.max(1));
    // Causal and bottom-right aligned: row i sees keys j <= i + off.
    let causal = mask == AttnMask::Causal;
    let off = s - l.min(s);
    let tri = match causal {
        true => {
            let t: Vec<f32> =
                (0..rows).flat_map(|i| (0..rows).map(move |j| if j <= i { 0.0 } else { f32::NEG_INFINITY })).collect();
            Some(T::<B>::from_f32(&t, &[rows, rows])?)
        }
        false => None,
    };
    let pad = |part: T<B>, s1: usize| -> Result<T<B>> {
        if s1 == s {
            return Ok(part);
        }
        let zeros = T::<B>::zeros(&[b, hkv, s - s1, d], DType::F32)?;
        T::concat(&[&part, &zeros], 2)
    };
    let (mut dqs, mut dk, mut dv) = (Vec::new(), None::<T<B>>, None::<T<B>>);
    let mut l0 = 0;
    while l0 < l {
        let l1 = (l0 + rows).min(l);
        let n = l1 - l0;
        let s1 = if causal { l1 + off } else { s };
        let (kc, vc) = if s1 == s { (k5.clone(), v5.clone()) } else { (k5.slice(3, 0, s1)?, v5.slice(3, 0, s1)?) };
        let qc = q5.slice(3, l0, l1)?;
        let gc = g5.slice(3, l0, l1)?;
        let mut sc = qc.matmul(&kc.transpose(-1, -2)?)?;
        if let Some(tri) = &tri {
            let t = if n == rows { tri.clone() } else { tri.slice(0, 0, n)?.slice(1, 0, n)? };
            let m = match l0 + off {
                0 => t,
                w => T::concat(&[&T::<B>::zeros(&[n, w], DType::F32)?, &t], 1)?,
            };
            sc = sc.add(&m)?;
        } else if mask != AttnMask::None {
            let add: Vec<f32> = (l0..l1)
                .flat_map(|i| (0..s).map(move |j| if mask.allows(l, s, i, j) { 0.0 } else { f32::NEG_INFINITY }))
                .collect();
            sc = sc.add(&T::from_f32(&add, &[n, s])?)?;
        }
        let p = sc.softmax(-1)?;
        let dp = gc.matmul(&vc.transpose(-1, -2)?)?;
        // dS / scale; `qc` already carries the scale for dK.
        let ds = p.mul(&dp.sub(&rowsum.slice(3, l0, l1)?)?)?;
        let dq = ds.matmul(&kc)?.mul_scalar(scale as f64)?;
        let acc = |prev: Option<T<B>>, part: T<B>| match prev {
            Some(a) => a.add(&part),
            None => Ok(part),
        };
        let dk1 = acc(dk.take(), pad(ds.transpose(-1, -2)?.matmul(&qc)?.sum(2, false)?, s1)?)?;
        let dv1 = acc(dv.take(), pad(p.transpose(-1, -2)?.matmul(&gc)?.sum(2, false)?, s1)?)?;
        // Bound the live score blocks on lazy backends.
        if l1 < l {
            B::eval(&[dq.inner(), dk1.inner(), dv1.inner()])?;
        }
        dqs.push(dq);
        (dk, dv) = (Some(dk1), Some(dv1));
        l0 = l1;
    }
    let dq = match dqs.len() {
        0 => T::<B>::zeros(&[b, hkv, rep, 0, d], DType::F32)?,
        1 => dqs.pop().expect("one block"),
        _ => T::concat(&dqs.iter().collect::<Vec<_>>(), 3)?,
    };
    let zeros_kv = || T::<B>::zeros(&[b, hkv, s, d], DType::F32);
    let (dk, dv) = (dk.map_or_else(zeros_kv, Ok)?, dv.map_or_else(zeros_kv, Ok)?);
    let cast = |t: T<B>, like: &B::Tensor| t.cast(B::dtype(like)).map(T::into_inner);
    Ok([cast(dq.reshape(&[b, hq, l, d])?, q)?, cast(dk, k)?, cast(dv, v)?])
}

/// The default [`Backend::scatter_rows`]: read back, overwrite, upload.
pub fn scatter_rows_host<B: Backend>(dst: &B::Tensor, idx: &B::Tensor, src: &B::Tensor) -> Result<B::Tensor> {
    let (shape, dt) = (B::shape(dst), B::dtype(dst));
    let rows = check_scatter(&shape, dt, &B::shape(idx), B::dtype(idx), &B::shape(src), B::dtype(src))?;
    let idx = B::to_host_i32(idx)?;
    let row = shape[1..].iter().product::<usize>();
    let mut out = B::to_host_f32(dst)?;
    let src = B::to_host_f32(src)?;
    check_rows(&idx, rows)?;
    for (i, &r) in idx.iter().enumerate() {
        out[r as usize * row..(r as usize + 1) * row].copy_from_slice(&src[i * row..(i + 1) * row]);
    }
    B::cast(&B::from_host(HostData::F32(&out), &shape)?, dt)
}

/// Shape/dtype checks of [`Backend::scatter_rows`]: returns `N` (rows of `dst`).
pub fn check_scatter(
    dst: &[usize],
    dt: DType,
    idx: &[usize],
    idx_dt: DType,
    src: &[usize],
    src_dt: DType,
) -> Result<usize> {
    let ok = !dst.is_empty()
        && dt.is_float()
        && src_dt == dt
        && idx_dt == DType::I32
        && idx.len() == 1
        && src.first() == idx.first()
        && src.get(1..) == dst.get(1..);
    if !ok {
        return Err(Error::shape(format!("scatter_rows dst {dst:?}/{dt} idx {idx:?}/{idx_dt} src {src:?}/{src_dt}")));
    }
    Ok(dst[0])
}

/// Row indices are in range and distinct.
pub fn check_rows(idx: &[i32], rows: usize) -> Result<()> {
    let mut seen = HashSet::with_capacity(idx.len());
    for &r in idx {
        if r < 0 || r as usize >= rows || !seen.insert(r) {
            return Err(Error::invalid(format!("scatter_rows row {r} out of range for {rows} or repeated")));
        }
    }
    Ok(())
}
