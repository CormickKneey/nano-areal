use archon_core::attention::{PagedMeta, check_scatter, paged_attention_composed, paged_attention_seq};
use archon_core::host::HostData;
use archon_core::{Backend, DType, Result};
use archon_mlx_sys as sys;

use crate::ffi::Array;
use crate::kernels::{Launch, Spec, TArg};
use crate::{Mlx, scalar};

pub(crate) const DECODE_MAX_Q: usize = 8;
const TG_BYTES: usize = 16 * 1024;
const PARTITION_KEYS: usize = 256;
const SOURCE: &str = include_str!("paged_attention.metal");

pub(crate) fn scatter_rows(dst: &Array, idx: &Array, src: &Array) -> Result<Array> {
    check_scatter(&dst.shape(), dst.dtype(), &idx.shape(), idx.dtype(), &src.shape(), src.dtype())?;
    if idx.size() == 0 {
        return Ok(dst.clone());
    }
    let mut shape = src.shape();
    shape.insert(1, 1);
    let updates = Mlx::reshape(src, &shape)?;
    Array::op("scatter_rows", |res, s| unsafe {
        sys::mlx_scatter_single(res, dst.raw(), idx.raw(), updates.raw(), 0, s)
    })
}

pub(crate) fn kernel_supports(rep: usize, d: usize, dtype: DType) -> bool {
    dtype.is_float() && d.is_multiple_of(32) && (32..=256).contains(&d) && (1..=8).contains(&rep) && rep * d <= 1024
}

fn simdgroups(rep: usize, d: usize) -> usize {
    (TG_BYTES / (rep * d * 4)).clamp(1, 8)
}

pub(crate) fn paged_attention(
    q: &Array,
    k_pool: &Array,
    v_pool: &Array,
    meta: &PagedMeta<Mlx>,
    scale: f32,
) -> Result<Array> {
    let (hq, hkv, d) = meta.check(q, k_pool, v_pool)?;
    if !kernel_supports(hq / hkv, d, q.dtype()) {
        return paged_attention_composed::<Mlx>(q, k_pool, v_pool, meta, scale);
    }
    let short = |s: usize| meta.seqs()[s].q_len <= DECODE_MAX_Q;
    let nseq = meta.seqs().len();
    let mut rows = Vec::new();
    for s in (0..nseq).filter(|&s| short(s)) {
        let seq = &meta.seqs()[s];
        for i in 0..seq.q_len {
            rows.extend([(meta.cu_q()[s] + i) as i32, s as i32, (seq.kv_len - seq.q_len + i + 1) as i32]);
        }
    }
    let decoded =
        if rows.is_empty() { None } else { Some(decode(q, k_pool, v_pool, meta, &rows, scale, (hq, hkv, d))?) };
    if (0..nseq).all(short) {
        return Ok(decoded.expect("decode rows"));
    }
    let flat = |p: &Array| Mlx::reshape(p, &[meta.slots(), hkv * d]);
    let (kf, vf) = (flat(k_pool)?, flat(v_pool)?);
    let (mut parts, mut at, mut s) = (Vec::new(), 0, 0);
    while s < nseq {
        if short(s) {
            let start = at;
            while s < nseq && short(s) {
                at += meta.seqs()[s].q_len;
                s += 1;
            }
            parts.push(Mlx::slice(decoded.as_ref().expect("decode rows"), 0, start, at)?);
        } else {
            parts.push(paged_attention_seq::<Mlx>(q, &kf, &vf, meta, s, scale, (hq, hkv, d))?);
            s += 1;
        }
    }
    Mlx::concat(&parts.iter().collect::<Vec<_>>(), 0)
}

fn decode(
    q: &Array,
    k_pool: &Array,
    v_pool: &Array,
    meta: &PagedMeta<Mlx>,
    rows: &[i32],
    scale: f32,
    (hq, hkv, d): (usize, usize, usize),
) -> Result<Array> {
    let (r, rep) = (rows.len() / 3, hq / hkv);
    let nsg = simdgroups(rep, d);
    let bs = meta.block_size();
    let pb = partition_blocks(bs);
    let (mut work, mut merge) = (Vec::new(), Vec::with_capacity(2 * r));
    for row in rows.chunks_exact(3) {
        let parts = (row[2] as usize).div_ceil(bs).div_ceil(pb);
        merge.extend([(work.len() / 4) as i32, parts as i32]);
        for p in 0..parts {
            work.extend([row[0], row[1], row[2], p as i32]);
        }
    }
    let w = work.len() / 4;
    let work = Mlx::from_host(HostData::I32(&work), &[w, 4])?;
    let merge = Mlx::from_host(HostData::I32(&merge), &[r, 2])?;
    let params = [bs, meta.max_blocks(), hkv, pb].map(|v| v as i32);
    let params = Mlx::from_host(HostData::I32(&params), &[4])?;
    let scale = scalar(scale)?;
    let width = 32 * nsg;
    let parts = PARTIAL.launch(
        &[q, k_pool, v_pool, meta.block_tables(), &work, &params, &scale],
        Launch {
            outputs: &[(&[w, hq], DType::F32), (&[w, hq], DType::F32), (&[w, hq, d], DType::F32)],
            grid: [width, w, hkv],
            threadgroup: [width, 1, 1],
            template: &[TArg::Int(c"D", d as i32), TArg::Int(c"REP", rep as i32), TArg::Int(c"NSG", nsg as i32)],
        },
    )?;
    let mut out = MERGE.launch(
        &[&parts[0], &parts[1], &parts[2], &merge],
        Launch {
            outputs: &[(&[r, hq, d], q.dtype())],
            grid: [d, hq, r],
            threadgroup: [d, (256 / d).clamp(1, hq), 1],
            template: &[TArg::Type(c"T", q.dtype())],
        },
    )?;
    Ok(out.remove(0))
}

fn partition_blocks(block_size: usize) -> usize {
    PARTITION_KEYS.div_ceil(block_size).max(1)
}

static PARTIAL: Spec = Spec {
    name: "archon_paged_attention",
    inputs: &["q", "k_pool", "v_pool", "tables", "work", "params", "scale"],
    outputs: &["pm", "pl", "pacc"],
    source: SOURCE,
    header: "",
    row_contiguous: true,
};

static MERGE: Spec = Spec {
    name: "archon_paged_merge",
    inputs: &["pm", "pl", "pacc", "merge"],
    outputs: &["out"],
    source: r#"
  const int d = thread_position_in_grid.x;
  const int h = thread_position_in_grid.y;
  const int r = thread_position_in_grid.z;
  const int D = threads_per_grid.x;
  const int hq = threads_per_grid.y;
  const int w0 = merge[2 * r];
  const int np = merge[2 * r + 1];
  float mx = -INFINITY;
  for (int p = 0; p < np; ++p) {
    mx = max(mx, pm[(w0 + p) * hq + h]);
  }
  float sum = 0.0f;
  float o = 0.0f;
  for (int p = 0; p < np; ++p) {
    const size_t at = size_t(w0 + p) * hq + h;
    const float w = exp(pm[at] - mx);
    sum += pl[at] * w;
    o += pacc[at * D + d] * w;
  }
  out[(size_t(r) * hq + h) * D + d] = static_cast<T>(o / sum);
"#,
    header: "",
    row_contiguous: true,
};
