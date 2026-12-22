//! `archon-reference`: the executable specification of [`Backend`].
//!
//! Every operator is computed in f64 and the result is rounded once to the
//! output dtype (`round_to`), so reduced precision (bf16/f16) is emulated
//! exactly at op boundaries. Fused operators are implemented directly (not
//! via the default compositions) so the conformance suite also checks the
//! defaults. Speed is a non-goal; use tiny configs.

use std::fmt;
use std::sync::Arc;

use archon_core::attention::{PagedMeta, check_rows, check_scatter};
use archon_core::backend::{AttnMask, Backend, BinaryOp, ReduceOp, UnaryOp};
use archon_core::host::{HostData, raw_to_f32, raw_to_i64};
use archon_core::quant::{QuantSpec, dequantize_host};
use archon_core::shape::{broadcast_shapes, numel, strides};
use archon_core::{DType, Error, Result};
use half::{bf16, f16};

#[derive(Copy, Clone, Debug, Default)]
pub struct Reference;

#[derive(Clone)]
pub struct CpuTensor {
    shape: Vec<usize>,
    dtype: DType,
    data: Arc<Vec<f64>>,
}

impl fmt::Debug for CpuTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CpuTensor({:?}, {})", self.shape, self.dtype)
    }
}

impl CpuTensor {
    fn new(shape: Vec<usize>, dtype: DType, data: Vec<f64>) -> Self {
        debug_assert_eq!(numel(&shape), data.len());
        Self { shape, dtype, data: Arc::new(data) }
    }
    /// Build with every value rounded to `dtype`.
    fn rounded(shape: Vec<usize>, dtype: DType, mut data: Vec<f64>) -> Self {
        data.iter_mut().for_each(|x| *x = round_to(dtype, *x));
        Self::new(shape, dtype, data)
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn data(&self) -> &[f64] {
        &self.data
    }
}

fn err(msg: impl fmt::Display) -> Error {
    Error::Backend { backend: Reference::NAME, msg: msg.to_string() }
}

/// Round an exact value to the nearest representable value of `dtype`
/// (round-to-nearest-even for floats, truncation for integers).
pub fn round_to(dtype: DType, x: f64) -> f64 {
    match dtype {
        DType::F32 => x as f32 as f64,
        DType::BF16 => bf16::from_f64(x).to_f64(),
        DType::F16 => f16::from_f64(x).to_f64(),
        DType::I32 => x.trunc() as i32 as f64,
        DType::U32 => x.trunc() as u32 as f64,
        DType::I64 => x.trunc() as i64 as f64,
        DType::U8 => x.trunc() as u8 as f64,
        DType::Bool => (x != 0.0) as u8 as f64,
    }
}

/// Element offsets (row-major over `shape`) of a strided view.
fn walk(shape: &[usize], strides: &[usize], base: usize) -> Vec<usize> {
    let n = numel(shape);
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let mut idx = vec![0usize; shape.len()];
    let mut off = base;
    for _ in 0..n {
        out.push(off);
        for d in (0..shape.len()).rev() {
            idx[d] += 1;
            off += strides[d];
            if idx[d] < shape[d] {
                break;
            }
            off -= strides[d] * shape[d];
            idx[d] = 0;
        }
    }
    out
}

/// Offsets of `in_shape` broadcast to `out_shape`.
fn broadcast_offsets(in_shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let pad = out_shape.len() - in_shape.len();
    let in_strides = strides(in_shape);
    let st: Vec<usize> =
        (0..out_shape.len()).map(|d| if d < pad || in_shape[d - pad] == 1 { 0 } else { in_strides[d - pad] }).collect();
    walk(out_shape, &st, 0)
}

fn require_float(op: impl fmt::Debug, dtype: DType) -> Result<()> {
    if dtype.is_float() { Ok(()) } else { Err(err(format!("{op:?} requires a float dtype, got {dtype}"))) }
}

fn unary_f64(op: UnaryOp, x: f64) -> f64 {
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_PI};
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Rsqrt => 1.0 / x.sqrt(),
        UnaryOp::Square => x * x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        UnaryOp::Silu => x / (1.0 + (-x).exp()),
        UnaryOp::GeluTanh => 0.5 * x * (1.0 + (FRAC_2_PI.sqrt() * (x + 0.044715 * x * x * x)).tanh()),
        UnaryOp::GeluErf => 0.5 * x * (1.0 + libm::erf(x * FRAC_1_SQRT_2)),
        UnaryOp::Sin => x.sin(),
        UnaryOp::Cos => x.cos(),
    }
}

fn binary_f64(op: BinaryOp, a: f64, b: f64) -> f64 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Maximum => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.max(b)
            }
        }
        BinaryOp::Minimum => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.min(b)
            }
        }
    }
}

/// `(outer, dim, inner)` around `axis`.
fn split3(shape: &[usize], axis: usize) -> (usize, usize, usize) {
    (numel(&shape[..axis]), shape[axis], numel(&shape[axis + 1..]))
}

fn last_dim_rows(t: &CpuTensor) -> Result<(usize, usize)> {
    let d = *t.shape.last().ok_or_else(|| err("expected rank >= 1"))?;
    Ok((if d == 0 { 0 } else { t.data.len() / d }, d))
}

impl Backend for Reference {
    type Tensor = CpuTensor;
    const NAME: &'static str = "reference";

    fn from_host(data: HostData<'_>, shape: &[usize]) -> Result<CpuTensor> {
        if data.len() != numel(shape) {
            return Err(err(format!("{} values for shape {shape:?}", data.len())));
        }
        let dtype = data.dtype();
        let values: Vec<f64> = match data {
            HostData::F32(d) => d.iter().map(|&x| x as f64).collect(),
            HostData::I32(d) => d.iter().map(|&x| x as f64).collect(),
            HostData::U32(d) => d.iter().map(|&x| x as f64).collect(),
            HostData::Raw { dtype, bytes } if dtype.is_float() => {
                raw_to_f32(dtype, bytes)?.into_iter().map(f64::from).collect()
            }
            HostData::Raw { dtype, bytes } => raw_to_i64(dtype, bytes)?.into_iter().map(|x| x as f64).collect(),
        };
        Ok(CpuTensor::new(shape.to_vec(), dtype, values))
    }

    fn to_host_f32(t: &CpuTensor) -> Result<Vec<f32>> {
        Ok(t.data.iter().map(|&x| x as f32).collect())
    }

    fn to_host_i32(t: &CpuTensor) -> Result<Vec<i32>> {
        if t.dtype.is_float() {
            return Err(err(format!("to_host_i32 on {}", t.dtype)));
        }
        // Through i64 so U32 values wrap (bit-for-bit) instead of saturating.
        Ok(t.data.iter().map(|&x| x as i64 as i32).collect())
    }

    fn shape(t: &CpuTensor) -> Vec<usize> {
        t.shape.clone()
    }

    fn dtype(t: &CpuTensor) -> DType {
        t.dtype
    }

    fn full(shape: &[usize], value: f64, dtype: DType) -> Result<CpuTensor> {
        Ok(CpuTensor::new(shape.to_vec(), dtype, vec![round_to(dtype, value); numel(shape)]))
    }

    fn cast(t: &CpuTensor, dtype: DType) -> Result<CpuTensor> {
        Ok(CpuTensor::rounded(t.shape.clone(), dtype, t.data.to_vec()))
    }

    fn reshape(t: &CpuTensor, shape: &[usize]) -> Result<CpuTensor> {
        if numel(shape) != t.data.len() {
            return Err(err(format!("reshape {:?} -> {shape:?}", t.shape)));
        }
        Ok(CpuTensor { shape: shape.to_vec(), dtype: t.dtype, data: t.data.clone() })
    }

    fn permute(t: &CpuTensor, axes: &[usize]) -> Result<CpuTensor> {
        if axes.len() != t.shape.len() {
            return Err(err(format!("permute {axes:?} of rank {}", t.shape.len())));
        }
        let st = strides(&t.shape);
        let out_shape: Vec<usize> = axes.iter().map(|&a| t.shape[a]).collect();
        let out_st: Vec<usize> = axes.iter().map(|&a| st[a]).collect();
        let data = walk(&out_shape, &out_st, 0).into_iter().map(|o| t.data[o]).collect();
        Ok(CpuTensor::new(out_shape, t.dtype, data))
    }

    fn slice(t: &CpuTensor, axis: usize, start: usize, end: usize) -> Result<CpuTensor> {
        if axis >= t.shape.len() || start > end || end > t.shape[axis] {
            return Err(err(format!("slice axis {axis} {start}..{end} of {:?}", t.shape)));
        }
        let st = strides(&t.shape);
        let mut out_shape = t.shape.clone();
        out_shape[axis] = end - start;
        let data = walk(&out_shape, &st, start * st[axis]).into_iter().map(|o| t.data[o]).collect();
        Ok(CpuTensor::new(out_shape, t.dtype, data))
    }

    fn concat(ts: &[&CpuTensor], axis: usize) -> Result<CpuTensor> {
        let first = ts.first().ok_or_else(|| err("concat of zero tensors"))?;
        let rank = first.shape.len();
        if axis >= rank {
            return Err(err(format!("concat axis {axis} of rank {rank}")));
        }
        for t in ts {
            let same = t.shape.len() == rank
                && (0..rank).all(|d| d == axis || t.shape[d] == first.shape[d])
                && t.dtype == first.dtype;
            if !same {
                return Err(err(format!("concat {:?}/{} with {:?}/{}", first.shape, first.dtype, t.shape, t.dtype)));
            }
        }
        let outer = numel(&first.shape[..axis]);
        let mut out_shape = first.shape.clone();
        out_shape[axis] = ts.iter().map(|t| t.shape[axis]).sum();
        let mut data = Vec::with_capacity(numel(&out_shape));
        for o in 0..outer {
            for t in ts {
                let block = numel(&t.shape[axis..]);
                data.extend_from_slice(&t.data[o * block..(o + 1) * block]);
            }
        }
        Ok(CpuTensor::new(out_shape, first.dtype, data))
    }

    fn broadcast_to(t: &CpuTensor, shape: &[usize]) -> Result<CpuTensor> {
        if t.shape.len() > shape.len() || broadcast_shapes(&t.shape, shape)? != shape {
            return Err(err(format!("cannot broadcast {:?} to {shape:?}", t.shape)));
        }
        let data = broadcast_offsets(&t.shape, shape).into_iter().map(|o| t.data[o]).collect();
        Ok(CpuTensor::new(shape.to_vec(), t.dtype, data))
    }

    fn unary(op: UnaryOp, t: &CpuTensor) -> Result<CpuTensor> {
        if !matches!(op, UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Square) {
            require_float(op, t.dtype)?;
        }
        let data = t.data.iter().map(|&x| unary_f64(op, x)).collect();
        Ok(CpuTensor::rounded(t.shape.clone(), t.dtype, data))
    }

    fn binary(op: BinaryOp, a: &CpuTensor, b: &CpuTensor) -> Result<CpuTensor> {
        if a.dtype != b.dtype {
            return Err(err(format!("{op:?} dtype mismatch {} vs {}", a.dtype, b.dtype)));
        }
        if op == BinaryOp::Div {
            require_float(op, a.dtype)?;
        }
        let shape = broadcast_shapes(&a.shape, &b.shape)?;
        let (ia, ib) = (broadcast_offsets(&a.shape, &shape), broadcast_offsets(&b.shape, &shape));
        let data = ia.iter().zip(&ib).map(|(&i, &j)| binary_f64(op, a.data[i], b.data[j])).collect();
        Ok(CpuTensor::rounded(shape, a.dtype, data))
    }

    fn reduce(op: ReduceOp, t: &CpuTensor, axis: usize, keepdim: bool) -> Result<CpuTensor> {
        if axis >= t.shape.len() {
            return Err(err(format!("reduce axis {axis} of {:?}", t.shape)));
        }
        if op == ReduceOp::Mean {
            require_float(op, t.dtype)?;
        }
        let (outer, dim, inner) = split3(&t.shape, axis);
        if dim == 0 && op == ReduceOp::Max {
            return Err(err("max over an empty axis"));
        }
        let mut data = Vec::with_capacity(outer * inner);
        for o in 0..outer {
            for i in 0..inner {
                let vals = (0..dim).map(|d| t.data[(o * dim + d) * inner + i]);
                data.push(match op {
                    ReduceOp::Sum => vals.sum(),
                    ReduceOp::Mean => vals.sum::<f64>() / dim as f64,
                    ReduceOp::Max => {
                        vals.fold(f64::NEG_INFINITY, |m, x| if x.is_nan() || m.is_nan() { f64::NAN } else { m.max(x) })
                    }
                });
            }
        }
        let mut shape = t.shape.clone();
        if keepdim {
            shape[axis] = 1;
        } else {
            shape.remove(axis);
        }
        Ok(CpuTensor::rounded(shape, t.dtype, data))
    }

    fn matmul(a: &CpuTensor, b: &CpuTensor) -> Result<CpuTensor> {
        let (ra, rb) = (a.shape.len(), b.shape.len());
        if ra < 2 || rb < 2 || a.shape[ra - 1] != b.shape[rb - 2] || a.dtype != b.dtype {
            return Err(err(format!("matmul {:?}/{} @ {:?}/{}", a.shape, a.dtype, b.shape, b.dtype)));
        }
        require_float("matmul", a.dtype)?;
        let (m, k, n) = (a.shape[ra - 2], a.shape[ra - 1], b.shape[rb - 1]);
        let batch = broadcast_shapes(&a.shape[..ra - 2], &b.shape[..rb - 2])?;
        let ba = broadcast_offsets(&a.shape[..ra - 2], &batch);
        let bb = broadcast_offsets(&b.shape[..rb - 2], &batch);
        let mut data = vec![0.0f64; ba.len() * m * n];
        for (bi, (&oa, &ob)) in ba.iter().zip(&bb).enumerate() {
            let (pa, pb) = (&a.data[oa * m * k..(oa + 1) * m * k], &b.data[ob * k * n..(ob + 1) * k * n]);
            let out = &mut data[bi * m * n..(bi + 1) * m * n];
            for i in 0..m {
                let row = &mut out[i * n..(i + 1) * n];
                for p in 0..k {
                    let av = pa[i * k + p];
                    for (r, &bv) in row.iter_mut().zip(&pb[p * n..(p + 1) * n]) {
                        *r += av * bv;
                    }
                }
            }
        }
        let mut shape = batch;
        shape.extend([m, n]);
        Ok(CpuTensor::rounded(shape, a.dtype, data))
    }

    fn gather(table: &CpuTensor, ids: &CpuTensor) -> Result<CpuTensor> {
        let [v, d] = table.shape[..] else {
            return Err(err(format!("gather table must be rank 2, got {:?}", table.shape)));
        };
        if ids.dtype.is_float() {
            return Err(err(format!("gather ids must be integers, got {}", ids.dtype)));
        }
        let mut data = Vec::with_capacity(ids.data.len() * d);
        for &id in ids.data.iter() {
            if id < 0.0 || id as usize >= v {
                return Err(err(format!("gather id {id} out of range for {v} rows")));
            }
            data.extend_from_slice(&table.data[id as usize * d..(id as usize + 1) * d]);
        }
        let mut shape = ids.shape.clone();
        shape.push(d);
        Ok(CpuTensor::new(shape, table.dtype, data))
    }

    fn softmax(t: &CpuTensor, axis: usize) -> Result<CpuTensor> {
        require_float("softmax", t.dtype)?;
        let (outer, dim, inner) = split3(&t.shape, axis);
        let mut data = vec![0.0; t.data.len()];
        for o in 0..outer {
            for i in 0..inner {
                let at = |d: usize| (o * dim + d) * inner + i;
                let m = (0..dim).map(|d| t.data[at(d)]).fold(f64::NEG_INFINITY, f64::max);
                let s: f64 = (0..dim).map(|d| (t.data[at(d)] - m).exp()).sum();
                for d in 0..dim {
                    data[at(d)] = (t.data[at(d)] - m).exp() / s;
                }
            }
        }
        Ok(CpuTensor::rounded(t.shape.clone(), t.dtype, data))
    }

    fn linear(x: &CpuTensor, w: &CpuTensor, b: Option<&CpuTensor>) -> Result<CpuTensor> {
        let [out, inp] = w.shape[..] else {
            return Err(err(format!("linear weight must be rank 2, got {:?}", w.shape)));
        };
        let (rows, d) = last_dim_rows(x)?;
        if d != inp || x.dtype != w.dtype || b.is_some_and(|b| b.shape != [out] || b.dtype != x.dtype) {
            return Err(err(format!("linear x {:?}/{} w {:?}/{} b {:?}", x.shape, x.dtype, w.shape, w.dtype, b)));
        }
        require_float("linear", x.dtype)?;
        let mut data = Vec::with_capacity(rows * out);
        for r in 0..rows {
            let xr = &x.data[r * inp..(r + 1) * inp];
            for o in 0..out {
                let wr = &w.data[o * inp..(o + 1) * inp];
                let acc: f64 = xr.iter().zip(wr).map(|(a, b)| a * b).sum();
                data.push(acc + b.map_or(0.0, |b| b.data[o]));
            }
        }
        let mut shape = x.shape.clone();
        *shape.last_mut().unwrap() = out;
        Ok(CpuTensor::rounded(shape, x.dtype, data))
    }

    fn rms_norm(x: &CpuTensor, w: &CpuTensor, eps: f32) -> Result<CpuTensor> {
        require_float("rms_norm", x.dtype)?;
        let (rows, d) = last_dim_rows(x)?;
        if w.shape != [d] {
            return Err(err(format!("rms_norm weight {:?} for dim {d}", w.shape)));
        }
        let mut data = Vec::with_capacity(x.data.len());
        for r in 0..rows {
            let xr = &x.data[r * d..(r + 1) * d];
            let inv = 1.0 / (xr.iter().map(|v| v * v).sum::<f64>() / d as f64 + eps as f64).sqrt();
            for (v, wv) in xr.iter().zip(w.data.iter()) {
                // HF: normalize in f32, cast to the input dtype, then scale.
                let y = round_to(x.dtype, round_to(DType::F32, v * inv));
                data.push(y * round_to(x.dtype, *wv));
            }
        }
        Ok(CpuTensor::rounded(x.shape.clone(), x.dtype, data))
    }

    fn layer_norm(x: &CpuTensor, w: Option<&CpuTensor>, b: Option<&CpuTensor>, eps: f32) -> Result<CpuTensor> {
        require_float("layer_norm", x.dtype)?;
        let (rows, d) = last_dim_rows(x)?;
        if w.is_some_and(|w| w.shape != [d]) || b.is_some_and(|b| b.shape != [d]) {
            return Err(err(format!("layer_norm params for dim {d}: {w:?} {b:?}")));
        }
        let mut data = Vec::with_capacity(x.data.len());
        for r in 0..rows {
            let xr = &x.data[r * d..(r + 1) * d];
            let mean = xr.iter().sum::<f64>() / d as f64;
            let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();
            for (j, v) in xr.iter().enumerate() {
                let y = (v - mean) * inv * w.map_or(1.0, |w| w.data[j]) + b.map_or(0.0, |b| b.data[j]);
                data.push(y);
            }
        }
        Ok(CpuTensor::rounded(x.shape.clone(), x.dtype, data))
    }

    fn sdpa(q: &CpuTensor, k: &CpuTensor, v: &CpuTensor, scale: f32, mask: AttnMask<'_>) -> Result<CpuTensor> {
        let (&[bq, hq, l, d], &[bk, hkv, s, dk]) = (&q.shape[..], &k.shape[..]) else {
            return Err(err(format!("sdpa q {:?} k {:?} must be rank 4", q.shape, k.shape)));
        };
        if v.shape != k.shape || bq != bk || d != dk || hkv == 0 || hq % hkv != 0 {
            return Err(err(format!("sdpa q {:?} k {:?} v {:?}", q.shape, k.shape, v.shape)));
        }
        require_float("sdpa", q.dtype)?;
        mask.additive(l, s)?; // validates the mask against (L, S)
        let rep = hq / hkv;
        let mut data = vec![0.0; q.data.len()];
        let mut p = vec![0.0f64; s];
        for b in 0..bq {
            for h in 0..hq {
                let qo = (b * hq + h) * l * d;
                let ko = (b * hkv + h / rep) * s * d;
                for i in 0..l {
                    let qi = &q.data[qo + i * d..qo + (i + 1) * d];
                    let mut mx = f64::NEG_INFINITY;
                    for (j, pj) in p.iter_mut().enumerate() {
                        *pj = if mask.allows(l, s, i, j) {
                            let kj = &k.data[ko + j * d..ko + (j + 1) * d];
                            qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f64>() * scale as f64
                        } else {
                            f64::NEG_INFINITY
                        };
                        mx = mx.max(*pj);
                    }
                    let mut sum = 0.0;
                    for pj in p.iter_mut() {
                        *pj = (*pj - mx).exp();
                        sum += *pj;
                    }
                    let out = &mut data[qo + i * d..qo + (i + 1) * d];
                    for (j, pj) in p.iter().enumerate() {
                        let vj = &v.data[ko + j * d..ko + (j + 1) * d];
                        for (o, vv) in out.iter_mut().zip(vj) {
                            *o += pj / sum * vv;
                        }
                    }
                }
            }
        }
        Ok(CpuTensor::rounded(q.shape.clone(), q.dtype, data))
    }

    fn scatter_rows(dst: &CpuTensor, idx: &CpuTensor, src: &CpuTensor) -> Result<CpuTensor> {
        let n = check_scatter(&dst.shape, dst.dtype, &idx.shape, idx.dtype, &src.shape, src.dtype)?;
        let rows: Vec<i32> = idx.data.iter().map(|&r| r as i32).collect();
        check_rows(&rows, n)?;
        let row = numel(&dst.shape[1..]);
        let mut data = dst.data.clone();
        let out = Arc::make_mut(&mut data);
        for (i, &r) in rows.iter().enumerate() {
            out[r as usize * row..][..row].copy_from_slice(&src.data[i * row..][..row]);
        }
        Ok(CpuTensor { shape: dst.shape.clone(), dtype: dst.dtype, data })
    }

    /// Straight from the contract: row `i` of sequence `s` attends the first
    /// `kv_len - q_len + i + 1` positions of `s`, read through its block
    /// table; the same accumulation order as [`Self::sdpa`], so paged and
    /// dense attention agree bit for bit.
    fn paged_attention(
        q: &CpuTensor,
        k_pool: &CpuTensor,
        v_pool: &CpuTensor,
        meta: &PagedMeta<Self>,
        scale: f32,
    ) -> Result<CpuTensor> {
        let (hq, hkv, d) = meta.check(q, k_pool, v_pool)?;
        let (bs, rep) = (meta.block_size(), hq / hkv);
        let mut data = vec![0.0; q.data.len()];
        let mut p = Vec::new();
        for (s, seq) in meta.seqs().iter().enumerate() {
            let slot = |pos: usize| seq.blocks[pos / bs] as usize * bs + pos % bs;
            for i in 0..seq.q_len {
                let visible = seq.kv_len - seq.q_len + i + 1;
                for h in 0..hq {
                    let row = |pos: usize| (slot(pos) * hkv + h / rep) * d;
                    let qo = ((meta.cu_q()[s] + i) * hq + h) * d;
                    let qi = &q.data[qo..qo + d];
                    p.clear();
                    p.extend((0..visible).map(|j| {
                        let kj = &k_pool.data[row(j)..][..d];
                        qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f64>() * scale as f64
                    }));
                    let mx = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut sum = 0.0;
                    for pj in p.iter_mut() {
                        *pj = (*pj - mx).exp();
                        sum += *pj;
                    }
                    let out = &mut data[qo..qo + d];
                    for (j, pj) in p.iter().enumerate() {
                        for (o, vv) in out.iter_mut().zip(&v_pool.data[row(j)..][..d]) {
                            *o += pj / sum * vv;
                        }
                    }
                }
            }
        }
        Ok(CpuTensor::rounded(q.shape.clone(), q.dtype, data))
    }

    fn dequantize(w: &CpuTensor, scales: &CpuTensor, biases: &CpuTensor, spec: QuantSpec) -> Result<CpuTensor> {
        let k = spec.check((&w.shape, w.dtype), (&scales.shape, scales.dtype), (&biases.shape, biases.dtype))?;
        let words: Vec<u32> = w.data.iter().map(|&x| x as u32).collect();
        // Float values are exactly representable in f32 for every float dtype.
        let f32s = |t: &CpuTensor| t.data.iter().map(|&x| x as f32).collect::<Vec<_>>();
        let values = dequantize_host(spec, &words, &f32s(scales), &f32s(biases), k)?;
        let mut shape = scales.shape.clone();
        *shape.last_mut().expect("checked rank") = k;
        Ok(CpuTensor::rounded(shape, scales.dtype, values))
    }

    /// Defined as `linear(x, dequantize(w))`: weights rounded to the scales
    /// dtype, then one exact dot product per output rounded once.
    fn quantized_matmul(
        x: &CpuTensor,
        w: &CpuTensor,
        scales: &CpuTensor,
        biases: &CpuTensor,
        spec: QuantSpec,
    ) -> Result<CpuTensor> {
        if x.dtype != scales.dtype {
            return Err(err(format!("quantized_matmul x {} vs scales {}", x.dtype, scales.dtype)));
        }
        Self::linear(x, &Self::dequantize(w, scales, biases, spec)?, None)
    }

    fn quantized_gather(
        w: &CpuTensor,
        scales: &CpuTensor,
        biases: &CpuTensor,
        ids: &CpuTensor,
        spec: QuantSpec,
    ) -> Result<CpuTensor> {
        Self::dequantize(&Self::gather(w, ids)?, &Self::gather(scales, ids)?, &Self::gather(biases, ids)?, spec)
    }
}

#[cfg(test)]
mod tests {
    use archon_core::Tensor;

    use super::*;

    type T = Tensor<Reference>;

    #[test]
    fn matmul_broadcasts_batch_dims() {
        let a = T::from_f32(&[1., 2., 3., 4., 5., 6.], &[1, 2, 3]).unwrap();
        let b = T::from_f32(&[1., 0., 0., 1., 1., 1., 2., 0., 0., 2., 2., 2.], &[2, 3, 2]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), [2, 2, 2]);
        assert_eq!(c.to_vec_f32().unwrap(), [4., 5., 10., 11., 8., 10., 20., 22.]);
    }

    #[test]
    fn permute_slice_concat_roundtrip() {
        let x = T::from_f32(&(0..24).map(|v| v as f32).collect::<Vec<_>>(), &[2, 3, 4]).unwrap();
        let p = x.permute(&[2, 0, 1]).unwrap();
        assert_eq!(p.shape(), [4, 2, 3]);
        assert_eq!(&p.to_vec_f32().unwrap()[..6], [0., 4., 8., 12., 16., 20.]);
        let parts = [x.slice(1, 0, 1).unwrap(), x.slice(1, 1, 3).unwrap()];
        let back = T::concat(&[&parts[0], &parts[1]], 1).unwrap();
        assert_eq!(back.to_vec_f32().unwrap(), x.to_vec_f32().unwrap());
    }

    #[test]
    fn bf16_results_are_rounded() {
        let x = T::from_f32(&[1.0, 1.0], &[2]).unwrap().cast(DType::BF16).unwrap();
        let eps = T::scalar(1.0 / 512.0, DType::BF16).unwrap();
        // bf16 stores 7 mantissa bits, so 1 + 2^-9 rounds back to 1.
        assert_eq!(x.add(&eps).unwrap().to_vec_f32().unwrap(), [1.0, 1.0]);
    }

    #[test]
    fn causal_sdpa_decode_row_matches_full() {
        let vals: Vec<f32> = (0..4 * 5 * 4).map(|i| ((i * 37 % 11) as f32 - 5.0) / 5.0).collect();
        let kv = T::from_f32(&vals[..2 * 5 * 4], &[1, 2, 5, 4]).unwrap();
        let q = T::from_f32(&vals, &[1, 4, 5, 4]).unwrap();
        let full = archon_core::tensor::sdpa(&q, &kv, &kv, 0.5, AttnMask::Causal).unwrap();
        let last = archon_core::tensor::sdpa(&q.slice(2, 4, 5).unwrap(), &kv, &kv, 0.5, AttnMask::Causal).unwrap();
        assert_eq!(full.slice(2, 4, 5).unwrap().to_vec_f32().unwrap(), last.to_vec_f32().unwrap());
    }
}
