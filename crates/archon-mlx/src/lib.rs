//! `archon-mlx`: the MLX (Metal) backend.
//!
//! Primitives map one-to-one onto MLX ops (lazy graph, evaluated on
//! [`Backend::eval`] or readback). Fused operators use MLX's fast kernels
//! where their semantics match the contract exactly (`softmax` precise,
//! `rms_norm`, `layer_norm`, `sdpa`). Activations, `glu` and `rope` (M-RoPE
//! tables are not expressible with `mlx::fast::rope`) run our own Metal
//! kernels (`fused.rs`) that round exactly like the default compositions.
//! Quantized weights use MLX's affine `dequantize` / `quantized_matmul`
//! kernels directly (the checkpoint layout is MLX's own). Paged KV uses
//! `mlx::scatter` and a Metal decode-attention kernel (`paged.rs`).
//!
//! Precision: MLX's TF32 float32 GEMMs (on by default upstream for NAX GPUs)
//! are disabled at initialization; [`set_tf32`] opts back in for fast mode.
//!
//! Conformance: `tests/conformance.rs` runs the archon-conformance operator
//! suite and the HF fixture suite on this backend.

mod device;
mod ffi;
mod fused;
mod kernels;
mod paged;
#[cfg(test)]
mod probe;
mod sdpa_vjp;

use std::ffi::{c_int, c_void};

use archon_core::attention::{self, PagedMeta};
use archon_core::backend::{AttnMask, Backend, BinaryOp, ReduceOp, UnaryOp};
use archon_core::host::HostData;
use archon_core::quant::{QuantMode, QuantSpec};
use archon_core::{DType, Error, Result};
use archon_mlx_sys as sys;

pub use device::{
    DeviceInfo, MemoryStats, clear_cache, device_info, memory_stats, metal_available, mlx_version, reset_peak_memory,
    set_cache_limit, set_memory_limit, set_tf32, synchronize, tf32_enabled,
};
pub use ffi::Array;

use ffi::{VecArray, check, dims, err, to_mlx};

/// The MLX backend marker.
#[derive(Copy, Clone, Debug, Default)]
pub struct Mlx;

/// Above this many segments a block-diagonal attention mask is materialized
/// instead of running one attention call per segment.
const SEGMENT_LOOP_MAX: usize = 32;

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn require_float(what: impl std::fmt::Debug, dt: DType) -> Result<()> {
    if dt.is_float() { Ok(()) } else { Err(err(format!("{what:?} requires a float dtype, got {dt}"))) }
}

fn scalar(v: f32) -> Result<Array> {
    ffi::init();
    // SAFETY: creates a rank-0 float32 array.
    Array::from_raw(unsafe { sys::mlx_array_new_float32(v) }, "scalar")
}

fn unary_raw(
    f: unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, sys::mlx_stream) -> c_int,
    a: &Array,
    what: &str,
) -> Result<Array> {
    // SAFETY: `a` is live; `f` is an mlx-c unary op.
    Array::op(what, |res, s| unsafe { f(res, a.raw(), s) })
}

type BinFn = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, sys::mlx_array, sys::mlx_stream) -> c_int;

fn binary_raw(f: BinFn, a: &Array, b: &Array, what: &str) -> Result<Array> {
    // SAFETY: both arrays are live; `f` is an mlx-c binary op.
    Array::op(what, |res, s| unsafe { f(res, a.raw(), b.raw(), s) })
}

fn astype(a: &Array, dt: DType) -> Result<Array> {
    if a.dtype() == dt {
        return Ok(a.clone());
    }
    // SAFETY: live array.
    Array::op("astype", |res, s| unsafe { sys::mlx_astype(res, a.raw(), to_mlx(dt), s) })
}

/// Row-major, evaluated copy-free view ready for host readback.
fn materialize(a: &Array) -> Result<Array> {
    // SAFETY: live array.
    let c = Array::op("contiguous", |res, s| unsafe { sys::mlx_contiguous(res, a.raw(), false, s) })?;
    // SAFETY: live array.
    check(unsafe { sys::mlx_array_eval(c.raw()) }, "eval")?;
    Ok(c)
}

fn some_int(v: usize) -> sys::mlx_optional_int {
    sys::mlx_optional_int_ { value: v as c_int, has_value: true }
}

fn quant_mode(spec: QuantSpec) -> &'static std::ffi::CStr {
    match spec.mode {
        QuantMode::Affine => c"affine",
    }
}

/// `mlx::dequantize` on rank-2 operands (MLX requires a matrix).
fn dequantize_2d(w: &Array, scales: &Array, biases: &Array, spec: QuantSpec) -> Result<Array> {
    // SAFETY: live arrays; no global scale (null handle); default output dtype (= scales dtype).
    Array::op("dequantize", |res, s| unsafe {
        sys::mlx_dequantize(
            res,
            w.raw(),
            scales.raw(),
            biases.raw(),
            some_int(spec.group_size),
            some_int(spec.bits as usize),
            quant_mode(spec).as_ptr(),
            Array::none(),
            sys::mlx_optional_dtype::default(),
            s,
        )
    })
}

/// Rows of `g` from which [`Mlx::quantized_matmul_rev`] dequantizes instead.
const QMM_REV_DENSE_ROWS: usize = 512;

fn qmm(x: &Array, w: &Array, scales: &Array, biases: &Array, spec: QuantSpec, transpose: bool) -> Result<Array> {
    // SAFETY: live arrays.
    Array::op("quantized_matmul", |res, s| unsafe {
        sys::mlx_quantized_matmul(
            res,
            x.raw(),
            w.raw(),
            scales.raw(),
            biases.raw(),
            transpose,
            some_int(spec.group_size),
            some_int(spec.bits as usize),
            quant_mode(spec).as_ptr(),
            s,
        )
    })
}

fn sdpa_raw(q: &Array, k: &Array, v: &Array, scale: f32, causal: bool, mask: Option<&Array>) -> Result<Array> {
    let mode = match (causal, mask) {
        (true, _) => c"causal",
        (false, Some(_)) => c"array",
        (false, None) => c"",
    };
    let m = mask.map_or_else(Array::none, Array::raw);
    // SAFETY: all handles are live; optional args use the null handle.
    Array::op("scaled_dot_product_attention", |res, s| unsafe {
        sys::mlx_fast_scaled_dot_product_attention(
            res,
            q.raw(),
            k.raw(),
            v.raw(),
            scale,
            -1,
            mode.as_ptr(),
            m,
            Array::none(),
            false,
            s,
        )
    })
}

impl Backend for Mlx {
    type Tensor = Array;
    const NAME: &'static str = ffi::NAME;

    fn from_host(data: HostData<'_>, shape: &[usize]) -> Result<Array> {
        let n = numel(shape);
        if data.len() != n {
            return Err(Error::shape(format!("{} values for shape {shape:?}", data.len())));
        }
        let dims = dims(shape)?;
        let dtype = data.dtype();
        // Raw bytes may be unaligned (e.g. inside a safetensors mmap); MLX
        // reads them as typed elements, so copy into an aligned buffer if needed.
        let mut aligned: Vec<u64> = Vec::new();
        let ptr: *const c_void = match data {
            HostData::F32(d) => d.as_ptr().cast(),
            HostData::I32(d) => d.as_ptr().cast(),
            HostData::U32(d) => d.as_ptr().cast(),
            HostData::Raw { bytes, .. } => {
                if bytes.len() != n * dtype.size() {
                    return Err(Error::shape(format!("{} bytes for {n} x {dtype}", bytes.len())));
                }
                if (bytes.as_ptr() as usize).is_multiple_of(dtype.size()) {
                    bytes.as_ptr().cast()
                } else {
                    aligned.resize(bytes.len().div_ceil(8), 0);
                    // SAFETY: `aligned` holds at least `bytes.len()` bytes.
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), aligned.as_mut_ptr().cast(), bytes.len()) };
                    aligned.as_ptr().cast()
                }
            }
        };
        ffi::init();
        // SAFETY: `ptr` points at `n` elements of `dtype` (MLX copies them).
        let raw = unsafe { sys::mlx_array_new_data(ptr, dims.as_ptr(), dims.len() as c_int, to_mlx(dtype)) };
        Array::from_raw(raw, "from_host")
    }

    fn to_host_f32(t: &Array) -> Result<Vec<f32>> {
        let a = materialize(&astype(t, DType::F32)?)?;
        let n = a.size();
        if n == 0 {
            return Ok(Vec::new());
        }
        // SAFETY: `a` is an evaluated, row-contiguous float32 array of `n` elements.
        unsafe {
            let p = sys::mlx_array_data_float32(a.raw());
            if p.is_null() {
                return Err(err("to_host_f32: null data pointer"));
            }
            Ok(std::slice::from_raw_parts(p, n).to_vec())
        }
    }

    fn to_host_i32(t: &Array) -> Result<Vec<i32>> {
        if t.dtype().is_float() {
            return Err(err(format!("to_host_i32 on {}", t.dtype())));
        }
        let a = materialize(&astype(t, DType::I32)?)?;
        let n = a.size();
        if n == 0 {
            return Ok(Vec::new());
        }
        // SAFETY: `a` is an evaluated, row-contiguous int32 array of `n` elements.
        unsafe {
            let p = sys::mlx_array_data_int32(a.raw());
            if p.is_null() {
                return Err(err("to_host_i32: null data pointer"));
            }
            Ok(std::slice::from_raw_parts(p, n).to_vec())
        }
    }

    fn shape(t: &Array) -> Vec<usize> {
        t.shape()
    }

    fn dtype(t: &Array) -> DType {
        t.dtype()
    }

    fn full(shape: &[usize], value: f64, dtype: DType) -> Result<Array> {
        ffi::init();
        // SAFETY: scalar constructors.
        let v = Array::from_raw(
            unsafe {
                match dtype {
                    DType::Bool => sys::mlx_array_new_bool(value != 0.0),
                    d if d.is_float() => sys::mlx_array_new_float32(value as f32),
                    // The u32 bit pattern in an int32 scalar; the cast below reinterprets it.
                    DType::U32 => sys::mlx_array_new_int(value.trunc() as u32 as c_int),
                    _ => sys::mlx_array_new_int(value.trunc() as c_int),
                }
            },
            "full",
        )?;
        let dims = dims(shape)?;
        // SAFETY: live scalar; `dims` outlives the call.
        Array::op("full", |res, s| unsafe { sys::mlx_full(res, dims.as_ptr(), dims.len(), v.raw(), to_mlx(dtype), s) })
    }

    fn eval(ts: &[&Array]) -> Result<()> {
        if ts.is_empty() {
            return Ok(());
        }
        let v = VecArray::new(ts);
        // SAFETY: live vector of live arrays.
        check(unsafe { sys::mlx_eval(v.raw()) }, "eval")
    }

    fn async_eval(ts: &[&Array]) -> Result<()> {
        if ts.is_empty() {
            return Ok(());
        }
        let v = VecArray::new(ts);
        // SAFETY: live vector of live arrays.
        check(unsafe { sys::mlx_async_eval(v.raw()) }, "async_eval")
    }

    fn cast(t: &Array, dtype: DType) -> Result<Array> {
        astype(t, dtype)
    }

    fn reshape(t: &Array, shape: &[usize]) -> Result<Array> {
        if numel(shape) != t.size() {
            return Err(Error::shape(format!("reshape {:?} -> {shape:?}", t.shape())));
        }
        let dims = dims(shape)?;
        // SAFETY: live array; `dims` outlives the call.
        Array::op("reshape", |res, s| unsafe { sys::mlx_reshape(res, t.raw(), dims.as_ptr(), dims.len(), s) })
    }

    fn permute(t: &Array, axes: &[usize]) -> Result<Array> {
        let rank = t.shape().len();
        let mut seen = vec![false; rank];
        if axes.len() != rank || !axes.iter().all(|&a| a < rank && !std::mem::replace(&mut seen[a], true)) {
            return Err(Error::shape(format!("permute {axes:?} of rank {rank}")));
        }
        let ax: Vec<c_int> = axes.iter().map(|&a| a as c_int).collect();
        // SAFETY: live array; `ax` outlives the call.
        Array::op("transpose", |res, s| unsafe { sys::mlx_transpose_axes(res, t.raw(), ax.as_ptr(), ax.len(), s) })
    }

    fn slice(t: &Array, axis: usize, start: usize, end: usize) -> Result<Array> {
        let shape = t.shape();
        if axis >= shape.len() || start > end || end > shape[axis] {
            return Err(Error::shape(format!("slice {start}..{end} on axis {axis} of {shape:?}")));
        }
        let mut lo = vec![0; shape.len()];
        let mut hi = dims(&shape)?;
        lo[axis] = start as c_int;
        hi[axis] = end as c_int;
        let st = vec![1; shape.len()];
        // SAFETY: live array; index vectors outlive the call.
        Array::op("slice", |res, s| unsafe {
            sys::mlx_slice(res, t.raw(), lo.as_ptr(), lo.len(), hi.as_ptr(), hi.len(), st.as_ptr(), st.len(), s)
        })
    }

    fn concat(ts: &[&Array], axis: usize) -> Result<Array> {
        let Some(first) = ts.first() else {
            return Err(Error::shape("concat of nothing"));
        };
        let (dt, shape) = (first.dtype(), first.shape());
        if axis >= shape.len() {
            return Err(Error::shape(format!("concat axis {axis} of {shape:?}")));
        }
        for t in ts {
            let s = t.shape();
            let ok = t.dtype() == dt
                && s.len() == shape.len()
                && s.iter().zip(&shape).enumerate().all(|(i, (a, b))| i == axis || a == b);
            if !ok {
                return Err(Error::shape(format!("concat {s:?}/{} with {shape:?}/{dt} on axis {axis}", t.dtype())));
            }
        }
        let v = VecArray::new(ts);
        // SAFETY: live vector.
        Array::op("concatenate", |res, s| unsafe { sys::mlx_concatenate_axis(res, v.raw(), axis as c_int, s) })
    }

    fn broadcast_to(t: &Array, shape: &[usize]) -> Result<Array> {
        let src = t.shape();
        let ok = src.len() <= shape.len() && src.iter().rev().zip(shape.iter().rev()).all(|(&a, &b)| a == b || a == 1);
        if !ok {
            return Err(Error::shape(format!("cannot broadcast {src:?} to {shape:?}")));
        }
        let dims = dims(shape)?;
        // SAFETY: live array; `dims` outlives the call.
        Array::op("broadcast_to", |res, s| unsafe { sys::mlx_broadcast_to(res, t.raw(), dims.as_ptr(), dims.len(), s) })
    }

    fn unary(op: UnaryOp, t: &Array) -> Result<Array> {
        use UnaryOp::*;
        let dt = t.dtype();
        if !matches!(op, Neg | Abs | Square) {
            require_float(op, dt)?;
        }
        let f = match op {
            Neg => sys::mlx_negative,
            Exp => sys::mlx_exp,
            Log => sys::mlx_log,
            Sqrt => sys::mlx_sqrt,
            Rsqrt => sys::mlx_rsqrt,
            Square => sys::mlx_square,
            Abs => sys::mlx_abs,
            Tanh => sys::mlx_tanh,
            Sigmoid => sys::mlx_sigmoid,
            Sin => sys::mlx_sin,
            Cos => sys::mlx_cos,
            // Activations: one kernel, evaluated in f32 and rounded once.
            Silu | GeluTanh | GeluErf => return fused::activation(op, t).expect("activation op"),
        };
        unary_raw(f, t, &format!("{op:?}"))
    }

    fn binary(op: BinaryOp, a: &Array, b: &Array) -> Result<Array> {
        if a.dtype() != b.dtype() {
            return Err(err(format!("{op:?} dtype mismatch {} vs {}", a.dtype(), b.dtype())));
        }
        if op == BinaryOp::Div {
            require_float(op, a.dtype())?;
        }
        let f: BinFn = match op {
            BinaryOp::Add => sys::mlx_add,
            BinaryOp::Sub => sys::mlx_subtract,
            BinaryOp::Mul => sys::mlx_multiply,
            BinaryOp::Div => sys::mlx_divide,
            BinaryOp::Maximum => sys::mlx_maximum,
            BinaryOp::Minimum => sys::mlx_minimum,
        };
        binary_raw(f, a, b, &format!("{op:?}"))
    }

    fn reduce(op: ReduceOp, t: &Array, axis: usize, keepdim: bool) -> Result<Array> {
        let shape = t.shape();
        if axis >= shape.len() {
            return Err(err(format!("reduce axis {axis} of {shape:?}")));
        }
        if op == ReduceOp::Mean {
            require_float(op, t.dtype())?;
        }
        if op == ReduceOp::Max && shape[axis] == 0 {
            return Err(err("max over an empty axis"));
        }
        let f = match op {
            ReduceOp::Sum => sys::mlx_sum_axis,
            ReduceOp::Mean => sys::mlx_mean_axis,
            ReduceOp::Max => sys::mlx_max_axis,
        };
        // SAFETY: live array.
        Array::op("reduce", |res, s| unsafe { f(res, t.raw(), axis as c_int, keepdim, s) })
    }

    /// Bias fused into the GEMM epilogue (`addmm`: one rounding of
    /// `x W^T + b`, as cuBLAS/PyTorch `nn.Linear`), not a separate add.
    fn linear(x: &Array, w: &Array, b: Option<&Array>) -> Result<Array> {
        let wt = Self::permute(w, &[1, 0])?;
        let Some(b) = b else { return Self::matmul(x, &wt) };
        let (sx, sw) = (x.shape(), w.shape());
        if sx.len() < 2 || sw.len() != 2 || sx[sx.len() - 1] != sw[1] || b.shape() != [sw[0]] {
            return Err(err(format!("linear x {sx:?}, w {sw:?}, b {:?}", b.shape())));
        }
        if x.dtype() != w.dtype() || b.dtype() != x.dtype() {
            return Err(err(format!("linear dtypes {} / {} / {}", x.dtype(), w.dtype(), b.dtype())));
        }
        require_float("linear", x.dtype())?;
        // SAFETY: live arrays.
        Array::op("addmm", |res, s| unsafe { sys::mlx_addmm(res, b.raw(), x.raw(), wt.raw(), 1.0, 1.0, s) })
    }

    fn matmul(a: &Array, b: &Array) -> Result<Array> {
        let (sa, sb) = (a.shape(), b.shape());
        let (ra, rb) = (sa.len(), sb.len());
        if ra < 2 || rb < 2 || sa[ra - 1] != sb[rb - 2] || a.dtype() != b.dtype() {
            return Err(err(format!("matmul {sa:?}/{} @ {sb:?}/{}", a.dtype(), b.dtype())));
        }
        require_float("matmul", a.dtype())?;
        binary_raw(sys::mlx_matmul, a, b, "matmul")
    }

    fn gather(table: &Array, ids: &Array) -> Result<Array> {
        if table.shape().len() != 2 {
            return Err(err(format!("gather table must be rank 2, got {:?}", table.shape())));
        }
        if ids.dtype().is_float() {
            return Err(err(format!("gather ids must be integers, got {}", ids.dtype())));
        }
        // SAFETY: live arrays.
        Array::op("take", |res, s| unsafe { sys::mlx_take_axis(res, table.raw(), ids.raw(), 0, s) })
    }

    fn softmax(t: &Array, axis: usize) -> Result<Array> {
        require_float("softmax", t.dtype())?;
        if axis >= t.shape().len() {
            return Err(err(format!("softmax axis {axis} of {:?}", t.shape())));
        }
        // SAFETY: live array; `precise` accumulates half types in f32.
        Array::op("softmax", |res, s| unsafe { sys::mlx_softmax_axis(res, t.raw(), axis as c_int, true, s) })
    }

    fn glu(act: UnaryOp, gate: &Array, up: &Array) -> Result<Array> {
        match fused::glu(act, gate, up) {
            Some(r) => r,
            None => Self::binary(BinaryOp::Mul, &Self::unary(act, gate)?, up),
        }
    }

    fn rope(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
        match fused::rope(x, cos, sin) {
            Some(r) => r,
            None => archon_core::backend::rope_composed::<Self>(x, cos, sin),
        }
    }

    fn rms_norm(x: &Array, w: &Array, eps: f32) -> Result<Array> {
        let dt = x.dtype();
        require_float("rms_norm", dt)?;
        let d = x.shape().last().copied().unwrap_or(0);
        if w.shape() != [d] {
            return Err(Error::shape(format!("rms_norm weight {:?} for {:?}", w.shape(), x.shape())));
        }
        let w = astype(w, dt)?;
        // SAFETY: live arrays.
        Array::op("rms_norm", |res, s| unsafe { sys::mlx_fast_rms_norm(res, x.raw(), w.raw(), eps, s) })
    }

    fn add_rms_norm(x: &Array, r: &Array, w: &Array, eps: f32) -> Result<(Array, Array)> {
        match fused::add_rms_norm(x, r, w, eps) {
            Some(out) => out,
            None => {
                let s = Self::binary(BinaryOp::Add, x, r)?;
                let n = Self::rms_norm(&s, w, eps)?;
                Ok((s, n))
            }
        }
    }

    fn rms_norm_rope(x: &Array, w: &Array, eps: f32, cos: &Array, sin: &Array) -> Result<Array> {
        match fused::rms_norm_rope(x, w, eps, cos, sin) {
            Some(out) => out,
            None => Self::rope(&Self::rms_norm(x, w, eps)?, cos, sin),
        }
    }

    fn layer_norm(x: &Array, w: Option<&Array>, b: Option<&Array>, eps: f32) -> Result<Array> {
        let dt = x.dtype();
        require_float("layer_norm", dt)?;
        let d = x.shape().last().copied().unwrap_or(0);
        let prep = |p: Option<&Array>| -> Result<Option<Array>> {
            p.map(|p| {
                if p.shape() != [d] {
                    return Err(Error::shape(format!("layer_norm param {:?} for {:?}", p.shape(), x.shape())));
                }
                astype(p, dt)
            })
            .transpose()
        };
        let (w, b) = (prep(w)?, prep(b)?);
        let (wr, br) =
            (w.as_ref().map_or_else(Array::none, Array::raw), b.as_ref().map_or_else(Array::none, Array::raw));
        // SAFETY: live arrays; absent params use the null handle.
        Array::op("layer_norm", |res, s| unsafe { sys::mlx_fast_layer_norm(res, x.raw(), wr, br, eps, s) })
    }

    fn sdpa(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask<'_>) -> Result<Array> {
        let (qs, ks, vs) = (q.shape(), k.shape(), v.shape());
        let (&[b, hq, l, d], &[bk, hkv, s, dk]) = (&qs[..], &ks[..]) else {
            return Err(Error::shape(format!("sdpa q {qs:?} / k {ks:?} must be rank 4")));
        };
        if bk != b || dk != d || vs != ks || hkv == 0 || hq % hkv != 0 {
            return Err(Error::shape(format!("sdpa q {qs:?}, k {ks:?}, v {vs:?}")));
        }
        if q.dtype() != k.dtype() || q.dtype() != v.dtype() {
            return Err(err(format!("sdpa dtypes {} / {} / {}", q.dtype(), k.dtype(), v.dtype())));
        }
        require_float("sdpa", q.dtype())?;
        match mask {
            AttnMask::None => sdpa_raw(q, k, v, scale, false, None),
            AttnMask::Causal => {
                if s < l {
                    return Err(Error::shape(format!("causal mask needs S >= L (L={l}, S={s})")));
                }
                sdpa_raw(q, k, v, scale, true, None)
            }
            AttnMask::Segments(cu) => {
                let valid =
                    l == s && cu.first() == Some(&0) && cu.last() == Some(&l) && cu.windows(2).all(|w| w[0] <= w[1]);
                if !valid {
                    return Err(Error::shape(format!("segment mask {cu:?} does not cover L={l}, S={s}")));
                }
                let segs: Vec<(usize, usize)> = cu.windows(2).map(|w| (w[0], w[1])).filter(|(a, b)| a < b).collect();
                if segs.len() <= 1 {
                    return sdpa_raw(q, k, v, scale, false, None);
                }
                if segs.len() <= SEGMENT_LOOP_MAX {
                    let outs = segs
                        .iter()
                        .map(|&(a, e)| {
                            let sl = |t: &Array| Self::slice(t, 2, a, e);
                            sdpa_raw(&sl(q)?, &sl(k)?, &sl(v)?, scale, false, None)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    return Self::concat(&outs.iter().collect::<Vec<_>>(), 2);
                }
                let mut m = vec![0u8; l * s];
                for &(a, e) in &segs {
                    for i in a..e {
                        m[i * s + a..i * s + e].fill(1);
                    }
                }
                let mask = Self::from_host(HostData::Raw { dtype: DType::Bool, bytes: &m }, &[l, s])?;
                sdpa_raw(q, k, v, scale, false, Some(&mask))
            }
        }
    }

    fn sdpa_backward(
        q: &Array,
        k: &Array,
        v: &Array,
        o: &Array,
        g: &Array,
        scale: f32,
        mask: AttnMask<'_>,
    ) -> Result<[Array; 3]> {
        attention::check_sdpa_backward::<Self>(q, k, v, o, g, mask)?;
        let dt = q.dtype();
        let fused = dt.is_float() && [k, v, g].iter().all(|t| t.dtype() == dt);
        match mask {
            AttnMask::None | AttnMask::Causal if fused => {
                sdpa_vjp::sdpa_vjp(q, k, v, g, scale, mask == AttnMask::Causal)
            }
            _ => attention::sdpa_backward_composed::<Self>(q, k, v, o, g, scale, mask),
        }
    }

    fn scatter_rows(dst: &Array, idx: &Array, src: &Array) -> Result<Array> {
        paged::scatter_rows(dst, idx, src)
    }

    fn paged_attention(q: &Array, k_pool: &Array, v_pool: &Array, meta: &PagedMeta<Self>, scale: f32) -> Result<Array> {
        paged::paged_attention(q, k_pool, v_pool, meta, scale)
    }

    fn dequantize(w: &Array, scales: &Array, biases: &Array, spec: QuantSpec) -> Result<Array> {
        let (ws, ss) = (w.shape(), scales.shape());
        let k = spec.check((&ws, w.dtype()), (&ss, scales.dtype()), (&biases.shape(), biases.dtype()))?;
        let lead = &ws[..ws.len() - 1];
        let rows = numel(lead);
        let flat = |t: &Array, cols: usize| Self::reshape(t, &[rows, cols]);
        let g = ss[ss.len() - 1];
        let out = dequantize_2d(&flat(w, ws[ws.len() - 1])?, &flat(scales, g)?, &flat(biases, g)?, spec)?;
        Self::reshape(&out, &[lead, &[k]].concat())
    }

    fn quantized_matmul(x: &Array, w: &Array, scales: &Array, biases: &Array, spec: QuantSpec) -> Result<Array> {
        let (ws, ss) = (w.shape(), scales.shape());
        let k = spec.check((&ws, w.dtype()), (&ss, scales.dtype()), (&biases.shape(), biases.dtype()))?;
        if ws.len() != 2 || x.shape().last() != Some(&k) || x.dtype() != scales.dtype() {
            return Err(err(format!(
                "quantized_matmul x {:?}/{} w {ws:?} (K={k}) scales {}",
                x.shape(),
                x.dtype(),
                scales.dtype()
            )));
        }
        qmm(x, w, scales, biases, spec, true)
    }

    /// `g @ dequantize(w)`. Few rows (decode-like) use MLX's
    /// `quantized_matmul(transpose = false)`; from [`QMM_REV_DENSE_ROWS`] the
    /// dense bf16 matmul on a transient dequantized weight is faster (M5:
    /// 9.2 vs 11.6 ms at 4096 x 9728 x 2560).
    fn quantized_matmul_rev(g: &Array, w: &Array, scales: &Array, biases: &Array, spec: QuantSpec) -> Result<Array> {
        let (ws, ss) = (w.shape(), scales.shape());
        let k = spec.check((&ws, w.dtype()), (&ss, scales.dtype()), (&biases.shape(), biases.dtype()))?;
        if ws.len() != 2 || g.shape().last() != Some(&ws[0]) || g.dtype() != scales.dtype() {
            return Err(err(format!(
                "quantized_matmul_rev g {:?}/{} w {ws:?} (K={k}) scales {}",
                g.shape(),
                g.dtype(),
                scales.dtype()
            )));
        }
        if numel(&g.shape()) / ws[0] >= QMM_REV_DENSE_ROWS {
            return Self::matmul(g, &dequantize_2d(w, scales, biases, spec)?);
        }
        qmm(g, w, scales, biases, spec, false)
    }

    fn quantized_gather(w: &Array, scales: &Array, biases: &Array, ids: &Array, spec: QuantSpec) -> Result<Array> {
        let g = |t: &Array| Self::gather(t, ids);
        Self::dequantize(&g(w)?, &g(scales)?, &g(biases)?, spec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_errors() {
        let t = Mlx::from_host(HostData::F32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), &[2, 3]).unwrap();
        assert_eq!(Mlx::shape(&t), vec![2, 3]);
        let p = Mlx::permute(&t, &[1, 0]).unwrap();
        assert_eq!(Mlx::to_host_f32(&p).unwrap(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        let e = Mlx::matmul(&t, &t).unwrap_err().to_string();
        assert!(e.contains("matmul"), "{e}");
        // An error raised inside MLX itself comes back as Error::Backend.
        let bad = Mlx::from_host(HostData::F32(&[1.0; 6]), &[3, 2]).unwrap();
        let e = binary_raw(sys::mlx_add, &t, &bad, "add").unwrap_err().to_string();
        assert!(e.starts_with("mlx backend: add:") && e.contains("broadcast"), "{e}");
    }

    #[test]
    fn unaligned_raw_bf16() {
        let vals = [1.5f32, -2.0, 0.25];
        let mut buf = vec![0u8];
        for v in vals {
            buf.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let t = Mlx::from_host(HostData::Raw { dtype: DType::BF16, bytes: &buf[1..] }, &[3]).unwrap();
        assert_eq!(Mlx::dtype(&t), DType::BF16);
        assert_eq!(Mlx::to_host_f32(&t).unwrap(), vals);
    }

    #[test]
    fn device_probe() {
        assert!(metal_available());
        let info = device_info().unwrap();
        assert!(info.architecture.starts_with("applegpu_g"), "{info:?}");
        assert!(info.memory_size > 0 && info.max_recommended_working_set_size > 0);
        let m = memory_stats().unwrap();
        assert!(m.peak >= m.active);
    }
}
