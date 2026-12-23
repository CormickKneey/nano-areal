//! Backend-generic tensor handle with method syntax for model code.

use std::fmt;

use crate::attention::PagedMeta;
use crate::backend::{AttnMask, Backend, BinaryOp, ReduceOp, UnaryOp};
use crate::host::HostData;
use crate::quant::QuantSpec;
use crate::shape::axis as resolve_axis;
use crate::{DType, Error, Result};

pub struct Tensor<B: Backend> {
    inner: B::Tensor,
}

impl<B: Backend> Clone for Tensor<B> {
    fn clone(&self) -> Self {
        Self { inner: self.inner.clone() }
    }
}

impl<B: Backend> fmt::Debug for Tensor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor<{}>({:?}, {})", B::NAME, self.shape(), self.dtype())
    }
}

macro_rules! unary_methods {
    ($($name:ident => $op:ident),* $(,)?) => {
        $(pub fn $name(&self) -> Result<Self> { self.unary(UnaryOp::$op) })*
    };
}

macro_rules! binary_methods {
    ($($name:ident => $op:ident),* $(,)?) => {
        $(pub fn $name(&self, rhs: &Self) -> Result<Self> { self.binary(BinaryOp::$op, rhs) })*
    };
}

impl<B: Backend> Tensor<B> {
    pub fn from_inner(inner: B::Tensor) -> Self {
        Self { inner }
    }
    pub fn inner(&self) -> &B::Tensor {
        &self.inner
    }
    pub fn into_inner(self) -> B::Tensor {
        self.inner
    }

    // ---- construction / readback -------------------------------------------

    pub fn from_host(data: HostData<'_>, shape: &[usize]) -> Result<Self> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(Error::shape(format!("shape {shape:?} needs {n} values, got {}", data.len())));
        }
        B::from_host(data, shape).map(Self::from_inner)
    }
    pub fn from_f32(data: &[f32], shape: &[usize]) -> Result<Self> {
        Self::from_host(HostData::F32(data), shape)
    }
    pub fn from_i32(data: &[i32], shape: &[usize]) -> Result<Self> {
        Self::from_host(HostData::I32(data), shape)
    }
    pub fn from_u32(data: &[u32], shape: &[usize]) -> Result<Self> {
        Self::from_host(HostData::U32(data), shape)
    }
    pub fn full(shape: &[usize], value: f64, dtype: DType) -> Result<Self> {
        B::full(shape, value, dtype).map(Self::from_inner)
    }
    pub fn zeros(shape: &[usize], dtype: DType) -> Result<Self> {
        Self::full(shape, 0.0, dtype)
    }
    pub fn scalar(value: f64, dtype: DType) -> Result<Self> {
        Self::full(&[], value, dtype)
    }
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        B::to_host_f32(&self.inner)
    }
    pub fn to_vec_i32(&self) -> Result<Vec<i32>> {
        B::to_host_i32(&self.inner)
    }
    pub fn eval(&self) -> Result<()> {
        B::eval(&[&self.inner])
    }

    /// See [`Backend::async_eval`].
    pub fn async_eval(&self) -> Result<()> {
        B::async_eval(&[&self.inner])
    }

    pub fn shape(&self) -> Vec<usize> {
        B::shape(&self.inner)
    }
    pub fn dtype(&self) -> DType {
        B::dtype(&self.inner)
    }
    pub fn rank(&self) -> usize {
        self.shape().len()
    }
    pub fn dim(&self, axis: isize) -> Result<usize> {
        let s = self.shape();
        Ok(s[resolve_axis(s.len(), axis)?])
    }
    pub fn numel(&self) -> usize {
        self.shape().iter().product()
    }
    fn axis(&self, axis: isize) -> Result<usize> {
        resolve_axis(self.rank(), axis)
    }

    // ---- layout -----------------------------------------------------------------

    pub fn cast(&self, dtype: DType) -> Result<Self> {
        if self.dtype() == dtype {
            return Ok(self.clone());
        }
        B::cast(&self.inner, dtype).map(Self::from_inner)
    }
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        let n: usize = shape.iter().product();
        if n != self.numel() {
            return Err(Error::shape(format!("cannot reshape {:?} to {shape:?}", self.shape())));
        }
        B::reshape(&self.inner, shape).map(Self::from_inner)
    }
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        let mut seen = vec![false; self.rank()];
        if axes.len() != self.rank() || axes.iter().any(|&a| a >= seen.len() || std::mem::replace(&mut seen[a], true)) {
            return Err(Error::shape(format!("bad permutation {axes:?} for {:?}", self.shape())));
        }
        B::permute(&self.inner, axes).map(Self::from_inner)
    }
    /// Swap two axes.
    pub fn transpose(&self, a: isize, b: isize) -> Result<Self> {
        let (a, b) = (self.axis(a)?, self.axis(b)?);
        let mut axes: Vec<usize> = (0..self.rank()).collect();
        axes.swap(a, b);
        self.permute(&axes)
    }
    pub fn slice(&self, axis: isize, start: usize, end: usize) -> Result<Self> {
        let ax = self.axis(axis)?;
        let dim = self.shape()[ax];
        if start > end || end > dim {
            return Err(Error::shape(format!("slice {start}..{end} out of range for dim {dim}")));
        }
        B::slice(&self.inner, ax, start, end).map(Self::from_inner)
    }
    pub fn concat(ts: &[&Self], axis: isize) -> Result<Self> {
        let first = ts.first().ok_or_else(|| Error::shape("concat of zero tensors"))?;
        let ax = first.axis(axis)?;
        if ts.len() == 1 {
            return Ok((*first).clone());
        }
        let inner: Vec<&B::Tensor> = ts.iter().map(|t| &t.inner).collect();
        B::concat(&inner, ax).map(Self::from_inner)
    }
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        B::broadcast_to(&self.inner, shape).map(Self::from_inner)
    }

    // ---- elementwise ----------------------------------------------------------

    pub fn unary(&self, op: UnaryOp) -> Result<Self> {
        B::unary(op, &self.inner).map(Self::from_inner)
    }
    pub fn binary(&self, op: BinaryOp, rhs: &Self) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::DType(format!("{op:?}: {} vs {}", self.dtype(), rhs.dtype())));
        }
        B::binary(op, &self.inner, &rhs.inner).map(Self::from_inner)
    }

    unary_methods!(
        neg => Neg, exp => Exp, log => Log, sqrt => Sqrt, rsqrt => Rsqrt, square => Square,
        abs => Abs, tanh => Tanh, sigmoid => Sigmoid, silu => Silu, gelu_tanh => GeluTanh,
        gelu_erf => GeluErf, sin => Sin, cos => Cos,
    );
    binary_methods!(
        add => Add, sub => Sub, mul => Mul, div => Div, maximum => Maximum, minimum => Minimum,
    );

    pub fn add_scalar(&self, v: f64) -> Result<Self> {
        self.add(&Self::scalar(v, self.dtype())?)
    }
    pub fn mul_scalar(&self, v: f64) -> Result<Self> {
        self.mul(&Self::scalar(v, self.dtype())?)
    }

    // ---- reductions ---------------------------------------------------------------

    pub fn reduce(&self, op: ReduceOp, axis: isize, keepdim: bool) -> Result<Self> {
        B::reduce(op, &self.inner, self.axis(axis)?, keepdim).map(Self::from_inner)
    }
    pub fn sum(&self, axis: isize, keepdim: bool) -> Result<Self> {
        self.reduce(ReduceOp::Sum, axis, keepdim)
    }
    pub fn mean(&self, axis: isize, keepdim: bool) -> Result<Self> {
        self.reduce(ReduceOp::Mean, axis, keepdim)
    }
    pub fn max(&self, axis: isize, keepdim: bool) -> Result<Self> {
        self.reduce(ReduceOp::Max, axis, keepdim)
    }
    pub fn softmax(&self, axis: isize) -> Result<Self> {
        B::softmax(&self.inner, self.axis(axis)?).map(Self::from_inner)
    }

    // ---- linear algebra / nn -------------------------------------------------------

    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        let (a, b) = (self.shape(), rhs.shape());
        if a.len() < 2 || b.len() < 2 || a[a.len() - 1] != b[b.len() - 2] {
            return Err(Error::shape(format!("matmul {a:?} @ {b:?}")));
        }
        B::matmul(&self.inner, &rhs.inner).map(Self::from_inner)
    }
    /// Row gather (embedding lookup): `self (V, D)`, `ids (..)` -> `(.., D)`.
    pub fn gather(&self, ids: &Self) -> Result<Self> {
        if self.rank() != 2 || ids.dtype().is_float() {
            return Err(Error::shape(format!("gather table {:?} ids {}", self.shape(), ids.dtype())));
        }
        B::gather(&self.inner, &ids.inner).map(Self::from_inner)
    }
    /// `self (.., in) @ w(out, in)^T + b`.
    pub fn linear(&self, w: &Self, b: Option<&Self>) -> Result<Self> {
        let (x, ws) = (self.shape(), w.shape());
        if ws.len() != 2 || x.last() != ws.last() {
            return Err(Error::shape(format!("linear x {x:?} w {ws:?}")));
        }
        B::linear(&self.inner, &w.inner, b.map(|b| &b.inner)).map(Self::from_inner)
    }
    pub fn rms_norm(&self, w: &Self, eps: f32) -> Result<Self> {
        B::rms_norm(&self.inner, &w.inner, eps).map(Self::from_inner)
    }
    /// `(self + r, rms_norm(self + r))`; see [`Backend::add_rms_norm`].
    pub fn add_rms_norm(&self, r: &Self, w: &Self, eps: f32) -> Result<(Self, Self)> {
        let (s, n) = B::add_rms_norm(&self.inner, &r.inner, &w.inner, eps)?;
        Ok((Self::from_inner(s), Self::from_inner(n)))
    }
    /// `rope(rms_norm(self))`; see [`Backend::rms_norm_rope`].
    pub fn rms_norm_rope(&self, w: &Self, eps: f32, cos: &Self, sin: &Self) -> Result<Self> {
        B::rms_norm_rope(&self.inner, &w.inner, eps, &cos.inner, &sin.inner).map(Self::from_inner)
    }
    pub fn layer_norm(&self, w: Option<&Self>, b: Option<&Self>, eps: f32) -> Result<Self> {
        B::layer_norm(&self.inner, w.map(|w| &w.inner), b.map(|b| &b.inner), eps).map(Self::from_inner)
    }
    pub fn rope(&self, cos: &Self, sin: &Self) -> Result<Self> {
        B::rope(&self.inner, &cos.inner, &sin.inner).map(Self::from_inner)
    }
    /// `act(self) * up`; see [`Backend::glu`].
    pub fn glu(&self, act: UnaryOp, up: &Self) -> Result<Self> {
        B::glu(act, &self.inner, &up.inner).map(Self::from_inner)
    }

    // ---- quantized weights ------------------------------------------------------------

    /// Unpack `self (.., Kp)` (u32 codes); see [`Backend::dequantize`].
    pub fn dequantize(&self, scales: &Self, biases: &Self, spec: QuantSpec) -> Result<Self> {
        check_quant(self, scales, biases, spec)?;
        B::dequantize(&self.inner, &scales.inner, &biases.inner, spec).map(Self::from_inner)
    }
    /// `self (.., K) @ dequantize(w (N, Kp))^T`; see [`Backend::quantized_matmul`].
    pub fn quantized_matmul(&self, w: &Self, scales: &Self, biases: &Self, spec: QuantSpec) -> Result<Self> {
        let k = check_quant(w, scales, biases, spec)?;
        if w.rank() != 2 || self.shape().last() != Some(&k) || self.dtype() != scales.dtype() {
            return Err(Error::shape(format!(
                "quantized_matmul x {:?}/{} w {:?} (K={k}) scales {}",
                self.shape(),
                self.dtype(),
                w.shape(),
                scales.dtype()
            )));
        }
        B::quantized_matmul(&self.inner, &w.inner, &scales.inner, &biases.inner, spec).map(Self::from_inner)
    }
    /// `self (.., N) @ dequantize(w (N, Kp))`; see [`Backend::quantized_matmul_rev`].
    pub fn quantized_matmul_rev(&self, w: &Self, scales: &Self, biases: &Self, spec: QuantSpec) -> Result<Self> {
        let k = check_quant(w, scales, biases, spec)?;
        if w.rank() != 2 || self.shape().last() != Some(&w.shape()[0]) || self.dtype() != scales.dtype() {
            return Err(Error::shape(format!(
                "quantized_matmul_rev g {:?}/{} w {:?} (K={k}) scales {}",
                self.shape(),
                self.dtype(),
                w.shape(),
                scales.dtype()
            )));
        }
        B::quantized_matmul_rev(&self.inner, &w.inner, &scales.inner, &biases.inner, spec).map(Self::from_inner)
    }
    /// Quantized embedding lookup: `self (V, Kp)`, `ids (..)` -> `(.., K)`.
    pub fn quantized_gather(&self, scales: &Self, biases: &Self, ids: &Self, spec: QuantSpec) -> Result<Self> {
        check_quant(self, scales, biases, spec)?;
        if self.rank() != 2 || ids.dtype().is_float() {
            return Err(Error::shape(format!("quantized_gather table {:?} ids {}", self.shape(), ids.dtype())));
        }
        B::quantized_gather(&self.inner, &scales.inner, &biases.inner, &ids.inner, spec).map(Self::from_inner)
    }

    // ---- paged KV ---------------------------------------------------------------------

    /// `self (N, ..)` with rows `idx (T,)` replaced by `src (T, ..)`; see
    /// [`Backend::scatter_rows`].
    pub fn scatter_rows(&self, idx: &Self, src: &Self) -> Result<Self> {
        crate::attention::check_scatter(
            &self.shape(),
            self.dtype(),
            &idx.shape(),
            idx.dtype(),
            &src.shape(),
            src.dtype(),
        )?;
        B::scatter_rows(&self.inner, &idx.inner, &src.inner).map(Self::from_inner)
    }
}

/// Validate packed operands `(w, scales, biases)`; returns the logical `K`.
fn check_quant<B: Backend>(w: &Tensor<B>, scales: &Tensor<B>, biases: &Tensor<B>, spec: QuantSpec) -> Result<usize> {
    let (ws, ss, bs) = (w.shape(), scales.shape(), biases.shape());
    spec.check((&ws, w.dtype()), (&ss, scales.dtype()), (&bs, biases.dtype()))
}

/// Scaled dot-product attention; see [`Backend::sdpa`].
pub fn sdpa<B: Backend>(
    q: &Tensor<B>,
    k: &Tensor<B>,
    v: &Tensor<B>,
    scale: f32,
    mask: AttnMask<'_>,
) -> Result<Tensor<B>> {
    B::sdpa(q.inner(), k.inner(), v.inner(), scale, mask).map(Tensor::from_inner)
}

/// Causal attention of a packed step over paged pools; see
/// [`Backend::paged_attention`].
pub fn paged_attention<B: Backend>(
    q: &Tensor<B>,
    k_pool: &Tensor<B>,
    v_pool: &Tensor<B>,
    meta: &PagedMeta<B>,
    scale: f32,
) -> Result<Tensor<B>> {
    meta.check(q.inner(), k_pool.inner(), v_pool.inner())?;
    B::paged_attention(q.inner(), k_pool.inner(), v_pool.inner(), meta, scale).map(Tensor::from_inner)
}
