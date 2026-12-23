use std::marker::PhantomData;

use archon_core::{Backend, BinaryOp, DType, HostData, ReduceOp, Result, UnaryOp};

/// `B` with only its primitives: every fused operator (`softmax`, `linear`,
/// `rms_norm`, `layer_norm`, `rope`, `sdpa`) falls back to the default
/// composition in `archon_core::Backend`. Running the suites on `Composed<B>`
/// checks those compositions on `B`'s primitives, independently of any fast
/// kernels `B` overrides them with.
#[derive(Debug)]
pub struct Composed<B>(PhantomData<B>);

impl<B> Clone for Composed<B> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<B> Copy for Composed<B> {}
impl<B> Default for Composed<B> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<B: Backend> Backend for Composed<B> {
    type Tensor = B::Tensor;
    const NAME: &'static str = "composed";

    fn from_host(data: HostData<'_>, shape: &[usize]) -> Result<Self::Tensor> {
        B::from_host(data, shape)
    }
    fn to_host_f32(t: &Self::Tensor) -> Result<Vec<f32>> {
        B::to_host_f32(t)
    }
    fn to_host_i32(t: &Self::Tensor) -> Result<Vec<i32>> {
        B::to_host_i32(t)
    }
    fn shape(t: &Self::Tensor) -> Vec<usize> {
        B::shape(t)
    }
    fn dtype(t: &Self::Tensor) -> DType {
        B::dtype(t)
    }
    fn full(shape: &[usize], value: f64, dtype: DType) -> Result<Self::Tensor> {
        B::full(shape, value, dtype)
    }
    fn eval(ts: &[&Self::Tensor]) -> Result<()> {
        B::eval(ts)
    }
    fn async_eval(ts: &[&Self::Tensor]) -> Result<()> {
        B::async_eval(ts)
    }
    fn cast(t: &Self::Tensor, dtype: DType) -> Result<Self::Tensor> {
        B::cast(t, dtype)
    }
    fn reshape(t: &Self::Tensor, shape: &[usize]) -> Result<Self::Tensor> {
        B::reshape(t, shape)
    }
    fn permute(t: &Self::Tensor, axes: &[usize]) -> Result<Self::Tensor> {
        B::permute(t, axes)
    }
    fn slice(t: &Self::Tensor, axis: usize, start: usize, end: usize) -> Result<Self::Tensor> {
        B::slice(t, axis, start, end)
    }
    fn concat(ts: &[&Self::Tensor], axis: usize) -> Result<Self::Tensor> {
        B::concat(ts, axis)
    }
    fn broadcast_to(t: &Self::Tensor, shape: &[usize]) -> Result<Self::Tensor> {
        B::broadcast_to(t, shape)
    }
    fn unary(op: UnaryOp, t: &Self::Tensor) -> Result<Self::Tensor> {
        B::unary(op, t)
    }
    fn binary(op: BinaryOp, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor> {
        B::binary(op, a, b)
    }
    fn reduce(op: ReduceOp, t: &Self::Tensor, axis: usize, keepdim: bool) -> Result<Self::Tensor> {
        B::reduce(op, t, axis, keepdim)
    }
    fn matmul(a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor> {
        B::matmul(a, b)
    }
    fn gather(table: &Self::Tensor, ids: &Self::Tensor) -> Result<Self::Tensor> {
        B::gather(table, ids)
    }
}
