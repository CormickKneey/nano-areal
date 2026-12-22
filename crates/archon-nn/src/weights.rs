use std::fmt::Display;
use std::marker::PhantomData;

use archon_core::{Backend, DType, Error, Result, Tensor, WeightSource};

/// Prefix-scoped view over a [`WeightSource`] (a "VarBuilder").
/// Floating tensors are cast to the compute dtype on load.
pub struct Weights<'a, B: Backend> {
    src: &'a dyn WeightSource,
    prefix: String,
    dtype: DType,
    _b: PhantomData<B>,
}

impl<B: Backend> Clone for Weights<'_, B> {
    fn clone(&self) -> Self {
        Self { src: self.src, prefix: self.prefix.clone(), dtype: self.dtype, _b: PhantomData }
    }
}

impl<'a, B: Backend> Weights<'a, B> {
    pub fn new(src: &'a dyn WeightSource, dtype: DType) -> Self {
        Self { src, prefix: String::new(), dtype, _b: PhantomData }
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Push a path component: `vb.pp("layers").pp(3)` -> `layers.3.`.
    pub fn pp(&self, name: impl Display) -> Self {
        Self { prefix: self.path(name), ..self.clone() }
    }

    pub fn path(&self, name: impl Display) -> String {
        if self.prefix.is_empty() { name.to_string() } else { format!("{}.{name}", self.prefix) }
    }

    pub fn contains(&self, name: impl Display) -> bool {
        self.src.contains(&self.path(name))
    }

    /// Load `name`, require `shape`, cast floats to the compute dtype.
    pub fn get(&self, name: impl Display, shape: &[usize]) -> Result<Tensor<B>> {
        let path = self.path(name);
        let t = self.load(&path)?;
        if t.shape() != shape {
            return Err(Error::weights(format!("{path}: expected shape {shape:?}, found {:?}", t.shape())));
        }
        Ok(t)
    }

    /// Load `name` with whatever shape it has.
    pub fn get_any(&self, name: impl Display) -> Result<Tensor<B>> {
        self.load(&self.path(name))
    }

    fn load(&self, path: &str) -> Result<Tensor<B>> {
        let view = self.src.view(path)?;
        let t = Tensor::<B>::from_host(view.host(), view.shape).map_err(|e| Error::weights(format!("{path}: {e}")))?;
        if view.dtype.is_float() { t.cast(self.dtype) } else { Ok(t) }
    }
}
