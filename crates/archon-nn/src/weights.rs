use std::fmt::Display;
use std::marker::PhantomData;

use archon_core::{Backend, Canonical, DType, Error, Result, Tensor, WeightNaming, WeightSource};

/// Prefix-scoped view over a [`WeightSource`] (a "VarBuilder").
/// Paths are canonical (HF) names, resolved through a [`WeightNaming`]
/// dialect; floating tensors are cast to the compute dtype on load.
pub struct Weights<'a, B: Backend> {
    src: &'a dyn WeightSource,
    naming: &'a dyn WeightNaming,
    prefix: String,
    dtype: DType,
    _b: PhantomData<B>,
}

impl<B: Backend> Clone for Weights<'_, B> {
    fn clone(&self) -> Self {
        Self { src: self.src, naming: self.naming, prefix: self.prefix.clone(), dtype: self.dtype, _b: PhantomData }
    }
}

impl<'a, B: Backend> Weights<'a, B> {
    pub fn new(src: &'a dyn WeightSource, dtype: DType) -> Self {
        Self { src, naming: &Canonical, prefix: String::new(), dtype, _b: PhantomData }
    }

    /// Resolve canonical paths through checkpoint dialect `naming`.
    pub fn with_naming(self, naming: &'a dyn WeightNaming) -> Self {
        Self { naming, ..self }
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
        self.src.contains(&self.naming.stored(&self.path(name)))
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
        let stored = self.naming.stored(path);
        let ctx = |e: Error| match stored.as_ref() {
            s if s == path => Error::weights(format!("{path}: {e}")),
            s => Error::weights(format!("{path} (stored as {s}): {e}")),
        };
        let view = self.src.view(&stored).map_err(ctx)?;
        let mut t = Tensor::<B>::from_host(view.host(), view.shape).map_err(ctx)?;
        if let Some(perm) = self.naming.layout(path) {
            t = t.permute(perm).map_err(ctx)?;
        }
        if view.dtype.is_float() { t.cast(self.dtype) } else { Ok(t) }
    }
}
