use archon_core::{Backend, DType, Error, Result, Tensor};

use crate::Weights;

/// `y = x W^T + b` with `W (out, in)` (PyTorch layout).
#[derive(Clone, Debug)]
pub struct Linear<B: Backend> {
    w: Tensor<B>,
    b: Option<Tensor<B>>,
}

impl<B: Backend> Linear<B> {
    pub fn new(w: Tensor<B>, b: Option<Tensor<B>>) -> Self {
        Self { w, b }
    }

    pub fn load(vb: &Weights<'_, B>, in_dim: usize, out_dim: usize, bias: bool) -> Result<Self> {
        let w = vb.get("weight", &[out_dim, in_dim])?;
        let b = if bias { Some(vb.get("bias", &[out_dim])?) } else { None };
        Ok(Self { w, b })
    }

    pub fn weight(&self) -> &Tensor<B> {
        &self.w
    }

    pub fn out_dim(&self) -> usize {
        self.w.shape()[0]
    }

    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        x.linear(&self.w, self.b.as_ref())
    }
}

#[derive(Clone, Debug)]
pub struct RmsNorm<B: Backend> {
    w: Tensor<B>,
    eps: f32,
}

impl<B: Backend> RmsNorm<B> {
    pub fn load(vb: &Weights<'_, B>, dim: usize, eps: f32) -> Result<Self> {
        Ok(Self { w: vb.get("weight", &[dim])?, eps })
    }

    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        x.rms_norm(&self.w, self.eps)
    }
}

#[derive(Clone, Debug)]
pub struct LayerNorm<B: Backend> {
    w: Tensor<B>,
    b: Tensor<B>,
    eps: f32,
}

impl<B: Backend> LayerNorm<B> {
    pub fn load(vb: &Weights<'_, B>, dim: usize, eps: f32) -> Result<Self> {
        Ok(Self { w: vb.get("weight", &[dim])?, b: vb.get("bias", &[dim])?, eps })
    }

    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        x.layer_norm(Some(&self.w), Some(&self.b), self.eps)
    }
}

#[derive(Clone, Debug)]
pub struct Embedding<B: Backend> {
    table: Tensor<B>,
}

impl<B: Backend> Embedding<B> {
    pub fn load(vb: &Weights<'_, B>, vocab: usize, dim: usize) -> Result<Self> {
        Ok(Self { table: vb.get("weight", &[vocab, dim])? })
    }

    pub fn table(&self) -> &Tensor<B> {
        &self.table
    }

    /// `ids (..)` -> `(.., dim)`.
    pub fn forward(&self, ids: &[u32]) -> Result<Tensor<B>> {
        let ids = Tensor::<B>::from_u32(ids, &[ids.len()])?;
        self.table.gather(&ids)
    }

    /// Tied output head: `x @ table^T`.
    pub fn as_linear(&self) -> Linear<B> {
        Linear::new(self.table.clone(), None)
    }
}

/// HF `hidden_act` names used by the supported families.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    GeluTanh,
    GeluErf,
}

impl Activation {
    pub fn from_hf(name: &str) -> Result<Self> {
        Ok(match name {
            "silu" | "swish" => Activation::Silu,
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => Activation::GeluTanh,
            "gelu" => Activation::GeluErf,
            other => return Err(Error::config(format!("unsupported activation {other}"))),
        })
    }

    pub fn apply<B: Backend>(self, x: &Tensor<B>) -> Result<Tensor<B>> {
        match self {
            Activation::Silu => x.silu(),
            Activation::GeluTanh => x.gelu_tanh(),
            Activation::GeluErf => x.gelu_erf(),
        }
    }
}

/// Rotate-half cos/sin tables `(rows, 2*half)` from host angles `(rows, half)`
/// (row-major), duplicated as `[a, a]` like HF `cat((freqs, freqs), -1)`.
/// Angles are f32 because HF computes `position * inv_freq` and cos/sin in f32.
pub fn rope_tables<B: Backend>(
    angles: &[f32],
    rows: usize,
    half: usize,
    dtype: DType,
) -> Result<(Tensor<B>, Tensor<B>)> {
    if angles.len() != rows * half || half == 0 {
        return Err(Error::shape(format!("rope angles {} != {rows}x{half}", angles.len())));
    }
    let mut cos = Vec::with_capacity(rows * half * 2);
    let mut sin = Vec::with_capacity(rows * half * 2);
    for r in angles.chunks_exact(half) {
        for _ in 0..2 {
            cos.extend(r.iter().map(|a| a.cos()));
            sin.extend(r.iter().map(|a| a.sin()));
        }
    }
    let cos = Tensor::<B>::from_f32(&cos, &[rows, 2 * half])?.cast(dtype)?;
    let sin = Tensor::<B>::from_f32(&sin, &[rows, 2 * half])?.cast(dtype)?;
    Ok((cos, sin))
}
