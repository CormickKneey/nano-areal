use archon_core::{Adapter, Backend, DType, Error, QuantSpec, Result, Tensor, UnaryOp};

use crate::Weights;

/// An affine-quantized `(rows, cols)` matrix in MLX's layout: `weight` packs
/// `32 / bits` codes per u32 word along `cols`; `scales` / `biases` hold one
/// pair per group. The spec is inferred per tensor from the stored shapes, so
/// mixed-precision checkpoints load without per-layer configuration.
#[derive(Clone, Debug)]
pub struct QuantizedMatrix<B: Backend> {
    w: Tensor<B>,
    scales: Tensor<B>,
    biases: Tensor<B>,
    spec: QuantSpec,
}

impl<B: Backend> QuantizedMatrix<B> {
    pub fn load(vb: &Weights<'_, B>, rows: usize, cols: usize) -> Result<Self> {
        let name = vb.path("weight");
        if !vb.contains("biases") {
            return Err(Error::unsupported(format!("{name}: quantized without biases (only affine is supported)")));
        }
        let (w, scales, biases) = (vb.get_any("weight")?, vb.get_any("scales")?, vb.get_any("biases")?);
        let (ws, ss) = (w.shape(), scales.shape());
        if ws.len() != 2 || ss.len() != 2 || ws[0] != rows {
            return Err(Error::weights(format!("{name}: quantized {ws:?} / scales {ss:?} for ({rows}, {cols})")));
        }
        let spec = QuantSpec::infer(cols, ws[1], ss[1]).map_err(|e| Error::weights(format!("{name}: {e}")))?;
        spec.check((&ws, w.dtype()), (&ss, scales.dtype()), (&biases.shape(), biases.dtype()))
            .map_err(|e| Error::weights(format!("{name}: {e}")))?;
        Ok(Self { w, scales, biases, spec })
    }

    pub fn spec(&self) -> QuantSpec {
        self.spec
    }

    pub fn rows(&self) -> usize {
        self.w.shape()[0]
    }

    /// `x (.., cols)` -> `x W^T (.., rows)`.
    pub fn matmul_t(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        x.quantized_matmul(&self.w, &self.scales, &self.biases, self.spec)
    }

    /// Rows `ids` dequantized: `(.., cols)`.
    pub fn gather(&self, ids: &Tensor<B>) -> Result<Tensor<B>> {
        self.w.quantized_gather(&self.scales, &self.biases, ids, self.spec)
    }

    pub fn dequantize(&self) -> Result<Tensor<B>> {
        self.w.dequantize(&self.scales, &self.biases, self.spec)
    }
}

/// A `(rows, cols)` weight matrix, dense or quantized; detected on load by
/// the presence of `scales` next to `weight`.
#[derive(Clone, Debug)]
pub enum LinearWeight<B: Backend> {
    Dense(Tensor<B>),
    Quantized(QuantizedMatrix<B>),
}

impl<B: Backend> LinearWeight<B> {
    pub fn load(vb: &Weights<'_, B>, rows: usize, cols: usize) -> Result<Self> {
        if vb.contains("scales") {
            Ok(Self::Quantized(QuantizedMatrix::load(vb, rows, cols)?))
        } else {
            Ok(Self::Dense(vb.get("weight", &[rows, cols])?))
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Dense(w) => w.shape()[0],
            Self::Quantized(q) => q.rows(),
        }
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::Quantized(_))
    }
}

/// `y = x W^T + b` with `W (out, in)` (PyTorch layout), dense or quantized.
#[derive(Clone, Debug)]
pub struct Linear<B: Backend> {
    w: LinearWeight<B>,
    b: Option<Tensor<B>>,
}

impl<B: Backend> Linear<B> {
    pub fn new(w: Tensor<B>, b: Option<Tensor<B>>) -> Self {
        Self { w: LinearWeight::Dense(w), b }
    }

    pub fn load(vb: &Weights<'_, B>, in_dim: usize, out_dim: usize, bias: bool) -> Result<Self> {
        let w = LinearWeight::load(vb, out_dim, in_dim)?;
        let b = if bias { Some(vb.get("bias", &[out_dim])?) } else { None };
        Ok(Self { w, b })
    }

    pub fn weight(&self) -> &LinearWeight<B> {
        &self.w
    }

    pub fn out_dim(&self) -> usize {
        self.w.rows()
    }

    pub fn in_dim(&self) -> usize {
        match &self.w {
            LinearWeight::Dense(w) => w.shape()[1],
            LinearWeight::Quantized(q) => q.scales.shape()[1] * q.spec.group_size,
        }
    }

    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        match &self.w {
            LinearWeight::Dense(w) => x.linear(w, self.b.as_ref()),
            LinearWeight::Quantized(q) => match &self.b {
                None => q.matmul_t(x),
                Some(b) => q.matmul_t(x)?.add(b),
            },
        }
    }

    /// `forward(x) + adapter.delta(site, x)` (just `forward` without an
    /// adapter or when the site is not adapted).
    pub fn forward_with(&self, x: &Tensor<B>, adapter: Option<&dyn Adapter<B>>, site: usize) -> Result<Tensor<B>> {
        let y = self.forward(x)?;
        match adapter.map(|a| a.delta(site, x)).transpose()?.flatten() {
            Some(d) => y.add(&d),
            None => Ok(y),
        }
    }
}

/// Linears sharing an input (q/k/v, gate/up), run as one matmul when their
/// weights stack — all dense of one dtype, or all quantized with one spec —
/// and split back along the last axis. Each output column is the same dot
/// product either way, so fusing changes launch count, not results.
#[derive(Clone, Debug)]
pub struct FusedLinear<B: Backend> {
    stacked: Option<Linear<B>>,
    parts: Vec<Linear<B>>,
    sizes: Vec<usize>,
}

impl<B: Backend> FusedLinear<B> {
    pub fn new(parts: Vec<Linear<B>>) -> Result<Self> {
        let sizes = parts.iter().map(Linear::out_dim).collect();
        let stacked = Linear::stack(&parts)?;
        let parts = if stacked.is_some() { Vec::new() } else { parts };
        Ok(Self { stacked, parts, sizes })
    }

    /// Output sizes of the parts.
    pub fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    /// [`forward`](Self::forward) with part `j` adapted at site
    /// `first_site + j`.
    pub fn forward_with(
        &self,
        x: &Tensor<B>,
        adapter: Option<&dyn Adapter<B>>,
        first_site: usize,
    ) -> Result<Vec<Tensor<B>>> {
        let ys = self.forward(x)?;
        let Some(a) = adapter else { return Ok(ys) };
        ys.into_iter()
            .enumerate()
            .map(|(j, y)| match a.delta(first_site + j, x)? {
                Some(d) => y.add(&d),
                None => Ok(y),
            })
            .collect()
    }

    pub fn forward(&self, x: &Tensor<B>) -> Result<Vec<Tensor<B>>> {
        let Some(l) = &self.stacked else {
            return self.parts.iter().map(|p| p.forward(x)).collect();
        };
        let y = l.forward(x)?;
        let mut at = 0;
        self.sizes
            .iter()
            .map(|&n| {
                at += n;
                y.slice(-1, at - n, at)
            })
            .collect()
    }
}

impl<B: Backend> Linear<B> {
    /// `parts` stacked along the output dim (materialized, so the parts can be
    /// dropped); `None` when their weights do not stack.
    fn stack(parts: &[Linear<B>]) -> Result<Option<Self>> {
        let Some(first) = parts.first() else { return Ok(None) };
        if parts.iter().any(|p| p.b.is_some() != first.b.is_some()) {
            return Ok(None);
        }
        let cat = |ts: Vec<&Tensor<B>>| -> Result<Tensor<B>> {
            let t = Tensor::concat(&ts, 0)?;
            t.eval()?;
            Ok(t)
        };
        let w = match &first.w {
            LinearWeight::Dense(w0) => {
                let ws: Option<Vec<&Tensor<B>>> = parts
                    .iter()
                    .map(|p| match &p.w {
                        LinearWeight::Dense(w) if w.dtype() == w0.dtype() && w.shape()[1..] == w0.shape()[1..] => {
                            Some(w)
                        }
                        _ => None,
                    })
                    .collect();
                let Some(ws) = ws else { return Ok(None) };
                LinearWeight::Dense(cat(ws)?)
            }
            LinearWeight::Quantized(q0) => {
                let qs: Option<Vec<&QuantizedMatrix<B>>> = parts
                    .iter()
                    .map(|p| match &p.w {
                        LinearWeight::Quantized(q)
                            if q.spec == q0.spec
                                && q.w.shape()[1] == q0.w.shape()[1]
                                && q.scales.dtype() == q0.scales.dtype() =>
                        {
                            Some(q)
                        }
                        _ => None,
                    })
                    .collect();
                let Some(qs) = qs else { return Ok(None) };
                LinearWeight::Quantized(QuantizedMatrix {
                    w: cat(qs.iter().map(|q| &q.w).collect())?,
                    scales: cat(qs.iter().map(|q| &q.scales).collect())?,
                    biases: cat(qs.iter().map(|q| &q.biases).collect())?,
                    spec: q0.spec,
                })
            }
        };
        let b = match first.b {
            Some(_) => Some(cat(parts.iter().filter_map(|p| p.b.as_ref()).collect())?),
            None => None,
        };
        Ok(Some(Self { w, b }))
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

    /// `(x + r, forward(x + r))`, fused where the backend can.
    pub fn forward_add(&self, x: &Tensor<B>, r: &Tensor<B>) -> Result<(Tensor<B>, Tensor<B>)> {
        x.add_rms_norm(r, &self.w, self.eps)
    }

    /// `forward(x).rope(cos, sin)`, fused where the backend can.
    pub fn forward_rope(&self, x: &Tensor<B>, cos: &Tensor<B>, sin: &Tensor<B>) -> Result<Tensor<B>> {
        x.rms_norm_rope(&self.w, self.eps, cos, sin)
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

/// Token embedding over a dense or quantized `(vocab, dim)` table.
#[derive(Clone, Debug)]
pub struct Embedding<B: Backend> {
    table: LinearWeight<B>,
}

impl<B: Backend> Embedding<B> {
    pub fn load(vb: &Weights<'_, B>, vocab: usize, dim: usize) -> Result<Self> {
        Ok(Self { table: LinearWeight::load(vb, vocab, dim)? })
    }

    pub fn table(&self) -> &LinearWeight<B> {
        &self.table
    }

    /// `ids (n)` -> `(n, dim)`.
    pub fn forward(&self, ids: &[u32]) -> Result<Tensor<B>> {
        let ids = Tensor::<B>::from_u32(ids, &[ids.len()])?;
        match &self.table {
            LinearWeight::Dense(t) => t.gather(&ids),
            LinearWeight::Quantized(q) => q.gather(&ids),
        }
    }

    /// Tied output head: `x @ table^T` (quantized tables stay quantized).
    pub fn as_linear(&self) -> Linear<B> {
        Linear { w: self.table.clone(), b: None }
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

    pub fn op(self) -> UnaryOp {
        match self {
            Activation::Silu => UnaryOp::Silu,
            Activation::GeluTanh => UnaryOp::GeluTanh,
            Activation::GeluErf => UnaryOp::GeluErf,
        }
    }

    pub fn apply<B: Backend>(self, x: &Tensor<B>) -> Result<Tensor<B>> {
        x.unary(self.op())
    }

    /// Gated MLP core `act(gate) * up` ([`Backend::glu`]).
    pub fn glu<B: Backend>(self, gate: &Tensor<B>, up: &Tensor<B>) -> Result<Tensor<B>> {
        gate.glu(self.op(), up)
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

#[cfg(test)]
mod tests {
    use archon_core::{HostData, MemoryWeights, PrefixNaming};
    use archon_reference::Reference;

    use super::*;

    const ROWS: usize = 6;
    const COLS: usize = 64;
    const GROUP: usize = 32;

    /// A 4-bit, group-32 checkpoint stored under a renamed prefix (`stored.q`)
    /// plus its dequantized dense twin at the canonical name (`canon.d`).
    fn checkpoint() -> MemoryWeights {
        let groups = COLS / GROUP;
        let code = |r: usize, c: usize| ((r * 7 + c * 3) % 16) as u32;
        let scale = |r: usize, g: usize| 0.01 * (1 + (r + g) % 5) as f32;
        let bias = |r: usize, g: usize| -0.05 * (g + 1) as f32 + 0.01 * r as f32;
        let mut words = vec![0u32; ROWS * COLS / 8];
        let mut dense = vec![0f32; ROWS * COLS];
        for r in 0..ROWS {
            for c in 0..COLS {
                words[r * COLS / 8 + c / 8] |= code(r, c) << (4 * (c % 8));
                dense[r * COLS + c] = scale(r, c / GROUP) * code(r, c) as f32 + bias(r, c / GROUP);
            }
        }
        let per_group = |f: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
            (0..ROWS * groups).map(|i| f(i / groups, i % groups)).collect()
        };
        let mut src = MemoryWeights::new();
        src.insert("stored.q.weight", HostData::U32(&words), &[ROWS, COLS / 8]).unwrap();
        src.insert("stored.q.scales", HostData::F32(&per_group(&scale)), &[ROWS, groups]).unwrap();
        src.insert("stored.q.biases", HostData::F32(&per_group(&bias)), &[ROWS, groups]).unwrap();
        src.insert("canon.d.weight", HostData::F32(&dense), &[ROWS, COLS]).unwrap();
        src
    }

    fn assert_close(got: &Tensor<Reference>, want: &Tensor<Reference>) {
        assert_eq!(got.shape(), want.shape());
        let (g, w) = (got.to_vec_f32().unwrap(), want.to_vec_f32().unwrap());
        let err = g.iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-5, "max |err| {err}");
    }

    #[test]
    fn quantized_layers_match_dequantized_dense_through_a_dialect() {
        let src = checkpoint();
        let naming = PrefixNaming::new().rename("canon.q.", "stored.q.");
        let vb = Weights::<Reference>::new(&src, DType::F32).with_naming(&naming).pp("canon");

        let (q, d) = (
            Linear::load(&vb.pp("q"), COLS, ROWS, false).unwrap(),
            Linear::load(&vb.pp("d"), COLS, ROWS, false).unwrap(),
        );
        assert!(q.weight().is_quantized() && !d.weight().is_quantized());
        let x: Vec<f32> = (0..3 * COLS).map(|i| ((i * 37 % 23) as f32 - 11.0) / 7.0).collect();
        let x = Tensor::<Reference>::from_f32(&x, &[3, COLS]).unwrap();
        assert_close(&q.forward(&x).unwrap(), &d.forward(&x).unwrap());

        let (eq, ed) =
            (Embedding::load(&vb.pp("q"), ROWS, COLS).unwrap(), Embedding::load(&vb.pp("d"), ROWS, COLS).unwrap());
        assert!(eq.table().is_quantized());
        assert_close(&eq.forward(&[0, 5, 2, 2]).unwrap(), &ed.forward(&[0, 5, 2, 2]).unwrap());
        assert_close(&eq.as_linear().forward(&x).unwrap(), &ed.as_linear().forward(&x).unwrap());
    }

    #[test]
    fn quantized_weight_without_biases_is_unsupported() {
        let mut src = checkpoint();
        let words = vec![0u32; ROWS * COLS / 8];
        src.insert("canon.s.weight", HostData::U32(&words), &[ROWS, COLS / 8]).unwrap();
        src.insert("canon.s.scales", HostData::F32(&[1.0; ROWS * 2]), &[ROWS, 2]).unwrap();
        let vb = Weights::<Reference>::new(&src, DType::F32);
        let err = Linear::load(&vb.pp("canon.s"), COLS, ROWS, false).unwrap_err();
        assert!(err.to_string().contains("without biases"), "{err}");
    }
}
