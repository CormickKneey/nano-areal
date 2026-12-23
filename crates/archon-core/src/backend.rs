//! The backend operator contract.
//!
//! A backend provides a tensor handle type and the primitive operators below.
//! Every operator documents its requires/ensures; `archon-conformance`
//! checks each one against `archon-reference` on random inputs, so a new
//! backend is "done" when `archon_conformance::backend::check_all::<B>()`
//! passes.
//!
//! Conventions (all operators):
//! * Tensors are logically row-major; backends may use any physical layout.
//! * Axes are already resolved (non-negative, `< rank`).
//! * Binary operators broadcast with NumPy rules and require equal dtypes.
//! * Floating results are computed at least at the input precision; reductions
//!   and softmax accumulate in f32 or wider.
//! * Errors are returned for invalid shapes/dtypes, never panics.

use std::fmt::Debug;

use crate::host::{HostData, f64_to_raw};
use crate::quant::{self, QuantSpec};
use crate::{DType, Error, Result};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Square,
    Abs,
    Tanh,
    Sigmoid,
    /// `x * sigmoid(x)`
    Silu,
    /// `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))` (PyTorch `gelu_pytorch_tanh`)
    GeluTanh,
    /// `0.5 x (1 + erf(x / sqrt 2))` (PyTorch `nn.GELU()`)
    GeluErf,
    Sin,
    Cos,
}

impl UnaryOp {
    pub const ALL: [UnaryOp; 14] = [
        UnaryOp::Neg,
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Sqrt,
        UnaryOp::Rsqrt,
        UnaryOp::Square,
        UnaryOp::Abs,
        UnaryOp::Tanh,
        UnaryOp::Sigmoid,
        UnaryOp::Silu,
        UnaryOp::GeluTanh,
        UnaryOp::GeluErf,
        UnaryOp::Sin,
        UnaryOp::Cos,
    ];
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
}

impl BinaryOp {
    pub const ALL: [BinaryOp; 6] =
        [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div, BinaryOp::Maximum, BinaryOp::Minimum];
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
}

/// Attention mask shapes understood by [`Backend::sdpa`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnMask<'a> {
    /// Every query attends every key.
    None,
    /// Bottom-right aligned causal mask: with `L` queries and `S >= L` keys,
    /// query `i` attends keys `j <= S - L + i` (prefill and decode with cache).
    Causal,
    /// Block-diagonal mask from cumulative segment boundaries
    /// `[0, s1, s2, .., L]` (packed variable-length, non-causal). Requires `L == S`.
    Segments(&'a [usize]),
}

impl AttnMask<'_> {
    /// Dense boolean "may attend" predicate (the specification of the mask).
    pub fn allows(&self, l: usize, s: usize, i: usize, j: usize) -> bool {
        match self {
            AttnMask::None => true,
            AttnMask::Causal => j + l <= s + i,
            AttnMask::Segments(cu) => {
                let seg = |x: usize| cu.partition_point(|&b| b <= x);
                seg(i) == seg(j)
            }
        }
    }

    /// Additive `[L, S]` f32 mask (0 or -inf) — used by the default `sdpa`.
    pub fn additive(&self, l: usize, s: usize) -> Result<Vec<f32>> {
        if let AttnMask::Segments(cu) = self
            && (l != s || cu.first() != Some(&0) || cu.last() != Some(&l))
        {
            return Err(Error::shape(format!("segment mask {cu:?} does not cover L={l}, S={s}")));
        }
        if matches!(self, AttnMask::Causal) && s < l {
            return Err(Error::shape(format!("causal mask needs S >= L (L={l}, S={s})")));
        }
        let mut m = vec![0.0f32; l * s];
        for i in 0..l {
            for j in 0..s {
                if !self.allows(l, s, i, j) {
                    m[i * s + j] = f32::NEG_INFINITY;
                }
            }
        }
        Ok(m)
    }
}

/// The operator contract. All methods are associated functions: a backend is a
/// zero-sized marker type whose device/stream state (if any) is global.
pub trait Backend: Copy + Clone + Default + Debug + Send + Sync + 'static {
    type Tensor: Clone + Debug + Send + Sync + 'static;
    const NAME: &'static str;

    // ---- host boundary ---------------------------------------------------

    /// requires: `data.len() == prod(shape)`. ensures: dtype == `data.dtype()`.
    fn from_host(data: HostData<'_>, shape: &[usize]) -> Result<Self::Tensor>;
    /// Values converted to f32, row-major. Forces evaluation.
    fn to_host_f32(t: &Self::Tensor) -> Result<Vec<f32>>;
    /// Values converted to i32, row-major. Forces evaluation. requires: integer
    /// dtype. U32 values are returned bit-for-bit (wrapping above `i32::MAX`).
    fn to_host_i32(t: &Self::Tensor) -> Result<Vec<i32>>;
    fn shape(t: &Self::Tensor) -> Vec<usize>;
    fn dtype(t: &Self::Tensor) -> DType;
    /// Tensor of `shape` filled with `value` (rank-0 when `shape` is empty).
    fn full(shape: &[usize], value: f64, dtype: DType) -> Result<Self::Tensor>;
    /// Materialize lazily-built tensors. Eager backends do nothing.
    fn eval(_ts: &[&Self::Tensor]) -> Result<()> {
        Ok(())
    }
    /// Start materializing `ts` without waiting (a scheduling hint: lazy
    /// backends overlap the device work with building the rest of the graph).
    /// Values are unaffected. Eager backends do nothing.
    fn async_eval(_ts: &[&Self::Tensor]) -> Result<()> {
        Ok(())
    }

    // ---- layout ------------------------------------------------------------

    /// Floating casts round to nearest even.
    fn cast(t: &Self::Tensor, dtype: DType) -> Result<Self::Tensor>;
    /// requires: same element count.
    fn reshape(t: &Self::Tensor, shape: &[usize]) -> Result<Self::Tensor>;
    /// requires: `axes` is a permutation of `0..rank`.
    fn permute(t: &Self::Tensor, axes: &[usize]) -> Result<Self::Tensor>;
    /// Elements `start..end` along `axis`. requires: `start <= end <= dim`.
    fn slice(t: &Self::Tensor, axis: usize, start: usize, end: usize) -> Result<Self::Tensor>;
    /// requires: non-empty, equal dtype, equal shapes except on `axis`.
    fn concat(ts: &[&Self::Tensor], axis: usize) -> Result<Self::Tensor>;
    /// NumPy broadcast to `shape`.
    fn broadcast_to(t: &Self::Tensor, shape: &[usize]) -> Result<Self::Tensor>;

    // ---- elementwise / reductions ------------------------------------------

    fn unary(op: UnaryOp, t: &Self::Tensor) -> Result<Self::Tensor>;
    fn binary(op: BinaryOp, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor>;
    fn reduce(op: ReduceOp, t: &Self::Tensor, axis: usize, keepdim: bool) -> Result<Self::Tensor>;

    // ---- linear algebra / indexing -----------------------------------------

    /// `(.., M, K) @ (.., K, N) -> (.., M, N)`; leading dims broadcast. Rank >= 2.
    fn matmul(a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor>;
    /// Row gather: `table (V, D)`, integer `ids (..)` -> `(.., D)`. requires: ids < V.
    fn gather(table: &Self::Tensor, ids: &Self::Tensor) -> Result<Self::Tensor>;

    // ---- fused operators (default = reference composition) -----------------

    /// Numerically stable softmax along `axis`, computed in f32 and cast back.
    fn softmax(t: &Self::Tensor, axis: usize) -> Result<Self::Tensor> {
        let dt = Self::dtype(t);
        let tf = if dt == DType::F32 { t.clone() } else { Self::cast(t, DType::F32)? };
        let m = Self::reduce(ReduceOp::Max, &tf, axis, true)?;
        let e = Self::unary(UnaryOp::Exp, &Self::binary(BinaryOp::Sub, &tf, &m)?)?;
        let s = Self::reduce(ReduceOp::Sum, &e, axis, true)?;
        let p = Self::binary(BinaryOp::Div, &e, &s)?;
        if dt == DType::F32 { Ok(p) } else { Self::cast(&p, dt) }
    }

    /// `x (.., in) @ w(out, in)^T + b(out)`.
    fn linear(x: &Self::Tensor, w: &Self::Tensor, b: Option<&Self::Tensor>) -> Result<Self::Tensor> {
        let wt = Self::permute(w, &[1, 0])?;
        let y = Self::matmul(x, &wt)?;
        match b {
            Some(b) => Self::binary(BinaryOp::Add, &y, b),
            None => Ok(y),
        }
    }

    /// `x * rsqrt(mean(x^2, -1) + eps) * w`, statistics in f32 (HF RMSNorm).
    fn rms_norm(x: &Self::Tensor, w: &Self::Tensor, eps: f32) -> Result<Self::Tensor> {
        let dt = Self::dtype(x);
        let xf = Self::cast(x, DType::F32)?;
        let last = Self::shape(x).len() - 1;
        let ms = Self::reduce(ReduceOp::Mean, &Self::unary(UnaryOp::Square, &xf)?, last, true)?;
        let eps = Self::full(&[], eps as f64, DType::F32)?;
        let inv = Self::unary(UnaryOp::Rsqrt, &Self::binary(BinaryOp::Add, &ms, &eps)?)?;
        let y = Self::cast(&Self::binary(BinaryOp::Mul, &xf, &inv)?, dt)?;
        Self::binary(BinaryOp::Mul, &y, &Self::cast(w, dt)?)
    }

    /// Residual add then RMSNorm (the pre-norm transformer seam):
    /// `s = x + r` rounded to the dtype, returns `(s, rms_norm(s, w, eps))`.
    /// requires: `x`, `r` of one float dtype.
    fn add_rms_norm(
        x: &Self::Tensor,
        r: &Self::Tensor,
        w: &Self::Tensor,
        eps: f32,
    ) -> Result<(Self::Tensor, Self::Tensor)> {
        let s = Self::binary(BinaryOp::Add, x, r)?;
        let n = Self::rms_norm(&s, w, eps)?;
        Ok((s, n))
    }

    /// `rope(rms_norm(x, w, eps), cos, sin)`: per-head q/k normalization
    /// followed by the rotary embedding, the normalized value rounded to the
    /// dtype in between. Same requirements as [`Backend::rope`].
    fn rms_norm_rope(
        x: &Self::Tensor,
        w: &Self::Tensor,
        eps: f32,
        cos: &Self::Tensor,
        sin: &Self::Tensor,
    ) -> Result<Self::Tensor> {
        Self::rope(&Self::rms_norm(x, w, eps)?, cos, sin)
    }

    /// `(x - mean) / sqrt(var + eps) * w + b` over the last axis (biased variance).
    fn layer_norm(
        x: &Self::Tensor,
        w: Option<&Self::Tensor>,
        b: Option<&Self::Tensor>,
        eps: f32,
    ) -> Result<Self::Tensor> {
        let dt = Self::dtype(x);
        let xf = Self::cast(x, DType::F32)?;
        let last = Self::shape(x).len() - 1;
        let mean = Self::reduce(ReduceOp::Mean, &xf, last, true)?;
        let xc = Self::binary(BinaryOp::Sub, &xf, &mean)?;
        let var = Self::reduce(ReduceOp::Mean, &Self::unary(UnaryOp::Square, &xc)?, last, true)?;
        let eps = Self::full(&[], eps as f64, DType::F32)?;
        let inv = Self::unary(UnaryOp::Rsqrt, &Self::binary(BinaryOp::Add, &var, &eps)?)?;
        let mut y = Self::binary(BinaryOp::Mul, &xc, &inv)?;
        if let Some(w) = w {
            y = Self::binary(BinaryOp::Mul, &y, &Self::cast(w, DType::F32)?)?;
        }
        if let Some(b) = b {
            y = Self::binary(BinaryOp::Add, &y, &Self::cast(b, DType::F32)?)?;
        }
        Self::cast(&y, dt)
    }

    /// Gated linear unit `act(gate) * up` (the SwiGLU / GeGLU MLP core):
    /// the activation rounded to the input dtype, then the product rounded.
    /// requires: `gate` and `up` of one float dtype, broadcast-compatible.
    fn glu(act: UnaryOp, gate: &Self::Tensor, up: &Self::Tensor) -> Result<Self::Tensor> {
        Self::binary(BinaryOp::Mul, &Self::unary(act, gate)?, up)
    }

    /// Rotary embedding, "rotate-half" convention:
    /// `x * cos + concat(-x[.., D/2:], x[.., :D/2]) * sin`.
    /// `cos`/`sin` broadcast against `x` (typically `(L, D)` vs `(.., L, D)`).
    /// Tables of another float dtype (one for both) set the compute dtype:
    /// `x` is cast to it and the result cast back once (HF rotates vision
    /// q/k in f32).
    fn rope(x: &Self::Tensor, cos: &Self::Tensor, sin: &Self::Tensor) -> Result<Self::Tensor> {
        rope_composed::<Self>(x, cos, sin)
    }

    /// Scaled dot-product attention with grouped KV heads.
    /// `q (B, Hq, L, D)`, `k/v (B, Hkv, S, D)`, `Hq % Hkv == 0` -> `(B, Hq, L, D)`.
    /// Softmax in f32.
    fn sdpa(
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        scale: f32,
        mask: AttnMask<'_>,
    ) -> Result<Self::Tensor> {
        let (qs, ks) = (Self::shape(q), Self::shape(k));
        let [b, hq, l, d] = qs[..] else {
            return Err(Error::shape(format!("sdpa q must be rank 4, got {qs:?}")));
        };
        let [_, hkv, s, _] = ks[..] else {
            return Err(Error::shape(format!("sdpa k must be rank 4, got {ks:?}")));
        };
        if hkv == 0 || hq % hkv != 0 {
            return Err(Error::shape(format!("sdpa heads {hq} not a multiple of kv heads {hkv}")));
        }
        let dt = Self::dtype(q);
        let rep = hq / hkv;
        let q5 = Self::reshape(&Self::cast(q, DType::F32)?, &[b, hkv, rep, l, d])?;
        let k5 = Self::reshape(&Self::cast(k, DType::F32)?, &[b, hkv, 1, s, d])?;
        let v5 = Self::reshape(&Self::cast(v, DType::F32)?, &[b, hkv, 1, s, d])?;
        let kt = Self::permute(&k5, &[0, 1, 2, 4, 3])?;
        let mut scores = Self::matmul(&q5, &kt)?;
        scores = Self::binary(BinaryOp::Mul, &scores, &Self::full(&[], scale as f64, DType::F32)?)?;
        if mask != AttnMask::None {
            let m = mask.additive(l, s)?;
            let m = Self::from_host(HostData::F32(&m), &[l, s])?;
            scores = Self::binary(BinaryOp::Add, &scores, &m)?;
        }
        let p = Self::softmax(&scores, 4)?;
        let o = Self::matmul(&p, &v5)?;
        Self::cast(&Self::reshape(&o, &[b, hq, l, d])?, dt)
    }

    /// Gradients of [`Self::sdpa`] for the output cotangent `g (B, Hq, L, D)`:
    /// `[dq, dk, dv]`, shaped and typed like `q, k, v`, accumulated in f32.
    /// `o` is the forward output `sdpa(q, k, v, scale, mask)`. The default
    /// ([`crate::attention::sdpa_backward_composed`]) reads it only through
    /// the FlashAttention-2 row term `rowsum(g * o)`; fused backends may
    /// recompute it instead.
    #[allow(clippy::too_many_arguments)]
    fn sdpa_backward(
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        o: &Self::Tensor,
        g: &Self::Tensor,
        scale: f32,
        mask: AttnMask<'_>,
    ) -> Result<[Self::Tensor; 3]> {
        crate::attention::sdpa_backward_composed::<Self>(q, k, v, o, g, scale, mask)
    }

    // ---- paged KV (see `crate::attention`) -----------------------------------

    /// Functional row update: `dst (N, ..)` with rows `idx (T,)` replaced by
    /// `src (T, ..)`. requires: float `dst`, `src` of the same dtype and row
    /// shape, `idx` i32, distinct and `< N`. Backends update in place when
    /// `dst` has no other users. The default reads back, overwrites and
    /// uploads: correct everywhere, fast nowhere.
    fn scatter_rows(dst: &Self::Tensor, idx: &Self::Tensor, src: &Self::Tensor) -> Result<Self::Tensor> {
        crate::attention::scatter_rows_host::<Self>(dst, idx, src)
    }

    /// Causal attention of a packed step over paged pools: `q (T, Hq, D)`,
    /// `k_pool / v_pool (slots, Hkv, D)` (this step's keys/values already
    /// written at `meta.write_rows()`) -> `(T, Hq, D)`. Row `i` of sequence
    /// `s` attends `s`'s first `kv_len - q_len + i + 1` keys (bottom-right
    /// causal). Softmax in f32. ensures: batch-invariant — a sequence's rows
    /// depend only on that sequence's rows, keys and values. The default
    /// gathers each sequence's keys and runs [`Self::sdpa`]
    /// ([`crate::attention::paged_attention_seq`]).
    fn paged_attention(
        q: &Self::Tensor,
        k_pool: &Self::Tensor,
        v_pool: &Self::Tensor,
        meta: &crate::attention::PagedMeta<Self>,
        scale: f32,
    ) -> Result<Self::Tensor> {
        crate::attention::paged_attention_composed::<Self>(q, k_pool, v_pool, meta, scale)
    }

    // ---- quantized weights (see `crate::quant` for the packed layout) -------

    /// Unpack affine-quantized `w (.., Kp)` with `scales`/`biases (.., K/g)` to
    /// `(.., K)` in the scales dtype, each value computed exactly and rounded
    /// once. The default reads the operands back and unpacks on the host:
    /// correct everywhere, fast nowhere; backends override it.
    fn dequantize(
        w: &Self::Tensor,
        scales: &Self::Tensor,
        biases: &Self::Tensor,
        spec: QuantSpec,
    ) -> Result<Self::Tensor> {
        let (sshape, dt) = (Self::shape(scales), Self::dtype(scales));
        let k =
            spec.check((&Self::shape(w), Self::dtype(w)), (&sshape, dt), (&Self::shape(biases), Self::dtype(biases)))?;
        let words: Vec<u32> = Self::to_host_i32(w)?.into_iter().map(|x| x as u32).collect();
        let values = quant::dequantize_host(spec, &words, &Self::to_host_f32(scales)?, &Self::to_host_f32(biases)?, k)?;
        let mut shape = sshape;
        *shape.last_mut().expect("checked rank") = k;
        Self::from_host(HostData::Raw { dtype: dt, bytes: &f64_to_raw(dt, &values)? }, &shape)
    }

    /// `x (.., K) @ dequantize(w (N, Kp))^T -> (.., N)`. requires: x dtype ==
    /// scales dtype. Results match the composition up to reassociation
    /// (kernels may factor the scales out of each group's dot product).
    fn quantized_matmul(
        x: &Self::Tensor,
        w: &Self::Tensor,
        scales: &Self::Tensor,
        biases: &Self::Tensor,
        spec: QuantSpec,
    ) -> Result<Self::Tensor> {
        Self::linear(x, &Self::dequantize(w, scales, biases, spec)?, None)
    }

    /// `g (.., N) @ dequantize(w (N, Kp)) -> (.., K)`: the input gradient of
    /// [`Self::quantized_matmul`] (the weight used untransposed). requires: g
    /// dtype == scales dtype. Same accuracy contract as `quantized_matmul`.
    fn quantized_matmul_rev(
        g: &Self::Tensor,
        w: &Self::Tensor,
        scales: &Self::Tensor,
        biases: &Self::Tensor,
        spec: QuantSpec,
    ) -> Result<Self::Tensor> {
        Self::matmul(g, &Self::dequantize(w, scales, biases, spec)?)
    }

    /// Row gather from a quantized table `(V, Kp)`: integer `ids (..)` ->
    /// `(.., K)` in the scales dtype (quantized embedding lookup).
    fn quantized_gather(
        w: &Self::Tensor,
        scales: &Self::Tensor,
        biases: &Self::Tensor,
        ids: &Self::Tensor,
        spec: QuantSpec,
    ) -> Result<Self::Tensor> {
        let g = |t: &Self::Tensor| Self::gather(t, ids);
        Self::dequantize(&g(w)?, &g(scales)?, &g(biases)?, spec)
    }
}

/// The default [`Backend::rope`] composition, callable by overrides that
/// fall back for shapes their kernel does not cover.
pub fn rope_composed<B: Backend>(x: &B::Tensor, cos: &B::Tensor, sin: &B::Tensor) -> Result<B::Tensor> {
    let shape = B::shape(x);
    let Some(last) = shape.len().checked_sub(1) else {
        return Err(Error::shape("rope needs rank >= 1"));
    };
    let d = shape[last];
    if d % 2 != 0 {
        return Err(Error::shape(format!("rope needs an even last dim, got {d}")));
    }
    let (xt, ct) = (B::dtype(x), B::dtype(cos));
    if ct != xt {
        if B::dtype(sin) != ct || !ct.is_float() || !xt.is_float() {
            return Err(Error::DType(format!("rope x {xt} with cos {ct} / sin {}", B::dtype(sin))));
        }
        return B::cast(&rope_composed::<B>(&B::cast(x, ct)?, cos, sin)?, xt);
    }
    let x1 = B::slice(x, last, 0, d / 2)?;
    let x2 = B::slice(x, last, d / 2, d)?;
    let rot = B::concat(&[&B::unary(UnaryOp::Neg, &x2)?, &x1], last)?;
    let a = B::binary(BinaryOp::Mul, x, cos)?;
    let b = B::binary(BinaryOp::Mul, &rot, sin)?;
    B::binary(BinaryOp::Add, &a, &b)
}
