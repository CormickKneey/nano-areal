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
    Silu,
    GeluTanh,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnMask<'a> {
    None,
    Causal,
    Segments(&'a [usize]),
}

impl AttnMask<'_> {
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

pub trait Backend: Copy + Clone + Default + Debug + Send + Sync + 'static {
    type Tensor: Clone + Debug + Send + Sync + 'static;
    const NAME: &'static str;

    fn from_host(data: HostData<'_>, shape: &[usize]) -> Result<Self::Tensor>;
    fn to_host_f32(t: &Self::Tensor) -> Result<Vec<f32>>;
    fn to_host_i32(t: &Self::Tensor) -> Result<Vec<i32>>;
    fn shape(t: &Self::Tensor) -> Vec<usize>;
    fn dtype(t: &Self::Tensor) -> DType;
    fn full(shape: &[usize], value: f64, dtype: DType) -> Result<Self::Tensor>;
    fn eval(_ts: &[&Self::Tensor]) -> Result<()> {
        Ok(())
    }
    fn async_eval(_ts: &[&Self::Tensor]) -> Result<()> {
        Ok(())
    }
    fn clear_cache() -> Result<()> {
        Ok(())
    }

    fn cast(t: &Self::Tensor, dtype: DType) -> Result<Self::Tensor>;
    fn reshape(t: &Self::Tensor, shape: &[usize]) -> Result<Self::Tensor>;
    fn permute(t: &Self::Tensor, axes: &[usize]) -> Result<Self::Tensor>;
    fn slice(t: &Self::Tensor, axis: usize, start: usize, end: usize) -> Result<Self::Tensor>;
    fn concat(ts: &[&Self::Tensor], axis: usize) -> Result<Self::Tensor>;
    fn broadcast_to(t: &Self::Tensor, shape: &[usize]) -> Result<Self::Tensor>;

    fn unary(op: UnaryOp, t: &Self::Tensor) -> Result<Self::Tensor>;
    fn binary(op: BinaryOp, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor>;
    fn reduce(op: ReduceOp, t: &Self::Tensor, axis: usize, keepdim: bool) -> Result<Self::Tensor>;

    fn matmul(a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor>;
    fn gather(table: &Self::Tensor, ids: &Self::Tensor) -> Result<Self::Tensor>;

    fn softmax(t: &Self::Tensor, axis: usize) -> Result<Self::Tensor> {
        let dt = Self::dtype(t);
        let tf = if dt == DType::F32 { t.clone() } else { Self::cast(t, DType::F32)? };
        let m = Self::reduce(ReduceOp::Max, &tf, axis, true)?;
        let e = Self::unary(UnaryOp::Exp, &Self::binary(BinaryOp::Sub, &tf, &m)?)?;
        let s = Self::reduce(ReduceOp::Sum, &e, axis, true)?;
        let p = Self::binary(BinaryOp::Div, &e, &s)?;
        if dt == DType::F32 { Ok(p) } else { Self::cast(&p, dt) }
    }

    fn linear(x: &Self::Tensor, w: &Self::Tensor, b: Option<&Self::Tensor>) -> Result<Self::Tensor> {
        let wt = Self::permute(w, &[1, 0])?;
        let y = Self::matmul(x, &wt)?;
        match b {
            Some(b) => Self::binary(BinaryOp::Add, &y, b),
            None => Ok(y),
        }
    }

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

    fn rms_norm_rope(
        x: &Self::Tensor,
        w: &Self::Tensor,
        eps: f32,
        cos: &Self::Tensor,
        sin: &Self::Tensor,
    ) -> Result<Self::Tensor> {
        Self::rope(&Self::rms_norm(x, w, eps)?, cos, sin)
    }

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

    fn glu(act: UnaryOp, gate: &Self::Tensor, up: &Self::Tensor) -> Result<Self::Tensor> {
        Self::binary(BinaryOp::Mul, &Self::unary(act, gate)?, up)
    }

    fn glu_backward(
        act: UnaryOp,
        gate: &Self::Tensor,
        up: &Self::Tensor,
        g: &Self::Tensor,
    ) -> Result<[Self::Tensor; 2]> {
        glu_backward_composed::<Self>(act, gate, up, g)
    }

    fn rms_norm_backward_dx(x: &Self::Tensor, w: &Self::Tensor, eps: f32, g: &Self::Tensor) -> Result<Self::Tensor> {
        rms_norm_backward_dx_composed::<Self>(x, w, eps, g)
    }

    fn rope(x: &Self::Tensor, cos: &Self::Tensor, sin: &Self::Tensor) -> Result<Self::Tensor> {
        rope_composed::<Self>(x, cos, sin)
    }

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

    fn scatter_rows(dst: &Self::Tensor, idx: &Self::Tensor, src: &Self::Tensor) -> Result<Self::Tensor> {
        crate::attention::scatter_rows_host::<Self>(dst, idx, src)
    }

    fn paged_attention(
        q: &Self::Tensor,
        k_pool: &Self::Tensor,
        v_pool: &Self::Tensor,
        meta: &crate::attention::PagedMeta<Self>,
        scale: f32,
    ) -> Result<Self::Tensor> {
        crate::attention::paged_attention_composed::<Self>(q, k_pool, v_pool, meta, scale)
    }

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

    fn quantized_matmul(
        x: &Self::Tensor,
        w: &Self::Tensor,
        scales: &Self::Tensor,
        biases: &Self::Tensor,
        spec: QuantSpec,
    ) -> Result<Self::Tensor> {
        Self::linear(x, &Self::dequantize(w, scales, biases, spec)?, None)
    }

    fn quantized_matmul_rev(
        g: &Self::Tensor,
        w: &Self::Tensor,
        scales: &Self::Tensor,
        biases: &Self::Tensor,
        spec: QuantSpec,
    ) -> Result<Self::Tensor> {
        Self::matmul(g, &Self::dequantize(w, scales, biases, spec)?)
    }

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

pub fn glu_backward_composed<B: Backend>(
    act: UnaryOp,
    gate: &B::Tensor,
    up: &B::Tensor,
    g: &B::Tensor,
) -> Result<[B::Tensor; 2]> {
    let dt = B::dtype(gate);
    let f32_of = |t: &B::Tensor| if B::dtype(t) == DType::F32 { Ok(t.clone()) } else { B::cast(t, DType::F32) };
    let (xf, uf, gf) = (f32_of(gate)?, f32_of(up)?, f32_of(g)?);
    let one = B::full(&[], 1.0, DType::F32)?;
    let dact = match act {
        UnaryOp::Silu => {
            let s = B::unary(UnaryOp::Sigmoid, &xf)?;
            let oms = B::binary(BinaryOp::Sub, &one, &s)?;
            let inner = B::binary(BinaryOp::Add, &one, &B::binary(BinaryOp::Mul, &xf, &oms)?)?;
            B::binary(BinaryOp::Mul, &s, &inner)?
        }
        UnaryOp::GeluTanh => {
            let c = B::full(&[], (2.0 / std::f64::consts::PI).sqrt(), DType::F32)?;
            let x2 = B::unary(UnaryOp::Square, &xf)?;
            let k1 = B::full(&[], 0.044715, DType::F32)?;
            let k3 = B::full(&[], 3.0 * 0.044715, DType::F32)?;
            let half = B::full(&[], 0.5, DType::F32)?;
            let poly = B::binary(BinaryOp::Add, &B::binary(BinaryOp::Mul, &k1, &x2)?, &one)?;
            let u = B::binary(BinaryOp::Mul, &B::binary(BinaryOp::Mul, &xf, &poly)?, &c)?;
            let th = B::unary(UnaryOp::Tanh, &u)?;
            let dpoly = B::binary(BinaryOp::Add, &B::binary(BinaryOp::Mul, &k3, &x2)?, &one)?;
            let du = B::binary(BinaryOp::Mul, &dpoly, &c)?;
            let left = B::binary(BinaryOp::Mul, &B::binary(BinaryOp::Add, &one, &th)?, &half)?;
            let sech2 = B::binary(BinaryOp::Sub, &one, &B::unary(UnaryOp::Square, &th)?)?;
            let right = B::binary(
                BinaryOp::Mul,
                &B::binary(BinaryOp::Mul, &B::binary(BinaryOp::Mul, &xf, &sech2)?, &du)?,
                &half,
            )?;
            B::binary(BinaryOp::Add, &left, &right)?
        }
        other => return Err(Error::unsupported(format!("glu_backward {other:?}"))),
    };
    let dg = B::binary(BinaryOp::Mul, &B::binary(BinaryOp::Mul, &gf, &uf)?, &dact)?;
    let du = B::binary(BinaryOp::Mul, &gf, &B::unary(act, &xf)?)?;
    let cast_back = |t: B::Tensor| if dt == DType::F32 { Ok(t) } else { B::cast(&t, dt) };
    Ok([cast_back(dg)?, cast_back(du)?])
}

pub fn rms_norm_backward_dx_composed<B: Backend>(
    x: &B::Tensor,
    w: &B::Tensor,
    eps: f32,
    g: &B::Tensor,
) -> Result<B::Tensor> {
    let dt = B::dtype(x);
    let last = B::shape(x).len().checked_sub(1).ok_or_else(|| Error::shape("rms_norm_backward_dx needs rank >= 1"))?;
    let f32_of = |t: &B::Tensor| if B::dtype(t) == DType::F32 { Ok(t.clone()) } else { B::cast(t, DType::F32) };
    let (xf, wf, gf) = (f32_of(x)?, f32_of(w)?, f32_of(g)?);
    let ms = B::reduce(ReduceOp::Mean, &B::unary(UnaryOp::Square, &xf)?, last, true)?;
    let r = B::unary(UnaryOp::Rsqrt, &B::binary(BinaryOp::Add, &ms, &B::full(&[], eps as f64, DType::F32)?)?)?;
    let n = B::binary(BinaryOp::Mul, &xf, &r)?;
    let gn = B::binary(BinaryOp::Mul, &gf, &wf)?;
    let proj = B::reduce(ReduceOp::Mean, &B::binary(BinaryOp::Mul, &gn, &n)?, last, true)?;
    let dx = B::binary(BinaryOp::Mul, &r, &B::binary(BinaryOp::Sub, &gn, &B::binary(BinaryOp::Mul, &n, &proj)?)?)?;
    if dt == DType::F32 { Ok(dx) } else { B::cast(&dx, dt) }
}
