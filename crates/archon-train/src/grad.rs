//! [`Grad<B>`]: reverse-mode automatic differentiation as a backend wrapper.
//!
//! `Grad<B>` is a [`Backend`] whose tensors are `B` tensors plus a node id.
//! Model code is unchanged: the same `Model<Grad<B>>` serves (no tape: every
//! op is a plain `B` op on constants) and trains (under a [`Tape`], ops whose
//! inputs depend on a tape input or a parameter are recorded with a backward
//! rule written in `B` ops).
//!
//! Scope (fail closed, never silently zero): every backward rule needed by
//! the decoder layers, LoRA and the LM head — layout ops, elementwise and
//! sum/mean reductions, matmul / linear, softmax, the fused norms and rotary
//! embeddings, SDPA, gather, and the input side of `quantized_matmul` (frozen
//! quantized weights). Differentiating through `Maximum`/`Minimum`/`Max`,
//! `GeluErf`, `dequantize`, `quantized_gather`, `scatter_rows` or
//! `paged_attention` is an [`Error::Unsupported`]; so is using a tensor of an
//! older tape.
//!
//! Rules compute in f32 where the forward's statistics are f32 (norms,
//! softmax, attention, activations) and return gradients in the input's
//! dtype. Gradients flow through roundings unchanged (straight-through).

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use archon_core::attention::PagedMeta;
use archon_core::{AttnMask, Backend, BinaryOp, DType, Error, HostData, QuantSpec, ReduceOp, Result, Tensor, UnaryOp};

/// Autograd over backend `B` (see the module docs).
#[derive(Copy, Clone, Default, Debug)]
pub struct Grad<B>(PhantomData<B>);

/// Identity of a trainable parameter (process-unique).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ParamId(u64);

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Node {
    Const,
    Param(ParamId),
    Var { tape: u64, idx: u32, out: u32 },
}

/// A `B` tensor and where it came from.
#[derive(Clone)]
pub struct GTensor<B: Backend> {
    value: B::Tensor,
    node: Node,
}

impl<B: Backend> fmt::Debug for GTensor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GTensor({:?} {:?})", self.node, self.value)
    }
}

impl<B: Backend> GTensor<B> {
    /// A tensor no gradient flows into.
    pub fn constant(value: B::Tensor) -> Self {
        Self { value, node: Node::Const }
    }

    /// A new trainable parameter.
    pub fn param(value: B::Tensor) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self { value, node: Node::Param(ParamId(NEXT.fetch_add(1, Ordering::Relaxed))) }
    }

    pub fn value(&self) -> &B::Tensor {
        &self.value
    }

    pub fn into_value(self) -> B::Tensor {
        self.value
    }

    pub fn param_id(&self) -> Option<ParamId> {
        match self.node {
            Node::Param(p) => Some(p),
            _ => None,
        }
    }

    /// A new value for the same parameter (an optimizer update) or constant.
    /// requires: not a recorded tensor.
    pub fn with_value(&self, value: B::Tensor) -> Result<Self> {
        match self.node {
            Node::Var { .. } => Err(Error::invalid("with_value of a recorded tensor")),
            node => Ok(Self { value, node }),
        }
    }

    /// The same value as a constant.
    pub fn detach(&self) -> Self {
        Self::constant(self.value.clone())
    }

    /// Recorded on (or an input of) a tape.
    pub fn is_tracked(&self) -> bool {
        matches!(self.node, Node::Var { .. })
    }
}

/// `Tensor<Grad<B>>` <-> `Tensor<B>` helpers.
pub fn lift<B: Backend>(t: &Tensor<B>) -> Tensor<Grad<B>> {
    Tensor::from_inner(GTensor::constant(t.inner().clone()))
}

pub fn lower<B: Backend>(t: &Tensor<Grad<B>>) -> Tensor<B> {
    Tensor::from_inner(t.inner().value.clone())
}

// ---- the tape ------------------------------------------------------------------

type Backward<B> = Box<dyn FnOnce(&[Option<<B as Backend>::Tensor>]) -> Result<Vec<Option<<B as Backend>::Tensor>>>>;

struct Entry<B: Backend> {
    /// Node, shape and dtype of each input.
    inputs: Vec<(Node, Vec<usize>, DType)>,
    n_out: usize,
    /// `None` for tape inputs (leaves) and after running.
    backward: Option<Backward<B>>,
    leaf: bool,
    /// Where the op was recorded (for [`profile`]).
    site: &'static Location<'static>,
}

struct TapeState<B: Backend> {
    id: u64,
    entries: Vec<Entry<B>>,
}

thread_local! {
    static TAPE: RefCell<Option<Box<dyn Any>>> = const { RefCell::new(None) };
}

static NEXT_TAPE: AtomicU64 = AtomicU64::new(1);

/// A recording session on the current thread (at most one at a time).
/// Ops on tracked tensors are recorded until [`backward`](Self::backward) or
/// drop. Not `Send`: recording is per thread.
pub struct Tape<B: Backend> {
    id: u64,
    _not_send: PhantomData<(B, *const ())>,
}

impl<B: Backend> Tape<B> {
    pub fn start() -> Result<Self> {
        TAPE.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_some() {
                return Err(Error::invalid("a tape is already recording on this thread"));
            }
            let id = NEXT_TAPE.fetch_add(1, Ordering::Relaxed);
            *slot = Some(Box::new(TapeState::<B> { id, entries: Vec::new() }));
            Ok(Self { id, _not_send: PhantomData })
        })
    }

    /// A tape input whose gradient [`Gradients::get`] reports.
    #[track_caller]
    pub fn input(&self, value: B::Tensor) -> Result<GTensor<B>> {
        let site = Location::caller();
        with_state::<B, _>(self.id, |st| {
            let idx = st.entries.len() as u32;
            st.entries.push(Entry { inputs: Vec::new(), n_out: 1, backward: None, leaf: true, site });
            Ok(GTensor { value, node: Node::Var { tape: st.id, idx, out: 0 } })
        })
    }

    /// Recorded ops so far.
    pub fn len(&self) -> usize {
        with_state::<B, _>(self.id, |st| Ok(st.entries.len())).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Back-propagate `seeds` (output, cotangent of the output's shape) and
    /// end the recording. Each recorded rule runs at most once, newest first,
    /// and is freed right after.
    pub fn backward(self, seeds: &[(&GTensor<B>, B::Tensor)]) -> Result<Gradients<B>> {
        let state = TAPE.with(|cell| {
            let mut slot = cell.borrow_mut();
            match slot.as_ref().and_then(|a| a.downcast_ref::<TapeState<B>>()) {
                Some(st) if st.id == self.id => {
                    Ok(slot.take().expect("checked").downcast::<TapeState<B>>().expect("checked"))
                }
                _ => Err(Error::invalid("tape is not recording")),
            }
        })?;
        let TapeState { id, mut entries } = *state;
        let mut grads: Vec<Vec<Option<B::Tensor>>> = entries.iter().map(|e| vec![None; e.n_out]).collect();
        let mut params: HashMap<ParamId, B::Tensor> = HashMap::new();
        for (t, g) in seeds {
            let (shape, dtype) = (B::shape(&t.value), B::dtype(&t.value));
            route::<B>(id, t.node, &shape, dtype, g.clone(), &mut grads, &mut params)?;
        }
        for i in (0..entries.len()).rev() {
            let Some(f) = entries[i].backward.take() else { continue };
            let gs = std::mem::take(&mut grads[i]);
            if gs.iter().all(Option::is_none) {
                continue;
            }
            let timer = profile::enabled().then(Instant::now);
            let gin = f(&gs)?;
            let e = &entries[i];
            if let Some(t) = timer {
                B::eval(&gin.iter().flatten().collect::<Vec<_>>())?;
                profile::add(e.site, t.elapsed().as_secs_f64());
            }
            if gin.len() != e.inputs.len() {
                return Err(Error::invalid(format!(
                    "backward rule returned {} of {} grads",
                    gin.len(),
                    e.inputs.len()
                )));
            }
            for ((node, shape, dtype), g) in e.inputs.iter().zip(gin) {
                if let Some(g) = g {
                    route::<B>(id, *node, shape, *dtype, g, &mut grads, &mut params)?;
                }
            }
        }
        let inputs = entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.leaf)
            .filter_map(|(i, _)| grads[i][0].take().map(|g| (i as u32, g)))
            .collect();
        Ok(Gradients { tape: id, inputs, params })
    }
}

impl<B: Backend> Drop for Tape<B> {
    fn drop(&mut self) {
        let _ = TAPE.try_with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.as_ref().and_then(|a| a.downcast_ref::<TapeState<B>>()).is_some_and(|st| st.id == self.id) {
                *slot = None;
            }
        });
    }
}

/// Gradients of tape inputs and parameters (absent: no path to a seed).
pub struct Gradients<B: Backend> {
    tape: u64,
    inputs: HashMap<u32, B::Tensor>,
    params: HashMap<ParamId, B::Tensor>,
}

impl<B: Backend> Gradients<B> {
    /// Gradient of a tape input or parameter.
    pub fn get(&self, t: &GTensor<B>) -> Option<&B::Tensor> {
        match t.node {
            Node::Var { tape, idx, .. } if tape == self.tape => self.inputs.get(&idx),
            Node::Param(p) => self.params.get(&p),
            _ => None,
        }
    }

    pub fn param(&self, p: ParamId) -> Option<&B::Tensor> {
        self.params.get(&p)
    }

    pub fn into_params(self) -> HashMap<ParamId, B::Tensor> {
        self.params
    }
}

/// Add `g` (checked against the target's shape, cast to its dtype) to the
/// gradient of `node`.
fn route<B: Backend>(
    tape: u64,
    node: Node,
    shape: &[usize],
    dtype: DType,
    g: B::Tensor,
    grads: &mut [Vec<Option<B::Tensor>>],
    params: &mut HashMap<ParamId, B::Tensor>,
) -> Result<()> {
    if B::shape(&g) != shape {
        return Err(Error::shape(format!("gradient {:?} for a {shape:?} tensor", B::shape(&g))));
    }
    let g = if B::dtype(&g) == dtype { g } else { B::cast(&g, dtype)? };
    let add = |acc: B::Tensor| B::binary(BinaryOp::Add, &acc, &g);
    match node {
        Node::Const => {}
        Node::Param(p) => {
            let sum = match params.remove(&p) {
                Some(acc) => add(acc)?,
                None => g.clone(),
            };
            params.insert(p, sum);
        }
        Node::Var { tape: t, idx, out } => {
            if t != tape {
                return Err(Error::invalid("gradient into a tensor of another tape"));
            }
            let slot = &mut grads[idx as usize][out as usize];
            *slot = Some(match slot.take() {
                Some(acc) => add(acc)?,
                None => g.clone(),
            });
        }
    }
    Ok(())
}

fn with_state<B: Backend, R>(id: u64, f: impl FnOnce(&mut TapeState<B>) -> Result<R>) -> Result<R> {
    TAPE.with(|cell| {
        let mut slot = cell.borrow_mut();
        match slot.as_mut().and_then(|a| a.downcast_mut::<TapeState<B>>()) {
            Some(st) if st.id == id => f(st),
            _ => Err(Error::invalid("tape is not recording")),
        }
    })
}

/// Which inputs carry gradient, or `None` when the op is not recorded (no
/// tape, or only constants).
fn tracked<B: Backend>(inputs: &[&GTensor<B>]) -> Result<Option<Vec<bool>>> {
    if inputs.iter().all(|t| t.node == Node::Const) {
        return Ok(None);
    }
    TAPE.with(|cell| {
        let slot = cell.borrow();
        let Some(any) = slot.as_ref() else { return Ok(None) };
        let Some(st) = any.downcast_ref::<TapeState<B>>() else {
            return Err(Error::invalid("the recording tape belongs to another backend"));
        };
        if inputs.iter().any(|t| matches!(t.node, Node::Var { tape, .. } if tape != st.id)) {
            return Err(Error::invalid("tensor of a finished tape used while recording"));
        }
        Ok(Some(inputs.iter().map(|t| t.node != Node::Const).collect()))
    })
}

#[track_caller]
fn record<B: Backend>(inputs: &[&GTensor<B>], outs: Vec<B::Tensor>, backward: Backward<B>) -> Vec<GTensor<B>> {
    let site = Location::caller();
    let metas = inputs.iter().map(|t| (t.node, B::shape(&t.value), B::dtype(&t.value))).collect();
    TAPE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let st = slot.as_mut().and_then(|a| a.downcast_mut::<TapeState<B>>()).expect("checked by tracked()");
        let idx = st.entries.len() as u32;
        st.entries.push(Entry { inputs: metas, n_out: outs.len(), backward: Some(backward), leaf: false, site });
        let tape = st.id;
        outs.into_iter()
            .enumerate()
            .map(|(o, value)| GTensor { value, node: Node::Var { tape, idx, out: o as u32 } })
            .collect()
    })
}

/// Record a single-output op: `make(needs)` builds the rule from which
/// inputs need gradients.
#[track_caller]
fn op1<B: Backend>(
    inputs: &[&GTensor<B>],
    out: B::Tensor,
    make: impl FnOnce(Vec<bool>) -> Backward<B>,
) -> Result<GTensor<B>> {
    match tracked(inputs)? {
        Some(needs) if B::dtype(&out).is_float() => Ok(record(inputs, vec![out], make(needs)).pop().expect("one")),
        _ => Ok(GTensor::constant(out)),
    }
}

fn unsupported<B: Backend>(op: &str, inputs: &[&GTensor<B>]) -> Result<()> {
    match tracked(inputs)? {
        Some(_) => Err(Error::unsupported(format!("no gradient through {op}"))),
        None => Ok(()),
    }
}

/// Rule helper: the single output gradient.
fn g0<B: Backend>(gs: &[Option<B::Tensor>]) -> T<B> {
    T::from_inner(gs[0].clone().expect("rules run only with an output gradient"))
}

// ---- tensor math for rules ---------------------------------------------------------

type T<B> = Tensor<B>;

fn wrap<B: Backend>(t: &B::Tensor) -> T<B> {
    T::from_inner(t.clone())
}

fn f32<B: Backend>(t: &T<B>) -> Result<T<B>> {
    if t.dtype() == DType::F32 { Ok(t.clone()) } else { t.cast(DType::F32) }
}

fn some<B: Backend>(need: bool, f: impl FnOnce() -> Result<T<B>>) -> Result<Option<B::Tensor>> {
    if need { Ok(Some(f()?.into_inner())) } else { Ok(None) }
}

/// Sum `g` down to `shape` (the adjoint of broadcasting), in f32.
fn sum_to<B: Backend>(g: T<B>, shape: &[usize]) -> Result<T<B>> {
    let gs = g.shape();
    if gs == shape {
        return Ok(g);
    }
    let extra = gs.len().checked_sub(shape.len()).ok_or_else(|| Error::shape(format!("sum {gs:?} to {shape:?}")))?;
    let mut g = f32(&g)?;
    for _ in 0..extra {
        g = g.sum(0, false)?;
    }
    for (i, &d) in shape.iter().enumerate() {
        if d == 1 && g.shape()[i] != 1 {
            g = g.sum(i as isize, true)?;
        }
    }
    if g.shape() != shape {
        return Err(Error::shape(format!("sum {gs:?} to {shape:?}")));
    }
    Ok(g)
}

/// Sum over every axis but the last: `(.., n)` -> `(n,)`, in f32.
fn sum_rows<B: Backend>(g: &T<B>) -> Result<T<B>> {
    let n = *g.shape().last().ok_or_else(|| Error::shape("sum_rows of a scalar"))?;
    f32(g)?.reshape(&[g.numel() / n.max(1), n])?.sum(0, false)
}

fn scalar<B: Backend>(v: f64) -> Result<T<B>> {
    T::scalar(v, DType::F32)
}

/// Derivative of `act` at `x` (f32).
fn act_grad<B: Backend>(op: UnaryOp, x: &T<B>) -> Result<T<B>> {
    match op {
        UnaryOp::Silu => {
            let s = x.sigmoid()?;
            // s (1 + x (1 - s))
            let one = scalar::<B>(1.0)?;
            s.mul(&one.add(&x.mul(&one.sub(&s)?)?)?)
        }
        UnaryOp::GeluTanh => {
            let c = (2.0 / std::f64::consts::PI).sqrt();
            let x2 = x.square()?;
            let u = x.mul(&scalar::<B>(0.044715)?.mul(&x2)?.add_scalar(1.0)?)?.mul_scalar(c)?;
            let th = u.tanh()?;
            let du = scalar::<B>(3.0 * 0.044715)?.mul(&x2)?.add_scalar(1.0)?.mul_scalar(c)?;
            let one = scalar::<B>(1.0)?;
            let left = one.add(&th)?.mul_scalar(0.5)?;
            let right = x.mul(&one.sub(&th.square()?)?)?.mul(&du)?.mul_scalar(0.5)?;
            left.add(&right)
        }
        UnaryOp::Sigmoid => {
            let s = x.sigmoid()?;
            s.mul(&scalar::<B>(1.0)?.sub(&s)?)
        }
        UnaryOp::Tanh => scalar::<B>(1.0)?.sub(&x.tanh()?.square()?),
        other => Err(Error::unsupported(format!("no gradient for activation {other:?}"))),
    }
}

/// `rms_norm` backward (f32): returns `(dx, dw)` for `y = x r w`,
/// `r = rsqrt(mean(x^2) + eps)`.
fn rms_backward<B: Backend>(x: &T<B>, w: &T<B>, eps: f32, g: &T<B>, need_w: bool) -> Result<(T<B>, Option<T<B>>)> {
    let xf = f32(x)?;
    let r = xf.square()?.mean(-1, true)?.add_scalar(eps as f64)?.rsqrt()?;
    let n = xf.mul(&r)?;
    let gf = f32(g)?;
    let gn = gf.mul(&f32(w)?)?;
    let proj = gn.mul(&n)?.mean(-1, true)?;
    #[cfg(feature = "flaws")]
    let proj = if flaw() == GradFlaw::RmsNoMean { proj.mul_scalar(0.0)? } else { proj };
    let dx = r.mul(&gn.sub(&n.mul(&proj)?)?)?;
    let dw = if need_w { Some(sum_rows(&gf.mul(&n)?)?) } else { None };
    Ok((dx, dw))
}

/// Adjoint of the rotate-half rotary embedding: `g cos + R^T (g sin)` with
/// `R^T [u1, u2] = [u2, -u1]` (f32).
fn rope_backward<B: Backend>(g: &T<B>, cos: &T<B>, sin: &T<B>) -> Result<T<B>> {
    let gf = f32(g)?;
    let d = gf.dim(-1)?;
    let gs = gf.mul(&f32(sin)?)?;
    let (u1, u2) = (gs.slice(-1, 0, d / 2)?, gs.slice(-1, d / 2, d)?);
    #[cfg(feature = "flaws")]
    if flaw() == GradFlaw::RopeForwardRotation {
        let rot = T::concat(&[&u2.neg()?, &u1], -1)?;
        return gf.mul(&f32(cos)?)?.add(&rot);
    }
    let rot = T::concat(&[&u2, &u1.neg()?], -1)?;
    gf.mul(&f32(cos)?)?.add(&rot)
}

#[derive(Clone, Debug)]
enum OwnedMask {
    None,
    Causal,
    Segments(Vec<usize>),
}

impl OwnedMask {
    fn new(m: AttnMask<'_>) -> Self {
        match m {
            AttnMask::None => Self::None,
            AttnMask::Causal => Self::Causal,
            AttnMask::Segments(cu) => Self::Segments(cu.to_vec()),
        }
    }

    fn get(&self) -> AttnMask<'_> {
        match self {
            Self::None => AttnMask::None,
            Self::Causal => AttnMask::Causal,
            Self::Segments(cu) => AttnMask::Segments(cu),
        }
    }
}

/// f32 elements per `(B, Hq, rows, S)` score block of the SDPA backward.
const SDPA_BLOCK: usize = 16 << 20;
/// Query rows per block at most (finer blocks skip more of a causal mask).
const SDPA_ROWS: usize = 256;

/// SDPA backward: recompute the probabilities in query-row blocks (f32) and
/// return `(dq, dk, dv)`. A causal block only multiplies the keys it can
/// see, and its mask is zeros then one lower triangle (built once). As in
/// FlashAttention-2, the softmax row term `rowsum(P * dP)` is taken as
/// `rowsum(dO * O)` from the forward output `y`, and the scale rides on the
/// (small) `q` side, so each score block sees as few elementwise passes as
/// possible.
#[allow(clippy::too_many_arguments)]
fn sdpa_backward<B: Backend>(
    q: &T<B>,
    k: &T<B>,
    v: &T<B>,
    y: &T<B>,
    g: &T<B>,
    scale: f32,
    mask: &OwnedMask,
    needs: &[bool],
) -> Result<[Option<B::Tensor>; 3]> {
    let (qs, ks) = (q.shape(), k.shape());
    let (&[b, hq, l, d], &[_, hkv, s, _]) = (&qs[..], &ks[..]) else {
        return Err(Error::shape(format!("sdpa backward q {qs:?} k {ks:?}")));
    };
    let rep = hq / hkv;
    let q5 = f32(q)?.mul_scalar(scale as f64)?.reshape(&[b, hkv, rep, l, d])?;
    let k5 = f32(k)?.reshape(&[b, hkv, 1, s, d])?;
    let v5 = f32(v)?.reshape(&[b, hkv, 1, s, d])?;
    let g5 = f32(g)?.reshape(&[b, hkv, rep, l, d])?;
    let rowsum = g5.mul(&f32(y)?.reshape(&[b, hkv, rep, l, d])?)?.sum(-1, true)?;
    #[cfg(feature = "flaws")]
    let rowsum = if flaw() == GradFlaw::SdpaNoRowsum { rowsum.mul_scalar(0.0)? } else { rowsum };
    let rows = (SDPA_BLOCK / (b * hq * s).max(1)).clamp(1, SDPA_ROWS).min(l.max(1));
    // Causal and bottom-right aligned: row i sees keys j <= i + off.
    let causal = matches!(mask, OwnedMask::Causal) && s >= l;
    let off = s - l.min(s);
    let tri = match causal {
        true => {
            let t: Vec<f32> =
                (0..rows).flat_map(|i| (0..rows).map(move |j| if j <= i { 0.0 } else { f32::NEG_INFINITY })).collect();
            Some(T::<B>::from_f32(&t, &[rows, rows])?)
        }
        false => None,
    };
    let pad = |part: T<B>, s1: usize| -> Result<T<B>> {
        if s1 == s {
            return Ok(part);
        }
        let zeros = T::<B>::zeros(&[b, hkv, s - s1, d], DType::F32)?;
        T::concat(&[&part, &zeros], 2)
    };
    let (mut dqs, mut dk, mut dv) = (Vec::new(), None::<T<B>>, None::<T<B>>);
    let mut l0 = 0;
    while l0 < l {
        let l1 = (l0 + rows).min(l);
        let n = l1 - l0;
        let s1 = if causal { l1 + off } else { s };
        let (kc, vc) = if s1 == s { (k5.clone(), v5.clone()) } else { (k5.slice(3, 0, s1)?, v5.slice(3, 0, s1)?) };
        let qc = q5.slice(3, l0, l1)?;
        let gc = g5.slice(3, l0, l1)?;
        let mut sc = qc.matmul(&kc.transpose(-1, -2)?)?;
        if let Some(tri) = &tri {
            let t = if n == rows { tri.clone() } else { tri.slice(0, 0, n)?.slice(1, 0, n)? };
            let m = match l0 + off {
                0 => t,
                w => T::concat(&[&T::<B>::zeros(&[n, w], DType::F32)?, &t], 1)?,
            };
            sc = sc.add(&m)?;
        } else if !matches!(mask, OwnedMask::None) {
            let m = mask.get();
            let add: Vec<f32> = (l0..l1)
                .flat_map(|i| (0..s).map(move |j| if m.allows(l, s, i, j) { 0.0 } else { f32::NEG_INFINITY }))
                .collect();
            sc = sc.add(&T::from_f32(&add, &[n, s])?)?;
        }
        let p = sc.softmax(-1)?;
        let dp = gc.matmul(&vc.transpose(-1, -2)?)?;
        // dS / scale; `qc` already carries the scale for dK.
        let ds = p.mul(&dp.sub(&rowsum.slice(3, l0, l1)?)?)?;
        let mut done = Vec::new();
        if needs[0] {
            let dq = ds.matmul(&kc)?.mul_scalar(scale as f64)?;
            done.push(dq.clone());
            dqs.push(dq);
        }
        if needs[1] {
            let part = pad(ds.transpose(-1, -2)?.matmul(&qc)?.sum(2, false)?, s1)?;
            let acc = match dk.take() {
                Some(a) => a.add(&part)?,
                None => part,
            };
            done.push(acc.clone());
            dk = Some(acc);
        }
        if needs[2] {
            let part = pad(p.transpose(-1, -2)?.matmul(&gc)?.sum(2, false)?, s1)?;
            let acc = match dv.take() {
                Some(a) => a.add(&part)?,
                None => part,
            };
            done.push(acc.clone());
            dv = Some(acc);
        }
        // Bound the live score blocks on lazy backends.
        if l1 < l {
            B::eval(&done.iter().map(|t| t.inner()).collect::<Vec<_>>())?;
        }
        l0 = l1;
    }
    let dq = match needs[0] {
        true => Some(T::concat(&dqs.iter().collect::<Vec<_>>(), 3)?.reshape(&[b, hq, l, d])?.into_inner()),
        false => None,
    };
    Ok([dq, dk.map(T::into_inner), dv.map(T::into_inner)])
}

/// Opt-in per-rule timing of [`Tape::backward`] on this thread, keyed by
/// the source line that recorded the op. Enabling it evaluates every rule's
/// gradients eagerly (serializing lazy backends), so it measures, not runs
/// fast.
pub mod profile {
    use super::*;

    /// `(file, line)` -> `(seconds, calls)`.
    type Sites = HashMap<(&'static str, u32), (f64, usize)>;

    thread_local! {
        static PROFILE: RefCell<Option<Sites>> = const { RefCell::new(None) };
    }

    pub fn enable() {
        PROFILE.with(|p| *p.borrow_mut() = Some(HashMap::new()));
    }

    pub(super) fn enabled() -> bool {
        PROFILE.with(|p| p.borrow().is_some())
    }

    pub(super) fn add(site: &'static Location<'static>, secs: f64) {
        PROFILE.with(|p| {
            if let Some(m) = p.borrow_mut().as_mut() {
                let e = m.entry((site.file(), site.line())).or_default();
                e.0 += secs;
                e.1 += 1;
            }
        });
    }

    /// Stop profiling; `(site, seconds, calls)` by descending time.
    pub fn take() -> Vec<(String, f64, usize)> {
        let m = PROFILE.with(|p| p.borrow_mut().take()).unwrap_or_default();
        let mut v: Vec<_> = m.into_iter().map(|((f, l), (s, n))| (format!("{f}:{l}"), s, n)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }
}

// ---- deliberate flaws ----------------------------------------------------------------

/// Broken backward rules the gradient suite must catch (`flaws` feature).
#[cfg(feature = "flaws")]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GradFlaw {
    None,
    /// RMSNorm backward without the projection (mean) term.
    RmsNoMean,
    /// Rotary backward applies the forward rotation instead of its transpose.
    RopeForwardRotation,
    /// SDPA backward drops the softmax-normalization term.
    SdpaNoRowsum,
    /// Matmul backward for the right operand forgets the transpose of `a`.
    MatmulNoTranspose,
}

#[cfg(feature = "flaws")]
thread_local! {
    static FLAW: std::cell::Cell<GradFlaw> = const { std::cell::Cell::new(GradFlaw::None) };
}

/// Inject a flaw on this thread (tests only).
#[cfg(feature = "flaws")]
pub fn set_flaw(f: GradFlaw) {
    FLAW.with(|c| c.set(f));
}

#[cfg(feature = "flaws")]
fn flaw() -> GradFlaw {
    FLAW.with(|c| c.get())
}

// ---- the backend --------------------------------------------------------------------

fn vals<B: Backend>(ts: &[&GTensor<B>]) -> Vec<B::Tensor> {
    ts.iter().map(|t| t.value.clone()).collect()
}

impl<B: Backend> Backend for Grad<B> {
    type Tensor = GTensor<B>;
    const NAME: &'static str = "grad";

    fn from_host(data: HostData<'_>, shape: &[usize]) -> Result<GTensor<B>> {
        B::from_host(data, shape).map(GTensor::constant)
    }
    fn to_host_f32(t: &GTensor<B>) -> Result<Vec<f32>> {
        B::to_host_f32(&t.value)
    }
    fn to_host_i32(t: &GTensor<B>) -> Result<Vec<i32>> {
        B::to_host_i32(&t.value)
    }
    fn shape(t: &GTensor<B>) -> Vec<usize> {
        B::shape(&t.value)
    }
    fn dtype(t: &GTensor<B>) -> DType {
        B::dtype(&t.value)
    }
    fn full(shape: &[usize], value: f64, dtype: DType) -> Result<GTensor<B>> {
        B::full(shape, value, dtype).map(GTensor::constant)
    }
    fn eval(ts: &[&GTensor<B>]) -> Result<()> {
        B::eval(&ts.iter().map(|t| &t.value).collect::<Vec<_>>())
    }
    fn async_eval(ts: &[&GTensor<B>]) -> Result<()> {
        B::async_eval(&ts.iter().map(|t| &t.value).collect::<Vec<_>>())
    }

    // ---- layout ----

    fn cast(t: &GTensor<B>, dtype: DType) -> Result<GTensor<B>> {
        let y = B::cast(&t.value, dtype)?;
        if !B::dtype(&t.value).is_float() {
            return Ok(GTensor::constant(y));
        }
        op1(&[t], y, |_| Box::new(|gs| Ok(vec![gs[0].clone()])))
    }
    fn reshape(t: &GTensor<B>, shape: &[usize]) -> Result<GTensor<B>> {
        let y = B::reshape(&t.value, shape)?;
        let s0 = B::shape(&t.value);
        op1(&[t], y, |_| Box::new(move |gs| Ok(vec![Some(g0::<B>(gs).reshape(&s0)?.into_inner())])))
    }
    fn permute(t: &GTensor<B>, axes: &[usize]) -> Result<GTensor<B>> {
        let y = B::permute(&t.value, axes)?;
        let mut inv = vec![0; axes.len()];
        for (i, &a) in axes.iter().enumerate() {
            inv[a] = i;
        }
        op1(&[t], y, |_| Box::new(move |gs| Ok(vec![Some(g0::<B>(gs).permute(&inv)?.into_inner())])))
    }
    fn slice(t: &GTensor<B>, axis: usize, start: usize, end: usize) -> Result<GTensor<B>> {
        let y = B::slice(&t.value, axis, start, end)?;
        let shape = B::shape(&t.value);
        op1(&[t], y, |_| {
            Box::new(move |gs| {
                let g = g0::<B>(gs);
                let pad = |n: usize| {
                    let mut s = shape.clone();
                    s[axis] = n;
                    T::<B>::zeros(&s, g.dtype())
                };
                let mut parts = Vec::new();
                if start > 0 {
                    parts.push(pad(start)?);
                }
                parts.push(g.clone());
                if end < shape[axis] {
                    parts.push(pad(shape[axis] - end)?);
                }
                let full =
                    if parts.len() == 1 { g } else { T::concat(&parts.iter().collect::<Vec<_>>(), axis as isize)? };
                Ok(vec![Some(full.into_inner())])
            })
        })
    }
    fn concat(ts: &[&GTensor<B>], axis: usize) -> Result<GTensor<B>> {
        let y = B::concat(&ts.iter().map(|t| &t.value).collect::<Vec<_>>(), axis)?;
        let sizes: Vec<usize> = ts.iter().map(|t| B::shape(&t.value)[axis]).collect();
        op1(ts, y, |needs| {
            Box::new(move |gs| {
                let g = g0::<B>(gs);
                let mut at = 0;
                sizes
                    .iter()
                    .zip(&needs)
                    .map(|(&n, &need)| {
                        at += n;
                        some(need, || g.slice(axis as isize, at - n, at))
                    })
                    .collect()
            })
        })
    }
    fn broadcast_to(t: &GTensor<B>, shape: &[usize]) -> Result<GTensor<B>> {
        let y = B::broadcast_to(&t.value, shape)?;
        let s0 = B::shape(&t.value);
        op1(&[t], y, |_| Box::new(move |gs| Ok(vec![Some(sum_to(g0::<B>(gs), &s0)?.into_inner())])))
    }

    // ---- elementwise / reductions ----

    fn unary(op: UnaryOp, t: &GTensor<B>) -> Result<GTensor<B>> {
        if op == UnaryOp::GeluErf {
            unsupported(&format!("{op:?}"), &[t])?;
        }
        let y = B::unary(op, &t.value)?;
        let (x, yv) = (t.value.clone(), y.clone());
        op1(&[t], y, |_| {
            Box::new(move |gs| {
                let g = f32(&g0::<B>(gs))?;
                let (x, y) = (f32(&wrap::<B>(&x))?, f32(&wrap::<B>(&yv))?);
                let dx = match op {
                    UnaryOp::Neg => g.neg()?,
                    UnaryOp::Exp => g.mul(&y)?,
                    UnaryOp::Log => g.div(&x)?,
                    UnaryOp::Sqrt => g.mul_scalar(0.5)?.div(&y)?,
                    UnaryOp::Rsqrt => g.mul(&y.mul(&y)?.mul(&y)?)?.mul_scalar(-0.5)?,
                    UnaryOp::Square => g.mul(&x)?.mul_scalar(2.0)?,
                    UnaryOp::Abs => g.mul(&x.div(&x.abs()?.maximum(&scalar::<B>(1e-30)?)?)?)?,
                    UnaryOp::Sin => g.mul(&x.cos()?)?,
                    UnaryOp::Cos => g.mul(&x.sin()?)?.neg()?,
                    UnaryOp::Tanh | UnaryOp::Sigmoid | UnaryOp::Silu | UnaryOp::GeluTanh => {
                        g.mul(&act_grad::<B>(op, &x)?)?
                    }
                    UnaryOp::GeluErf => unreachable!("rejected above"),
                };
                Ok(vec![Some(dx.into_inner())])
            })
        })
    }

    fn binary(op: BinaryOp, a: &GTensor<B>, b: &GTensor<B>) -> Result<GTensor<B>> {
        if matches!(op, BinaryOp::Maximum | BinaryOp::Minimum) {
            unsupported(&format!("{op:?}"), &[a, b])?;
        }
        let y = B::binary(op, &a.value, &b.value)?;
        let (av, bv) = (a.value.clone(), b.value.clone());
        op1(&[a, b], y, |needs| {
            Box::new(move |gs| {
                let g = g0::<B>(gs);
                let (a, b) = (wrap::<B>(&av), wrap::<B>(&bv));
                let (sa, sb) = (a.shape(), b.shape());
                let (ga, gb) = match op {
                    BinaryOp::Add => {
                        (some(needs[0], || sum_to(g.clone(), &sa))?, some(needs[1], || sum_to(g.clone(), &sb))?)
                    }
                    BinaryOp::Sub => {
                        (some(needs[0], || sum_to(g.clone(), &sa))?, some(needs[1], || sum_to(g.neg()?, &sb))?)
                    }
                    BinaryOp::Mul => {
                        (some(needs[0], || sum_to(g.mul(&b)?, &sa))?, some(needs[1], || sum_to(g.mul(&a)?, &sb))?)
                    }
                    BinaryOp::Div => {
                        let (gf, af, bf) = (f32(&g)?, f32(&a)?, f32(&b)?);
                        (
                            some(needs[0], || sum_to(gf.div(&bf)?, &sa))?,
                            some(needs[1], || sum_to(gf.mul(&af)?.div(&bf.square()?)?.neg()?, &sb))?,
                        )
                    }
                    BinaryOp::Maximum | BinaryOp::Minimum => unreachable!("rejected above"),
                };
                Ok(vec![ga, gb])
            })
        })
    }

    fn reduce(op: ReduceOp, t: &GTensor<B>, axis: usize, keepdim: bool) -> Result<GTensor<B>> {
        if op == ReduceOp::Max {
            unsupported("Max", &[t])?;
        }
        let y = B::reduce(op, &t.value, axis, keepdim)?;
        let shape = B::shape(&t.value);
        op1(&[t], y, |_| {
            Box::new(move |gs| {
                let mut kept = shape.clone();
                kept[axis] = 1;
                let mut g = f32(&g0::<B>(gs))?.reshape(&kept)?;
                if op == ReduceOp::Mean {
                    g = g.mul_scalar(1.0 / shape[axis].max(1) as f64)?;
                }
                Ok(vec![Some(g.broadcast_to(&shape)?.into_inner())])
            })
        })
    }

    // ---- linear algebra / indexing ----

    fn matmul(a: &GTensor<B>, b: &GTensor<B>) -> Result<GTensor<B>> {
        let y = B::matmul(&a.value, &b.value)?;
        let (av, bv) = (a.value.clone(), b.value.clone());
        op1(&[a, b], y, |needs| {
            Box::new(move |gs| {
                let g = g0::<B>(gs);
                let (a, b) = (wrap::<B>(&av), wrap::<B>(&bv));
                let (sa, sb) = (a.shape(), b.shape());
                let ga = some(needs[0], || sum_to(g.matmul(&b.transpose(-1, -2)?)?, &sa))?;
                let gb = some(needs[1], || {
                    #[cfg(feature = "flaws")]
                    if flaw() == GradFlaw::MatmulNoTranspose && sa.len() == 2 && sa[0] == sa[1] {
                        return sum_to(a.matmul(&g)?, &sb);
                    }
                    if sb.len() == 2 && sa.len() > 2 {
                        let (k, n) = (sb[0], sb[1]);
                        let a2 = a.reshape(&[a.numel() / k, k])?;
                        return a2.transpose(0, 1)?.matmul(&g.reshape(&[g.numel() / n, n])?);
                    }
                    sum_to(a.transpose(-1, -2)?.matmul(&g)?, &sb)
                })?;
                Ok(vec![ga, gb])
            })
        })
    }

    fn gather(table: &GTensor<B>, ids: &GTensor<B>) -> Result<GTensor<B>> {
        let y = B::gather(&table.value, &ids.value)?;
        let (tshape, idv) = (B::shape(&table.value), ids.value.clone());
        op1(&[table, ids], y, |needs| {
            Box::new(move |gs| {
                let g = g0::<B>(gs);
                let gt = some(needs[0], || {
                    let (v, d) = (tshape[0], tshape[1]);
                    let ids: Vec<i32> = B::to_host_i32(&idv)?;
                    let g2 = g.reshape(&[ids.len(), d])?;
                    let mut seen = vec![false; v];
                    let distinct = ids.iter().all(|&i| !std::mem::replace(&mut seen[i as usize], true));
                    if distinct {
                        let idx = T::<B>::from_i32(&ids, &[ids.len()])?;
                        return T::zeros(&[v, d], g.dtype())?.scatter_rows(&idx, &g2);
                    }
                    let gh = g2.to_vec_f32()?;
                    let mut acc = vec![0.0f32; v * d];
                    for (r, &i) in ids.iter().enumerate() {
                        for (a, x) in acc[i as usize * d..][..d].iter_mut().zip(&gh[r * d..][..d]) {
                            *a += x;
                        }
                    }
                    T::from_f32(&acc, &[v, d])
                })?;
                Ok(vec![gt, None])
            })
        })
    }

    // ---- fused ----

    fn softmax(t: &GTensor<B>, axis: usize) -> Result<GTensor<B>> {
        let y = B::softmax(&t.value, axis)?;
        let yv = y.clone();
        op1(&[t], y, |_| {
            Box::new(move |gs| {
                let (g, y) = (f32(&g0::<B>(gs))?, f32(&wrap::<B>(&yv))?);
                let ax = axis as isize;
                Ok(vec![Some(y.mul(&g.sub(&g.mul(&y)?.sum(ax, true)?)?)?.into_inner())])
            })
        })
    }

    fn linear(x: &GTensor<B>, w: &GTensor<B>, b: Option<&GTensor<B>>) -> Result<GTensor<B>> {
        let y = B::linear(&x.value, &w.value, b.map(|b| &b.value))?;
        let (xv, wv) = (x.value.clone(), w.value.clone());
        let mut ins = vec![x, w];
        ins.extend(b);
        op1(&ins, y, |needs| {
            Box::new(move |gs| {
                let g = g0::<B>(gs);
                let (x, w) = (wrap::<B>(&xv), wrap::<B>(&wv));
                let gx = some(needs[0], || g.matmul(&w))?;
                let gw = some(needs[1], || {
                    let (o, i) = (w.dim(0)?, w.dim(1)?);
                    let g2 = g.reshape(&[g.numel() / o, o])?;
                    g2.transpose(0, 1)?.matmul(&x.reshape(&[x.numel() / i, i])?)
                })?;
                let mut out = vec![gx, gw];
                if needs.len() == 3 {
                    out.push(some(needs[2], || sum_rows(&g))?);
                }
                Ok(out)
            })
        })
    }

    fn rms_norm(x: &GTensor<B>, w: &GTensor<B>, eps: f32) -> Result<GTensor<B>> {
        let y = B::rms_norm(&x.value, &w.value, eps)?;
        let (xv, wv) = (x.value.clone(), w.value.clone());
        op1(&[x, w], y, |needs| {
            Box::new(move |gs| {
                let (dx, dw) = rms_backward(&wrap::<B>(&xv), &wrap::<B>(&wv), eps, &g0::<B>(gs), needs[1])?;
                Ok(vec![needs[0].then(|| dx.into_inner()), dw.map(T::into_inner)])
            })
        })
    }

    fn add_rms_norm(x: &GTensor<B>, r: &GTensor<B>, w: &GTensor<B>, eps: f32) -> Result<(GTensor<B>, GTensor<B>)> {
        let (s, n) = B::add_rms_norm(&x.value, &r.value, &w.value, eps)?;
        let Some(needs) = tracked(&[x, r, w])? else {
            return Ok((GTensor::constant(s), GTensor::constant(n)));
        };
        let (sv, wv) = (s.clone(), w.value.clone());
        let (xs, rs) = (B::shape(&x.value), B::shape(&r.value));
        let rule: Backward<B> = Box::new(move |gs| {
            let s = wrap::<B>(&sv);
            let mut total = match &gs[0] {
                Some(g) => Some(f32(&wrap::<B>(g))?),
                None => None,
            };
            let mut dw = None;
            if let Some(gn) = &gs[1] {
                let (dx, w) = rms_backward(&s, &wrap::<B>(&wv), eps, &wrap::<B>(gn), needs[2])?;
                dw = w;
                total = Some(match total {
                    Some(t) => t.add(&dx)?,
                    None => dx,
                });
            }
            let total = total.expect("rules run only with an output gradient");
            Ok(vec![
                some(needs[0], || sum_to(total.clone(), &xs))?,
                some(needs[1], || sum_to(total.clone(), &rs))?,
                dw.map(T::into_inner),
            ])
        });
        let mut outs = record(&[x, r, w], vec![s, n], rule);
        let n = outs.pop().expect("two");
        Ok((outs.pop().expect("two"), n))
    }

    fn rms_norm_rope(
        x: &GTensor<B>,
        w: &GTensor<B>,
        eps: f32,
        cos: &GTensor<B>,
        sin: &GTensor<B>,
    ) -> Result<GTensor<B>> {
        unsupported("rotary tables", &[cos, sin])?;
        let y = B::rms_norm_rope(&x.value, &w.value, eps, &cos.value, &sin.value)?;
        let v = vals(&[x, w, cos, sin]);
        op1(&[x, w, cos, sin], y, |needs| {
            Box::new(move |gs| {
                let [x, w, c, s] = [0, 1, 2, 3].map(|i| wrap::<B>(&v[i]));
                let gn = rope_backward(&g0::<B>(gs), &c, &s)?;
                let (dx, dw) = rms_backward(&x, &w, eps, &gn, needs[1])?;
                Ok(vec![needs[0].then(|| dx.into_inner()), dw.map(T::into_inner), None, None])
            })
        })
    }

    fn layer_norm(x: &GTensor<B>, w: Option<&GTensor<B>>, b: Option<&GTensor<B>>, eps: f32) -> Result<GTensor<B>> {
        let y = B::layer_norm(&x.value, w.map(|w| &w.value), b.map(|b| &b.value), eps)?;
        let (xv, wv) = (x.value.clone(), w.map(|w| w.value.clone()));
        let (has_w, has_b) = (w.is_some(), b.is_some());
        let mut ins = vec![x];
        ins.extend(w);
        ins.extend(b);
        op1(&ins, y, |needs| {
            Box::new(move |gs| {
                let g = f32(&g0::<B>(gs))?;
                let xf = f32(&wrap::<B>(&xv))?;
                let xc = xf.sub(&xf.mean(-1, true)?)?;
                let inv = xc.square()?.mean(-1, true)?.add_scalar(eps as f64)?.rsqrt()?;
                let xhat = xc.mul(&inv)?;
                let gh = match &wv {
                    Some(w) => g.mul(&f32(&wrap::<B>(w))?)?,
                    None => g.clone(),
                };
                let mut out = vec![some(needs[0], || {
                    let t = gh.sub(&gh.mean(-1, true)?)?.sub(&xhat.mul(&gh.mul(&xhat)?.mean(-1, true)?)?)?;
                    inv.mul(&t)
                })?];
                let mut k = 1;
                if has_w {
                    out.push(some(needs[k], || sum_rows(&g.mul(&xhat)?))?);
                    k += 1;
                }
                if has_b {
                    out.push(some(needs[k], || sum_rows(&g))?);
                }
                Ok(out)
            })
        })
    }

    fn glu(act: UnaryOp, gate: &GTensor<B>, up: &GTensor<B>) -> Result<GTensor<B>> {
        if !matches!(act, UnaryOp::Silu | UnaryOp::GeluTanh | UnaryOp::Sigmoid | UnaryOp::Tanh) {
            unsupported(&format!("glu {act:?}"), &[gate, up])?;
        }
        let y = B::glu(act, &gate.value, &up.value)?;
        let (gv, uv) = (gate.value.clone(), up.value.clone());
        op1(&[gate, up], y, |needs| {
            Box::new(move |gs| {
                let g = f32(&g0::<B>(gs))?;
                let (x, u) = (wrap::<B>(&gv), wrap::<B>(&uv));
                let (sx, su) = (x.shape(), u.shape());
                let xf = f32(&x)?;
                let dg = some(needs[0], || sum_to(g.mul(&f32(&u)?)?.mul(&act_grad::<B>(act, &xf)?)?, &sx))?;
                let du = some(needs[1], || sum_to(g.mul(&xf.unary(act)?)?, &su))?;
                Ok(vec![dg, du])
            })
        })
    }

    fn rope(x: &GTensor<B>, cos: &GTensor<B>, sin: &GTensor<B>) -> Result<GTensor<B>> {
        unsupported("rotary tables", &[cos, sin])?;
        let y = B::rope(&x.value, &cos.value, &sin.value)?;
        let (c, s) = (cos.value.clone(), sin.value.clone());
        op1(&[x, cos, sin], y, |_| {
            Box::new(move |gs| {
                let dx = rope_backward(&g0::<B>(gs), &wrap::<B>(&c), &wrap::<B>(&s))?;
                Ok(vec![Some(dx.into_inner()), None, None])
            })
        })
    }

    fn sdpa(q: &GTensor<B>, k: &GTensor<B>, v: &GTensor<B>, scale: f32, mask: AttnMask<'_>) -> Result<GTensor<B>> {
        let y = B::sdpa(&q.value, &k.value, &v.value, scale, mask)?;
        let (v3, yv) = (vals(&[q, k, v]), y.clone());
        let mask = OwnedMask::new(mask);
        op1(&[q, k, v], y, |needs| {
            Box::new(move |gs| {
                let [q, k, v] = [0, 1, 2].map(|i| wrap::<B>(&v3[i]));
                Ok(sdpa_backward(&q, &k, &v, &wrap::<B>(&yv), &g0::<B>(gs), scale, &mask, &needs)?.into())
            })
        })
    }

    // ---- paged KV (serving only) ----

    fn scatter_rows(dst: &GTensor<B>, idx: &GTensor<B>, src: &GTensor<B>) -> Result<GTensor<B>> {
        unsupported("scatter_rows", &[dst, idx, src])?;
        B::scatter_rows(&dst.value, &idx.value, &src.value).map(GTensor::constant)
    }

    fn paged_attention(
        q: &GTensor<B>,
        k_pool: &GTensor<B>,
        v_pool: &GTensor<B>,
        meta: &PagedMeta<Self>,
        scale: f32,
    ) -> Result<GTensor<B>> {
        unsupported("paged_attention", &[q, k_pool, v_pool])?;
        let meta = meta.map::<B>(|t| t.value.clone());
        B::paged_attention(&q.value, &k_pool.value, &v_pool.value, &meta, scale).map(GTensor::constant)
    }

    // ---- quantized (frozen weights) ----

    fn dequantize(w: &GTensor<B>, scales: &GTensor<B>, biases: &GTensor<B>, spec: QuantSpec) -> Result<GTensor<B>> {
        unsupported("dequantize", &[w, scales, biases])?;
        B::dequantize(&w.value, &scales.value, &biases.value, spec).map(GTensor::constant)
    }

    fn quantized_matmul(
        x: &GTensor<B>,
        w: &GTensor<B>,
        scales: &GTensor<B>,
        biases: &GTensor<B>,
        spec: QuantSpec,
    ) -> Result<GTensor<B>> {
        unsupported("quantized weights", &[w, scales, biases])?;
        let y = B::quantized_matmul(&x.value, &w.value, &scales.value, &biases.value, spec)?;
        let q = vals(&[w, scales, biases]);
        op1(&[x, w, scales, biases], y, |_| {
            Box::new(move |gs| {
                let g = gs[0].as_ref().expect("output gradient");
                let gx = B::quantized_matmul_rev(g, &q[0], &q[1], &q[2], spec)?;
                Ok(vec![Some(gx), None, None, None])
            })
        })
    }

    fn quantized_matmul_rev(
        g: &GTensor<B>,
        w: &GTensor<B>,
        scales: &GTensor<B>,
        biases: &GTensor<B>,
        spec: QuantSpec,
    ) -> Result<GTensor<B>> {
        unsupported("quantized weights", &[w, scales, biases])?;
        let y = B::quantized_matmul_rev(&g.value, &w.value, &scales.value, &biases.value, spec)?;
        let q = vals(&[w, scales, biases]);
        op1(&[g, w, scales, biases], y, |_| {
            Box::new(move |gs| {
                let d = gs[0].as_ref().expect("output gradient");
                let gg = B::quantized_matmul(d, &q[0], &q[1], &q[2], spec)?;
                Ok(vec![Some(gg), None, None, None])
            })
        })
    }

    fn quantized_gather(
        w: &GTensor<B>,
        scales: &GTensor<B>,
        biases: &GTensor<B>,
        ids: &GTensor<B>,
        spec: QuantSpec,
    ) -> Result<GTensor<B>> {
        unsupported("quantized_gather", &[w, scales, biases])?;
        B::quantized_gather(&w.value, &scales.value, &biases.value, &ids.value, spec).map(GTensor::constant)
    }
}
