//! Operator conformance: every `Backend` method against `archon-reference`.
//!
//! Cases are data ([`Case`] = [`Op`] + host inputs + tolerance), generated from
//! a seed, so the same list runs on the oracle and on the backend under test.
//! Inputs may be uploaded as permuted (non-contiguous) views to exercise
//! stride handling.

use archon_core::{
    AttnMask, Backend, BinaryOp, DType, HostData, PagedMeta, PagedSeq, QuantSpec, ReduceOp, Result, UnaryOp,
};
use archon_reference::Reference;

use crate::{Composed, Report, Rng, Tol};

pub const EXACT: Tol = Tol::new(0.0, 0.0);
const FLOATS: [DType; 3] = [DType::F32, DType::BF16, DType::F16];

/// Elementwise tolerance for results in `dtype`: about two ulps, plus an
/// absolute floor for cancellation in composed ops.
pub fn tol_for(dtype: DType) -> Tol {
    match dtype {
        DType::F32 => Tol::new(2e-5, 2e-5),
        DType::BF16 => Tol::new(3e-2, 1.6e-2),
        DType::F16 => Tol::new(4e-3, 2e-3),
        _ => EXACT,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Mask {
    None,
    Causal,
    Segments(Vec<usize>),
}

impl Mask {
    fn as_mask(&self) -> AttnMask<'_> {
        match self {
            Mask::None => AttnMask::None,
            Mask::Causal => AttnMask::Causal,
            Mask::Segments(cu) => AttnMask::Segments(cu),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Full {
        shape: Vec<usize>,
        value: f64,
        dtype: DType,
    },
    Cast(DType),
    Reshape(Vec<usize>),
    Permute(Vec<usize>),
    Slice {
        axis: usize,
        start: usize,
        end: usize,
    },
    Concat(usize),
    BroadcastTo(Vec<usize>),
    Unary(UnaryOp),
    Binary(BinaryOp),
    Reduce(ReduceOp, usize, bool),
    Matmul,
    Gather,
    Softmax(usize),
    /// Inputs `x, w[, b]`.
    Linear,
    RmsNorm(f32),
    /// Inputs `x, r, w`; the output stacks `(x + r, rms_norm(x + r))` on a
    /// new leading axis.
    AddRmsNorm(f32),
    /// Inputs `x, w, cos, sin`.
    RmsNormRope(f32),
    /// Inputs `x[, w][, b]`.
    LayerNorm {
        eps: f32,
        weight: bool,
        bias: bool,
    },
    Rope,
    /// Inputs `gate, up`.
    Glu(UnaryOp),
    Sdpa {
        scale: f32,
        mask: Mask,
    },
    /// Inputs `q, k, v, g`: `o = sdpa(q, k, v)` on the backend under test,
    /// then `sdpa_backward(q, k, v, o, g)`; the output stacks the flattened
    /// `(dq, dk, dv)`.
    SdpaBackward {
        scale: f32,
        mask: Mask,
    },
    /// Inputs `w, scales, biases`.
    Dequantize(QuantSpec),
    /// Inputs `x, w, scales, biases`.
    QuantizedMatmul(QuantSpec),
    /// Inputs `g, w, scales, biases`.
    QuantizedMatmulRev(QuantSpec),
    /// Inputs `w, scales, biases, ids`.
    QuantizedGather(QuantSpec),
    /// Inputs `dst, idx (i32), src`.
    ScatterRows,
    /// Inputs `q, k_pool, v_pool`; the step's [`PagedMeta`] is built from
    /// these fields on the backend under test.
    PagedAttention {
        scale: f32,
        block_size: usize,
        num_blocks: usize,
        seqs: Vec<PagedSeq>,
    },
}

impl Op {
    /// Operators with a default composition in `archon_core::Backend`.
    pub fn is_fused(&self) -> bool {
        matches!(
            self,
            Op::Softmax(_)
                | Op::Linear
                | Op::RmsNorm(_)
                | Op::AddRmsNorm(_)
                | Op::RmsNormRope(_)
                | Op::LayerNorm { .. }
                | Op::Rope
                | Op::Glu(_)
                | Op::Sdpa { .. }
                | Op::SdpaBackward { .. }
                | Op::Dequantize(_)
                | Op::QuantizedMatmul(_)
                | Op::QuantizedMatmulRev(_)
                | Op::QuantizedGather(_)
                | Op::ScatterRows
                | Op::PagedAttention { .. }
        )
    }
}

/// A host tensor uploaded as `dtype`; integers (including full-range u32
/// words) are carried exactly in `values`.
#[derive(Clone, Debug, PartialEq)]
pub struct Input {
    pub shape: Vec<usize>,
    pub values: Vec<f64>,
    pub dtype: DType,
    /// Permutation applied on device after upload (non-contiguous view).
    pub view: Option<Vec<usize>>,
}

impl Input {
    pub fn new(shape: &[usize], values: Vec<f64>, dtype: DType) -> Self {
        Self { shape: shape.to_vec(), values, dtype, view: None }
    }

    /// Uniformly random u32 words (packed quantization codes).
    pub fn words(rng: &mut Rng, shape: &[usize]) -> Self {
        let n = shape.iter().product();
        Self::new(shape, (0..n).map(|_| (rng.next_u64() >> 32) as f64).collect(), DType::U32)
    }

    /// Random values in `[lo, hi)`, rounded to integers for integer dtypes.
    pub fn random(rng: &mut Rng, shape: &[usize], dtype: DType, lo: f32, hi: f32) -> Self {
        let n = shape.iter().product();
        let mut values: Vec<f64> = rng.vec(n, lo, hi).into_iter().map(f64::from).collect();
        if !dtype.is_float() {
            values.iter_mut().for_each(|v| *v = v.floor());
        }
        Self::new(shape, values, dtype)
    }

    /// Store transposed by `perm` and permute back on device: the logical
    /// tensor is `shape`, but the backend sees a strided view.
    pub fn strided(mut self, perm: &[usize]) -> Self {
        let rank = self.shape.len();
        let mut inv = vec![0; rank];
        for (i, &p) in perm.iter().enumerate() {
            inv[p] = i;
        }
        let stored: Vec<usize> = perm.iter().map(|&p| self.shape[p]).collect();
        let strides = archon_core::shape::strides(&self.shape);
        let mut data = Vec::with_capacity(self.values.len());
        let mut idx = vec![0usize; rank];
        for _ in 0..self.values.len() {
            let src: usize = (0..rank).map(|d| idx[inv[d]] * strides[d]).sum();
            data.push(self.values[src]);
            for d in (0..rank).rev() {
                idx[d] += 1;
                if idx[d] < stored[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        self.values = data;
        self.shape = stored;
        self.view = Some(inv);
        self
    }

    /// The logical tensor as a contiguous input (a strided view undone).
    pub fn contiguous(&self) -> Result<Self> {
        if self.view.is_none() {
            return Ok(self.clone());
        }
        let t = self.upload::<Reference>()?;
        let values = if self.dtype.is_float() {
            Reference::to_host_f32(&Reference::cast(&t, DType::F32)?)?.into_iter().map(f64::from).collect()
        } else {
            Reference::to_host_i32(&t)?.into_iter().map(f64::from).collect()
        };
        Ok(Self::new(&Reference::shape(&t), values, self.dtype))
    }

    /// The input on backend `X` (in its dtype, as a strided view if set).
    pub fn upload<X: Backend>(&self) -> Result<X::Tensor> {
        let t = match self.dtype {
            DType::I32 => {
                X::from_host(HostData::I32(&self.values.iter().map(|&v| v as i32).collect::<Vec<_>>()), &self.shape)?
            }
            DType::U32 => {
                X::from_host(HostData::U32(&self.values.iter().map(|&v| v as u32).collect::<Vec<_>>()), &self.shape)?
            }
            dt => {
                let f: Vec<f32> = self.values.iter().map(|&v| v as f32).collect();
                X::cast(&X::from_host(HostData::F32(&f), &self.shape)?, dt)?
            }
        };
        match &self.view {
            Some(p) => X::permute(&t, p),
            None => Ok(t),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub name: String,
    pub op: Op,
    pub inputs: Vec<Input>,
    pub tol: Tol,
}

/// Run one operator on backend `X`.
pub fn apply<X: Backend>(op: &Op, ins: &[X::Tensor]) -> Result<X::Tensor> {
    match op {
        Op::Full { shape, value, dtype } => X::full(shape, *value, *dtype),
        Op::Cast(dt) => X::cast(&ins[0], *dt),
        Op::Reshape(s) => X::reshape(&ins[0], s),
        Op::Permute(p) => X::permute(&ins[0], p),
        Op::Slice { axis, start, end } => X::slice(&ins[0], *axis, *start, *end),
        Op::Concat(axis) => X::concat(&ins.iter().collect::<Vec<_>>(), *axis),
        Op::BroadcastTo(s) => X::broadcast_to(&ins[0], s),
        Op::Unary(u) => X::unary(*u, &ins[0]),
        Op::Binary(b) => X::binary(*b, &ins[0], &ins[1]),
        Op::Reduce(r, axis, keep) => X::reduce(*r, &ins[0], *axis, *keep),
        Op::Matmul => X::matmul(&ins[0], &ins[1]),
        Op::Gather => X::gather(&ins[0], &ins[1]),
        Op::Softmax(axis) => X::softmax(&ins[0], *axis),
        Op::Linear => X::linear(&ins[0], &ins[1], ins.get(2)),
        Op::RmsNorm(eps) => X::rms_norm(&ins[0], &ins[1], *eps),
        Op::AddRmsNorm(eps) => {
            let (s, n) = X::add_rms_norm(&ins[0], &ins[1], &ins[2], *eps)?;
            let lead = |t: &X::Tensor| X::reshape(t, &[&[1], X::shape(t).as_slice()].concat());
            X::concat(&[&lead(&s)?, &lead(&n)?], 0)
        }
        Op::RmsNormRope(eps) => X::rms_norm_rope(&ins[0], &ins[1], *eps, &ins[2], &ins[3]),
        Op::LayerNorm { eps, weight, bias } => {
            let w = weight.then(|| &ins[1]);
            let b = bias.then(|| &ins[1 + *weight as usize]);
            X::layer_norm(&ins[0], w, b, *eps)
        }
        Op::Rope => X::rope(&ins[0], &ins[1], &ins[2]),
        Op::Glu(act) => X::glu(*act, &ins[0], &ins[1]),
        Op::Sdpa { scale, mask } => X::sdpa(&ins[0], &ins[1], &ins[2], *scale, mask.as_mask()),
        Op::SdpaBackward { scale, mask } => {
            let (q, k, v, g) = (&ins[0], &ins[1], &ins[2], &ins[3]);
            let o = X::sdpa(q, k, v, *scale, mask.as_mask())?;
            let grads = X::sdpa_backward(q, k, v, &o, g, *scale, mask.as_mask())?;
            let flat =
                grads.iter().map(|t| X::reshape(t, &[X::shape(t).iter().product()])).collect::<Result<Vec<_>>>()?;
            X::concat(&flat.iter().collect::<Vec<_>>(), 0)
        }
        Op::Dequantize(spec) => X::dequantize(&ins[0], &ins[1], &ins[2], *spec),
        Op::QuantizedMatmul(spec) => X::quantized_matmul(&ins[0], &ins[1], &ins[2], &ins[3], *spec),
        Op::QuantizedMatmulRev(spec) => X::quantized_matmul_rev(&ins[0], &ins[1], &ins[2], &ins[3], *spec),
        Op::QuantizedGather(spec) => X::quantized_gather(&ins[0], &ins[1], &ins[2], &ins[3], *spec),
        Op::ScatterRows => X::scatter_rows(&ins[0], &ins[1], &ins[2]),
        Op::PagedAttention { scale, block_size, num_blocks, seqs } => {
            let meta = PagedMeta::<X>::new(*block_size, *num_blocks, seqs.clone())?;
            X::paged_attention(&ins[0], &ins[1], &ins[2], &meta, *scale)
        }
    }
}

/// Output of a case on backend `X`: shape, dtype and values as f32.
pub fn run<X: Backend>(case: &Case) -> Result<(Vec<usize>, DType, Vec<f32>)> {
    let ins = case.inputs.iter().map(Input::upload::<X>).collect::<Result<Vec<_>>>()?;
    let out = apply::<X>(&case.op, &ins)?;
    X::eval(&[&out])?;
    let dt = X::dtype(&out);
    let values = if dt.is_float() {
        X::to_host_f32(&out)?
    } else {
        X::to_host_i32(&out)?.into_iter().map(|v| v as f32).collect()
    };
    Ok((X::shape(&out), dt, values))
}

/// Compare `X` against the reference on `cases`.
pub fn check_cases<X: Backend>(subject: &str, cases: &[Case]) -> Report {
    let mut report = Report::new(subject);
    for case in cases {
        let want = match run::<Reference>(case) {
            Ok(w) => w,
            Err(e) => {
                report.fail(&case.name, f32::INFINITY, case.tol, format!("reference failed: {e}"));
                continue;
            }
        };
        match run::<X>(case) {
            Err(e) => report.fail(&case.name, f32::INFINITY, case.tol, format!("error: {e}")),
            Ok((shape, dt, _)) if (&shape, dt) != (&want.0, want.1) => report.fail(
                &case.name,
                f32::INFINITY,
                case.tol,
                format!("got {shape:?}/{dt}, want {:?}/{}", want.0, want.1),
            ),
            Ok((_, _, got)) => report.compare(&case.name, &got, &want.2, case.tol),
        }
    }
    report
}

/// The full operator suite for backend `B`: every case on `B`, and the fused
/// cases again on [`Composed<B>`] (the default compositions over `B`'s primitives).
pub fn check_all<B: Backend>() -> Report {
    check_all_seeded::<B>(0x00A2_C0DE)
}

pub fn check_all_seeded<B: Backend>(seed: u64) -> Report {
    let all = cases(seed);
    let mut report = check_cases::<B>(B::NAME, &all);
    let fused: Vec<Case> = all.into_iter().filter(|c| c.op.is_fused()).collect();
    let composed = check_cases::<Composed<B>>(&format!("composed({})", B::NAME), &fused);
    report.subject = format!("{} + {}", report.subject, composed.subject);
    report.checks.extend(composed.checks.into_iter().map(|mut c| {
        c.name = format!("composed: {}", c.name);
        c
    }));
    report
}

fn case(name: String, op: Op, inputs: Vec<Input>, tol: Tol) -> Case {
    Case { name, op, inputs, tol }
}

fn domain(op: UnaryOp) -> (f32, f32) {
    match op {
        UnaryOp::Log | UnaryOp::Sqrt | UnaryOp::Rsqrt => (0.05, 4.0),
        _ => (-4.0, 4.0),
    }
}

fn random_perm(rng: &mut Rng, rank: usize) -> Vec<usize> {
    let mut p: Vec<usize> = (0..rank).collect();
    while rank > 1 && p.iter().enumerate().all(|(i, &v)| i == v) {
        rng.shuffle(&mut p);
    }
    p
}

/// The seeded case list (small shapes; the reference is a naive f64 CPU loop).
pub fn cases(seed: u64) -> Vec<Case> {
    let mut rng = Rng::new(seed);
    let r = &mut rng;
    let mut out = Vec::new();

    // ---- creation / layout (exact) ------------------------------------------
    for (shape, value, dt) in [
        (vec![], 1.5, DType::F32),
        (vec![2, 3], -0.25, DType::BF16),
        (vec![3, 1, 2], 3.0, DType::F16),
        (vec![4], 7.0, DType::I32),
        (vec![2, 2], 5.0, DType::U32),
        // Above i32::MAX: readback must wrap bit-for-bit, not saturate.
        (vec![3], 4_000_000_000.0, DType::U32),
    ] {
        out.push(case(format!("full {dt} {shape:?}"), Op::Full { shape, value, dtype: dt }, vec![], EXACT));
    }
    for (from, to, lo, hi) in [
        (DType::F32, DType::BF16, -8.0, 8.0),
        (DType::F32, DType::F16, -8.0, 8.0),
        (DType::BF16, DType::F32, -8.0, 8.0),
        (DType::F16, DType::F32, -8.0, 8.0),
        (DType::BF16, DType::F16, -8.0, 8.0),
        (DType::F32, DType::I32, -20.0, 20.0),
        (DType::I32, DType::F32, -1000.0, 1000.0),
        (DType::U32, DType::I32, 0.0, 1000.0),
    ] {
        let shape = r.shape(2, 6);
        out.push(case(
            format!("cast {from}->{to} {shape:?}"),
            Op::Cast(to),
            vec![Input::random(r, &shape, from, lo, hi)],
            EXACT,
        ));
    }
    for dt in [DType::F32, DType::BF16, DType::I32] {
        let shape = r.shape(3, 5);
        let n: usize = shape.iter().product();
        out.push(case(
            format!("reshape {dt} {shape:?}"),
            Op::Reshape(vec![n]),
            vec![Input::random(r, &shape, dt, -4.0, 4.0)],
            EXACT,
        ));
        let perm = random_perm(r, 3);
        let strided = Input::random(r, &shape, dt, -4.0, 4.0).strided(&perm);
        out.push(case(
            format!("reshape strided {dt} {shape:?}"),
            Op::Reshape(vec![shape[0], n / shape[0]]),
            vec![strided],
            EXACT,
        ));
        for rank in [2, 4] {
            let shape = r.shape(rank, 4);
            let perm = random_perm(r, rank);
            out.push(case(
                format!("permute {dt} {shape:?} {perm:?}"),
                Op::Permute(perm),
                vec![Input::random(r, &shape, dt, -4.0, 4.0)],
                EXACT,
            ));
        }
        for strided in [false, true] {
            let shape = vec![r.range(2, 5), r.range(2, 6), r.range(2, 5)];
            let axis = r.range(0, 3);
            let start = r.range(0, shape[axis]);
            let end = r.range(start + 1, shape[axis] + 1);
            let mut inp = Input::random(r, &shape, dt, -4.0, 4.0);
            if strided {
                inp = inp.strided(&[2, 0, 1]);
            }
            out.push(case(
                format!("slice{} {dt} {shape:?} axis {axis} {start}..{end}", if strided { " strided" } else { "" }),
                Op::Slice { axis, start, end },
                vec![inp],
                EXACT,
            ));
        }
        for axis in 0..3 {
            let base = r.shape(3, 4);
            let inputs = (0..r.range(2, 4))
                .map(|_| {
                    let mut s = base.clone();
                    s[axis] = r.range(1, 4);
                    Input::random(r, &s, dt, -4.0, 4.0)
                })
                .collect();
            out.push(case(format!("concat {dt} axis {axis}"), Op::Concat(axis), inputs, EXACT));
        }
        for (from, to) in [(vec![], vec![2, 3]), (vec![3, 1, 4], vec![2, 3, 5, 4]), (vec![1, 4], vec![3, 4])] {
            out.push(case(
                format!("broadcast {dt} {from:?}->{to:?}"),
                Op::BroadcastTo(to),
                vec![Input::random(r, &from, dt, -4.0, 4.0)],
                EXACT,
            ));
        }
    }

    // ---- elementwise ----------------------------------------------------------
    for dt in FLOATS {
        for op in UnaryOp::ALL {
            let (lo, hi) = domain(op);
            let rank = r.range(1, 4);
            let shape = r.shape(rank, 6);
            let exact = matches!(op, UnaryOp::Neg | UnaryOp::Abs);
            out.push(case(
                format!("{op:?} {dt} {shape:?}"),
                Op::Unary(op),
                vec![Input::random(r, &shape, dt, lo, hi)],
                if exact { EXACT } else { tol_for(dt) },
            ));
        }
        for op in BinaryOp::ALL {
            let (m, n) = (r.range(1, 5), r.range(1, 6));
            for (sa, sb) in
                [(vec![m, n], vec![m, n]), (vec![2, m, n], vec![n]), (vec![m, n], vec![]), (vec![m, 1], vec![1, n])]
            {
                let a = Input::random(r, &sa, dt, -4.0, 4.0);
                let mut b = Input::random(r, &sb, dt, 0.5, 2.0);
                if op != BinaryOp::Div {
                    b = Input::random(r, &sb, dt, -4.0, 4.0);
                } else {
                    b.values.iter_mut().for_each(|v| *v *= if r.unit() < 0.5 { -1.0 } else { 1.0 });
                }
                let exact = matches!(op, BinaryOp::Maximum | BinaryOp::Minimum);
                out.push(case(
                    format!("{op:?} {dt} {sa:?}x{sb:?}"),
                    Op::Binary(op),
                    vec![a, b],
                    if exact { EXACT } else { tol_for(dt) },
                ));
            }
        }
        for op in [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Max] {
            for strided in [false, true] {
                let shape = r.shape(3, 6);
                let axis = r.range(0, 3);
                let keep = r.unit() < 0.5;
                let mut inp = Input::random(r, &shape, dt, -4.0, 4.0);
                if strided {
                    inp = inp.strided(&[1, 2, 0]);
                }
                out.push(case(
                    format!("{op:?}{} {dt} {shape:?} axis {axis} keep {keep}", if strided { " strided" } else { "" }),
                    Op::Reduce(op, axis, keep),
                    vec![inp],
                    if op == ReduceOp::Max { EXACT } else { tol_for(dt) },
                ));
            }
        }
    }
    for op in [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Maximum] {
        let shape = r.shape(2, 5);
        let ins = vec![
            Input::random(r, &shape, DType::I32, -50.0, 50.0),
            Input::random(r, &[shape[1]], DType::I32, -50.0, 50.0),
        ];
        out.push(case(format!("{op:?} i32 {shape:?}"), Op::Binary(op), ins, EXACT));
    }

    // ---- linear algebra / lookup ---------------------------------------------------
    for dt in FLOATS {
        let t = tol_for(dt);
        let (m, k, n) = (r.range(1, 7), r.range(1, 33), r.range(1, 9));
        let mm = |r: &mut Rng, sa: &[usize], sb: &[usize]| {
            vec![Input::random(r, sa, dt, -1.0, 1.0), Input::random(r, sb, dt, -1.0, 1.0)]
        };
        out.push(case(format!("matmul {dt} ({m},{k})@({k},{n})"), Op::Matmul, mm(r, &[m, k], &[k, n]), t));
        out.push(case(format!("matmul {dt} batch-broadcast"), Op::Matmul, mm(r, &[2, 1, m, k], &[3, k, n]), t));
        let mut ins = mm(r, &[3, m, k], &[k, n]);
        ins[1] = ins[1].clone().strided(&[1, 0]);
        out.push(case(format!("matmul {dt} transposed rhs"), Op::Matmul, ins, t));

        let (v, d) = (r.range(2, 12), r.range(1, 9));
        for idt in [DType::I32, DType::U32] {
            let rank = r.range(1, 3);
            let ids_shape = r.shape(rank, 5);
            let ins = vec![Input::random(r, &[v, d], dt, -4.0, 4.0), Input::random(r, &ids_shape, idt, 0.0, v as f32)];
            out.push(case(format!("gather {dt} ids {idt} {ids_shape:?}"), Op::Gather, ins, EXACT));
        }
    }

    // ---- fused ----------------------------------------------------------------
    for dt in FLOATS {
        let t = tol_for(dt);
        let shape = r.shape(3, 7);
        for axis in [2, 1] {
            out.push(case(
                format!("softmax {dt} {shape:?} axis {axis}"),
                Op::Softmax(axis),
                vec![Input::random(r, &shape, dt, -6.0, 6.0)],
                t,
            ));
        }
        for bias in [false, true] {
            let (rows, i, o) = (r.range(1, 6), r.range(1, 33), r.range(1, 9));
            let mut ins =
                vec![Input::random(r, &[2, rows, i], dt, -1.0, 1.0), Input::random(r, &[o, i], dt, -1.0, 1.0)];
            if bias {
                ins.push(Input::random(r, &[o], dt, -1.0, 1.0));
            }
            out.push(case(format!("linear {dt} bias {bias}"), Op::Linear, ins, t));
        }
        let d = r.range(2, 17);
        let rows = r.range(1, 5);
        let x = Input::random(r, &[3, rows, d], dt, -3.0, 3.0);
        out.push(case(
            format!("rms_norm {dt} d {d}"),
            Op::RmsNorm(1e-6),
            vec![x.clone(), Input::random(r, &[d], dt, 0.5, 1.5)],
            t,
        ));
        for d in [d, r.range(300, 700)] {
            let shape = [r.range(1, 4), d];
            let ins = vec![
                Input::random(r, &shape, dt, -3.0, 3.0),
                Input::random(r, &shape, dt, -3.0, 3.0),
                Input::random(r, &[d], dt, 0.5, 1.5),
            ];
            out.push(case(format!("add_rms_norm {dt} d {d}"), Op::AddRmsNorm(1e-6), ins, t));
        }
        for (hd, tables) in [(2 * r.range(1, 9), dt), (128, dt), (64, DType::F32)] {
            // q/k heads `(L, H, D)` read as a strided view, tables `(L, 1, D)`.
            let (l, h) = (r.range(1, 6), r.range(1, 5));
            let ins = vec![
                Input::random(r, &[l, h, hd], dt, -3.0, 3.0).strided(&[1, 0, 2]),
                Input::random(r, &[hd], dt, 0.5, 1.5),
                Input::random(r, &[l, 1, hd], tables, -1.0, 1.0),
                Input::random(r, &[l, 1, hd], tables, -1.0, 1.0),
            ];
            out.push(case(format!("rms_norm_rope {dt} d {hd} {tables} tables"), Op::RmsNormRope(1e-6), ins, t));
        }
        for (weight, bias) in [(true, true), (true, false), (false, false)] {
            let mut ins = vec![x.clone()];
            if weight {
                ins.push(Input::random(r, &[d], dt, 0.5, 1.5));
            }
            if bias {
                ins.push(Input::random(r, &[d], dt, -0.5, 0.5));
            }
            out.push(case(
                format!("layer_norm {dt} w {weight} b {bias}"),
                Op::LayerNorm { eps: 1e-6, weight, bias },
                ins,
                t,
            ));
        }
        let (l, h, hd) = (r.range(1, 7), r.range(1, 4), 2 * r.range(1, 9));
        let cs = |r: &mut Rng, s: &[usize]| Input::random(r, s, dt, -1.0, 1.0);
        let ins = vec![Input::random(r, &[2, h, l, hd], dt, -2.0, 2.0), cs(r, &[l, hd]), cs(r, &[l, hd])];
        out.push(case(format!("rope {dt} (B,H,L,D) x (L,D)"), Op::Rope, ins, t));
        let ins = vec![Input::random(r, &[l, h, hd], dt, -2.0, 2.0), cs(r, &[l, 1, hd]), cs(r, &[l, 1, hd])];
        out.push(case(format!("rope {dt} (L,H,D) x (L,1,D)"), Op::Rope, ins, t));
        if dt != DType::F32 {
            // f32 tables: rotate in f32, round once (HF's vision rotary).
            let f = |r: &mut Rng, s: &[usize]| Input::random(r, s, DType::F32, -1.0, 1.0);
            let ins = vec![Input::random(r, &[l, h, hd], dt, -2.0, 2.0), f(r, &[l, 1, hd]), f(r, &[l, 1, hd])];
            out.push(case(format!("rope {dt} x f32 tables"), Op::Rope, ins, t));
        }
        for act in [UnaryOp::Silu, UnaryOp::GeluTanh, UnaryOp::GeluErf] {
            let shape = r.shape(2, 9);
            let ins = vec![Input::random(r, &shape, dt, -4.0, 4.0), Input::random(r, &shape, dt, -2.0, 2.0)];
            out.push(case(format!("glu {act:?} {dt} {shape:?}"), Op::Glu(act), ins, t));
        }
        let shape = r.shape(3, 6);
        let ins = vec![
            Input::random(r, &shape, dt, -4.0, 4.0).strided(&[2, 0, 1]),
            Input::random(r, &[shape[2]], dt, -2.0, 2.0),
        ];
        out.push(case(format!("glu Silu {dt} strided x broadcast"), Op::Glu(UnaryOp::Silu), ins, t));
        let shape = [r.range(1, 5), r.range(1, 4), 4 * r.range(1, 4)];
        let ins = vec![
            Input::random(r, &shape, dt, -4.0, 4.0).strided(&[1, 2, 0]),
            Input::random(r, &shape, dt, -2.0, 2.0).strided(&[2, 0, 1]),
        ];
        out.push(case(format!("glu GeluTanh {dt} strided x strided"), Op::Glu(UnaryOp::GeluTanh), ins, t));

        for (mask_kind, batch, rep) in [(0, 2, 1), (1, 1, 2), (1, 2, 3), (2, 1, 2)] {
            let (hkv, d) = (r.range(1, 3), r.range(2, 17));
            let s = r.range(2, 12);
            let (l, mask) = match mask_kind {
                0 => (r.range(1, 8), Mask::None),
                1 => (r.range(1, s + 1), Mask::Causal),
                _ => {
                    let mut cu = vec![0];
                    while *cu.last().unwrap() < s {
                        let next = (cu.last().unwrap() + r.range(1, 5)).min(s);
                        cu.push(next);
                    }
                    (s, Mask::Segments(cu))
                }
            };
            let s = if mask_kind == 0 { r.range(1, 10) } else { s };
            let qkv = |r: &mut Rng, h: usize, n: usize| Input::random(r, &[batch, h, n, d], dt, -2.0, 2.0);
            let ins = vec![qkv(r, hkv * rep, l), qkv(r, hkv, s), qkv(r, hkv, s)];
            out.push(case(
                format!("sdpa {dt} b{batch} hq{} hkv{hkv} L{l} S{s} D{d} {mask:?}", hkv * rep),
                Op::Sdpa { scale: (d as f32).powf(-0.5), mask },
                ins,
                t,
            ));
        }
    }

    // ---- quantized (affine; packed u32 words, groups along the last axis) ----------
    for dt in FLOATS {
        let t = tol_for(dt);
        for (bits, group) in [(4, 64), (4, 32), (8, 64), (2, 128)] {
            let spec = QuantSpec::affine(bits, group).expect("supported spec");
            // Keep dequantized magnitudes comparable across bit widths.
            let span = 15.0 / spec.max_code() as f32;
            let packed = |r: &mut Rng, lead: &[usize], k: usize| {
                let words = Input::words(r, &[lead, &[spec.packed_cols(k).expect("whole groups")]].concat());
                let gs = [lead, &[k / group]].concat();
                let mut scales = Input::random(r, &gs, dt, 0.005 * span, 0.1 * span);
                scales.values.iter_mut().for_each(|v| *v *= if r.unit() < 0.5 { -1.0 } else { 1.0 });
                vec![words, scales, Input::random(r, &gs, dt, -0.1, 0.1)]
            };
            let tag = format!("q{bits}g{group} {dt}");

            let k = group * r.range(1, 3);
            for lead in [vec![r.range(1, 6)], vec![2, r.range(1, 4)]] {
                out.push(case(format!("dequantize {tag} {lead:?}x{k}"), Op::Dequantize(spec), packed(r, &lead, k), t));
            }

            for xs in [vec![r.range(1, 5)], vec![2, r.range(1, 4)]] {
                let n = [r.range(1, 9), 8 * r.range(1, 3)][r.range(0, 2)];
                let k = group * r.range(1, 3);
                let mut ins = vec![Input::random(r, &[&xs[..], &[k]].concat(), dt, -1.0, 1.0)];
                ins.extend(packed(r, &[n], k));
                out.push(case(format!("quantized_matmul {tag} {xs:?}x{k} -> {n}"), Op::QuantizedMatmul(spec), ins, t));
            }

            // The last shape crosses backends' many-row strategies (MLX dequantizes).
            for gs in [vec![r.range(1, 5)], vec![2, r.range(1, 4)], vec![2, 300]] {
                let n = [r.range(1, 9), 8 * r.range(1, 3)][r.range(0, 2)];
                let k = group * r.range(1, 3);
                let mut ins = vec![Input::random(r, &[&gs[..], &[n]].concat(), dt, -1.0, 1.0)];
                ins.extend(packed(r, &[n], k));
                out.push(case(
                    format!("quantized_matmul_rev {tag} {gs:?}x{n} -> {k}"),
                    Op::QuantizedMatmulRev(spec),
                    ins,
                    t,
                ));
            }

            let (v, k) = (r.range(2, 12), group * r.range(1, 3));
            let rank = r.range(1, 3);
            let ids_shape = r.shape(rank, 5);
            let mut ins = packed(r, &[v], k);
            ins.push(Input::random(r, &ids_shape, DType::I32, 0.0, v as f32));
            out.push(case(format!("quantized_gather {tag} ids {ids_shape:?}"), Op::QuantizedGather(spec), ins, t));
        }
    }

    // ---- paged KV --------------------------------------------------------------
    for dt in FLOATS {
        for row in [vec![r.range(1, 3), [4, 8, 16][r.range(0, 3)]], vec![r.range(1, 20)]] {
            let n = r.range(2, 12);
            let mut rows: Vec<usize> = (0..n).collect();
            r.shuffle(&mut rows);
            let t = r.range(1, n + 1);
            let idx = Input::new(&[t], rows[..t].iter().map(|&i| i as f64).collect(), DType::I32);
            let dst = Input::random(r, &[&[n][..], &row].concat(), dt, -4.0, 4.0);
            let mut src = Input::random(r, &[&[t][..], &row].concat(), dt, -4.0, 4.0);
            if row.len() == 2 {
                src = src.strided(&[2, 0, 1]);
            }
            out.push(case(
                format!("scatter_rows {dt} {n}x{row:?} <- {t}"),
                Op::ScatterRows,
                vec![dst, idx, src],
                EXACT,
            ));
        }
        for (mix, d, rep, hkv, bs) in [
            (Mix::Decode, 16, 1, 2, 4),
            (Mix::Mixed, 32, 2, 2, 16),
            (Mix::Mixed, 64, 4, 1, 8),
            (Mix::Long, 128, 8, 1, 16),
            (Mix::Prefill, 8, 2, 1, 3),
            (Mix::Shared, 32, 3, 2, 5),
        ] {
            out.push(paged_case(r, dt, mix, d, rep, hkv, bs));
        }
    }
    out.extend(sdpa_backward_cases(&mut Rng::new(seed ^ 0x5D9A_BAC4)));
    out
}

/// Tolerance of [`Op::SdpaBackward`]: fused kernels may keep the
/// probabilities and `dS` in the input dtype for the matmuls (as
/// FlashAttention-2 does), so half-precision cases get a few more ulps of the
/// gradient's scale than an elementwise op.
pub fn tol_sdpa_backward(dtype: DType) -> Tol {
    match dtype {
        DType::F32 => Tol::new(1e-4, 1e-4),
        DType::BF16 => Tol::new(6e-2, 3e-2),
        DType::F16 => Tol::new(8e-3, 4e-3),
        _ => EXACT,
    }
}

/// SDPA backward: small shapes of every mask (where fused kernels fall back),
/// and fused-kernel shapes (head dims 64/128, more than 8 query rows, GQA,
/// causal with fewer queries than keys).
fn sdpa_backward_cases(r: &mut Rng) -> Vec<Case> {
    let mut out = Vec::new();
    for dt in FLOATS {
        for (mask, batch, hkv, rep, l, s, d) in [
            (Mask::None, 2, 1, 2, 5, 7, 8),
            (Mask::Causal, 1, 2, 2, 6, 9, 4),
            (Mask::Segments(vec![0, 4, 9]), 1, 1, 2, 9, 9, 8),
            (Mask::Causal, 1, 2, 2, 24, 24, 64),
            (Mask::Causal, 1, 1, 4, 16, 40, 128),
            (Mask::None, 2, 2, 1, 12, 20, 64),
        ] {
            let x = |r: &mut Rng, h: usize, n: usize| Input::random(r, &[batch, h, n, d], dt, -2.0, 2.0);
            let ins = vec![x(r, hkv * rep, l), x(r, hkv, s), x(r, hkv, s), x(r, hkv * rep, l)];
            out.push(case(
                format!("sdpa_backward {dt} b{batch} hq{} hkv{hkv} L{l} S{s} D{d} {mask:?}", hkv * rep),
                Op::SdpaBackward { scale: (d as f32).powf(-0.5), mask },
                ins,
                tol_sdpa_backward(dt),
            ));
        }
    }
    out
}

/// Sequence mixes of a paged attention case.
#[derive(Copy, Clone, Debug)]
enum Mix {
    /// One query row per sequence.
    Decode,
    /// Decode rows, short chunks and prefills together.
    Mixed,
    /// Hundreds of cached keys.
    Long,
    /// Prefill chunks after a short cached prefix.
    Prefill,
    /// Sequences sharing full prefix blocks (prefix cache).
    Shared,
}

/// A paged attention step over a pool whose unused rows hold random values
/// and whose block tables are shuffled (any misaddressed read shows).
fn paged_case(r: &mut Rng, dt: DType, mix: Mix, d: usize, rep: usize, hkv: usize, bs: usize) -> Case {
    let n_seqs = match mix {
        Mix::Decode | Mix::Mixed => r.range(2, 6),
        Mix::Long | Mix::Shared => r.range(2, 4),
        Mix::Prefill => r.range(1, 3),
    };
    let shared = if let Mix::Shared = mix { r.range(1, 3) } else { 0 };
    let lens: Vec<(usize, usize)> = (0..n_seqs)
        .map(|_| {
            let q = match mix {
                Mix::Decode => 1,
                Mix::Mixed if r.unit() < 0.3 => r.range(9, 24),
                Mix::Mixed | Mix::Long | Mix::Shared => r.range(1, 9),
                Mix::Prefill => r.range(9, 30),
            };
            let cached = match mix {
                Mix::Decode | Mix::Mixed => r.range(0, 30),
                Mix::Long => r.range(100, 260),
                Mix::Prefill => r.range(0, 10),
                Mix::Shared => shared * bs + r.range(0, 12),
            };
            (q, q + cached)
        })
        .collect();
    let spare = r.range(1, 4);
    let need: usize = shared + lens.iter().map(|&(_, kv)| kv.div_ceil(bs) - shared + 1).sum::<usize>() + spare;
    let mut free: Vec<u32> = (0..need as u32).collect();
    r.shuffle(&mut free);
    let prefix: Vec<u32> = free.drain(..shared).collect();
    let seqs: Vec<PagedSeq> = lens
        .iter()
        .map(|&(q_len, kv_len)| {
            // Sometimes one block more than needed: kernels must stop at kv_len.
            let own = kv_len.div_ceil(bs) - shared + (r.unit() < 0.25) as usize;
            let blocks = prefix.iter().copied().chain(free.drain(..own)).collect();
            PagedSeq { q_len, kv_len, blocks }
        })
        .collect();
    let rows: usize = lens.iter().map(|l| l.0).sum();
    let slots = need * bs;
    let ins = vec![
        Input::random(r, &[rows, hkv * rep, d], dt, -2.0, 2.0),
        Input::random(r, &[slots, hkv, d], dt, -2.0, 2.0),
        Input::random(r, &[slots, hkv, d], dt, -2.0, 2.0),
    ];
    case(
        format!("paged_attention {dt} {mix:?} hq{} hkv{hkv} D{d} bs{bs} (q, kv) {lens:?}", hkv * rep),
        Op::PagedAttention { scale: (d as f32).powf(-0.5), block_size: bs, num_blocks: need, seqs },
        ins,
        tol_for(dt),
    )
}
