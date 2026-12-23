//! Fused elementwise kernels: activations, gated linear units and rotate-half
//! RoPE. Each matches its default composition in `archon_core::Backend`
//! rounding step for rounding step (activations in f32 rounded once; RoPE
//! rounds both products and the sum, like the composed multiply/add), so
//! swapping a kernel in changes launch count, not numerics beyond f32
//! transcendental ulps.

use archon_core::backend::UnaryOp;
use archon_core::{DType, Result};

use archon_core::Backend;

use crate::Mlx;
use crate::ffi::Array;
use crate::kernels::{Launch, Spec, TArg};

/// Elements per thread when the size allows it.
const VEC: usize = 4;
const GROUP: usize = 256;

const HEADER: &str = r#"
// njuffa's single-precision erf (max error < 1 ulp).
inline float archon_erf(float a) {
  float t = metal::abs(a);
  float s = a * a;
  float r;
  if (t > 0.927734375f) {
    r = metal::fma(-1.72853470e-5f, t, 3.83197126e-4f);
    float u = metal::fma(-3.88396438e-3f, t, 2.42546219e-2f);
    r = metal::fma(r, s, u);
    r = metal::fma(r, t, -1.06777877e-1f);
    r = metal::fma(r, t, -6.34846687e-1f);
    r = metal::fma(r, t, -1.28717512e-1f);
    r = metal::fma(r, t, -t);
    r = 1.0f - metal::precise::exp(r);
    r = metal::copysign(r, a);
  } else {
    r = -5.96761703e-4f;
    r = metal::fma(r, s, 4.99119423e-3f);
    r = metal::fma(r, s, -2.67681349e-2f);
    r = metal::fma(r, s, 1.12819925e-1f);
    r = metal::fma(r, s, -3.76125336e-1f);
    r = metal::fma(r, s, 1.28379166e-1f);
    r = metal::fma(r, a, a);
  }
  return r;
}

// ACT: 0 silu, 1 gelu (tanh approximation), 2 gelu (erf).
template <int ACT>
inline float archon_act(float x) {
  if (ACT == 0) {
    return x / (1.0f + metal::precise::exp(-x));
  } else if (ACT == 1) {
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
  } else {
    return 0.5f * x * (1.0f + archon_erf(x * 0.7071067811865476f));
  }
}
"#;

static ACTIVATION: Spec = Spec {
    name: "archon_activation",
    inputs: &["x"],
    outputs: &["out"],
    source: r#"
  const uint i = thread_position_in_grid.x * N;
  for (int k = 0; k < N; ++k) {
    out[i + k] = static_cast<T>(archon_act<ACT>(static_cast<float>(x[i + k])));
  }
"#,
    header: HEADER,
    row_contiguous: true,
};

/// `N` elements of one row per thread; `gate`/`up` are read through their
/// strides (e.g. the two halves of a fused gate/up projection). Index math is
/// 32-bit: 64-bit division is emulated on Apple GPUs.
static GLU: Spec = Spec {
    name: "archon_glu",
    inputs: &["gate", "up"],
    outputs: &["out"],
    source: r#"
  const uint i = thread_position_in_grid.x * N;
  uint r = i;
  int64_t lg = 0, lu = 0;
  for (int a = gate_ndim - 1; a >= 0; --a) {
    const uint s = uint(gate_shape[a]);
    const uint c = r % s;
    r /= s;
    lg += int64_t(c) * gate_strides[a];
    lu += int64_t(c) * up_strides[a];
  }
  const int64_t sg = gate_strides[gate_ndim - 1];
  const int64_t su = up_strides[gate_ndim - 1];
  for (int k = 0; k < N; ++k) {
    T a = static_cast<T>(archon_act<ACT>(static_cast<float>(gate[lg + k * sg])));
    out[i + k] = static_cast<T>(static_cast<float>(a) * static_cast<float>(up[lu + k * su]));
  }
"#,
    header: HEADER,
    row_contiguous: false,
};

/// One thread per rotation pair `(j, j + D/2)` of a row, computed in the
/// tables' dtype `U` (`T` or f32) and stored as `T`; `x`, `cos`, `sin`
/// (broadcast to `x`'s shape, so one multi-index serves all three) are read
/// through their strides. Index math is 32-bit: 64-bit division is emulated
/// on Apple GPUs and made this kernel ~100x slower.
static ROPE: Spec = Spec {
    name: "archon_rope",
    inputs: &["x", "cos", "sin"],
    outputs: &["out"],
    source: r#"
  const uint h = threads_per_grid.x;
  const uint j = thread_position_in_grid.x;
  const uint row = thread_position_in_grid.y;
  uint r = row;
  int64_t lx = 0, lc = 0, ls = 0;
  for (int a = x_ndim - 2; a >= 0; --a) {
    const uint s = uint(x_shape[a]);
    const uint c = r % s;
    r /= s;
    lx += int64_t(c) * x_strides[a];
    lc += int64_t(c) * cos_strides[a];
    ls += int64_t(c) * sin_strides[a];
  }
  const int64_t sx = x_strides[x_ndim - 1];
  const int64_t sc = cos_strides[x_ndim - 1];
  const int64_t ss = sin_strides[x_ndim - 1];
  const float x1 = x[lx + j * sx], x2 = x[lx + (j + h) * sx];
  const float c1 = cos[lc + j * sc], c2 = cos[lc + (j + h) * sc];
  const float s1 = sin[ls + j * ss], s2 = sin[ls + (j + h) * ss];
  const float a1 = static_cast<U>(x1 * c1), b1 = static_cast<U>(-x2 * s1);
  const float a2 = static_cast<U>(x2 * c2), b2 = static_cast<U>(x1 * s2);
  const size_t base = size_t(row) * 2 * h;
  out[base + j] = static_cast<T>(static_cast<U>(a1 + b1));
  out[base + j + h] = static_cast<T>(static_cast<U>(a2 + b2));
"#,
    header: "",
    row_contiguous: false,
};

/// One threadgroup per row: `sum = T(x + r)`, then RMSNorm of `sum` like
/// MLX's `rms_norm` (f32 statistics, `w * T(s * inv)`). The reduction order
/// depends on `(D, threadgroup)` only, so rows are batch-invariant. `EPS` is
/// the f32 bit pattern of epsilon.
static ADD_RMS_NORM: Spec = Spec {
    name: "archon_add_rms_norm",
    inputs: &["x", "r", "w"],
    outputs: &["sum", "out"],
    source: r#"
  const uint lid = thread_position_in_threadgroup.x;
  const uint tg = threads_per_threadgroup.x;
  const size_t base = size_t(threadgroup_position_in_grid.y) * D;
  threadgroup float partial[32];
  threadgroup float inv_s[1];
  float acc = 0.0f;
  for (uint i = lid; i < uint(D); i += tg) {
    const T s = static_cast<T>(static_cast<float>(x[base + i]) + static_cast<float>(r[base + i]));
    sum[base + i] = s;
    const float f = static_cast<float>(s);
    acc += f * f;
  }
  acc = simd_sum(acc);
  if (thread_index_in_simdgroup == 0) {
    partial[simdgroup_index_in_threadgroup] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simdgroup_index_in_threadgroup == 0) {
    const uint nsg = (tg + 31) / 32;
    float v = thread_index_in_simdgroup < nsg ? partial[thread_index_in_simdgroup] : 0.0f;
    v = simd_sum(v);
    if (thread_index_in_simdgroup == 0) {
      inv_s[0] = metal::precise::rsqrt(v / float(D) + as_type<float>(uint(EPS)));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = inv_s[0];
  for (uint i = lid; i < uint(D); i += tg) {
    const T s = static_cast<T>(static_cast<float>(x[base + i]) + static_cast<float>(r[base + i]));
    out[base + i] = static_cast<T>(static_cast<float>(w[i]) * static_cast<float>(static_cast<T>(static_cast<float>(s) * inv)));
  }
"#,
    header: "",
    row_contiguous: true,
};

/// One simdgroup per row (a q/k head): RMSNorm over the head as
/// [`ADD_RMS_NORM`] does, the normalized value rounded to `T`, then
/// rotate-half RoPE as [`ROPE`] does (tables of dtype `U`). Lane `l` owns the
/// rotation pairs `(j, j + H)` for `j = l, l + 32, ..` (`P` of them). `x`,
/// `cos`, `sin` (broadcast to `x`'s shape) are read through their strides
/// with 32-bit index math.
static RMS_NORM_ROPE: Spec = Spec {
    name: "archon_rms_norm_rope",
    inputs: &["x", "w", "cos", "sin"],
    outputs: &["out"],
    source: r#"
  const uint lane = thread_position_in_grid.x;
  const uint row = thread_position_in_grid.y;
  uint r = row;
  int64_t lx = 0, lc = 0, ls = 0;
  for (int a = x_ndim - 2; a >= 0; --a) {
    const uint s = uint(x_shape[a]);
    const uint c = r % s;
    r /= s;
    lx += int64_t(c) * x_strides[a];
    lc += int64_t(c) * cos_strides[a];
    ls += int64_t(c) * sin_strides[a];
  }
  const int64_t sx = x_strides[x_ndim - 1];
  const int64_t sc = cos_strides[x_ndim - 1];
  const int64_t ss = sin_strides[x_ndim - 1];
  float x1[P], x2[P];
  float acc = 0.0f;
  for (int k = 0; k < P; ++k) {
    const uint j = lane + 32 * k;
    x1[k] = j < H ? static_cast<float>(x[lx + j * sx]) : 0.0f;
    x2[k] = j < H ? static_cast<float>(x[lx + (j + H) * sx]) : 0.0f;
    acc += x1[k] * x1[k];
    acc += x2[k] * x2[k];
  }
  acc = simd_sum(acc);
  const float inv = metal::precise::rsqrt(acc / float(2 * H) + as_type<float>(uint(EPS)));
  const size_t base = size_t(row) * 2 * H;
  for (int k = 0; k < P; ++k) {
    const uint j = lane + 32 * k;
    if (j >= H) {
      break;
    }
    const float n1 = static_cast<T>(static_cast<float>(w[j]) * static_cast<float>(static_cast<T>(x1[k] * inv)));
    const float n2 = static_cast<T>(static_cast<float>(w[j + H]) * static_cast<float>(static_cast<T>(x2[k] * inv)));
    const float c1 = cos[lc + j * sc], c2 = cos[lc + (j + H) * sc];
    const float s1 = sin[ls + j * ss], s2 = sin[ls + (j + H) * ss];
    const float a1 = static_cast<U>(n1 * c1), b1 = static_cast<U>(-n2 * s1);
    const float a2 = static_cast<U>(n2 * c2), b2 = static_cast<U>(n1 * s2);
    out[base + j] = static_cast<T>(static_cast<U>(a1 + b1));
    out[base + j + H] = static_cast<T>(static_cast<U>(a2 + b2));
  }
"#,
    header: "",
    row_contiguous: false,
};

/// Most rotation pairs per lane of [`RMS_NORM_ROPE`] (head dim <= 512).
const MAX_PAIRS_PER_LANE: usize = 8;

fn act_code(op: UnaryOp) -> Option<i32> {
    match op {
        UnaryOp::Silu => Some(0),
        UnaryOp::GeluTanh => Some(1),
        UnaryOp::GeluErf => Some(2),
        _ => None,
    }
}

fn elementwise(spec: &'static Spec, code: i32, inputs: &[&Array]) -> Result<Array> {
    let x = inputs[0];
    let (shape, dt) = (x.shape(), x.dtype());
    let n = x.size();
    if n == 0 {
        return Mlx::full(&shape, 0.0, dt);
    }
    let per = if n.is_multiple_of(VEC) { VEC } else { 1 };
    let threads = n / per;
    let mut out = spec.launch(
        inputs,
        Launch {
            outputs: &[(&shape, dt)],
            grid: [threads, 1, 1],
            threadgroup: [GROUP.min(threads), 1, 1],
            template: &[TArg::Type(c"T", dt), TArg::Int(c"ACT", code), TArg::Int(c"N", per as i32)],
        },
    )?;
    Ok(out.remove(0))
}

/// The activation kernel when `op` is one (float `x`), else `None`.
pub(crate) fn activation(op: UnaryOp, x: &Array) -> Option<Result<Array>> {
    let code = act_code(op)?;
    Some(elementwise(&ACTIVATION, code, &[x]))
}

/// `act(gate) * up` when the kernel covers it (an activation op, equal
/// shapes and float dtypes), else `None`.
pub(crate) fn glu(op: UnaryOp, gate: &Array, up: &Array) -> Option<Result<Array>> {
    let code = act_code(op)?;
    let dt = gate.dtype();
    if !dt.is_float() || up.dtype() != dt || gate.shape() != up.shape() {
        return None;
    }
    let (shape, n) = (gate.shape(), gate.size());
    if n == 0 {
        return Some(Mlx::full(&shape, 0.0, dt));
    }
    if n > u32::MAX as usize {
        return None;
    }
    let last = shape.last().copied().unwrap_or(1);
    let per = if last.is_multiple_of(VEC) { VEC } else { 1 };
    let threads = n / per;
    Some((|| {
        let mut out = GLU.launch(
            &[gate, up],
            Launch {
                outputs: &[(&shape, dt)],
                grid: [threads, 1, 1],
                threadgroup: [GROUP.min(threads), 1, 1],
                template: &[TArg::Type(c"T", dt), TArg::Int(c"ACT", code), TArg::Int(c"N", per as i32)],
            },
        )?;
        Ok(out.remove(0))
    })())
}

/// The operands the RoPE kernels cover: float `x`, tables of its dtype or
/// f32, even last dim, `cos`/`sin` broadcastable to `x` without growing it.
fn rope_fits(x: &Array, cos: &Array, sin: &Array) -> bool {
    let (shape, dt) = (x.shape(), x.dtype());
    let Some(&d) = shape.last() else { return false };
    let fits = |t: &Array| {
        let s = t.shape();
        s.len() <= shape.len()
            && s.last() == Some(&d)
            && s.iter().rev().zip(shape.iter().rev()).all(|(&a, &b)| a == b || a == 1)
    };
    let ct = cos.dtype();
    dt.is_float()
        && (ct == dt || ct == DType::F32)
        && sin.dtype() == ct
        && d != 0
        && d % 2 == 0
        && fits(cos)
        && fits(sin)
        && x.size() <= u32::MAX as usize
}

/// Rotate-half RoPE when the kernel covers it (float `x`, tables of its
/// dtype or f32, even last dim, `cos`/`sin` broadcastable to `x` without
/// growing it), else `None`.
pub(crate) fn rope(x: &Array, cos: &Array, sin: &Array) -> Option<Result<Array>> {
    if !rope_fits(x, cos, sin) {
        return None;
    }
    let (shape, dt) = (x.shape(), x.dtype());
    let (d, ct) = (*shape.last()?, cos.dtype());
    Some((|| {
        let rows = x.size() / d;
        if rows == 0 {
            return Mlx::full(&shape, 0.0, dt);
        }
        let (cos, sin) = (Mlx::broadcast_to(cos, &shape)?, Mlx::broadcast_to(sin, &shape)?);
        let gx = (d / 2).min(GROUP);
        let mut out = ROPE.launch(
            &[x, &cos, &sin],
            Launch {
                outputs: &[(&shape, dt)],
                grid: [d / 2, rows, 1],
                threadgroup: [gx, (GROUP / gx).min(rows), 1],
                template: &[TArg::Type(c"T", dt), TArg::Type(c"U", ct)],
            },
        )?;
        Ok(out.remove(0))
    })())
}

/// `(x + r, rms_norm(x + r, w))` when the kernel covers it (equal shapes,
/// one float dtype, `w` of shape `(D,)`), else `None`.
pub(crate) fn add_rms_norm(x: &Array, r: &Array, w: &Array, eps: f32) -> Option<Result<(Array, Array)>> {
    let (shape, dt) = (x.shape(), x.dtype());
    let d = *shape.last()?;
    if !dt.is_float() || r.dtype() != dt || r.shape() != shape || w.shape() != [d] || d == 0 {
        return None;
    }
    if x.size() > u32::MAX as usize || d > i32::MAX as usize {
        return None;
    }
    Some((|| {
        let rows = x.size() / d;
        if rows == 0 {
            return Ok((Mlx::full(&shape, 0.0, dt)?, Mlx::full(&shape, 0.0, dt)?));
        }
        let w = Mlx::cast(w, dt)?;
        let tg = d.div_ceil(VEC).next_multiple_of(32).clamp(32, 1024);
        let mut out = ADD_RMS_NORM.launch(
            &[x, r, &w],
            Launch {
                outputs: &[(&shape, dt), (&shape, dt)],
                grid: [tg, rows, 1],
                threadgroup: [tg, 1, 1],
                template: &[TArg::Type(c"T", dt), TArg::Int(c"D", d as i32), TArg::Int(c"EPS", eps.to_bits() as i32)],
            },
        )?;
        let n = out.pop().expect("two outputs");
        Ok((out.pop().expect("two outputs"), n))
    })())
}

/// `rope(rms_norm(x, w), cos, sin)` when the kernel covers it (as
/// [`rope`], plus `w` of shape `(D,)` and `D <= 64 * MAX_PAIRS_PER_LANE`),
/// else `None`.
pub(crate) fn rms_norm_rope(x: &Array, w: &Array, eps: f32, cos: &Array, sin: &Array) -> Option<Result<Array>> {
    let (shape, dt) = (x.shape(), x.dtype());
    let d = *shape.last()?;
    let ct = cos.dtype();
    if !rope_fits(x, cos, sin) || w.shape() != [d] || d > 64 * MAX_PAIRS_PER_LANE {
        return None;
    }
    Some((|| {
        let rows = x.size() / d;
        if rows == 0 {
            return Mlx::full(&shape, 0.0, dt);
        }
        let w = Mlx::cast(w, dt)?;
        let (cos, sin) = (Mlx::broadcast_to(cos, &shape)?, Mlx::broadcast_to(sin, &shape)?);
        let h = d / 2;
        let mut out = RMS_NORM_ROPE.launch(
            &[x, &w, &cos, &sin],
            Launch {
                outputs: &[(&shape, dt)],
                grid: [32, rows, 1],
                threadgroup: [32, (GROUP / 32).min(rows), 1],
                template: &[
                    TArg::Type(c"T", dt),
                    TArg::Type(c"U", ct),
                    TArg::Int(c"H", h as i32),
                    TArg::Int(c"P", h.div_ceil(32) as i32),
                    TArg::Int(c"EPS", eps.to_bits() as i32),
                ],
            },
        )?;
        Ok(out.remove(0))
    })())
}

#[cfg(test)]
mod tests {
    use archon_core::host::HostData;

    use super::*;

    fn rand(shape: &[usize], dt: DType, seed: u32) -> Array {
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 8.0 - 4.0
            })
            .collect();
        Mlx::cast(&Mlx::from_host(HostData::F32(&v), shape).unwrap(), dt).unwrap()
    }

    fn host(a: &Array) -> Vec<f32> {
        Mlx::to_host_f32(a).unwrap()
    }

    /// The kernels against the f64 reference (activations) and the default
    /// composition over MLX primitives (RoPE, rounding step for rounding
    /// step) on shapes the conformance suite does not reach: odd and wide
    /// sizes, strided and broadcast operands.
    #[test]
    fn kernels_match_reference_and_composition() {
        use archon_conformance::Composed;
        use archon_core::BinaryOp;
        use archon_reference::Reference;

        for dt in [DType::F32, DType::BF16, DType::F16] {
            // One rounding of the output dtype (f32: transcendental ulps).
            let tol = match dt {
                DType::F32 => 1e-6,
                DType::BF16 => 8e-3,
                _ => 1e-3,
            };
            let close = |got: &[f32], want: &[f32], what: &str| {
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    assert!((g - w).abs() <= tol * (1.0 + w.abs()), "{what} {dt}: [{i}] {g} vs {w}");
                }
            };
            let to_ref = |a: &Array| {
                let t = Reference::from_host(HostData::F32(&host(a)), &a.shape()).unwrap();
                Reference::cast(&t, dt).unwrap()
            };
            for shape in [vec![7usize, 3], vec![3, 1024], vec![1, 9728]] {
                let (g, u) = (rand(&shape, dt, 1), rand(&shape, dt, 2));
                for op in [UnaryOp::Silu, UnaryOp::GeluTanh, UnaryOp::GeluErf] {
                    let got = activation(op, &g).unwrap().unwrap();
                    let act = Reference::unary(op, &to_ref(&g)).unwrap();
                    close(&host(&got), &Reference::to_host_f32(&act).unwrap(), &format!("{op:?} {shape:?}"));
                    let got = glu(op, &g, &u).unwrap().unwrap();
                    let want = Reference::binary(BinaryOp::Mul, &act, &to_ref(&u)).unwrap();
                    close(&host(&got), &Reference::to_host_f32(&want).unwrap(), &format!("glu {op:?} {shape:?}"));
                }
            }
            let x = Mlx::permute(&rand(&[4, 5, 64], dt, 3), &[1, 0, 2]).unwrap();
            for (cs, what) in [(vec![4, 64], "(L,D)"), (vec![1, 4, 64], "(1,L,D)"), (vec![5, 1, 64], "(H,1,D)")] {
                let (c, s) = (rand(&cs, dt, 4), rand(&cs, dt, 5));
                let got = rope(&x, &c, &s).unwrap().unwrap();
                let want = Composed::<Mlx>::rope(&x, &c, &s).unwrap();
                let (got, want) = (host(&got), host(&want));
                let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err <= 1e-6 * 16.0, "rope {what} {dt}: max|err| {err:e}");
            }
            // Norm kernels: the f32 statistics may round differently from the
            // composition's reduction order, moving an output by one ulp.
            let ulp = match dt {
                DType::F32 => 1e-6,
                DType::BF16 => 8e-3,
                _ => 1e-3,
            };
            let near = |got: &Array, want: &Array, what: &str| {
                let (got, want) = (host(got), host(want));
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!((g - w).abs() <= 2.0 * ulp * (1.0 + w.abs()), "{what} {dt}: [{i}] {g} vs {w}");
                }
            };
            for shape in [vec![3usize, 2560], vec![2, 5, 37]] {
                let (x, r) = (rand(&shape, dt, 6), rand(&shape, dt, 7));
                let w = rand(&shape[shape.len() - 1..], dt, 8);
                let (s, n) = add_rms_norm(&x, &r, &w, 1e-6).unwrap().unwrap();
                let (ws, wn) = Composed::<Mlx>::add_rms_norm(&x, &r, &w, 1e-6).unwrap();
                assert_eq!(host(&s), host(&ws), "add_rms_norm sum {shape:?} {dt}");
                near(&n, &wn, &format!("add_rms_norm {shape:?}"));
            }
            // q heads read from a fused qkv projection: a strided (L, H, D) view.
            for (h, d, tables) in [(32usize, 128usize, dt), (3, 64, DType::F32), (2, 10, dt)] {
                let qkv = rand(&[5, 2 * h * d], dt, 9);
                let x = Mlx::reshape(&Mlx::slice(&qkv, 1, 0, h * d).unwrap(), &[5, h, d]).unwrap();
                let w = rand(&[d], dt, 10);
                let (c, s) = (rand(&[5, 1, d], tables, 11), rand(&[5, 1, d], tables, 12));
                let got = rms_norm_rope(&x, &w, 1e-6, &c, &s).unwrap().unwrap();
                let want = Composed::<Mlx>::rms_norm_rope(&x, &w, 1e-6, &c, &s).unwrap();
                near(&got, &want, &format!("rms_norm_rope ({h},{d}) {tables} tables"));
            }
        }
    }
}
