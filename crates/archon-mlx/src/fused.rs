use archon_core::backend::UnaryOp;
use archon_core::{DType, Result};

use archon_core::Backend;

use crate::Mlx;
use crate::ffi::Array;
use crate::kernels::{Launch, Spec, TArg};

const VEC: usize = 4;
const GROUP: usize = 256;

const HEADER: &str = r#"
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

static GLU_BACKWARD: Spec = Spec {
    name: "archon_glu_backward",
    inputs: &["gate", "up", "g"],
    outputs: &["dgate", "dup"],
    source: r#"
  const uint i = thread_position_in_grid.x * N;
  uint r = i;
  int64_t lg = 0, lu = 0, lgg = 0;
  for (int a = gate_ndim - 1; a >= 0; --a) {
    const uint s = uint(gate_shape[a]);
    const uint c = r % s;
    r /= s;
    lg += int64_t(c) * gate_strides[a];
    lu += int64_t(c) * up_strides[a];
    lgg += int64_t(c) * g_strides[a];
  }
  const int64_t sg = gate_strides[gate_ndim - 1];
  const int64_t su = up_strides[gate_ndim - 1];
  const int64_t sgg = g_strides[gate_ndim - 1];
  for (int k = 0; k < N; ++k) {
    const float xv = static_cast<float>(gate[lg + k * sg]);
    const float uv = static_cast<float>(up[lu + k * su]);
    const float gv = static_cast<float>(g[lgg + k * sgg]);
    float act_v, dact_v;
    if (ACT == 0) {
      const float s = 1.0f / (1.0f + metal::precise::exp(-xv));
      act_v = xv * s;
      dact_v = s * (1.0f + xv * (1.0f - s));
    } else {
      const float c = 0.7978845608028654f;
      const float x2 = xv * xv;
      const float u = c * (xv + 0.044715f * x2 * xv);
      const float th = metal::precise::tanh(u);
      const float du = c * (1.0f + 3.0f * 0.044715f * x2);
      const float sech2 = (1.0f - th) * (1.0f + th);
      act_v = 0.5f * xv * (1.0f + th);
      dact_v = 0.5f * (1.0f + th) + 0.5f * xv * sech2 * du;
    }
    dgate[i + k] = static_cast<T>(gv * uv * dact_v);
    dup[i + k] = static_cast<T>(gv * act_v);
  }
"#,
    header: "",
    row_contiguous: false,
};

static RMS_NORM_BACKWARD_DX: Spec = Spec {
    name: "archon_rms_norm_backward_dx",
    inputs: &["x", "w", "g"],
    outputs: &["dx"],
    source: r#"
  const uint lid = thread_position_in_threadgroup.x;
  const uint tg = threads_per_threadgroup.x;
  const size_t base = size_t(threadgroup_position_in_grid.y) * D;
  threadgroup float partial_x2[32];
  threadgroup float partial_gnx[32];
  threadgroup float inv_s[2];
  float acc_x2 = 0.0f;
  float acc_gnx = 0.0f;
  for (uint i = lid; i < uint(D); i += tg) {
    const float xv = static_cast<float>(x[base + i]);
    const float gnv = static_cast<float>(g[base + i]) * static_cast<float>(w[i]);
    acc_x2 += xv * xv;
    acc_gnx += gnv * xv;
  }
  acc_x2 = simd_sum(acc_x2);
  acc_gnx = simd_sum(acc_gnx);
  if (thread_index_in_simdgroup == 0) {
    partial_x2[simdgroup_index_in_threadgroup] = acc_x2;
    partial_gnx[simdgroup_index_in_threadgroup] = acc_gnx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simdgroup_index_in_threadgroup == 0) {
    const uint nsg = (tg + 31) / 32;
    float vx2 = thread_index_in_simdgroup < nsg ? partial_x2[thread_index_in_simdgroup] : 0.0f;
    float vgnx = thread_index_in_simdgroup < nsg ? partial_gnx[thread_index_in_simdgroup] : 0.0f;
    vx2 = simd_sum(vx2);
    vgnx = simd_sum(vgnx);
    if (thread_index_in_simdgroup == 0) {
      const float r = metal::precise::rsqrt(vx2 / float(D) + as_type<float>(uint(EPS)));
      inv_s[0] = r;
      inv_s[1] = (vgnx / float(D)) * r * r;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = inv_s[0];
  const float c = inv_s[1];
  for (uint i = lid; i < uint(D); i += tg) {
    const float xv = static_cast<float>(x[base + i]);
    const float gnv = static_cast<float>(g[base + i]) * static_cast<float>(w[i]);
    dx[base + i] = static_cast<T>(r * (gnv - xv * c));
  }
"#,
    header: "",
    row_contiguous: true,
};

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

pub(crate) fn activation(op: UnaryOp, x: &Array) -> Option<Result<Array>> {
    let code = act_code(op)?;
    Some(elementwise(&ACTIVATION, code, &[x]))
}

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

pub(crate) fn glu_backward(op: UnaryOp, gate: &Array, up: &Array, g: &Array) -> Option<Result<[Array; 2]>> {
    let code = match op {
        UnaryOp::Silu => 0,
        UnaryOp::GeluTanh => 1,
        _ => return None,
    };
    let dt = gate.dtype();
    if !dt.is_float() || up.dtype() != dt || !g.dtype().is_float() {
        return None;
    }
    let shape = gate.shape();
    if up.shape() != shape || g.shape() != shape {
        return None;
    }
    let n = gate.size();
    if n == 0 {
        return Some((|| Ok([Mlx::full(&shape, 0.0, dt)?, Mlx::full(&shape, 0.0, dt)?]))());
    }
    if n > u32::MAX as usize {
        return None;
    }
    let last = shape.last().copied().unwrap_or(1);
    let per = if last.is_multiple_of(VEC) { VEC } else { 1 };
    let threads = n / per;
    Some((|| {
        let mut out = GLU_BACKWARD.launch(
            &[gate, up, g],
            Launch {
                outputs: &[(&shape, dt), (&shape, dt)],
                grid: [threads, 1, 1],
                threadgroup: [GROUP.min(threads), 1, 1],
                template: &[TArg::Type(c"T", dt), TArg::Int(c"ACT", code), TArg::Int(c"N", per as i32)],
            },
        )?;
        let dup = out.pop().expect("two outputs");
        let dgate = out.pop().expect("two outputs");
        Ok([dgate, dup])
    })())
}

pub(crate) fn rms_norm_backward_dx(x: &Array, w: &Array, eps: f32, g: &Array) -> Option<Result<Array>> {
    let (shape, dt) = (x.shape(), x.dtype());
    let d = *shape.last()?;
    if !dt.is_float() || !w.dtype().is_float() || !g.dtype().is_float() || g.shape() != shape || w.shape() != [d] {
        return None;
    }
    if d == 0 || x.size() > u32::MAX as usize || d > i32::MAX as usize {
        return None;
    }
    Some((|| {
        let rows = x.size() / d;
        if rows == 0 {
            return Mlx::full(&shape, 0.0, dt);
        }
        let tg = d.div_ceil(VEC).next_multiple_of(32).clamp(32, 1024);
        let mut out = RMS_NORM_BACKWARD_DX.launch(
            &[x, w, g],
            Launch {
                outputs: &[(&shape, dt)],
                grid: [tg, rows, 1],
                threadgroup: [tg, 1, 1],
                template: &[TArg::Type(c"T", dt), TArg::Int(c"D", d as i32), TArg::Int(c"EPS", eps.to_bits() as i32)],
            },
        )?;
        Ok(out.remove(0))
    })())
}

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
