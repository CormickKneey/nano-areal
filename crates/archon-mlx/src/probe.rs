//! M0 go/no-go probe: MLX autograd, custom VJP and compile work through our
//! FFI (closures backed by Rust callbacks). M2's `TrainBackend` builds on
//! exactly these entry points; custom VJP is how exact-mode training reuses
//! the inference kernels in the backward pass.

use std::ffi::{c_int, c_void};
use std::ptr;

use archon_core::Result;
use archon_core::backend::{Backend, BinaryOp, ReduceOp, UnaryOp};
use archon_core::host::HostData;
use archon_mlx_sys as sys;

use crate::Mlx;
use crate::ffi::{Array, VecArray, check, vec_get, vec_set};

const X: [f32; 4] = [-1.5, 0.25, 1.0, 2.0];

fn x() -> Array {
    Mlx::from_host(HostData::F32(&X), &[4]).unwrap()
}

fn host(a: &Array) -> Vec<f32> {
    Mlx::to_host_f32(a).unwrap()
}

/// Wrap a Rust body as an mlx-c closure callback status.
fn status(r: Result<()>) -> c_int {
    r.is_err() as c_int
}

unsafe extern "C" fn sum_sq(res: *mut sys::mlx_vector_array, input: sys::mlx_vector_array, _: *mut c_void) -> c_int {
    status((|| {
        let x = vec_get(input, 0)?;
        let y = Mlx::reduce(ReduceOp::Sum, &Mlx::unary(UnaryOp::Square, &x)?, 0, false)?;
        // SAFETY: `res` is the callback's output pointer.
        unsafe { vec_set(res, &[&y]) }
    })())
}

/// `x * k` with `k` read from the payload.
unsafe extern "C" fn scale(res: *mut sys::mlx_vector_array, input: sys::mlx_vector_array, p: *mut c_void) -> c_int {
    status((|| {
        // SAFETY: the payload is a live `f32` owned by the test.
        let k = unsafe { *(p as *const f32) };
        let y = Mlx::binary(BinaryOp::Mul, &vec_get(input, 0)?, &Mlx::full(&[], k as f64, archon_core::DType::F32)?)?;
        // SAFETY: `res` is the callback's output pointer.
        unsafe { vec_set(res, &[&y]) }
    })())
}

/// Custom VJP for `scale`: deliberately returns `7 * cotangent`.
unsafe extern "C" fn scale_vjp(
    res: *mut sys::mlx_vector_array,
    _primals: sys::mlx_vector_array,
    cotangents: sys::mlx_vector_array,
    _outputs: sys::mlx_vector_array,
    _: *mut c_void,
) -> c_int {
    status((|| {
        let g = Mlx::binary(BinaryOp::Mul, &vec_get(cotangents, 0)?, &Mlx::full(&[], 7.0, archon_core::DType::F32)?)?;
        // SAFETY: `res` is the callback's output pointer.
        unsafe { vec_set(res, &[&g]) }
    })())
}

unsafe extern "C" fn gelu_like(res: *mut sys::mlx_vector_array, input: sys::mlx_vector_array, _: *mut c_void) -> c_int {
    status((|| {
        let x = vec_get(input, 0)?;
        let y = Mlx::binary(BinaryOp::Mul, &x, &Mlx::unary(UnaryOp::Tanh, &x)?)?;
        let y = Mlx::binary(BinaryOp::Add, &y, &Mlx::unary(UnaryOp::Exp, &x)?)?;
        // SAFETY: `res` is the callback's output pointer.
        unsafe { vec_set(res, &[&y]) }
    })())
}

#[test]
fn value_and_grad() {
    unsafe {
        let f = sys::mlx_closure_new_func_payload(Some(sum_sq), ptr::null_mut(), None);
        let mut vg = sys::mlx_closure_value_and_grad_new();
        check(sys::mlx_value_and_grad(&mut vg, f, [0].as_ptr(), 1), "value_and_grad").unwrap();
        let (mut vals, mut grads) = (VecArray::empty(), VecArray::empty());
        let input = VecArray::new(&[&x()]);
        check(sys::mlx_closure_value_and_grad_apply(vals.raw_mut(), grads.raw_mut(), vg, input.raw()), "apply")
            .unwrap();
        assert_eq!(host(&vals.get(0).unwrap()), vec![X.iter().map(|v| v * v).sum::<f32>()]);
        assert_eq!(host(&grads.get(0).unwrap()), X.map(|v| 2.0 * v));
        sys::mlx_closure_value_and_grad_free(vg);
        sys::mlx_closure_free(f);
    }
}

#[test]
fn custom_vjp_overrides_the_backward() {
    let k = Box::new(3.0f32);
    unsafe {
        let f = sys::mlx_closure_new_func_payload(Some(scale), &*k as *const f32 as *mut c_void, None);
        let bwd = sys::mlx_closure_custom_new_func_payload(Some(scale_vjp), ptr::null_mut(), None);
        let mut g = sys::mlx_closure_new();
        check(sys::mlx_custom_vjp(&mut g, f, bwd), "custom_vjp").unwrap();
        let (mut outs, mut vjps) = (VecArray::empty(), VecArray::empty());
        let primals = VecArray::new(&[&x()]);
        let ones = Mlx::full(&[4], 1.0, archon_core::DType::F32).unwrap();
        let cot = VecArray::new(&[&ones]);
        check(sys::mlx_vjp(outs.raw_mut(), vjps.raw_mut(), g, primals.raw(), cot.raw()), "vjp").unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(host(&outs.get(0).unwrap()), X.map(|v| 3.0 * v));
        assert_eq!(host(&vjps.get(0).unwrap()), vec![7.0; 4]);
        for c in [g, f] {
            sys::mlx_closure_free(c);
        }
        sys::mlx_closure_custom_free(bwd);
    }
}

#[test]
fn compile_matches_eager() {
    unsafe {
        let f = sys::mlx_closure_new_func_payload(Some(gelu_like), ptr::null_mut(), None);
        let mut c = sys::mlx_closure_new();
        check(sys::mlx_compile(&mut c, f, false), "compile").unwrap();
        let input = VecArray::new(&[&x()]);
        let mut eager = VecArray::empty();
        check(sys::mlx_closure_apply(eager.raw_mut(), f, input.raw()), "apply").unwrap();
        let want = host(&eager.get(0).unwrap());
        for _ in 0..2 {
            let mut out = VecArray::empty();
            check(sys::mlx_closure_apply(out.raw_mut(), c, input.raw()), "apply compiled").unwrap();
            let got = host(&out.get(0).unwrap());
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{got:?} vs {want:?}");
            }
        }
        sys::mlx_closure_free(c);
        sys::mlx_closure_free(f);
    }
}
