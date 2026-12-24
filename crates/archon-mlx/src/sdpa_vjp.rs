use std::ffi::{c_int, c_void};

use archon_core::Result;
use archon_mlx_sys as sys;

use crate::ffi::{Array, VecArray, check, vec_get, vec_set};
use crate::sdpa_raw;

struct Attn {
    scale: f32,
    causal: bool,
}

unsafe extern "C" fn forward(res: *mut sys::mlx_vector_array, input: sys::mlx_vector_array, p: *mut c_void) -> c_int {
    let run = || -> Result<()> {
        let a = unsafe { &*(p as *const Attn) };
        let (q, k, v) = (vec_get(input, 0)?, vec_get(input, 1)?, vec_get(input, 2)?);
        let o = sdpa_raw(&q, &k, &v, a.scale, a.causal, None)?;
        unsafe { vec_set(res, &[&o]) }
    };
    run().is_err() as c_int
}

unsafe extern "C" fn drop_attn(p: *mut c_void) {
    drop(unsafe { Box::from_raw(p as *mut Attn) });
}

pub(crate) fn sdpa_vjp(q: &Array, k: &Array, v: &Array, g: &Array, scale: f32, causal: bool) -> Result<[Array; 3]> {
    let payload = Box::into_raw(Box::new(Attn { scale, causal })) as *mut c_void;
    let (mut outs, mut vjps) = (VecArray::empty(), VecArray::empty());
    let (primals, cot) = (VecArray::new(&[q, k, v]), VecArray::new(&[g]));
    unsafe {
        let f = sys::mlx_closure_new_func_payload(Some(forward), payload, Some(drop_attn));
        let r = check(sys::mlx_vjp(outs.raw_mut(), vjps.raw_mut(), f, primals.raw(), cot.raw()), "sdpa vjp");
        sys::mlx_closure_free(f);
        r?;
    }
    Ok([vjps.get(0)?, vjps.get(1)?, vjps.get(2)?])
}
