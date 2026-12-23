//! [`Backend::sdpa_backward`](archon_core::Backend::sdpa_backward) on MLX:
//! the gradient of MLX's fused attention through MLX's own VJP. Traced under
//! `vjp`, `fast::scaled_dot_product_attention` runs its fused forward with
//! the log-sum-exp and differentiates with the blocked Metal backward
//! (`ScaledDotProductAttentionVJP`: f32 scores, P/dS in the input dtype for
//! the steel/NAX matmuls, f32 accumulators, key blocks above the causal
//! diagonal skipped, GQA by a broadcast stride). The forward output passed to
//! `sdpa_backward` is not read: the trace recomputes it with its LSE.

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
        // SAFETY: the payload is the closure's live `Attn` (freed by `drop_attn`).
        let a = unsafe { &*(p as *const Attn) };
        let (q, k, v) = (vec_get(input, 0)?, vec_get(input, 1)?, vec_get(input, 2)?);
        let o = sdpa_raw(&q, &k, &v, a.scale, a.causal, None)?;
        // SAFETY: `res` is the callback's output pointer.
        unsafe { vec_set(res, &[&o]) }
    };
    run().is_err() as c_int
}

unsafe extern "C" fn drop_attn(p: *mut c_void) {
    // SAFETY: `p` came from `Box::into_raw` in `sdpa_vjp` and is dropped once.
    drop(unsafe { Box::from_raw(p as *mut Attn) });
}

/// `[dq, dk, dv]` of `sdpa(q, k, v, scale, causal | none)` for cotangent `g`,
/// in the dtypes of `q, k, v` (lazy).
pub(crate) fn sdpa_vjp(q: &Array, k: &Array, v: &Array, g: &Array, scale: f32, causal: bool) -> Result<[Array; 3]> {
    let payload = Box::into_raw(Box::new(Attn { scale, causal })) as *mut c_void;
    let (mut outs, mut vjps) = (VecArray::empty(), VecArray::empty());
    let (primals, cot) = (VecArray::new(&[q, k, v]), VecArray::new(&[g]));
    // SAFETY: the closure owns the payload (freed by its destructor); every
    // vector handle is live, and the closure is released after the trace.
    unsafe {
        let f = sys::mlx_closure_new_func_payload(Some(forward), payload, Some(drop_attn));
        let r = check(sys::mlx_vjp(outs.raw_mut(), vjps.raw_mut(), f, primals.raw(), cot.raw()), "sdpa vjp");
        sys::mlx_closure_free(f);
        r?;
    }
    Ok([vjps.get(0)?, vjps.get(1)?, vjps.get(2)?])
}

#[cfg(test)]
mod tests {
    use archon_core::backend::{AttnMask, Backend};
    use archon_core::host::HostData;
    use archon_core::{DType, attention};

    use crate::{Array, Mlx};

    fn rand(shape: &[usize], seed: u32) -> Array {
        let n: usize = shape.iter().product();
        let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        let v: Vec<f32> = (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect();
        Mlx::cast(&Mlx::from_host(HostData::F32(&v), shape).unwrap(), DType::BF16).unwrap()
    }

    /// `cargo test -p archon-mlx --release --lib -- --ignored --nocapture bench_sdpa_backward`:
    /// one causal attention backward at training shapes (bf16, D 128;
    /// Qwen3-VL-4B 32/8 heads, Qwen2.5-Omni-3B 16/2), fused VJP vs the
    /// blocked composition.
    #[test]
    #[ignore]
    fn bench_sdpa_backward() {
        let d = 128;
        let scale = (d as f32).powf(-0.5);
        // The first entry warms the GPU clocks.
        for (hq, hkv, l) in [(32, 8, 1537), (32, 8, 1537), (16, 2, 1100), (16, 2, 2600)] {
            let (q, k, v, g) =
                (rand(&[1, hq, l, d], 1), rand(&[1, hkv, l, d], 2), rand(&[1, hkv, l, d], 3), rand(&[1, hq, l, d], 4));
            let o = Mlx::sdpa(&q, &k, &v, scale, AttnMask::Causal).unwrap();
            Mlx::eval(&[&q, &k, &v, &g, &o]).unwrap();
            let time = |f: &dyn Fn() -> [Array; 3]| {
                let run = || {
                    let gs = f();
                    Mlx::eval(&gs.iter().collect::<Vec<_>>()).unwrap();
                };
                run();
                let t = std::time::Instant::now();
                for _ in 0..10 {
                    run();
                }
                t.elapsed().as_secs_f64() * 1e3 / 10.0
            };
            let fused = time(&|| Mlx::sdpa_backward(&q, &k, &v, &o, &g, scale, AttnMask::Causal).unwrap());
            let composed = time(&|| {
                attention::sdpa_backward_composed::<Mlx>(&q, &k, &v, &o, &g, scale, AttnMask::Causal).unwrap()
            });
            let forward = {
                Mlx::eval(&[&Mlx::sdpa(&q, &k, &v, scale, AttnMask::Causal).unwrap()]).unwrap();
                let t = std::time::Instant::now();
                for _ in 0..10 {
                    Mlx::eval(&[&Mlx::sdpa(&q, &k, &v, scale, AttnMask::Causal).unwrap()]).unwrap();
                }
                t.elapsed().as_secs_f64() * 1e3 / 10.0
            };
            println!(
                "hq{hq:<2} hkv{hkv} L{l:<4} forward {forward:6.2} ms  fused backward {fused:6.2} ms  composed {composed:6.2} ms  x{:.2}",
                composed / fused
            );
        }
    }
}
