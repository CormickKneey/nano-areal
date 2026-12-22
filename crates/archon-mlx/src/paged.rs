//! Paged KV operators on MLX.
//!
//! * `scatter_rows`: `mlx::scatter` along axis 0 (MLX updates in place when
//!   the destination buffer has no other users, which is how
//!   `PagedStore` holds its pools).
//! * `paged_attention`: decode rows (sequences with `q_len <=
//!   DECODE_MAX_Q`) run the Metal kernel in `paged_attention.metal`, which
//!   reads keys straight from the pools through the block tables; longer
//!   query chunks (prefill) gather their keys and run `fast_sdpa`
//!   ([`paged_attention_seq`]), where the gather is amortized over many
//!   queries. The path depends only on a sequence's own `q_len`, so the
//!   operator stays batch-invariant. Shapes the kernel does not cover fall
//!   back to the composition.

use std::cell::OnceCell;
use std::ffi::{CString, c_char, c_int};

use archon_core::attention::{PagedMeta, check_scatter, paged_attention_composed, paged_attention_seq};
use archon_core::host::HostData;
use archon_core::{Backend, DType, Result};
use archon_mlx_sys as sys;

use crate::ffi::{self, Array, VecArray, check, dims, err, to_mlx};
use crate::{Mlx, scalar};

/// Longest query chunk served by the decode kernel.
pub(crate) const DECODE_MAX_Q: usize = 8;
/// Threadgroup memory the kernel's merge buffers may use.
const TG_BYTES: usize = 16 * 1024;
const SOURCE: &str = include_str!("paged_attention.metal");

pub(crate) fn scatter_rows(dst: &Array, idx: &Array, src: &Array) -> Result<Array> {
    check_scatter(&dst.shape(), dst.dtype(), &idx.shape(), idx.dtype(), &src.shape(), src.dtype())?;
    if idx.size() == 0 {
        return Ok(dst.clone());
    }
    // `mlx::scatter` updates are `idx.shape ++ slice shape`, the slice being
    // one row of `dst`.
    let mut shape = src.shape();
    shape.insert(1, 1);
    let updates = Mlx::reshape(src, &shape)?;
    // SAFETY: live arrays.
    Array::op("scatter_rows", |res, s| unsafe {
        sys::mlx_scatter_single(res, dst.raw(), idx.raw(), updates.raw(), 0, s)
    })
}

/// Whether the decode kernel covers heads of `(rep, d)` in `dtype`.
pub(crate) fn kernel_supports(rep: usize, d: usize, dtype: DType) -> bool {
    dtype.is_float() && d.is_multiple_of(32) && (32..=256).contains(&d) && (1..=8).contains(&rep) && rep * d <= 1024
}

/// Simdgroups per threadgroup: a function of `(rep, d)` only, so the
/// reduction order never depends on the batch.
fn simdgroups(rep: usize, d: usize) -> usize {
    (TG_BYTES / (rep * d * 4)).clamp(1, 8)
}

pub(crate) fn paged_attention(
    q: &Array,
    k_pool: &Array,
    v_pool: &Array,
    meta: &PagedMeta<Mlx>,
    scale: f32,
) -> Result<Array> {
    let (hq, hkv, d) = meta.check(q, k_pool, v_pool)?;
    if !kernel_supports(hq / hkv, d, q.dtype()) {
        return paged_attention_composed::<Mlx>(q, k_pool, v_pool, meta, scale);
    }
    let short = |s: usize| meta.seqs()[s].q_len <= DECODE_MAX_Q;
    let nseq = meta.seqs().len();
    let mut rows = Vec::new();
    for s in (0..nseq).filter(|&s| short(s)) {
        let seq = &meta.seqs()[s];
        for i in 0..seq.q_len {
            rows.extend([(meta.cu_q()[s] + i) as i32, s as i32, (seq.kv_len - seq.q_len + i + 1) as i32]);
        }
    }
    let decoded =
        if rows.is_empty() { None } else { Some(decode(q, k_pool, v_pool, meta, &rows, scale, (hq, hkv, d))?) };
    if (0..nseq).all(short) {
        return Ok(decoded.expect("decode rows"));
    }
    let flat = |p: &Array| Mlx::reshape(p, &[meta.slots(), hkv * d]);
    let (kf, vf) = (flat(k_pool)?, flat(v_pool)?);
    // Sequence order: runs of decode sequences are slices of the kernel output.
    let (mut parts, mut at, mut s) = (Vec::new(), 0, 0);
    while s < nseq {
        if short(s) {
            let start = at;
            while s < nseq && short(s) {
                at += meta.seqs()[s].q_len;
                s += 1;
            }
            parts.push(Mlx::slice(decoded.as_ref().expect("decode rows"), 0, start, at)?);
        } else {
            parts.push(paged_attention_seq::<Mlx>(q, &kf, &vf, meta, s, scale, (hq, hkv, d))?);
            s += 1;
        }
    }
    Mlx::concat(&parts.iter().collect::<Vec<_>>(), 0)
}

/// The decode kernel over `rows` (`[q row, seq, visible keys]` triples):
/// `(R, Hq, D)`.
fn decode(
    q: &Array,
    k_pool: &Array,
    v_pool: &Array,
    meta: &PagedMeta<Mlx>,
    rows: &[i32],
    scale: f32,
    (hq, hkv, d): (usize, usize, usize),
) -> Result<Array> {
    let (r, rep) = (rows.len() / 3, hq / hkv);
    let nsg = simdgroups(rep, d);
    let rows = Mlx::from_host(HostData::I32(rows), &[r, 3])?;
    let params = [meta.block_size(), meta.max_blocks(), hkv].map(|v| v as i32);
    let params = Mlx::from_host(HostData::I32(&params), &[3])?;
    let scale = scalar(scale)?;
    let inputs = VecArray::new(&[q, k_pool, v_pool, meta.block_tables(), &rows, &params, &scale]);
    let config = Config::new()?;
    let out_shape = dims(&[r, hq, d])?;
    let width = (32 * nsg) as c_int;
    // SAFETY: `config` is live; names are NUL-terminated and copied by mlx-c.
    unsafe {
        let c = config.0;
        check(
            sys::mlx_fast_metal_kernel_config_add_output_arg(c, out_shape.as_ptr(), 3, to_mlx(q.dtype())),
            "kernel output",
        )?;
        check(sys::mlx_fast_metal_kernel_config_set_grid(c, width, dims(&[r])?[0], hkv as c_int), "kernel grid")?;
        check(sys::mlx_fast_metal_kernel_config_set_thread_group(c, width, 1, 1), "kernel threadgroup")?;
        check(
            sys::mlx_fast_metal_kernel_config_add_template_arg_dtype(c, c"T".as_ptr(), to_mlx(q.dtype())),
            "kernel T",
        )?;
        for (name, v) in [(c"D", d), (c"REP", rep), (c"NSG", nsg)] {
            check(sys::mlx_fast_metal_kernel_config_add_template_arg_int(c, name.as_ptr(), v as c_int), "kernel arg")?;
        }
    }
    let mut outputs = VecArray::empty();
    KERNEL.with(|k| -> Result<()> {
        let kernel = k.get_or_init(Kernel::new);
        let kernel = kernel.as_ref().map_err(|e| err(format!("paged_attention kernel: {e}")))?;
        // SAFETY: live kernel, inputs and config; writes the output vector.
        check(
            unsafe {
                sys::mlx_fast_metal_kernel_apply(outputs.raw_mut(), kernel.0, inputs.raw(), config.0, ffi::stream())
            },
            "paged_attention kernel",
        )
    })?;
    outputs.get(0)
}

thread_local! {
    static KERNEL: OnceCell<std::result::Result<Kernel, String>> = const { OnceCell::new() };
}

struct Kernel(sys::mlx_fast_metal_kernel);

impl Kernel {
    fn new() -> std::result::Result<Self, String> {
        ffi::init();
        let names = |list: &[&str]| -> StringVec { StringVec::new(list) };
        let (inputs, outputs) =
            (names(&["q", "k_pool", "v_pool", "tables", "rows", "params", "scale"]), names(&["out"]));
        let source = CString::new(SOURCE).map_err(|e| e.to_string())?;
        // SAFETY: NUL-terminated strings and live string vectors, all copied by mlx-c.
        let raw = unsafe {
            sys::mlx_fast_metal_kernel_new(
                c"archon_paged_attention".as_ptr(),
                inputs.0,
                outputs.0,
                source.as_ptr(),
                c"".as_ptr(),
                true,
                false,
            )
        };
        if raw.ctx.is_null() { Err("mlx_fast_metal_kernel_new failed".into()) } else { Ok(Self(raw)) }
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: we own this handle.
        unsafe { sys::mlx_fast_metal_kernel_free(self.0) };
    }
}

struct Config(sys::mlx_fast_metal_kernel_config);

impl Config {
    fn new() -> Result<Self> {
        ffi::init();
        // SAFETY: allocates a config.
        let raw = unsafe { sys::mlx_fast_metal_kernel_config_new() };
        if raw.ctx.is_null() { Err(err("mlx_fast_metal_kernel_config_new failed")) } else { Ok(Self(raw)) }
    }
}

impl Drop for Config {
    fn drop(&mut self) {
        // SAFETY: we own this handle.
        unsafe { sys::mlx_fast_metal_kernel_config_free(self.0) };
    }
}

struct StringVec(sys::mlx_vector_string);

impl StringVec {
    fn new(list: &[&str]) -> Self {
        let owned: Vec<CString> = list.iter().map(|s| CString::new(*s).expect("no NUL in kernel names")).collect();
        let mut ptrs: Vec<*const c_char> = owned.iter().map(|s| s.as_ptr()).collect();
        // SAFETY: `ptrs` holds `len` NUL-terminated strings; mlx-c copies them.
        Self(unsafe { sys::mlx_vector_string_new_data(ptrs.as_mut_ptr(), ptrs.len()) })
    }
}

impl Drop for StringVec {
    fn drop(&mut self) {
        // SAFETY: we own this handle.
        unsafe { sys::mlx_vector_string_free(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use archon_core::attention::PagedSeq;

    use super::*;

    fn rand(shape: &[usize], dt: DType, seed: u32) -> Array {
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
        Mlx::cast(&Mlx::from_host(HostData::F32(&v), shape).unwrap(), dt).unwrap()
    }

    /// The kernel (not just the trait method, which may fall back) against
    /// the gather + sdpa composition, on decode rows with long contexts.
    #[test]
    fn decode_kernel_matches_composition() {
        for (dt, tol) in [(DType::F32, 2e-5), (DType::BF16, 2e-2), (DType::F16, 4e-3)] {
            for (hkv, rep, d, bs) in [(2, 1, 32, 16), (1, 4, 64, 5), (8, 4, 128, 16), (2, 8, 128, 16)] {
                assert!(kernel_supports(rep, d, dt));
                let num_blocks = 160;
                let mut free: Vec<u32> = (0..num_blocks as u32).rev().collect();
                let seqs: Vec<PagedSeq> = [(1, 1), (1, 300), (3, 47), (8, 8), (2, 333)]
                    .into_iter()
                    .map(|(q_len, kv_len)| PagedSeq {
                        q_len,
                        kv_len,
                        blocks: (0..kv_len.div_ceil(bs)).map(|_| free.pop().unwrap()).collect(),
                    })
                    .collect();
                let meta = PagedMeta::<Mlx>::new(bs, num_blocks, seqs).unwrap();
                let q = rand(&[meta.rows(), hkv * rep, d], dt, 1);
                let (kp, vp) = (rand(&[meta.slots(), hkv, d], dt, 2), rand(&[meta.slots(), hkv, d], dt, 3));
                let scale = (d as f32).powf(-0.5);
                let want =
                    Mlx::to_host_f32(&paged_attention_composed::<Mlx>(&q, &kp, &vp, &meta, scale).unwrap()).unwrap();
                let got = Mlx::to_host_f32(&paged_attention(&q, &kp, &vp, &meta, scale).unwrap()).unwrap();
                let err = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err <= tol, "{dt} hkv{hkv} rep{rep} D{d} bs{bs}: max|err| {err:e}");
            }
        }
    }

    /// `cargo test -p archon-mlx --release -- --ignored --nocapture bench_paged_decode`:
    /// one layer's decode attention for Qwen3-VL-4B heads, kernel vs gather + sdpa.
    #[test]
    #[ignore]
    fn bench_paged_decode() {
        let (hq, hkv, d, bs, dt) = (32, 8, 128, 16, DType::BF16);
        let scale = (d as f32).powf(-0.5);
        // The first entry warms the GPU clocks (cold runs read ~3x slower).
        for (c, ctx) in [(8, 4096), (1, 1024), (1, 4096), (8, 1024), (8, 4096), (32, 1024)] {
            let blocks_per = ctx / bs;
            let num_blocks = c * blocks_per + 1;
            let mut ids: Vec<u32> = (0..num_blocks as u32).collect();
            ids.reverse();
            let seqs: Vec<PagedSeq> =
                (0..c).map(|_| PagedSeq { q_len: 1, kv_len: ctx, blocks: ids.drain(..blocks_per).collect() }).collect();
            let meta = PagedMeta::<Mlx>::new(bs, num_blocks, seqs).unwrap();
            let q = rand(&[c, hq, d], dt, 1);
            let (kp, vp) = (rand(&[meta.slots(), hkv, d], dt, 2), rand(&[meta.slots(), hkv, d], dt, 3));
            Mlx::eval(&[&q, &kp, &vp]).unwrap();
            let layers = 36;
            let time = |f: &dyn Fn() -> Array| {
                Mlx::eval(&[&f()]).unwrap();
                let t = std::time::Instant::now();
                for _ in 0..5 {
                    let outs: Vec<Array> = (0..layers).map(|_| f()).collect();
                    Mlx::eval(&outs.iter().collect::<Vec<_>>()).unwrap();
                }
                t.elapsed().as_secs_f64() * 1e6 / (5 * layers) as f64
            };
            let kernel = time(&|| paged_attention(&q, &kp, &vp, &meta, scale).unwrap());
            let composed = time(&|| paged_attention_composed::<Mlx>(&q, &kp, &vp, &meta, scale).unwrap());
            let gb = (2 * c * ctx * hkv * d * 2) as f64 / 1e9;
            println!(
                "c={c:<2} ctx={ctx:<5} kernel {kernel:7.1} us ({:5.1} GB/s)  gather+sdpa {composed:7.1} us  x{:.2}",
                gb / (kernel * 1e-6),
                composed / kernel
            );
        }
    }
}
