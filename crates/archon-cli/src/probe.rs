//! `archon probe`: what this Mac offers archon.

use std::time::Instant;

use anyhow::Result;
use archon_core::backend::{Backend, ReduceOp};
use archon_core::host::HostData;
use archon_core::{DType, QuantSpec};
use archon_mlx as mlx;
use archon_mlx::Mlx;
use clap::Args;
use serde_json::{Value, json};

#[derive(Args, Debug)]
pub struct ProbeArgs {
    /// Also measure square GEMM throughput (bf16, f32, f32 with TF32).
    #[arg(long)]
    gemm: bool,
    /// GEMM side length for `--gemm`.
    #[arg(long, default_value_t = 4096)]
    gemm_size: usize,
    /// Also measure the decode roofline: streaming-read, 4-bit qmv and bf16
    /// matvec bandwidth over ~1 GiB working sets (well past the SLC).
    #[arg(long)]
    bandwidth: bool,
    #[arg(long)]
    json: bool,
}

pub fn run(args: ProbeArgs) -> Result<()> {
    let metal = mlx::metal_available();
    let dev = mlx::device_info()?;
    let mem = mlx::memory_stats()?;
    let gemm = if args.gemm { Some(gemm_bench(args.gemm_size)?) } else { None };
    let bw = if args.bandwidth { Some(bandwidth_bench()?) } else { None };
    let report = json!({
        "metal": metal,
        "device": dev.name,
        "architecture": dev.architecture,
        "gpu_generation": dev.gpu_generation(),
        "nax": dev.nax(),
        "memory_bytes": dev.memory_size,
        "gpu_working_set_bytes": dev.max_recommended_working_set_size,
        "max_buffer_bytes": dev.max_buffer_length,
        "mlx_version": mlx::mlx_version()?,
        "tf32": mlx::tf32_enabled()?,
        "allocator": { "active": mem.active, "peak": mem.peak, "cache": mem.cache },
        "gemm_tflops": gemm.as_ref().map(|g| json!({
            "n": args.gemm_size, "bf16": g[0], "f32": g[1], "f32_tf32": g[2],
        })),
        "bandwidth_gbs": bw.as_ref().map(|b| json!({
            "stream_read": b.stream, "qmv_q4": b.qmv_q4, "mv_bf16": b.mv_bf16,
        })),
    });
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    let generation = dev.gpu_generation().map_or("?".into(), |g| g.to_string());
    println!("device     {} ({}, gpu gen {generation}, metal {})", dev.name, dev.architecture, yes(metal));
    println!("NAX        {}", yes(dev.nax()));
    println!(
        "memory     {} unified, GPU working set {}, max buffer {}",
        gib(dev.memory_size),
        gib(dev.max_recommended_working_set_size),
        gib(dev.max_buffer_length)
    );
    println!(
        "mlx        {} (tf32 {})",
        report["mlx_version"].as_str().unwrap_or("?"),
        on(report["tf32"] == Value::Bool(true))
    );
    println!("allocator  active {}, peak {}, cache {}", bytes(mem.active), bytes(mem.peak), bytes(mem.cache));
    if let Some(g) = gemm {
        let n = args.gemm_size;
        println!("gemm {n}³  bf16 {:.1} TFLOP/s | f32 {:.1} | f32+tf32 {:.1}", g[0], g[1], g[2]);
    }
    if let Some(b) = bw {
        println!(
            "bandwidth  stream read {:.0} GB/s | qmv 4-bit {:.0} GB/s | matvec bf16 {:.0} GB/s",
            b.stream, b.qmv_q4, b.mv_bf16
        );
        println!("roofline   decode c=1 <= {:.0} tok/s per GB of 4-bit weights read per token", b.qmv_q4);
    }
    Ok(())
}

/// Effective GB/s (1e9 B/s) of the reads that bound decode.
struct Bandwidth {
    /// Row-sum over a 1 GiB f32 array.
    stream: f64,
    /// 4-bit (group 64) matvec chain shaped like a 4B decoder MLP.
    qmv_q4: f64,
    /// The same chain with dense bf16 weights.
    mv_bf16: f64,
}

/// Decoder MLP shape of the M1 target (Qwen3-VL-4B: hidden 2560, mlp 9728).
const BW_HIDDEN: usize = 2560;
const BW_MLP: usize = 9728;

fn bandwidth_bench() -> Result<Bandwidth> {
    let mut rng = XorShift(0x2545_F491_4F6C_DD1D);

    let (rows, cols) = (1usize << 16, 4096usize);
    let big = Mlx::from_host(HostData::F32(&rng.f32s(rows * cols, 1.0)), &[rows, cols])?;
    Mlx::eval(&[&big])?;
    let stream = median_secs(|| {
        Mlx::eval(&[&Mlx::reduce(ReduceOp::Sum, &big, 1, false)?])?;
        Ok(())
    })?;
    let stream = (rows * cols * 4) as f64 / stream / 1e9;
    drop(big);

    // Dependent up/down pairs, like decode: each step reads one whole matrix
    // to produce the next activation.
    let spec = QuantSpec::affine(4, 64)?;
    let quant = |rng: &mut XorShift, out: usize, inp: usize| -> Result<[<Mlx as Backend>::Tensor; 3]> {
        let packed = spec.packed_cols(inp)?;
        let words: Vec<u32> = (0..out * packed).map(|_| rng.next() as u32).collect();
        // Codes are uniform in [0, 15]; scale so each output keeps unit variance.
        let scale = 1.0 / ((inp as f32).sqrt() * 4.61);
        let groups = inp / spec.group_size;
        let w = Mlx::from_host(HostData::U32(&words), &[out, packed])?;
        let s = Mlx::cast(&Mlx::from_host(HostData::F32(&vec![scale; out * groups]), &[out, groups])?, DType::BF16)?;
        let b =
            Mlx::cast(&Mlx::from_host(HostData::F32(&vec![-7.5 * scale; out * groups]), &[out, groups])?, DType::BF16)?;
        Mlx::eval(&[&w, &s, &b])?;
        Ok([w, s, b])
    };
    let mut q = Vec::new();
    for _ in 0..36 {
        q.push((quant(&mut rng, BW_MLP, BW_HIDDEN)?, quant(&mut rng, BW_HIDDEN, BW_MLP)?));
    }
    let x0 = Mlx::cast(&Mlx::from_host(HostData::F32(&rng.f32s(BW_HIDDEN, 1.0)), &[1, BW_HIDDEN])?, DType::BF16)?;
    let qbytes: usize = q.iter().flat_map(|(u, d)| u.iter().chain(d)).map(nbytes).sum();
    let qmv = median_secs(|| {
        let mut x = x0.clone();
        for ([uw, us, ub], [dw, ds, db]) in &q {
            let h = Mlx::quantized_matmul(&x, uw, us, ub, spec)?;
            x = Mlx::quantized_matmul(&h, dw, ds, db, spec)?;
        }
        Ok(Mlx::eval(&[&x])?)
    })?;
    let qmv_q4 = qbytes as f64 / qmv / 1e9;
    drop(q);

    let dense = |rng: &mut XorShift, out: usize, inp: usize| -> Result<<Mlx as Backend>::Tensor> {
        let w = Mlx::from_host(HostData::F32(&rng.f32s(out * inp, (3.0 / inp as f32).sqrt())), &[out, inp])?;
        let w = Mlx::cast(&w, DType::BF16)?;
        Mlx::eval(&[&w])?;
        Ok(w)
    };
    let mut d = Vec::new();
    for _ in 0..5 {
        d.push((dense(&mut rng, BW_MLP, BW_HIDDEN)?, dense(&mut rng, BW_HIDDEN, BW_MLP)?));
    }
    let dbytes: usize = d.iter().map(|(u, w)| nbytes(u) + nbytes(w)).sum();
    let mv = median_secs(|| {
        let mut x = x0.clone();
        for (up, down) in &d {
            x = Mlx::linear(&Mlx::linear(&x, up, None)?, down, None)?;
        }
        Ok(Mlx::eval(&[&x])?)
    })?;
    Ok(Bandwidth { stream, qmv_q4, mv_bf16: dbytes as f64 / mv / 1e9 })
}

fn nbytes(t: &<Mlx as Backend>::Tensor) -> usize {
    Mlx::shape(t).iter().product::<usize>() * Mlx::dtype(t).size()
}

/// Median wall time of 10 runs after 2 warmups.
fn median_secs(mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    let mut secs = Vec::new();
    for i in 0..12 {
        let t = Instant::now();
        f()?;
        if i >= 2 {
            secs.push(t.elapsed().as_secs_f64());
        }
    }
    secs.sort_by(f64::total_cmp);
    Ok(secs[secs.len() / 2])
}

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in `[-amp, amp)`.
    fn f32s(&mut self, n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|_| ((self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * amp).collect()
    }
}

/// TFLOP/s of `n x n @ n x n` for bf16, f32 and f32 with TF32 (median of 10).
fn gemm_bench(n: usize) -> Result<[f64; 3]> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let host: Vec<f32> = (0..n * n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect();
    let a32 = Mlx::from_host(HostData::F32(&host), &[n, n])?;
    let b32 = Mlx::permute(&a32, &[1, 0])?;
    let a16 = Mlx::cast(&a32, DType::BF16)?;
    let b16 = Mlx::cast(&b32, DType::BF16)?;
    Mlx::eval(&[&a32, &b32, &a16, &b16])?;

    let tf32_was = mlx::tf32_enabled()?;
    let time = |a: &<Mlx as Backend>::Tensor, b: &<Mlx as Backend>::Tensor| -> Result<f64> {
        let mut secs = Vec::new();
        for i in 0..12 {
            let t = Instant::now();
            Mlx::eval(&[&Mlx::matmul(a, b)?])?;
            if i >= 2 {
                secs.push(t.elapsed().as_secs_f64());
            }
        }
        secs.sort_by(f64::total_cmp);
        Ok(2.0 * (n as f64).powi(3) / secs[secs.len() / 2] / 1e12)
    };
    mlx::set_tf32(false)?;
    let bf16 = time(&a16, &b16)?;
    let f32 = time(&a32, &b32)?;
    mlx::set_tf32(true)?;
    let tf32 = time(&a32, &b32);
    mlx::set_tf32(tf32_was)?;
    Ok([bf16, f32, tf32?])
}

fn yes(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn on(b: bool) -> &'static str {
    if b { "on" } else { "off" }
}

fn gib(bytes: usize) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

fn bytes(n: usize) -> String {
    match n {
        0..1024 => format!("{n} B"),
        1024..0x10_0000 => format!("{:.1} KiB", n as f64 / 1024.0),
        0x10_0000..0x4000_0000 => format!("{:.1} MiB", n as f64 / 1048576.0),
        _ => gib(n),
    }
}
