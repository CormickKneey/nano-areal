//! `archon probe`: what this Mac offers archon.

use std::time::Instant;

use anyhow::Result;
use archon_core::DType;
use archon_core::backend::Backend;
use archon_core::host::HostData;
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
    #[arg(long)]
    json: bool,
}

pub fn run(args: ProbeArgs) -> Result<()> {
    let metal = mlx::metal_available();
    let dev = mlx::device_info()?;
    let mem = mlx::memory_stats()?;
    let gemm = if args.gemm { Some(gemm_bench(args.gemm_size)?) } else { None };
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
    Ok(())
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
