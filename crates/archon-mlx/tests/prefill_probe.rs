//! Prefill building blocks at Qwen3-VL-4B sizes (one 1280x720 image: 3520
//! patches, 880 + ~16 text tokens). `cargo test -p archon-mlx --release
//! --test prefill_probe -- --ignored --nocapture`.

use archon_core::{AttnMask, DType, QuantSpec, Tensor};
use archon_mlx::Mlx;

type T = Tensor<Mlx>;

fn rand(shape: &[usize], dt: DType, seed: u32) -> T {
    let n: usize = shape.iter().product();
    let mut s = seed.wrapping_mul(2_654_435_761).max(1);
    let v: Vec<f32> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * 0.1
        })
        .collect();
    T::from_f32(&v, shape).unwrap().cast(dt).unwrap()
}

fn rand_u32(shape: &[usize], seed: u32) -> T {
    let n: usize = shape.iter().product();
    let mut s = seed.max(1);
    let v: Vec<u32> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        })
        .collect();
    T::from_u32(&v, shape).unwrap()
}

/// Mean ms of `reps` dependent applications of `f`.
fn time(name: &str, flops: f64, reps: usize, x0: &T, f: &dyn Fn(&T) -> T) {
    let run = || {
        let mut x = x0.clone();
        for _ in 0..reps {
            x = f(&x);
        }
        x.eval().unwrap();
    };
    run();
    let t = std::time::Instant::now();
    for _ in 0..3 {
        run();
    }
    let ms = t.elapsed().as_secs_f64() * 1e3 / (3 * reps) as f64;
    println!("{name:<44} {ms:8.3} ms  {:6.2} TFLOP/s", flops / (ms * 1e-3) / 1e12);
}

#[test]
#[ignore]
fn prefill_probe() {
    let bf = DType::BF16;
    // Vision: 3520 patches, hidden 1024, 16 heads x 64, MLP 4096.
    let np = 3520;
    let x = rand(&[np, 1024], bf, 1);
    let (wqkv, bqkv) = (rand(&[3072, 1024], bf, 2), rand(&[3072], bf, 3));
    let (w1, b1) = (rand(&[4096, 1024], bf, 4), rand(&[4096], bf, 5));
    let (w2, b2) = (rand(&[1024, 4096], bf, 6), rand(&[1024], bf, 7));
    let fl = |m: usize, k: usize, n: usize| 2.0 * (m * k * n) as f64;
    time("vit qkv linear (3520,1024)->3072", fl(np, 1024, 3072), 24, &x, &|x| {
        x.linear(&wqkv, Some(&bqkv)).unwrap().slice(1, 0, 1024).unwrap()
    });
    time("vit qkv matmul no bias", fl(np, 1024, 3072), 24, &x, &|x| {
        x.linear(&wqkv, None).unwrap().slice(1, 0, 1024).unwrap()
    });
    time("vit fc1+gelu+fc2", fl(np, 1024, 4096) * 2.0, 24, &x, &|x| {
        x.linear(&w1, Some(&b1)).unwrap().gelu_tanh().unwrap().linear(&w2, Some(&b2)).unwrap()
    });
    let q = rand(&[1, 16, np, 64], bf, 8);
    let (k, v) = (rand(&[1, 16, np, 64], bf, 9), rand(&[1, 16, np, 64], bf, 10));
    time("vit sdpa (1,16,3520,64)", 4.0 * (16 * np * np * 64) as f64, 24, &q, &|q| {
        archon_core::tensor::sdpa(q, &k, &v, 0.125, AttnMask::None).unwrap()
    });
    let qh = rand(&[np, 16, 64], bf, 11);
    let cos = rand(&[np, 1, 64], DType::F32, 12);
    let sin = rand(&[np, 1, 64], DType::F32, 13);
    time("vit rope f32 casts + permute", 0.0, 24, &qh, &|t| {
        t.cast(DType::F32)
            .unwrap()
            .rope(&cos, &sin)
            .unwrap()
            .cast(bf)
            .unwrap()
            .permute(&[1, 0, 2])
            .unwrap()
            .reshape(&[16, np, 64])
            .unwrap()
            .permute(&[1, 0, 2])
            .unwrap()
    });
    let (cb, sb) = (cos.cast(bf).unwrap(), sin.cast(bf).unwrap());
    time("vit rope bf16", 0.0, 24, &qh, &|t| t.rope(&cb, &sb).unwrap());
    time("vit layernorm", 0.0, 24, &x, &|x| x.layer_norm(Some(&rand(&[1024], bf, 14)), None, 1e-6).unwrap());

    // Text: 896 tokens, hidden 2560, q 4096 + kv 2 x 1024, FFN 9728, 4-bit g64.
    let m = 896;
    let spec = QuantSpec::affine(4, 64).unwrap();
    let qm = |rows: usize, cols: usize, seed: u32| {
        (
            rand_u32(&[rows, cols / 8], seed),
            rand(&[rows, cols / 64], bf, seed + 1),
            rand(&[rows, cols / 64], bf, seed + 2),
        )
    };
    let h = rand(&[m, 2560], bf, 20);
    let (qw, qs, qb) = qm(6144, 2560, 21);
    let (gw, gs, gb) = qm(19456, 2560, 24);
    let (dw, ds, db) = qm(2560, 9728, 27);
    time("text qkv qmm (896,2560)->6144", fl(m, 2560, 6144), 36, &h, &|x| {
        x.quantized_matmul(&qw, &qs, &qb, spec).unwrap().slice(1, 0, 2560).unwrap()
    });
    time("text gate_up+glu+down qmm", fl(m, 2560, 19456) + fl(m, 9728, 2560), 36, &h, &|x| {
        let gu = x.quantized_matmul(&gw, &gs, &gb, spec).unwrap();
        let (g, u) = (gu.slice(1, 0, 9728).unwrap(), gu.slice(1, 9728, 19456).unwrap());
        g.glu(archon_core::UnaryOp::Silu, &u).unwrap().quantized_matmul(&dw, &ds, &db, spec).unwrap()
    });
    let q = rand(&[1, 32, m, 128], bf, 30);
    let (k, v) = (rand(&[1, 8, m, 128], bf, 31), rand(&[1, 8, m, 128], bf, 32));
    time("text sdpa causal (1,32,896,128) gqa", 2.0 * (32 * m * m * 128) as f64, 36, &q, &|q| {
        archon_core::tensor::sdpa(q, &k, &v, 0.088, AttnMask::Causal).unwrap()
    });
}

/// Decode-time quantized matmuls of one text layer at batch rows M: every
/// call should stream the 4-bit weights once (~65 MB per layer).
#[test]
#[ignore]
fn decode_qmm_probe() {
    let bf = DType::BF16;
    let spec = QuantSpec::affine(4, 64).unwrap();
    let qm = |rows: usize, cols: usize, seed: u32| {
        (
            rand_u32(&[rows, cols / 8], seed),
            rand(&[rows, cols / 64], bf, seed + 1),
            rand(&[rows, cols / 64], bf, seed + 2),
        )
    };
    let (qw, qs, qb) = qm(6144, 2560, 21);
    let (ow, os, ob) = qm(2560, 4096, 41);
    let (gw, gs, gb) = qm(19456, 2560, 24);
    let (dw, ds, db) = qm(2560, 9728, 27);
    let bytes = |rows: usize, cols: usize| (rows * cols / 2 + rows * cols / 64 * 4) as f64;
    let layer = bytes(6144, 2560) + bytes(2560, 4096) + bytes(19456, 2560) + bytes(2560, 9728);
    for m in [1usize, 2, 4, 8, 16] {
        let h = rand(&[m, 2560], bf, 20);
        let f = |x: &T| {
            let qkv = x.quantized_matmul(&qw, &qs, &qb, spec).unwrap();
            let o = qkv.slice(1, 0, 4096).unwrap().quantized_matmul(&ow, &os, &ob, spec).unwrap();
            let gu = o.quantized_matmul(&gw, &gs, &gb, spec).unwrap();
            let (g, u) = (gu.slice(1, 0, 9728).unwrap(), gu.slice(1, 9728, 19456).unwrap());
            g.glu(archon_core::UnaryOp::Silu, &u).unwrap().quantized_matmul(&dw, &ds, &db, spec).unwrap()
        };
        let reps = 36;
        let run = || {
            let mut x = h.clone();
            for _ in 0..reps {
                x = f(&x);
            }
            x.eval().unwrap();
        };
        run();
        let t = std::time::Instant::now();
        for _ in 0..5 {
            run();
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / (5 * reps) as f64;
        println!(
            "decode layer qmm M={m:<3} {ms:7.3} ms/layer  {:6.1} GB/s  x36 = {:6.2} ms",
            layer / (ms * 1e-3) / 1e9,
            ms * 36.0
        );
    }
}
