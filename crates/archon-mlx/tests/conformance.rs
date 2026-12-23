//! The MLX backend against `archon-reference` (operator suite), its paged KV
//! store against the dense one (kv suite), and against the HF golden fixtures
//! (model suite). Fixture-level suites run on `tiny-qwen3-vl` and
//! `tiny-qwen2.5-omni`.

use archon_conformance::backend::{self, Case, Input, Mask, Op, tol_for};
use archon_conformance::{Rng, engine, fixture_dir, kv, model};
use archon_core::DType;
use archon_mlx::Mlx;

#[test]
fn mlx_backend_suite() {
    let report = backend::check_all::<Mlx>();
    println!("{}", report.details());
    report.assert_ok();
}

/// Paged == dense within tolerance; batch invariance holds exactly (the
/// decode kernel's reduction order depends only on the sequence).
#[test]
fn mlx_kv_suite() {
    let report = kv::check_all::<Mlx>();
    println!("{}", report.details());
    report.assert_ok();
}

/// Both `Segments` strategies: one attention call per segment, and the
/// materialized block-diagonal mask used for many short segments.
#[test]
fn mlx_sdpa_segment_strategies() {
    let mut rng = Rng::new(7);
    let mut cases = Vec::new();
    for (n_seg, seg_len) in [(3, 5), (40, 2)] {
        let l = n_seg * seg_len;
        let cu: Vec<usize> = (0..=n_seg).map(|i| i * seg_len).collect();
        for dt in [DType::F32, DType::BF16] {
            let q = Input::random(&mut rng, &[1, 4, l, 16], dt, -1.0, 1.0);
            let k = Input::random(&mut rng, &[1, 2, l, 16], dt, -1.0, 1.0);
            let v = Input::random(&mut rng, &[1, 2, l, 16], dt, -1.0, 1.0);
            cases.push(Case {
                name: format!("sdpa segments {n_seg}x{seg_len} {dt}"),
                op: Op::Sdpa { scale: 0.25, mask: Mask::Segments(cu.clone()) },
                inputs: vec![q, k, v],
                tol: tol_for(dt),
            });
        }
    }
    let report = backend::check_cases::<Mlx>("mlx segments", &cases);
    println!("{}", report.details());
    report.assert_ok();
}

/// The fused SDPA backward at training shapes: the text towers' head dim
/// 128 with GQA, past one 256-row block of the composition, and past one
/// 1024-row tile of MLX's blocked VJP.
#[test]
fn mlx_sdpa_backward_training_shapes() {
    let mut rng = Rng::new(11);
    let mut cases = Vec::new();
    for (hkv, rep, l, s, d) in [(2, 4, 300, 300, 128), (1, 2, 1100, 1100, 64), (1, 2, 700, 1030, 64)] {
        for dt in [DType::F32, DType::BF16] {
            let x = |r: &mut Rng, h: usize, n: usize| Input::random(r, &[1, h, n, d], dt, -2.0, 2.0);
            let inputs =
                vec![x(&mut rng, hkv * rep, l), x(&mut rng, hkv, s), x(&mut rng, hkv, s), x(&mut rng, hkv * rep, l)];
            cases.push(Case {
                name: format!("sdpa_backward {dt} hq{} hkv{hkv} L{l} S{s} D{d} causal", hkv * rep),
                op: Op::SdpaBackward { scale: (d as f32).powf(-0.5), mask: Mask::Causal },
                inputs,
                tol: backend::tol_sdpa_backward(dt),
            });
        }
    }
    let report = backend::check_cases::<Mlx>("mlx sdpa backward", &cases);
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn mlx_matches_hf_tiny_qwen3_vl() {
    let report = model::check_fixture::<Mlx>(fixture_dir("tiny-qwen3-vl")).expect("fixture run");
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn mlx_matches_hf_tiny_qwen2_5_omni() {
    let report = model::check_fixture::<Mlx>(fixture_dir("tiny-qwen2.5-omni")).expect("fixture run");
    println!("{}", report.details());
    report.assert_ok();
}

/// MLX picks kernels by batch shape, so the engine matches the solo oracle
/// within the fixture's logits tolerance (near-ties may flip) rather than
/// bit for bit.
#[test]
fn mlx_engine_suite() {
    let report =
        engine::check_fixture::<Mlx>(fixture_dir("tiny-qwen3-vl"), &engine::Settings::new(false)).expect("engine run");
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn mlx_engine_suite_qwen2_5_omni() {
    let report = engine::check_fixture::<Mlx>(fixture_dir("tiny-qwen2.5-omni"), &engine::Settings::new(false))
        .expect("engine run");
    println!("{}", report.details());
    report.assert_ok();
}

/// `Grad<Mlx>`: the training backend's forward is MLX's.
#[test]
fn grad_mlx_backend_suite() {
    let report = backend::check_all::<archon_train::Grad<Mlx>>();
    println!("{}", report.details());
    report.assert_ok();
}

/// MLX backward rules against finite differences on the reference.
#[test]
fn grad_mlx_backward_rules() {
    let report = archon_conformance::grad::check_ops::<Mlx>();
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn grad_mlx_lora_gradients() {
    let report = archon_conformance::grad::check_model::<Mlx>(fixture_dir("tiny-qwen3-vl")).expect("grad run");
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn grad_mlx_lora_gradients_qwen2_5_omni() {
    let report = archon_conformance::grad::check_model::<Mlx>(fixture_dir("tiny-qwen2.5-omni")).expect("grad run");
    println!("{}", report.details());
    report.assert_ok();
}

/// Trainer logprobs match the engine's within tolerance (MLX picks kernels by
/// shape, so not bit for bit).
#[test]
fn mlx_train_suite() {
    let settings = archon_conformance::train::Settings::new(false);
    let report =
        archon_conformance::train::check_fixture::<Mlx>(fixture_dir("tiny-qwen3-vl"), &settings).expect("train run");
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn mlx_train_suite_qwen2_5_omni() {
    let settings = archon_conformance::train::Settings::new(false);
    let report = archon_conformance::train::check_fixture::<Mlx>(fixture_dir("tiny-qwen2.5-omni"), &settings)
        .expect("train run");
    println!("{}", report.details());
    report.assert_ok();
}

/// The RL runtime on MLX: on-policy within tolerance, bounded staleness,
/// learning (not bit-reproducible: MLX picks kernels by shape).
#[test]
fn mlx_rl_suite() {
    let settings = archon_conformance::rl::Settings::new(false);
    let report = archon_conformance::rl::check_fixture::<Mlx>(fixture_dir("tiny-qwen3-vl"), &settings).expect("rl run");
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn mlx_rl_suite_qwen2_5_omni() {
    let settings = archon_conformance::rl::Settings::new(false);
    let report =
        archon_conformance::rl::check_fixture::<Mlx>(fixture_dir("tiny-qwen2.5-omni"), &settings).expect("rl run");
    println!("{}", report.details());
    report.assert_ok();
}
