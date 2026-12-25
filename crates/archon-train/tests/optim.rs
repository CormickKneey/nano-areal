use archon_core::{DType, Error, Tensor};
use archon_reference::Reference;
use archon_train::{AdamW, AdamWConfig};

type T = Tensor<Reference>;

fn t(values: &[f32]) -> T {
    T::from_f32(values, &[values.len()]).unwrap()
}

fn values(t: &T) -> Vec<f32> {
    t.to_vec_f32().unwrap()
}

#[test]
fn adamw_matches_the_pytorch_update_sequence() {
    let cfg = AdamWConfig { lr: 0.1, max_grad_norm: None, ..Default::default() };
    let mut opt = AdamW::<Reference>::new(cfg.clone(), 1);
    let mut p = vec![t(&[1.0])];
    let (mut x, mut m, mut v) = (1.0f64, 0.0f64, 0.0f64);
    for (t_idx, g) in [0.5f64, -0.25, 1.0].into_iter().enumerate() {
        let stats = opt.step(&mut p, &[Some(t(&[g as f32]))]).unwrap();
        let step = t_idx as i32 + 1;
        assert_eq!((stats.step, stats.clip_scale), (step as u64, 1.0));
        x *= 1.0 - cfg.lr * cfg.weight_decay;
        m = 0.9 * m + 0.1 * g;
        v = 0.999 * v + 0.001 * g * g;
        let denom = v.sqrt() / (1.0 - 0.999f64.powi(step)).sqrt() + cfg.eps;
        x -= cfg.lr / (1.0 - 0.9f64.powi(step)) * m / denom;
        let got = f64::from(values(&p[0])[0]);
        assert!((got - x).abs() < 1e-6, "step {step}: {got} vs {x}");
    }
    assert_eq!(opt.steps(), 3);
}

#[test]
fn clipping_scales_by_the_global_norm_and_missing_grads_leave_params_untouched() {
    let cfg = AdamWConfig { lr: 0.1, weight_decay: 0.0, max_grad_norm: Some(1.0), ..Default::default() };
    let mut opt = AdamW::<Reference>::new(cfg, 2);
    let mut p = vec![t(&[0.0, 0.0]), t(&[7.0])];
    let s = opt.step(&mut p, &[Some(t(&[3.0, 4.0])), None]).unwrap();
    assert!((s.grad_norm - 5.0).abs() < 1e-6);
    assert!((s.clip_scale - 1.0 / (5.0 + 1e-6)).abs() < 1e-9);
    let x = values(&p[0]);
    assert!(x.iter().all(|&v| (v + 0.1).abs() < 1e-4), "{x:?}");
    assert_eq!(values(&p[1]), vec![7.0]);
}

#[test]
fn clip_scale_is_the_max_norm_over_the_grad_norm_capped_at_one() {
    for max_grad_norm in [Some(10.0), None] {
        let cfg = AdamWConfig { lr: 0.1, max_grad_norm, ..Default::default() };
        let mut opt = AdamW::<Reference>::new(cfg, 1);
        let s = opt.step(&mut [t(&[1.0, 1.0])], &[Some(t(&[30.0, 40.0]))]).unwrap();
        let want = if max_grad_norm.is_some() { 10.0 / (50.0 + 1e-6) } else { 1.0 };
        assert!((s.clip_scale - want).abs() < 1e-12, "{max_grad_norm:?}: {s:?}");
        let s = opt.step(&mut [t(&[1.0, 1.0])], &[Some(t(&[0.3, 0.4]))]).unwrap();
        assert_eq!(s.clip_scale, 1.0, "{max_grad_norm:?}");
    }
}

#[test]
fn grad_norm_is_the_l2_norm_over_present_grads_in_f32() {
    let half = t(&[3.0]).cast(DType::BF16).unwrap();
    let cases: [(Vec<Option<T>>, f64); 5] = [
        (vec![], 0.0),
        (vec![None, None], 0.0),
        (vec![Some(t(&[3.0, 4.0]))], 5.0),
        (vec![Some(t(&[1.0, 2.0])), None, Some(t(&[2.0]))], 3.0),
        (vec![Some(half), Some(T::from_f32(&[4.0], &[1, 1]).unwrap())], 5.0),
    ];
    for (grads, want) in cases {
        let got = AdamW::<Reference>::grad_norm(&grads).unwrap();
        assert!((got - want).abs() < 1e-9, "{want}: {got}");
    }
}

#[test]
fn a_zero_gradient_applies_only_the_decoupled_weight_decay() {
    let cfg = AdamWConfig { lr: 0.5, weight_decay: 0.2, ..Default::default() };
    let mut opt = AdamW::<Reference>::new(cfg, 1);
    let mut p = vec![t(&[2.0, -4.0])];
    opt.step(&mut p, &[Some(t(&[0.0, 0.0]))]).unwrap();
    assert_eq!(values(&p[0]), [2.0 * 0.9, -4.0 * 0.9]);
    let mut opt = AdamW::<Reference>::new(AdamWConfig { weight_decay: 0.0, ..Default::default() }, 1);
    let mut p = vec![t(&[2.0, -4.0])];
    opt.step(&mut p, &[Some(t(&[0.0, 0.0]))]).unwrap();
    assert_eq!(values(&p[0]), [2.0, -4.0]);
}

#[test]
fn low_precision_gradients_update_like_their_f32_values() {
    let cfg = AdamWConfig { lr: 0.1, ..Default::default() };
    let grads = [0.5f32, -1.25, 3.0];
    let run = |dt| {
        let mut opt = AdamW::<Reference>::new(cfg.clone(), 1);
        let mut p = vec![t(&[1.0, 2.0, 3.0])];
        for _ in 0..2 {
            opt.step(&mut p, &[Some(t(&grads).cast(dt).unwrap())]).unwrap();
        }
        values(&p[0])
    };
    let want = run(DType::F32);
    assert_eq!(run(DType::BF16), want);
    assert_eq!(run(DType::F16), want);
}

#[test]
fn the_learning_rate_can_change_between_steps() {
    let cfg = AdamWConfig { lr: 0.1, weight_decay: 0.0, max_grad_norm: None, ..Default::default() };
    let mut opt = AdamW::<Reference>::new(cfg, 1);
    let mut p = vec![t(&[0.0])];
    opt.step(&mut p, &[Some(t(&[1.0]))]).unwrap();
    let after_one = values(&p[0])[0];
    assert!((after_one + 0.1).abs() < 1e-6, "{after_one}");
    opt.set_lr(0.0);
    assert_eq!(opt.config().lr, 0.0);
    opt.step(&mut p, &[Some(t(&[1.0]))]).unwrap();
    assert_eq!(values(&p[0])[0], after_one);
    assert_eq!(opt.steps(), 2);
}

#[test]
fn non_finite_gradients_are_invalid_and_change_nothing() {
    let mut opt = AdamW::<Reference>::new(AdamWConfig::default(), 2);
    let mut p = vec![t(&[1.0, 2.0]), t(&[3.0])];
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let r = opt.step(&mut p, &[Some(t(&[bad, 0.0])), None]);
        assert!(matches!(r, Err(Error::Invalid(_))), "{bad}: {r:?}");
    }
    assert_eq!((opt.steps(), values(&p[0]), values(&p[1])), (0, vec![1.0, 2.0], vec![3.0]));
}

#[test]
fn param_and_grad_lists_must_match_the_optimizer_and_each_other() {
    let mut opt = AdamW::<Reference>::new(AdamWConfig::default(), 2);
    let invalid = |r: archon_core::Result<archon_train::OptimStats>| matches!(r, Err(Error::Invalid(_)));
    assert!(invalid(opt.step(&mut [t(&[1.0])], &[Some(t(&[1.0]))])));
    assert!(invalid(opt.step(&mut [t(&[1.0]), t(&[1.0])], &[Some(t(&[1.0]))])));
    assert!(invalid(opt.step(&mut [t(&[1.0]), t(&[1.0])], &[Some(t(&[1.0, 2.0])), None])));
    let half = t(&[1.0]).cast(DType::BF16).unwrap();
    assert!(invalid(opt.step(&mut [half, t(&[1.0])], &[Some(t(&[1.0])), None])));
    let mut empty = AdamW::<Reference>::new(AdamWConfig::default(), 0);
    let s = empty.step(&mut [], &[]).unwrap();
    assert_eq!((s.grad_norm, s.clip_scale, s.step), (0.0, 1.0, 1));
}

#[test]
fn optimizer_state_save_and_load_continues_identical_trajectory() {
    let cfg = AdamWConfig { lr: 0.05, weight_decay: 0.01, max_grad_norm: Some(1.0), ..Default::default() };
    let mut continuous = AdamW::<Reference>::new(cfg.clone(), 2);
    let mut p_cont = vec![t(&[1.0, -2.0]), t(&[0.5, 1.5, -0.5])];
    let mut p_res = p_cont.clone();
    let grads = [
        vec![Some(t(&[0.4, -0.8])), Some(t(&[0.2, 0.1, -0.3]))],
        vec![Some(t(&[-0.2, 0.5])), Some(t(&[0.7, -0.4, 0.2]))],
        vec![Some(t(&[0.9, 0.3])), Some(t(&[-0.1, 0.6, -0.5]))],
    ];
    for g in &grads[..2] {
        continuous.step(&mut p_cont, g).unwrap();
    }
    let dir = std::env::temp_dir().join(format!("archon-optim-state-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("optimizer_state.safetensors");
    continuous.save_state(&path).unwrap();

    let mut resumed = AdamW::<Reference>::new(cfg, 2);
    for g in &grads[..2] {
        resumed.step(&mut p_res, g).unwrap();
    }
    let mut fresh = AdamW::<Reference>::new(resumed.config().clone(), 2);
    fresh.load_state(&path, continuous.steps()).unwrap();
    assert_eq!(fresh.steps(), 2);
    let s_cont = continuous.step(&mut p_cont, &grads[2]).unwrap();
    let s_res = fresh.step(&mut p_res, &grads[2]).unwrap();
    assert_eq!(s_cont.step, s_res.step);
    assert_eq!(values(&p_cont[0]), values(&p_res[0]));
    assert_eq!(values(&p_cont[1]), values(&p_res[1]));
    let _ = std::fs::remove_dir_all(&dir);
}
