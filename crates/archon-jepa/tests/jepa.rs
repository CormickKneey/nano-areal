use std::time::Instant;

use archon_core::Tensor;
use archon_jepa::{
    ActionInput, EncodeRequest, JepaApi, JepaConfig, JepaTrainer, JepaTransition, JepaWorldModel, LossWeights,
    ScoreRequest, ScoreWeights, TrainStepRequest, ValueRequest, compute_auroc, evaluate_model,
};
use archon_mlx::Mlx;
use archon_reference::Reference;
use archon_train::AdamWConfig;

fn synthetic_batch(cfg: &JepaConfig, n: usize) -> Vec<JepaTransition> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let changed = i % 2 == 0;
        let phase = (i as f32) * 0.37;
        let vision_t: Vec<f32> = (0..cfg.vision_dim)
            .map(|j| ((phase + (j as f32) * 0.13).sin()) * 0.5 + if changed { 0.35 } else { -0.35 })
            .collect();
        let hud_t: Vec<f32> = (0..cfg.hud_dim)
            .map(|j| ((phase + (j as f32) * 0.21).cos()) * 0.4 + if changed { 0.25 } else { -0.25 })
            .collect();
        let delta = if changed { 0.45 } else { 0.01 };
        let vision_next: Vec<f32> =
            vision_t.iter().enumerate().map(|(j, &x)| x + delta * ((j % 3) as f32 - 1.0)).collect();
        let hud_next: Vec<f32> = hud_t.iter().map(|&x| x + delta * 0.2).collect();
        let action = ActionInput {
            op: if changed { "BUY".into() } else { "WAIT".into() },
            slot_index: (i % 5) as i32,
            target_slot_index: -1,
            x1: if changed { 0.35 } else { 0.85 },
            y1: if changed { 0.36 } else { 0.46 },
            x2: 0.50,
            y2: 0.90,
            is_drag: changed,
            label: if changed { "BUY(0)".into() } else { "WAIT".into() },
        };
        let neg = ActionInput {
            op: if changed { "WAIT".into() } else { "BUY".into() },
            slot_index: 0,
            target_slot_index: -1,
            x1: 0.85,
            y1: 0.46,
            x2: 0.85,
            y2: 0.46,
            is_drag: false,
            label: "NEG".into(),
        };
        out.push(JepaTransition {
            match_id: format!("m-{}", i % 4),
            vision_t,
            hud_t,
            action,
            vision_next,
            hud_next,
            state_changed: changed,
            placement_norm: Some(if changed { 0.8 } else { 0.2 }),
            combat_win: Some(if changed { 1.0 } else { 0.0 }),
            hp_delta: Some(if changed { 0.2 } else { -0.3 }),
            negative_action: Some(neg),
            goal_embed: None,
            sample_weight: None,
            advantage: None,
        });
    }
    out
}

fn sixteen_candidates() -> Vec<ActionInput> {
    (0..16)
        .map(|k| ActionInput {
            op: if k < 6 {
                "BUY".into()
            } else if k < 11 {
                "PLAY".into()
            } else if k == 11 {
                "UPGRADE".into()
            } else if k == 12 {
                "REFRESH".into()
            } else if k == 13 {
                "SELL".into()
            } else if k == 14 {
                "HERO_POWER".into()
            } else {
                "END_TURN".into()
            },
            slot_index: k % 6,
            target_slot_index: 0,
            x1: 0.25 + 0.04 * (k as f32),
            y1: 0.36,
            x2: 0.50,
            y2: 0.55,
            is_drag: k < 11 || k == 13,
            label: format!("cand-{k}"),
        })
        .collect()
}

#[test]
fn system1_default_param_budget() {
    let cfg = JepaConfig::system1_default();
    let model = JepaWorldModel::<Mlx>::new(cfg, 42).expect("init system1 model");
    let trainable = model.trainable_param_count();
    let total = model.total_param_count();
    assert!((20_000_000..=40_000_000).contains(&trainable), "trainable={trainable}");
    assert!((35_000_000..=55_000_000).contains(&total), "total={total}");
}

#[test]
fn cpu_and_mlx_forward_and_step_parity() {
    let cfg = JepaConfig::tiny();
    let batch = synthetic_batch(&cfg, 8);
    let optim = AdamWConfig { lr: 3e-3, weight_decay: 0.0, max_grad_norm: Some(5.0), ..AdamWConfig::default() };

    let mut t_ref = JepaTrainer::<Reference>::from_config(cfg.clone(), 7, optim.clone(), LossWeights::default())
        .expect("ref trainer");
    let mut t_mlx =
        JepaTrainer::<Mlx>::from_config(cfg.clone(), 7, optim, LossWeights::default()).expect("mlx trainer");

    let m_ref = t_ref.train_step(&batch).expect("ref step");
    let m_mlx = t_mlx.train_step(&batch).expect("mlx step");

    assert!(m_ref.total_loss.is_finite() && m_mlx.total_loss.is_finite());
    assert!((m_ref.total_loss - m_mlx.total_loss).abs() < 1e-3, "ref={} mlx={}", m_ref.total_loss, m_mlx.total_loss);
    assert!((m_ref.jepa_mse - m_mlx.jepa_mse).abs() < 1e-3);
    assert!((m_ref.causal_bce - m_mlx.causal_bce).abs() < 1e-3);
    assert!((m_ref.grad_norm - m_mlx.grad_norm).abs() < 2e-2, "ref={} mlx={}", m_ref.grad_norm, m_mlx.grad_norm);
}

#[test]
fn ema_update_anti_collapse_and_loss_descent() {
    let cfg = JepaConfig::tiny();
    let batch = synthetic_batch(&cfg, 16);
    let optim = AdamWConfig { lr: 5e-3, weight_decay: 1e-4, max_grad_norm: Some(2.0), ..AdamWConfig::default() };
    let mut trainer =
        JepaTrainer::<Reference>::from_config(cfg.clone(), 13, optim, LossWeights::default()).expect("trainer");

    let w_before = trainer.model.ema_encoder.vision_proj.weight.to_vec_f32().expect("ema before");
    let first = trainer.train_step(&batch).expect("step 1");
    let w_after1 = trainer.model.ema_encoder.vision_proj.weight.to_vec_f32().expect("ema after1");
    let online_after1 = trainer.model.online.encoder.vision_proj.weight.to_vec_f32().expect("online after1");

    let mut max_ema_err = 0.0f32;
    let mut max_ema_move = 0.0f32;
    let tau = cfg.ema_tau as f32;
    for ((&b, &a), &o) in w_before.iter().zip(&w_after1).zip(&online_after1) {
        let expected = tau * b + (1.0 - tau) * o;
        max_ema_err = max_ema_err.max((a - expected).abs());
        max_ema_move = max_ema_move.max((a - b).abs());
    }
    assert!(max_ema_err < 1e-5, "ema mismatch {max_ema_err}");
    assert!(max_ema_move > 0.0, "ema did not move");

    let mut last = first;
    for _ in 0..24 {
        last = trainer.train_step(&batch).expect("step");
        assert!(last.total_loss.is_finite());
        assert!(last.grad_norm.is_finite());
    }
    assert!(last.total_loss < first.total_loss * 0.7, "first={} last={}", first.total_loss, last.total_loss);
    assert!(last.latent_std_mean > 0.25, "latent collapsed: std_mean={}", last.latent_std_mean);
    assert!(last.latent_std_min > 0.05, "latent dim collapsed: std_min={}", last.latent_std_min);

    let eval = evaluate_model(&trainer.model, &batch).expect("eval");
    assert!(eval.causal_auroc >= 0.90, "auroc={}", eval.causal_auroc);
    assert!(eval.combat_auroc >= 0.90, "combat_auroc={}", eval.combat_auroc);
}

#[test]
fn checkpoint_safetensors_roundtrip_bit_exact() {
    let cfg = JepaConfig::tiny();
    let batch = synthetic_batch(&cfg, 8);
    let optim = AdamWConfig { lr: 2e-3, ..AdamWConfig::default() };
    let mut trainer = JepaTrainer::<Mlx>::from_config(cfg.clone(), 99, optim, LossWeights::default()).expect("trainer");
    let _ = trainer.train_step(&batch).expect("step");

    let tmp = std::env::temp_dir().join(format!("archon_jepa_ckpt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    trainer.model.save_checkpoint(&tmp).expect("save");
    let reloaded = JepaWorldModel::<Mlx>::load_checkpoint(&tmp).expect("load");
    let _ = std::fs::remove_dir_all(&tmp);

    let vt = Tensor::<Mlx>::from_f32(&batch[0].vision_t, &[1, cfg.vision_dim]).expect("vt");
    let ht = Tensor::<Mlx>::from_f32(&batch[0].hud_t, &[1, cfg.hud_dim]).expect("ht");
    let z1 = trainer.model.encode(&vt, &ht).expect("z1").to_vec_f32().expect("v1");
    let z2 = reloaded.encode(&vt, &ht).expect("z2").to_vec_f32().expect("v2");
    let e1 = trainer.model.encode_target(&vt, &ht).expect("e1").to_vec_f32().expect("ev1");
    let e2 = reloaded.encode_target(&vt, &ht).expect("e2").to_vec_f32().expect("ev2");
    assert_eq!(z1, z2);
    assert_eq!(e1, e2);
}

#[test]
fn mlx_system1_16_candidate_scoring_latency() {
    let cfg = JepaConfig::system1_default();
    let model = JepaWorldModel::<Mlx>::new(cfg.clone(), 123).expect("init");
    let z = Tensor::<Mlx>::zeros(&[1, cfg.latent_dim], archon_core::DType::F32).expect("z");
    z.eval().expect("eval z");
    let cands = sixteen_candidates();
    let weights = ScoreWeights::default();

    let _ = model.score_candidates(&z, &cands, None, &weights).expect("warmup");
    let t0 = Instant::now();
    let iters = 10usize;
    let mut ranked = Vec::new();
    for _ in 0..iters {
        ranked = model.score_candidates(&z, &cands, None, &weights).expect("score");
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    assert_eq!(ranked.len(), 16);
    for w in ranked.windows(2) {
        assert!(w[0].total_score >= w[1].total_score);
    }
    assert!(avg_ms < 30.0, "16-candidate MLX scoring took {avg_ms:.2}ms (budget <30ms)");
}

#[test]
fn auroc_contract() {
    let perfect = compute_auroc(&[false, false, true, true], &[0.1, 0.2, 0.8, 0.9]);
    assert!((perfect - 1.0).abs() < 1e-12);
    let inverse = compute_auroc(&[false, false, true, true], &[0.9, 0.8, 0.2, 0.1]);
    assert!(inverse.abs() < 1e-12);
}

#[tokio::test]
async fn jepa_api_encode_score_train_status() {
    let cfg = JepaConfig::tiny();
    let model = JepaWorldModel::<Reference>::new(cfg.clone(), 55).expect("model");
    let api =
        JepaApi::new(model, AdamWConfig { lr: 1e-3, ..AdamWConfig::default() }, LossWeights::default()).expect("api");
    let batch = synthetic_batch(&cfg, 4);

    let st0 = api.status();
    assert_eq!(st0.steps, 0);
    assert!(!st0.shared_vit_attached);

    let enc = api
        .encode(EncodeRequest {
            vision_features: Some(batch[0].vision_t.clone()),
            image_base64: None,
            hud_features: batch[0].hud_t.clone(),
            return_vision_features: true,
        })
        .await
        .expect("encode");
    assert_eq!(enc.latent.len(), cfg.latent_dim);
    assert_eq!(enc.vision_features.as_ref().map(Vec::len), Some(cfg.vision_dim));

    let scored = api
        .score(ScoreRequest {
            latent: Some(enc.latent.clone()),
            candidates: sixteen_candidates(),
            ..ScoreRequest::default()
        })
        .await
        .expect("score");
    assert_eq!(scored.ranked.len(), 16);
    let prob_sum: f32 = scored.ranked.iter().map(|c| c.fast_policy_prob).sum();
    assert!((prob_sum - 1.0).abs() < 1e-4, "prob_sum={prob_sum}");
    for c in &scored.ranked {
        assert!((c.causal_prob - c.state_changed_prob).abs() < 1e-6);
        assert!((1.0..=8.0).contains(&c.predicted_placement));
        assert!((0.0..=1.0).contains(&c.combat_win_prob));
        assert!((c.fast_policy_entropy - scored.fast_policy_entropy).abs() < 1e-6);
    }

    let val_from_lat = api
        .value(ValueRequest { latent: Some(enc.latent.clone()), ..ValueRequest::default() })
        .await
        .expect("value latent");
    let val_from_vis = api
        .value(ValueRequest {
            vision_features: Some(batch[0].vision_t.clone()),
            hud_features: batch[0].hud_t.clone(),
            ..ValueRequest::default()
        })
        .await
        .expect("value vision");
    assert!((val_from_lat.scalar_value - val_from_vis.scalar_value).abs() < 1e-5);
    assert!((-1.0..=1.0).contains(&val_from_lat.scalar_value));
    assert!((1.0..=8.0).contains(&val_from_lat.expected_placement));
    assert!((0.0..=1.0).contains(&val_from_lat.combat_win_prob));

    let step = api.train_step(TrainStepRequest { transitions: batch }).expect("train_step");
    assert_eq!(step.step, 1);
    assert!(step.total_loss.is_finite());
    assert_eq!(api.status().steps, 1);
}

#[tokio::test]
async fn goal_conditioned_fast_policy_training_and_escalation() {
    let cfg = JepaConfig::tiny();
    let model = JepaWorldModel::<Reference>::new(cfg.clone(), 73).expect("model");
    let api = JepaApi::new(
        model,
        AdamWConfig { lr: 6e-3, max_grad_norm: Some(3.0), ..AdamWConfig::default() },
        LossWeights::default(),
    )
    .expect("api");

    let mut goal_upgrade = vec![0.0f32; 128];
    goal_upgrade[0] = 1.0;
    goal_upgrade[1] = 0.5;
    let mut goal_buy = vec![0.0f32; 128];
    goal_buy[2] = 1.0;
    goal_buy[3] = -0.5;

    let mut batch = Vec::new();
    for i in 0..16 {
        let is_upg = i % 2 == 0;
        let phase = (i as f32) * 0.25;
        let vision_t: Vec<f32> = (0..cfg.vision_dim)
            .map(|j| ((phase + j as f32 * 0.17).sin()) * 0.5 + if is_upg { 0.3 } else { -0.3 })
            .collect();
        let hud_t: Vec<f32> = (0..cfg.hud_dim).map(|j| ((phase + j as f32 * 0.11).cos()) * 0.4).collect();
        let vision_next: Vec<f32> =
            vision_t.iter().enumerate().map(|(j, &x)| x + 0.35 * ((j % 3) as f32 - 1.0)).collect();
        let hud_next: Vec<f32> = hud_t.iter().map(|&x| x + 0.1).collect();
        let action = if is_upg {
            ActionInput {
                op: "UPGRADE".into(),
                slot_index: -1,
                target_slot_index: -1,
                x1: 0.398,
                y1: 0.18,
                x2: 0.398,
                y2: 0.18,
                is_drag: false,
                label: "UPGRADE".into(),
            }
        } else {
            ActionInput {
                op: "BUY".into(),
                slot_index: 0,
                target_slot_index: -1,
                x1: 0.35,
                y1: 0.36,
                x2: 0.5,
                y2: 0.9,
                is_drag: true,
                label: "BUY(0)".into(),
            }
        };
        let neg = if is_upg {
            ActionInput {
                op: "BUY".into(),
                slot_index: 0,
                target_slot_index: -1,
                x1: 0.35,
                y1: 0.36,
                x2: 0.5,
                y2: 0.9,
                is_drag: true,
                label: "BUY(0)".into(),
            }
        } else {
            ActionInput {
                op: "UPGRADE".into(),
                slot_index: -1,
                target_slot_index: -1,
                x1: 0.398,
                y1: 0.18,
                x2: 0.398,
                y2: 0.18,
                is_drag: false,
                label: "UPGRADE".into(),
            }
        };
        batch.push(JepaTransition {
            match_id: format!("g-{}", i % 4),
            vision_t,
            hud_t,
            action,
            vision_next,
            hud_next,
            state_changed: true,
            placement_norm: Some(0.85),
            combat_win: Some(1.0),
            hp_delta: Some(0.25),
            negative_action: Some(neg),
            goal_embed: Some(if is_upg { goal_upgrade.clone() } else { goal_buy.clone() }),
            sample_weight: Some(if is_upg { 2.0 } else { 1.5 }),
            advantage: Some(0.6),
        });
    }

    let first = api.train_step(TrainStepRequest { transitions: batch.clone() }).expect("step 1");
    let mut last = first;
    for _ in 0..24 {
        last = api.train_step(TrainStepRequest { transitions: batch.clone() }).expect("train step");
    }
    assert!(last.policy_loss < first.policy_loss * 0.5, "first={} last={}", first.policy_loss, last.policy_loss);
    assert!(last.latent_std_mean > 0.25, "collapsed std_mean={}", last.latent_std_mean);
    assert!(last.latent_std_min > 0.05, "collapsed std_min={}", last.latent_std_min);

    let cands = vec![batch[0].action.clone(), batch[1].action.clone()];
    let score_upg = api
        .score(ScoreRequest {
            vision_features: Some(batch[0].vision_t.clone()),
            hud_features: batch[0].hud_t.clone(),
            candidates: cands.clone(),
            goal_embed: Some(goal_upgrade.clone()),
            causal_weight: Some(0.2),
            value_weight: Some(0.2),
            policy_weight: Some(1.5),
            entropy_threshold: Some(0.6),
            causal_prob_floor: Some(0.3),
            ..ScoreRequest::default()
        })
        .await
        .expect("score upgrade");
    assert_eq!(score_upg.ranked[0].op, "UPGRADE");
    assert!(score_upg.ranked[0].fast_policy_prob > 0.7, "prob={}", score_upg.ranked[0].fast_policy_prob);
    assert!(!score_upg.should_escalate_system2, "reason={:?}", score_upg.escalation_reason);

    let score_buy = api
        .score(ScoreRequest {
            vision_features: Some(batch[1].vision_t.clone()),
            hud_features: batch[1].hud_t.clone(),
            candidates: cands.clone(),
            goal_embed: Some(goal_buy.clone()),
            causal_weight: Some(0.2),
            value_weight: Some(0.2),
            policy_weight: Some(1.5),
            entropy_threshold: Some(0.6),
            causal_prob_floor: Some(0.3),
            ..ScoreRequest::default()
        })
        .await
        .expect("score buy");
    assert_eq!(score_buy.ranked[0].op, "BUY");
    assert!(score_buy.ranked[0].fast_policy_prob > 0.7, "prob={}", score_buy.ranked[0].fast_policy_prob);

    let escalate_ent = api
        .score(ScoreRequest {
            vision_features: Some(batch[0].vision_t.clone()),
            hud_features: batch[0].hud_t.clone(),
            candidates: cands.clone(),
            goal_embed: Some(goal_upgrade.clone()),
            entropy_threshold: Some(0.0001),
            causal_prob_floor: Some(0.0),
            ..ScoreRequest::default()
        })
        .await
        .expect("escalate entropy");
    assert!(escalate_ent.should_escalate_system2);
    assert_eq!(escalate_ent.escalation_reason.as_deref(), Some("high_policy_entropy"));

    let escalate_causal = api
        .score(ScoreRequest {
            vision_features: Some(batch[0].vision_t.clone()),
            hud_features: batch[0].hud_t.clone(),
            candidates: cands,
            goal_embed: Some(goal_upgrade),
            entropy_threshold: Some(10.0),
            causal_prob_floor: Some(0.999999),
            ..ScoreRequest::default()
        })
        .await
        .expect("escalate causal");
    assert!(escalate_causal.should_escalate_system2);
    assert_eq!(escalate_causal.escalation_reason.as_deref(), Some("low_causal_prob"));
}

#[test]
fn jepa_api_checkpoint_persistence_and_step_resume() {
    let cfg = JepaConfig::tiny();
    let dir = std::env::temp_dir().join(format!("archon-jepa-persist-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = JepaWorldModel::<Reference>::new(cfg.clone(), 17).expect("init");
    let api =
        JepaApi::new(model, AdamWConfig { lr: 5e-5, ..AdamWConfig::default() }, LossWeights::default()).expect("api");
    api.configure_persistence(dir.clone(), 1);
    let batch = synthetic_batch(&cfg, 6);
    let m1 = api.train_step(TrainStepRequest { transitions: batch.clone() }).expect("step 1");
    let m2 = api.train_step(TrainStepRequest { transitions: batch.clone() }).expect("step 2");
    assert_eq!(m1.step, 1);
    assert_eq!(m2.step, 2);
    assert!(dir.join("jepa_weights.safetensors").is_file());
    assert!(dir.join("jepa_meta.json").is_file());

    let meta = JepaApi::<Reference>::read_checkpoint_meta(&dir).expect("meta");
    assert_eq!(meta.steps, 2);
    assert_eq!(meta.last_step.map(|s| s.step), Some(2));

    let reloaded = JepaWorldModel::<Reference>::load_checkpoint(&dir).expect("reload");
    let api2 = JepaApi::new(reloaded, AdamWConfig { lr: 5e-5, ..AdamWConfig::default() }, LossWeights::default())
        .expect("api2");
    api2.seed_progress(meta.steps, meta.last_step);
    assert_eq!(api2.status().steps, 2);
    let m3 = api2.train_step(TrainStepRequest { transitions: batch }).expect("step 3");
    assert_eq!(m3.step, 3);
    assert_eq!(api2.status().steps, 3);
    let _ = std::fs::remove_dir_all(&dir);
}
