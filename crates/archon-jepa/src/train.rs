use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use archon_core::{Backend, DType, Error, Result, Tensor};
use archon_train::{AdamW, AdamWConfig, Grad, Tape, lift};

use crate::config::{
    ActionInput, EvalMetrics, JEPA_ACTION_CONT_DIM, JEPA_ACTION_OPS, JepaConfig, JepaStepMetrics, JepaTransition,
    LossWeights, ScoreWeights,
};
use crate::model::{JepaWorldModel, sigmoid_f32};

fn smooth_relu<B: Backend>(x: &Tensor<B>) -> Result<Tensor<B>> {
    let eps = 1e-4;
    x.add(&x.square()?.add_scalar(eps)?.sqrt()?)?.mul_scalar(0.5)
}

fn stable_bce<B: Backend>(logits: &Tensor<B>, targets: &Tensor<B>) -> Result<Tensor<B>> {
    let p = logits.sigmoid()?.mul_scalar(1.0 - 2e-6)?.add_scalar(1e-6)?;
    let one_minus_p = Tensor::<B>::scalar(1.0, DType::F32)?.sub(&p)?;
    let one_minus_y = Tensor::<B>::scalar(1.0, DType::F32)?.sub(targets)?;
    let term1 = targets.mul(&p.log()?)?;
    let term2 = one_minus_y.mul(&one_minus_p.log()?)?;
    term1.add(&term2)?.neg()
}

type GradTensorPair<B> = (Tensor<Grad<B>>, Tensor<Grad<B>>);

fn vicreg_terms<B: Backend>(z: &Tensor<Grad<B>>, cov_mask: &Tensor<Grad<B>>, gamma: f64) -> Result<GradTensorPair<B>> {
    let shape = z.shape();
    let n = shape[0];
    let d = shape[1];
    if n < 2 {
        let zero = Tensor::<Grad<B>>::scalar(0.0, DType::F32)?;
        return Ok((zero.clone(), zero));
    }
    let mean = z.mean(0, true)?;
    let zc = z.sub(&mean.broadcast_to(&[n, d])?)?;
    let denom = (n - 1) as f64;
    let var = zc.square()?.sum(0, false)?.mul_scalar(1.0 / denom)?;
    let std = var.add_scalar(1e-4)?.sqrt()?;
    let hinge = smooth_relu(&Tensor::<Grad<B>>::scalar(gamma, DType::F32)?.sub(&std)?)?;
    let var_loss = hinge.mean(0, false)?;

    let cov = zc.transpose(0, 1)?.matmul(&zc)?.mul_scalar(1.0 / denom)?;
    let off = cov.mul(cov_mask)?;
    let cov_loss = off.square()?.sum(1, false)?.sum(0, false)?.mul_scalar(1.0 / d.max(1) as f64)?;
    Ok((var_loss, cov_loss))
}

fn make_cov_mask<B: Backend>(dim: usize) -> Result<Tensor<B>> {
    let mut mask = vec![1.0f32; dim * dim];
    for i in 0..dim {
        mask[i * dim + i] = 0.0;
    }
    Tensor::from_f32(&mask, &[dim, dim])
}

fn pad_or_check(v: &[f32], expected: usize, field: &str) -> Result<Vec<f32>> {
    if v.len() == expected {
        return Ok(v.to_vec());
    }
    if v.is_empty() {
        return Ok(vec![0.0; expected]);
    }
    Err(Error::shape(format!("{field}: expected {expected} floats, got {}", v.len())))
}

pub fn compute_auroc(labels: &[bool], scores: &[f64]) -> f64 {
    if labels.len() != scores.len() || labels.is_empty() {
        return 0.5;
    }
    let mut pairs: Vec<(f64, bool)> = scores.iter().copied().zip(labels.iter().copied()).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n_pos = labels.iter().filter(|&&y| y).count();
    let n_neg = labels.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return 0.5;
    }
    let mut rank_sum = 0.0;
    let mut i = 0;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && (pairs[j].0 - pairs[i].0).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for &(_, y) in &pairs[i..j] {
            if y {
                rank_sum += avg_rank;
            }
        }
        i = j;
    }
    (rank_sum - (n_pos as f64 * (n_pos as f64 + 1.0)) * 0.5) / (n_pos as f64 * n_neg as f64)
}

pub fn load_transitions_jsonl(path: &Path) -> Result<Vec<JepaTransition>> {
    let file = std::fs::File::open(path)?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: JepaTransition = serde_json::from_str(trimmed)
            .map_err(|e| Error::invalid(format!("{}:{}: {e}", path.display(), idx + 1)))?;
        out.push(item);
    }
    Ok(out)
}

fn latent_std_stats<B: Backend>(z: &Tensor<B>) -> Result<(f64, f64)> {
    let shape = z.shape();
    if shape.len() != 2 || shape[0] < 2 {
        return Ok((0.0, 0.0));
    }
    let (n, d) = (shape[0], shape[1]);
    let data = z.to_vec_f32()?;
    let mut sum_std = 0.0;
    let mut min_std = f64::INFINITY;
    for j in 0..d {
        let mut mean = 0.0;
        for i in 0..n {
            mean += f64::from(data[i * d + j]);
        }
        mean /= n as f64;
        let mut var = 0.0;
        for i in 0..n {
            let diff = f64::from(data[i * d + j]) - mean;
            var += diff * diff;
        }
        let std = (var / (n - 1) as f64).sqrt();
        sum_std += std;
        if std < min_std {
            min_std = std;
        }
    }
    Ok((sum_std / d.max(1) as f64, if min_std.is_finite() { min_std } else { 0.0 }))
}

pub struct JepaTrainer<B: Backend> {
    pub model: JepaWorldModel<B>,
    pub optim: AdamW<B>,
    pub loss_weights: LossWeights,
    cov_mask: Tensor<B>,
    steps: u64,
}

impl<B: Backend> JepaTrainer<B> {
    pub fn new(model: JepaWorldModel<B>, optim_cfg: AdamWConfig, loss_weights: LossWeights) -> Result<Self> {
        let mut named = Vec::new();
        model.online.collect_params(&mut named);
        let num_tensors = named.len();
        let cov_mask = make_cov_mask::<B>(model.cfg.latent_dim)?;
        Ok(Self { model, optim: AdamW::new(optim_cfg, num_tensors), loss_weights, cov_mask, steps: 0 })
    }

    pub fn from_config(cfg: JepaConfig, seed: u64, optim_cfg: AdamWConfig, loss_weights: LossWeights) -> Result<Self> {
        let model = JepaWorldModel::new(cfg, seed)?;
        Self::new(model, optim_cfg, loss_weights)
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn set_steps(&mut self, steps: u64) {
        self.steps = steps;
    }

    pub fn train_step(&mut self, batch: &[JepaTransition]) -> Result<JepaStepMetrics> {
        if batch.is_empty() {
            return Err(Error::invalid("train_step requires a non-empty batch"));
        }
        let t0 = Instant::now();
        let n = batch.len();
        let cfg = &self.model.cfg;

        let mut v_t = Vec::with_capacity(n * cfg.vision_dim);
        let mut h_t = Vec::with_capacity(n * cfg.hud_dim);
        let mut v_n = Vec::with_capacity(n * cfg.vision_dim);
        let mut h_n = Vec::with_capacity(n * cfg.hud_dim);
        let mut op_ids = Vec::with_capacity(n);
        let mut cont = Vec::with_capacity(n * JEPA_ACTION_CONT_DIM);
        let mut neg_op_ids = Vec::with_capacity(n);
        let mut neg_cont = Vec::with_capacity(n * JEPA_ACTION_CONT_DIM);
        let mut has_neg_any = false;
        let mut neg_mask_vec = Vec::with_capacity(n);
        let mut direct_mask_vec = Vec::with_capacity(n);
        let mut sample_weights = Vec::with_capacity(n);
        let mut goal_vec = Vec::with_capacity(n * cfg.goal_dim);

        let mut causal_y = Vec::with_capacity(n);
        let mut place_y = Vec::with_capacity(n);
        let mut place_m = Vec::with_capacity(n);
        let mut combat_y = Vec::with_capacity(n);
        let mut combat_m = Vec::with_capacity(n);
        let mut hp_y = Vec::with_capacity(n);
        let mut hp_m = Vec::with_capacity(n);

        for (idx, tr) in batch.iter().enumerate() {
            v_t.extend_from_slice(&pad_or_check(&tr.vision_t, cfg.vision_dim, "vision_t")?);
            h_t.extend_from_slice(&pad_or_check(&tr.hud_t, cfg.hud_dim, "hud_t")?);
            v_n.extend_from_slice(&pad_or_check(&tr.vision_next, cfg.vision_dim, "vision_next")?);
            h_n.extend_from_slice(&pad_or_check(&tr.hud_next, cfg.hud_dim, "hud_next")?);
            let op_id = tr.action.op_id();
            op_ids.push(op_id);
            cont.extend_from_slice(&tr.action.cont_features());
            let sw = match tr.sample_weight {
                Some(w) if w.is_finite() && w > 0.0 => w.clamp(0.05, 5.0),
                _ => match tr.advantage {
                    Some(adv) if adv.is_finite() => (adv * 0.5).exp().clamp(0.25, 3.0),
                    _ => 1.0,
                },
            };
            sample_weights.push(sw);
            if let Some(neg) = &tr.negative_action {
                has_neg_any = true;
                neg_op_ids.push(neg.op_id());
                neg_cont.extend_from_slice(&neg.cont_features());
                neg_mask_vec.push(sw);
                direct_mask_vec.push(0.0f32);
            } else if tr.state_changed {
                has_neg_any = true;
                let alt_op = ((op_id.max(0) as usize + 1 + (idx % (JEPA_ACTION_OPS - 1))) % JEPA_ACTION_OPS) as i32;
                let alt_slot = if tr.action.slot_index >= 0 { (tr.action.slot_index + 1) % 7 } else { 0 };
                let alt = ActionInput {
                    op: String::new(),
                    slot_index: alt_slot,
                    target_slot_index: -1,
                    x1: (1.0 - tr.action.x1).clamp(0.0, 1.0),
                    y1: (1.0 - tr.action.y1).clamp(0.0, 1.0),
                    x2: 0.5,
                    y2: 0.5,
                    is_drag: !tr.action.is_drag,
                    label: String::new(),
                };
                neg_op_ids.push(alt_op);
                neg_cont.extend_from_slice(&alt.cont_features());
                neg_mask_vec.push(sw);
                direct_mask_vec.push(0.0f32);
            } else {
                neg_op_ids.push(op_id);
                neg_cont.extend_from_slice(&tr.action.cont_features());
                neg_mask_vec.push(0.0f32);
                direct_mask_vec.push(sw);
            }
            if let Some(g) = &tr.goal_embed {
                goal_vec.extend_from_slice(&pad_or_check(g, cfg.goal_dim, "goal_embed")?);
            } else {
                goal_vec.extend(std::iter::repeat_n(0.0f32, cfg.goal_dim));
            }
            causal_y.push(if tr.state_changed { 1.0f32 } else { 0.0f32 });
            match tr.placement_norm {
                Some(v) if v.is_finite() => {
                    place_y.push(v);
                    place_m.push(1.0);
                }
                _ => {
                    place_y.push(0.0);
                    place_m.push(0.0);
                }
            }
            match tr.combat_win {
                Some(v) if v.is_finite() => {
                    combat_y.push(v.clamp(0.0, 1.0));
                    combat_m.push(1.0);
                }
                _ => {
                    combat_y.push(0.0);
                    combat_m.push(0.0);
                }
            }
            match tr.hp_delta {
                Some(v) if v.is_finite() => {
                    hp_y.push(v);
                    hp_m.push(1.0);
                }
                _ => {
                    hp_y.push(0.0);
                    hp_m.push(0.0);
                }
            }
        }

        let vt_b = Tensor::<B>::from_f32(&v_t, &[n, cfg.vision_dim])?;
        let ht_b = Tensor::<B>::from_f32(&h_t, &[n, cfg.hud_dim])?;
        let vn_b = Tensor::<B>::from_f32(&v_n, &[n, cfg.vision_dim])?;
        let hn_b = Tensor::<B>::from_f32(&h_n, &[n, cfg.hud_dim])?;
        let z_target_b = self.model.encode_target(&vn_b, &hn_b)?;
        z_target_b.eval()?;

        let op_b = Tensor::<B>::from_i32(&op_ids, &[n])?;
        let cont_b = Tensor::<B>::from_f32(&cont, &[n, JEPA_ACTION_CONT_DIM])?;
        let goal_b = Tensor::<B>::from_f32(&goal_vec, &[n, cfg.goal_dim])?;
        let causal_y_b = Tensor::<B>::from_f32(&causal_y, &[n, 1])?;

        let place_y_b = Tensor::<B>::from_f32(&place_y, &[n, 1])?;
        let place_m_b = Tensor::<B>::from_f32(&place_m, &[n, 1])?;
        let place_cnt: f64 = place_m.iter().map(|&x| f64::from(x)).sum();

        let combat_y_b = Tensor::<B>::from_f32(&combat_y, &[n, 1])?;
        let combat_m_b = Tensor::<B>::from_f32(&combat_m, &[n, 1])?;
        let combat_cnt: f64 = combat_m.iter().map(|&x| f64::from(x)).sum();

        let hp_y_b = Tensor::<B>::from_f32(&hp_y, &[n, 1])?;
        let hp_m_b = Tensor::<B>::from_f32(&hp_m, &[n, 1])?;
        let hp_cnt: f64 = hp_m.iter().map(|&x| f64::from(x)).sum();

        let tape = Tape::<B>::start()?;
        let (online_g, param_ids) = self.model.online.lift_param();

        let z_t_g = online_g.encoder.forward(&lift(&vt_b), &lift(&ht_b))?;
        let a_emb_g = online_g.action_encoder.forward(&lift(&op_b), &lift(&cont_b))?;
        let z_hat_g = online_g.predictor.forward(&z_t_g, &a_emb_g)?;
        let z_tgt_g = lift(&z_target_b);

        let jepa_mse_g = z_hat_g.sub(&z_tgt_g)?.square()?.mean(1, false)?.mean(0, false)?;

        let cov_mask_g = lift(&self.cov_mask);
        let (var_t, cov_t) = vicreg_terms(&z_t_g, &cov_mask_g, self.loss_weights.var_gamma)?;
        let (var_p, cov_p) = vicreg_terms(&z_hat_g, &cov_mask_g, self.loss_weights.var_gamma)?;
        let var_loss_g = var_t.add(&var_p)?.mul_scalar(0.5)?;
        let cov_loss_g = cov_t.add(&cov_p)?.mul_scalar(0.5)?;

        let causal_logits_g = online_g.predict_causal(&z_t_g, &a_emb_g, &z_hat_g)?;
        let causal_bce_g = stable_bce(&causal_logits_g, &lift(&causal_y_b))?.mean(0, false)?.mean(0, false)?;

        let val_g = online_g.predict_value(&z_t_g)?;
        let p_pred = val_g.slice(-1, 0, 1)?;
        let c_pred = val_g.slice(-1, 1, 2)?;
        let h_pred = val_g.slice(-1, 2, 3)?;

        let mut value_loss_g = Tensor::<Grad<B>>::scalar(0.0, DType::F32)?;
        if place_cnt > 0.0 {
            let l = p_pred
                .sub(&lift(&place_y_b))?
                .square()?
                .mul(&lift(&place_m_b))?
                .sum(0, false)?
                .sum(0, false)?
                .mul_scalar(1.0 / place_cnt)?;
            value_loss_g = value_loss_g.add(&l)?;
        }
        if combat_cnt > 0.0 {
            let l = stable_bce(&c_pred, &lift(&combat_y_b))?
                .mul(&lift(&combat_m_b))?
                .sum(0, false)?
                .sum(0, false)?
                .mul_scalar(1.0 / combat_cnt)?;
            value_loss_g = value_loss_g.add(&l)?;
        }
        if hp_cnt > 0.0 {
            let l = h_pred
                .sub(&lift(&hp_y_b))?
                .square()?
                .mul(&lift(&hp_m_b))?
                .sum(0, false)?
                .sum(0, false)?
                .mul_scalar(1.0 / hp_cnt)?;
            value_loss_g = value_loss_g.add(&l)?;
        }

        let pos_pol_g = online_g.predict_policy(&z_t_g, &a_emb_g, &lift(&goal_b))?;
        let total_sw: f64 = sample_weights.iter().map(|&x| f64::from(x)).sum::<f64>().max(1e-6);
        let direct_sum: f64 = direct_mask_vec.iter().map(|&x| f64::from(x)).sum();
        let policy_loss_g = if has_neg_any {
            let neg_op_b = Tensor::<B>::from_i32(&neg_op_ids, &[n])?;
            let neg_cont_b = Tensor::<B>::from_f32(&neg_cont, &[n, JEPA_ACTION_CONT_DIM])?;
            let neg_m_b = Tensor::<B>::from_f32(&neg_mask_vec, &[n, 1])?;
            let neg_emb_g = online_g.action_encoder.forward(&lift(&neg_op_b), &lift(&neg_cont_b))?;
            let neg_pol_g = online_g.predict_policy(&z_t_g, &neg_emb_g, &lift(&goal_b))?;
            let margin = pos_pol_g.sub(&neg_pol_g)?;
            let ones = Tensor::<Grad<B>>::full(&[n, 1], 1.0, DType::F32)?;
            let pair_sum = stable_bce(&margin, &ones)?.mul(&lift(&neg_m_b))?.sum(0, false)?.sum(0, false)?;
            if direct_sum > 0.0 {
                let direct_m_b = Tensor::<B>::from_f32(&direct_mask_vec, &[n, 1])?;
                let direct_loss = stable_bce(&pos_pol_g, &lift(&causal_y_b))?
                    .mul(&lift(&direct_m_b))?
                    .sum(0, false)?
                    .sum(0, false)?;
                pair_sum.add(&direct_loss)?.mul_scalar(1.0 / total_sw)?
            } else {
                pair_sum.mul_scalar(1.0 / total_sw)?
            }
        } else {
            let sw_b = Tensor::<B>::from_f32(&sample_weights, &[n, 1])?;
            stable_bce(&pos_pol_g, &lift(&causal_y_b))?
                .mul(&lift(&sw_b))?
                .sum(0, false)?
                .sum(0, false)?
                .mul_scalar(1.0 / total_sw)?
        };

        let lw = &self.loss_weights;
        let total_loss_g = jepa_mse_g
            .mul_scalar(lw.lambda_jepa)?
            .add(&var_loss_g.mul_scalar(lw.lambda_var)?)?
            .add(&cov_loss_g.mul_scalar(lw.lambda_cov)?)?
            .add(&causal_bce_g.mul_scalar(lw.lambda_causal)?)?
            .add(&value_loss_g.mul_scalar(lw.lambda_value)?)?
            .add(&policy_loss_g.mul_scalar(lw.lambda_policy)?)?;

        B::eval(&[
            total_loss_g.inner().value(),
            jepa_mse_g.inner().value(),
            var_loss_g.inner().value(),
            cov_loss_g.inner().value(),
            causal_bce_g.inner().value(),
            value_loss_g.inner().value(),
            policy_loss_g.inner().value(),
            z_t_g.inner().value(),
        ])?;

        let scalar_of = |t: &Tensor<Grad<B>>| -> Result<f64> {
            let v = t.to_vec_f32()?;
            Ok(f64::from(v[0]))
        };
        let total_loss = scalar_of(&total_loss_g)?;
        let jepa_mse = scalar_of(&jepa_mse_g)?;
        let var_loss = scalar_of(&var_loss_g)?;
        let cov_loss = scalar_of(&cov_loss_g)?;
        let causal_bce = scalar_of(&causal_bce_g)?;
        let value_loss = scalar_of(&value_loss_g)?;
        let policy_loss = scalar_of(&policy_loss_g)?;
        let (latent_std_mean, latent_std_min) =
            latent_std_stats(&Tensor::<B>::from_inner(z_t_g.inner().value().clone()))?;

        let seed_one = Tensor::<B>::scalar(1.0, DType::F32)?.into_inner();
        let grads = tape.backward(&[(total_loss_g.inner(), seed_one)])?;

        let grad_vec: Vec<Option<Tensor<B>>> =
            param_ids.iter().map(|&pid| grads.param(pid).cloned().map(Tensor::from_inner)).collect();

        let mut param_refs = Vec::with_capacity(param_ids.len());
        self.model.online.collect_params_mut(&mut param_refs);
        let mut owned_params: Vec<Tensor<B>> = param_refs.iter().map(|p| (*p).clone()).collect();
        let optim_stats = self.optim.step(&mut owned_params, &grad_vec)?;
        for (dst, src) in param_refs.into_iter().zip(owned_params) {
            *dst = src;
        }
        self.model.ema_update(self.model.cfg.ema_tau)?;
        self.steps += 1;

        Ok(JepaStepMetrics {
            step: self.steps,
            total_loss,
            jepa_mse,
            var_loss,
            cov_loss,
            causal_bce,
            value_loss,
            policy_loss,
            latent_std_mean,
            latent_std_min,
            grad_norm: optim_stats.grad_norm,
            step_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn evaluate(&self, dataset: &[JepaTransition]) -> Result<EvalMetrics> {
        evaluate_model(&self.model, dataset)
    }
}

pub fn evaluate_model<B: Backend>(model: &JepaWorldModel<B>, dataset: &[JepaTransition]) -> Result<EvalMetrics> {
    if dataset.is_empty() {
        return Ok(EvalMetrics::default());
    }
    let cfg = &model.cfg;
    let n = dataset.len();

    let mut v_t = Vec::with_capacity(n * cfg.vision_dim);
    let mut h_t = Vec::with_capacity(n * cfg.hud_dim);
    let mut v_n = Vec::with_capacity(n * cfg.vision_dim);
    let mut h_n = Vec::with_capacity(n * cfg.hud_dim);
    let mut op_ids = Vec::with_capacity(n);
    let mut cont = Vec::with_capacity(n * JEPA_ACTION_CONT_DIM);
    for tr in dataset {
        v_t.extend_from_slice(&pad_or_check(&tr.vision_t, cfg.vision_dim, "vision_t")?);
        h_t.extend_from_slice(&pad_or_check(&tr.hud_t, cfg.hud_dim, "hud_t")?);
        v_n.extend_from_slice(&pad_or_check(&tr.vision_next, cfg.vision_dim, "vision_next")?);
        h_n.extend_from_slice(&pad_or_check(&tr.hud_next, cfg.hud_dim, "hud_next")?);
        op_ids.push(tr.action.op_id());
        cont.extend_from_slice(&tr.action.cont_features());
    }

    let vt = Tensor::<B>::from_f32(&v_t, &[n, cfg.vision_dim])?;
    let ht = Tensor::<B>::from_f32(&h_t, &[n, cfg.hud_dim])?;
    let vn = Tensor::<B>::from_f32(&v_n, &[n, cfg.vision_dim])?;
    let hn = Tensor::<B>::from_f32(&h_n, &[n, cfg.hud_dim])?;
    let op_t = Tensor::<B>::from_i32(&op_ids, &[n])?;
    let cont_t = Tensor::<B>::from_f32(&cont, &[n, JEPA_ACTION_CONT_DIM])?;

    let z_t = model.encode(&vt, &ht)?;
    let z_target = model.encode_target(&vn, &hn)?;
    let a_emb = model.encode_action(&op_t, &cont_t)?;
    let z_hat = model.predict_next(&z_t, &a_emb)?;
    let causal_logits = model.predict_causal(&z_t, &a_emb, &z_hat)?;
    let vals = model.predict_value(&z_t)?;
    let jepa_mse_t = z_hat.sub(&z_target)?.square()?.mean(1, false)?.mean(0, false)?;
    B::eval(&[z_t.inner(), causal_logits.inner(), vals.inner(), jepa_mse_t.inner()])?;

    let jepa_mse = f64::from(jepa_mse_t.to_vec_f32()?[0]);
    let (latent_std_mean, latent_std_min) = latent_std_stats(&z_t)?;
    let c_host = causal_logits.to_vec_f32()?;
    let v_host = vals.to_vec_f32()?;

    let mut c_labels = Vec::with_capacity(n);
    let mut c_scores = Vec::with_capacity(n);
    let mut c_bce_sum = 0.0;
    let mut c_hits = 0usize;

    let mut comb_labels = Vec::new();
    let mut comb_scores = Vec::new();
    let mut place_sq_sum = 0.0;
    let mut place_n = 0usize;
    let mut hp_sq_sum = 0.0;
    let mut hp_n = 0usize;

    for (i, tr) in dataset.iter().enumerate() {
        let logit = f64::from(c_host[i]);
        let prob = f64::from(sigmoid_f32(c_host[i])).clamp(1e-6, 1.0 - 1e-6);
        let y = if tr.state_changed { 1.0 } else { 0.0 };
        c_bce_sum += -(y * prob.ln() + (1.0 - y) * (1.0 - prob).ln());
        if (prob >= 0.5) == tr.state_changed {
            c_hits += 1;
        }
        c_labels.push(tr.state_changed);
        c_scores.push(logit);

        if let Some(p_gt) = tr.placement_norm
            && p_gt.is_finite()
        {
            let diff = f64::from(v_host[3 * i] - p_gt);
            place_sq_sum += diff * diff;
            place_n += 1;
        }
        if let Some(cw_gt) = tr.combat_win
            && cw_gt.is_finite()
        {
            comb_labels.push(cw_gt >= 0.5);
            comb_scores.push(f64::from(v_host[3 * i + 1]));
        }
        if let Some(hp_gt) = tr.hp_delta
            && hp_gt.is_finite()
        {
            let diff = f64::from(v_host[3 * i + 2] - hp_gt);
            hp_sq_sum += diff * diff;
            hp_n += 1;
        }
    }

    let cands: Vec<ActionInput> = (0..16)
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
        .collect();
    let z0 = z_t.slice(0, 0, 1)?;
    let score_weights = ScoreWeights::default();
    let _ = model.score_candidates(&z0, &cands, None, &score_weights)?;
    let bench_iters = 10usize;
    let t_bench = Instant::now();
    for _ in 0..bench_iters {
        let _ = model.score_candidates(&z0, &cands, None, &score_weights)?;
    }
    let mean_score_ms_16 = t_bench.elapsed().as_secs_f64() * 1000.0 / bench_iters as f64;

    Ok(EvalMetrics {
        count: n,
        jepa_mse,
        latent_std_mean,
        latent_std_min,
        causal_bce: c_bce_sum / n as f64,
        causal_accuracy: c_hits as f64 / n as f64,
        causal_auroc: compute_auroc(&c_labels, &c_scores),
        combat_auroc: compute_auroc(&comb_labels, &comb_scores),
        placement_mse: if place_n > 0 { place_sq_sum / place_n as f64 } else { 0.0 },
        hp_delta_mse: if hp_n > 0 { hp_sq_sum / hp_n as f64 } else { 0.0 },
        mean_score_ms_16,
    })
}
