use archon_core::{Error, Result};
use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LossKind {
    Grpo,
    Cispo,
    Gspo,
    #[serde(rename = "drgrpo")]
    DrGrpo,
    Sft,
}

impl LossKind {
    pub const ALL: [LossKind; 4] = [LossKind::Grpo, LossKind::Cispo, LossKind::Gspo, LossKind::DrGrpo];

    pub fn name(self) -> &'static str {
        match self {
            LossKind::Grpo => "grpo",
            LossKind::Cispo => "cispo",
            LossKind::Gspo => "gspo",
            LossKind::DrGrpo => "drgrpo",
            LossKind::Sft => "sft",
        }
    }

    pub fn scales_advantages(self) -> bool {
        !matches!(self, LossKind::DrGrpo | LossKind::Sft)
    }
}

impl std::str::FromStr for LossKind {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "grpo" => Ok(LossKind::Grpo),
            "cispo" => Ok(LossKind::Cispo),
            "gspo" => Ok(LossKind::Gspo),
            "drgrpo" => Ok(LossKind::DrGrpo),
            "sft" => Ok(LossKind::Sft),
            _ => Err(Error::invalid(format!("Unknown loss {s:?}. Expected one of: grpo, cispo, gspo, drgrpo, sft"))),
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Incomplete {
    #[default]
    Batch,
    Zeros,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LossConfig {
    pub kind: LossKind,
    pub clip_eps: f64,
    pub kl_coef: f64,
    pub group_size: Option<usize>,
    pub on_incomplete: Incomplete,
}

impl Default for LossConfig {
    fn default() -> Self {
        Self { kind: LossKind::Grpo, clip_eps: 0.2, kl_coef: 0.01, group_size: None, on_incomplete: Incomplete::Batch }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvantageStats {
    pub incomplete_groups: usize,
    pub skipped_groups: usize,
    pub scope: String,
}

pub fn group_advantages(
    rewards: &[f64],
    group_size: Option<usize>,
    scale: bool,
    on_incomplete: Incomplete,
    group_ids: Option<&[String]>,
) -> Result<(Vec<f64>, AdvantageStats)> {
    let mut stats = AdvantageStats { incomplete_groups: 0, skipped_groups: 0, scope: "batch".into() };
    if rewards.is_empty() {
        return Ok((Vec::new(), stats));
    }
    if let Some(ids) = group_ids {
        if ids.len() != rewards.len() {
            return Err(Error::invalid("group_ids must match the reward batch"));
        }
        let mut adv = vec![0.0; rewards.len()];
        stats.scope = "group_ids".into();
        let mut seen: Vec<&String> = Vec::new();
        for id in ids {
            if seen.contains(&id) {
                continue;
            }
            seen.push(id);
            let idx: Vec<usize> = (0..ids.len()).filter(|&i| &ids[i] == id).collect();
            let row: Vec<f64> = idx.iter().map(|&i| rewards[i]).collect();
            for (&i, a) in idx.iter().zip(normalize(&row, scale)) {
                adv[i] = a;
            }
            if row.len() == 1 {
                stats.incomplete_groups += 1;
            }
        }
        return Ok((adv, stats));
    }
    let g = match group_size {
        Some(g) if g > 1 => g,
        _ => return Ok((normalize(rewards, scale), stats)),
    };
    let (n_full, tail) = (rewards.len() / g, rewards.len() % g);
    if n_full == 0 || tail > 0 {
        stats.incomplete_groups = 1;
        if on_incomplete == Incomplete::Batch {
            return Ok((normalize(rewards, scale), stats));
        }
    }
    stats.scope = "group".into();
    if n_full == 0 {
        return Ok((vec![0.0; rewards.len()], stats));
    }
    let mut adv = Vec::with_capacity(rewards.len());
    for row in rewards[..n_full * g].chunks(g) {
        if scale && pstd(row) < 1e-6 {
            adv.extend(std::iter::repeat_n(0.0, g));
            stats.skipped_groups += 1;
        } else {
            adv.extend(normalize(row, scale));
        }
    }
    if tail > 0 {
        adv.extend(std::iter::repeat_n(0.0, tail));
    }
    Ok((adv, stats))
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn pstd(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return 0.0;
    }
    let m = mean(x);
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / x.len() as f64).sqrt()
}

fn normalize(row: &[f64], scale: bool) -> Vec<f64> {
    let m = mean(row);
    let centered = row.iter().map(|r| r - m);
    if !scale {
        return centered.collect();
    }
    let s = pstd(row);
    if s < 1e-6 {
        return vec![0.0; row.len()];
    }
    centered.map(|c| c / (s + 1e-8)).collect()
}

pub fn is_offpolicy(version_gap: i64, max_head_offpolicyness: i64) -> bool {
    !(0 <= version_gap && version_gap <= max_head_offpolicyness)
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Norm {
    pub tokens: f64,
    pub seqs: usize,
}

impl Norm {
    pub fn of<'a>(masks: impl IntoIterator<Item = &'a [f64]>) -> Self {
        let (mut tokens, mut seqs) = (0.0, 0);
        for m in masks {
            tokens += m.iter().sum::<f64>();
            seqs += 1;
        }
        Self { tokens: tokens.max(1.0), seqs }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeqTerms {
    pub loss: f64,
    pub grad: Vec<f64>,
    pub kl_sum: f64,
    pub ratio_sum: f64,
}

fn clamp_grad(x: f64, lo: f64, hi: f64) -> (f64, f64) {
    (x.clamp(lo, hi), if (lo..=hi).contains(&x) { 1.0 } else { 0.0 })
}

fn max_grad(a: f64, b: f64) -> (f64, f64, f64) {
    if a > b {
        (a, 1.0, 0.0)
    } else if b > a {
        (b, 0.0, 1.0)
    } else {
        (a, 0.5, 0.5)
    }
}

pub fn sequence_terms(
    cfg: &LossConfig,
    lp: &[f64],
    old: &[f64],
    reference: &[f64],
    mask: &[f64],
    adv: f64,
    norm: Norm,
) -> Result<SeqTerms> {
    let n = lp.len();
    if old.len() != n || reference.len() != n || mask.len() != n {
        return Err(Error::invalid("Policy, behavior and reference logprobs must have identical shapes"));
    }
    let (lo, hi) = (1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps);
    let mut t = SeqTerms { grad: vec![0.0; n], ..Default::default() };
    let mut per = vec![0.0; n];
    let mut dper = vec![0.0; n];
    for i in 0..n {
        let lr = reference[i] - lp[i];
        let kl = (lr.exp() - lr - 1.0) * mask[i];
        t.kl_sum += kl;
        per[i] = cfg.kl_coef * kl;
        dper[i] = cfg.kl_coef * (1.0 - lr.exp()) * mask[i];
    }
    let mut cross = vec![0.0; n];
    match cfg.kind {
        LossKind::Sft => {
            for i in 0..n {
                per[i] += -lp[i];
                dper[i] += -1.0;
                t.ratio_sum += mask[i];
            }
        }
        LossKind::Gspo => {
            let len = mask.iter().sum::<f64>().max(1.0);
            let s = ((0..n).map(|i| (lp[i] - old[i]) * mask[i]).sum::<f64>() / len).exp();
            let (c, dc) = clamp_grad(s, lo, hi);
            let (pg, wa, wb) = max_grad(-s * adv, -c * adv);
            let dpg_ds = wa * -adv + wb * -adv * dc;
            let msum: f64 = mask.iter().sum();
            for i in 0..n {
                per[i] += pg;
                t.ratio_sum += s * mask[i];
                cross[i] = msum * dpg_ds * s * mask[i] / len;
            }
        }
        kind => {
            for i in 0..n {
                let r = (lp[i] - old[i]).exp();
                let (c, dc) = clamp_grad(r, lo, hi);
                let (pg, dpg) = if kind == LossKind::Cispo {
                    t.ratio_sum += c * mask[i];
                    (-(c * adv) * lp[i], -(c * adv))
                } else {
                    t.ratio_sum += r * mask[i];
                    let (pg, wa, wb) = max_grad(-r * adv, -c * adv);
                    (pg, (wa * -adv + wb * -adv * dc) * r)
                };
                per[i] += pg;
                dper[i] += dpg;
            }
        }
    }
    let live = |i: &usize| mask[*i] != 0.0;
    let sum: f64 = (0..n).filter(live).map(|i| per[i] * mask[i]).sum();
    let w = if cfg.kind == LossKind::DrGrpo {
        1.0 / (mask.iter().sum::<f64>().max(1.0) * norm.seqs.max(1) as f64)
    } else {
        1.0 / norm.tokens
    };
    t.loss = sum * w;
    for i in (0..n).filter(live) {
        t.grad[i] = (dper[i] * mask[i] + cross[i]) * w;
    }
    Ok(t)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LossStats {
    pub loss: f64,
    pub kl: f64,
    pub reward_mean: f64,
    pub reward_std: f64,
    pub ratio_mean: f64,
    pub loss_name: String,
    pub advantages: AdvantageStats,
}

impl LossStats {
    pub fn new(
        cfg: &LossConfig,
        loss: f64,
        kl_sum: f64,
        ratio_sum: f64,
        rewards: &[f64],
        norm: Norm,
        advantages: AdvantageStats,
    ) -> Self {
        Self {
            loss,
            kl: kl_sum / norm.tokens,
            reward_mean: mean(rewards),
            reward_std: pstd(rewards),
            ratio_mean: ratio_sum / norm.tokens,
            loss_name: cfg.kind.name().into(),
            advantages,
        }
    }
}

pub struct LossBatch<'a> {
    pub logprobs: &'a [Vec<f64>],
    pub old: Option<&'a [Vec<f64>]>,
    pub reference: &'a [Vec<f64>],
    pub masks: &'a [Vec<f64>],
    pub rewards: &'a [f64],
    pub group_ids: Option<&'a [String]>,
    pub advantages: Option<&'a [f64]>,
}

pub fn batch_advantages(
    cfg: &LossConfig,
    rewards: &[f64],
    group_ids: Option<&[String]>,
    precomputed: Option<&[f64]>,
) -> Result<(Vec<f64>, AdvantageStats)> {
    match precomputed {
        Some(a) if a.len() != rewards.len() => Err(Error::invalid("Precomputed advantages must match rewards")),
        Some(a) => Ok((
            a.to_vec(),
            AdvantageStats { incomplete_groups: 0, skipped_groups: 0, scope: "precomputed_complete_group".into() },
        )),
        None => group_advantages(rewards, cfg.group_size, cfg.kind.scales_advantages(), cfg.on_incomplete, group_ids),
    }
}

pub fn policy_loss(cfg: &LossConfig, b: &LossBatch<'_>) -> Result<(f64, Vec<Vec<f64>>, LossStats)> {
    if b.rewards.is_empty() {
        return Err(Error::invalid("Policy loss requires at least one trajectory"));
    }
    let n = b.rewards.len();
    if b.logprobs.len() != n || b.reference.len() != n || b.masks.len() != n || b.old.is_some_and(|o| o.len() != n) {
        return Err(Error::invalid("Policy, behavior and reference logprobs must have identical shapes"));
    }
    let (adv, adv_stats) = batch_advantages(cfg, b.rewards, b.group_ids, b.advantages)?;
    let norm = Norm::of(b.masks.iter().map(Vec::as_slice));
    let (mut loss, mut kl, mut ratio, mut grads) = (0.0, 0.0, 0.0, Vec::with_capacity(n));
    for i in 0..n {
        let old = b.old.map_or(&b.logprobs[i], |o| &o[i]);
        let t = sequence_terms(cfg, &b.logprobs[i], old, &b.reference[i], &b.masks[i], adv[i], norm)?;
        loss += t.loss;
        kl += t.kl_sum;
        ratio += t.ratio_sum;
        grads.push(t.grad);
    }
    let stats = LossStats::new(cfg, loss, kl, ratio, b.rewards, norm, adv_stats);
    Ok((loss, grads, stats))
}
