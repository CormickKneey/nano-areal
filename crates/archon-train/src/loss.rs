//! RL policy losses — an exact port of v0.2 `nano_areal/archon/losses.py`
//! (GRPO default; CISPO / GSPO / Dr.GRPO toggles; k3 KL penalty to a
//! reference policy), with analytic gradients.
//!
//! Every loss is a sum of per-sequence terms once the batch-level constants
//! (advantages, token count, sequence count) are fixed, so a trainer can
//! compute `dL/dlogprob` one micro-batch at a time ([`sequence_terms`]) and
//! the result equals the whole-batch [`policy_loss`].
//!
//! Gradients follow PyTorch's conventions at non-smooth points: `clamp`
//! passes the gradient on the closed interval, `maximum` splits it evenly
//! on ties.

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
}

impl LossKind {
    pub const ALL: [LossKind; 4] = [LossKind::Grpo, LossKind::Cispo, LossKind::Gspo, LossKind::DrGrpo];

    pub fn name(self) -> &'static str {
        match self {
            LossKind::Grpo => "grpo",
            LossKind::Cispo => "cispo",
            LossKind::Gspo => "gspo",
            LossKind::DrGrpo => "drgrpo",
        }
    }

    /// Advantages are divided by the group std (all but Dr.GRPO).
    pub fn scales_advantages(self) -> bool {
        self != LossKind::DrGrpo
    }
}

impl std::str::FromStr for LossKind {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|k| k.name() == s)
            .ok_or_else(|| Error::invalid(format!("Unknown loss {s:?}. Expected one of: grpo, cispo, gspo, drgrpo")))
    }
}

/// What to do with a tail shorter than the group size.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Incomplete {
    /// One batch-wide normalization so the step can still train.
    #[default]
    Batch,
    /// The tail gets zero advantage.
    Zeros,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LossConfig {
    pub kind: LossKind,
    pub clip_eps: f64,
    pub kl_coef: f64,
    /// Contiguous group size for advantages (`None`/`<= 1`: whole batch).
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
    /// `batch`, `group`, `group_ids` or `precomputed_complete_group`.
    pub scope: String,
}

/// Rewards -> advantages (see v0.2 `group_advantages`): explicit
/// `group_ids` normalize each id (first-seen order; singletons get zero),
/// otherwise contiguous groups of `group_size` with the [`Incomplete`]
/// policy for a short tail; a group without spread gets zeros.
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

/// Population standard deviation (0 for a single value).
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

/// A rollout is too old (or from the future) for the trainer.
/// `max_head_offpolicyness == 0` admits only the current version.
pub fn is_offpolicy(version_gap: i64, max_head_offpolicyness: i64) -> bool {
    !(0 <= version_gap && version_gap <= max_head_offpolicyness)
}

/// Batch-level constants that make the loss a sum over sequences.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Norm {
    /// `max(sum of all masks, 1)`.
    pub tokens: f64,
    /// Number of sequences.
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

/// One sequence's contribution.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeqTerms {
    /// Contribution to the loss.
    pub loss: f64,
    /// `dL/dlogprob` per token.
    pub grad: Vec<f64>,
    /// `sum(kl * mask)` (unnormalized).
    pub kl_sum: f64,
    /// `sum(ratio * mask)` with the loss's ratio for stats.
    pub ratio_sum: f64,
}

fn clamp_grad(x: f64, lo: f64, hi: f64) -> (f64, f64) {
    (x.clamp(lo, hi), if (lo..=hi).contains(&x) { 1.0 } else { 0.0 })
}

/// `max(a, b)` and the weights of `da`, `db` (ties split evenly).
fn max_grad(a: f64, b: f64) -> (f64, f64, f64) {
    if a > b {
        (a, 1.0, 0.0)
    } else if b > a {
        (b, 0.0, 1.0)
    } else {
        (a, 0.5, 0.5)
    }
}

/// The loss terms of one sequence (all slices of equal length): policy,
/// behavior (`old`) and reference logprobs, mask and the sequence's
/// advantage.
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
    // per_token = (pg + kl_coef * kl * mask) * mask, as in v0.2; `dper` is
    // the derivative of the bracket w.r.t. the token's own logprob.
    let mut per = vec![0.0; n];
    let mut dper = vec![0.0; n];
    for i in 0..n {
        let lr = reference[i] - lp[i];
        let kl = (lr.exp() - lr - 1.0) * mask[i];
        t.kl_sum += kl;
        per[i] = cfg.kl_coef * kl;
        dper[i] = cfg.kl_coef * (1.0 - lr.exp()) * mask[i];
    }
    // GSPO's pg is shared by the sequence: d/dlp_i of sum_j pg * mask_j.
    let mut cross = vec![0.0; n];
    match cfg.kind {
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
    // Masked tokens contribute nothing (also when their terms are not finite).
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

/// Batch statistics (v0.2 `stats`).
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
    /// Stats from summed per-sequence terms.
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

/// One batch of scored sequences (`masks[i].len() == lp[i].len()`).
pub struct LossBatch<'a> {
    pub logprobs: &'a [Vec<f64>],
    /// Behavior policy; `None` = the current policy (ratio 1).
    pub old: Option<&'a [Vec<f64>]>,
    pub reference: &'a [Vec<f64>],
    pub masks: &'a [Vec<f64>],
    pub rewards: &'a [f64],
    pub group_ids: Option<&'a [String]>,
    /// Precomputed advantages (skip [`group_advantages`]).
    pub advantages: Option<&'a [f64]>,
}

/// Advantages for a batch: `group_advantages` or validated precomputed ones.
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

/// The whole-batch loss, `dL/dlogprob` per sequence and token, and stats.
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

#[cfg(test)]
mod tests {
    //! v0.2 S5 loss contract cases (tests/test_s5_losses.py), plus
    //! finite-difference checks of the analytic gradients.
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-6 * (1.0 + b.abs())
    }

    fn assert_rows(got: &[Vec<f64>], want: &[Vec<f64>]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert_eq!(g.len(), w.len());
            for (a, b) in g.iter().zip(w) {
                assert!(close(*a, *b), "{got:?} != {want:?}");
            }
        }
    }

    fn cfg(kind: LossKind, kl: f64) -> LossConfig {
        LossConfig { kind, kl_coef: kl, ..Default::default() }
    }

    struct Case {
        lp: Vec<Vec<f64>>,
        old: Option<Vec<Vec<f64>>>,
        reference: Vec<Vec<f64>>,
        masks: Vec<Vec<f64>>,
        rewards: Vec<f64>,
    }

    impl Case {
        fn run(&self, c: &LossConfig) -> (f64, Vec<Vec<f64>>, LossStats) {
            let b = LossBatch {
                logprobs: &self.lp,
                old: self.old.as_deref(),
                reference: &self.reference,
                masks: &self.masks,
                rewards: &self.rewards,
                group_ids: None,
                advantages: None,
            };
            policy_loss(c, &b).unwrap()
        }

        /// Central differences of the loss w.r.t. every logprob.
        fn numeric(&self, c: &LossConfig) -> Vec<Vec<f64>> {
            let h = 1e-6;
            let mut out = Vec::new();
            for i in 0..self.lp.len() {
                let mut row = Vec::new();
                for j in 0..self.lp[i].len() {
                    let at = |d: f64| {
                        let mut x = Case {
                            lp: self.lp.clone(),
                            old: Some(self.old.clone().unwrap_or_else(|| self.lp.clone())),
                            reference: self.reference.clone(),
                            masks: self.masks.clone(),
                            rewards: self.rewards.clone(),
                        };
                        x.lp[i][j] += d;
                        // CISPO's clipped weight is detached: hold the ratio.
                        if c.kind == LossKind::Cispo {
                            x.old.as_mut().expect("set above")[i][j] += d;
                        }
                        x.run(c).0
                    };
                    row.push((at(h) - at(-h)) / (2.0 * h));
                }
                out.push(row);
            }
            out
        }
    }

    fn exact_surrogate() -> Case {
        Case {
            lp: vec![vec![1.5f64.ln(), 0.9f64.ln()], vec![0.5f64.ln(), 1.1f64.ln()]],
            old: Some(vec![vec![0.0; 2]; 2]),
            reference: vec![vec![0.0; 2]; 2],
            masks: vec![vec![1.0; 2]; 2],
            // Two-sequence batch: advantages [1, -1] -> scaled by rewards spread 2.
            rewards: vec![2.0, -1.0],
        }
    }

    #[test]
    fn surrogates_match_v02_values() {
        // rewards [2, -1] normalize to [1, -1]; v0.2's cases used A = [2, -1]
        // directly, so pass them precomputed.
        let c = exact_surrogate();
        let adv = [2.0, -1.0];
        let run = |kind| {
            let b = LossBatch {
                logprobs: &c.lp,
                old: c.old.as_deref(),
                reference: &c.reference,
                masks: &c.masks,
                rewards: &c.rewards,
                group_ids: None,
                advantages: Some(&adv),
            };
            policy_loss(&cfg(kind, 0.0), &b).unwrap()
        };
        let (l, g, s) = run(LossKind::Grpo);
        assert!(close(l, (-2.0 * 1.2 - 2.0 * 0.9 + 0.8 + 1.1) / 4.0));
        assert_rows(&g, &[vec![0.0, -0.45], vec![0.0, 0.275]]);
        assert_eq!(s.advantages.scope, "precomputed_complete_group");
        let (l, g, _) = run(LossKind::Cispo);
        let want = (-2.0 * 1.2 * 1.5f64.ln() - 2.0 * 0.9 * 0.9f64.ln() + 0.8 * 0.5f64.ln() + 1.1 * 1.1f64.ln()) / 4.0;
        assert!(close(l, want));
        assert_rows(&g, &[vec![-0.6, -0.45], vec![0.2, 0.275]]);
        let (l, g, _) = run(LossKind::Gspo);
        let s = 1.35f64.sqrt();
        assert!(close(l, (-2.0 * s + 0.8) / 2.0), "{l}");
        assert_rows(&g, &[vec![-s / 2.0; 2], vec![0.0; 2]]);
    }

    #[test]
    fn zero_advantage_keeps_the_kl_gradient() {
        let c = Case {
            lp: vec![vec![-1.0; 3]; 2],
            old: None,
            reference: vec![vec![0.0; 3]; 2],
            masks: vec![vec![1.0; 3]; 2],
            rewards: vec![1.0, 1.0],
        };
        for kind in LossKind::ALL {
            let (l, g, s) = c.run(&cfg(kind, 0.25));
            assert!(close(l, 0.25 * (std::f64::consts::E - 2.0)), "{kind:?} {l}");
            assert!(g.iter().flatten().all(|&x| x != 0.0));
            assert!(close(s.kl, std::f64::consts::E - 2.0));
        }
        let masked = Case { masks: vec![vec![0.0; 3]; 2], ..c };
        for kind in LossKind::ALL {
            let (l, g, _) = masked.run(&cfg(kind, 0.25));
            assert_eq!(l, 0.0);
            assert!(g.iter().flatten().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn drgrpo_is_a_sequence_mean_without_std_scaling() {
        let c = Case {
            lp: vec![vec![0.0; 3]; 2],
            old: None,
            reference: vec![vec![0.0; 3]; 2],
            masks: vec![vec![1.0, 1.0, 1.0], vec![1.0, 0.0, 0.0]],
            rewards: vec![4.0, 0.0],
        };
        let (l, g, _) = c.run(&cfg(LossKind::DrGrpo, 0.0));
        assert!(close(l, 0.0));
        assert_rows(&g, &[vec![-1.0 / 3.0; 3], vec![1.0, 0.0, 0.0]]);
    }

    #[test]
    fn gspo_uses_masked_sequence_lengths() {
        let c = Case {
            lp: vec![vec![1.1f64.ln(), 1.1f64.ln(), 5.0], vec![0.9f64.ln(), 5.0, 5.0]],
            old: Some(vec![vec![0.0; 3]; 2]),
            reference: vec![vec![0.0; 3]; 2],
            masks: vec![vec![1.0, 1.0, 0.0], vec![1.0, 0.0, 0.0]],
            rewards: vec![1.0, 0.0],
        };
        let (l, g, s) = c.run(&cfg(LossKind::Gspo, 0.0));
        assert!(close(l, (-2.0 * 1.1 + 0.9) / 3.0), "{l}");
        assert!(close(s.ratio_mean, (2.0 * 1.1 + 0.9) / 3.0));
        assert_rows(&g, &[vec![-1.1 / 3.0, -1.1 / 3.0, 0.0], vec![0.9 / 3.0, 0.0, 0.0]]);
    }

    #[test]
    fn analytic_gradients_match_finite_differences() {
        let c = Case {
            lp: vec![vec![-0.3, -1.2, -0.05, -2.0], vec![-0.7, -0.4, -1.5, -0.9], vec![-1.1, -0.2, -0.6, -0.8]],
            old: Some(vec![
                vec![-0.35, -1.0, -0.3, -2.2],
                vec![-0.71, -0.2, -1.5, -1.3],
                vec![-1.0, -0.21, -0.5, -0.8],
            ]),
            reference: vec![vec![-0.5, -1.0, -0.1, -1.0], vec![-0.6, -0.6, -1.2, -0.7], vec![-0.9, -0.3, -0.4, -1.0]],
            // Fractional weights too: the mask multiplies once per term.
            masks: vec![vec![1.0, 0.5, 1.0, 0.0], vec![1.0, 1.0, 0.0, 0.0], vec![1.0, 0.25, 1.0, 1.0]],
            rewards: vec![1.0, -0.5, 0.25],
        };
        for kind in LossKind::ALL {
            let c2 = cfg(kind, 0.1);
            let (_, g, _) = c.run(&c2);
            let num = c.numeric(&c2);
            for (a, b) in g.iter().flatten().zip(num.iter().flatten()) {
                assert!((a - b).abs() < 1e-5, "{kind:?}: {g:?} vs {num:?}");
            }
        }
    }

    #[test]
    fn explicit_group_ids_normalize_per_task() {
        let ids: Vec<String> = ["a", "b", "a", "b", "singleton"].map(String::from).to_vec();
        let (a, s) =
            group_advantages(&[1.0, 100.0, 3.0, 104.0, 999.0], None, true, Incomplete::Batch, Some(&ids)).unwrap();
        let want = [-1.0, -1.0, 1.0, 1.0, 0.0];
        assert!(a.iter().zip(want).all(|(x, y)| (x - y).abs() < 1e-6), "{a:?}");
        assert_eq!((s.incomplete_groups, s.scope.as_str()), (1, "group_ids"));
        assert!(group_advantages(&[1.0], None, true, Incomplete::Batch, Some(&ids)).is_err());
    }

    #[test]
    fn flat_groups_are_skipped() {
        let (a, s) = group_advantages(&[1.0; 4], Some(2), true, Incomplete::Batch, None).unwrap();
        assert_eq!(a, vec![0.0; 4]);
        assert_eq!((s.skipped_groups, s.scope.as_str()), (2, "group"));
        // Dr.GRPO does not skip (no std): centered zeros anyway.
        let (_, s) = group_advantages(&[1.0; 4], Some(2), false, Incomplete::Batch, None).unwrap();
        assert_eq!(s.skipped_groups, 0);
    }

    #[test]
    fn incomplete_group_contract() {
        for n in 0..=5usize {
            let rewards: Vec<f64> = (0..n).map(|i| (i * i) as f64).collect();
            for mode in [Incomplete::Batch, Incomplete::Zeros] {
                for scale in [true, false] {
                    let (a, s) = group_advantages(&rewards, Some(3), scale, mode, None).unwrap();
                    assert_eq!(a.len(), n);
                    if n == 0 {
                        assert_eq!(s.incomplete_groups, 0);
                        continue;
                    }
                    let incomplete = n % 3 != 0;
                    assert_eq!(s.incomplete_groups, usize::from(incomplete), "n={n}");
                    let full = n / 3 * 3;
                    if incomplete && mode == Incomplete::Batch {
                        assert_eq!(s.scope, "batch");
                        assert_eq!(a, normalize(&rewards, scale));
                    } else {
                        assert_eq!(s.scope, "group");
                        assert!(a[full..].iter().all(|&x| x == 0.0), "tail not zero: n={n} {a:?}");
                        if full > 0 {
                            assert_eq!(a[..3], normalize(&rewards[..3], scale)[..]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn single_group_matches_batch_normalization() {
        let (a, s) = group_advantages(&[0.0, 1.0, 2.0, 3.0], None, true, Incomplete::Batch, None).unwrap();
        let sd = 1.25f64.sqrt();
        let want = [-1.5 / (sd + 1e-8), -0.5 / (sd + 1e-8), 0.5 / (sd + 1e-8), 1.5 / (sd + 1e-8)];
        assert!(a.iter().zip(want).all(|(x, y)| (x - y).abs() < 1e-12));
        assert_eq!(s.scope, "batch");
        assert_eq!(group_advantages(&[], Some(2), true, Incomplete::Batch, None).unwrap().0, Vec::<f64>::new());
        assert_eq!(group_advantages(&[5.0], None, true, Incomplete::Batch, None).unwrap().0, vec![0.0]);
    }

    #[test]
    fn errors_fail_closed() {
        assert!("ppo".parse::<LossKind>().is_err());
        assert_eq!("drgrpo".parse::<LossKind>().unwrap(), LossKind::DrGrpo);
        let c = exact_surrogate();
        let empty = LossBatch {
            logprobs: &[],
            old: None,
            reference: &[],
            masks: &[],
            rewards: &[],
            group_ids: None,
            advantages: None,
        };
        assert!(policy_loss(&LossConfig::default(), &empty).is_err());
        let bad_adv = LossBatch {
            logprobs: &c.lp,
            old: None,
            reference: &c.reference,
            masks: &c.masks,
            rewards: &c.rewards,
            group_ids: None,
            advantages: Some(&[1.0]),
        };
        assert!(policy_loss(&LossConfig::default(), &bad_adv).is_err());
        let short = vec![vec![0.0; 1], vec![0.0; 2]];
        let bad_shape = LossBatch { reference: &short, ..bad_adv };
        assert!(policy_loss(&LossConfig::default(), &LossBatch { advantages: None, ..bad_shape }).is_err());
    }

    #[test]
    fn offpolicy_window() {
        assert!(!is_offpolicy(0, 0));
        assert!(is_offpolicy(1, 0));
        assert!(is_offpolicy(-1, 3));
        assert!(!is_offpolicy(3, 3));
        assert!(is_offpolicy(4, 3));
    }

    #[test]
    fn sequence_terms_sum_to_the_batch_loss() {
        let c = exact_surrogate();
        for kind in LossKind::ALL {
            let c2 = cfg(kind, 0.05);
            let (l, g, _) = c.run(&c2);
            let (adv, _) = batch_advantages(&c2, &c.rewards, None, None).unwrap();
            let norm = Norm::of(c.masks.iter().map(Vec::as_slice));
            let mut sum = 0.0;
            for i in 0..2 {
                let t = sequence_terms(
                    &c2,
                    &c.lp[i],
                    &c.old.as_ref().unwrap()[i],
                    &c.reference[i],
                    &c.masks[i],
                    adv[i],
                    norm,
                )
                .unwrap();
                sum += t.loss;
                assert_eq!(t.grad, g[i]);
            }
            assert!(close(sum, l));
        }
    }
}
