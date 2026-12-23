//! Placement reward, combat shaping, discounted per-step credit assignment
//! and turn buckets (full port of `reward.py`).
//!
//! Deviation: [`compute_step_rewards`] returns a `Vec<f64>` aligned with
//! `steps` instead of a `{response_id: reward}` dict (ids may repeat).

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Terminal reward for placements 1..=8.
pub const PLACEMENT_REWARDS: [f64; 8] = [1.0, 0.6, 0.35, 0.15, -0.15, -0.35, -0.6, -1.0];

/// Per-decision record collected during a match for credit assignment.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepOutcome {
    pub response_id: String,
    pub turn: u32,
    pub step_idx: usize,
    /// `ActionType::as_str()` of the executed action.
    pub action_type: String,
    pub unspent_gold_at_end_turn: i32,
    /// `dealt - taken` of a combat that this step triggered (0 if none).
    pub combat_hp_delta: i32,
    pub invalid_action: bool,
    pub truncated: bool,
}

/// Reward shaping coefficients (Python keyword defaults).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewardConfig {
    pub gamma: f64,
    pub wasted_gold_coef: f64,
    pub wasted_gold_min_turn: u32,
    pub invalid_action_penalty: f64,
    pub truncation_penalty: f64,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            gamma: 0.95,
            wasted_gold_coef: 0.02,
            wasted_gold_min_turn: 2,
            invalid_action_penalty: 0.15,
            truncation_penalty: 0.2,
        }
    }
}

/// Terminal reward for a placement (`None` → 0).
pub fn placement_reward(placement: Option<u8>) -> Result<f64> {
    match placement {
        None => Ok(0.0),
        Some(p @ 1..=8) => Ok(PLACEMENT_REWARDS[p as usize - 1]),
        Some(p) => Err(Error::InvalidPlacement(p)),
    }
}

/// `clip((dealt - taken) / 15, -0.3, 0.3)`.
pub fn combat_hp_reward(dealt: i32, taken: i32) -> f64 {
    combat_delta_reward(dealt - taken)
}

/// `clip(delta / 15, -0.3, 0.3)`.
pub fn combat_delta_reward(hp_delta: i32) -> f64 {
    (hp_delta as f64 / 15.0).clamp(-0.3, 0.3)
}

/// Discounted per-step rewards: terminal placement × `γ^(n-1-i)`, plus the
/// turn's combat shaping × `γ^(last_step_of_turn - i)` (`turn_combat_deltas`
/// overrides step fields), minus the wasted-gold penalty on END_TURN, minus
/// invalid / truncation penalties; rounded to 6 decimals.
pub fn compute_step_rewards(
    steps: &[StepOutcome],
    placement: Option<u8>,
    turn_combat_deltas: &BTreeMap<u32, i32>,
    config: &RewardConfig,
) -> Result<Vec<f64>> {
    if steps.is_empty() {
        return Ok(Vec::new());
    }
    let gamma = config.gamma;
    if !(gamma > 0.0 && gamma <= 1.0) {
        return Err(Error::InvalidGamma(gamma));
    }
    let terminal = placement_reward(placement)?;
    let n = steps.len();
    let mut last_in_turn: HashMap<u32, usize> = HashMap::new();
    let mut combat: HashMap<u32, i32> = HashMap::new();
    for (idx, step) in steps.iter().enumerate() {
        last_in_turn.insert(step.turn, idx);
        if step.combat_hp_delta != 0 {
            combat.insert(step.turn, step.combat_hp_delta);
        }
    }
    combat.extend(turn_combat_deltas.iter().map(|(&t, &d)| (t, d)));

    Ok(steps
        .iter()
        .enumerate()
        .map(|(idx, step)| {
            let mut r = terminal * gamma.powi((n - 1 - idx) as i32);
            let delta = combat.get(&step.turn).copied().unwrap_or(0);
            if delta != 0 {
                r += combat_delta_reward(delta) * gamma.powi((last_in_turn[&step.turn] - idx) as i32);
            }
            if step.action_type == "END_TURN"
                && step.turn >= config.wasted_gold_min_turn
                && step.unspent_gold_at_end_turn > 0
            {
                r -= config.wasted_gold_coef * step.unspent_gold_at_end_turn.min(10) as f64;
            }
            if step.invalid_action {
                r -= config.invalid_action_penalty;
            }
            if step.truncated {
                r -= config.truncation_penalty;
            }
            (r * 1e6).round() / 1e6
        })
        .collect())
}

/// `early` (T1-4), `mid` (T5-8) or `late` (T9+).
pub fn turn_bucket(turn: u32) -> &'static str {
    match turn {
        0..=4 => "early",
        5..=8 => "mid",
        _ => "late",
    }
}

/// `"{prefix}:{bucket}"` group ids, e.g. `["bg:early", "bg:mid"]`.
pub fn build_turn_group_ids(turns: &[u32], prefix: &str) -> Vec<String> {
    turns.iter().map(|&t| format!("{prefix}:{}", turn_bucket(t))).collect()
}
