"""Battlegrounds reward shaping, credit assignment, and turn-bucket group IDs."""

from __future__ import annotations

from dataclasses import dataclass

# Exact placement terminal reward table
PLACEMENT_REWARDS: dict[int, float] = {
    1: 1.0,
    2: 0.6,
    3: 0.35,
    4: 0.15,
    5: -0.15,
    6: -0.35,
    7: -0.6,
    8: -1.0,
}


@dataclass
class StepOutcome:
    """Per-decision record collected during a match for credit assignment."""

    response_id: str
    turn: int
    step_idx: int
    action_type: str = ""
    unspent_gold_at_end_turn: int = 0
    combat_hp_delta: int = 0
    invalid_action: bool = False
    truncated: bool = False


def placement_reward(placement: int | None) -> float:
    """Return terminal scalar reward for Battlegrounds placement 1..8."""
    if placement is None:
        return 0.0
    if placement not in PLACEMENT_REWARDS:
        raise ValueError(f"Placement must be in 1..8, got {placement!r}")
    return PLACEMENT_REWARDS[placement]


def combat_hp_reward(dealt: int, taken: int) -> float:
    """Intermediate combat HP delta shaping: clip((dealt - taken) / 15, -0.3, +0.3)."""
    return combat_delta_reward(dealt - taken)


def combat_delta_reward(hp_delta: int) -> float:
    """Clip normalized combat HP delta to [-0.3, +0.3]."""
    raw = float(hp_delta) / 15.0
    return max(-0.3, min(0.3, raw))


def compute_step_rewards(
    steps: list[StepOutcome],
    placement: int | None,
    *,
    gamma: float = 0.95,
    turn_combat_deltas: dict[int, int] | None = None,
    wasted_gold_coef: float = 0.02,
    wasted_gold_min_turn: int = 2,
    invalid_action_penalty: float = 0.15,
    truncation_penalty: float = 0.2,
) -> dict[str, float]:
    """Compute discounted per-step rewards `{response_id: float}` for a full match.

    Combines:
    - Terminal placement reward discounted backward across the episode (`gamma^(N-1-i)`)
    - Intermediate combat HP delta shaping `clip((dealt - taken)/15, -0.3, +0.3)`
      attributed to all steps in that turn (discounted within the turn)
    - Wasted-gold penalty on `END_TURN` when unspent gold remains on turn >= min_turn
    - Invalid action and truncation penalties
    """
    if not steps:
        return {}
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")

    terminal = placement_reward(placement)
    n = len(steps)

    # Group indices by turn so combat shaping is discounted across steps in that turn
    turn_indices: dict[int, list[int]] = {}
    for idx, step in enumerate(steps):
        turn_indices.setdefault(step.turn, []).append(idx)

    # Resolve combat delta per turn (explicit map overrides step-level field if present)
    resolved_combat: dict[int, int] = {}
    for step in steps:
        if step.combat_hp_delta != 0:
            resolved_combat[step.turn] = step.combat_hp_delta
    if turn_combat_deltas:
        resolved_combat.update(turn_combat_deltas)

    rewards: dict[str, float] = {}
    for idx, step in enumerate(steps):
        # 1. Discounted terminal outcome
        r = terminal * (gamma ** (n - 1 - idx))

        # 2. Turn-level combat shaping
        delta = resolved_combat.get(step.turn, 0)
        if delta != 0:
            indices_in_turn = turn_indices[step.turn]
            pos_from_end = indices_in_turn[-1] - idx
            r += combat_delta_reward(delta) * (gamma**pos_from_end)

        # 3. Wasted-gold penalty on END_TURN
        if (
            step.action_type == "END_TURN"
            and step.turn >= wasted_gold_min_turn
            and step.unspent_gold_at_end_turn > 0
        ):
            r -= wasted_gold_coef * float(min(step.unspent_gold_at_end_turn, 10))

        # 4. Invalid action & truncation penalties
        if step.invalid_action:
            r -= invalid_action_penalty
        if step.truncated:
            r -= truncation_penalty

        rewards[step.response_id] = round(float(r), 6)

    return rewards


def turn_bucket(turn: int) -> str:
    """Bucket Battlegrounds turns into early (T1-4), mid (T5-8), or late (T9+)."""
    if turn <= 4:
        return "early"
    if turn <= 8:
        return "mid"
    return "late"


def build_turn_group_ids(
    turns: list[int],
    *,
    prefix: str = "bg",
) -> list[str]:
    """Build turn-bucket `group_ids` compatible with `nano_areal.archon.losses`.

    Examples: `["bg:early", "bg:mid", "bg:late"]`.
    """
    return [f"{prefix}:{turn_bucket(t)}" for t in turns]
