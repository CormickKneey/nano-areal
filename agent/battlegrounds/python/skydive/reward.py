from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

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

TIMELY_UPGRADE_MAX_TURN: dict[int, int] = {
    2: 3,
    3: 5,
    4: 7,
    5: 9,
    6: 12,
}

COMBAT_DELTA_MIN = -0.25
COMBAT_DELTA_MAX = 0.15
TEMPO_BONUS_MAX = 0.20
BLUNDER_PENALTY_MIN = -0.45
PROCESS_REWARD_MIN = -0.50
PROCESS_REWARD_MAX = 0.35
TOTAL_REWARD_MIN = -1.5
TOTAL_REWARD_MAX = 1.5


@dataclass
class StepOutcome:
    response_id: str
    turn: int
    step_idx: int
    action_type: str = ""
    unspent_gold_at_end_turn: int = 0
    combat_hp_delta: int = 0
    invalid_action: bool = False
    truncated: bool = False
    state_changed: bool = True
    effective_hp: int | None = None
    tavern_tier: int = 1
    upgrade_cost: int = 0
    gold: int = 0
    board_count: int = 0
    board_stats: int = 0
    playable_hand_minions: int = 0
    has_affordable_shop_buy: bool = False
    min_shop_cost: int | None = None
    can_upgrade_tavern: bool = False


@dataclass(frozen=True)
class StepRewardBreakdown:
    total_reward: float
    terminal_reward: float
    process_reward: float
    combat_delta: float
    tempo_bonus: float
    blunder_penalty: float

    def to_info(self) -> dict[str, float]:
        return {
            "terminal_reward": round(float(self.terminal_reward), 6),
            "process_reward": round(float(self.process_reward), 6),
            "combat_delta": round(float(self.combat_delta), 6),
            "tempo_bonus": round(float(self.tempo_bonus), 6),
            "blunder_penalty": round(float(self.blunder_penalty), 6),
        }


def placement_reward(placement: int | None) -> float:
    if placement is None:
        return 0.0
    if placement not in PLACEMENT_REWARDS:
        raise ValueError(f"Placement must be in 1..8, got {placement!r}")
    return PLACEMENT_REWARDS[placement]


def combat_hp_reward(dealt: int, taken: int) -> float:
    return combat_delta_reward(dealt - taken)


def combat_delta_reward(hp_delta: int) -> float:
    raw = float(hp_delta) / 15.0
    return max(-0.3, min(0.3, raw))


def combat_survival_shaping(hp_delta: int, *, survived_turn: bool = False) -> float:
    if hp_delta > 0:
        raw = 0.05 + 0.01 * float(hp_delta)
    elif hp_delta < 0:
        raw = float(hp_delta) / 40.0
    elif survived_turn:
        raw = 0.04
    else:
        raw = 0.0
    return max(COMBAT_DELTA_MIN, min(COMBAT_DELTA_MAX, raw))


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def extract_board_metrics(state: Any) -> dict[str, Any]:
    hero = _field(state, "hero", None)
    effective_hp: int | None = None
    if hero is not None:
        eff = _field(hero, "effective_hp", None)
        if eff is not None:
            effective_hp = max(0, int(eff))
        else:
            health = max(0, int(_field(hero, "health", 0) or 0))
            armor = max(0, int(_field(hero, "armor", 0) or 0))
            effective_hp = health + armor

    gold = int(_field(state, "gold", 0) or 0)
    tavern_tier = max(1, int(_field(state, "tavern_tier", 1) or 1))
    upgrade_cost = max(0, int(_field(state, "upgrade_cost", 0) or 0))
    board = list(_field(state, "board", None) or [])
    hand = list(_field(state, "hand", None) or [])
    shop = list(_field(state, "shop", None) or [])

    board_count = len(board)
    board_stats = 0
    for minion in board:
        atk = max(0, int(_field(minion, "atk", 0) or 0))
        hp = max(0, int(_field(minion, "health", 0) or 0))
        board_stats += atk + hp

    playable_hand_minions = 0
    for card in hand:
        ctype = str(_field(card, "card_type", "MINION") or "MINION").upper()
        cost = int(_field(card, "cost", 0) or 0)
        if ctype == "MINION" and cost <= gold:
            playable_hand_minions += 1

    min_shop_cost: int | None = None
    if shop and len(hand) < 10:
        costs = []
        for s in shop:
            raw_cost = _field(s, "cost", None)
            costs.append(max(0, int(raw_cost if raw_cost is not None else 3)))
        if costs:
            min_shop_cost = min(costs)

    has_affordable_shop_buy = min_shop_cost is not None and gold >= min_shop_cost
    can_upgrade_tavern = tavern_tier < 6 and upgrade_cost > 0 and gold >= upgrade_cost
    return {
        "effective_hp": effective_hp,
        "tavern_tier": tavern_tier,
        "upgrade_cost": upgrade_cost,
        "gold": gold,
        "board_count": board_count,
        "board_stats": board_stats,
        "playable_hand_minions": playable_hand_minions,
        "has_affordable_shop_buy": has_affordable_shop_buy,
        "min_shop_cost": min_shop_cost,
        "can_upgrade_tavern": can_upgrade_tavern,
    }


def is_premature_sell(
    board_count: int,
    gold: int,
    upgrade_cost: int,
    min_shop_cost: int | None,
) -> bool:
    if board_count >= 7:
        return False
    if upgrade_cost > 0 and gold < upgrade_cost <= gold + 1:
        return False
    if min_shop_cost is not None and gold < min_shop_cost <= gold + 1:
        return False
    return True


def detect_step_blunders(step: StepOutcome) -> list[str]:
    blunders: list[str] = []
    if step.invalid_action:
        blunders.append("invalid_action")
    if step.truncated:
        blunders.append("truncated")
    if not step.state_changed and step.action_type != "END_TURN":
        blunders.append("noop")
    if step.action_type == "END_TURN":
        unspent = max(step.unspent_gold_at_end_turn, step.gold)
        if (
            step.turn >= 2
            and unspent >= 3
            and (step.has_affordable_shop_buy or step.can_upgrade_tavern)
        ):
            blunders.append("unspent_gold")
        if step.playable_hand_minions > 0 and step.board_count < 7:
            blunders.append("unplayed_minion")
    if step.action_type == "SELL" and is_premature_sell(
        step.board_count,
        step.gold,
        step.upgrade_cost,
        step.min_shop_cost,
    ):
        blunders.append("premature_sell")
    return blunders


def compute_step_rewards_with_breakdown(
    steps: list[StepOutcome],
    placement: int | None,
    *,
    gamma: float = 0.95,
    process_reward_weight: float = 0.0,
    turn_combat_deltas: dict[int, int] | None = None,
    wasted_gold_coef: float = 0.02,
    wasted_gold_min_turn: int = 2,
    invalid_action_penalty: float = 0.15,
    truncation_penalty: float = 0.2,
    noop_penalty: float = 0.08,
    final_effective_hp: int | None = None,
    final_board_stats: int | None = None,
    final_tavern_tier: int | None = None,
) -> tuple[dict[str, float], dict[str, StepRewardBreakdown]]:
    if not steps:
        return {}, {}
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if process_reward_weight < 0.0:
        raise ValueError(
            f"process_reward_weight must be >= 0, got {process_reward_weight}"
        )

    terminal = placement_reward(placement)
    n = len(steps)

    turn_indices: dict[int, list[int]] = {}
    for idx, step in enumerate(steps):
        turn_indices.setdefault(step.turn, []).append(idx)

    resolved_combat: dict[int, int] = {}
    for step in steps:
        if step.combat_hp_delta != 0:
            resolved_combat[step.turn] = step.combat_hp_delta
    if turn_combat_deltas:
        resolved_combat.update(turn_combat_deltas)

    if process_reward_weight == 0.0:
        rewards: dict[str, float] = {}
        breakdowns: dict[str, StepRewardBreakdown] = {}
        for idx, step in enumerate(steps):
            term = terminal * (gamma ** (n - 1 - idx))
            r = term

            delta = resolved_combat.get(step.turn, 0)
            if delta != 0:
                indices_in_turn = turn_indices[step.turn]
                pos_from_end = indices_in_turn[-1] - idx
                r += combat_delta_reward(delta) * (gamma**pos_from_end)

            if (
                step.action_type == "END_TURN"
                and step.turn >= wasted_gold_min_turn
                and step.unspent_gold_at_end_turn > 0
            ):
                r -= wasted_gold_coef * float(min(step.unspent_gold_at_end_turn, 10))

            if step.invalid_action:
                r -= invalid_action_penalty
            if step.truncated:
                r -= truncation_penalty
            if not step.state_changed and step.action_type != "END_TURN":
                r -= noop_penalty

            val = round(float(r), 6)
            rewards[step.response_id] = val
            breakdowns[step.response_id] = StepRewardBreakdown(
                total_reward=val,
                terminal_reward=round(float(term), 6),
                process_reward=0.0,
                combat_delta=0.0,
                tempo_bonus=0.0,
                blunder_penalty=0.0,
            )
        return rewards, breakdowns

    ordered_turns = sorted(turn_indices.keys())
    max_turn = ordered_turns[-1]

    def _first_hp(turn_key: int) -> int | None:
        for i in turn_indices[turn_key]:
            if steps[i].effective_hp is not None:
                return steps[i].effective_hp
        return None

    def _last_hp(turn_key: int) -> int | None:
        for i in reversed(turn_indices[turn_key]):
            if steps[i].effective_hp is not None:
                return steps[i].effective_hp
        return None

    turn_combat: dict[int, float] = {}
    for ti, t in enumerate(ordered_turns):
        explicit = resolved_combat.get(t, 0)
        if explicit != 0:
            turn_combat[t] = combat_survival_shaping(explicit, survived_turn=True)
            continue
        hp_curr = _last_hp(t)
        if ti + 1 < len(ordered_turns):
            hp_next = _first_hp(ordered_turns[ti + 1])
            if hp_curr is not None and hp_next is not None:
                turn_combat[t] = combat_survival_shaping(
                    hp_next - hp_curr, survived_turn=True
                )
            else:
                turn_combat[t] = 0.0
        elif final_effective_hp is not None and hp_curr is not None:
            turn_combat[t] = combat_survival_shaping(
                final_effective_hp - hp_curr,
                survived_turn=(placement is not None and placement <= 4),
            )
        else:
            turn_combat[t] = 0.0

    turn_tempo: dict[int, float] = {}
    awarded_tiers: set[int] = set()
    prev_end_stats: int | None = None
    prev_end_tier: int | None = None
    for ti, t in enumerate(ordered_turns):
        t_steps = [steps[i] for i in turn_indices[t]]
        start_tier = (
            prev_end_tier if prev_end_tier is not None else t_steps[0].tavern_tier
        )
        next_start_tier: int | None = None
        if ti + 1 < len(ordered_turns):
            next_start_tier = steps[turn_indices[ordered_turns[ti + 1]][0]].tavern_tier
        elif final_tavern_tier is not None:
            next_start_tier = final_tavern_tier

        end_tier = max(s.tavern_tier for s in t_steps)
        if next_start_tier is not None:
            end_tier = max(end_tier, next_start_tier)
        for s in t_steps:
            if s.action_type == "UPGRADE" and not s.invalid_action and s.state_changed:
                end_tier = max(end_tier, min(6, s.tavern_tier + 1))

        tier_bonus = 0.0
        for tier in range(max(2, start_tier + 1), min(6, end_tier) + 1):
            if tier not in awarded_tiers:
                awarded_tiers.add(tier)
                max_timely = TIMELY_UPGRADE_MAX_TURN.get(tier, 12)
                tier_bonus += 0.12 if t <= max_timely else 0.05

        start_stats = (
            prev_end_stats if prev_end_stats is not None else t_steps[0].board_stats
        )
        if ti + 1 < len(ordered_turns):
            end_stats = steps[turn_indices[ordered_turns[ti + 1]][0]].board_stats
        elif final_board_stats is not None:
            end_stats = final_board_stats
        else:
            end_stats = max(s.board_stats for s in t_steps)

        stat_gain = max(0, end_stats - start_stats)
        stat_bonus = min(0.08, float(stat_gain) / 60.0)
        turn_tempo[t] = max(0.0, min(TEMPO_BONUS_MAX, tier_bonus + stat_bonus))
        prev_end_stats = end_stats
        prev_end_tier = max(start_tier, end_tier)

    rewards = {}
    breakdowns = {}
    for step in steps:
        t_rem = max(0, max_turn - step.turn)
        term = terminal * (gamma**t_rem)
        cd = turn_combat[step.turn]
        tb = turn_tempo[step.turn]

        blunders = detect_step_blunders(step)
        bp = 0.0
        for b in blunders:
            if b == "unspent_gold":
                bp -= 0.12
            elif b == "unplayed_minion":
                bp -= 0.15
            elif b == "premature_sell":
                bp -= 0.10
            elif b == "invalid_action":
                bp -= invalid_action_penalty
            elif b == "truncated":
                bp -= truncation_penalty
            elif b == "noop":
                bp -= noop_penalty
        bp = max(BLUNDER_PENALTY_MIN, min(0.0, bp))

        proc = max(PROCESS_REWARD_MIN, min(PROCESS_REWARD_MAX, cd + tb + bp))
        total = max(
            TOTAL_REWARD_MIN,
            min(TOTAL_REWARD_MAX, term + process_reward_weight * proc),
        )
        val = round(float(total), 6)
        rewards[step.response_id] = val
        breakdowns[step.response_id] = StepRewardBreakdown(
            total_reward=val,
            terminal_reward=round(float(term), 6),
            process_reward=round(float(proc), 6),
            combat_delta=round(float(cd), 6),
            tempo_bonus=round(float(tb), 6),
            blunder_penalty=round(float(bp), 6),
        )
    return rewards, breakdowns


def compute_step_rewards(
    steps: list[StepOutcome],
    placement: int | None,
    *,
    gamma: float = 0.95,
    process_reward_weight: float = 0.0,
    turn_combat_deltas: dict[int, int] | None = None,
    wasted_gold_coef: float = 0.02,
    wasted_gold_min_turn: int = 2,
    invalid_action_penalty: float = 0.15,
    truncation_penalty: float = 0.2,
    noop_penalty: float = 0.08,
    final_effective_hp: int | None = None,
    final_board_stats: int | None = None,
    final_tavern_tier: int | None = None,
) -> dict[str, float]:
    rewards, _ = compute_step_rewards_with_breakdown(
        steps,
        placement,
        gamma=gamma,
        process_reward_weight=process_reward_weight,
        turn_combat_deltas=turn_combat_deltas,
        wasted_gold_coef=wasted_gold_coef,
        wasted_gold_min_turn=wasted_gold_min_turn,
        invalid_action_penalty=invalid_action_penalty,
        truncation_penalty=truncation_penalty,
        noop_penalty=noop_penalty,
        final_effective_hp=final_effective_hp,
        final_board_stats=final_board_stats,
        final_tavern_tier=final_tavern_tier,
    )
    return rewards


def turn_bucket(turn: int) -> str:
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
    return [f"{prefix}:{turn_bucket(t)}" for t in turns]


class JepaGaeResult(NamedTuple):
    returns: list[float]
    advantages: list[float]
    td_errors: list[float]


def compute_jepa_gae_returns(
    turn_rewards: Sequence[float],
    turn_values: Sequence[float],
    terminal_reward: float,
    *,
    gamma: float = 0.95,
    gae_lambda: float = 0.95,
) -> JepaGaeResult:
    if len(turn_rewards) != len(turn_values):
        raise ValueError(
            f"turn_rewards len {len(turn_rewards)} != "
            f"turn_values len {len(turn_values)}"
        )
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if not 0.0 <= gae_lambda <= 1.0:
        raise ValueError(f"gae_lambda must be in [0, 1], got {gae_lambda}")
    n = len(turn_rewards)
    if n == 0:
        return JepaGaeResult(returns=[], advantages=[], td_errors=[])
    term = float(terminal_reward) if math.isfinite(terminal_reward) else 0.0
    rewards = [float(r) if math.isfinite(r) else 0.0 for r in turn_rewards]
    values = [float(v) if math.isfinite(v) else 0.0 for v in turn_values]

    deltas = [0.0] * n
    for t in range(n):
        if t + 1 < n:
            deltas[t] = rewards[t] + gamma * values[t + 1] - values[t]
        else:
            deltas[t] = rewards[t] + term - values[t]

    advantages = [0.0] * n
    returns = [0.0] * n
    gae = 0.0
    for t in range(n - 1, -1, -1):
        gae = deltas[t] + gamma * gae_lambda * gae
        advantages[t] = round(float(gae), 6)
        returns[t] = round(float(gae + values[t]), 6)
        deltas[t] = round(float(deltas[t]), 6)
    return JepaGaeResult(returns=returns, advantages=advantages, td_errors=deltas)


def blend_jepa_gae_rewards(
    base_rewards: Mapping[str, float],
    response_ids: Sequence[str],
    step_values: Sequence[float | None],
    *,
    terminal_reward: float,
    step_process_rewards: Sequence[float] | None = None,
    gamma: float = 0.95,
    gae_lambda: float = 0.95,
    jepa_gae_weight: float = 0.5,
    base_info: Mapping[str, Mapping[str, float]] | None = None,
    extra_telemetry: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    weight = max(0.0, min(1.0, float(jepa_gae_weight)))
    out_rewards: dict[str, float] = {str(k): float(v) for k, v in base_rewards.items()}
    out_info: dict[str, dict[str, float]] = {
        str(k): dict(v) for k, v in (base_info or {}).items()
    }
    if not response_ids:
        return out_rewards, out_info

    valid_indices = [
        i
        for i, v in enumerate(step_values)
        if v is not None and math.isfinite(float(v))
    ]
    if valid_indices and weight > 0.0:
        seq_vals = [float(step_values[i]) for i in valid_indices]
        if step_process_rewards is not None and len(step_process_rewards) == len(
            response_ids
        ):
            seq_proc = [float(step_process_rewards[i]) for i in valid_indices]
        else:
            seq_proc = [0.0 for _ in valid_indices]
        gae_res = compute_jepa_gae_returns(
            seq_proc,
            seq_vals,
            terminal_reward,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        v_mean = sum(seq_vals) / len(seq_vals)
        td_abs_mean = sum(abs(d) for d in gae_res.td_errors) / len(gae_res.td_errors)
        for pos, idx in enumerate(valid_indices):
            rid = str(response_ids[idx])
            base_r = out_rewards.get(rid, 0.0)
            blended = (1.0 - weight) * base_r + weight * gae_res.returns[pos]
            blended = max(TOTAL_REWARD_MIN, min(TOTAL_REWARD_MAX, blended))
            out_rewards[rid] = round(float(blended), 6)
            info = out_info.setdefault(rid, {})
            info["jepa_v"] = round(float(seq_vals[pos]), 6)
            info["jepa_td_err"] = round(float(gae_res.td_errors[pos]), 6)
            info["jepa_gae_adv"] = round(float(gae_res.advantages[pos]), 6)
            info["jepa_gae_return"] = round(float(gae_res.returns[pos]), 6)
            info["jepa_v_mean"] = round(float(v_mean), 6)
            info["jepa_td_err_mean"] = round(float(td_abs_mean), 6)

    if extra_telemetry:
        clean_extra = {
            str(k): round(float(v), 6)
            for k, v in extra_telemetry.items()
            if math.isfinite(float(v))
        }
        if clean_extra:
            for rid in response_ids:
                info = out_info.setdefault(str(rid), {})
                info.update(clean_extra)

    return out_rewards, out_info
