from __future__ import annotations

import pytest

from skydive.reward import (
    PLACEMENT_REWARDS,
    StepOutcome,
    build_turn_group_ids,
    combat_delta_reward,
    combat_hp_reward,
    compute_step_rewards,
    placement_reward,
    turn_bucket,
)


def test_placement_rewards_table_is_exact_and_strictly_decreasing():
    assert PLACEMENT_REWARDS == {
        1: 1.0,
        2: 0.6,
        3: 0.35,
        4: 0.15,
        5: -0.15,
        6: -0.35,
        7: -0.6,
        8: -1.0,
    }
    values = [PLACEMENT_REWARDS[p] for p in range(1, 9)]
    assert values == sorted(values, reverse=True)
    for p in range(1, 5):
        assert PLACEMENT_REWARDS[p] == pytest.approx(-PLACEMENT_REWARDS[9 - p])


@pytest.mark.parametrize(
    ("placement", "expected"),
    [(1, 1.0), (4, 0.15), (5, -0.15), (8, -1.0), (None, 0.0)],
)
def test_placement_reward_maps_domain_to_table(placement, expected):
    assert placement_reward(placement) == expected


@pytest.mark.parametrize("placement", [0, 9, -1, 100])
def test_placement_reward_rejects_out_of_range(placement):
    with pytest.raises(ValueError, match="1..8"):
        placement_reward(placement)


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        (0, 0.0),
        (3, 0.2),
        (-3, -0.2),
        (4, 4 / 15),
        (4.5, 0.3),
        (15, 0.3),
        (-15, -0.3),
        (1000, 0.3),
        (-1000, -0.3),
    ],
)
def test_combat_delta_reward_is_linear_and_clamped(delta, expected):
    assert combat_delta_reward(delta) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("dealt", "taken", "expected"),
    [(30, 0, 0.3), (0, 30, -0.3), (9, 3, 0.3), (6, 3, 3 / 15), (5, 5, 0.0)],
)
def test_combat_hp_reward_uses_dealt_minus_taken(dealt, taken, expected):
    assert combat_hp_reward(dealt, taken) == pytest.approx(expected)


def test_compute_step_rewards_empty_steps_yield_empty_mapping():
    assert compute_step_rewards([], placement=1) == {}
    assert compute_step_rewards([], placement=1, gamma=5.0) == {}


@pytest.mark.parametrize("gamma", [0.0, -0.5, 1.0001, 2.0])
def test_compute_step_rewards_rejects_gamma_outside_unit_interval(gamma):
    steps = [StepOutcome("r", turn=1, step_idx=0)]
    with pytest.raises(ValueError, match="gamma"):
        compute_step_rewards(steps, placement=1, gamma=gamma)


def test_compute_step_rewards_rejects_invalid_placement():
    steps = [StepOutcome("r", turn=1, step_idx=0)]
    with pytest.raises(ValueError):
        compute_step_rewards(steps, placement=9)


def test_compute_step_rewards_reference_trajectory():
    steps = [
        StepOutcome("r1", turn=1, step_idx=0, action_type="BUY"),
        StepOutcome(
            "r2", turn=2, step_idx=1, action_type="END_TURN", unspent_gold_at_end_turn=3
        ),
        StepOutcome("r3", turn=6, step_idx=2, action_type="PLAY", truncated=True),
        StepOutcome("r4", turn=10, step_idx=3, action_type="END_TURN"),
    ]
    rewards = compute_step_rewards(
        steps, placement=1, gamma=0.9, turn_combat_deltas={1: 15, 2: -15}
    )
    assert list(rewards) == ["r1", "r2", "r3", "r4"]
    assert rewards["r4"] == pytest.approx(1.0)
    assert rewards["r1"] == pytest.approx(0.9**3 + 0.3, abs=1e-5)
    assert rewards["r2"] == pytest.approx(0.9**2 - 0.3 - 0.06, abs=1e-5)
    assert rewards["r3"] == pytest.approx(0.9 - 0.2, abs=1e-5)


@pytest.mark.parametrize("placement", [1, 2, 3, 4, 5, 6, 7, 8, None])
def test_compute_step_rewards_terminal_is_discounted_from_last_step(placement):
    steps = [StepOutcome(f"r{i}", turn=1, step_idx=i) for i in range(4)]
    rewards = compute_step_rewards(steps, placement=placement, gamma=0.5)
    terminal = placement_reward(placement)
    for i in range(4):
        assert rewards[f"r{i}"] == pytest.approx(terminal * 0.5 ** (3 - i))


def test_compute_step_rewards_win_dominates_placement():
    steps = [StepOutcome(f"r{i}", turn=i + 1, step_idx=i) for i in range(5)]
    by_placement = {
        p: compute_step_rewards(steps, placement=p, gamma=0.95) for p in range(1, 9)
    }
    for rid in by_placement[1]:
        ordered = [by_placement[p][rid] for p in range(1, 9)]
        assert ordered == sorted(ordered, reverse=True)
    assert by_placement[1]["r4"] == 1.0
    assert by_placement[8]["r4"] == -1.0


def test_compute_step_rewards_combat_delta_credited_within_its_turn():
    steps = [
        StepOutcome("a", turn=3, step_idx=0),
        StepOutcome("b", turn=3, step_idx=1),
        StepOutcome("c", turn=3, step_idx=2),
        StepOutcome("d", turn=4, step_idx=3),
    ]
    rewards = compute_step_rewards(
        steps, placement=None, gamma=0.5, turn_combat_deltas={3: 3}
    )
    assert rewards["c"] == pytest.approx(0.2)
    assert rewards["b"] == pytest.approx(0.1)
    assert rewards["a"] == pytest.approx(0.05)
    assert rewards["d"] == 0.0


def test_compute_step_rewards_step_combat_delta_used_and_explicit_mapping_overrides():
    steps = [
        StepOutcome("a", turn=1, step_idx=0, combat_hp_delta=6),
        StepOutcome("b", turn=2, step_idx=1, combat_hp_delta=-6),
    ]
    from_steps = compute_step_rewards(steps, placement=None, gamma=1.0)
    assert from_steps == {"a": pytest.approx(0.3), "b": pytest.approx(-0.3)}
    overridden = compute_step_rewards(
        steps, placement=None, gamma=1.0, turn_combat_deltas={2: 3}
    )
    assert overridden == {"a": pytest.approx(0.3), "b": pytest.approx(0.2)}


@pytest.mark.parametrize(
    ("action_type", "turn", "gold", "expected"),
    [
        ("END_TURN", 2, 3, -0.06),
        ("END_TURN", 5, 10, -0.2),
        ("END_TURN", 5, 25, -0.2),
        ("END_TURN", 1, 5, 0.0),
        ("END_TURN", 5, 0, 0.0),
        ("BUY", 5, 5, 0.0),
    ],
)
def test_compute_step_rewards_wasted_gold_penalty_only_on_end_turn_after_min_turn(
    action_type, turn, gold, expected
):
    steps = [
        StepOutcome(
            "x",
            turn=turn,
            step_idx=0,
            action_type=action_type,
            unspent_gold_at_end_turn=gold,
        )
    ]
    assert compute_step_rewards(steps, placement=None)["x"] == pytest.approx(expected)


def test_compute_step_rewards_penalty_coefficients_are_configurable():
    steps = [
        StepOutcome(
            "x",
            turn=3,
            step_idx=0,
            action_type="END_TURN",
            unspent_gold_at_end_turn=4,
            invalid_action=True,
            truncated=True,
        )
    ]
    default = compute_step_rewards(steps, placement=None)["x"]
    assert default == pytest.approx(-0.08 - 0.15 - 0.2)
    custom = compute_step_rewards(
        steps,
        placement=None,
        wasted_gold_coef=0.1,
        wasted_gold_min_turn=4,
        invalid_action_penalty=1.0,
        truncation_penalty=0.5,
    )["x"]
    assert custom == pytest.approx(-1.5)


def test_compute_step_rewards_rounds_to_six_decimals():
    steps = [StepOutcome(f"r{i}", turn=1, step_idx=i) for i in range(3)]
    rewards = compute_step_rewards(steps, placement=3, gamma=0.3333333)
    for value in rewards.values():
        assert value == round(value, 6)


@pytest.mark.parametrize(
    ("turn", "bucket"),
    [(0, "early"), (1, "early"), (4, "early"), (5, "mid"), (8, "mid"), (9, "late")],
)
def test_turn_bucket_boundaries(turn, bucket):
    assert turn_bucket(turn) == bucket


def test_build_turn_group_ids_prefixes_bucket_per_turn():
    assert build_turn_group_ids([1, 4, 5, 8, 9, 12]) == [
        "bg:early",
        "bg:early",
        "bg:mid",
        "bg:mid",
        "bg:late",
        "bg:late",
    ]
    assert build_turn_group_ids([3, 20], prefix="x") == ["x:early", "x:late"]
    assert build_turn_group_ids([]) == []


def test_state_changed_false_applies_noop_penalty():
    s_ok = StepOutcome(
        response_id="r1", turn=2, step_idx=0, action_type="BUY", state_changed=True
    )
    s_noop = StepOutcome(
        response_id="r2", turn=2, step_idx=1, action_type="BUY", state_changed=False
    )
    rewards = compute_step_rewards(
        [s_ok, s_noop], placement=4, gamma=1.0, noop_penalty=0.1
    )
    assert rewards["r2"] < rewards["r1"]
    assert pytest.approx(rewards["r1"] - rewards["r2"], abs=1e-6) == 0.1
