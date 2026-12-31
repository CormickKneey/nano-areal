from __future__ import annotations

import pytest

from skydive.power_log import (
    BattlegroundsState,
    HandCardState,
    HeroState,
    MinionState,
)
from skydive.reward import (
    BLUNDER_PENALTY_MIN,
    COMBAT_DELTA_MAX,
    COMBAT_DELTA_MIN,
    PLACEMENT_REWARDS,
    PROCESS_REWARD_MAX,
    PROCESS_REWARD_MIN,
    TEMPO_BONUS_MAX,
    TOTAL_REWARD_MAX,
    TOTAL_REWARD_MIN,
    StepOutcome,
    blend_jepa_gae_rewards,
    build_turn_group_ids,
    combat_delta_reward,
    combat_hp_reward,
    combat_survival_shaping,
    compute_jepa_gae_returns,
    compute_step_rewards,
    compute_step_rewards_with_breakdown,
    detect_step_blunders,
    extract_board_metrics,
    is_premature_sell,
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


def test_process_reward_weight_zero_is_identical_to_legacy():
    steps = [
        StepOutcome(
            "r1",
            turn=2,
            step_idx=0,
            action_type="BUY",
            effective_hp=30,
            tavern_tier=1,
            gold=4,
            board_count=1,
            board_stats=4,
        ),
        StepOutcome(
            "r2",
            turn=2,
            step_idx=1,
            action_type="END_TURN",
            unspent_gold_at_end_turn=4,
            effective_hp=30,
            tavern_tier=1,
            gold=4,
            board_count=1,
            board_stats=4,
            playable_hand_minions=1,
            has_affordable_shop_buy=True,
        ),
        StepOutcome(
            "r3",
            turn=3,
            step_idx=2,
            action_type="UPGRADE",
            effective_hp=25,
            tavern_tier=2,
            gold=5,
            board_count=2,
            board_stats=10,
        ),
    ]
    legacy = compute_step_rewards(
        steps, placement=3, gamma=1.0, turn_combat_deltas={2: -5}
    )
    rewards, breakdowns = compute_step_rewards_with_breakdown(
        steps,
        placement=3,
        gamma=1.0,
        process_reward_weight=0.0,
        turn_combat_deltas={2: -5},
    )
    assert rewards == legacy
    for rid, bd in breakdowns.items():
        assert bd.process_reward == 0.0
        assert bd.combat_delta == 0.0
        assert bd.tempo_bonus == 0.0
        assert bd.blunder_penalty == 0.0
        assert bd.total_reward == rewards[rid]


def test_process_reward_combat_survival_shaping_is_bounded():
    assert combat_survival_shaping(20) == pytest.approx(COMBAT_DELTA_MAX)
    assert combat_survival_shaping(-40) == pytest.approx(COMBAT_DELTA_MIN)
    assert combat_survival_shaping(0, survived_turn=True) == pytest.approx(0.04)
    assert combat_survival_shaping(0, survived_turn=False) == 0.0
    assert (
        COMBAT_DELTA_MIN
        < combat_survival_shaping(-6)
        < 0.0
        < combat_survival_shaping(5)
        < COMBAT_DELTA_MAX
    )

    steps = [
        StepOutcome("t1", turn=1, step_idx=0, action_type="END_TURN", effective_hp=30),
        StepOutcome("t2", turn=2, step_idx=1, action_type="END_TURN", effective_hp=30),
        StepOutcome("t3", turn=3, step_idx=2, action_type="END_TURN", effective_hp=18),
    ]
    _, breakdowns = compute_step_rewards_with_breakdown(
        steps, placement=4, gamma=0.95, process_reward_weight=0.35
    )
    assert breakdowns["t1"].combat_delta == pytest.approx(0.04)
    assert breakdowns["t2"].combat_delta == pytest.approx(COMBAT_DELTA_MIN)
    assert breakdowns["t2"].combat_delta < breakdowns["t1"].combat_delta


def test_process_reward_timely_tempo_and_no_farming_cap():
    steps = [
        StepOutcome(
            "t2_up",
            turn=2,
            step_idx=0,
            action_type="UPGRADE",
            effective_hp=30,
            tavern_tier=1,
            gold=4,
            board_count=1,
            board_stats=4,
        ),
        StepOutcome(
            "t3_grow",
            turn=3,
            step_idx=1,
            action_type="PLAY",
            effective_hp=30,
            tavern_tier=2,
            gold=5,
            board_count=3,
            board_stats=24,
        ),
        StepOutcome(
            "t3_again",
            turn=3,
            step_idx=2,
            action_type="END_TURN",
            effective_hp=30,
            tavern_tier=2,
            gold=0,
            board_count=3,
            board_stats=40,
        ),
        StepOutcome(
            "t4_next",
            turn=4,
            step_idx=3,
            action_type="END_TURN",
            effective_hp=30,
            tavern_tier=2,
            gold=0,
            board_count=3,
            board_stats=100,
        ),
    ]
    _, bds = compute_step_rewards_with_breakdown(
        steps, placement=2, gamma=0.95, process_reward_weight=0.35
    )
    assert bds["t2_up"].tempo_bonus == pytest.approx(TEMPO_BONUS_MAX)
    assert 0.0 < bds["t3_grow"].tempo_bonus <= 0.08
    for bd in bds.values():
        assert 0.0 <= bd.tempo_bonus <= TEMPO_BONUS_MAX


def test_process_reward_blunder_penalties_and_premature_sell():
    assert is_premature_sell(board_count=3, gold=3, upgrade_cost=7, min_shop_cost=3)
    assert not is_premature_sell(board_count=7, gold=3, upgrade_cost=7, min_shop_cost=3)
    assert not is_premature_sell(board_count=3, gold=4, upgrade_cost=5, min_shop_cost=3)
    assert not is_premature_sell(board_count=3, gold=2, upgrade_cost=7, min_shop_cost=3)

    s_unspent = StepOutcome(
        "u",
        turn=3,
        step_idx=0,
        action_type="END_TURN",
        unspent_gold_at_end_turn=4,
        gold=4,
        board_count=2,
        has_affordable_shop_buy=True,
    )
    s_unplayed = StepOutcome(
        "h",
        turn=3,
        step_idx=1,
        action_type="END_TURN",
        gold=0,
        board_count=2,
        playable_hand_minions=1,
    )
    s_sell = StepOutcome(
        "s",
        turn=3,
        step_idx=2,
        action_type="SELL",
        gold=3,
        board_count=3,
        upgrade_cost=7,
        min_shop_cost=3,
    )
    s_good_sell = StepOutcome(
        "g",
        turn=3,
        step_idx=3,
        action_type="SELL",
        gold=4,
        board_count=3,
        upgrade_cost=5,
        min_shop_cost=3,
    )
    s_extreme = StepOutcome(
        "e",
        turn=3,
        step_idx=4,
        action_type="END_TURN",
        unspent_gold_at_end_turn=6,
        gold=6,
        board_count=2,
        playable_hand_minions=2,
        has_affordable_shop_buy=True,
        invalid_action=True,
        truncated=True,
    )
    assert "unspent_gold" in detect_step_blunders(s_unspent)
    assert "unplayed_minion" in detect_step_blunders(s_unplayed)
    assert "premature_sell" in detect_step_blunders(s_sell)
    assert detect_step_blunders(s_good_sell) == []

    rewards, bds = compute_step_rewards_with_breakdown(
        [s_unspent, s_unplayed, s_sell, s_good_sell, s_extreme],
        placement=5,
        gamma=0.95,
        process_reward_weight=0.35,
    )
    assert bds["u"].blunder_penalty == pytest.approx(-0.12)
    assert bds["h"].blunder_penalty == pytest.approx(-0.15)
    assert bds["s"].blunder_penalty == pytest.approx(-0.10)
    assert bds["g"].blunder_penalty == 0.0
    assert bds["e"].blunder_penalty == pytest.approx(BLUNDER_PENALTY_MIN)
    for rid, bd in bds.items():
        assert PROCESS_REWARD_MIN <= bd.process_reward <= PROCESS_REWARD_MAX
        assert TOTAL_REWARD_MIN <= rewards[rid] <= TOTAL_REWARD_MAX


def test_process_reward_turn_discounting_and_info_metadata_and_clamping():
    steps = [
        StepOutcome("early", turn=1, step_idx=0, action_type="BUY", effective_hp=30),
        StepOutcome("mid", turn=5, step_idx=1, action_type="BUY", effective_hp=30),
        StepOutcome(
            "late", turn=10, step_idx=2, action_type="END_TURN", effective_hp=30
        ),
    ]
    rewards, bds = compute_step_rewards_with_breakdown(
        steps, placement=1, gamma=0.95, process_reward_weight=0.35
    )
    assert bds["early"].terminal_reward == pytest.approx(1.0 * 0.95**9, abs=1e-5)
    assert bds["mid"].terminal_reward == pytest.approx(1.0 * 0.95**5, abs=1e-5)
    assert bds["late"].terminal_reward == pytest.approx(1.0)
    assert set(bds["late"].to_info().keys()) == {
        "terminal_reward",
        "process_reward",
        "combat_delta",
        "tempo_bonus",
        "blunder_penalty",
    }

    extreme_rewards, _ = compute_step_rewards_with_breakdown(
        steps, placement=1, gamma=1.0, process_reward_weight=10.0
    )
    assert all(
        TOTAL_REWARD_MIN <= v <= TOTAL_REWARD_MAX for v in extreme_rewards.values()
    )
    assert rewards["late"] <= TOTAL_REWARD_MAX


def test_extract_board_metrics_handles_state_and_dict():
    state = BattlegroundsState(
        turn=4,
        phase="recruiting",
        hero=HeroState(
            entity_id=1, card_id="H", name="Hero", health=22, max_health=30, armor=5
        ),
        gold=5,
        max_gold=6,
        tavern_tier=2,
        upgrade_cost=5,
        board=[
            MinionState(
                entity_id=2,
                card_id="M1",
                name="M1",
                position=1,
                atk=3,
                health=4,
                max_health=4,
            )
        ],
        hand=[
            HandCardState(
                entity_id=3,
                card_id="M2",
                name="M2",
                position=1,
                card_type="MINION",
                cost=0,
                atk=2,
                health=2,
            )
        ],
        shop=[
            MinionState(
                entity_id=4,
                card_id="S1",
                name="S1",
                position=1,
                atk=2,
                health=3,
                max_health=3,
                cost=3,
            )
        ],
    )
    from_obj = extract_board_metrics(state)
    from_dict = extract_board_metrics(state.snapshot())
    assert from_obj == from_dict
    assert from_obj["effective_hp"] == 27
    assert from_obj["board_stats"] == 7
    assert from_obj["playable_hand_minions"] == 1
    assert from_obj["has_affordable_shop_buy"] is True
    assert from_obj["can_upgrade_tavern"] is True


def test_compute_jepa_gae_returns_exact_td_and_gae_boundaries():
    empty = compute_jepa_gae_returns([], [], terminal_reward=1.0)
    assert empty.returns == [] and empty.advantages == [] and empty.td_errors == []

    res_td0 = compute_jepa_gae_returns(
        [0.1, 0.0, -0.05],
        [0.2, 0.4, 0.5],
        terminal_reward=1.0,
        gamma=0.95,
        gae_lambda=0.0,
    )
    assert res_td0.td_errors[0] == pytest.approx(0.1 + 0.95 * 0.4 - 0.2, abs=1e-5)
    assert res_td0.td_errors[1] == pytest.approx(0.0 + 0.95 * 0.5 - 0.4, abs=1e-5)
    assert res_td0.td_errors[2] == pytest.approx(-0.05 + 1.0 - 0.5, abs=1e-5)
    assert res_td0.advantages == res_td0.td_errors
    assert res_td0.returns[2] == pytest.approx(0.95, abs=1e-5)

    res_mc = compute_jepa_gae_returns(
        [0.0, 0.0, 0.0],
        [0.2, 0.4, 0.5],
        terminal_reward=1.0,
        gamma=0.95,
        gae_lambda=1.0,
    )
    assert res_mc.returns[2] == pytest.approx(1.0, abs=1e-5)
    assert res_mc.returns[1] == pytest.approx(0.95, abs=1e-5)
    assert res_mc.returns[0] == pytest.approx(0.95 * 0.95, abs=1e-5)

    with pytest.raises(ValueError):
        compute_jepa_gae_returns([0.1], [0.2, 0.3], terminal_reward=0.0)
    with pytest.raises(ValueError):
        compute_jepa_gae_returns([0.1], [0.2], terminal_reward=0.0, gamma=0.0)
    with pytest.raises(ValueError):
        compute_jepa_gae_returns([0.1], [0.2], terminal_reward=0.0, gae_lambda=1.5)


def test_blend_jepa_gae_rewards_weight_zero_and_telemetry_propagation():
    base = {"r1": 0.4, "r2": 0.6}
    r_zero, info_zero = blend_jepa_gae_rewards(
        base,
        ["r1", "r2"],
        [0.1, 0.2],
        terminal_reward=1.0,
        jepa_gae_weight=0.0,
        extra_telemetry={"sys1_ratio": 0.75, "max_turn_apm": 12.0},
    )
    assert r_zero == base
    assert info_zero["r1"]["sys1_ratio"] == pytest.approx(0.75)

    r_blend, info_blend = blend_jepa_gae_rewards(
        base,
        ["r1", "r2"],
        [0.2, 0.5],
        terminal_reward=1.0,
        jepa_gae_weight=0.5,
        gamma=0.95,
        gae_lambda=0.95,
        extra_telemetry={"sys1_ratio": 0.8},
    )
    assert r_blend["r2"] == pytest.approx(0.5 * 0.6 + 0.5 * 1.0, abs=1e-5)
    assert "jepa_v" in info_blend["r1"]
    assert "jepa_td_err" in info_blend["r1"]
    assert "jepa_gae_adv" in info_blend["r1"]
    assert info_blend["r1"]["sys1_ratio"] == pytest.approx(0.8)
