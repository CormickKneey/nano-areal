from __future__ import annotations

import asyncio
import base64
import json
import os
import time

import httpx
import pytest
from conftest import (
    CHOICES,
    REALISTIC_POWER_LOG,
    REALISTIC_POWER_LOG_PHASE2,
    JsonHTTPServer,
    MockOpenAI,
    SupabaseFake,
    assert_valid_duplex_block,
    gs,
    image_urls_of,
    make_client,
    mock_decision_content,
    solid_jpeg,
    user_text_of,
)

from skydive.agent import (
    BattlegroundsAgent,
    DryRunMatchSimulator,
    infer_archetype_tag,
)
from skydive.dataset import BattlegroundsSFTDatasetRecorder, read_jsonl_records
from skydive.duplex import (
    GAME_OVER_CONTINUE_COORDS,
    DuplexStreamController,
    FrameDiffGate,
)
from skydive.executor import DryRunExecutor, VMHttpExecutor, make_synthetic_jpeg_frame
from skydive.playbook import PlaybookStore
from skydive.power_log import (
    BattlegroundsState,
    MinionState,
    PowerLogParser,
    PowerLogTailer,
)
from skydive.reward import placement_reward
from skydive.state_prompt import LegalAction
from skydive.telemetry import (
    TABLE_COLUMNS,
    VALID_AGENT_PHASES,
    VALID_TRAINING_ALGORITHMS,
)


def run(coro):
    return asyncio.run(coro)


def minion(eid, tribe="", atk=1, health=1):
    return MinionState(
        entity_id=eid,
        card_id=f"CARD_{eid}",
        name=f"Minion {eid}",
        position=eid,
        atk=atk,
        health=health,
        max_health=health,
        minion_type=tribe,
    )


def board_of(*tribes):
    return BattlegroundsState(
        turn=3,
        phase="recruiting",
        board=[minion(i + 1, tribe) for i, tribe in enumerate(tribes)],
    )


def action(action_type, **params):
    return LegalAction(0, action_type, action_type, params)


async def play(agent, mock, config):
    return await agent.run(config, base_url=mock.url, api_key="test-key")


def replay_turn_count(lines):
    parser = PowerLogParser()
    turns = set()
    for line in lines:
        parser.feed_line(line)
        snap = parser.state
        if (
            snap.phase == "recruiting"
            and snap.turn > 0
            and (snap.shop or snap.hand or snap.board)
        ):
            turns.add(snap.turn)
    return len(turns)


@pytest.mark.parametrize(
    "tribes, expected",
    [
        ((), "Tempo"),
        (("", ""), "Tempo"),
        (("", "", ""), "Menagerie"),
        (("All", "All", "All", "All"), "Menagerie"),
        (("Beast",), "Beast"),
        (("Beast", "Murloc"), "Beast"),
        (("Murloc", "Beast", "Murloc"), "Murloc"),
        (("Beast", "Beast", "Beast", "Murloc", "Mech", "Dragon"), "Beast"),
        (("Beast", "Murloc", "Mech"), "Menagerie"),
        (("Beast", "Murloc", "Mech", "All", ""), "Menagerie"),
        (("Pirate", "Pirate", "All", "All", "Mech"), "Pirate"),
    ],
)
def test_archetype_tag_is_dominant_tribe_menagerie_or_tempo(tribes, expected):
    assert infer_archetype_tag(board_of(*tribes)) == expected


def test_simulator_starts_on_turn_one_with_lich_king_and_tier_one_shop():
    sim = DryRunMatchSimulator(seed=5)
    s = sim.state
    assert s.game_id.startswith("bg-dry-")
    assert (s.turn, s.phase, s.gold, s.max_gold) == (1, "recruiting", 3, 3)
    assert (s.tavern_tier, s.upgrade_cost, s.refresh_cost) == (1, 5, 1)
    assert s.hero.name == "The Lich King"
    assert s.hero.card_id == "TB_BaconShop_HERO_22"
    assert (s.hero.health, s.hero.armor, s.hero.hero_power_cost) == (30, 8, 0)
    assert s.board == [] and s.hand == []
    assert [m.position for m in s.shop] == [1, 2, 3]
    assert all(m.cost == 3 for m in s.shop)
    assert len({m.entity_id for m in s.shop}) == 3


def test_simulator_shop_rolls_are_deterministic_per_seed():
    def shop_ids(seed):
        return [m.card_id for m in DryRunMatchSimulator(seed=seed).state.shop]

    assert shop_ids(3) == shop_ids(3)
    assert len({tuple(shop_ids(seed)) for seed in range(12)}) > 1


def test_simulator_buy_play_sell_and_reorder_move_cards_and_gold():
    sim = DryRunMatchSimulator(seed=1)
    s = sim.state
    bought = s.shop[0]
    assert sim.apply(action("BUY", shop_index=0)) == 0
    assert s.gold == 0
    assert [c.entity_id for c in s.hand] == [bought.entity_id]
    assert len(s.shop) == 2
    assert sim.apply(action("BUY", shop_index=0)) == 0
    assert len(s.hand) == 1 and s.gold == 0
    assert sim.apply(action("PLAY", hand_index=0, board_pos=1)) == 0
    assert s.hand == []
    assert [(m.entity_id, m.position) for m in s.board] == [(bought.entity_id, 1)]
    s.board.append(minion(900))
    assert sim.apply(action("REORDER", from_index=0, to_index=1)) == 0
    assert [(m.entity_id, m.position) for m in s.board] == [
        (900, 1),
        (bought.entity_id, 2),
    ]
    assert sim.apply(action("SELL", board_index=0)) == 0
    assert s.gold == 1
    assert [(m.entity_id, m.position) for m in s.board] == [(bought.entity_id, 1)]


@pytest.mark.parametrize(
    "bad",
    [
        action("BUY", shop_index=7),
        action("PLAY", hand_index=0),
        action("SELL", board_index=0),
        action("REORDER", from_index=0, to_index=3),
        action("DISCOVER", choice_index=0),
    ],
)
def test_simulator_ignores_out_of_range_actions(bad):
    sim = DryRunMatchSimulator(seed=2)
    before = sim.state.snapshot()
    assert sim.apply(bad) == 0
    assert sim.state.snapshot() == before


def test_simulator_upgrade_refresh_freeze_and_hero_power_rules():
    sim = DryRunMatchSimulator(seed=4)
    s = sim.state
    sim.apply(action("UPGRADE"))
    assert (s.tavern_tier, s.gold) == (1, 3)
    s.gold = 9
    sim.apply(action("UPGRADE"))
    assert (s.tavern_tier, s.gold, s.upgrade_cost) == (2, 4, 7)
    old_ids = {m.entity_id for m in s.shop}
    sim.apply(action("REFRESH"))
    assert s.gold == 3
    assert len(s.shop) == 4
    assert old_ids.isdisjoint({m.entity_id for m in s.shop})
    sim.apply(action("FREEZE"))
    assert s.shop_frozen and all(m.frozen for m in s.shop)
    sim.apply(action("FREEZE"))
    assert not s.shop_frozen and not any(m.frozen for m in s.shop)
    s.board.append(minion(901))
    sim.apply(action("HERO_POWER"))
    assert s.hero.hero_power_exhausted
    assert s.board[0].keywords == ["Reborn"]
    sim.apply(action("HERO_POWER"))
    assert s.board[0].keywords == ["Reborn"]


def test_simulator_end_turn_damages_armor_first_and_advances_economy():
    sim = DryRunMatchSimulator(seed=9, max_turns=5)
    s = sim.state
    s.hero.hero_power_exhausted = True
    delta = sim.apply(action("END_TURN"))
    assert -6 <= delta <= 0
    assert s.last_combat_hp_delta == delta
    assert (s.hero.armor, s.hero.health) == (8 + delta, 30)
    assert (s.turn, s.phase, s.gold, s.max_gold) == (2, "recruiting", 4, 4)
    assert s.upgrade_cost == 4
    assert not s.hero.hero_power_exhausted
    assert len(s.shop) == 3


def test_simulator_frozen_shop_survives_end_turn():
    sim = DryRunMatchSimulator(seed=9, max_turns=5)
    sim.apply(action("FREEZE"))
    kept = [m.entity_id for m in sim.state.shop]
    sim.apply(action("END_TURN"))
    assert [m.entity_id for m in sim.state.shop] == kept


def test_simulator_combat_delta_is_clamped_to_fifteen():
    sim = DryRunMatchSimulator(seed=9, max_turns=5)
    sim.state.board = [minion(i, atk=20, health=20) for i in range(1, 8)]
    assert sim.apply(action("END_TURN")) == 15


def test_simulator_dead_hero_finishes_eighth_otherwise_play_continues():
    outcomes = set()
    for seed in range(30):
        sim = DryRunMatchSimulator(seed=seed, max_turns=3)
        hero = sim.state.hero
        hero.armor, hero.damage, hero.health = 0, 29, 1
        delta = sim.apply(action("END_TURN"))
        if delta < 0:
            assert (sim.state.phase, sim.state.placement) == ("game_over", 8)
            assert sim.state.hero.health == 0
        else:
            assert (sim.state.phase, sim.state.placement) == ("recruiting", None)
        outcomes.add(delta < 0)
    assert outcomes == {True, False}


@pytest.mark.parametrize(
    "board, placement",
    [
        ([], 5),
        ([minion(i, atk=20, health=20) for i in range(1, 8)], 1),
    ],
)
def test_simulator_last_turn_places_by_board_and_health_strength(board, placement):
    sim = DryRunMatchSimulator(seed=6, max_turns=1)
    sim.state.board = board
    sim.apply(action("END_TURN"))
    assert sim.state.phase == "game_over"
    assert sim.state.placement == placement
    assert sim.state.turn == 1


def test_dry_run_returns_one_reward_per_policy_response():
    with MockOpenAI() as mock:
        executor = DryRunExecutor()
        agent = BattlegroundsAgent(executor=executor)
        rewards = run(play(agent, mock, {"mode": "dry-run", "seed": 7, "max_turns": 2}))
    summary = agent.last_match_summary
    assert len(rewards) >= 2
    assert all(isinstance(v, float) for v in rewards.values())
    assert list(rewards) == agent.policy_response_ids == summary.response_ids
    assert len(mock.bodies) == len(rewards) == len(executor.history)
    assert summary.step_rewards == rewards
    assert summary.match_id.startswith("bg-dry-")
    assert summary.placement in range(1, 9)
    assert summary.total_reward == pytest.approx(placement_reward(summary.placement))
    assert summary.hero_name == "The Lich King"
    assert summary.hero_card_id == "TB_BaconShop_HERO_22"
    assert summary.policy_version == "v0"
    assert summary.step_turns == sorted(summary.step_turns)
    assert set(summary.step_turns) <= set(range(1, summary.turns_played + 1))
    assert summary.started_at <= summary.ended_at


def test_dry_run_is_reproducible_for_a_seed():
    def placement_and_turns(seed):
        with MockOpenAI() as mock:
            agent = BattlegroundsAgent()
            run(play(agent, mock, {"mode": "dry-run", "seed": seed, "max_turns": 3}))
        s = agent.last_match_summary
        return s.placement, s.turns_played, s.step_turns

    assert placement_and_turns(21) == placement_and_turns(21)


def test_dry_run_uses_configured_match_id():
    with MockOpenAI() as mock:
        agent = BattlegroundsAgent()
        run(play(agent, mock, {"mode": "dry-run", "match_id": "bg-fixed-1"}))
    assert agent.last_match_summary.match_id == "bg-fixed-1"


def test_dry_run_step_cap_forces_end_turn():
    with MockOpenAI() as mock:
        agent = BattlegroundsAgent(max_steps_per_turn=1)
        rewards = run(play(agent, mock, {"mode": "dry-run", "max_turns": 3}))
    summary = agent.last_match_summary
    assert summary.step_turns == list(range(1, summary.turns_played + 1))
    assert len(rewards) == summary.turns_played


def test_dry_run_stops_at_total_step_budget():
    with MockOpenAI() as mock:
        agent = BattlegroundsAgent(max_total_steps=2)
        rewards = run(play(agent, mock, {"mode": "dry-run", "max_turns": 8}))
    assert len(rewards) == 2
    assert agent.last_match_summary.placement is None


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (
            {},
            {"model": "default", "max_tokens": 150, "temperature": 0.7, "top_p": 0.85},
        ),
        (
            {
                "model_name": "bg-policy",
                "max_output_tokens": 64,
                "temperature": 1.0,
                "top_p": 0.5,
            },
            {"model": "bg-policy", "max_tokens": 64, "temperature": 1.0, "top_p": 0.5},
        ),
    ],
)
def test_policy_requests_carry_configured_sampling(kwargs, expected):
    with MockOpenAI() as mock:
        agent = BattlegroundsAgent(**kwargs)
        run(play(agent, mock, {"mode": "dry-run", "max_turns": 1}))
    for body in mock.bodies:
        assert {k: body[k] for k in expected} == expected
        assert "repetition_penalty" not in body
        assert body["messages"][0]["role"] == "system"


def test_repetition_penalty_is_sent_only_when_not_neutral():
    with MockOpenAI() as mock:
        agent = BattlegroundsAgent(repetition_penalty=1.15)
        run(play(agent, mock, {"mode": "dry-run", "max_turns": 1}))
    assert mock.bodies
    assert all(b["repetition_penalty"] == pytest.approx(1.15) for b in mock.bodies)


def test_unparseable_policy_output_falls_back_to_end_turn(tmp_path):
    fake = SupabaseFake()

    async def scenario():
        telemetry = make_client(tmp_path, fake)
        agent = BattlegroundsAgent(telemetry=telemetry)
        with MockOpenAI(lambda body: "I would rather not say.") as mock:
            rewards = await play(agent, mock, {"mode": "dry-run", "max_turns": 2})
        return agent, rewards, telemetry.read_table("bg_turns")

    agent, rewards, turns = run(scenario())
    assert len(rewards) == agent.last_match_summary.turns_played
    assert len(turns) == len(rewards)
    assert all(t["chosen_action_label"].startswith("END_TURN") for t in turns)
    assert all(t["think_text"] for t in turns)


def test_dry_run_telemetry_rows_match_table_schema(tmp_path):
    fake = SupabaseFake()
    db_path = tmp_path / "bg.sqlite3"

    async def scenario():
        telemetry = make_client(tmp_path, fake, name="bg.sqlite3")
        playbook = PlaybookStore(db_path)
        playbook.add_rule("Buy economy units on turn 1 when offered.")
        agent = BattlegroundsAgent(telemetry=telemetry, playbook=playbook)
        with MockOpenAI() as mock:
            rewards = await play(
                agent, mock, {"mode": "dry-run", "seed": 7, "max_turns": 2}
            )
        await telemetry.insert_training_step(
            step=1,
            policy_version="v1",
            parent_version="v0",
            algorithm="grpo",
            matches_included=1,
            turns_included=len(rewards),
            policy_loss=0.12,
            kl_divergence=0.004,
            avg_reward=0.35,
            avg_advantage=0.0,
            avg_placement=float(agent.last_match_summary.placement),
            duration_seconds=1.5,
            peak_memory_gb=1.2,
        )
        return rewards, {t: telemetry.read_table(t) for t in TABLE_COLUMNS}

    rewards, tables = run(scenario())
    seen = set()
    for request in fake.requests:
        table, payload = request["table"], request["body"]
        assert request["method"] == "POST"
        assert set(payload) == set(TABLE_COLUMNS[table])
        seen.add(table)
        if table == "bg_agent_status":
            assert payload["phase"] in VALID_AGENT_PHASES
            assert type(payload["uptime_seconds"]) is int
            assert payload["uptime_seconds"] >= 0
            assert type(payload["mmr"]) is int
            assert payload["current_board"] is not None
        if table == "bg_matches":
            assert payload["hero_name"] == "The Lich King"
        if table == "bg_turns":
            assert type(payload["latency_ms"]) is int
            assert payload["latency_ms"] >= 0
            for key in ("board_snapshot", "legal_actions", "think_text"):
                assert payload[key] is not None
            assert payload["action_probs"] is not None
        if table == "bg_training_steps":
            assert payload["algorithm"] in VALID_TRAINING_ALGORITHMS
    assert seen == set(TABLE_COLUMNS)
    assert {t: len(rows) for t, rows in tables.items()} == {
        "bg_agent_status": 1,
        "bg_matches": 1,
        "bg_turns": len(rewards),
        "bg_training_steps": 1,
        "bg_playbook_rules": 1,
    }


def test_dry_run_match_row_opens_then_closes_and_status_returns_to_matching(
    tmp_path,
):
    fake = SupabaseFake()

    async def scenario():
        telemetry = make_client(tmp_path, fake)
        agent = BattlegroundsAgent(telemetry=telemetry, policy_version="v3")
        with MockOpenAI() as mock:
            rewards = await play(agent, mock, {"mode": "dry-run", "max_turns": 2})
        return agent, rewards

    agent, rewards = run(scenario())
    summary = agent.last_match_summary
    matches = fake.bodies("bg_matches")
    statuses = fake.bodies("bg_agent_status")
    turns = fake.bodies("bg_turns")
    tables = [r["table"] for r in fake.requests]
    assert tables[0] == "bg_matches"
    assert matches[0]["ended_at"] is None
    assert matches[0]["policy_version"] == "v3"
    final = matches[-1]
    assert final["id"] == summary.match_id
    assert final["ended_at"] is not None
    assert final["placement"] == summary.placement
    assert final["turns_played"] == summary.turns_played
    assert final["archetype_tag"] == summary.archetype_tag
    assert final["is_milestone"] is (summary.placement == 1)
    assert final["total_reward"] == pytest.approx(summary.total_reward, abs=1e-6)
    assert len(turns) == len(rewards)
    assert sorted(t["step_idx"] for t in turns) == list(range(len(rewards)))
    assert all(t["match_id"] == summary.match_id for t in turns)
    assert len(statuses) == len(rewards) + 1
    assert all(s["current_match_id"] == summary.match_id for s in statuses[:-1])
    assert statuses[-1]["phase"] == "matching"
    assert statuses[-1]["current_match_id"] is None
    assert tables.index("bg_turns") > tables.index("bg_agent_status")


def test_active_playbook_rules_reach_prompt_and_learn_from_placement(tmp_path):
    fake = SupabaseFake()
    playbook = PlaybookStore(tmp_path / "playbook.sqlite3")
    rule = playbook.add_rule("Always freeze a triple on turn three.")

    async def scenario():
        telemetry = make_client(tmp_path, fake)
        agent = BattlegroundsAgent(telemetry=telemetry, playbook=playbook)
        with MockOpenAI() as mock:
            await play(agent, mock, {"mode": "dry-run", "max_turns": 2})
            prompts = [
                "\n".join(str(m["content"]) for m in body["messages"])
                for body in mock.bodies
            ]
        return agent, prompts

    agent, prompts = run(scenario())
    assert all("Always freeze a triple on turn three." in p for p in prompts)
    updated = playbook.get_rule(rule.id)
    assert updated.matches_observed == rule.matches_observed + 1
    pushed = fake.bodies("bg_playbook_rules")
    assert [r["id"] for r in pushed] == [rule.id]
    assert pushed[0]["matches_observed"] == updated.matches_observed


def test_replay_decides_once_per_recruiting_turn_with_offers(tmp_path):
    lines = (REALISTIC_POWER_LOG + REALISTIC_POWER_LOG_PHASE2).splitlines()
    fake = SupabaseFake()

    async def scenario():
        telemetry = make_client(tmp_path, fake)
        agent = BattlegroundsAgent(telemetry=telemetry)
        with MockOpenAI() as mock:
            rewards = await play(
                agent, mock, {"match_id": "bg-replay-test", "power_log_lines": lines}
            )
        return agent, rewards

    agent, rewards = run(scenario())
    summary = agent.last_match_summary
    assert len(rewards) == replay_turn_count(lines) >= 1
    assert summary.match_id == "bg-replay-test"
    assert len(set(summary.step_turns)) == len(summary.step_turns)
    matches = fake.bodies("bg_matches")
    assert matches[0]["ended_at"] is None and matches[-1]["ended_at"] is not None


def test_replay_reads_power_log_path_and_defaults_match_id(tmp_path):
    log = tmp_path / "Power.log"
    log.write_text(REALISTIC_POWER_LOG + REALISTIC_POWER_LOG_PHASE2, encoding="utf-8")
    with MockOpenAI() as mock:
        agent = BattlegroundsAgent()
        rewards = run(play(agent, mock, {"power_log_path": str(log)}))
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(rewards) == replay_turn_count(lines)
    assert agent.last_match_summary.match_id.startswith("bg-replay-")


@pytest.mark.parametrize("lines", [[], ["garbage line", ""]])
def test_replay_without_decisions_writes_no_match_row(tmp_path, lines):
    fake = SupabaseFake()

    async def scenario():
        telemetry = make_client(tmp_path, fake)
        agent = BattlegroundsAgent(telemetry=telemetry)
        with MockOpenAI() as mock:
            rewards = await play(agent, mock, {"power_log_lines": lines})
            calls = len(mock.bodies)
        return agent, rewards, calls

    agent, rewards, calls = run(scenario())
    assert rewards == {} and calls == 0
    assert fake.bodies("bg_matches") == [] and fake.bodies("bg_turns") == []
    assert agent.last_match_summary.response_ids == []


def test_live_mode_requires_power_log_tailer():
    with MockOpenAI() as mock:
        agent = BattlegroundsAgent()
        with pytest.raises(RuntimeError, match="PowerLogTailer"):
            run(play(agent, mock, {"mode": "live"}))


@pytest.mark.parametrize("room", ["room-abc", "-5", "0", "12a"])
def test_invalid_bilibili_room_is_rejected_at_construction(room):
    with pytest.raises(ValueError):
        BattlegroundsAgent(stream_bilibili_room=room)


def test_match_rows_always_precede_their_turn_rows(tmp_path):
    seen_matches = set()
    events = []

    def enforce_fk(request):
        payload = json.loads(request.content.decode())
        table = request.url.path.rsplit("/", 1)[-1]
        if table == "bg_matches":
            seen_matches.add(payload["id"])
        elif table == "bg_turns" and payload["match_id"] not in seen_matches:
            return httpx.Response(409, json={"code": "23503"})
        events.append((table, payload))
        return httpx.Response(201)

    fake = SupabaseFake(enforce_fk)
    live_dir = tmp_path / "live_logs" / "Hearthstone_2026_12_18_21_00_00"
    live_dir.mkdir(parents=True)
    power_log = live_dir / "Power.log"
    power_log.write_text(REALISTIC_POWER_LOG, encoding="utf-8")

    class GameAfterFirstAction(DryRunExecutor):
        async def execute_action(self, chosen, state):
            res = await super().execute_action(chosen, state)
            if len(self.history) == 1:
                with power_log.open("a", encoding="utf-8") as fh:
                    fh.write(REALISTIC_POWER_LOG_PHASE2)
            return res

    async def scenario():
        telemetry = make_client(tmp_path, fake)
        ids = []
        with MockOpenAI() as mock:
            sim = BattlegroundsAgent(telemetry=telemetry)
            await play(sim, mock, {"mode": "dry-run", "seed": 11, "max_turns": 2})
            ids.append(sim.last_match_summary.match_id)
            replay = BattlegroundsAgent(telemetry=telemetry)
            await play(
                replay,
                mock,
                {
                    "match_id": "bg-replay-fk-test",
                    "power_log_lines": (
                        REALISTIC_POWER_LOG + REALISTIC_POWER_LOG_PHASE2
                    ).splitlines(),
                },
            )
            ids.append("bg-replay-fk-test")
            live = BattlegroundsAgent(
                executor=GameAfterFirstAction(),
                tailer=PowerLogTailer(tmp_path / "live_logs", poll_interval_s=0.01),
                telemetry=telemetry,
                action_settle_s=0.01,
            )
            await play(live, mock, {"mode": "live"})
            ids.append(live.last_match_summary.match_id)
        return telemetry.remote_errors, ids

    errors, ids = run(scenario())
    assert errors == []
    for mid in ids:
        match_idx = [
            i for i, (t, b) in enumerate(events) if t == "bg_matches" and b["id"] == mid
        ]
        turn_idx = [
            i
            for i, (t, b) in enumerate(events)
            if t == "bg_turns" and b["match_id"] == mid
        ]
        assert len(match_idx) >= 2 and turn_idx
        assert match_idx[0] < turn_idx[0]
        assert events[match_idx[0]][1]["ended_at"] is None
        assert events[match_idx[-1]][1]["ended_at"] is not None


PLACEHOLDER_HERO_START = "\n".join(
    [
        gs("CREATE_GAME"),
        gs("    GameEntity EntityID=1"),
        gs("        tag=CARDTYPE value=GAME"),
        gs("        tag=TURN value=1"),
        gs("        tag=STEP value=MAIN_ACTION"),
        gs("    Player EntityID=2 PlayerID=1 GameAccountId=[hi=1 lo=1]"),
        gs("        tag=RESOURCES value=3"),
        gs("        tag=PLAYER_TECH_LEVEL value=1"),
        gs("    Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=0]"),
        gs("PlayerID=1, PlayerName=TestHero", "GameState.DebugPrintGame"),
        gs("PlayerID=2, PlayerName=Bartender Bob", "GameState.DebugPrintGame"),
        gs("FULL_ENTITY - Creating ID=64 CardID=TB_BaconShop_HERO_PH"),
        gs("    tag=CONTROLLER value=1"),
        gs("    tag=CARDTYPE value=HERO"),
        gs("    tag=HEALTH value=30"),
        gs("    tag=ZONE value=PLAY"),
        gs("FULL_ENTITY - Creating ID=70 CardID=CFM_315"),
        gs("    tag=CONTROLLER value=2"),
        gs("    tag=CARDTYPE value=MINION"),
        gs("    tag=ATK value=1"),
        gs("    tag=HEALTH value=1"),
        gs("    tag=COST value=3"),
        gs("    tag=ZONE value=PLAY"),
        gs("    tag=ZONE_POSITION value=1"),
    ]
)

REAL_HERO_SEVENTH_PLACE_IN_COMBAT = "\n".join(
    [
        gs("FULL_ENTITY - Creating ID=103 CardID=TB_BaconShop_HERO_70"),
        gs("    tag=CONTROLLER value=1"),
        gs("    tag=CARDTYPE value=HERO"),
        gs("    tag=HEALTH value=30"),
        gs("    tag=ZONE value=PLAY"),
        gs("TAG_CHANGE Entity=TestHero tag=HERO_ENTITY value=103"),
        gs(
            "TAG_CHANGE Entity=[entityName=Mr. Bigglesworth id=103 zone=PLAY "
            "zonePos=0 cardId=TB_BaconShop_HERO_70 player=1] "
            "tag=PLAYER_LEADERBOARD_PLACE value=7"
        ),
        gs("TAG_CHANGE Entity=TestHero tag=BACON_IN_COMBAT value=1"),
    ]
)

FIVE_WAY_DISCOVER = "\n".join(
    [
        *(
            line
            for i in range(1, 6)
            for line in (
                gs(f"FULL_ENTITY - Creating ID={200 + i} CardID=BG31_00{i}"),
                gs("    tag=CARDTYPE value=MINION"),
            )
        ),
        gs(
            "id=99 Player=TestHero TaskList=20 ChoiceType=GENERAL "
            "CountMin=1 CountMax=1",
            CHOICES,
        ),
        *(
            gs(
                f"  Entities[{i}]=[entityName=Opt{i} id={201 + i} zone=SETASIDE "
                f"zonePos=0 cardId=BG31_00{i + 1} player=1]",
                CHOICES,
            )
            for i in range(5)
        ),
    ]
)

TIMEWARPED_SHOP_AWAITING_CLIENT = "\n".join(
    [
        gs("CREATE_GAME"),
        gs("    GameEntity EntityID=13"),
        gs("    Player EntityID=14 PlayerID=5 GameAccountId=[hi=1 lo=2]"),
        gs("        tag=CONTROLLER value=5"),
        gs("        tag=PLAYER_ID value=5"),
        gs("        tag=RESOURCES value=2"),
        gs("    Player EntityID=15 PlayerID=13 GameAccountId=[hi=0 lo=0]"),
        gs("        tag=BACON_DUMMY_PLAYER value=1"),
        gs("TAG_CHANGE Entity=GameEntity tag=TURN value=17"),
        gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"),
        gs(
            "    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2",
            "PowerTaskList.DebugPrintPower",
        ),
        gs("    TAG_CHANGE Entity=GameEntity tag=BACON_ALT_TAVERN_IN_PROGRESS value=1"),
        gs("    FULL_ENTITY - Creating ID=5338 CardID=BG34_Giant_042"),
        gs("        tag=CONTROLLER value=5"),
        gs("        tag=CARDTYPE value=MINION"),
        gs("        tag=COST value=2"),
        gs("        tag=ATK value=6"),
        gs("        tag=HEALTH value=15"),
        gs("        tag=ZONE value=SETASIDE"),
        gs("        tag=BACON_TIMEWARPED value=1"),
        gs("    TAG_CHANGE Entity=5338 tag=IS_A_SHOP_CHOICE_CARD value=1"),
        gs(
            "id=4 Player=Player#1 TaskList=321 ChoiceType=GENERAL "
            "CountMin=1 CountMax=1",
            CHOICES,
        ),
        gs(
            "  Source=[entityName=BlackMarket id=326 zone=PLAY zonePos=0 "
            "cardId=BG34_BlackMarket player=5]",
            CHOICES,
        ),
        gs(
            "  Entities[0]=[entityName=Chameleon id=5338 zone=SETASIDE zonePos=0 "
            "cardId=BG34_Giant_042 player=5]",
            CHOICES,
        ),
        gs("id=4 WAIT for taskList 321", "ChoiceCardMgr.WaitThenShowChoices"),
    ]
)

GHOST_PLACEHOLDER_GAME = "\n".join(
    [
        gs("CREATE_GAME"),
        gs("    GameEntity EntityID=13"),
        gs("    Player EntityID=14 PlayerID=5 GameAccountId=[hi=1 lo=2]"),
        gs("        tag=HERO_ENTITY value=33"),
        gs("    Player EntityID=15 PlayerID=13 GameAccountId=[hi=0 lo=0]"),
        gs("        tag=BACON_DUMMY_PLAYER value=1"),
        gs("FULL_ENTITY - Creating ID=33 CardID=TB_BaconShop_HERO_PH"),
        gs("    tag=CONTROLLER value=5"),
        gs("    tag=CARDTYPE value=HERO"),
        gs("    tag=ZONE value=PLAY"),
    ]
)


class ScriptedGame(DryRunExecutor):
    def __init__(self, log_file=None, *, on_ui_click=None, on_action=None, **kw):
        super().__init__(**kw)
        self.log_file = log_file
        self.on_ui_click = on_ui_click
        self.on_action = on_action
        self.ui_clicks = []
        self.actions = []
        self.action_times = []
        self.in_match_action = False

    def append(self, text):
        with self.log_file.open("a", encoding="utf-8") as fh:
            fh.write("\n" + text + "\n")

    def normalized(self, x, y):
        g = self.geometry
        return ((x - g.offset_x) / g.width, (y - g.offset_y) / g.height)

    async def click(self, x, y):
        result = await super().click(x, y)
        if not self.in_match_action:
            self.ui_clicks.append(self.normalized(x, y))
            if self.on_ui_click is not None:
                self.on_ui_click(self)
        return result

    async def execute_action(self, chosen, state):
        self.action_times.append(time.monotonic())
        self.in_match_action = True
        try:
            result = await super().execute_action(chosen, state)
        finally:
            self.in_match_action = False
        self.actions.append(chosen)
        if self.on_action is not None:
            self.on_action(self, chosen)
        return result


def is_ui_prompt(body):
    return "Current UI phase:" in user_text_of(body)


def end_turn_id(body):
    for line in user_text_of(body).splitlines():
        if line.startswith("[") and "] END_TURN" in line:
            return int(line.split("]")[0][1:])
    return 0


def end_turn_reply(body):
    return f"<think>End turn.</think>\n<action>{end_turn_id(body)}</action>"


def near(point, target, tol=0.01):
    return abs(point[0] - target[0]) <= tol and abs(point[1] - target[1]) <= tol


def match_writes(fake):
    return [r["body"] for r in fake.for_table("bg_matches") if r["method"] != "GET"]


def rows_by_id(telemetry):
    return {row["id"]: row for row in telemetry.read_table("bg_matches")}


async def live(agent, base_url, *, stop_when=None, timeout=30.0, **config):
    stop = asyncio.Event()

    async def watch():
        while not stop_when():
            await asyncio.sleep(0.01)
        stop.set()

    watcher = asyncio.create_task(watch()) if stop_when is not None else None
    try:
        return await asyncio.wait_for(
            agent.run(
                {"mode": "vm", "stop_event": stop, **config},
                base_url=base_url,
                api_key="test-key",
            ),
            timeout,
        )
    finally:
        if watcher is not None:
            watcher.cancel()


def statuses_in_mode(fake, mode):
    return [
        body
        for body in fake.bodies("bg_agent_status", "POST")
        if isinstance(body.get("current_board"), dict)
        and isinstance(body["current_board"].get("duplex"), dict)
        and body["current_board"]["duplex"].get("visual_mode") == mode
    ]


def visual_duplex_blocks(fake, mode="visual"):
    return [body["current_board"]["duplex"] for body in statuses_in_mode(fake, mode)]


def test_live_lobby_navigation_starts_each_match_and_stops_at_game_over(tmp_path):
    log_dir = tmp_path / "hs_logs" / "Hearthstone_2026_12_19_08_00_00"
    log_dir.mkdir(parents=True)
    power_log = log_dir / "Power.log"
    power_log.write_text(
        REALISTIC_POWER_LOG + REALISTIC_POWER_LOG_PHASE2, encoding="utf-8"
    )
    ui_prompts = []

    def reply(body):
        if is_ui_prompt(body):
            ui_prompts.append(user_text_of(body))
            return (
                "<think>Click Battlegrounds to start match.</think>\n"
                "<ui_action>CLICK 0.50 0.68</ui_action>"
            )
        return end_turn_reply(body)

    game = ScriptedGame(
        power_log,
        on_ui_click=lambda g: g.append(REALISTIC_POWER_LOG),
        on_action=lambda g, _a: g.append(REALISTIC_POWER_LOG_PHASE2),
    )
    tailer = PowerLogTailer(power_log, poll_interval_s=0.01, from_end=True)
    fake = SupabaseFake()

    async def scenario():
        telemetry = make_client(tmp_path, fake)
        agent = BattlegroundsAgent(
            executor=game,
            tailer=tailer,
            telemetry=telemetry,
            duplex_enabled=True,
            visual_ui_grounding=True,
            capture_hz=20.0,
            action_settle_s=0.02,
        )
        with MockOpenAI(reply) as mock:
            await live(agent, mock.url)
            first = (len(game.ui_clicks), len(game.actions), tailer.state.phase)
            await live(agent, mock.url)
            second = (len(game.ui_clicks), len(game.actions), tailer.state.phase)
        await telemetry.aclose()
        return first, second

    first, second = run(scenario())
    assert first == (1, 1, "game_over")
    assert second == (2, 2, "game_over")
    assert any("Current UI phase: lobby." in p for p in ui_prompts)
    assert any("Current UI phase: game_over." in p for p in ui_prompts)
    visual = statuses_in_mode(fake, "visual")
    assert len(visual) >= 2
    for body in visual:
        assert body["phase"] == "matching"
        assert_valid_duplex_block(body["current_board"]["duplex"])


def test_live_main_menu_click_is_guarded_to_battlegrounds_and_heartbeats_think(
    tmp_path,
):
    power_log = tmp_path / "Power.log"
    power_log.write_text("", encoding="utf-8")

    def reply(body):
        if is_ui_prompt(body):
            return "<screen>MAIN_MENU</screen>\n<ui_action>CLICK 0.49 0.34</ui_action>"
        return f"<action>{end_turn_id(body)}</action>"

    game = ScriptedGame(
        power_log,
        on_ui_click=lambda g: g.append(REALISTIC_POWER_LOG),
        on_action=lambda g, _a: g.append(REALISTIC_POWER_LOG_PHASE2),
    )
    tailer = PowerLogTailer(power_log, poll_interval_s=0.01, from_end=True)
    fake = SupabaseFake()

    async def scenario():
        telemetry = make_client(tmp_path, fake)
        agent = BattlegroundsAgent(
            executor=game,
            tailer=tailer,
            telemetry=telemetry,
            duplex_controller=DuplexStreamController(
                game, tailer=tailer, capture_hz=20.0
            ),
            visual_ui_grounding=True,
            action_settle_s=0.02,
        )
        with MockOpenAI(reply) as mock:
            await live(agent, mock.url)
        await telemetry.aclose()

    run(scenario())
    assert len(game.ui_clicks) == 1
    assert near(game.ui_clicks[0], (0.50, 0.375))
    visual = visual_duplex_blocks(fake)
    hybrid = visual_duplex_blocks(fake, "hybrid")
    assert visual and hybrid
    for block in visual:
        assert "MAIN_MENU" in block["last_think"]
        assert block["overlay"]["guardrail_applied"] is True
        assert block["overlay"]["screen"] == "MAIN_MENU"
        assert block["overlay"]["label"] == "NAV MAIN_MENU -> Battlegrounds (酒馆战棋)"
    assert all(block["last_think"] for block in hybrid)
    turns = fake.bodies("bg_turns", "POST")
    assert turns and all(turn["think_text"] for turn in turns)


def test_live_loop_survives_transient_upstream_errors(tmp_path):
    power_log = tmp_path / "Power.log"
    power_log.write_text("", encoding="utf-8")
    calls = {"visual": 0, "match": 0}

    def reply(body):
        kind = "visual" if is_ui_prompt(body) else "match"
        calls[kind] += 1
        if kind == "visual" and calls[kind] == 1:
            return 422, {"detail": "transient 422"}
        if kind == "match" and calls[kind] == 1:
            return 500, {"detail": "transient 500"}
        if kind == "visual":
            return (
                "<think>Intro screen.</think>\n<screen>BG_INTRO</screen>\n"
                "<ui_action>CLICK 0.70 0.90</ui_action>"
            )
        return end_turn_reply(body)

    game = ScriptedGame(
        power_log,
        on_ui_click=lambda g: g.append(REALISTIC_POWER_LOG),
        on_action=lambda g, _a: g.append(REALISTIC_POWER_LOG_PHASE2),
    )
    tailer = PowerLogTailer(power_log, poll_interval_s=0.01, from_end=True)

    async def scenario():
        agent = BattlegroundsAgent(
            executor=game,
            tailer=tailer,
            duplex_controller=DuplexStreamController(
                game, tailer=tailer, capture_hz=20.0
            ),
            visual_ui_grounding=True,
            action_settle_s=0.02,
        )
        with MockOpenAI(reply) as mock:
            await live(agent, mock.url)

    run(scenario())
    assert len(game.ui_clicks) == 1
    assert calls["visual"] >= 2 and calls["match"] >= 2
    assert tailer.state.phase == "game_over"


def test_live_stalled_recruit_turn_dismisses_tutorial_popup(tmp_path):
    power_log = tmp_path / "Power.log"
    power_log.write_text(REALISTIC_POWER_LOG, encoding="utf-8")

    def reply(body):
        if is_ui_prompt(body):
            return (
                "<think>Tutorial modal is blocking the board.</think>\n"
                "<screen>TUTORIAL_POPUP</screen>\n"
                "<ui_action>CLICK 0.50 0.72</ui_action>"
            )
        return "<think>Try action 0.</think>\n<action>0</action>"

    game = ScriptedGame(
        power_log, on_ui_click=lambda g: g.append(REALISTIC_POWER_LOG_PHASE2)
    )
    tailer = PowerLogTailer(power_log, poll_interval_s=0.01, from_end=True)

    async def scenario():
        agent = BattlegroundsAgent(
            executor=game,
            tailer=tailer,
            duplex_controller=DuplexStreamController(
                game, tailer=tailer, capture_hz=20.0
            ),
            visual_ui_grounding=True,
            action_settle_s=0.02,
        )
        with MockOpenAI(reply) as mock:
            await live(agent, mock.url)

    run(scenario())
    assert len(game.actions) >= 2
    assert game.ui_clicks and near(game.ui_clicks[0], (0.50, 0.72))
    assert tailer.state.phase == "game_over"


def test_live_idle_power_log_game_over_is_confirmed_visually_and_finalized(
    tmp_path,
):
    power_log = tmp_path / "Power.log"
    power_log.write_text(PLACEHOLDER_HERO_START + "\n", encoding="utf-8")

    def reply(body):
        if is_ui_prompt(body):
            return (
                "<think>End-of-match crest showing 第七名 and +0.</think>\n"
                "<screen>GAME_OVER</screen>\n"
                "<ui_action>CLICK 0.20 0.50</ui_action>"
            )
        return "<think>Buy minion to build board.</think>\n<action>0</action>"

    game = ScriptedGame(
        power_log,
        on_action=lambda g, _a: g.append(REAL_HERO_SEVENTH_PLACE_IN_COMBAT),
    )
    tailer = PowerLogTailer(power_log, poll_interval_s=0.01, from_end=False)
    fake = SupabaseFake()

    async def scenario():
        telemetry = make_client(tmp_path, fake)
        agent = BattlegroundsAgent(
            executor=game,
            tailer=tailer,
            telemetry=telemetry,
            duplex_controller=DuplexStreamController(
                game, tailer=tailer, capture_hz=20.0
            ),
            visual_ui_grounding=True,
            action_settle_s=0.02,
            power_idle_check_s=0.08,
        )
        with MockOpenAI(reply) as mock:
            rewards = await live(agent, mock.url)
        await telemetry.aclose()
        return agent, rewards, telemetry

    agent, rewards, telemetry = run(scenario())
    assert len(rewards) == 1
    assert len(game.ui_clicks) == 2
    assert all(near(c, GAME_OVER_CONTINUE_COORDS) for c in game.ui_clicks)
    assert agent.last_match_summary.placement == 7
    assert agent.last_match_summary.hero_card_id == "TB_BaconShop_HERO_70"
    turns = telemetry.read_table("bg_turns")
    assert len(turns) == 1 and "Buy minion" in turns[0]["think_text"]
    [match] = telemetry.read_table("bg_matches")
    assert match["hero_card_id"] == "TB_BaconShop_HERO_70"
    assert match["placement"] == 7 and match["ended_at"] is not None
    kinds = [
        (r["method"], r["table"], (r["body"] or {}).get("ended_at") is not None)
        for r in fake.requests
        if r["table"] in ("bg_turns", "bg_matches")
    ]
    assert kinds.count(("POST", "bg_turns", False)) == 1
    assert sum(1 for k in kinds if k[:2] == ("PATCH", "bg_turns")) == 1
    assert kinds.index(("POST", "bg_turns", False)) < kinds.index(
        ("POST", "bg_matches", True)
    )


def test_live_repeated_discover_is_confirmed_and_game_over_needs_confirmations(
    tmp_path,
):
    power_log = tmp_path / "Power.log"
    power_log.write_text(
        REALISTIC_POWER_LOG.rstrip("\n") + "\n" + FIVE_WAY_DISCOVER + "\n",
        encoding="utf-8",
    )
    game_over_checks = []
    chosen = []

    def reply(body):
        text = user_text_of(body)
        if "Current UI phase: game_over" in text:
            game_over_checks.append(text)
            if len(game_over_checks) == 1:
                return (
                    "<think>Dark screen looks like 8th place.</think>\n"
                    "<screen>GAME_OVER</screen>\n<ui_action>CLICK 0.20 0.50</ui_action>"
                )
            return "<screen>IN_MATCH</screen>\n<ui_action>WAIT</ui_action>"
        if is_ui_prompt(body):
            return "<screen>IN_MATCH</screen>\n<ui_action>WAIT</ui_action>"
        if "] END_TURN" in text:
            chosen.append("END_TURN")
            return f"<action>{end_turn_id(body)}</action>"
        chosen.append("DISCOVER" if "[0] DISCOVER" in text else "OTHER")
        return "<action>0</action>"

    def enter_combat_once(g, chosen_action):
        end_turns = [a for a in g.actions if a.action_type == "END_TURN"]
        if chosen_action.action_type == "END_TURN" and len(end_turns) == 1:
            g.append(gs("TAG_CHANGE Entity=TestHero tag=BACON_IN_COMBAT value=1"))

    game = ScriptedGame(power_log, on_action=enter_combat_once)
    tailer = PowerLogTailer(power_log, poll_interval_s=0.01, from_end=False)

    async def scenario():
        agent = BattlegroundsAgent(
            executor=game,
            tailer=tailer,
            duplex_controller=DuplexStreamController(
                game, tailer=tailer, capture_hz=20.0
            ),
            visual_ui_grounding=True,
            action_settle_s=0.02,
            power_idle_check_s=0.06,
            visual_gameover_confirm_delay_s=0.02,
            visual_gameover_confirmations=2,
        )

        async def win_after_rejected_game_over():
            while len(game_over_checks) < 2:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.03)
            game.append(gs("TAG_CHANGE Entity=TestHero tag=PLAYSTATE value=WON"))

        finisher = asyncio.create_task(win_after_rejected_game_over())
        with MockOpenAI(reply) as mock:
            await live(agent, mock.url)
        await finisher
        return agent

    agent = run(scenario())
    assert chosen.count("DISCOVER") == 3
    assert "END_TURN" in chosen
    assert sum(1 for c in game.ui_clicks if near(c, (0.50, 0.78), 0.02)) == 1
    assert len(game_over_checks) >= 2
    assert agent.last_match_summary.placement == 1


WINDOW_1280 = {"width": 1280.0, "height": 720.0, "offset_x": 0.0, "offset_y": 0.0}


def test_live_vm_frame_failures_are_retried_without_relaunch(tmp_path, vision_ocr):
    frame_calls = []
    valid_jpeg = make_synthetic_jpeg_frame(width=160, height=90, quality=70, step=1)

    def vm(request):
        if request["path"] == "/frame":
            frame_calls.append(request)
            if len(frame_calls) <= 3:
                return 500, {"error": "window initializing"}
            return 200, {
                "ok": True,
                "width": 160,
                "height": 90,
                "image_b64": base64.b64encode(valid_jpeg).decode("ascii"),
                "window_bounds": WINDOW_1280,
            }
        if request["path"] == "/health":
            return 200, {"ok": True, "hearthstone_window": WINDOW_1280}
        return 200, {"ok": True, "interrupted": False}

    vlm_bodies = []

    def reply(body):
        vlm_bodies.append(body)
        return (
            "<think>On BG lobby, clicking Play.</think>\n<screen>BG_LOBBY</screen>\n"
            "<ui_action>CLICK 0.805 0.795</ui_action>"
        )

    power_log = tmp_path / "Power.log"
    power_log.write_text("", encoding="utf-8")
    tailer = PowerLogTailer(power_log, poll_interval_s=0.01, from_end=False)

    async def scenario(vm_url, vlm_url):
        executor = VMHttpExecutor(vm_url, auto_focus_hearthstone=False)
        try:
            agent = BattlegroundsAgent(
                executor=executor,
                tailer=tailer,
                duplex_enabled=True,
                duplex_controller=DuplexStreamController(
                    executor, tailer=tailer, capture_hz=40.0
                ),
                visual_ui_grounding=True,
                action_settle_s=0.02,
                frame_failure_relaunch_threshold=10,
                missing_window_relaunch_s=0.0,
            )
            return await live(agent, vlm_url, stop_when=lambda: vlm_bodies)
        finally:
            await executor.aclose()

    with JsonHTTPServer(vm) as server, MockOpenAI(reply) as mock:
        rewards = run(scenario(server.url, mock.url))
        paths = server.paths()
    assert rewards == {}
    assert len(frame_calls) >= 4
    assert vlm_bodies and image_urls_of(vlm_bodies[0]["messages"])
    assert not any("launch" in path for path in paths)


def test_live_disconnect_popup_force_restarts_hearthstone_once(tmp_path):
    vlm_bodies = []

    def reply(body):
        vlm_bodies.append(body)
        return (
            "<think>关闭: 游戏连接中断 dialog visible.</think>\n"
            "<screen>DISCONNECT_POPUP</screen>\n<ui_action>WAIT</ui_action>"
        )

    power_log = tmp_path / "Power.log"
    power_log.write_text("", encoding="utf-8")
    tailer = PowerLogTailer(power_log, poll_interval_s=0.01, from_end=False)
    game = ScriptedGame(power_log)

    async def scenario(vlm_url):
        agent = BattlegroundsAgent(
            executor=game,
            tailer=tailer,
            duplex_enabled=True,
            duplex_controller=DuplexStreamController(
                game, tailer=tailer, capture_hz=40.0
            ),
            visual_ui_grounding=True,
            action_settle_s=0.02,
            relaunch_throttle_s=90.0,
            relaunch_wait_s=0.0,
            missing_window_relaunch_s=0.0,
        )
        await live(agent, vlm_url, stop_when=lambda: len(vlm_bodies) >= 2)

    with MockOpenAI(reply) as mock:
        run(scenario(mock.url))
    assert len(vlm_bodies) >= 2
    assert game.launch_history == [True]
    assert game.ui_clicks == []


def test_live_persistent_frame_failures_relaunch_without_force(tmp_path):
    class NoFrameGame(DryRunExecutor):
        async def capture_frame(self, width=640, height=360, quality=70):
            return None

    power_log = tmp_path / "Power.log"
    power_log.write_text("", encoding="utf-8")
    tailer = PowerLogTailer(power_log, poll_interval_s=0.01, from_end=False)
    game = NoFrameGame()

    async def scenario():
        agent = BattlegroundsAgent(
            executor=game,
            tailer=tailer,
            duplex_enabled=True,
            duplex_controller=DuplexStreamController(
                game, tailer=tailer, capture_hz=20.0
            ),
            visual_ui_grounding=True,
            action_settle_s=0.01,
            relaunch_throttle_s=90.0,
            relaunch_wait_s=0.0,
            missing_window_relaunch_s=0.0,
            frame_failure_relaunch_threshold=5,
        )
        await live(
            agent, "http://127.0.0.1:9/v1", stop_when=lambda: game.launch_history
        )

    run(scenario())
    assert game.launch_history == [False]


def test_live_frozen_screen_stuck_recoveries_force_restart_once(tmp_path):
    frozen = solid_jpeg((40, 40, 40), 64, 36)
    vlm_bodies = []

    def reply(body):
        vlm_bodies.append(body)
        return (
            "<think>Frozen popup misclassified.</think>\n<screen>GAME_OVER</screen>\n"
            "<ui_action>CLICK 0.50 0.50</ui_action>"
        )

    power_log = tmp_path / "Power.log"
    power_log.write_text("", encoding="utf-8")
    tailer = PowerLogTailer(power_log, poll_interval_s=0.005, from_end=False)
    game = ScriptedGame(power_log, frame_provider=lambda w, h, q, step: frozen)

    async def scenario(vlm_url):
        agent = BattlegroundsAgent(
            executor=game,
            tailer=tailer,
            duplex_enabled=True,
            duplex_controller=DuplexStreamController(
                game,
                tailer=tailer,
                capture_hz=20.0,
                diff_gate=FrameDiffGate(max_idle_interval_s=0.0),
                stuck_click_threshold=2,
                stuck_frame_diff_threshold=0.05,
                stuck_force_restart_threshold=5,
            ),
            visual_ui_grounding=True,
            action_settle_s=0.005,
            relaunch_throttle_s=90.0,
            stuck_force_restart_throttle_s=180.0,
            relaunch_wait_s=0.0,
            missing_window_relaunch_s=0.0,
        )
        await live(agent, vlm_url, stop_when=lambda: len(vlm_bodies) >= 22)

    with MockOpenAI(reply) as mock:
        run(scenario(mock.url))
    assert len(vlm_bodies) >= 22
    assert game.launch_history == [True]


def test_dataset_records_dry_run_turns_with_frames_and_episode_outcome(tmp_path):
    dataset_dir = tmp_path / "agent_sft_ds"
    recorder = BattlegroundsSFTDatasetRecorder(
        dataset_dir,
        model_name="mock-vlm",
        mode="dry-run",
        duplex=True,
        run_id="run-agent-test",
    )
    agent = BattlegroundsAgent(
        executor=DryRunExecutor(),
        dataset_recorder=recorder,
        model_name="mock-vlm",
        policy_version="v2",
        adapter_path=str(tmp_path / "adapter.safetensors"),
        attach_frames=True,
        duplex_enabled=True,
    )
    with MockOpenAI() as mock:
        rewards = run(play(agent, mock, {"mode": "dry-run", "seed": 7, "max_turns": 2}))
    assert rewards
    turns = read_jsonl_records(dataset_dir / "sft_turns.jsonl")
    [episode] = read_jsonl_records(dataset_dir / "episodes.jsonl")
    assert len(turns) == episode["turns_count"] >= 2
    for turn in turns:
        assert turn["policy_version"] == "v2"
        assert turn["placement"] == episode["placement"]
        assert turn["turn_reward"] is not None
        [image] = turn["images"]
        assert (dataset_dir / image).stat().st_size > 0
    assert list((dataset_dir / "episodes_live").glob("*.jsonl")) == []


def test_dataset_records_only_gameplay_turns_not_lobby_ui(tmp_path, vision_ocr):
    dataset_dir = tmp_path / "live_sft_ds"
    recorder = BattlegroundsSFTDatasetRecorder(
        dataset_dir, model_name="mock-vlm", mode="vm", duplex=True
    )
    power_log = tmp_path / "Power.log"
    power_log.write_text("", encoding="utf-8")
    tailer = PowerLogTailer(power_log, poll_interval_s=0.01, from_end=False)
    ui_prompts = []

    def reply(body):
        if is_ui_prompt(body):
            ui_prompts.append(body)
            return (
                "<think>Clicking Play in lobby.</think>\n<screen>BG_LOBBY</screen>\n"
                "<ui_action>CLICK 0.805 0.795</ui_action>"
            )
        return end_turn_reply(body)

    def finish_after_first_action(g, _chosen):
        if len(g.actions) == 1:
            g.append(REALISTIC_POWER_LOG_PHASE2)

    game = ScriptedGame(
        power_log,
        on_ui_click=lambda g: g.append(REALISTIC_POWER_LOG),
        on_action=finish_after_first_action,
    )

    async def scenario(vlm_url):
        agent = BattlegroundsAgent(
            executor=game,
            tailer=tailer,
            dataset_recorder=recorder,
            model_name="mock-vlm",
            policy_version="v3",
            action_settle_s=0.01,
            duplex_enabled=True,
            attach_frames=True,
            visual_ui_grounding=True,
            duplex_controller=DuplexStreamController(
                game, tailer=tailer, capture_hz=10.0
            ),
        )
        await live(agent, vlm_url)

    with MockOpenAI(reply) as mock:
        run(scenario(mock.url))
    assert ui_prompts
    turns = read_jsonl_records(dataset_dir / "sft_turns.jsonl")
    assert turns
    for turn in turns:
        assert turn["phase"] in ("recruiting", "hero_select")
        assert "BG_LOBBY" not in turn["raw_response"]


def test_live_noop_guard_suppresses_repeated_ineffective_action(tmp_path):
    log_dir = tmp_path / "noop_logs" / "Hearthstone_2026_12_20_11_30_00"
    log_dir.mkdir(parents=True)
    power_log = log_dir / "Power.log"
    power_log.write_text(REALISTIC_POWER_LOG, encoding="utf-8")
    menus = []

    def reply(body):
        menus.append([ln for ln in user_text_of(body).splitlines() if ln[:1] == "["])
        return "<think>Pick action 0.</think>\n<action>0</action>"

    def finish_on_third_action(g, _chosen):
        if len(g.actions) == 3:
            g.append(REALISTIC_POWER_LOG_PHASE2)

    game = ScriptedGame(power_log, on_action=finish_on_third_action)

    async def scenario(vlm_url):
        agent = BattlegroundsAgent(
            executor=game,
            tailer=PowerLogTailer(tmp_path / "noop_logs", poll_interval_s=0.005),
            action_settle_s=0.005,
            max_steps_per_turn=6,
            noop_repeat_suppress_threshold=2,
        )
        await live(agent, vlm_url, mode="live")

    with MockOpenAI(reply) as mock:
        run(scenario(mock.url))
    labels = [a.label for a in game.actions]
    assert len(labels) == 3
    assert labels[0] == labels[1] != labels[2]
    assert not any("Alleycat" in item for item in menus[2])


def test_live_waits_for_client_animation_before_acting(tmp_path):
    log_dir = tmp_path / "tw_sync_logs" / "Hearthstone_2026_12_20_11_35_00"
    log_dir.mkdir(parents=True)
    power_log = log_dir / "Power.log"
    power_log.write_text(TIMEWARPED_SHOP_AWAITING_CLIENT + "\n", encoding="utf-8")
    game = ScriptedGame(
        power_log,
        on_action=lambda g, _a: g.append(
            gs("TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE")
        ),
    )
    released_at = []

    async def scenario(vlm_url):
        agent = BattlegroundsAgent(
            executor=game,
            tailer=PowerLogTailer(tmp_path / "tw_sync_logs", poll_interval_s=0.01),
            action_settle_s=0.005,
            max_combat_anim_wait_s=5.0,
        )

        async def release_ui():
            await asyncio.sleep(0.08)
            released_at.append(time.monotonic())
            game.append(gs("id=4 BEGIN", "ChoiceCardMgr.WaitThenShowChoices"))

        releaser = asyncio.create_task(release_ui())
        await live(agent, vlm_url, mode="live")
        await releaser

    with MockOpenAI() as mock:
        run(scenario(mock.url))
    assert [a.action_type for a in game.actions] == ["BUY_TIMEWARPED"]
    assert game.action_times[0] >= released_at[0]


def test_live_placeholder_game_without_recruit_turn_registers_no_match(tmp_path):
    log_dir = tmp_path / "ghost_logs" / "Hearthstone_2026_12_20_11_40_00"
    log_dir.mkdir(parents=True)
    (log_dir / "Power.log").write_text(GHOST_PLACEHOLDER_GAME + "\n", encoding="utf-8")
    fake = SupabaseFake()

    async def scenario(vlm_url):
        telemetry = make_client(tmp_path, fake)
        agent = BattlegroundsAgent(
            executor=DryRunExecutor(),
            tailer=PowerLogTailer(tmp_path / "ghost_logs", poll_interval_s=0.01),
            telemetry=telemetry,
            action_settle_s=0.005,
        )
        deadline = time.monotonic() + 0.05
        await live(
            agent, vlm_url, mode="live", stop_when=lambda: time.monotonic() > deadline
        )
        rows = telemetry.read_table("bg_matches")
        await telemetry.aclose()
        return rows

    with MockOpenAI() as mock:
        rows = run(scenario(mock.url))
    assert rows == []
    assert match_writes(fake) == []


def publish_stream_url(url_file, content):
    staged = url_file.with_name(url_file.name + ".tmp")
    staged.write_text(content, encoding="utf-8")
    os.replace(staged, url_file)


@pytest.mark.parametrize(
    "published, expected_url",
    [
        ("https://hb-one.trycloudflare.com/stream.mjpg\n", "hb-one"),
        ("https://hb-two.trycloudflare.com/stream.mjpg\n", "hb-two"),
        ("", None),
        ("http://127.0.0.1:8788/stream.mjpg", None),
    ],
)
def test_status_heartbeats_publish_current_stream_url_file(
    tmp_path, published, expected_url
):
    url_file = tmp_path / "live-stream-url.txt"
    fake = SupabaseFake()

    async def scenario(vlm_url):
        telemetry = make_client(tmp_path, fake)
        agent = BattlegroundsAgent(
            telemetry=telemetry,
            stream_bilibili_room="22637261",
            stream_url_file=url_file,
        )
        publish_stream_url(url_file, "https://stale.trycloudflare.com/stream.mjpg")
        await agent.run(
            {"mode": "dry-run", "seed": 3, "max_turns": 1},
            base_url=vlm_url,
            api_key="test-key",
        )
        fake.requests.clear()
        publish_stream_url(url_file, published)
        await agent.run(
            {"mode": "dry-run", "seed": 4, "max_turns": 1},
            base_url=vlm_url,
            api_key="test-key",
        )
        await telemetry.aclose()

    with MockOpenAI() as mock:
        run(scenario(mock.url))
    streams = [
        body["current_board"]["duplex"]["stream"]
        for body in fake.bodies("bg_agent_status", "POST")
        if isinstance(body.get("current_board"), dict)
        and "duplex" in body["current_board"]
    ]
    assert streams
    for stream in streams:
        assert stream["bilibili_room_id"] == "22637261"
        if expected_url is None:
            assert "live_mjpeg_url" not in stream
        else:
            assert stream["live_mjpeg_url"] == (
                f"https://{expected_url}.trycloudflare.com/stream.mjpg"
            )


def test_multimodal_dry_run_attaches_frames_and_reports_hybrid_duplex(tmp_path):
    fake = SupabaseFake()

    async def scenario(vlm_url):
        telemetry = make_client(tmp_path, fake)
        agent = BattlegroundsAgent(
            executor=DryRunExecutor(),
            telemetry=telemetry,
            duplex_enabled=True,
            multimodal_train=True,
            capture_hz=2.5,
        )
        await agent.run(
            {"mode": "dry-run", "seed": 5, "max_turns": 1},
            base_url=vlm_url,
            api_key="test-key",
        )
        await telemetry.aclose()

    with MockOpenAI() as mock:
        run(scenario(mock.url))
        bodies = list(mock.bodies)
    assert bodies
    for body in bodies:
        urls = image_urls_of(body["messages"])
        assert urls and all(u.startswith("data:image/jpeg;base64,") for u in urls)
    blocks = visual_duplex_blocks(fake, "hybrid")
    assert blocks
    for block in blocks:
        assert block["enabled"] is True and block["multimodal_train"] is True
    turns = fake.bodies("bg_turns", "POST")
    assert turns
    for turn in turns:
        snapshot = turn["board_snapshot"]
        if isinstance(snapshot, str):
            snapshot = json.loads(snapshot)
        assert snapshot["duplex"]["multimodal_train"] is True


async def seeded_mmr_client(tmp_path, fake, mmr):
    telemetry = make_client(tmp_path, fake)
    await telemetry.upsert_agent_status(
        phase="matching",
        is_live=True,
        mmr=mmr,
        policy_version="v1",
        training_step=0,
        uptime_seconds=1.0,
        executor_mode="dry-run",
    )
    return telemetry


def test_mmr_carries_across_matches_and_lobby_rating_backfills_last_match(
    tmp_path, vision_ocr
):
    fake = SupabaseFake()
    power_log = tmp_path / "Power.log"
    power_log.write_text("", encoding="utf-8")
    vlm_bodies = []

    def reply(body):
        if is_ui_prompt(body):
            vlm_bodies.append(body)
            return (
                "<think>Rating is shown.</think>\n<screen>BG_LOBBY</screen>\n"
                "<rating>640</rating>\n<ui_action>WAIT</ui_action>"
            )
        return mock_decision_content(user_text_of(body))

    async def scenario(vlm_url):
        telemetry = await seeded_mmr_client(tmp_path, fake, 572)
        agent = BattlegroundsAgent(
            tailer=PowerLogTailer(power_log, poll_interval_s=0.01, from_end=False),
            telemetry=telemetry,
            duplex_enabled=True,
            action_settle_s=0.02,
        )
        seen = {"constructed": agent.current_mmr}
        await agent.run(
            {"mode": "dry-run", "seed": 2, "max_turns": 1, "match_id": "bg-live-1"},
            base_url=vlm_url,
            api_key="test-key",
        )
        seen["pending_row"] = rows_by_id(telemetry)["bg-live-1"]
        fake.requests.clear()
        await live(agent, vlm_url, stop_when=lambda: len(vlm_bodies) >= 3)
        seen["after_lobby"] = agent.current_mmr
        seen["backfilled_row"] = rows_by_id(telemetry)["bg-live-1"]
        seen["lobby_status_mmrs"] = [
            b["mmr"] for b in fake.bodies("bg_agent_status", "POST")
        ]
        seen["patches"] = [
            (r["query"], r["body"])
            for r in fake.requests
            if r["method"] == "PATCH" and r["table"] == "bg_matches"
        ]
        await agent.run(
            {"mode": "dry-run", "seed": 3, "max_turns": 1, "match_id": "bg-live-2"},
            base_url=vlm_url,
            api_key="test-key",
        )
        seen["next_row"] = rows_by_id(telemetry)["bg-live-2"]
        seen["restarted"] = BattlegroundsAgent(telemetry=telemetry).current_mmr
        await telemetry.aclose()
        return seen

    with MockOpenAI(reply) as mock:
        seen = run(scenario(mock.url))
    assert seen["constructed"] == 572
    pending = seen["pending_row"]
    assert (pending["mmr_before"], pending["mmr_after"], pending["mmr_delta"]) == (
        572,
        None,
        None,
    )
    assert seen["after_lobby"] == 640
    assert seen["lobby_status_mmrs"] and seen["lobby_status_mmrs"][-1] == 640
    assert seen["patches"] == [
        ("id=eq.bg-live-1", {"mmr_before": 572, "mmr_after": 640, "mmr_delta": 68})
    ]
    backfilled = seen["backfilled_row"]
    assert (backfilled["mmr_after"], backfilled["mmr_delta"]) == (640, 68)
    assert seen["next_row"]["mmr_before"] == 640
    assert seen["restarted"] == 640


def test_finalized_match_is_never_reopened_by_a_later_start(tmp_path):
    fake = SupabaseFake()

    async def scenario(vlm_url):
        telemetry = make_client(tmp_path, fake)
        config = {"mode": "dry-run", "seed": 9, "max_turns": 2, "match_id": "bg-done"}
        await BattlegroundsAgent(telemetry=telemetry).run(
            config, base_url=vlm_url, api_key="test-key"
        )
        first = rows_by_id(telemetry)["bg-done"]
        fake.requests.clear()
        restarted = BattlegroundsAgent(telemetry=telemetry)
        await restarted.run(config, base_url=vlm_url, api_key="test-key")
        await restarted.run(config, base_url=vlm_url, api_key="test-key")
        rows = rows_by_id(telemetry)
        await telemetry.aclose()
        return first, rows

    with MockOpenAI() as mock:
        first, rows = run(scenario(mock.url))
    assert first["ended_at"] is not None
    assert rows["bg-done"]["ended_at"] is not None
    writes = match_writes(fake)
    assert writes
    assert all(body.get("ended_at") is not None for body in writes)


def _synthetic_main_menu_jpeg(size: tuple[int, int] = (640, 360)) -> bytes:
    import io

    from PIL import Image, ImageDraw

    w, h = size
    im = Image.new("RGB", (w, h), (22, 36, 66))
    draw = ImageDraw.Draw(im)
    draw.rectangle(
        [int(0.18 * w), int(0.05 * h), int(0.82 * w), int(0.78 * h)],
        fill=(138, 86, 42),
    )
    draw.rectangle(
        [int(0.39 * w), int(0.27 * h), int(0.61 * w), int(0.56 * h)],
        fill=(92, 60, 32),
    )
    for by in (0.305, 0.376, 0.448, 0.520):
        draw.rectangle(
            [
                int(0.41 * w),
                int((by - 0.020) * h),
                int(0.59 * w),
                int((by + 0.020) * h),
            ],
            fill=(185, 168, 145),
        )
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def test_in_match_crash_triggers_stage2_bnet_recycle_and_orphan_finalize(tmp_path):
    from skydive.executor import BoardGeometry, CapturedFrame

    geom = BoardGeometry(width=1920, height=1200)
    menu_jpg = _synthetic_main_menu_jpeg((640, 360))

    class _CrashExecutor(DryRunExecutor):
        def __init__(self) -> None:
            super().__init__(geometry=geom)
            self.stage1_calls = 0
            self.window_present = False

        async def health(self):
            return {
                "ok": True,
                "hearthstone_window": {"width": 1920.0, "height": 1200.0}
                if self.window_present
                else None,
            }

        async def launch_hearthstone(self, *, force_restart: bool = False) -> bool:
            self.stage1_calls += 1
            return True

        async def capture_frame(
            self, *, width: int = 640, height: int = 360, quality: int = 70
        ) -> CapturedFrame | None:
            if not self.window_present:
                return None
            return CapturedFrame(
                jpeg_bytes=menu_jpg,
                width=width,
                height=height,
                latency_ms=5.0,
                timestamp=time.time(),
            )

    power_log = tmp_path / "Power.log"
    power_log.write_text(REALISTIC_POWER_LOG, encoding="utf-8")

    stage2_calls = 0
    exec_mid = _CrashExecutor()

    async def fake_recycle() -> bool:
        nonlocal stage2_calls
        stage2_calls += 1
        exec_mid.window_present = True
        return True

    async def scenario():
        tailer = PowerLogTailer(power_log, poll_interval_s=0.01)
        ctrl = DuplexStreamController(exec_mid, tailer=tailer, capture_hz=10.0)
        agent = BattlegroundsAgent(
            executor=exec_mid,
            tailer=tailer,
            duplex_controller=ctrl,
            duplex_enabled=True,
            visual_ui_grounding=True,
            missing_window_relaunch_s=0.03,
            relaunch_escalate_after_s=0.0,
            relaunch_throttle_s=0.0,
            relaunch_wait_s=0.0,
            recycle_bnet_fn=fake_recycle,
            action_settle_s=0.01,
            max_total_steps=5,
        )
        await agent.run(
            {"mode": "vm", "drain_stale_log": False},
            base_url="http://127.0.0.1:1/v1",
            api_key="test",
        )
        return tailer.state.phase, agent.last_match_summary

    phase, summary = run(scenario())
    assert exec_mid.stage1_calls >= 2
    assert stage2_calls == 1
    assert phase == "game_over"
    assert summary is not None


def test_archon_training_pause_on_inference_timeout_publishes_training_phase(tmp_path):
    import httpx

    fake = SupabaseFake()
    power_log = tmp_path / "Power.log"
    power_log.write_text(REALISTIC_POWER_LOG, encoding="utf-8")

    statuses = [
        {"version": 0, "steps": 0, "queued": 0, "submitted": {"groups": 4}},
        {"version": 0, "steps": 0, "queued": 0, "submitted": {"groups": 4}},
        {"version": 1, "steps": 1, "queued": 0, "submitted": {"groups": 4}},
    ]
    status_idx = 0
    chat_calls = 0

    async def fake_status():
        nonlocal status_idx
        out = statuses[min(status_idx, len(statuses) - 1)]
        status_idx += 1
        return out

    def chat_handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls
        chat_calls += 1
        if chat_calls == 1:
            raise httpx.ReadTimeout("archon training step busy")
        return httpx.Response(
            200,
            json={
                "id": f"chat-{chat_calls}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "default",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "<think>End turn.</think>\n<action>0</action>",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async def scenario():
        telemetry = make_client(tmp_path, fake)
        tailer = PowerLogTailer(power_log, poll_interval_s=0.01)
        agent = BattlegroundsAgent(
            executor=DryRunExecutor(),
            tailer=tailer,
            telemetry=telemetry,
            archon_status_fn=fake_status,
            training_poll_interval_s=0.05,
            action_settle_s=0.01,
            max_total_steps=1,
        )
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(chat_handler)
        ) as http:
            await agent.run(
                {"mode": "vm", "drain_stale_log": False},
                base_url="http://archon.test/v1",
                api_key="test",
                http_client=http,
            )
        await telemetry.aclose()
        return agent

    agent = run(scenario())
    assert status_idx == 3
    assert agent.policy_version == "v1"
    assert agent.training_step == 1
    assert any(
        body.get("phase") == "training"
        for body in fake.bodies("bg_agent_status", "POST")
    )
