"""Comprehensive unit & integration tests for skydive."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts.bg_smoke_check import _check_archon, _print_human, run_smoke_check
from scripts.bg_vm_executor import create_server as create_vm_server
from scripts.run_bg_online_rl import (
    build_arg_parser,
    normalize_algorithm,
    run_online_rl,
)
from skydive.agent import BattlegroundsAgent
from skydive.cards import CardDatabase
from skydive.executor import (
    BoardGeometry,
    DryRunExecutor,
    LocalMacExecutor,
    Point,
    VMHttpExecutor,
    action_to_commands,
    bezier_path,
    check_accessibility_trusted,
    detect_hearthstone_window_bounds,
    detect_hearthstone_window_info,
)
from skydive.playbook import PlaybookStore
from skydive.power_log import (
    DEFAULT_POWER_LOG_DIRS,
    BattlegroundsState,
    HandCardState,
    HeroState,
    MinionState,
    PowerLogParser,
    PowerLogTailer,
    check_log_config,
    discover_default_power_log,
    discover_latest_power_log,
)
from skydive.reward import (
    PLACEMENT_REWARDS,
    StepOutcome,
    build_turn_group_ids,
    combat_hp_reward,
    compute_step_rewards,
    placement_reward,
    turn_bucket,
)
from skydive.state_prompt import (
    build_prompt,
    estimate_tokens,
    format_state_text,
    generate_legal_actions,
    parse_decision,
)
from skydive.telemetry import (
    TABLE_COLUMNS,
    VALID_AGENT_PHASES,
    VALID_TRAINING_ALGORITHMS,
    SupabaseTelemetryClient,
)

# ---------------------------------------------------------------------------
# Realistic synthetic Battlegrounds Power.log fixture
# ---------------------------------------------------------------------------

def _gs(body: str, src: str = "GameState.DebugPrintPower") -> str:
    return f"D 18:00:01.0000001 {src}() - {body}"


REALISTIC_POWER_LOG = "\n".join(
    [
        _gs("CREATE_GAME"),
        _gs("    GameEntity EntityID=1"),
        _gs("        tag=CARDTYPE value=GAME"),
        _gs("        tag=TURN value=1"),
        _gs("        tag=STEP value=MAIN_READY"),
        _gs(
            "    Player EntityID=2 PlayerID=1 "
            "GameAccountId=[hi=144115193835963207 lo=99]"
        ),
        _gs("        tag=CONTROLLER value=1"),
        _gs("        tag=HERO_ENTITY value=64"),
        _gs("        tag=RESOURCES value=3"),
        _gs("        tag=RESOURCES_USED value=0"),
        _gs("        tag=PLAYER_TECH_LEVEL value=1"),
        _gs("    Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=0]"),
        _gs("        tag=CONTROLLER value=2"),
        _gs("        tag=BACON_DUMMY_PLAYER value=1"),
        _gs("PlayerID=1, PlayerName=TestHero", "GameState.DebugPrintGame"),
        _gs("PlayerID=2, PlayerName=Bartender Bob", "GameState.DebugPrintGame"),
        _gs("CREATE_GAME", "PowerTaskList.DebugPrintPower"),
        _gs("FULL_ENTITY - Creating ID=64 CardID=TB_BaconShop_HERO_22"),
        _gs("    tag=CONTROLLER value=1"),
        _gs("    tag=CARDTYPE value=HERO"),
        _gs("    tag=HEALTH value=30"),
        _gs("    tag=ARMOR value=10"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("FULL_ENTITY - Creating ID=65 CardID=TB_BaconShop_HP_022"),
        _gs("    tag=CONTROLLER value=1"),
        _gs("    tag=CARDTYPE value=HERO_POWER"),
        _gs("    tag=COST value=0"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("FULL_ENTITY - Creating ID=66 CardID=TB_BaconShopTechUp02_Button"),
        _gs("    tag=CONTROLLER value=2"),
        _gs("    tag=CARDTYPE value=GAME_MODE_BUTTON"),
        _gs("    tag=COST value=5"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("FULL_ENTITY - Creating ID=71 CardID=CFM_315"),
        _gs("    tag=CONTROLLER value=2"),
        _gs("    tag=CARDTYPE value=MINION"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("    tag=ZONE_POSITION value=1"),
        _gs("    tag=ATK value=1"),
        _gs("    tag=HEALTH value=1"),
        _gs("    tag=COST value=3"),
        _gs("    tag=CARDRACE value=20"),
        _gs("    tag=TAUNT value=1"),
        _gs("FULL_ENTITY - Creating ID=72 CardID=BGS_115"),
        _gs("    tag=CONTROLLER value=2"),
        _gs("    tag=CARDTYPE value=MINION"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("    tag=ZONE_POSITION value=2"),
        _gs("    tag=ATK value=2"),
        _gs("    tag=HEALTH value=2"),
        _gs("    tag=COST value=3"),
        _gs("    tag=DIVINE_SHIELD value=1"),
        _gs("    tag=FROZEN value=1"),
        _gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"),
    ]
) + "\n"

_ALLEYCAT_PLAY = (
    "[entityName=Alleycat id=71 zone=PLAY zonePos=1 cardId=CFM_315 player=2]"
)
_ALLEYCAT_HAND = (
    "[entityName=Alleycat id=71 zone=HAND zonePos=1 cardId=CFM_315 player=1]"
)
_ALLEYCAT_UNK = (
    "[entityName=UNKNOWN ENTITY [cardType=INVALID] "
    "id=71 zone=HAND zonePos=1 cardId= player=1]"
)
_SELLEMENTAL_PLAY = (
    "[entityName=Sellemental id=72 zone=PLAY zonePos=2 cardId=BGS_115 player=2]"
)
_OPP_HERO = (
    "[entityName=A. F. Kay id=90 zone=PLAY zonePos=0 "
    "cardId=TB_BaconShop_HERO_16 player=2]"
)
_MY_HERO = (
    "[entityName=The Lich King id=64 zone=PLAY zonePos=0 "
    "cardId=TB_BaconShop_HERO_22 player=1]"
)

REALISTIC_POWER_LOG_PHASE2 = "\n".join(
    [
        _gs(f"BLOCK_START BlockType=PLAY Entity={_ALLEYCAT_PLAY}"),
        _gs("    TAG_CHANGE Entity=TestHero tag=RESOURCES_USED value=3"),
        _gs(f"    TAG_CHANGE Entity={_ALLEYCAT_PLAY} tag=CONTROLLER value=1"),
        _gs(f"    TAG_CHANGE Entity={_ALLEYCAT_HAND} tag=ZONE value=HAND"),
        _gs("BLOCK_END"),
        _gs(f"SHOW_ENTITY - Updating Entity={_ALLEYCAT_UNK} CardID=CFM_315"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("    tag=ZONE_POSITION value=1"),
        _gs("    tag=REBORN value=1"),
        _gs(f"HIDE_ENTITY - Entity={_SELLEMENTAL_PLAY} tag=ZONE value=SETASIDE"),
        _gs("FULL_ENTITY - Creating ID=90 CardID=TB_BaconShop_HERO_16"),
        _gs("    tag=CONTROLLER value=2"),
        _gs("    tag=CARDTYPE value=HERO"),
        _gs("    tag=HEALTH value=30"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("TAG_CHANGE Entity=TestHero tag=BACON_IN_COMBAT value=1"),
        _gs(f"TAG_CHANGE Entity={_OPP_HERO} tag=DAMAGE value=6"),
        _gs(f"TAG_CHANGE Entity={_MY_HERO} tag=DAMAGE value=2"),
        _gs("TAG_CHANGE Entity=TestHero tag=BACON_IN_COMBAT value=0"),
        _gs("TAG_CHANGE Entity=TestHero tag=RESOURCES value=4"),
        _gs("TAG_CHANGE Entity=TestHero tag=RESOURCES_USED value=0"),
        _gs("TAG_CHANGE Entity=TestHero tag=PLAYER_TECH_LEVEL value=2"),
        _gs("TAG_CHANGE Entity=TestHero tag=PLAYER_LEADERBOARD_PLACE value=2"),
        _gs("TAG_CHANGE Entity=TestHero tag=PLAYSTATE value=LOST"),
    ]
) + "\n"


# ---------------------------------------------------------------------------
# 1. Power.log Parser, Cards & Tailer Tests
# ---------------------------------------------------------------------------


def test_cards_offline_and_local_cache(tmp_path: Path):
    db_default = CardDatabase(cache_path=tmp_path / "nonexistent.json")
    assert db_default.get_name("CFM_315") == "Alleycat"
    # Unknown card falls back gracefully to card_id offline
    unknown = db_default.resolve("BG99_CUSTOM_XYZ")
    assert unknown.name == "BG99_CUSTOM_XYZ"

    # Local HearthstoneJSON cache overrides/extends metadata
    cache_file = tmp_path / "cards.json"
    cache_file.write_text(
        json.dumps(
            [
                {
                    "id": "BG99_CUSTOM_XYZ",
                    "name": "Turbo Murloc",
                    "type": "MINION",
                    "races": ["MURLOC"],
                    "techLevel": 4,
                    "text": "<b>Battlecry:</b> Give +2/+2.",
                }
            ]
        ),
        encoding="utf-8",
    )
    db_cached = CardDatabase(cache_path=cache_file)
    info = db_cached.resolve("BG99_CUSTOM_XYZ")
    assert info.name == "Turbo Murloc"
    assert info.minion_type == "Murloc"
    assert info.tech_level == 4
    assert "<b>" not in info.text


def test_power_log_full_lifecycle():
    parser = PowerLogParser()
    events1 = parser.feed_lines(REALISTIC_POWER_LOG.splitlines())
    assert any(e.kind == "game_started" for e in events1)

    s1 = parser.state
    assert s1.phase == "recruiting"
    assert s1.turn == 1
    assert s1.local_player_id == 1
    assert s1.bob_player_id == 2
    assert s1.gold == 3
    assert s1.max_gold == 3
    assert s1.tavern_tier == 1
    assert s1.upgrade_cost == 5
    assert s1.hero is not None
    assert s1.hero.name == "The Lich King"
    assert s1.hero.health == 30
    assert s1.hero.armor == 10
    assert s1.hero.effective_hp == 40
    assert s1.hero.hero_power_name == "Reborn Rites"
    assert len(s1.shop) == 2
    assert s1.shop[0].name == "Alleycat"
    assert "Taunt" in s1.shop[0].keywords
    assert s1.shop[0].minion_type == "Beast"
    assert s1.shop[1].name == "Sellemental"
    assert "Divine Shield" in s1.shop[1].keywords
    assert s1.shop_frozen is True

    # Feed buy, play, hide, combat, turn 2, and game over
    events2 = parser.feed_lines(REALISTIC_POWER_LOG_PHASE2.splitlines())
    event_kinds = [e.kind for e in events2]
    assert "combat_ended" in event_kinds
    assert "game_over" in event_kinds

    s2 = parser.state
    assert s2.phase == "game_over"
    assert s2.placement == 2
    assert s2.tavern_tier == 2
    assert s2.gold == 4
    assert len(s2.board) == 1
    assert s2.board[0].name == "Alleycat"
    assert "Reborn" in s2.board[0].keywords
    assert len(s2.shop) == 0  # Sellemental was hidden to SETASIDE
    assert s2.last_opponent_damage_dealt == 6
    assert s2.last_player_damage_taken == 2
    assert s2.last_combat_hp_delta == 4


def test_power_log_discover_choices():
    parser = PowerLogParser()
    parser.feed_lines(REALISTIC_POWER_LOG.splitlines())
    choice_src = "GameState.DebugPrintEntityChoices"
    choice_lines = [
        _gs(
            "id=5 Player=TestHero TaskList=20 ChoiceType=GENERAL CountMin=1 CountMax=1",
            choice_src,
        ),
        _gs(
            "  Entities[0]=[entityName=Alleycat id=71 zone=SETASIDE "
            "zonePos=0 cardId=CFM_315 player=1]",
            choice_src,
        ),
        _gs(
            "  Entities[1]=[entityName=Sellemental id=72 zone=SETASIDE "
            "zonePos=0 cardId=BGS_115 player=1]",
            choice_src,
        ),
    ]
    parser.feed_lines(choice_lines)
    assert len(parser.state.discover_options) == 2
    assert parser.state.discover_options[0].name == "Alleycat"

    # Discover masks all other legal actions
    legal = generate_legal_actions(parser.state)
    assert len(legal) == 2
    assert all(a.action_type == "DISCOVER" for a in legal)

    parser.feed_line("D 18:01:05.000 GameState.SendChoices() - id=5 ChoiceType=GENERAL")
    assert len(parser.state.discover_options) == 0


def test_power_log_discovery_and_tailer(tmp_path: Path):
    old_dir = tmp_path / "Hearthstone_2026_12_17_10_00_00"
    new_dir = tmp_path / "Hearthstone_2026_12_18_12_00_00"
    old_dir.mkdir()
    new_dir.mkdir()
    old_log = old_dir / "Power.log"
    new_log = new_dir / "Power.log"
    old_log.write_text("old\n", encoding="utf-8")
    os.utime(old_log, (1000, 1000))
    new_log.write_text(REALISTIC_POWER_LOG, encoding="utf-8")
    os.utime(new_log, (2000, 2000))

    assert discover_latest_power_log(tmp_path) == new_log

    tailer = PowerLogTailer(tmp_path)
    events = tailer.poll_once()
    assert any(e.kind == "game_started" for e in events)
    assert tailer.state.phase == "recruiting"

    # Append phase 2 incrementally
    with new_log.open("a", encoding="utf-8") as fh:
        fh.write(REALISTIC_POWER_LOG_PHASE2)
    events2 = tailer.poll_once()
    assert any(e.kind == "game_over" for e in events2)
    assert tailer.state.placement == 2


def test_check_log_config_readonly(tmp_path: Path):
    cfg = tmp_path / "log.config"
    assert check_log_config(cfg)["ready"] is False
    cfg.write_text("[Power]\nLogLevel=1\nFilePrinting=True\n", encoding="utf-8")
    res = check_log_config(cfg)
    assert res["exists"] is True
    assert res["power_section"] is True
    assert res["file_printing"] is True
    assert res["ready"] is True


# ---------------------------------------------------------------------------
# 2. State Prompt, Legal Actions & Strict Parser Tests
# ---------------------------------------------------------------------------


def test_legal_actions_prompt_budget_and_strict_parser():
    state = BattlegroundsState(
        turn=5,
        phase="recruiting",
        hero=HeroState(
            entity_id=64,
            card_id="TB_BaconShop_HERO_22",
            name="The Lich King",
            health=28,
            max_health=30,
            armor=4,
            hero_power_id=65,
            hero_power_name="Reborn Rites",
            hero_power_cost=0,
            hero_power_exhausted=False,
        ),
        gold=7,
        max_gold=7,
        tavern_tier=2,
        upgrade_cost=6,
        refresh_cost=1,
        board=[
            MinionState(
                101,
                "CFM_315",
                "Alleycat",
                1,
                3,
                3,
                3,
                minion_type="Beast",
                keywords=["Reborn"],
            ),
            MinionState(
                102,
                "BGS_071",
                "Deflect-o-Bot",
                2,
                5,
                4,
                4,
                minion_type="Mech",
                keywords=["Divine Shield"],
            ),
        ],
        hand=[
            HandCardState(
                201, "BGS_115", "Sellemental", 1, "MINION", 0, 2, 2, "Elemental"
            ),
            HandCardState(
                202, "BG20_GEM", "Blood Gem", 2, "SPELL", 0, needs_target=True
            ),
        ],
        shop=[
            MinionState(
                301, "BGS_028", "Deck Swabbie", 1, 2, 2, 2, cost=3, minion_type="Pirate"
            ),
            MinionState(
                302,
                "BG20_100",
                "Sun-Bacon Relaxer",
                2,
                1,
                2,
                2,
                cost=3,
                minion_type="Quilboar",
            ),
        ],
    )

    actions = generate_legal_actions(state)
    action_types = {a.action_type for a in actions}
    assert {
        "BUY",
        "PLAY",
        "SELL",
        "REORDER",
        "UPGRADE",
        "REFRESH",
        "FREEZE",
        "HERO_POWER",
        "END_TURN",
    } <= action_types
    assert [a.action_id for a in actions] == list(range(len(actions)))
    # Deterministic on repeated calls
    assert generate_legal_actions(state) == actions

    # Prompt stays strictly <= 1200 tokens even with many verbose playbook rules
    long_rules = [
        f"Heuristic #{i}: prioritize tempo and triple efficiency on tavern tiers."
        for i in range(40)
    ]
    messages = build_prompt(state, actions, long_rules, max_prompt_tokens=1200)
    total_tokens = sum(estimate_tokens(m["content"]) for m in messages)
    assert total_tokens <= 1200

    # Strict parser tests
    ok = parse_decision(
        "<think>Buy Deck Swabbie for economy.</think>\n<action>0</action>", actions
    )
    assert ok.valid is True
    assert ok.action_id == 0
    assert ok.action == actions[0]
    assert "Deck Swabbie" in ok.think_text

    out_of_range = parse_decision("<think>Oops</think><action>999</action>", actions)
    assert out_of_range.valid is False
    assert out_of_range.action is None

    missing_tag = parse_decision("I think we should buy slot 1", actions)
    assert missing_tag.valid is False
    assert missing_tag.action_id is None


# ---------------------------------------------------------------------------
# 3. Coordinate Geometry, Bezier & Action Translation Tests
# ---------------------------------------------------------------------------


def test_board_geometry_centering_and_commands():
    geom = BoardGeometry(1280, 720)
    # 1 minion is centered at x=640
    assert geom.board_slot(0, 1) == Point(640.0, 400.0)
    # Symmetry for 2..7 minions
    for count in range(2, 8):
        left = geom.board_slot(0, count)
        right = geom.board_slot(count - 1, count)
        assert abs((left.x + right.x) / 2.0 - 640.0) < 1e-6
        assert left.x < right.x
        assert left.y == right.y == 400.0
    # Hand slots strictly increasing left-to-right
    for count in range(2, 11):
        xs = [geom.hand_slot(i, count).x for i in range(count)]
        assert xs == sorted(xs)
        assert len(set(xs)) == count

    # Bezier path endpoints match start/end exactly
    p0, p1 = Point(400.0, 265.0), Point(640.0, 620.0)
    pts = bezier_path(p0, p1, steps=16)
    assert len(pts) == 17
    assert pts[0] == p0
    assert pts[-1] == p1

    # Action-to-command conversion across action types
    state = BattlegroundsState(
        turn=1,
        phase="recruiting",
        gold=6,
        tavern_tier=1,
        upgrade_cost=5,
        shop=[MinionState(1, "CFM_315", "Alleycat", 1, 1, 1, 1, cost=3)],
        board=[MinionState(2, "BGS_115", "Sellemental", 1, 2, 2, 2)],
        hand=[HandCardState(3, "BGS_028", "Deck Swabbie", 1, "MINION", 0, 2, 2)],
    )
    for action in generate_legal_actions(state):
        cmds = action_to_commands(action, state, geom)
        assert len(cmds) == 1
        assert 0 <= cmds[0].x1 <= 1280
        assert 0 <= cmds[0].y1 <= 720


# ---------------------------------------------------------------------------
# 4. Reward Shaping, Credit Assignment & Loss Compatibility Tests
# ---------------------------------------------------------------------------


def test_rewards_and_turn_bucket_group_ids():
    # Placement reward table exact values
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
    assert placement_reward(1) == 1.0
    assert placement_reward(8) == -1.0
    assert placement_reward(None) == 0.0

    # Combat HP clipping to [-0.3, +0.3]
    assert combat_hp_reward(30, 0) == pytest.approx(0.3)
    assert combat_hp_reward(0, 30) == pytest.approx(-0.3)
    assert combat_hp_reward(9, 3) == pytest.approx(0.3)
    assert combat_hp_reward(6, 3) == pytest.approx(3 / 15)

    # Discounted credit assignment + wasted gold + truncation penalties
    steps = [
        StepOutcome("r1", turn=1, step_idx=0, action_type="BUY"),
        StepOutcome(
            "r2", turn=2, step_idx=1, action_type="END_TURN", unspent_gold_at_end_turn=3
        ),
        StepOutcome("r3", turn=6, step_idx=2, action_type="PLAY", truncated=True),
        StepOutcome("r4", turn=10, step_idx=3, action_type="END_TURN"),
    ]
    r_map = compute_step_rewards(
        steps,
        placement=1,
        gamma=0.9,
        turn_combat_deltas={1: 15, 2: -15},
    )
    assert set(r_map) == {"r1", "r2", "r3", "r4"}
    assert r_map["r4"] == pytest.approx(1.0)
    # r1 got discounted terminal (0.9^3 = 0.729) + combat win (+0.3)
    assert r_map["r1"] == pytest.approx(0.9**3 + 0.3, abs=1e-5)
    # r2: discounted terminal (0.81) - combat loss (0.3) - wasted gold (0.06)
    assert r_map["r2"] == pytest.approx(0.9**2 - 0.3 - 0.06, abs=1e-5)
    # r3 got discounted terminal (0.9) - truncation penalty (0.2)
    assert r_map["r3"] == pytest.approx(0.9 - 0.2, abs=1e-5)

    # Turn-bucket `group` ids for archon's /v1/rl/groups advantage normalization
    turns = [1, 4, 5, 8, 9, 12]
    gids = build_turn_group_ids(turns)
    assert gids == ["bg:early", "bg:early", "bg:mid", "bg:mid", "bg:late", "bg:late"]
    assert turn_bucket(4) == "early"
    assert turn_bucket(5) == "mid"
    assert turn_bucket(9) == "late"


# ---------------------------------------------------------------------------
# 5. PlaybookStore SQLite Tests
# ---------------------------------------------------------------------------


def test_playbook_store_cap_ema_and_retirement(tmp_path: Path):
    db = tmp_path / "playbook.sqlite3"
    store = PlaybookStore(db, max_active_rules=15)

    # Adding 17 rules keeps active count capped at 15
    added = [store.add_rule(f"Rule #{i}", confidence=0.5 + i * 0.01) for i in range(17)]
    active = store.get_active_rules()
    assert len(active) == 15
    retired = store.list_rules(status="retired")
    assert len(retired) == 2

    # Repeated 8th-place finishes automatically retire an underperforming rule
    target = added[-1]
    for _ in range(5):
        store.record_match_outcome([target.id], placement=8)
    updated_target = store.get_rule(target.id)
    assert updated_target is not None
    assert updated_target.matches_observed == 5
    assert updated_target.win_delta < -0.5
    assert updated_target.status == "retired"

    # Supabase row contract check
    row = updated_target.to_supabase_row()
    assert tuple(row.keys()) == TABLE_COLUMNS["bg_playbook_rules"]


# ---------------------------------------------------------------------------
# 6. VMHttpExecutor <-> scripts/bg_vm_executor.py Real Loopback HTTP Test
# ---------------------------------------------------------------------------


def test_vm_http_executor_loopback_roundtrip():
    token = "secret-bg-vm-token"
    server = create_vm_server("127.0.0.1", 0, token=token, mock=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def _run():
        good = VMHttpExecutor(base_url=f"http://127.0.0.1:{port}", token=token)
        bad = VMHttpExecutor(base_url=f"http://127.0.0.1:{port}", token="wrong-token")
        try:
            health = await good.health()
            assert health["ok"] is True
            assert health["backend"] == "mock"

            # Wrong bearer token must be rejected (401)
            rejected = await bad.click(100, 200)
            assert rejected.ok is False
            assert "401" in (rejected.error or "")

            # Valid click, drag, and screenshot succeed
            c_res = await good.click(465, 165)
            assert c_res.ok is True
            d_res = await good.drag(500, 265, 640, 620, duration_ms=150)
            assert d_res.ok is True
            png = await good.screenshot()
            assert png is not None and png.startswith(b"\x89PNG")

            assert len(server.backend.recorded_events) == 2
            assert server.backend.recorded_events[0]["action"] == "click"
            assert server.backend.recorded_events[1]["action"] == "drag"
        finally:
            await good.aclose()
            await bad.aclose()

    try:
        asyncio.run(_run())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# 7. BattlegroundsAgent Dry-Run Episode through Mock OpenAI Server
# ---------------------------------------------------------------------------


def _user_text_of(body: dict[str, Any]) -> str:
    raw_content = body["messages"][-1]["content"]
    if isinstance(raw_content, list):
        return "\n".join(
            str(b.get("text", ""))
            for b in raw_content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return str(raw_content)


def _mock_decision_content(user_text: str) -> str:
    # Pick PLAY if available, then BUY, otherwise END_TURN
    chosen_id = 0
    for line in user_text.splitlines():
        if line.startswith("[") and "] PLAY " in line:
            chosen_id = int(line.split("]")[0][1:])
            break
    else:
        for line in user_text.splitlines():
            if line.startswith("[") and "] BUY " in line:
                chosen_id = int(line.split("]")[0][1:])
                break
        else:
            for line in user_text.splitlines():
                if line.startswith("[") and "] END_TURN" in line:
                    chosen_id = int(line.split("]")[0][1:])
                    break
    return (
        f"<think>Selecting action {chosen_id} for tempo.</think>\n"
        f"<action>{chosen_id}</action>"
    )


def _chat_completion_payload(
    body: dict[str, Any], content: str, *, response_id: str | None = None
) -> dict[str, Any]:
    action = content.split("<action>", 1)[-1].split("</action>", 1)[0]
    token = action if action.isdigit() else "0"
    return {
        "id": response_id or f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "default"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {
                            "token": token,
                            "logprob": -0.15,
                            "bytes": None,
                            "top_logprobs": [],
                        }
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 64, "completion_tokens": 16, "total_tokens": 80},
    }


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: Any) -> None:
    raw = b"" if payload is None else json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        content = _mock_decision_content(_user_text_of(body))
        _send_json(self, HTTPStatus.OK, _chat_completion_payload(body, content))


def _start_mock_openai() -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t, f"http://127.0.0.1:{port}/v1"


class _FakeArchon:
    """In-process stand-in for `archon serve --train`: OpenAI chat + `/v1/rl/*`.

    Mirrors archon's recording rules (base weights, `x-archon-record: 0` and
    other temperatures are not recorded; untagged requests are recorded under
    their response id), rejects sampling penalties with HTTP 400, and takes a
    synchronous "training step" every `groups_per_step` submitted groups.
    `step_lag` holds that many extra groups queued before a step is taken, to
    mimic archon training in the background while the agent keeps playing.
    """

    def __init__(
        self,
        *,
        train_temperature: float = 0.7,
        groups_per_step: int = 1,
        api_key: str | None = None,
        responder: Any = None,
        model_id: str = "fake-bg-model",
        step_lag: int = 0,
    ):
        self.train_temperature = train_temperature
        self.groups_per_step = groups_per_step
        self.step_lag = step_lag
        self.api_key = api_key
        self.responder = responder
        self.model_id = model_id
        self.lock = threading.Lock()
        self.chat: list[dict[str, Any]] = []
        self.rejected: list[dict[str, Any]] = []
        self.auth_headers: list[tuple[str, str | None]] = []
        self.open: set[str] = set()
        self.submissions: list[dict[str, Any]] = []
        self.discard_requests: list[list[str]] = []
        self.version = 0
        self.steps = 0
        self.last_step: dict[str, Any] | None = None
        self._queued: list[list[dict[str, Any]]] = []
        self.recorder = {
            "recorded": 0,
            "evicted": 0,
            "skipped_base": 0,
            "skipped_opt_out": 0,
            "skipped_temperature": 0,
        }
        self.submitted = {"groups": 0, "trajectories": 0, "missing": 0}
        fake = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _authorized(self) -> bool:
                auth = self.headers.get("Authorization")
                with fake.lock:
                    fake.auth_headers.append((self.path, auth))
                if fake.api_key is None or self.path == "/health":
                    return True
                if auth == f"Bearer {fake.api_key}":
                    return True
                _send_json(self, 401, {"error": {"message": "unauthorized"}})
                return False

            def _body(self) -> Any:
                length = int(self.headers.get("Content-Length", "0"))
                return json.loads(self.rfile.read(length).decode("utf-8") or "null")

            def do_GET(self) -> None:  # noqa: N802
                if not self._authorized():
                    return
                if self.path == "/health":
                    _send_json(self, 200, None)
                elif self.path == "/v1/models":
                    _send_json(
                        self,
                        200,
                        {"object": "list", "data": [{"id": fake.model_id}]},
                    )
                elif self.path == "/v1/rl/status":
                    _send_json(self, 200, fake.status())
                else:
                    _send_json(self, 404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._authorized():
                    return
                body = self._body()
                if self.path == "/v1/chat/completions":
                    status, payload = fake._chat(dict(self.headers.items()), body)
                elif self.path == "/v1/rl/groups":
                    status, payload = fake._groups(body)
                elif self.path == "/v1/rl/discard":
                    status, payload = fake._discard(body)
                else:
                    status, payload = 404, {"error": "not found"}
                _send_json(self, status, payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def __enter__(self) -> _FakeArchon:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _chat(
        self, headers: dict[str, str], body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        lowered = {k.lower(): v for k, v in headers.items()}
        adapter = lowered.get("x-archon-adapter")
        record = lowered.get("x-archon-record")
        error = None
        if adapter not in (None, "base", "policy"):
            error = f"x-archon-adapter: unknown value {adapter!r}"
        elif record not in (None, "0", "1", "false", "true"):
            error = f"x-archon-record: unknown value {record!r}"
        elif float(body.get("repetition_penalty", 1.0)) != 1.0:
            error = "repetition_penalty is not supported"
        elif float(body.get("presence_penalty", 0.0)) != 0.0:
            error = "presence_penalty is not supported"
        elif float(body.get("frequency_penalty", 0.0)) != 0.0:
            error = "frequency_penalty is not supported"
        if error is not None:
            with self.lock:
                self.rejected.append({"headers": lowered, "body": body})
            return 400, {"error": {"message": error, "type": "invalid_request_error"}}
        if self.responder is not None:
            content = self.responder(body)
        else:
            content = _mock_decision_content(_user_text_of(body))
        payload = _chat_completion_payload(body, content)
        rid = payload["id"]
        temperature = float(body.get("temperature", 1.0))
        with self.lock:
            if adapter == "base":
                outcome = "skipped_base"
            elif record in ("0", "false"):
                outcome = "skipped_opt_out"
            elif abs(temperature - self.train_temperature) > 1e-6:
                outcome = "skipped_temperature"
            else:
                outcome = "recorded"
                self.open.add(rid)
            self.recorder[outcome] += 1
            self.chat.append(
                {"id": rid, "headers": lowered, "body": body, "outcome": outcome}
            )
        return 200, payload

    def _groups(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        episodes = body.get("episodes") or []
        ids = [e["id"] for e in episodes]
        if len(set(ids)) != len(ids):
            return 400, {"error": "episode submitted twice"}
        with self.lock:
            self.submissions.append(body)
            group: list[dict[str, Any]] = []
            missing: list[str] = []
            for e in episodes:
                if e["id"] in self.open:
                    self.open.discard(e["id"])
                    group.append(e)
                else:
                    missing.append(e["id"])
            trajectories = len(group)
            self.submitted["trajectories"] += trajectories
            self.submitted["missing"] += len(missing)
            if group:
                self.submitted["groups"] += 1
                self._queued.append(group)
            if len(self._queued) >= self.groups_per_step + self.step_lag:
                self._take_step()
            return 200, {
                "trajectories": trajectories,
                "missing": missing,
                "version": self.version,
            }

    def _take_step(self) -> None:
        groups = self._queued[: self.groups_per_step]
        del self._queued[: self.groups_per_step]
        batch = [e for g in groups for e in g]
        rewards = [float(e["reward"]) for e in batch]
        mean = sum(rewards) / len(rewards)
        std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
        self.steps += 1
        self.version += 1
        self.last_step = {
            "step": self.steps,
            "version": self.version,
            "groups": len(groups),
            "discarded_groups": 0,
            "trajectories": len(batch),
            "reward_mean": mean,
            "reward_std": std,
            "truncated": 0,
            "completion_tokens_mean": 16.0,
            "wait_s": 0.25,
            "train_s": 1.0,
            "step_s": 1.25,
            "train": {
                "version": self.version,
                "loss": {"loss": -0.0123, "kl": 0.0042, "reward_mean": mean},
                "optim": {"grad_norm": 0.5, "clip_scale": 1.0, "step": self.steps},
            },
        }

    def _discard(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        ids = [str(i) for i in body.get("ids") or []]
        with self.lock:
            self.discard_requests.append(ids)
            n = 0
            for rid in ids:
                if rid in self.open:
                    self.open.discard(rid)
                    n += 1
        return 200, {"discarded": n}

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "version": self.version,
                "steps": self.steps,
                "last_step": self.last_step,
                "queued": 0,
                "open_episodes": len(self.open),
                "recorder": dict(self.recorder),
                "submitted": dict(self.submitted),
            }

    def policy_requests(self) -> list[dict[str, Any]]:
        return [c for c in self.chat if c["headers"].get("x-archon-adapter") != "base"]

    def discarded_ids(self) -> list[str]:
        return [rid for ids in self.discard_requests for rid in ids]


def test_battlegrounds_agent_dry_run_and_telemetry_contract(tmp_path: Path):
    srv, thread, base_url = _start_mock_openai()
    db_path = tmp_path / "bg_test.sqlite3"

    # Capture mocked Supabase PostgREST payloads
    pushed_requests: list[tuple[str, str, dict[str, Any]]] = []

    def _mock_supabase_transport(request: httpx.Request) -> httpx.Response:
        table = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8"))
        pushed_requests.append((request.method, table, body))
        return httpx.Response(201)

    async def _run():
        mock_http = httpx.AsyncClient(
            transport=httpx.MockTransport(_mock_supabase_transport)
        )
        telemetry = SupabaseTelemetryClient(
            db_path,
            supabase_url="https://example.supabase.co",
            service_role_key="test-service-role-key",
            http_client=mock_http,
        )
        playbook = PlaybookStore(db_path)
        playbook.add_rule("Buy economy units on turn 1 when offered.")
        executor = DryRunExecutor()
        agent = BattlegroundsAgent(
            executor=executor,
            telemetry=telemetry,
            playbook=playbook,
            policy_version="v0",
        )
        try:
            rewards = await agent.run(
                {"mode": "dry-run", "seed": 7, "max_turns": 2},
                base_url=base_url,
                api_key="test-session-key",
            )
            assert isinstance(rewards, dict)
            assert len(rewards) >= 2
            assert all(isinstance(v, float) for v in rewards.values())
            assert agent.last_match_summary is not None
            assert agent.last_match_summary.placement in range(1, 9)
            assert len(executor.history) == len(rewards)

            # Verify training step payload too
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

            # Verify exact column contract & CHECK constraints for ALL 5 Supabase tables
            tables_seen: set[str] = set()
            for method, table, payload in pushed_requests:
                assert method == "POST"
                assert table in TABLE_COLUMNS
                assert set(payload.keys()) == set(TABLE_COLUMNS[table])
                if table == "bg_agent_status":
                    assert payload["phase"] in VALID_AGENT_PHASES
                    assert isinstance(payload["uptime_seconds"], int)
                    assert not isinstance(payload["uptime_seconds"], bool)
                    assert payload["uptime_seconds"] >= 0
                    assert isinstance(payload["mmr"], int)
                    assert not isinstance(payload["mmr"], bool)
                    assert payload["current_board"] is not None
                if table == "bg_matches":
                    assert isinstance(payload["hero_name"], str)
                    assert len(payload["hero_name"]) > 0
                if table == "bg_turns":
                    assert isinstance(payload["latency_ms"], int)
                    assert not isinstance(payload["latency_ms"], bool)
                    assert payload["latency_ms"] >= 0
                    assert payload["board_snapshot"] is not None
                    assert payload["legal_actions"] is not None
                    assert payload["think_text"] is not None
                    assert payload["action_probs"] is not None
                if table == "bg_training_steps":
                    assert payload["algorithm"] in VALID_TRAINING_ALGORITHMS
                tables_seen.add(table)
            assert tables_seen == set(TABLE_COLUMNS.keys())

            # Verify local SQLite WAL persistence matches
            assert len(telemetry.read_table("bg_agent_status")) == 1
            assert len(telemetry.read_table("bg_matches")) == 1
            assert len(telemetry.read_table("bg_turns")) == len(rewards)
            assert len(telemetry.read_table("bg_training_steps")) == 1
            assert len(telemetry.read_table("bg_playbook_rules")) == 1
        finally:
            await telemetry.aclose()
            await mock_http.aclose()

    try:
        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_telemetry_noops_remote_when_env_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)

    async def _run():
        client = SupabaseTelemetryClient(tmp_path / "offline.sqlite3")
        assert client.remote_enabled is False
        await client.upsert_agent_status(
            phase="lobby",
            is_live=False,
            policy_version="v0",
            training_step=0,
            uptime_seconds=1.0,
            executor_mode="dry-run",
        )
        assert client.remote_errors == []
        rows = client.read_table("bg_agent_status")
        assert len(rows) == 1
        assert rows[0]["phase"] in VALID_AGENT_PHASES
        await client.aclose()

    asyncio.run(_run())


def test_telemetry_enforces_supabase_check_constraints(tmp_path: Path):
    expected_phases = {"offline", "matching", "recruiting", "combat", "training"}
    expected_algorithms = {"grpo", "dr_grpo", "cispo", "gspo"}
    assert VALID_AGENT_PHASES == expected_phases
    assert VALID_TRAINING_ALGORITHMS == expected_algorithms

    pushed_requests: list[tuple[str, dict[str, Any]]] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        table = request.url.path.rsplit("/", 1)[-1]
        pushed_requests.append((table, json.loads(request.content.decode("utf-8"))))
        return httpx.Response(201)

    async def _run():
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport))
        client = SupabaseTelemetryClient(
            tmp_path / "check_constraints.sqlite3",
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
        )
        try:
            # Explicit defensive mappings + all canonical phases + unknown fallbacks
            phase_cases = [
                ("offline", False, "offline"),
                ("matching", True, "matching"),
                ("recruiting", True, "recruiting"),
                ("combat", True, "combat"),
                ("training", True, "training"),
                ("stopped", False, "offline"),
                ("stopped", True, "offline"),
                ("starting_inference", True, "matching"),
                ("lobby", True, "matching"),
                ("game_over", True, "matching"),
                ("hero_select", True, "matching"),
                ("unexpected_phase", False, "offline"),
                ("unexpected_phase", True, "matching"),
            ]
            for raw_phase, is_live, expected_phase in phase_cases:
                row = await client.upsert_agent_status(
                    phase=raw_phase,
                    is_live=is_live,
                    policy_version="v0",
                    training_step=0,
                    uptime_seconds=5.0,
                    executor_mode="dry-run",
                )
                assert row["phase"] == expected_phase
                assert row["phase"] in expected_phases

            # Defensive algorithm mapping (drgrpo -> dr_grpo) + all canonical names
            algo_cases = [
                (1, "grpo", "grpo"),
                (2, "dr_grpo", "dr_grpo"),
                (3, "drgrpo", "dr_grpo"),
                (4, "cispo", "cispo"),
                (5, "gspo", "gspo"),
            ]
            for step_num, raw_algo, expected_algo in algo_cases:
                step_row = await client.insert_training_step(
                    step=step_num,
                    policy_version=f"v{step_num}",
                    parent_version=f"v{step_num - 1}",
                    algorithm=raw_algo,
                    matches_included=2,
                    turns_included=6,
                    policy_loss=0.1,
                    kl_divergence=0.002,
                    avg_reward=0.25,
                    avg_advantage=0.0,
                    avg_placement=3.5,
                    duration_seconds=1.0,
                    peak_memory_gb=1.1,
                )
                assert step_row["algorithm"] == expected_algo
                assert step_row["algorithm"] in expected_algorithms

            with pytest.raises(ValueError, match="Unsupported telemetry algorithm"):
                await client.insert_training_step(
                    step=99,
                    policy_version="v99",
                    parent_version="v5",
                    algorithm="ppo",
                    matches_included=1,
                    turns_included=2,
                    policy_loss=0.1,
                    kl_divergence=0.001,
                    avg_reward=0.0,
                    avg_advantage=0.0,
                    avg_placement=4.0,
                    duration_seconds=1.0,
                    peak_memory_gb=1.0,
                )

            # Verify every remote HTTP payload satisfied Supabase CHECK constraints
            status_payloads = [
                p for tbl, p in pushed_requests if tbl == "bg_agent_status"
            ]
            step_payloads = [
                p for tbl, p in pushed_requests if tbl == "bg_training_steps"
            ]
            assert len(status_payloads) == len(phase_cases)
            assert len(step_payloads) == len(algo_cases)
            assert all(p["phase"] in expected_phases for p in status_payloads)
            assert all(p["algorithm"] in expected_algorithms for p in step_payloads)

            # Verify local SQLite rows also match
            sqlite_steps = client.read_table("bg_training_steps")
            assert {r["algorithm"] for r in sqlite_steps} == expected_algorithms
            sqlite_status = client.read_table("bg_agent_status")
            assert len(sqlite_status) == 1
            assert sqlite_status[0]["phase"] in expected_phases
        finally:
            await client.aclose()
            await mock_http.aclose()

    asyncio.run(_run())


def test_telemetry_postgres_strict_type_coercions_and_error_detail(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    captured: list[tuple[str, str, dict[str, Any], str]] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        table = request.url.path.rsplit("/", 1)[-1]
        prefer = request.headers.get("Prefer", "")
        body = json.loads(request.content.decode("utf-8"))
        captured.append((request.method, table, body, prefer))
        return httpx.Response(201)

    async def _run():
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport))
        client = SupabaseTelemetryClient(
            tmp_path / "pg_types.sqlite3",
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
        )
        try:
            # 1. bg_agent_status coercions
            status_1 = await client.upsert_agent_status(
                phase="recruiting",
                is_live=True,
                stream_youtube_id="",
                mmr=None,
                avg_placement_20=3.4567,
                top4_rate_20=0.666666,
                policy_version="v1",
                training_step=2,
                uptime_seconds=123.6,
                executor_mode="vm",
                current_board=None,
            )
            assert status_1["uptime_seconds"] == 124
            assert isinstance(status_1["uptime_seconds"], int)
            assert not isinstance(status_1["uptime_seconds"], bool)
            assert status_1["mmr"] == 0
            assert isinstance(status_1["mmr"], int)
            assert not isinstance(status_1["mmr"], bool)
            assert status_1["current_board"] == {}
            assert status_1["stream_youtube_id"] is None
            assert status_1["avg_placement_20"] == 3.46
            assert status_1["top4_rate_20"] == 0.6667

            status_2 = await client.upsert_agent_status(
                phase="combat",
                is_live=True,
                stream_youtube_id="   ",
                mmr=6420,
                policy_version="v1",
                training_step=2,
                uptime_seconds=-5.4,
                executor_mode="vm",
                current_board={"turn": 4},
            )
            assert status_2["uptime_seconds"] == 0
            assert isinstance(status_2["uptime_seconds"], int)
            assert not isinstance(status_2["uptime_seconds"], bool)
            assert status_2["mmr"] == 6420
            assert isinstance(status_2["mmr"], int)
            assert not isinstance(status_2["mmr"], bool)
            assert status_2["stream_youtube_id"] is None
            assert status_2["current_board"] == {"turn": 4}

            status_3 = await client.upsert_agent_status(
                phase="matching",
                is_live=True,
                stream_youtube_id=" dQw4w9WgXcQ ",
                mmr=6500,
                policy_version="v1",
                training_step=2,
                uptime_seconds=42.2,
                executor_mode="vm",
            )
            assert status_3["stream_youtube_id"] == "dQw4w9WgXcQ"
            assert status_3["uptime_seconds"] == 42

            # 2. bg_matches coercions
            match_none = await client.upsert_match(
                match_id="m-none",
                started_at="2026-12-18T00:00:00+00:00",
                hero_name=None,
                total_reward=0.123456,
            )
            assert match_none["hero_name"] == "Unknown Hero"
            assert match_none["total_reward"] == 0.1235

            match_blank = await client.upsert_match(
                match_id="m-blank",
                started_at="2026-12-18T00:00:00+00:00",
                hero_name="   ",
                total_reward=-0.987654,
            )
            assert match_blank["hero_name"] == "Unknown Hero"
            assert match_blank["total_reward"] == -0.9877

            match_named = await client.upsert_match(
                match_id="m-named",
                started_at="2026-12-18T00:00:00+00:00",
                hero_name="  The Lich King  ",
                total_reward=0.5,
            )
            assert match_named["hero_name"] == "The Lich King"

            # 3. bg_turns coercions + upsert=False
            turn_defaults = await client.insert_turn(
                match_id="m-none",
                turn=1,
                step_idx=0,
                phase="recruiting",
                board_snapshot=None,
                legal_actions=None,
                think_text=None,
                chosen_action_id=0,
                chosen_action_label="END_TURN",
                action_probs=None,
                step_reward=-0.23456,
                latency_ms=145.6,
            )
            assert turn_defaults["latency_ms"] == 146
            assert isinstance(turn_defaults["latency_ms"], int)
            assert not isinstance(turn_defaults["latency_ms"], bool)
            assert turn_defaults["step_reward"] == -0.2346
            assert turn_defaults["board_snapshot"] == {}
            assert turn_defaults["legal_actions"] == []
            assert turn_defaults["think_text"] == ""
            assert turn_defaults["action_probs"] == []

            probs_list = [{"id": 0, "label": "BUY Alleycat", "prob": 0.85}]
            turn_list = await client.insert_turn(
                match_id="m-none",
                turn=1,
                step_idx=1,
                phase="recruiting",
                board_snapshot={"gold": 3},
                legal_actions=[{"id": 0}],
                think_text="Buy economy",
                chosen_action_id=0,
                chosen_action_label="BUY Alleycat",
                action_probs=probs_list,
                step_reward=0.1,
                latency_ms=-12.4,
            )
            assert turn_list["latency_ms"] == 0
            assert isinstance(turn_list["latency_ms"], int)
            assert not isinstance(turn_list["latency_ms"], bool)
            assert turn_list["action_probs"] == probs_list

            probs_dict = {"0": 0.72}
            turn_dict = await client.insert_turn(
                match_id="m-none",
                turn=1,
                step_idx=2,
                phase="recruiting",
                board_snapshot={"gold": 0},
                legal_actions=[{"id": 0}],
                think_text="End",
                chosen_action_id=0,
                chosen_action_label="END_TURN",
                action_probs=probs_dict,
                step_reward=0.0,
                latency_ms=10.0,
            )
            assert turn_dict["action_probs"] == probs_dict

            # 4. bg_training_steps precision rounding
            train_row = await client.insert_training_step(
                step=1,
                policy_version="v1",
                parent_version="v0",
                algorithm="grpo",
                matches_included=4,
                turns_included=20,
                policy_loss=0.1234567,
                kl_divergence=0.0012345,
                avg_reward=0.345678,
                avg_advantage=-0.098765,
                avg_placement=3.66666,
                duration_seconds=12.3456,
                peak_memory_gb=9.8765,
            )
            assert train_row["avg_reward"] == 0.3457
            assert train_row["avg_advantage"] == -0.0988
            assert train_row["avg_placement"] == 3.67
            assert train_row["duration_seconds"] == 12.35
            assert train_row["peak_memory_gb"] == 9.88

            # Verify wire JSON types & Prefer header for bg_turns (upsert=False)
            turn_reqs = [c for c in captured if c[1] == "bg_turns"]
            assert len(turn_reqs) == 3
            for method, _table, body, prefer in turn_reqs:
                assert method == "POST"
                assert prefer == "return=minimal"
                assert "merge-duplicates" not in prefer
                assert isinstance(body["latency_ms"], int)
                assert not isinstance(body["latency_ms"], bool)

            status_reqs = [c for c in captured if c[1] == "bg_agent_status"]
            assert len(status_reqs) == 3
            for _method, _table, body, prefer in status_reqs:
                assert "resolution=merge-duplicates" in prefer
                assert isinstance(body["uptime_seconds"], int)
                assert not isinstance(body["uptime_seconds"], bool)
                assert isinstance(body["mmr"], int)
                assert not isinstance(body["mmr"], bool)
                assert body["current_board"] is not None

            # Verify SQLite readback preserves integer types for uptime & latency
            sqlite_status = client.read_table("bg_agent_status")[0]
            assert isinstance(sqlite_status["uptime_seconds"], int)
            assert isinstance(sqlite_status["mmr"], int)
            sqlite_turns = client.read_table("bg_turns")
            assert all(isinstance(r["latency_ms"], int) for r in sqlite_turns)
        finally:
            await client.aclose()
            await mock_http.aclose()

        # 5. PostgREST >= 400 error visibility includes resp.text[:300]
        long_pg_error = (
            '{"code":"22P02","details":null,"hint":null,'
            '"message":"invalid input syntax for type bigint: \\"12.34\\" '
            + ("x" * 400)
            + '"}'
        )

        def _error_transport(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, text=long_pg_error)

        err_http = httpx.AsyncClient(transport=httpx.MockTransport(_error_transport))
        err_client = SupabaseTelemetryClient(
            tmp_path / "pg_err.sqlite3",
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=err_http,
        )
        try:
            with caplog.at_level("WARNING"):
                await err_client.upsert_agent_status(
                    phase="matching",
                    is_live=True,
                    policy_version="v0",
                    training_step=0,
                    uptime_seconds=1.0,
                    executor_mode="dry-run",
                )
            assert len(err_client.remote_errors) == 1
            err_msg = err_client.remote_errors[0]
            assert "400" in err_msg
            assert "22P02" in err_msg
            assert long_pg_error[:300] in err_msg
            assert long_pg_error[:301] not in err_msg
            assert any("22P02" in rec.message for rec in caplog.records)
        finally:
            await err_client.aclose()
            await err_http.aclose()

    asyncio.run(_run())


def test_agent_upserts_bg_matches_before_bg_turns_fk(tmp_path: Path):
    srv, thread, base_url = _start_mock_openai()
    events: list[tuple[str, dict[str, Any]]] = []
    seen_matches: set[str] = set()

    def _fk_enforcing_transport(request: httpx.Request) -> httpx.Response:
        table = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8"))
        if table == "bg_matches":
            seen_matches.add(body["id"])
        elif table == "bg_turns" and body["match_id"] not in seen_matches:
            return httpx.Response(
                409,
                text=(
                    '{"code":"23503","message":"insert on table \\"bg_turns\\" '
                    'violates foreign key constraint \\"bg_turns_match_id_fkey\\""}'
                ),
            )
        events.append((table, body))
        return httpx.Response(201)

    async def _run():
        mock_http = httpx.AsyncClient(
            transport=httpx.MockTransport(_fk_enforcing_transport)
        )
        telemetry = SupabaseTelemetryClient(
            tmp_path / "fk_order.sqlite3",
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
        )
        try:
            # 1. Dry-run interactive simulator path
            agent_sim = BattlegroundsAgent(
                executor=DryRunExecutor(),
                telemetry=telemetry,
                policy_version="v0",
            )
            await agent_sim.run(
                {"mode": "dry-run", "seed": 11, "max_turns": 2},
                base_url=base_url,
                api_key="test-key",
            )
            assert agent_sim.last_match_summary is not None
            sim_match_id = agent_sim.last_match_summary.match_id

            # 2. Dry-run Power.log replay path
            agent_replay = BattlegroundsAgent(
                executor=DryRunExecutor(),
                telemetry=telemetry,
                policy_version="v0",
            )
            await agent_replay.run(
                {
                    "mode": "dry-run",
                    "match_id": "bg-replay-fk-test",
                    "power_log_lines": (
                        REALISTIC_POWER_LOG + REALISTIC_POWER_LOG_PHASE2
                    ).splitlines(),
                },
                base_url=base_url,
                api_key="test-key",
            )

            # 3. Live tailer path
            log_dir = tmp_path / "live_logs" / "Hearthstone_2026_12_18_21_00_00"
            log_dir.mkdir(parents=True)
            power_log = log_dir / "Power.log"
            power_log.write_text(REALISTIC_POWER_LOG, encoding="utf-8")
            tailer = PowerLogTailer(tmp_path / "live_logs", poll_interval_s=0.01)

            class _LiveExecutor(DryRunExecutor):
                async def execute_action(self, action: Any, state: Any) -> Any:
                    res = await super().execute_action(action, state)
                    # Advance game to game_over after the first action
                    if len(self.history) == 1:
                        with power_log.open("a", encoding="utf-8") as fh:
                            fh.write(REALISTIC_POWER_LOG_PHASE2)
                    return res

            agent_live = BattlegroundsAgent(
                executor=_LiveExecutor(),
                tailer=tailer,
                telemetry=telemetry,
                policy_version="v0",
                action_settle_s=0.01,
            )
            await agent_live.run(
                {"mode": "live"},
                base_url=base_url,
                api_key="test-key",
            )
            assert agent_live.last_match_summary is not None
            live_match_id = agent_live.last_match_summary.match_id

            # Zero FK violations across all 3 paths
            assert telemetry.remote_errors == []

            # For every match_id, first bg_matches upsert must precede first bg_turns
            # insert, and a final bg_matches upsert must populate ended_at.
            for mid in (sim_match_id, "bg-replay-fk-test", live_match_id):
                match_indices = [
                    i
                    for i, (tbl, body) in enumerate(events)
                    if tbl == "bg_matches" and body["id"] == mid
                ]
                turn_indices = [
                    i
                    for i, (tbl, body) in enumerate(events)
                    if tbl == "bg_turns" and body["match_id"] == mid
                ]
                assert len(match_indices) >= 2, f"Expected start+end upsert for {mid}"
                assert len(turn_indices) >= 1, f"Expected turns for {mid}"
                assert match_indices[0] < turn_indices[0]
                assert events[match_indices[0]][1]["ended_at"] is None
                assert events[match_indices[-1]][1]["ended_at"] is not None
        finally:
            await telemetry.aclose()
            await mock_http.aclose()

    try:
        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# 8. Online RL Runner Dry-Run Cycle & Step 0 Smoke Check Tests
# ---------------------------------------------------------------------------


def test_online_rl_runner_dry_run_against_fake_archon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from skydive.dataset import read_jsonl_records

    assert normalize_algorithm("dr_grpo") == "drgrpo"
    assert normalize_algorithm("grpo") == "grpo"

    parser = build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.archon_url == "http://127.0.0.1:8000"
    assert defaults.temperature == pytest.approx(0.7)
    assert defaults.max_matches == 0
    assert defaults.max_trajs_per_match == 16
    for removed in (
        "--infer-model",
        "--update-every-matches",
        "--max-cycles",
        "--dry-run-mock-url",
        "--text-only-load",
        "--lr",
    ):
        with pytest.raises(SystemExit):
            parser.parse_args([removed, "1"])

    played: list[tuple[dict[str, float], Any]] = []

    class _SpyAgent(BattlegroundsAgent):
        async def run(self, data: Any, **extra_kwargs: Any) -> dict[str, float]:
            rewards = await super().run(data, **extra_kwargs)
            played.append((dict(rewards), self.last_match_summary))
            return rewards

    monkeypatch.setattr("scripts.run_bg_online_rl.BattlegroundsAgent", _SpyAgent)

    with _FakeArchon(groups_per_step=2) as fake:
        args = parser.parse_args(
            [
                "--mode",
                "dry-run",
                "--archon-url",
                fake.url,
                "--max-matches",
                "3",
                "--max-trajs-per-match",
                "0",
                "--algorithm",
                "dr_grpo",
                "--output",
                str(tmp_path / "bg_run"),
                "--dataset-dir",
                str(tmp_path / "custom_sft_ds"),
                "--dry-run-turns",
                "6",
            ]
        )
        summary = asyncio.run(run_online_rl(args))

        assert summary["matches_completed"] == 3
        assert summary["groups_submitted"] == 3
        assert summary["algorithm"] == "drgrpo"
        assert summary["model_name"] == "fake-bg-model"
        assert summary["episodes_missing"] == 0
        assert summary["stopped_reason"] == "max_matches"
        assert summary["policy_version"] == 1
        assert len(played) == 3

        # One /v1/rl/groups submission per match: ids == the match's response
        # ids, rewards == the agent's rewards, groups == turn buckets
        assert len(fake.submissions) == 3
        for submission, (rewards, ms) in zip(fake.submissions, played):
            assert submission["task"] == "battlegrounds"
            episodes = submission["episodes"]
            assert [e["id"] for e in episodes] == ms.response_ids
            assert {e["id"]: e["reward"] for e in episodes} == pytest.approx(rewards)
            assert [e["group"] for e in episodes] == build_turn_group_ids(
                ms.step_turns
            )
            assert all("advantage" not in e for e in episodes)
        all_groups = {e["group"] for s in fake.submissions for e in s["episodes"]}
        assert all_groups <= {"bg:early", "bg:mid", "bg:late"}
        assert {"bg:early", "bg:mid"} <= all_groups

        # Every policy call is a recorded, untagged request at the train
        # temperature with no sampling penalties; all were submitted
        policy = fake.policy_requests()
        assert len(policy) == summary["episodes_submitted"]
        assert {c["id"] for c in policy} == {
            e["id"] for s in fake.submissions for e in s["episodes"]
        }
        for call in policy:
            assert call["outcome"] == "recorded"
            assert "x-archon-adapter" not in call["headers"]
            assert "x-archon-record" not in call["headers"]
            assert call["body"]["model"] == "fake-bg-model"
            assert call["body"]["temperature"] == pytest.approx(0.7)
            for penalty in (
                "repetition_penalty",
                "presence_penalty",
                "frequency_penalty",
            ):
                assert penalty not in call["body"]
        assert fake.rejected == []
        assert fake.open == set()
        assert fake.discarded_ids() == []

    # groups_per_step=2 -> 3 matches made 1 training step, logged once
    assert len(summary["training_steps"]) == 1
    step = summary["training_steps"][0]
    assert step["step"] == 1
    assert step["policy_version"] == "v1"
    assert step["parent_version"] == "v0"
    assert step["algorithm"] == "dr_grpo"
    assert step["matches_included"] == 2
    assert step["policy_loss"] == pytest.approx(-0.0123)
    assert step["kl_divergence"] == pytest.approx(0.0042)
    assert step["duration_seconds"] == pytest.approx(1.25)
    assert step["turns_included"] == len(fake.submissions[0]["episodes"]) + len(
        fake.submissions[1]["episodes"]
    )

    # Verify persisted shutdown status uses 'offline' (never 'stopped')
    telemetry = SupabaseTelemetryClient(tmp_path / "bg_run" / "battlegrounds.sqlite3")
    status_rows = telemetry.read_table("bg_agent_status")
    assert len(status_rows) == 1
    assert status_rows[0]["phase"] == "offline"
    assert status_rows[0]["is_live"] == 0
    assert status_rows[0]["policy_version"] == "v1"
    step_rows = telemetry.read_table("bg_training_steps")
    assert len(step_rows) == 1
    assert step_rows[0]["algorithm"] == "dr_grpo"

    # --dataset-dir records each match under archon's live policy version
    episodes_jsonl = read_jsonl_records(tmp_path / "custom_sft_ds" / "episodes.jsonl")
    assert [e["policy_version"] for e in episodes_jsonl] == ["v0", "v0", "v1"]


def test_archon_client_request_shape_auth_and_errors():
    from skydive.archon import (
        ADAPTER_HEADER,
        RECORD_HEADER,
        ArchonClient,
        ArchonError,
        archon_headers,
        sampling_extra_body,
    )

    assert archon_headers() == {}
    assert archon_headers(base_model=True, record=False) == {
        ADAPTER_HEADER: "base",
        RECORD_HEADER: "0",
    }
    assert archon_headers(episode="ep-1") == {"x-archon-episode": "ep-1"}
    assert sampling_extra_body(1.0) is None
    assert sampling_extra_body(1.05) == {"repetition_penalty": 1.05}

    seen: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path == "/health":
            return httpx.Response(200)
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3-vl"}]})
        if path == "/v1/rl/groups":
            body = json.loads(request.content)
            if body["episodes"][0]["id"] == "dup":
                return httpx.Response(400, json={"error": "episode dup twice"})
            return httpx.Response(
                200, json={"trajectories": 1, "missing": ["b"], "version": 3}
            )
        if path == "/v1/rl/discard":
            return httpx.Response(200, json={"discarded": 2})
        if path == "/v1/rl/status":
            return httpx.Response(503, text="training is over")
        return httpx.Response(404)

    async def _run() -> None:
        http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        client = ArchonClient(
            "http://archon.test:8000/v1/", api_key="sekret", http_client=http
        )
        try:
            assert client.root_url == "http://archon.test:8000"
            assert client.openai_base_url == "http://archon.test:8000/v1"
            assert await client.health() is True
            assert await client.models() == [{"id": "qwen3-vl"}]
            result = await client.submit_group(
                [
                    {"id": "a", "reward": 0.5, "group": "bg:early"},
                    {"id": "b", "reward": -1, "group": None},
                ],
                task="battlegrounds",
            )
            assert result == {"trajectories": 1, "missing": ["b"], "version": 3}
            assert await client.discard(["a", "b"]) == 2
            assert await client.discard([]) == 0
            with pytest.raises(ArchonError) as dup:
                await client.submit_group([{"id": "dup", "reward": 0.0}])
            assert dup.value.status_code == 400
            assert "episode dup twice" in dup.value.body
            assert "HTTP 400" in str(dup.value)
            with pytest.raises(ArchonError) as over:
                await client.status()
            assert over.value.status_code == 503
            assert over.value.body == "training is over"
            with pytest.raises(ValueError):
                await client.submit_group([{"id": "nan", "reward": float("nan")}])
        finally:
            await client.aclose()
            assert not http.is_closed  # a caller-provided client is not closed
            await http.aclose()

    asyncio.run(_run())

    assert [(r.method, r.url.path) for r in seen] == [
        ("GET", "/health"),
        ("GET", "/v1/models"),
        ("POST", "/v1/rl/groups"),
        ("POST", "/v1/rl/discard"),
        ("POST", "/v1/rl/groups"),
        ("GET", "/v1/rl/status"),
    ]
    assert all(r.headers["authorization"] == "Bearer sekret" for r in seen)
    assert json.loads(seen[2].content) == {
        "episodes": [
            {"id": "a", "reward": 0.5, "group": "bg:early"},
            {"id": "b", "reward": -1.0},
        ],
        "task": "battlegrounds",
    }
    assert json.loads(seen[3].content) == {"ids": ["a", "b"]}

    # No api key -> no Authorization header
    def _no_auth(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"version": 0, "steps": 0})

    async def _run_no_auth() -> dict[str, Any]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_no_auth)) as http:
            return await ArchonClient("http://a:1", http_client=http).status()

    assert asyncio.run(_run_no_auth()) == {"version": 0, "steps": 0}


def test_smoke_check_readonly(tmp_path: Path):
    fake_hs = tmp_path / "Hearthstone"
    fake_hs.mkdir()
    fake_utm = tmp_path / "UTM"
    fake_utm.mkdir()
    (fake_utm / "macOS.utm").mkdir()
    fake_cfg = tmp_path / "log.config"
    fake_cfg.write_text("[Power]\nFilePrinting=True\n", encoding="utf-8")

    report = run_smoke_check(
        hs_path=fake_hs,
        utm_dir=fake_utm,
        log_config_path=fake_cfg,
        power_log_dir=tmp_path / "empty_logs",
        archon_url=None,
    )
    assert report["hearthstone_install"]["exists"] is True
    assert report["utm_vm"]["macos_utm_exists"] is True
    assert report["log_config"]["ready"] is True
    assert report["latest_power_log"]["found"] is False
    assert "accessibility_trusted" in report
    assert "hearthstone_window" in report
    assert isinstance(report["hearthstone_window"]["found"], bool)
    # Read-only guarantee: log.config untouched
    assert fake_cfg.read_text(encoding="utf-8") == "[Power]\nFilePrinting=True\n"
    assert report["archon"]["error"] == "skipped"
    assert "mlx_vlm" not in report and "torch" not in report["python_stack"]["modules"]

    # Archon probe: GET /health + /v1/models (with auth)
    with _FakeArchon(api_key="k") as fake:
        probed = run_smoke_check(
            hs_path=fake_hs,
            utm_dir=fake_utm,
            log_config_path=fake_cfg,
            power_log_dir=tmp_path / "empty_logs",
            archon_url=fake.url,
            archon_api_key="k",
        )
        assert probed["archon"]["healthy"] is True
        assert probed["archon"]["models"] == ["fake-bg-model"]
        assert probed["archon"]["error"] is None
        assert ("/v1/models", "Bearer k") in fake.auth_headers
        bad_key = run_smoke_check(
            hs_path=fake_hs,
            utm_dir=fake_utm,
            log_config_path=fake_cfg,
            power_log_dir=tmp_path / "empty_logs",
            archon_url=fake.url,
            archon_api_key="wrong",
        )
        assert bad_key["archon"]["healthy"] is True
        assert "HTTP 401" in bad_key["archon"]["error"]
    unreachable = _check_archon("http://127.0.0.1:9", None)
    assert unreachable["healthy"] is False and unreachable["error"]


# ---------------------------------------------------------------------------
# 9. Dynamic Hearthstone Window Detection, Accessibility & Multi-Dir Logs
# ---------------------------------------------------------------------------


class _MockQuartz:
    kCGWindowListOptionAll = 0
    kCGWindowListOptionOnScreenOnly = 1
    kCGNullWindowID = 0
    kCGEventSourceStateCombinedSessionState = 0
    kCGAnyInputEventType = 0xFFFFFFFF
    kCGMouseButtonLeft = 0
    kCGHIDEventTap = 0
    kCGEventMouseMoved = 5
    kCGEventLeftMouseDown = 1
    kCGEventLeftMouseUp = 2
    kCGEventLeftMouseDragged = 6

    def __init__(
        self,
        windows: list[dict[str, Any]],
        idle_s: float = 12.5,
        all_windows: list[dict[str, Any]] | None = None,
    ):
        self.windows = windows
        self.all_windows = all_windows
        self.idle_s = idle_s
        self.posted_events: list[tuple[int, tuple[float, float]]] = []
        self.window_list_calls: list[int] = []

    def CGWindowListCopyWindowInfo(
        self, options: int, window_id: int
    ) -> list[dict[str, Any]]:
        assert options in (
            self.kCGWindowListOptionOnScreenOnly,
            self.kCGWindowListOptionAll,
        )
        assert window_id == self.kCGNullWindowID
        self.window_list_calls.append(options)
        if options == self.kCGWindowListOptionAll and self.all_windows is not None:
            return list(self.all_windows)
        return list(self.windows)

    def CGEventSourceSecondsSinceLastEventType(
        self, state_id: int, event_type: int
    ) -> float:
        return self.idle_s

    def CGEventCreateMouseEvent(
        self,
        source: Any,
        event_type: int,
        point: tuple[float, float],
        button: int,
    ) -> tuple[int, tuple[float, float]]:
        return (event_type, point)

    def CGEventPost(self, tap: int, event: tuple[int, tuple[float, float]]) -> None:
        self.posted_events.append(event)


def test_detect_hearthstone_window_bounds_and_accessibility(
    monkeypatch: pytest.MonkeyPatch,
):
    noise_and_real_windows = [
        # System menu bar / Window Server noise
        {
            "kCGWindowLayer": 2147483630,
            "kCGWindowOwnerName": "Window Server",
            "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 2560.0, "Height": 1440.0},
        },
        # Another app at layer 0 (larger than Hearthstone, must be ignored)
        {
            "kCGWindowLayer": 0,
            "kCGWindowOwnerName": "Finder",
            "kCGWindowBounds": {"X": 0.0, "Y": 25.0, "Width": 2000.0, "Height": 1200.0},
        },
        # Hearthstone non-zero layer overlay (must be ignored)
        {
            "kCGWindowLayer": 25,
            "kCGWindowOwnerName": "Hearthstone",
            "kCGWindowBounds": {
                "X": 100.0,
                "Y": 100.0,
                "Width": 1920.0,
                "Height": 1080.0,
            },
        },
        # Hearthstone tiny popup below 400x300 threshold (must be ignored)
        {
            "kCGWindowLayer": 0,
            "kCGWindowOwnerName": "Hearthstone",
            "kCGWindowBounds": {"X": 50.0, "Y": 50.0, "Width": 320.0, "Height": 200.0},
        },
        # Smaller valid Hearthstone helper window
        {
            "kCGWindowLayer": 0,
            "kCGWindowOwnerName": "Hearthstone",
            "kCGWindowBounds": {"X": 40.0, "Y": 60.0, "Width": 640.0, "Height": 480.0},
        },
        # Real observed Mac Mini windowed Hearthstone bounds
        {
            "kCGWindowLayer": 0,
            "kCGWindowOwnerName": "Hearthstone",
            "kCGWindowBounds": {
                "X": 288.0,
                "Y": 147.0,
                "Width": 1428.0,
                "Height": 991.0,
            },
        },
    ]

    geom = detect_hearthstone_window_bounds(_MockQuartz(noise_and_real_windows))
    assert geom is not None
    assert geom.width == 1428.0
    assert geom.height == 963.0  # 991.0 - 28.0 titlebar
    assert geom.offset_x == 288.0
    assert geom.offset_y == 175.0  # 147.0 + 28.0 titlebar

    # Fullscreen window at y == 0 skips titlebar subtraction
    fullscreen_q = _MockQuartz(
        [
            {
                "kCGWindowLayer": 0,
                "kCGWindowOwnerName": "hearthstone",
                "kCGWindowBounds": {
                    "X": 0.0,
                    "Y": 0.0,
                    "Width": 1920.0,
                    "Height": 1080.0,
                },
            }
        ]
    )
    fs_geom = detect_hearthstone_window_bounds(fullscreen_q)
    assert fs_geom is not None
    assert fs_geom.width == 1920.0
    assert fs_geom.height == 1080.0
    assert fs_geom.offset_x == 0.0
    assert fs_geom.offset_y == 0.0

    # Localized Chinese owner name matches
    cn_q = _MockQuartz(
        [
            {
                "kCGWindowLayer": 0,
                "kCGWindowOwnerName": "炉石传说",
                "kCGWindowBounds": {
                    "X": 100.0,
                    "Y": 80.0,
                    "Width": 1280.0,
                    "Height": 748.0,
                },
            }
        ]
    )
    cn_geom = detect_hearthstone_window_bounds(cn_q)
    assert cn_geom is not None
    assert cn_geom.width == 1280.0
    assert cn_geom.height == 720.0
    assert cn_geom.offset_x == 100.0
    assert cn_geom.offset_y == 108.0

    # No matching window returns None
    assert (
        detect_hearthstone_window_bounds(
            _MockQuartz(
                [
                    {
                        "kCGWindowLayer": 0,
                        "kCGWindowOwnerName": "Terminal",
                        "kCGWindowBounds": {
                            "X": 0.0,
                            "Y": 25.0,
                            "Width": 1200.0,
                            "Height": 800.0,
                        },
                    }
                ]
            )
        )
        is None
    )

    # Accessibility check returns None on non-macOS
    monkeypatch.setattr("skydive.executor.sys.platform", "linux")
    assert check_accessibility_trusted() is None


def test_detect_hearthstone_window_info_offscreen_fallback():
    hs_win = {
        "kCGWindowLayer": 0,
        "kCGWindowNumber": 4242,
        "kCGWindowOwnerName": "Hearthstone",
        "kCGWindowBounds": {
            "X": 288.0,
            "Y": 147.0,
            "Width": 1428.0,
            "Height": 991.0,
        },
    }

    # 1. On-screen window reports on_screen=True and stops after OnScreenOnly
    onscreen_q = _MockQuartz(windows=[hs_win], all_windows=[hs_win])
    info_on = detect_hearthstone_window_info(onscreen_q)
    assert info_on is not None
    assert info_on["on_screen"] is True
    assert info_on["window_id"] == 4242
    assert info_on["geometry"].to_dict() == {
        "width": 1428.0,
        "height": 963.0,
        "offset_x": 288.0,
        "offset_y": 175.0,
    }
    assert onscreen_q.window_list_calls == [_MockQuartz.kCGWindowListOptionOnScreenOnly]

    # 2. Off-screen (another Space): OnScreenOnly returns [], falls back to All
    offscreen_q = _MockQuartz(windows=[], all_windows=[hs_win])
    info_off = detect_hearthstone_window_info(offscreen_q)
    assert info_off is not None
    assert info_off["on_screen"] is False
    assert info_off["window_id"] == 4242
    assert info_off["geometry"].to_dict() == {
        "width": 1428.0,
        "height": 963.0,
        "offset_x": 288.0,
        "offset_y": 175.0,
    }
    assert offscreen_q.window_list_calls == [
        _MockQuartz.kCGWindowListOptionOnScreenOnly,
        _MockQuartz.kCGWindowListOptionAll,
    ]
    # detect_hearthstone_window_bounds also succeeds via the same fallback
    offscreen_bounds = detect_hearthstone_window_bounds(
        _MockQuartz(
            windows=[
                {
                    "kCGWindowLayer": 0,
                    "kCGWindowOwnerName": "Finder",
                    "kCGWindowBounds": {
                        "X": 0.0,
                        "Y": 25.0,
                        "Width": 1920.0,
                        "Height": 1080.0,
                    },
                }
            ],
            all_windows=[hs_win],
        )
    )
    assert offscreen_bounds is not None
    assert offscreen_bounds.width == 1428.0
    assert offscreen_bounds.height == 963.0

    # 3. Absent from both OnScreenOnly and All -> returns None
    empty_q = _MockQuartz(windows=[], all_windows=[])
    assert detect_hearthstone_window_info(empty_q) is None
    assert empty_q.window_list_calls == [
        _MockQuartz.kCGWindowListOptionOnScreenOnly,
        _MockQuartz.kCGWindowListOptionAll,
    ]


def test_bg_vm_executor_screencapture_uses_temp_files_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    import io
    from types import SimpleNamespace

    from PIL import Image

    import scripts.bg_vm_executor as bg_vm

    def _make_png(rgb: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", size, rgb).save(buf, format="PNG")
        return buf.getvalue()

    def _make_jpg(rgb: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", size, rgb).save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    png_bytes = _make_png((20, 120, 220))
    jpg_bytes = _make_jpg((220, 80, 30))

    hs_win = {
        "kCGWindowLayer": 0,
        "kCGWindowNumber": 777,
        "kCGWindowOwnerName": "Hearthstone",
        "kCGWindowBounds": {
            "X": 288.0,
            "Y": 147.0,
            "Width": 1428.0,
            "Height": 991.0,
        },
    }

    # Build a PointerBackend operating in quartz mode (without CGWindowListCreateImage
    # so _capture_live_jpeg exercises step 2 and step 3 screencapture paths)
    backend = bg_vm.PointerBackend(mock=True)
    backend.mock = False
    backend._quartz = _MockQuartz(windows=[], all_windows=[hs_win])
    assert backend.backend_name == "quartz"

    recorded_cmds: list[list[str]] = []
    temp_paths_seen: list[Path] = []
    fail_window_capture = False

    def _fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        recorded_cmds.append(list(cmd))
        assert "-" not in cmd, f"screencapture must never use '-' stdout arg: {cmd}"
        out_path = Path(cmd[-1])
        assert out_path.exists(), "Temp file should exist when passed to screencapture"
        temp_paths_seen.append(out_path)
        if "-l" in cmd:
            assert out_path.suffix == ".jpg"
            if fail_window_capture:
                return SimpleNamespace(returncode=1, stdout=b"", stderr=b"window error")
            out_path.write_bytes(jpg_bytes)
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
        assert out_path.suffix == ".png"
        out_path.write_bytes(png_bytes)
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(bg_vm.subprocess, "run", _fake_run)

    # 1. screenshot() uses a .png temp file, returns bytes, and cleans up the file
    shot = backend.screenshot()
    assert shot == png_bytes
    assert len(recorded_cmds) == 1
    assert recorded_cmds[0][:4] == ["screencapture", "-x", "-t", "png"]
    assert not temp_paths_seen[-1].exists()

    # 2. capture_frame() finds off-screen window and captures via -l <wid> temp .jpg
    recorded_cmds.clear()
    temp_paths_seen.clear()
    frame_ok = backend.capture_frame(width=160, height=90, quality=75)
    assert frame_ok["ok"] is True
    assert len(recorded_cmds) == 1
    assert recorded_cmds[0][:7] == [
        "screencapture",
        "-x",
        "-o",
        "-l",
        "777",
        "-t",
        "jpg",
    ]
    assert all(not p.exists() for p in temp_paths_seen)

    # 3. Non-zero window capture (-l <wid>) falls through to full-display step 3
    recorded_cmds.clear()
    temp_paths_seen.clear()
    fail_window_capture = True
    frame_fallback = backend.capture_frame(width=160, height=90, quality=75)
    assert frame_fallback["ok"] is True
    assert len(recorded_cmds) == 2
    assert "-l" in recorded_cmds[0]
    assert recorded_cmds[1][:4] == ["screencapture", "-x", "-t", "png"]
    assert all("-" not in c for c in recorded_cmds)
    assert all(not p.exists() for p in temp_paths_seen)

    # 4. Also verify LocalMacExecutor.screenshot() & capture_frame() never pass "-"
    local_cmds: list[list[str]] = []
    local_tmp_paths: list[Path] = []

    class _FakeAsyncProc:
        def __init__(self, rc: int):
            self.returncode = rc

        async def communicate(self) -> tuple[bytes, bytes]:
            return (b"", b"")

    async def _fake_create_subprocess_exec(
        *args: str, **_kwargs: Any
    ) -> _FakeAsyncProc:
        cmd = list(args)
        local_cmds.append(cmd)
        assert "-" not in cmd, f"LocalMacExecutor screencapture must not use '-': {cmd}"
        out_path = Path(cmd[-1])
        assert out_path.exists()
        local_tmp_paths.append(out_path)
        if "-l" in cmd:
            return _FakeAsyncProc(1)  # force fallback to full-display screenshot()
        out_path.write_bytes(png_bytes)
        return _FakeAsyncProc(0)

    monkeypatch.setattr(
        "skydive.executor.asyncio.create_subprocess_exec",
        _fake_create_subprocess_exec,
    )

    async def _run_local() -> None:
        local_exec = LocalMacExecutor(min_jitter_ms=0, max_jitter_ms=0)
        monkeypatch.setattr(
            local_exec,
            "_import_quartz",
            lambda: _MockQuartz(windows=[], all_windows=[hs_win]),
        )
        captured = await local_exec.capture_frame(width=160, height=90, quality=75)
        assert captured is not None
        assert captured.width == 160 and captured.height == 90

    asyncio.run(_run_local())
    assert len(local_cmds) == 2
    assert "-l" in local_cmds[0]
    assert local_cmds[1][:4] == ["screencapture", "-x", "-t", "png"]
    assert all(not p.exists() for p in local_tmp_paths)


def test_local_mac_executor_auto_geometry_refresh_and_health(
    monkeypatch: pytest.MonkeyPatch,
):
    mock_quartz = _MockQuartz(
        [
            {
                "kCGWindowLayer": 0,
                "kCGWindowOwnerName": "Hearthstone",
                "kCGWindowBounds": {
                    "X": 288.0,
                    "Y": 147.0,
                    "Width": 1428.0,
                    "Height": 991.0,
                },
            }
        ]
    )
    monkeypatch.setattr(
        "skydive.executor.check_accessibility_trusted", lambda: True
    )

    state = BattlegroundsState(turn=1, phase="recruiting", gold=0, tavern_tier=1)
    end_turn = next(
        a for a in generate_legal_actions(state) if a.action_type == "END_TURN"
    )

    async def _run():
        # 1. Default geometry=None -> auto_detect_window=True
        executor = LocalMacExecutor(min_jitter_ms=0, max_jitter_ms=0)
        assert executor.auto_detect_window is True
        monkeypatch.setattr(executor, "_import_quartz", lambda: mock_quartz)

        health = await executor.health()
        assert health["ok"] is True
        assert health["accessibility_trusted"] is True
        assert health["hearthstone_window"] == {
            "width": 1428.0,
            "height": 963.0,
            "offset_x": 288.0,
            "offset_y": 175.0,
        }

        res = await executor.execute_action(end_turn, state)
        assert res.ok is True
        expected_geom = BoardGeometry(1428.0, 963.0, 288.0, 175.0)
        expected_pt = expected_geom.end_turn_button()
        assert executor.geometry.to_dict() == expected_geom.to_dict()
        assert res.commands[0].x1 == expected_pt.x
        assert res.commands[0].y1 == expected_pt.y
        mouse_downs = [
            pt
            for ev_type, pt in mock_quartz.posted_events
            if ev_type == mock_quartz.kCGEventLeftMouseDown
        ]
        assert mouse_downs[-1] == (expected_pt.x, expected_pt.y)

        # 2. Moving the window updates geometry dynamically on the next action
        mock_quartz.windows = [
            {
                "kCGWindowLayer": 0,
                "kCGWindowOwnerName": "Hearthstone",
                "kCGWindowBounds": {
                    "X": 100.0,
                    "Y": 50.0,
                    "Width": 1280.0,
                    "Height": 748.0,
                },
            }
        ]
        res2 = await executor.execute_action(end_turn, state)
        assert res2.ok is True
        assert executor.geometry.to_dict() == {
            "width": 1280.0,
            "height": 720.0,
            "offset_x": 100.0,
            "offset_y": 78.0,
        }

        # 3. Explicit geometry -> auto_detect_window=False (geometry stays pinned)
        fixed_geom = BoardGeometry(1600.0, 900.0, 10.0, 20.0)
        fixed_exec = LocalMacExecutor(
            geometry=fixed_geom, min_jitter_ms=0, max_jitter_ms=0
        )
        assert fixed_exec.auto_detect_window is False
        monkeypatch.setattr(fixed_exec, "_import_quartz", lambda: mock_quartz)
        res3 = await fixed_exec.execute_action(end_turn, state)
        assert res3.ok is True
        assert fixed_exec.geometry.to_dict() == fixed_geom.to_dict()
        fixed_pt = fixed_geom.end_turn_button()
        assert (res3.commands[0].x1, res3.commands[0].y1) == (fixed_pt.x, fixed_pt.y)

    asyncio.run(_run())


def test_discover_default_power_log_multi_dir_and_tailer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # Verify default fallback list includes the two /Volumes/workspace paths
    assert Path("/Volumes/workspace/Hearthstone/Logs") in DEFAULT_POWER_LOG_DIRS
    assert Path("/Volumes/workspace/Game/Hearthstone/Logs") in DEFAULT_POWER_LOG_DIRS

    dir_home = tmp_path / "home_logs"
    dir_ws = tmp_path / "workspace_hs_logs"
    dir_game = tmp_path / "workspace_game_hs_logs"
    dir_missing = tmp_path / "does_not_exist"

    (dir_home / "Hearthstone_2026_12_10_01_00_00").mkdir(parents=True)
    (dir_ws / "Hearthstone_2026_12_19_06_20_00").mkdir(parents=True)
    (dir_game / "Hearthstone_2026_12_15_12_00_00").mkdir(parents=True)

    log_home = dir_home / "Hearthstone_2026_12_10_01_00_00" / "Power.log"
    log_ws = dir_ws / "Hearthstone_2026_12_19_06_20_00" / "Power.log"
    log_game = dir_game / "Hearthstone_2026_12_15_12_00_00" / "Power.log"

    log_home.write_text("old home log\n", encoding="utf-8")
    os.utime(log_home, (1000, 1000))
    log_game.write_text("older game log\n", encoding="utf-8")
    os.utime(log_game, (2000, 2000))
    log_ws.write_text(REALISTIC_POWER_LOG, encoding="utf-8")
    os.utime(log_ws, (3000, 3000))

    # Picks newest by mtime across all existing directories
    assert (
        discover_default_power_log([dir_missing, dir_home, dir_ws, dir_game]) == log_ws
    )

    # Monkeypatch DEFAULT_POWER_LOG_DIRS to test Tailer & smoke check defaults
    monkeypatch.setattr(
        "skydive.power_log.DEFAULT_POWER_LOG_DIRS",
        (dir_home, dir_ws, dir_game),
    )
    assert discover_default_power_log() == log_ws
    assert discover_latest_power_log(None) == log_ws

    # PowerLogTailer(None) uses discover_default_power_log()
    tailer_default = PowerLogTailer(None)
    assert tailer_default.current_log_path() == log_ws
    events = tailer_default.poll_once()
    assert any(e.kind == "game_started" for e in events)
    assert tailer_default.state.phase == "recruiting"

    # Explicit watch_path continues to watch only the specified directory
    tailer_explicit = PowerLogTailer(dir_home)
    assert tailer_explicit.current_log_path() == log_home

    # bg_smoke_check uses discover_default_power_log() when power_log_dir is None
    monkeypatch.setattr(
        "scripts.bg_smoke_check.check_accessibility_trusted", lambda: True
    )
    monkeypatch.setattr(
        "scripts.bg_smoke_check.detect_hearthstone_window_bounds",
        lambda: BoardGeometry(1428.0, 963.0, 288.0, 175.0),
    )
    report = run_smoke_check(
        hs_path=tmp_path,
        utm_dir=tmp_path,
        log_config_path=tmp_path / "missing_log.config",
        power_log_dir=None,
        archon_url=None,
    )
    assert report["latest_power_log"]["found"] is True
    assert report["latest_power_log"]["path"] == str(log_ws)
    assert report["accessibility_trusted"] is True
    assert report["hearthstone_window"] == {
        "found": True,
        "width": 1428.0,
        "height": 963.0,
        "offset_x": 288.0,
        "offset_y": 175.0,
    }
    _print_human(report)
    out = capsys.readouterr().out
    assert "Accessibility trust" in out
    assert "1428x963 at (288, 175)" in out


# ---------------------------------------------------------------------------
# 10. Open-Skydive Phase 1 + Phase 2: Full-Duplex, BGExecutor.app & Multimodal
# ---------------------------------------------------------------------------


def _solid_jpeg(
    rgb: tuple[int, int, int], width: int = 640, height: int = 360
) -> bytes:
    import io

    from PIL import Image

    img = Image.new("RGB", (width, height), rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _assert_valid_duplex_overlay(duplex: dict[str, Any]) -> None:
    assert isinstance(duplex["enabled"], bool)
    assert duplex["capture_hz"] > 0
    assert isinstance(duplex["vision_latency_ms"], int)
    assert duplex["vision_latency_ms"] >= 0
    assert duplex["frame_diff"] >= 0.0
    assert isinstance(duplex["interrupts"], int)
    assert duplex["interrupts"] >= 0
    assert isinstance(duplex["multimodal_train"], bool)
    assert duplex["visual_mode"] in ("hybrid", "visual", "text")
    overlay = duplex.get("overlay")
    assert isinstance(overlay, dict)
    assert overlay["kind"] in ("click", "drag")
    for key in ("x1", "y1", "x2", "y2"):
        val = overlay[key]
        assert isinstance(val, (int, float))
        assert 0.0 <= float(val) <= 1.0, f"{key}={val} out of [0, 1]"
    box = overlay["box"]
    assert isinstance(box, list) and len(box) == 4
    for v in box:
        assert isinstance(v, (int, float))
        assert 0.0 <= float(v) <= 1.0, f"box coord {v} out of [0, 1]"
    assert isinstance(overlay["label"], str)
    assert isinstance(overlay["interrupted"], bool)
    assert isinstance(overlay["timestamp"], str) and len(overlay["timestamp"]) > 0


def test_frame_diff_gate_and_rolling_buffer():
    from skydive.duplex import FrameDiffGate, RollingFrameBuffer
    from skydive.executor import CapturedFrame

    gate = FrameDiffGate(
        threshold=0.025,
        scene_cut_threshold=0.12,
        max_idle_interval_s=4.0,
    )
    f_dark = _solid_jpeg((30, 30, 30))
    f_slight = _solid_jpeg((45, 45, 45))  # ~15/255 = 0.059 (>= 0.025, < 0.12)
    f_bright = _solid_jpeg((230, 230, 230))  # ~185/255 = 0.725 (>= 0.12 -> scene_cut)

    # Initial frame is always accepted, not a scene cut
    r0 = gate.evaluate(f_dark, timestamp=10.0)
    assert r0.accepted is True
    assert r0.scene_cut is False
    assert r0.reason == "initial"

    # Identical frame within idle window is skipped
    r1 = gate.evaluate(f_dark, timestamp=10.5)
    assert r1.accepted is False
    assert r1.scene_cut is False
    assert r1.reason == "static"
    assert r1.diff < 0.005

    # Moderate visual motion accepted without scene-cut interrupt
    r2 = gate.evaluate(f_slight, timestamp=11.0)
    assert r2.accepted is True
    assert r2.scene_cut is False
    assert r2.reason == "motion"
    assert 0.025 <= r2.diff < 0.12

    # Sudden major scene transition triggers scene_cut interrupt!
    r3 = gate.evaluate(f_bright, timestamp=11.4)
    assert r3.accepted is True
    assert r3.scene_cut is True
    assert r3.reason == "scene_cut"
    assert r3.diff >= 0.12

    # Static frame after max_idle_interval_s is force-accepted
    r4 = gate.evaluate(f_bright, timestamp=16.0)
    assert r4.accepted is True
    assert r4.scene_cut is False
    assert r4.reason == "max_idle"

    # RollingFrameBuffer caps at max_frames=2
    buf = RollingFrameBuffer(max_frames=2)
    for i, data in enumerate((f_dark, f_slight, f_bright)):
        buf.push(
            CapturedFrame(jpeg_bytes=data, width=640, height=360, timestamp=float(i)),
            diff=0.05 * (i + 1),
            scene_cut=(i == 2),
        )
    assert len(buf) == 2
    assert [f.seq for f in buf.frames()] == [2, 3]
    latest = buf.latest()
    assert latest is not None and latest.seq == 3 and latest.scene_cut is True


def test_visual_ui_grounding_parser_and_overlay():
    from skydive.duplex import parse_ui_action, ui_action_to_overlay

    click = parse_ui_action(
        "<think>Click Play button.</think>\n<ui_action>CLICK 0.50 0.72</ui_action>"
    )
    assert click.valid is True
    assert click.kind == "click"
    assert click.x1 == pytest.approx(0.50)
    assert click.y1 == pytest.approx(0.72)
    assert "Play button" in click.think_text
    c_overlay = ui_action_to_overlay(click)
    assert c_overlay is not None
    assert c_overlay["kind"] == "click"
    assert 0.0 <= c_overlay["x1"] <= 1.0 and 0.0 <= c_overlay["y1"] <= 1.0

    drag = parse_ui_action(
        "<think>Drag card onto board.</think>"
        "<ui_action>DRAG 0.4 0.3 0.5 0.8</ui_action>"
    )
    assert drag.valid is True
    assert drag.kind == "drag"
    assert (drag.x1, drag.y1, drag.x2, drag.y2) == (0.4, 0.3, 0.5, 0.8)
    d_overlay = ui_action_to_overlay(drag)
    assert d_overlay is not None
    assert d_overlay["kind"] == "drag"
    assert all(0.0 <= v <= 1.0 for v in d_overlay["box"])

    wait = parse_ui_action(
        "<think>Wait for animation.</think><ui_action>WAIT</ui_action>"
    )
    assert wait.valid is True
    assert wait.kind == "wait"
    assert ui_action_to_overlay(wait) is None

    # Comma-separated coords work cleanly
    comma = parse_ui_action("<ui_action>CLICK 0.25, 0.75</ui_action>")
    assert comma.valid is True and comma.x1 == 0.25 and comma.y1 == 0.75

    # Reject out-of-range, missing tag, unknown verb, and wrong arg counts
    assert parse_ui_action("<ui_action>CLICK 1.25 0.5</ui_action>").valid is False
    assert (
        parse_ui_action("<ui_action>DRAG -0.1 0.2 0.3 0.4</ui_action>").valid is False
    )
    assert parse_ui_action("<ui_action>CLICK 0.5</ui_action>").valid is False
    assert parse_ui_action("<ui_action>SCROLL 0.5 0.5</ui_action>").valid is False
    assert parse_ui_action("no action tag at all").valid is False


def test_duplex_stream_controller_decoupled_perception_and_barge_in():
    from skydive.duplex import DuplexStreamController, FrameDiffGate

    f_a = _solid_jpeg((20, 20, 20))
    f_b = _solid_jpeg((240, 240, 240))  # huge jump -> scene cut
    frames = [f_a, f_a, f_b, f_b, f_b]

    def _provider(_w: int, _h: int, _q: int, step: int) -> bytes:
        return frames[min(step, len(frames) - 1)]

    async def _run():
        executor = DryRunExecutor(
            simulated_action_delay_s=0.4,
            frame_provider=_provider,
        )
        decision_events: list[int] = []

        async def _on_decision(buffered: Any) -> None:
            if buffered is not None:
                decision_events.append(buffered.seq)

        controller = DuplexStreamController(
            executor,
            capture_hz=40.0,
            diff_gate=FrameDiffGate(threshold=0.025, scene_cut_threshold=0.12),
            on_decision=_on_decision,
        )
        async with controller:
            # First frame captured
            await asyncio.sleep(0.03)
            # Launch a long-running drag; the perception loop hits f_b scene cut and
            # fires Barge-In interrupt while drag is in-flight!
            async with controller.action_guard():
                res = await executor.drag(300.0, 260.0, 640.0, 620.0)
            assert res.ok is True
            assert res.interrupted is True
            assert executor.interrupt_count >= 1
            assert controller.interrupt_count >= 1
            assert any(ev.reason == "scene_cut" for ev in controller.interrupt_events)
            assert controller.frames_captured >= 3
            assert len(decision_events) >= 1

    asyncio.run(_run())


def test_bg_executor_app_bundle_and_daemon_frame_interrupt(tmp_path: Path):
    import base64
    import io
    import plistlib
    import shutil
    import subprocess
    import sys

    from PIL import Image

    from scripts.bg_vm_executor import VMExecutorHTTPServer
    from scripts.build_bg_executor_app import (
        DEFAULT_BUNDLE_ID,
        _render_objc_cocoa_host,
        build_bg_executor_app,
    )

    # 1. Build standalone BGExecutor.app bundle in tmp_path

    app_out = tmp_path / "BGExecutor.app"
    log_path = tmp_path / "bg-executor.log"
    built = build_bg_executor_app(
        app_out,
        python_path=Path("/Volumes/workspace/github/nano-areal/.venv/bin/python"),
        log_path=str(log_path),
        codesign=True,
    )
    assert built["ok"] is True
    assert built["log_path"] == str(log_path)
    plist_path = app_out / "Contents" / "Info.plist"
    exe_path = app_out / "Contents" / "MacOS" / "BGExecutor"
    assert plist_path.is_file()
    assert exe_path.is_file()
    assert os.access(exe_path, os.X_OK)
    if shutil.which("clang"):
        assert built["is_macho"] is True
        if sys.platform == "darwin":
            assert built["cocoa_host"] is True
            if shutil.which("otool"):
                otool_proc = subprocess.run(
                    ["otool", "-L", str(exe_path)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert "Cocoa.framework" in otool_proc.stdout
                assert "ApplicationServices.framework" in otool_proc.stdout
                assert "CoreGraphics.framework" in otool_proc.stdout
            if shutil.which("codesign"):
                assert built["signed"] is True
                verify_proc = subprocess.run(
                    ["codesign", "--verify", "--deep", "--strict", str(app_out)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert verify_proc.returncode == 0, verify_proc.stderr

    # Verify Objective-C Cocoa menu-bar host template uses NSTask + native TCC prompts
    objc_src = _render_objc_cocoa_host(
        python_path="/usr/bin/python3",
        script_path="/tmp/bg_vm_executor.py",
        repo_root="/tmp/repo",
        default_host="127.0.0.1",
        default_port=8765,
        log_path=str(log_path),
    )
    assert "NSStatusBar" in objc_src
    assert "NSTask" in objc_src
    assert "AXIsProcessTrustedWithOptions" in objc_src
    assert "kAXTrustedCheckOptionPrompt" in objc_src
    assert "CGRequestScreenCaptureAccess" in objc_src
    assert "applicationShouldHandleReopen:" in objc_src
    assert "applicationWillTerminate:" in objc_src
    assert "Restart Executor" in objc_src
    assert "Quit BGExecutor" in objc_src
    assert "execv(" not in objc_src

    plist = plistlib.loads(plist_path.read_bytes())
    assert plist["CFBundleIdentifier"] == DEFAULT_BUNDLE_ID
    assert plist["LSUIElement"] is True
    assert "NSScreenCaptureUsageDescription" in plist
    assert "NSAppleEventsUsageDescription" in plist

    # Also verify shell-stub fallback builds cleanly
    shell_app = tmp_path / "BGExecutorShell.app"
    built_shell = build_bg_executor_app(shell_app, use_shell_stub=True, codesign=False)
    assert built_shell["is_macho"] is False
    assert built_shell["cocoa_host"] is False
    assert (shell_app / "Contents" / "MacOS" / "BGExecutor").read_text(
        encoding="utf-8"
    ).startswith("#!/bin/sh")

    # Verify bg_vm_executor.py enables SO_REUSEADDR for clean restarts
    assert VMExecutorHTTPServer.allow_reuse_address is True
    rebind_srv1 = create_vm_server("127.0.0.1", 0, mock=True)
    rebind_port = rebind_srv1.server_address[1]
    rebind_srv1.server_close()
    rebind_srv2 = create_vm_server("127.0.0.1", rebind_port, mock=True)
    try:
        assert rebind_srv2.server_address[1] == rebind_port
    finally:
        rebind_srv2.server_close()

    # 2. Test bg_vm_executor.py /health, /frame, /drag & /interrupt over loopback
    token = "skydive-secret"
    server = create_vm_server(
        "127.0.0.1", 0, token=token, mock=True, mock_step_delay_s=0.03
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def _run():
        good = VMHttpExecutor(base_url=f"http://127.0.0.1:{port}", token=token)
        bad = VMHttpExecutor(base_url=f"http://127.0.0.1:{port}", token="wrong")
        try:
            health = await good.health()
            assert health["ok"] is True
            assert health["backend"] == "mock"
            assert "accessibility_trusted" in health
            assert "screen_recording_ready" in health
            assert "hearthstone_window" in health
            assert "active_action_id" in health

            # /frame returns 640x360 JPEG + bounds + latency
            frame = await good.capture_frame(width=640, height=360, quality=70)
            assert frame is not None
            assert frame.width == 640 and frame.height == 360
            assert frame.data_url.startswith("data:image/jpeg;base64,")
            with Image.open(io.BytesIO(frame.jpeg_bytes)) as img:
                assert img.size == (640, 360)

            # Raw /frame auth check
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}", trust_env=False
            ) as raw_http:
                unauth = await raw_http.get("/frame")
                assert unauth.status_code == 401
                authed = await raw_http.get(
                    "/frame?width=320&height=180&quality=65",
                    headers={"Authorization": f"Bearer {token}"},
                )
                assert authed.status_code == 200
                body = authed.json()
                assert body["width"] == 320 and body["height"] == 180
                assert len(base64.b64decode(body["image_b64"])) > 100

            # Start slow drag and abort mid-flight via POST /interrupt
            drag_task = asyncio.create_task(
                good.drag(400.0, 265.0, 640.0, 620.0, duration_ms=400)
            )
            await asyncio.sleep(0.06)
            intr = await good.interrupt()
            assert intr["ok"] is True
            assert intr["was_active"] is True
            drag_res = await drag_task
            assert drag_res.ok is True
            assert drag_res.interrupted is True
            overlay = drag_res.detail["normalized_overlay"]
            assert overlay["kind"] == "drag"
            assert overlay["interrupted"] is True
            for key in ("x1", "y1", "x2", "y2"):
                assert 0.0 <= overlay[key] <= 1.0
            assert all(0.0 <= v <= 1.0 for v in overlay["box"])
        finally:
            await good.aclose()
            await bad.aclose()

    try:
        asyncio.run(_run())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_bg_executor_app_non_macos_c_stub_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import shutil

    from scripts.build_bg_executor_app import build_bg_executor_app

    # Simulate non-darwin environment: skips Cocoa ObjC compile and falls back
    monkeypatch.setattr("scripts.build_bg_executor_app.sys.platform", "linux")
    fallback_app = tmp_path / "BGExecutorFallback.app"
    built = build_bg_executor_app(fallback_app, codesign=False)
    assert built["ok"] is True
    assert built["cocoa_host"] is False
    assert built["signed"] is False
    exe_path = fallback_app / "Contents" / "MacOS" / "BGExecutor"
    assert exe_path.is_file()
    assert os.access(exe_path, os.X_OK)
    if shutil.which("clang"):
        assert built["is_macho"] is True


def test_multimodal_messages_duplex_hud_and_drgrpo_runner(tmp_path: Path):
    import base64

    from skydive.duplex import (
        build_hybrid_multimodal_prompt,
        build_visual_ui_prompt,
    )

    def _image_urls(messages: list[dict[str, Any]]) -> list[str]:
        return [
            block["image_url"]["url"]
            for msg in messages
            if isinstance(msg.get("content"), list)
            for block in msg["content"]
            if isinstance(block, dict) and block.get("type") == "image_url"
        ]

    # 1. Multimodal prompt builders emit OpenAI image_url blocks archon accepts
    jpeg = _solid_jpeg((110, 140, 190))
    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    hybrid_msgs = build_hybrid_multimodal_prompt(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "T1 | Gold=3\nActions:\n[0] END_TURN"},
        ],
        data_url,
    )
    assert _image_urls(hybrid_msgs) == [data_url]
    assert "END_TURN" in _user_text_of({"messages": hybrid_msgs})
    visual_msgs = build_visual_ui_prompt(data_url, phase="lobby")
    assert _image_urls(visual_msgs) == [data_url]

    # 2. Multimodal-aware fake archon for a --duplex --multimodal-train dry-run
    received_image_requests: list[str] = []

    def _responder(body: dict[str, Any]) -> str:
        received_image_requests.extend(_image_urls(body["messages"]))
        user_text = _user_text_of(body)
        if "Current UI phase:" in user_text:
            return (
                "<think>Click Play button.</think>\n"
                "<ui_action>CLICK 0.50 0.72</ui_action>"
            )
        return _mock_decision_content(user_text)

    with _FakeArchon(responder=_responder) as fake:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--mode",
                "dry-run",
                "--duplex",
                "--multimodal-train",
                "--algorithm",
                "dr_grpo",
                "--max-matches",
                "1",
                "--output",
                str(tmp_path / "mm_run"),
                "--archon-url",
                fake.url,
                "--dry-run-turns",
                "2",
            ]
        )
        summary = asyncio.run(run_online_rl(args))
        assert summary["duplex"] is True
        assert summary["multimodal_train"] is True
        assert summary["matches_completed"] == 1
        assert summary["groups_submitted"] == 1
        assert summary["training_steps"][0]["algorithm"] == "dr_grpo"
        assert len(received_image_requests) >= 2
        assert all(
            url.startswith("data:image/jpeg;base64,") for url in received_image_requests
        )
        # Hybrid (image + log) policy calls are recorded and submitted
        submitted = {e["id"] for e in fake.submissions[0]["episodes"]}
        policy = fake.policy_requests()
        assert submitted == {c["id"] for c in policy}
        assert all(_image_urls(c["body"]["messages"]) for c in policy)
        assert fake.open == set()

        # Verify zero-migration duplex + overlay HUD schema in SQLite bg_turns
        telemetry = SupabaseTelemetryClient(
            tmp_path / "mm_run" / "battlegrounds.sqlite3"
        )
        turns = telemetry.read_table("bg_turns")
        assert len(turns) >= 2
        for row in turns:
            snap = json.loads(row["board_snapshot"])
            assert "duplex" in snap
            _assert_valid_duplex_overlay(snap["duplex"])
            assert snap["duplex"]["multimodal_train"] is True
            assert snap["duplex"]["visual_mode"] == "hybrid"

        # Verify Visual UI Grounding step executes pixel-mapped click + HUD overlay
        from openai import AsyncOpenAI

        from skydive.duplex import DuplexStreamController

        async def _run_visual_ui():
            exec_dry = DryRunExecutor(
                geometry=BoardGeometry(1000.0, 500.0, 100.0, 50.0)
            )
            ctrl = DuplexStreamController(exec_dry, capture_hz=10.0)
            client = AsyncOpenAI(
                base_url=f"{fake.url}/v1",
                api_key="test-key",
                max_retries=0,
            )
            try:
                res = await ctrl.step_visual_ui_grounding(
                    client, "default", phase="lobby", context_hint="click play"
                )
                assert res["ok"] is True
                assert res["visual_mode"] == "visual"
                assert res["parsed"].valid is True
                assert res["parsed"].kind == "click"
                assert len(exec_dry.history) == 1
                cmd = exec_dry.history[0]
                assert cmd.kind == "click"
                assert cmd.x1 == pytest.approx(600.0)  # 100 + 0.50 * 1000
                assert cmd.y1 == pytest.approx(410.0)  # 50 + 0.72 * 500
                duplex_meta = ctrl.telemetry_dict(
                    multimodal_train=True, visual_mode="visual"
                )
                _assert_valid_duplex_overlay(duplex_meta)
                assert duplex_meta["visual_mode"] == "visual"
            finally:
                await client.close()

        asyncio.run(_run_visual_ui())
        ui_call = fake.chat[-1]
        assert ui_call["headers"]["x-archon-adapter"] == "base"
        assert ui_call["headers"]["x-archon-record"] == "0"
        assert ui_call["outcome"] == "skipped_base"
        assert "repetition_penalty" not in ui_call["body"]
        assert fake.rejected == []

        # Verify bg_agent_status.current_board carries duplex + overlay on steps
        status_boards: list[dict[str, Any]] = []

        def _capture_status_transport(request: httpx.Request) -> httpx.Response:
            table = request.url.path.rsplit("/", 1)[-1]
            if table == "bg_agent_status":
                body = json.loads(request.content.decode("utf-8"))
                status_boards.append(body.get("current_board") or {})
            return httpx.Response(201)

        async def _run_status_check():
            mock_http = httpx.AsyncClient(
                transport=httpx.MockTransport(_capture_status_transport)
            )
            tel = SupabaseTelemetryClient(
                tmp_path / "status_duplex.sqlite3",
                supabase_url="https://example.supabase.co",
                service_role_key="test-key",
                http_client=mock_http,
            )
            agent = BattlegroundsAgent(
                executor=DryRunExecutor(),
                telemetry=tel,
                duplex_enabled=True,
                multimodal_train=True,
                capture_hz=2.5,
            )
            try:
                await agent.run(
                    {"mode": "dry-run", "seed": 5, "max_turns": 1},
                    base_url=f"{fake.url}/v1",
                    api_key="test-key",
                )
            finally:
                await tel.aclose()
                await mock_http.aclose()

        asyncio.run(_run_status_check())
        assert len(status_boards) >= 1
        assert any("duplex" in b for b in status_boards)
        for board in status_boards:
            if "duplex" in board and board["duplex"].get("overlay") is not None:
                _assert_valid_duplex_overlay(board["duplex"])


# ---------------------------------------------------------------------------
# 11. Live Power.log from_end, Duplex Visual UI Lobby/GameOver & Native Bridge
# ---------------------------------------------------------------------------


def test_native_pointer_bridge_client_and_backend(monkeypatch: pytest.MonkeyPatch):
    import socket
    import tempfile

    import scripts.bg_vm_executor as bg_vm

    # Keep AF_UNIX path well below macOS's 104-byte sun_path limit.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="bg-bridge-") as sock_dir:
        sock_path = Path(sock_dir) / "native.sock"
        recorded_requests: list[dict[str, Any]] = []
        close_after_first = {"armed": False}
        stop_server = threading.Event()

        srv_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv_sock.bind(str(sock_path))
        srv_sock.listen(8)
        srv_sock.settimeout(0.1)

        def _handle_conn(conn: socket.socket) -> None:
            try:
                rfile = conn.makefile("rb")
                while not stop_server.is_set():
                    line = rfile.readline()
                    if not line:
                        break
                    req = json.loads(line.decode("utf-8"))
                    recorded_requests.append(req)
                    op = req.get("op")
                    if op == "health":
                        resp: dict[str, Any] = {
                            "ok": True,
                            "accessibility_trusted": True,
                            "screen_recording_ready": True,
                        }
                    elif op == "post":
                        resp = {"ok": True}
                    else:
                        resp = {"ok": False, "error": "unknown op"}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                    if close_after_first["armed"]:
                        close_after_first["armed"] = False
                        break
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

        def _accept_loop() -> None:
            while not stop_server.is_set():
                try:
                    conn, _ = srv_sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(
                    target=_handle_conn, args=(conn,), daemon=True
                ).start()

        accept_thread = threading.Thread(target=_accept_loop, daemon=True)
        accept_thread.start()

        try:
            # 1. Unset / missing socket env returns None
            monkeypatch.delenv("BG_NATIVE_POINTER_SOCK", raising=False)
            assert bg_vm.NativePointerBridgeClient.from_env() is None
            monkeypatch.setenv(
                "BG_NATIVE_POINTER_SOCK", str(Path(sock_dir) / "nope.sock")
            )
            assert bg_vm.NativePointerBridgeClient.from_env() is None

            # 2. Point env to live mock AF_UNIX bridge & verify reconnect resilience
            monkeypatch.setenv("BG_NATIVE_POINTER_SOCK", str(sock_path))
            client = bg_vm.NativePointerBridgeClient.from_env()
            assert client is not None
            close_after_first["armed"] = True
            h1 = client.health()
            assert h1 == {
                "ok": True,
                "accessibility_trusted": True,
                "screen_recording_ready": True,
            }
            # Server closed after first reply; second call must reconnect cleanly
            h2 = client.health()
            assert h2["ok"] is True
            client.close()

            # 3. PointerBackend uses native-cocoa-bridge even if local AX check is False
            monkeypatch.setattr(bg_vm, "check_accessibility_trusted", lambda: False)
            monkeypatch.setattr(bg_vm, "check_screen_recording_ready", lambda: False)
            backend = bg_vm.PointerBackend(mock=False)
            backend._quartz = None  # Force pure native-cocoa-bridge path
            try:
                assert backend.backend_name == "native-cocoa-bridge"
                health = backend.health_info()
                assert health["ok"] is True
                assert health["backend"] == "native-cocoa-bridge"
                assert health["accessibility_trusted"] is True
                assert health["screen_recording_ready"] is True

                # Click over native bridge: moves + down + up
                recorded_requests.clear()
                click_res = backend.click(412.5, 518.0, label="Play", step_delay_ms=0.0)
                assert click_res["ok"] is True
                assert click_res["interrupted"] is False
                assert click_res["backend"] == "native-cocoa-bridge"
                post_events = [r for r in recorded_requests if r.get("op") == "post"]
                assert any(r["event"] == "move" for r in post_events)
                downs = [r for r in post_events if r["event"] == "down"]
                ups = [r for r in post_events if r["event"] == "up"]
                assert len(downs) == 1
                assert (downs[0]["x"], downs[0]["y"]) == (412.5, 518.0)
                assert len(ups) == 1
                assert (ups[0]["x"], ups[0]["y"]) == (412.5, 518.0)

                # Drag over native bridge: moves + down + drags + up
                recorded_requests.clear()
                drag_res = backend.drag(
                    300.0, 260.0, 640.0, 620.0, duration_ms=10, step_delay_ms=0.0
                )
                assert drag_res["ok"] is True
                assert drag_res["interrupted"] is False
                assert drag_res["backend"] == "native-cocoa-bridge"
                drag_posts = [r for r in recorded_requests if r.get("op") == "post"]
                assert drag_posts[0]["event"] == "move"
                assert any(
                    r["event"] == "down" and r["x"] == 300.0 and r["y"] == 260.0
                    for r in drag_posts
                )
                assert any(r["event"] == "drag" for r in drag_posts)
                assert drag_posts[-1]["event"] == "up"
                assert drag_posts[-1]["x"] == 640.0 and drag_posts[-1]["y"] == 620.0

                # Interrupt mid-drag must abort and still send mouse-up over bridge
                recorded_requests.clear()
                drag_box: dict[str, Any] = {}

                def _slow_drag() -> None:
                    drag_box["result"] = backend.drag(
                        310.0, 270.0, 700.0, 650.0, duration_ms=500, step_delay_ms=25.0
                    )

                drag_thread = threading.Thread(target=_slow_drag)
                drag_thread.start()
                # Wait until mouse down has been posted (drag in progress)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if any(
                        r.get("op") == "post" and r.get("event") == "down"
                        for r in list(recorded_requests)
                    ):
                        break
                    time.sleep(0.01)
                intr = backend.interrupt()
                drag_thread.join(timeout=3.0)
                assert intr["ok"] is True
                assert intr["was_active"] is True
                assert drag_box["result"]["interrupted"] is True
                intr_posts = [r for r in recorded_requests if r.get("op") == "post"]
                assert any(r["event"] == "down" for r in intr_posts)
                assert intr_posts[-1]["event"] == "up"
            finally:
                backend.close()

            # 4. Fallback to direct Quartz when BG_NATIVE_POINTER_SOCK is unset
            monkeypatch.delenv("BG_NATIVE_POINTER_SOCK", raising=False)
            mock_q = _MockQuartz(windows=[])
            q_backend = bg_vm.PointerBackend(mock=True)
            q_backend.mock = False
            q_backend._quartz = mock_q
            assert q_backend.backend_name == "quartz"
            q_res = q_backend.click(200.0, 300.0, step_delay_ms=0.0)
            assert q_res["ok"] is True
            assert q_res["backend"] == "quartz"
            assert any(
                ev_type == mock_q.kCGEventLeftMouseDown and pt == (200.0, 300.0)
                for ev_type, pt in mock_q.posted_events
            )
            assert any(
                ev_type == mock_q.kCGEventLeftMouseUp and pt == (200.0, 300.0)
                for ev_type, pt in mock_q.posted_events
            )
        finally:
            stop_server.set()
            srv_sock.close()
            accept_thread.join(timeout=2.0)


def test_live_power_log_from_end_and_duplex_visual_ui_grounding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from scripts.run_bg_online_rl import build_power_log_tailer, should_tail_from_end

    # 1. Verify run_bg_online_rl PowerLogTailer from_end policy & --from-beginning flag
    assert should_tail_from_end("vm") is True
    assert should_tail_from_end("local") is True
    assert should_tail_from_end("vm", from_beginning=True) is False
    assert should_tail_from_end("local", from_beginning=True) is False
    assert should_tail_from_end("dry-run") is False
    assert should_tail_from_end("dry-run", from_beginning=False) is False

    log_dir = tmp_path / "hs_logs" / "Hearthstone_2026_12_19_08_00_00"
    log_dir.mkdir(parents=True)
    power_log = log_dir / "Power.log"
    # Pre-populate with an old completed match (simulating earlier tutorial/game)
    power_log.write_text(
        REALISTIC_POWER_LOG + REALISTIC_POWER_LOG_PHASE2, encoding="utf-8"
    )

    vm_tailer = build_power_log_tailer("vm", power_log)
    assert vm_tailer is not None and vm_tailer.from_end is True
    assert vm_tailer.poll_once() == []
    assert vm_tailer.state.phase == "lobby"

    local_tailer = build_power_log_tailer("local", power_log)
    assert local_tailer is not None and local_tailer.from_end is True

    replay_live_tailer = build_power_log_tailer("vm", power_log, from_beginning=True)
    assert replay_live_tailer is not None and replay_live_tailer.from_end is False
    assert any(ev.kind == "game_over" for ev in replay_live_tailer.poll_once())

    dry_tailer = build_power_log_tailer("dry-run", power_log)
    assert dry_tailer is not None and dry_tailer.from_end is False
    assert build_power_log_tailer("dry-run", None) is None

    # Verify CLI --from-beginning + run_online_rl instantiation
    parser = build_arg_parser()
    assert parser.parse_args(["--mode", "vm"]).from_beginning is False
    assert (
        parser.parse_args(["--mode", "vm", "--from-beginning"]).from_beginning is True
    )

    captured_tailer_kwargs: list[dict[str, Any]] = []
    real_tailer_cls = PowerLogTailer

    def _spy_tailer(path: Any = None, **kwargs: Any) -> PowerLogTailer:
        captured_tailer_kwargs.append({"path": path, **kwargs})
        return real_tailer_cls(path, **kwargs)

    class _StopAfterInit(RuntimeError):
        pass

    async def _stop_on_status(self: Any, **_kwargs: Any) -> dict[str, Any]:
        raise _StopAfterInit()

    monkeypatch.setattr("scripts.run_bg_online_rl.PowerLogTailer", _spy_tailer)
    monkeypatch.setattr(
        SupabaseTelemetryClient, "upsert_agent_status", _stop_on_status
    )

    with _FakeArchon() as fake:
        for cli_args, expected_from_end in (
            (
                [
                    "--mode",
                    "vm",
                    "--power-log",
                    str(power_log),
                    "--max-matches",
                    "1",
                    "--output",
                    str(tmp_path / "o1"),
                ],
                True,
            ),
            (
                [
                    "--mode",
                    "local",
                    "--power-log",
                    str(power_log),
                    "--max-matches",
                    "1",
                    "--output",
                    str(tmp_path / "o2"),
                ],
                True,
            ),
            (
                [
                    "--mode",
                    "vm",
                    "--power-log",
                    str(power_log),
                    "--from-beginning",
                    "--max-matches",
                    "1",
                    "--output",
                    str(tmp_path / "o3"),
                ],
                False,
            ),
            (
                [
                    "--mode",
                    "dry-run",
                    "--power-log",
                    str(power_log),
                    "--max-matches",
                    "1",
                    "--output",
                    str(tmp_path / "o4"),
                ],
                False,
            ),
        ):
            captured_tailer_kwargs.clear()
            parsed_args = parser.parse_args([*cli_args, "--archon-url", fake.url])
            with pytest.raises(_StopAfterInit):
                asyncio.run(run_online_rl(parsed_args))
            assert len(captured_tailer_kwargs) == 1
            assert captured_tailer_kwargs[0]["from_end"] is expected_from_end

    monkeypatch.undo()

    # 2. Verify live --duplex BattlegroundsAgent enters Visual UI Grounding in
    #    both "lobby" (from_end=True) and stale "game_over" (between matches)
    ui_prompts_seen: list[str] = []

    class _DuplexLiveMockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_content = body["messages"][-1]["content"]
            if isinstance(user_content, list):
                user_text = "\n".join(
                    b["text"] for b in user_content if b.get("type") == "text"
                )
            else:
                user_text = str(user_content)

            if "Current UI phase:" in user_text:
                ui_prompts_seen.append(user_text)
                content = (
                    "<think>Click Battlegrounds / 酒馆战棋 to start match.</think>\n"
                    "<ui_action>CLICK 0.50 0.68</ui_action>"
                )
            else:
                chosen_id = 0
                for line in user_text.splitlines():
                    if line.startswith("[") and "] END_TURN" in line:
                        chosen_id = int(line.split("]")[0][1:])
                        break
                content = f"<think>End turn.</think>\n<action>{chosen_id}</action>"

            payload = {
                "id": f"chatcmpl-live-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "default"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                        "logprobs": {"content": []},
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 12,
                    "total_tokens": 62,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _DuplexLiveMockHandler)
    mock_port = mock_srv.server_address[1]
    mock_thread = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    mock_thread.start()

    status_updates: list[dict[str, Any]] = []

    def _status_transport(request: httpx.Request) -> httpx.Response:
        table = request.url.path.rsplit("/", 1)[-1]
        if table == "bg_agent_status":
            status_updates.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(201)

    class _LobbyAndMatchExecutor(DryRunExecutor):
        def __init__(self, log_file: Path):
            super().__init__()
            self.log_file = log_file
            self.ui_clicks = 0
            self.match_actions = 0
            self._in_match_action = False

        async def click(self, x: float, y: float) -> Any:
            res = await super().click(x, y)
            if not self._in_match_action:
                self.ui_clicks += 1
                # UI click in lobby or post-game launches a new Battlegrounds match!
                with self.log_file.open("a", encoding="utf-8") as fh:
                    fh.write("\n" + REALISTIC_POWER_LOG)
            return res

        async def execute_action(self, action: Any, state: Any) -> Any:
            self._in_match_action = True
            try:
                res = await super().execute_action(action, state)
            finally:
                self._in_match_action = False
            self.match_actions += 1
            # Finish the match after its first recruiting decision
            with self.log_file.open("a", encoding="utf-8") as fh:
                fh.write("\n" + REALISTIC_POWER_LOG_PHASE2)
            return res

    async def _run_two_live_matches() -> None:
        mock_http = httpx.AsyncClient(
            transport=httpx.MockTransport(_status_transport)
        )
        tel = SupabaseTelemetryClient(
            tmp_path / "live_duplex.sqlite3",
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
        )
        live_tailer = PowerLogTailer(power_log, poll_interval_s=0.01, from_end=True)
        exec_live = _LobbyAndMatchExecutor(power_log)
        agent = BattlegroundsAgent(
            executor=exec_live,
            tailer=live_tailer,
            telemetry=tel,
            duplex_enabled=True,
            visual_ui_grounding=True,
            capture_hz=20.0,
            action_settle_s=0.02,
        )
        try:
            # Match 1: starts in "lobby" (old log skipped by from_end=True)
            await agent.run(
                {"mode": "vm"},
                base_url=f"http://127.0.0.1:{mock_port}/v1",
                api_key="test-key",
            )
            assert exec_live.ui_clicks == 1
            assert exec_live.match_actions == 1
            assert live_tailer.state.phase == "game_over"

            # Match 2: starts with stale tailer.state.phase == "game_over"; must
            # enter Visual UI Grounding to click back into a new match!
            await agent.run(
                {"mode": "vm"},
                base_url=f"http://127.0.0.1:{mock_port}/v1",
                api_key="test-key",
            )
            assert exec_live.ui_clicks == 2
            assert exec_live.match_actions == 2
        finally:
            await tel.aclose()
            await mock_http.aclose()

    try:
        asyncio.run(_run_two_live_matches())
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_thread.join(timeout=5)

    assert any("Current UI phase: lobby." in p for p in ui_prompts_seen)
    assert any("Current UI phase: game_over." in p for p in ui_prompts_seen)
    visual_statuses = [
        s
        for s in status_updates
        if isinstance(s.get("current_board"), dict)
        and isinstance(s["current_board"].get("duplex"), dict)
        and s["current_board"]["duplex"].get("visual_mode") == "visual"
    ]
    assert len(visual_statuses) >= 2
    for st in visual_statuses:
        assert st["phase"] == "matching"
        _assert_valid_duplex_overlay(st["current_board"]["duplex"])


def test_bg_executor_app_native_bridge_zero_warnings_and_codesign(tmp_path: Path):
    import shutil
    import subprocess
    import sys

    from scripts.build_bg_executor_app import (
        _render_objc_cocoa_host,
        build_bg_executor_app,
    )

    objc_src = _render_objc_cocoa_host(
        python_path="/usr/bin/python3",
        script_path="/tmp/bg_vm_executor.py",
        repo_root="/tmp/repo",
        default_host="127.0.0.1",
        default_port=8765,
        log_path=str(tmp_path / "bg.log"),
    )
    for token in (
        "AF_UNIX",
        "BG_NATIVE_POINTER_SOCK",
        "/tmp/bg-executor-native-%d.sock",
        "0600",
        "unlink(",
        "CGEventCreateMouseEvent",
        "CGEventPost",
        "CFRelease",
        "AXIsProcessTrusted",
        "CGPreflightScreenCaptureAccess",
        "stopNativeBridgeServer",
    ):
        assert token in objc_src, f"Missing expected ObjC bridge symbol: {token}"

    clang = shutil.which("clang")
    if clang and sys.platform == "darwin":
        src_file = tmp_path / "bg_executor_host.m"
        out_bin = tmp_path / "BGExecutor"
        src_file.write_text(objc_src, encoding="utf-8")
        proc = subprocess.run(
            [
                clang,
                "-O2",
                "-fobjc-arc",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-framework",
                "Cocoa",
                "-framework",
                "ApplicationServices",
                "-framework",
                "CoreGraphics",
                str(src_file),
                "-o",
                str(out_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"clang failed:\n{proc.stderr}"
        assert proc.stderr.strip() == "", f"Unexpected clang warnings:\n{proc.stderr}"

        app_out = tmp_path / "BGExecutorNative.app"
        built = build_bg_executor_app(app_out, codesign=True)
        assert built["ok"] is True
        assert built["cocoa_host"] is True
        assert built["is_macho"] is True
        if shutil.which("codesign"):
            assert built["signed"] is True
            verify = subprocess.run(
                ["codesign", "--verify", "--deep", "--strict", str(app_out)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert verify.returncode == 0, verify.stderr


def test_lobby_safety_guardrails_main_menu_collection_and_danger_zone():
    from skydive.duplex import (
        BATTLEGROUNDS_MENU_COORDS,
        DANGER_ZONE_MIN_Y,
        SAFE_BACK_COORDS,
        VISUAL_UI_SYSTEM_PROMPT,
        apply_lobby_safety_guardrail,
        build_duplex_telemetry,
        build_visual_ui_prompt,
        is_danger_zone,
        parse_ui_action,
        ui_action_to_overlay,
    )

    # Prompt includes <screen> schema and 1-shot example
    assert "<screen>" in VISUAL_UI_SYSTEM_PROMPT
    assert "MAIN_MENU" in VISUAL_UI_SYSTEM_PROMPT
    assert "COLLECTION_OR_OTHER" in VISUAL_UI_SYSTEM_PROMPT
    assert "Example:" in VISUAL_UI_SYSTEM_PROMPT
    ui_msgs = build_visual_ui_prompt("data:image/jpeg;base64,AAAA", phase="lobby")
    assert "MAIN_MENU" in ui_msgs[-1]["content"][-1]["text"]

    # 1. MAIN_MENU misclick (0.49, 0.34) -> deterministic Battlegrounds (0.50, 0.375)
    raw_main = parse_ui_action(
        "<think>Main menu open, clicking Battlegrounds.</think>\n"
        "<screen>MAIN_MENU</screen>\n"
        "<ui_action>CLICK 0.49 0.34</ui_action>"
    )
    assert raw_main.valid is True
    assert raw_main.screen == "MAIN_MENU"
    guarded_main = apply_lobby_safety_guardrail(raw_main, phase="lobby")
    assert guarded_main.valid is True
    assert guarded_main.kind == "click"
    assert (guarded_main.x1, guarded_main.y1) == BATTLEGROUNDS_MENU_COORDS
    assert guarded_main.x1 == pytest.approx(0.50)
    assert guarded_main.y1 == pytest.approx(0.375)
    assert guarded_main.label == "NAV MAIN_MENU -> Battlegrounds (酒馆战棋)"
    assert guarded_main.guardrail_applied is True
    assert guarded_main.screen == "MAIN_MENU"

    overlay_main = ui_action_to_overlay(guarded_main)
    assert overlay_main is not None
    assert overlay_main["guardrail_applied"] is True
    assert overlay_main["screen"] == "MAIN_MENU"
    assert overlay_main["label"] == "NAV MAIN_MENU -> Battlegrounds (酒馆战棋)"
    tel_main = build_duplex_telemetry(
        overlay=overlay_main, last_think=guarded_main.think_text
    )
    assert tel_main["overlay"]["guardrail_applied"] is True
    assert tel_main["overlay"]["screen"] == "MAIN_MENU"
    assert tel_main["last_think"] == guarded_main.think_text

    # Inactive outside lobby / game_over
    untouched = apply_lobby_safety_guardrail(raw_main, phase="recruiting")
    assert untouched.x1 == pytest.approx(0.49)
    assert untouched.y1 == pytest.approx(0.34)
    assert untouched.guardrail_applied is False

    # 2. COLLECTION_OR_OTHER -> deterministic safe escape Back (0.91, 0.92)
    raw_coll = parse_ui_action(
        "<think>Accidentally opened Tavern Brawl deck editor.</think>\n"
        "<screen>COLLECTION_OR_OTHER</screen>\n"
        "<ui_action>CLICK 0.32 0.85</ui_action>"
    )
    assert raw_coll.screen == "COLLECTION_OR_OTHER"
    guarded_coll = apply_lobby_safety_guardrail(raw_coll, phase="game_over")
    assert guarded_coll.valid is True
    assert guarded_coll.kind == "click"
    assert (guarded_coll.x1, guarded_coll.y1) == SAFE_BACK_COORDS
    assert guarded_coll.x1 == pytest.approx(0.91)
    assert guarded_coll.y1 == pytest.approx(0.92)
    assert guarded_coll.label == "SAFE ESCAPE -> Back from Collection/Other"
    assert guarded_coll.guardrail_applied is True

    # 3. Danger-zone bottom strip (y >= 0.78) hard block -> WAIT
    assert is_danger_zone(0.50, DANGER_ZONE_MIN_Y) is True
    assert is_danger_zone(0.15, 0.88) is True
    assert is_danger_zone(0.50, 0.779) is False

    for screen_tag in ("<screen>IN_MATCH</screen>\n", ""):
        danger_click = parse_ui_action(
            f"<think>Clicking bottom icon.</think>\n{screen_tag}"
            "<ui_action>CLICK 0.22 0.85</ui_action>"
        )
        blocked = apply_lobby_safety_guardrail(danger_click, phase="lobby")
        assert blocked.valid is True
        assert blocked.kind == "wait"
        assert blocked.x1 is None and blocked.y1 is None
        assert blocked.guardrail_applied is True
        assert "Blocked danger-zone" in blocked.think_text
        assert "WAIT" in blocked.think_text

    # POPUP danger-zone clicks in lobby redirect to safe top dismiss area (0.50, 0.12)
    popup_danger = parse_ui_action(
        "<think>Clicking bottom icon on popup.</think>\n"
        "<screen>POPUP</screen>\n"
        "<ui_action>CLICK 0.22 0.85</ui_action>"
    )
    popup_redirected = apply_lobby_safety_guardrail(popup_danger, phase="lobby")
    assert popup_redirected.valid is True
    assert popup_redirected.kind == "click"
    assert popup_redirected.x1 == pytest.approx(0.50)
    assert popup_redirected.y1 == pytest.approx(0.12)
    assert popup_redirected.guardrail_applied is True

    # Bottom-bar Play button IS allowed on BG_LOBBY
    bg_lobby_play = parse_ui_action(
        "<think>Ready in Battlegrounds lobby; click Play.</think>\n"
        "<screen>BG_LOBBY</screen>\n"
        "<ui_action>CLICK 0.65 0.82</ui_action>"
    )
    allowed = apply_lobby_safety_guardrail(bg_lobby_play, phase="lobby")
    assert allowed.kind == "click"
    assert allowed.x1 == pytest.approx(0.65)
    assert allowed.y1 == pytest.approx(0.82)
    assert allowed.guardrail_applied is False


def test_guaranteed_cot_think_text_fallback_and_duplex_last_think(tmp_path: Path):
    from skydive.agent import DryRunMatchSimulator
    from skydive.duplex import (
        DuplexStreamController,
        build_duplex_telemetry,
        parse_ui_action,
    )
    from skydive.state_prompt import SYSTEM_PROMPT

    # SYSTEM_PROMPT includes 1-shot example
    assert "Example:" in SYSTEM_PROMPT
    assert "<think>" in SYSTEM_PROMPT and "<action>" in SYSTEM_PROMPT

    sim = DryRunMatchSimulator(seed=7, max_turns=2)
    actions = generate_legal_actions(sim.state)
    first_action = actions[0]

    # 1. parse_decision() fallback: prose before <action> (no <think> tags)
    long_prose = "A" * 450
    pre_tag_dec = parse_decision(f"{long_prose}\n<action>0</action>", actions)
    assert pre_tag_dec.valid is True
    assert pre_tag_dec.action_id == 0
    assert len(pre_tag_dec.think_text) == 400
    assert pre_tag_dec.think_text == "A" * 400

    # 2. parse_decision() fallback: bare <action> tag only -> synthesized non-empty note
    bare_dec = parse_decision("<action>0</action>", actions)
    assert bare_dec.valid is True
    assert bare_dec.think_text != ""
    assert first_action.label in bare_dec.think_text

    # Empty <think></think> also falls back to synthesized non-empty note
    empty_think_dec = parse_decision("<think>   </think>\n<action>0</action>", actions)
    assert empty_think_dec.valid is True
    assert empty_think_dec.think_text != ""
    assert first_action.label in empty_think_dec.think_text

    # Even completely empty response yields non-empty think_text
    empty_dec = parse_decision("", actions)
    assert empty_dec.valid is False
    assert empty_dec.think_text != ""

    # 3. parse_ui_action() fallback: prose before <screen>/<ui_action> (no <think> tags)
    ui_pre = parse_ui_action(
        "I see the Play button in the Battlegrounds lobby.\n"
        "<screen>BG_LOBBY</screen>\n"
        "<ui_action>CLICK 0.65 0.72</ui_action>"
    )
    assert ui_pre.valid is True
    assert ui_pre.screen == "BG_LOBBY"
    assert ui_pre.think_text == "I see the Play button in the Battlegrounds lobby."

    # Truncated to 400 chars when pre-tag prose is very long
    ui_long = parse_ui_action(f"{'B' * 500}\n<ui_action>WAIT</ui_action>")
    assert ui_long.valid is True
    assert len(ui_long.think_text) == 400

    # 4. parse_ui_action() fallback: bare tags only -> synthesized non-empty note
    ui_bare = parse_ui_action(
        "<screen>BG_LOBBY</screen>\n<ui_action>CLICK 0.65 0.72</ui_action>"
    )
    assert ui_bare.valid is True
    assert ui_bare.think_text != ""
    assert "BG_LOBBY" in ui_bare.think_text
    assert "UI CLICK (0.65, 0.72)" in ui_bare.think_text

    ui_empty = parse_ui_action("")
    assert ui_empty.valid is False
    assert ui_empty.think_text != ""

    # 5. build_duplex_telemetry carries last_think
    tel = build_duplex_telemetry(
        visual_mode="visual",
        last_think="Navigating MAIN_MENU -> Battlegrounds.",
    )
    assert tel["last_think"] == "Navigating MAIN_MENU -> Battlegrounds."

    # 6. End-to-end: DuplexStreamController + BattlegroundsAgent populate last_think
    #    on BOTH lobby visual UI steps (including guardrails) and in-match turns
    class _BareOutputHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_content = body["messages"][-1]["content"]
            user_text = (
                "\n".join(b["text"] for b in user_content if b.get("type") == "text")
                if isinstance(user_content, list)
                else str(user_content)
            )
            if "Current UI phase:" in user_text:
                # Omit <think> and misclick above Battlegrounds on MAIN_MENU
                content = (
                    "<screen>MAIN_MENU</screen>\n"
                    "<ui_action>CLICK 0.49 0.34</ui_action>"
                )
            else:
                # Omit <think> on in-match action
                chosen_id = 0
                for line in user_text.splitlines():
                    if line.startswith("[") and "] END_TURN" in line:
                        chosen_id = int(line.split("]")[0][1:])
                        break
                content = f"<action>{chosen_id}</action>"

            payload = {
                "id": f"chatcmpl-bare-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "default"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                        "logprobs": {"content": []},
                    }
                ],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 8,
                    "total_tokens": 48,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _BareOutputHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    status_payloads: list[dict[str, Any]] = []
    turn_payloads: list[dict[str, Any]] = []

    def _capture_transport(request: httpx.Request) -> httpx.Response:
        table = request.url.path.rsplit("/", 1)[-1]
        data = json.loads(request.content.decode("utf-8"))
        if table == "bg_agent_status":
            status_payloads.append(data)
        elif table == "bg_turns" and request.method == "POST":
            turn_payloads.append(data)
        return httpx.Response(201)

    log_file = tmp_path / "Power.log"
    log_file.write_text("", encoding="utf-8")

    class _GuardedLiveExecutor(DryRunExecutor):
        def __init__(self, path: Path):
            super().__init__()
            self.path = path
            self.click_pixels: list[tuple[float, float]] = []
            self._in_match = False

        async def click(self, x: float, y: float) -> Any:
            res = await super().click(x, y)
            if not self._in_match:
                self.click_pixels.append((x, y))
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write("\n" + REALISTIC_POWER_LOG)
            return res

        async def execute_action(self, action: Any, state: Any) -> Any:
            self._in_match = True
            try:
                res = await super().execute_action(action, state)
            finally:
                self._in_match = False
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write("\n" + REALISTIC_POWER_LOG_PHASE2)
            return res

    async def _run_guarded_flow() -> None:
        mock_http = httpx.AsyncClient(
            transport=httpx.MockTransport(_capture_transport)
        )
        tel_client = SupabaseTelemetryClient(
            tmp_path / "guarded_cot.sqlite3",
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
        )
        tailer = PowerLogTailer(log_file, poll_interval_s=0.01, from_end=True)
        executor = _GuardedLiveExecutor(log_file)
        ctrl = DuplexStreamController(executor, tailer=tailer, capture_hz=20.0)
        agent = BattlegroundsAgent(
            executor=executor,
            tailer=tailer,
            telemetry=tel_client,
            duplex_enabled=True,
            duplex_controller=ctrl,
            visual_ui_grounding=True,
            action_settle_s=0.02,
        )
        try:
            await agent.run(
                {"mode": "vm"},
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="test-key",
            )
            # Guardrail redirected MAIN_MENU click to normalized (0.50, 0.375)
            assert len(executor.click_pixels) == 1
            px, py = executor.click_pixels[0]
            geom = executor.geometry
            assert (px - geom.offset_x) / geom.width == pytest.approx(0.50, abs=0.01)
            assert (py - geom.offset_y) / geom.height == pytest.approx(0.375, abs=0.01)
        finally:
            await tel_client.aclose()
            await mock_http.aclose()

    try:
        asyncio.run(_run_guarded_flow())
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)

    # Every bg_agent_status heartbeat carries non-empty last_think
    visual_heartbeats = [
        s["current_board"]["duplex"]
        for s in status_payloads
        if isinstance(s.get("current_board"), dict)
        and isinstance(s["current_board"].get("duplex"), dict)
        and s["current_board"]["duplex"].get("visual_mode") == "visual"
    ]
    hybrid_heartbeats = [
        s["current_board"]["duplex"]
        for s in status_payloads
        if isinstance(s.get("current_board"), dict)
        and isinstance(s["current_board"].get("duplex"), dict)
        and s["current_board"]["duplex"].get("visual_mode") == "hybrid"
    ]
    assert len(visual_heartbeats) >= 1
    assert len(hybrid_heartbeats) >= 1
    for hb in visual_heartbeats:
        assert isinstance(hb["last_think"], str) and len(hb["last_think"]) > 0
        assert "MAIN_MENU" in hb["last_think"]
        assert hb["overlay"]["guardrail_applied"] is True
        assert hb["overlay"]["screen"] == "MAIN_MENU"
        assert hb["overlay"]["label"] == "NAV MAIN_MENU -> Battlegrounds (酒馆战棋)"
    for hb in hybrid_heartbeats:
        assert isinstance(hb["last_think"], str) and len(hb["last_think"]) > 0

    # bg_turns think_text is never empty even when model omitted <think>
    assert len(turn_payloads) >= 1
    for turn in turn_payloads:
        assert isinstance(turn["think_text"], str) and len(turn["think_text"]) > 0


def test_utm_guest_setup_script_syntax_and_log_config(tmp_path: Path):
    import os
    import subprocess

    from skydive.power_log import check_log_config

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    script_path = scripts_dir / "bg_utm_guest_setup.sh"
    assert script_path.is_file()
    assert os.access(script_path, os.X_OK), "bg_utm_guest_setup.sh must be executable"

    # 1. bash -n syntax check
    syntax = subprocess.run(
        ["bash", "-n", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr

    # 2. Dry-run --remove-proxy --start-executor prints uninstall & host command
    dry = subprocess.run(
        [
            "bash",
            str(script_path),
            "--dry-run",
            "--remove-proxy",
            "--start-executor",
            "--token",
            "tok-test-999",
            "--shared-logs-dir",
            "/Volumes/UTMShare/Logs",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    for expected in (
        "io.sagernet.sing-box.plist",
        "/usr/local/bin/sing-box",
        "/usr/local/etc/sing-box",
        "networksetup -setdnsservers Ethernet Empty",
        "networksetup -setv6automatic Ethernet",
        "--mode vm",
        "--vm-token tok-test-999",
        "--power-log /Volumes/UTMShare/Logs",
        "--duplex",
        "--multimodal-train",
        "bg_vm_executor.py",
        "--host 0.0.0.0",
        "--port 8765",
    ):
        assert expected in dry.stdout, f"Missing {expected!r} in script output"

    # 3. Writing log.config into an isolated temp path produces valid Power+Zone config
    log_cfg = tmp_path / "Blizzard" / "Hearthstone" / "log.config"
    write_res = subprocess.run(
        [
            "bash",
            str(script_path),
            "--log-config",
            str(log_cfg),
            "--token",
            "tok-test-999",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert write_res.returncode == 0, write_res.stderr
    assert log_cfg.is_file()
    content = log_cfg.read_text(encoding="utf-8")
    assert "[Power]" in content
    assert "[Zone]" in content
    assert "Verbose=true" in content
    assert "FilePrinting=true" in content
    diag = check_log_config(log_cfg)
    assert diag["ready"] is True
    assert diag["power_section"] is True
    assert diag["file_printing"] is True


def test_live_resilience_to_transient_upstream_422_and_500(tmp_path: Path):
    from openai import AsyncOpenAI

    from skydive.duplex import DuplexStreamController

    # Resilient step_visual_ui_grounding + _run_live survive transient 422/500
    call_counts = {"visual": 0, "match": 0}

    class _FlakyLiveHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_content = body["messages"][-1]["content"]
            user_text = (
                "\n".join(b["text"] for b in user_content if b.get("type") == "text")
                if isinstance(user_content, list)
                else str(user_content)
            )
            if "Current UI phase:" in user_text:
                call_counts["visual"] += 1
                if call_counts["visual"] == 1:
                    raw = json.dumps({"detail": "transient 422"}).encode("utf-8")
                    self.send_response(HTTPStatus.UNPROCESSABLE_ENTITY)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                content = (
                    "<think>Bob intro screen detected; click Let's Go.</think>\n"
                    "<screen>BG_INTRO</screen>\n"
                    "<ui_action>CLICK 0.70 0.90</ui_action>"
                )
            else:
                call_counts["match"] += 1
                if call_counts["match"] == 1:
                    raw = json.dumps({"detail": "transient 500"}).encode("utf-8")
                    self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                chosen_id = 0
                for line in user_text.splitlines():
                    if line.startswith("[") and "] END_TURN" in line:
                        chosen_id = int(line.split("]")[0][1:])
                        break
                content = f"<think>End turn.</think>\n<action>{chosen_id}</action>"

            payload = {
                "id": f"chatcmpl-flaky-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "default"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                        "logprobs": {"content": []},
                    }
                ],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 10,
                    "total_tokens": 50,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    flaky_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyLiveHandler)
    flaky_port = flaky_srv.server_address[1]
    flaky_thread = threading.Thread(target=flaky_srv.serve_forever, daemon=True)
    flaky_thread.start()

    log_file = tmp_path / "Power.log"
    log_file.write_text("", encoding="utf-8")

    class _FlakyExecutor(DryRunExecutor):
        def __init__(self, path: Path):
            super().__init__()
            self.path = path
            self.ui_clicks = 0
            self._in_match = False

        async def click(self, x: float, y: float) -> Any:
            res = await super().click(x, y)
            if not self._in_match:
                self.ui_clicks += 1
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write("\n" + REALISTIC_POWER_LOG)
            return res

        async def execute_action(self, action: Any, state: Any) -> Any:
            self._in_match = True
            try:
                res = await super().execute_action(action, state)
            finally:
                self._in_match = False
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write("\n" + REALISTIC_POWER_LOG_PHASE2)
            return res

    async def _run_resilient() -> None:
        tailer = PowerLogTailer(log_file, poll_interval_s=0.01, from_end=True)
        ex = _FlakyExecutor(log_file)
        ctrl = DuplexStreamController(ex, tailer=tailer, capture_hz=20.0)
        # Direct step_visual_ui_grounding returns ok=False instead of raising on 422
        direct_client = AsyncOpenAI(
            base_url=f"http://127.0.0.1:{flaky_port}/v1",
            api_key="test-key",
            max_retries=0,
        )
        try:
            err_res = await ctrl.step_visual_ui_grounding(
                direct_client, "default", phase="lobby"
            )
            assert err_res["ok"] is False
            assert "422" in str(err_res["error"])
            assert "Visual UI error" in ctrl.last_think
        finally:
            await direct_client.close()

        # Reset visual call count so _run_live itself hits both 422 and 500 and recovers
        call_counts["visual"] = 0
        call_counts["match"] = 0
        agent = BattlegroundsAgent(
            executor=ex,
            tailer=tailer,
            duplex_enabled=True,
            duplex_controller=ctrl,
            visual_ui_grounding=True,
            action_settle_s=0.02,
        )
        await agent.run(
            {"mode": "vm"},
            base_url=f"http://127.0.0.1:{flaky_port}/v1",
            api_key="test-key",
        )
        assert ex.ui_clicks == 1
        assert call_counts["visual"] >= 2
        assert call_counts["match"] >= 2

    try:
        asyncio.run(_run_resilient())
    finally:
        flaky_srv.shutdown()
        flaky_srv.server_close()
        flaky_thread.join(timeout=5)


def test_bg_intro_tutorial_guardrails_scoped_danger_zone_and_stuck_loop(
    tmp_path: Path,
):
    from openai import AsyncOpenAI

    from skydive.duplex import (
        BG_INTRO_GO_COORDS,
        BG_LOBBY_PLAY_COORDS,
        TUTORIAL_OK_COORDS,
        VISUAL_UI_SYSTEM_PROMPT,
        DuplexStreamController,
        FrameDiffGate,
        apply_lobby_safety_guardrail,
        is_danger_zone,
        parse_ui_action,
    )

    # 1. Prompt distinguishes BG_INTRO / TUTORIAL_POPUP without (0.50, 0.375) bias
    assert "BG_INTRO" in VISUAL_UI_SYSTEM_PROMPT
    assert "TUTORIAL_POPUP" in VISUAL_UI_SYSTEM_PROMPT
    assert "0.50 0.375" not in VISUAL_UI_SYSTEM_PROMPT

    # 2. BG_INTRO -> deterministic 出发！ (0.70, 0.90)
    raw_intro = parse_ui_action(
        "<think>Bartender Bob splash screen with Let's Go button.</think>\n"
        "<screen>BG_INTRO</screen>\n"
        "<ui_action>CLICK 0.50 0.375</ui_action>"
    )
    assert raw_intro.screen == "BG_INTRO"
    g_intro = apply_lobby_safety_guardrail(raw_intro, phase="lobby")
    assert g_intro.valid is True
    assert g_intro.kind == "click"
    assert (g_intro.x1, g_intro.y1) == BG_INTRO_GO_COORDS
    assert g_intro.label == "NAV BG_INTRO -> Let's Go (出发！)"
    assert g_intro.guardrail_applied is True

    # 3. TUTORIAL_POPUP -> deterministic 好！ (0.50, 0.72) in lobby AND recruiting
    raw_tut = parse_ui_action(
        "<think>Tutorial dialog with 好！ button blocking board.</think>\n"
        "<screen>TUTORIAL_POPUP</screen>\n"
        "<ui_action>CLICK 0.42 0.61</ui_action>"
    )
    assert raw_tut.screen == "TUTORIAL_POPUP"
    for active_phase in ("lobby", "hero_select", "recruiting"):
        g_tut = apply_lobby_safety_guardrail(raw_tut, phase=active_phase)
        assert g_tut.kind == "click"
        assert (g_tut.x1, g_tut.y1) == TUTORIAL_OK_COORDS
        assert g_tut.label == "DISMISS TUTORIAL_POPUP -> OK (好！)"
        assert g_tut.guardrail_applied is True

    # 4. Scoped is_danger_zone(x, y, screen=...)
    assert is_danger_zone(0.70, 0.90, screen="BG_INTRO") is False
    assert is_danger_zone(0.805, 0.795, screen="BG_LOBBY") is False
    assert is_danger_zone(0.50, 0.77, screen="HERO_SELECT") is False
    assert is_danger_zone(0.20, 0.85, screen="MAIN_MENU") is True
    assert is_danger_zone(0.30, 0.85, screen="COLLECTION_OR_OTHER") is True
    assert is_danger_zone(0.20, 0.85, screen="POPUP") is True
    assert is_danger_zone(0.20, 0.85, screen=None) is True

    assert BG_LOBBY_PLAY_COORDS == (0.755, 0.795)
    bg_play = parse_ui_action(
        "<think>In Battlegrounds lobby; click Play.</think>\n"
        "<screen>BG_LOBBY</screen>\n"
        "<ui_action>CLICK 0.755 0.795</ui_action>"
    )
    g_play = apply_lobby_safety_guardrail(bg_play, phase="lobby")
    assert g_play.kind == "click"
    assert (g_play.x1, g_play.y1) == BG_LOBBY_PLAY_COORDS
    assert g_play.guardrail_applied is False

    # 5. Stuck-loop safeguard breaks >=3 repeated low-diff clicks on same coord
    class _StuckLobbyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            content = (
                "<think>Clicking center button again.</think>\n"
                "<screen>BG_LOBBY</screen>\n"
                "<ui_action>CLICK 0.50 0.375</ui_action>"
            )
            payload = {
                "id": f"chatcmpl-stuck-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "default"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                        "logprobs": {"content": []},
                    }
                ],
                "usage": {
                    "prompt_tokens": 30,
                    "completion_tokens": 10,
                    "total_tokens": 40,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    stuck_srv = ThreadingHTTPServer(("127.0.0.1", 0), _StuckLobbyHandler)
    stuck_port = stuck_srv.server_address[1]
    stuck_thread = threading.Thread(target=stuck_srv.serve_forever, daemon=True)
    stuck_thread.start()

    static_jpeg = _solid_jpeg((45, 55, 65))

    async def _run_stuck_sequence() -> list[dict[str, Any]]:
        ex = DryRunExecutor(frame_provider=lambda _w, _h, _q, _s: static_jpeg)
        ctrl = DuplexStreamController(
            ex,
            diff_gate=FrameDiffGate(
                threshold=0.025, scene_cut_threshold=0.12, max_idle_interval_s=0.0
            ),
            stuck_click_threshold=3,
        )
        client = AsyncOpenAI(
            base_url=f"http://127.0.0.1:{stuck_port}/v1",
            api_key="test-key",
            max_retries=0,
        )
        results: list[dict[str, Any]] = []
        try:
            for _ in range(3):
                # Force-capture static frame (diff=1.0 on #1, diff=0.0 on #2 and #3)
                await ctrl.perceive_once()
                res = await ctrl.step_visual_ui_grounding(
                    client, "default", phase="lobby"
                )
                results.append(res)
        finally:
            await client.close()
        return results

    try:
        seq = asyncio.run(_run_stuck_sequence())
    finally:
        stuck_srv.shutdown()
        stuck_srv.server_close()
        stuck_thread.join(timeout=5)

    assert seq[0]["stuck_recovery"] is False
    assert (seq[0]["parsed"].x1, seq[0]["parsed"].y1) == (0.5, 0.375)
    assert seq[1]["stuck_recovery"] is False
    assert seq[2]["stuck_recovery"] is True
    assert (seq[2]["parsed"].x1, seq[2]["parsed"].y1) == BG_LOBBY_PLAY_COORDS
    assert "StuckGuard" in seq[2]["think_text"]

    # 6. Stalled recruiting turn triggers in-match TUTORIAL_POPUP dismissal (好！)
    log_file = tmp_path / "Power.log"
    log_file.write_text(REALISTIC_POWER_LOG, encoding="utf-8")

    class _TutorialModalHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_content = body["messages"][-1]["content"]
            user_text = (
                "\n".join(b["text"] for b in user_content if b.get("type") == "text")
                if isinstance(user_content, list)
                else str(user_content)
            )
            if "Current UI phase:" in user_text:
                content = (
                    "<think>Bob tutorial modal with 好！ is blocking board.</think>\n"
                    "<screen>TUTORIAL_POPUP</screen>\n"
                    "<ui_action>CLICK 0.50 0.72</ui_action>"
                )
            else:
                content = "<think>Try action 0.</think>\n<action>0</action>"
            payload = {
                "id": f"chatcmpl-tut-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "default"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                        "logprobs": {"content": []},
                    }
                ],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 10,
                    "total_tokens": 50,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    tut_srv = ThreadingHTTPServer(("127.0.0.1", 0), _TutorialModalHandler)
    tut_port = tut_srv.server_address[1]
    tut_thread = threading.Thread(target=tut_srv.serve_forever, daemon=True)
    tut_thread.start()

    class _ModalBlockedExecutor(DryRunExecutor):
        def __init__(self, path: Path):
            super().__init__()
            self.path = path
            self.modal_dismissed = False
            self.dismiss_coords: list[tuple[float, float]] = []
            self._in_match_exec = False

        async def click(self, x: float, y: float) -> Any:
            res = await super().click(x, y)
            if not self._in_match_exec:
                self.modal_dismissed = True
                self.dismiss_coords.append((x, y))
                # Dismissing modal unblocks the match and finishes it
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write("\n" + REALISTIC_POWER_LOG_PHASE2)
            return res

        async def execute_action(self, action: Any, state: Any) -> Any:
            self._in_match_exec = True
            try:
                return await super().execute_action(action, state)
            finally:
                self._in_match_exec = False

    async def _run_modal_recovery() -> None:
        # PowerLogTailer resumes the active in-progress match automatically!
        tailer = PowerLogTailer(log_file, poll_interval_s=0.01, from_end=True)
        ex = _ModalBlockedExecutor(log_file)
        ctrl = DuplexStreamController(ex, tailer=tailer, capture_hz=20.0)
        agent = BattlegroundsAgent(
            executor=ex,
            tailer=tailer,
            duplex_enabled=True,
            duplex_controller=ctrl,
            visual_ui_grounding=True,
            action_settle_s=0.02,
        )
        await agent.run(
            {"mode": "vm"},
            base_url=f"http://127.0.0.1:{tut_port}/v1",
            api_key="test-key",
        )
        assert ex.modal_dismissed is True
        px, py = ex.dismiss_coords[0]
        geom = ex.geometry
        assert (px - geom.offset_x) / geom.width == pytest.approx(0.50, abs=0.01)
        assert (py - geom.offset_y) / geom.height == pytest.approx(0.72, abs=0.01)

    try:
        asyncio.run(_run_modal_recovery())
    finally:
        tut_srv.shutdown()
        tut_srv.server_close()
        tut_thread.join(timeout=5)


def test_power_log_tailer_active_game_resume_vs_completed_skip(tmp_path: Path):
    # 1. Old completed game (STATE=COMPLETE) followed by active in-progress game:
    #    from_end=True (resume_active_game=True) must skip old game & resume active!
    old_finished_game = "\n".join(
        [
            _gs("CREATE_GAME"),
            _gs("    GameEntity EntityID=1"),
            _gs("        tag=CARDTYPE value=GAME"),
            _gs("    Player EntityID=2 PlayerID=1 GameAccountId=[hi=1 lo=1]"),
            _gs("    Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=0]"),
            _gs("PlayerID=1, PlayerName=OldTutorialPlayer", "GameState.DebugPrintGame"),
            _gs("FULL_ENTITY - Creating ID=64 CardID=TUTR_HERO_Jaina"),
            _gs("    tag=CONTROLLER value=1"),
            _gs("    tag=CARDTYPE value=HERO"),
            _gs("    tag=ZONE value=PLAY"),
            _gs("TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE"),
        ]
    ) + "\n"

    active_log = tmp_path / "active_Power.log"
    active_log.write_text(old_finished_game + REALISTIC_POWER_LOG, encoding="utf-8")

    resumed_tailer = PowerLogTailer(active_log, from_end=True)
    assert resumed_tailer.resume_active_game is True
    events = resumed_tailer.poll_once()
    assert any(ev.kind == "game_started" for ev in events)
    assert resumed_tailer.state.phase == "recruiting"
    assert resumed_tailer.state.hero is not None
    assert resumed_tailer.state.hero.name == "The Lich King"
    assert len(resumed_tailer.state.shop) == 2

    # 2. Old completed game with STATE=COMPLETE only -> seeks to EOF, no replay
    completed_state_log = tmp_path / "completed_state_Power.log"
    completed_state_log.write_text(old_finished_game, encoding="utf-8")
    tailer_done_state = PowerLogTailer(completed_state_log, from_end=True)
    assert tailer_done_state.poll_once() == []
    assert tailer_done_state.state.phase == "lobby"

    # 3. Old completed game ending with PLAYSTATE=LOST -> seeks to EOF, no replay
    completed_playstate_log = tmp_path / "completed_playstate_Power.log"
    completed_playstate_log.write_text(
        REALISTIC_POWER_LOG + REALISTIC_POWER_LOG_PHASE2, encoding="utf-8"
    )
    tailer_done_ps = PowerLogTailer(completed_playstate_log, from_end=True)
    assert tailer_done_ps.poll_once() == []
    assert tailer_done_ps.state.phase == "lobby"

    # 4. resume_active_game=False skips even an active game and starts at EOF
    tailer_no_resume = PowerLogTailer(
        active_log, from_end=True, resume_active_game=False
    )
    assert tailer_no_resume.poll_once() == []
    assert tailer_no_resume.state.phase == "lobby"


def test_grounded_sampling_archon_headers_and_visual_ui_params():
    from openai import AsyncOpenAI

    from skydive.duplex import (
        BG_LOBBY_PLAY_COORDS,
        DuplexStreamController,
        apply_lobby_safety_guardrail,
        parse_ui_action,
    )

    # step_visual_ui_grounding sends grounded sampling (t=0.15, top_p=0.9) on
    # archon's base weights, opted out of RL recording, with no penalties
    def _responder(_body: dict[str, Any]) -> str:
        return (
            "<think>Battlegrounds lobby with 开始 button visible.</think>\n"
            "<ui_action>CLICK 0.782 0.743</ui_action>"
        )

    async def _run_visual_step(url: str, **kwargs: Any) -> dict[str, Any]:
        ctrl = DuplexStreamController(DryRunExecutor())
        client = AsyncOpenAI(base_url=f"{url}/v1", api_key="test-key", max_retries=0)
        try:
            return await ctrl.step_visual_ui_grounding(
                client, "default", phase="lobby", **kwargs
            )
        finally:
            await client.close()

    with _FakeArchon(responder=_responder) as fake:
        res = asyncio.run(_run_visual_step(fake.url))
        # An explicit repetition_penalty != 1.0 is forwarded and archon rejects it
        rejected = asyncio.run(_run_visual_step(fake.url, repetition_penalty=1.05))
        policy_res = asyncio.run(_run_visual_step(fake.url, use_base_model=False))
        seen = list(fake.chat)
        assert len(fake.rejected) == 1
        assert fake.rejected[0]["body"]["repetition_penalty"] == pytest.approx(1.05)
        assert fake.open == set()

    assert rejected["ok"] is False
    assert "400" in str(rejected["error"])
    assert policy_res["ok"] is True
    assert len(seen) == 2
    body = seen[0]["body"]
    assert body["temperature"] == pytest.approx(0.15)
    assert body["top_p"] == pytest.approx(0.9)
    assert "repetition_penalty" not in body
    assert seen[0]["headers"]["x-archon-adapter"] == "base"
    assert seen[0]["headers"]["x-archon-record"] == "0"
    assert seen[0]["outcome"] == "skipped_base"
    assert "x-archon-adapter" not in seen[1]["headers"]
    assert seen[1]["headers"]["x-archon-record"] == "0"
    assert seen[1]["outcome"] == "skipped_opt_out"
    # Inferred BG_LOBBY preserves safe visually-grounded VLM coords directly
    assert res["ok"] is True
    assert res["screen"] == "BG_LOBBY"
    assert (res["parsed"].x1, res["parsed"].y1) == (0.782, 0.743)

    # Mis-tagged BG_INTRO mentioning 开始 re-tags BG_LOBBY and keeps safe VLM coords;
    # out-of-region clicks fall back to aspect-projected BG_LOBBY_PLAY_COORDS
    mistagged = parse_ui_action(
        '<think>Shows a "开始" button.</think>\n'
        "<screen>BG_INTRO</screen>\n"
        "<ui_action>CLICK 0.78 0.72</ui_action>"
    )
    fixed = apply_lobby_safety_guardrail(mistagged, phase="lobby")
    assert fixed.screen == "BG_LOBBY"
    assert (fixed.x1, fixed.y1) == (0.78, 0.72)

    mistagged_bad_pos = parse_ui_action(
        '<think>Shows a "开始" button.</think>\n'
        "<screen>BG_INTRO</screen>\n"
        "<ui_action>CLICK 0.20 0.20</ui_action>"
    )
    fixed_fallback = apply_lobby_safety_guardrail(mistagged_bad_pos, phase="lobby")
    assert fixed_fallback.screen == "BG_LOBBY"
    assert (fixed_fallback.x1, fixed_fallback.y1) == BG_LOBBY_PLAY_COORDS


def test_auto_focus_hearthstone_and_hero_select_game_over_transitions(
    monkeypatch: pytest.MonkeyPatch,
):
    from skydive.duplex import (
        GAME_OVER_CONTINUE_COORDS,
        apply_lobby_safety_guardrail,
        parse_ui_action,
    )
    from skydive.executor import (
        VMRemoteExecutor,
        activate_hearthstone_app,
        is_local_vm_url,
    )
    from skydive.power_log import DiscoverOption

    # 1. Local vs remote VM URL detection
    assert is_local_vm_url("http://127.0.0.1:8765") is True
    assert is_local_vm_url("http://localhost:8765") is True
    assert is_local_vm_url("http://192.168.64.5:8765") is False
    assert VMRemoteExecutor is VMHttpExecutor

    # 2. activate_hearthstone_app runs non-blocking `open -a` when unfocused, skips
    #    subprocess when Hearthstone is already frontmost
    spawned_cmds: list[tuple[str, ...]] = []
    frontmost_state = {"name": "Orca"}

    class _FakeProc:
        returncode = 0

        async def wait(self) -> int:
            return 0

    async def _fake_exec(*args: str, **_kwargs: Any) -> _FakeProc:
        spawned_cmds.append(tuple(args))
        return _FakeProc()

    monkeypatch.setattr("skydive.executor.sys.platform", "darwin")
    monkeypatch.setattr(
        "skydive.executor.get_frontmost_app_name",
        lambda: frontmost_state["name"],
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    async def _test_focus() -> None:
        ok = await activate_hearthstone_app(
            app_paths=("/nonexistent/Hearthstone.app",), settle_s=0.0
        )
        assert ok is True
        assert spawned_cmds == [("open", "-a", "Hearthstone")]

        # Already frontmost -> no subprocess spawned
        frontmost_state["name"] = "Hearthstone"
        ok2 = await activate_hearthstone_app(settle_s=0.0)
        assert ok2 is True
        assert len(spawned_cmds) == 1

        # VMHttpExecutor with auto_focus_hearthstone=True focuses before /click
        frontmost_state["name"] = "Orca"

        def _vm_transport(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True, "interrupted": False})

        ex = VMHttpExecutor(
            "http://127.0.0.1:8765",
            auto_focus_hearthstone=True,
            focus_throttle_s=3.0,
        )
        await ex.aclose()
        ex._client = httpx.AsyncClient(
            base_url="http://127.0.0.1:8765",
            transport=httpx.MockTransport(_vm_transport),
        )
        try:
            res = await ex.click(640.0, 360.0)
            assert res.ok is True
            assert len(spawned_cmds) == 2
        finally:
            await ex.aclose()

        # Remote VM URL defaults to auto_focus_hearthstone=False
        remote_ex = VMHttpExecutor("http://192.168.64.5:8765")
        assert remote_ex.auto_focus_hearthstone is False
        await remote_ex.aclose()

    asyncio.run(_test_focus())

    # 3. HERO_SELECT DISCOVER emits 2 clicks: hero portrait + Confirm (确认)
    hero_state = BattlegroundsState(
        turn=0,
        phase="hero_select",
        discover_options=[
            DiscoverOption(101, "TB_BaconShop_HERO_22", "The Lich King", 0, "HERO"),
            DiscoverOption(102, "TB_BaconShop_HERO_16", "A. F. Kay", 1, "HERO"),
        ],
    )
    hero_actions = generate_legal_actions(hero_state)
    geom = BoardGeometry()
    cmds = action_to_commands(hero_actions[0], hero_state, geom)
    assert len(cmds) == 2
    assert cmds[0].kind == "click"
    assert cmds[1].kind == "click"
    assert cmds[1].x1 == pytest.approx(640.0)
    assert cmds[1].y1 == pytest.approx(554.0)
    assert "Confirm" in cmds[1].description

    # 4. GAME_OVER banner & post-game POPUP click -> Click to Continue (0.50, 0.55)
    go_raw = parse_ui_action(
        "<think>Post-game placement banner showing 点击继续.</think>\n"
        "<screen>GAME_OVER</screen>\n"
        "<ui_action>CLICK 0.50 0.88</ui_action>"
    )
    go_guarded = apply_lobby_safety_guardrail(go_raw, phase="game_over")
    assert go_guarded.kind == "click"
    assert (go_guarded.x1, go_guarded.y1) == GAME_OVER_CONTINUE_COORDS
    assert go_guarded.guardrail_applied is True

    popup_post = parse_ui_action(
        "<think>Click to continue banner at bottom.</think>\n"
        "<screen>POPUP</screen>\n"
        "<ui_action>CLICK 0.50 0.86</ui_action>"
    )
    popup_guarded = apply_lobby_safety_guardrail(popup_post, phase="game_over")
    assert popup_guarded.kind == "click"
    assert (popup_guarded.x1, popup_guarded.y1) == GAME_OVER_CONTINUE_COORDS
    assert popup_guarded.guardrail_applied is True


def test_visual_game_over_fallback_stale_resume_live_turns_and_buy_play(
    tmp_path: Path,
):
    import os
    import sqlite3

    from skydive.duplex import (
        GAME_OVER_CONTINUE_COORDS,
        DuplexStreamController,
        extract_placement_from_text,
    )

    # 1. Placement extraction & CONCEDED game_over parsing
    assert extract_placement_from_text("Desaturated crest shows 第七名 (+0).") == 7
    assert extract_placement_from_text("Finished 1st place victory!") == 1
    assert extract_placement_from_text("You placed #4 in Battlegrounds") == 4
    assert extract_placement_from_text("Still recruiting in tavern") is None

    parser = PowerLogParser()
    parser.feed_lines(REALISTIC_POWER_LOG.splitlines())
    evs = parser.feed_line(
        _gs("TAG_CHANGE Entity=TestHero tag=PLAYSTATE value=CONCEDED")
    )
    assert any(ev.kind == "game_over" for ev in evs)
    assert parser.state.phase == "game_over"

    # 2. PowerLogTailer skips stale (>120s unmodified) unfinished games on startup
    stale_log = tmp_path / "stale_Power.log"
    stale_log.write_text(REALISTIC_POWER_LOG, encoding="utf-8")
    old_mtime = time.time() - 300.0
    os.utime(stale_log, (old_mtime, old_mtime))
    stale_tailer = PowerLogTailer(stale_log, from_end=True, stale_game_seconds=120.0)
    assert stale_tailer.poll_once() == []
    assert stale_tailer.state.phase == "lobby"

    # 3. Shop includes BATTLEGROUND_SPELL cards; BUY targets hero (0.50, 0.77) and
    #    VMHttpExecutor uses reliable click-pickup + click-drop
    spell_shop_log = "\n".join(
        [
            REALISTIC_POWER_LOG.rstrip("\n"),
            _gs("FULL_ENTITY - Creating ID=80 CardID=BG28_500"),
            _gs("    tag=CONTROLLER value=2"),
            _gs("    tag=CARDTYPE value=BATTLEGROUND_SPELL"),
            _gs("    tag=ZONE value=PLAY"),
            _gs("    tag=ZONE_POSITION value=3"),
            _gs("    tag=COST value=2"),
        ]
    )
    sp_parser = PowerLogParser()
    sp_parser.feed_lines(spell_shop_log.splitlines())
    sp_state = sp_parser.state
    assert len(sp_state.shop) == 3
    assert sp_state.shop[2].card_type == "BATTLEGROUND_SPELL"

    geom = BoardGeometry()
    assert geom.hand_buy_drop_zone() == Point(640.0, 554.4)
    buy_actions = [
        a for a in generate_legal_actions(sp_state) if a.action_type == "BUY"
    ]
    assert len(buy_actions) == 3
    assert buy_actions[0].params["shop_count"] == 3
    buy_cmds = action_to_commands(buy_actions[0], sp_state, geom)
    assert len(buy_cmds) == 1
    assert (buy_cmds[0].x2, buy_cmds[0].y2) == (640.0, 554.4)
    expected_slot0 = geom.shop_slot(0, 3)
    assert (buy_cmds[0].x1, buy_cmds[0].y1) == (expected_slot0.x, expected_slot0.y)

    # Verify VMHttpExecutor uses click-pickup + click-drop for BUY & PLAY
    vm_calls: list[tuple[str, dict[str, Any]]] = []

    def _pickup_transport(request: httpx.Request) -> httpx.Response:
        vm_calls.append((request.url.path, json.loads(request.content.decode("utf-8"))))
        return httpx.Response(200, json={"ok": True, "interrupted": False})

    async def _test_pickup_drop() -> None:
        ex = VMHttpExecutor("http://127.0.0.1:8765", auto_focus_hearthstone=False)
        ex.pickup_drop_delay_s = 0.0
        await ex.aclose()
        ex._client = httpx.AsyncClient(
            base_url="http://127.0.0.1:8765",
            transport=httpx.MockTransport(_pickup_transport),
        )
        try:
            res = await ex.execute_action(buy_actions[0], sp_state)
            assert res.ok is True
            assert res.detail.get("pickup_drop") is True
            assert [c[0] for c in vm_calls] == ["/click", "/click"]
            assert (vm_calls[0][1]["x"], vm_calls[0][1]["y"]) == (
                expected_slot0.x,
                expected_slot0.y,
            )
            assert (vm_calls[1][1]["x"], vm_calls[1][1]["y"]) == (640.0, 554.4)
        finally:
            await ex.aclose()

    asyncio.run(_test_pickup_drop())

    # 4. Live end-to-end test:
    #    - Starts with placeholder hero (Bartender Bob / TB_BaconShop_HERO_PH),
    #      then resolves to Mr. Bigglesworth (TB_BaconShop_HERO_70) -> bg_matches!
    #    - Persists bg_turns IMMEDIATELY during live recruiting turn!
    #    - Enters combat and freezes Power.log (NO STATE=COMPLETE / NO PLAYSTATE=LOST)
    #      with PLAYER_LEADERBOARD_PLACE=7 -> after power_idle_check_s, visual check
    #      detects GAME_OVER ("第七名"), clicks (0.20, 0.50) twice, finalizes match with
    #      placement=7 and hero="Mr. Bigglesworth", and returns trajectory rewards!
    live_log = tmp_path / "live_elim_Power.log"
    placeholder_start = "\n".join(
        [
            _gs("CREATE_GAME"),
            _gs("    GameEntity EntityID=1"),
            _gs("        tag=CARDTYPE value=GAME"),
            _gs("        tag=TURN value=1"),
            _gs("        tag=STEP value=MAIN_ACTION"),
            _gs("    Player EntityID=2 PlayerID=1 GameAccountId=[hi=1 lo=1]"),
            _gs("        tag=RESOURCES value=3"),
            _gs("        tag=PLAYER_TECH_LEVEL value=1"),
            _gs("    Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=0]"),
            _gs("PlayerID=1, PlayerName=TestHero", "GameState.DebugPrintGame"),
            _gs("PlayerID=2, PlayerName=Bartender Bob", "GameState.DebugPrintGame"),
            _gs("FULL_ENTITY - Creating ID=64 CardID=TB_BaconShop_HERO_PH"),
            _gs("    tag=CONTROLLER value=1"),
            _gs("    tag=CARDTYPE value=HERO"),
            _gs("    tag=HEALTH value=30"),
            _gs("    tag=ZONE value=PLAY"),
            _gs("FULL_ENTITY - Creating ID=70 CardID=CFM_315"),
            _gs("    tag=CONTROLLER value=2"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs("    tag=ATK value=1"),
            _gs("    tag=HEALTH value=1"),
            _gs("    tag=COST value=3"),
            _gs("    tag=ZONE value=PLAY"),
            _gs("    tag=ZONE_POSITION value=1"),
        ]
    ) + "\n"
    live_log.write_text(placeholder_start, encoding="utf-8")

    class _EliminationMockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_content = body["messages"][-1]["content"]
            user_text = (
                "\n".join(b["text"] for b in user_content if b.get("type") == "text")
                if isinstance(user_content, list)
                else str(user_content)
            )
            if "Current UI phase:" in user_text:
                content = (
                    "<think>End-of-match crest showing 第七名 and +0.</think>\n"
                    "<screen>GAME_OVER</screen>\n"
                    "<ui_action>CLICK 0.20 0.50</ui_action>"
                )
            else:
                content = (
                    "<think>Buy minion to build board.</think>\n<action>0</action>"
                )
            payload = {
                "id": f"chatcmpl-elim-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "default"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                        "logprobs": {"content": []},
                    }
                ],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 10,
                    "total_tokens": 50,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    elim_srv = ThreadingHTTPServer(("127.0.0.1", 0), _EliminationMockHandler)
    elim_port = elim_srv.server_address[1]
    elim_thread = threading.Thread(target=elim_srv.serve_forever, daemon=True)
    elim_thread.start()

    db_path = tmp_path / "live_elim.sqlite3"
    remote_posts: list[tuple[str, str, dict[str, Any]]] = []
    live_turn_count_before_finalize = {"count": 0}

    def _remote_capture(request: httpx.Request) -> httpx.Response:
        table = request.url.path.rsplit("/", 1)[-1]
        remote_posts.append(
            (request.method, table, json.loads(request.content.decode("utf-8")))
        )
        return httpx.Response(201)

    class _ElimExecutor(DryRunExecutor):
        def __init__(self, path: Path):
            super().__init__()
            self.path = path
            self.dismiss_clicks: list[tuple[float, float]] = []
            self._in_match = False

        async def click(self, x: float, y: float) -> Any:
            res = await super().click(x, y)
            if not self._in_match:
                self.dismiss_clicks.append((x, y))
            return res

        async def execute_action(self, action: Any, state: Any) -> Any:
            self._in_match = True
            try:
                res = await super().execute_action(action, state)
            finally:
                self._in_match = False
            # Resolve real hero + record 7th place + enter frozen fatal combat
            # (NO STATE=COMPLETE and NO PLAYSTATE=LOST!)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(
                    "\n".join(
                        [
                            _gs(
                                "FULL_ENTITY - Creating ID=103 "
                                "CardID=TB_BaconShop_HERO_70"
                            ),
                            _gs("    tag=CONTROLLER value=1"),
                            _gs("    tag=CARDTYPE value=HERO"),
                            _gs("    tag=HEALTH value=30"),
                            _gs("    tag=ZONE value=PLAY"),
                            _gs("TAG_CHANGE Entity=TestHero tag=HERO_ENTITY value=103"),
                            _gs(
                                "TAG_CHANGE Entity=[entityName=Mr. Bigglesworth "
                                "id=103 zone=PLAY zonePos=0 "
                                "cardId=TB_BaconShop_HERO_70 player=1] "
                                "tag=PLAYER_LEADERBOARD_PLACE value=7"
                            ),
                            _gs(
                                "TAG_CHANGE Entity=TestHero tag=BACON_IN_COMBAT value=1"
                            ),
                        ]
                    )
                    + "\n"
                )
            return res

    async def _run_elim_match() -> dict[str, float]:
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_remote_capture))
        tel = SupabaseTelemetryClient(
            db_path,
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
        )
        tailer = PowerLogTailer(live_log, poll_interval_s=0.01, from_end=False)
        ex = _ElimExecutor(live_log)
        ctrl = DuplexStreamController(ex, tailer=tailer, capture_hz=20.0)
        agent = BattlegroundsAgent(
            executor=ex,
            tailer=tailer,
            telemetry=tel,
            duplex_enabled=True,
            duplex_controller=ctrl,
            visual_ui_grounding=True,
            action_settle_s=0.02,
            power_idle_check_s=0.08,
        )
        # Spy on _finalize_match to verify bg_turns was ALREADY populated mid-match!
        orig_finalize = agent._finalize_match

        async def _spy_finalize(**kwargs: Any) -> dict[str, float]:
            with sqlite3.connect(db_path) as conn:
                live_turn_count_before_finalize["count"] = int(
                    conn.execute("SELECT COUNT(*) FROM bg_turns").fetchone()[0]
                )
            return await orig_finalize(**kwargs)

        agent._finalize_match = _spy_finalize  # type: ignore[method-assign]
        try:
            rewards = await agent.run(
                {"mode": "vm"},
                base_url=f"http://127.0.0.1:{elim_port}/v1",
                api_key="test-key",
            )
            # Dismissed GAME_OVER crest with two clicks at (0.20, 0.50)
            assert len(ex.dismiss_clicks) == 2
            gx, gy = GAME_OVER_CONTINUE_COORDS
            for cx, cy in ex.dismiss_clicks:
                nx = (cx - ex.geometry.offset_x) / ex.geometry.width
                ny = (cy - ex.geometry.offset_y) / ex.geometry.height
                assert nx == pytest.approx(gx, abs=0.01)
                assert ny == pytest.approx(gy, abs=0.01)
            assert agent.last_match_summary is not None
            assert agent.last_match_summary.placement == 7
            assert agent.last_match_summary.hero_card_id == "TB_BaconShop_HERO_70"
            return rewards
        finally:
            await tel.aclose()
            await mock_http.aclose()

    try:
        rewards = asyncio.run(_run_elim_match())
    finally:
        elim_srv.shutdown()
        elim_srv.server_close()
        elim_thread.join(timeout=5)

    assert len(rewards) == 1
    assert live_turn_count_before_finalize["count"] == 1
    # Verify SQLite has 1 non-duplicated bg_turns row and resolved hero in bg_matches
    with sqlite3.connect(db_path) as conn:
        turns_rows = conn.execute(
            "SELECT think_text, step_reward FROM bg_turns"
        ).fetchall()
        assert len(turns_rows) == 1
        assert "Buy minion" in turns_rows[0][0]
        match_row = conn.execute(
            "SELECT hero_card_id, placement, ended_at FROM bg_matches"
        ).fetchone()
        assert match_row is not None
        assert match_row[0] == "TB_BaconShop_HERO_70"
        assert match_row[1] == 7
        assert match_row[2] is not None
    # Verify Supabase received live POST bg_turns and PATCH bg_turns (no duplicate POST)
    turn_posts = [p for p in remote_posts if p[0] == "POST" and p[1] == "bg_turns"]
    turn_patches = [p for p in remote_posts if p[0] == "PATCH" and p[1] == "bg_turns"]
    assert len(turn_posts) == 1
    assert len(turn_patches) == 1
    # Verify bg_matches was updated as soon as real hero resolved
    match_posts = [p[2] for p in remote_posts if p[1] == "bg_matches"]
    assert any(m.get("hero_card_id") == "TB_BaconShop_HERO_70" for m in match_posts)


def test_multimatch_zero_traj_continue_2confirm_gameover_stuck_discover_and_subsample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from types import SimpleNamespace

    from scripts.run_bg_online_rl import (
        MatchStep,
        build_arg_parser,
        run_online_rl,
        subsample_trajectories,
    )
    from skydive.duplex import DuplexStreamController
    from skydive.power_log import DiscoverOption

    # 1. --max-trajs-per-match CLI default & subsample_trajectories()
    parser = build_arg_parser()
    assert parser.parse_args([]).max_trajs_per_match == 16
    assert parser.parse_args(["--max-trajs-per-match", "8"]).max_trajs_per_match == 8

    def _mk_step(idx: int, reward: float) -> MatchStep:
        return MatchStep(f"r{idx}", reward, idx // 4 + 1)

    batch_40 = [_mk_step(i, float(i) / 40.0) for i in range(40)]
    sub_16 = subsample_trajectories(batch_40, 16)
    assert len(sub_16) == 16
    assert sub_16[0].response_id == "r0"
    assert sub_16[-1].response_id == "r39"
    # Unlimited (0) keeps all
    assert len(subsample_trajectories(batch_40, 0)) == 40

    # Reward-contrast preservation when only one interior decision differs
    flat_with_spike = [_mk_step(i, 0.0) for i in range(10)]
    flat_with_spike[2] = _mk_step(2, 1.0)
    sub_4 = subsample_trajectories(flat_with_spike, 4)
    assert len(sub_4) == 4
    assert len({round(t.reward, 4) for t in sub_4}) > 1

    # 2. Multi-match live runner continues cleanly on 0-decision stale matches
    #    (does NOT break early; completes all --max-matches=2), subsamples per
    #    match and discards non-selected / orphaned response ids in archon
    match_plan: list[list[tuple[int, float]]] = [
        # Match 1: 3 decisions (turn, reward) -> 2 kept by --max-trajs-per-match 2
        [(1, 0.4), (5, 0.8), (9, -0.2)],
        # Stale match that ended while paused: 0 decisions
        [],
        # Match 2: 3 decisions
        [(2, -0.2), (3, 0.6), (4, 0.1)],
    ]
    seen_drain_flags: list[bool] = []
    played: list[dict[str, Any]] = []

    class _ScriptedAgent:
        def __init__(self, **kwargs: Any):
            self.temperature = kwargs["temperature"]
            self.model_name = kwargs["model_name"]
            self.policy_response_ids: list[str] = []
            self.last_match_summary: Any = None
            self.policy_version = kwargs["policy_version"]
            self.training_step = kwargs["training_step"]

        async def run(self, data: dict[str, Any], **kw: Any) -> dict[str, float]:
            seen_drain_flags.append(bool(data.get("drain_stale_log")))
            plan = match_plan.pop(0) if match_plan else []
            self.policy_response_ids = []
            self.last_match_summary = None
            http: httpx.AsyncClient = kw["http_client"]

            async def _decide() -> str:
                resp = await http.post(
                    f"{kw['base_url']}/chat/completions",
                    headers={"Authorization": f"Bearer {kw['api_key']}"},
                    json={
                        "model": self.model_name,
                        "messages": [{"role": "user", "content": "[0] END_TURN"}],
                        "temperature": self.temperature,
                    },
                )
                resp.raise_for_status()
                rid = resp.json()["id"]
                self.policy_response_ids.append(rid)
                return rid

            rids = [await _decide() for _ in plan]
            if plan:
                await _decide()  # an orphaned decision (e.g. superseded)
            rewards = {rid: r for rid, (_t, r) in zip(rids, plan)}
            self.last_match_summary = SimpleNamespace(
                placement=3 if plan else None,
                step_turns=[t for t, _r in plan],
                response_ids=rids,
            )
            played.append({"issued": list(self.policy_response_ids), "rids": rids})
            return rewards

    async def _fast_sleep(_stop: asyncio.Event, _s: float) -> None:
        await asyncio.sleep(0)

    monkeypatch.setattr("scripts.run_bg_online_rl.BattlegroundsAgent", _ScriptedAgent)
    monkeypatch.setattr("scripts.run_bg_online_rl._sleep_unless_stopped", _fast_sleep)

    dummy_log = tmp_path / "runner_Power.log"
    dummy_log.write_text("", encoding="utf-8")
    # archon trains in the background: a match's step lands one match later
    with _FakeArchon(api_key="sekret", step_lag=1) as fake:
        run_args = parser.parse_args(
            [
                "--mode",
                "vm",
                "--power-log",
                str(dummy_log),
                "--archon-url",
                fake.url,
                "--archon-api-key",
                "sekret",
                "--max-matches",
                "2",
                "--max-trajs-per-match",
                "2",
                "--output",
                str(tmp_path / "run_out"),
            ]
        )
        summary = asyncio.run(run_online_rl(run_args))
        monkeypatch.undo()

        assert summary["matches_completed"] == 2
        assert summary["match_attempts"] == 3
        assert summary["groups_submitted"] == 2
        assert summary["episodes_submitted"] == 4
        assert summary["trajectories_submitted"] == 4
        assert summary["episodes_missing"] == 0
        assert summary["placements"] == [3, 3]
        assert summary["policy_version"] == 1
        assert seen_drain_flags == [True, True, True]
        # The step seen after match 2 trained match 1 only
        assert len(summary["training_steps"]) == 1
        step_row = summary["training_steps"][0]
        assert step_row["step"] == 1
        assert step_row["matches_included"] == 1
        assert step_row["turns_included"] == 2
        assert step_row["avg_placement"] == pytest.approx(3.0)
        assert len(fake._queued) == 1

        assert [len(s["episodes"]) for s in fake.submissions] == [2, 2]
        m1, m2 = played[0], played[2]
        assert [e["id"] for e in fake.submissions[0]["episodes"]] == [
            m1["rids"][0],
            m1["rids"][2],
        ]
        assert [e["reward"] for e in fake.submissions[0]["episodes"]] == [0.4, -0.2]
        assert [e["group"] for e in fake.submissions[0]["episodes"]] == [
            "bg:early",
            "bg:late",
        ]
        assert [e["id"] for e in fake.submissions[1]["episodes"]] == [
            m2["rids"][0],
            m2["rids"][2],
        ]
        # Non-selected + orphaned ids are discarded, so nothing stays open
        assert sorted(fake.discarded_ids()) == sorted(
            [m1["rids"][1], m1["issued"][-1], m2["rids"][1], m2["issued"][-1]]
        )
        assert fake.open == set()
        assert all(
            auth == "Bearer sekret"
            for path, auth in fake.auth_headers
            if path != "/health"
        )
        assert any(path == "/v1/rl/groups" for path, _ in fake.auth_headers)

    # PowerLogTailer.drain_stale_if_ended drains leftover game_over appended on pause
    pause_log = tmp_path / "pause_Power.log"
    pause_log.write_text(REALISTIC_POWER_LOG, encoding="utf-8")
    pause_tailer = PowerLogTailer(pause_log, from_end=True)
    pause_tailer.poll_once()
    assert pause_tailer.state.phase == "recruiting"
    with pause_log.open("a", encoding="utf-8") as fh:
        fh.write("\n" + REALISTIC_POWER_LOG_PHASE2)
    assert pause_tailer.drain_stale_if_ended() is True
    assert pause_tailer.state.phase == "game_over"
    assert pause_tailer.poll_once() == []

    # 3. 5+ discover slots + Stuck DISCOVER recovery (Confirm on #2, clear after #3)
    geom = BoardGeometry()
    pts_6 = [geom.discover_slot(i, 6) for i in range(6)]
    assert all(pts_6[i].x < pts_6[i + 1].x for i in range(5))
    assert pts_6[0].x >= 180.0 and pts_6[-1].x <= 1100.0

    disc_log = tmp_path / "stuck_disc_Power.log"
    stuck_disc_lines = "\n".join(
        [
            REALISTIC_POWER_LOG.rstrip("\n"),
            _gs("FULL_ENTITY - Creating ID=201 CardID=BG31_001"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs("FULL_ENTITY - Creating ID=202 CardID=BG31_002"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs("FULL_ENTITY - Creating ID=203 CardID=BG31_003"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs("FULL_ENTITY - Creating ID=204 CardID=BG31_004"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs("FULL_ENTITY - Creating ID=205 CardID=BG31_005"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs(
                "id=99 Player=TestHero TaskList=20 ChoiceType=GENERAL "
                "CountMin=1 CountMax=1",
                "GameState.DebugPrintEntityChoices",
            ),
            _gs(
                "  Entities[0]=[entityName=Timewarped Elise id=201 "
                "zone=SETASIDE zonePos=0 cardId=BG31_001 player=1]",
                "GameState.DebugPrintEntityChoices",
            ),
            _gs(
                "  Entities[1]=[entityName=Opt2 id=202 zone=SETASIDE "
                "zonePos=0 cardId=BG31_002 player=1]",
                "GameState.DebugPrintEntityChoices",
            ),
            _gs(
                "  Entities[2]=[entityName=Opt3 id=203 zone=SETASIDE "
                "zonePos=0 cardId=BG31_003 player=1]",
                "GameState.DebugPrintEntityChoices",
            ),
            _gs(
                "  Entities[3]=[entityName=Opt4 id=204 zone=SETASIDE "
                "zonePos=0 cardId=BG31_004 player=1]",
                "GameState.DebugPrintEntityChoices",
            ),
            _gs(
                "  Entities[4]=[entityName=Opt5 id=205 zone=SETASIDE "
                "zonePos=0 cardId=BG31_005 player=1]",
                "GameState.DebugPrintEntityChoices",
            ),
        ]
    ) + "\n"
    disc_log.write_text(stuck_disc_lines, encoding="utf-8")

    # 4. Visual GAME_OVER requires 2 consecutive confirmations (rejects 1st false pos)
    visual_checks = {"count": 0}
    actions_chosen: list[str] = []

    class _DiscoverAndFalseGameOverHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_content = body["messages"][-1]["content"]
            user_text = (
                "\n".join(b["text"] for b in user_content if b.get("type") == "text")
                if isinstance(user_content, list)
                else str(user_content)
            )
            if "Current UI phase: game_over" in user_text:
                visual_checks["count"] += 1
                if visual_checks["count"] == 1:
                    # Single transient false-positive GAME_OVER during dark animation!
                    content = (
                        "<think>Dark screen looks like 8th place.</think>\n"
                        "<screen>GAME_OVER</screen>\n"
                        "<ui_action>CLICK 0.20 0.50</ui_action>"
                    )
                else:
                    # 2nd confirmation sees IN_MATCH -> must reject false positive!
                    content = (
                        "<think>Back to active board, still in match.</think>\n"
                        "<screen>IN_MATCH</screen>\n"
                        "<ui_action>WAIT</ui_action>"
                    )
            elif "Current UI phase:" in user_text:
                content = (
                    "<think>Active board, no popup.</think>\n"
                    "<screen>IN_MATCH</screen>\n"
                    "<ui_action>WAIT</ui_action>"
                )
            else:
                chosen_id = 0
                chosen_label = "0"
                for line in user_text.splitlines():
                    if line.startswith("[") and "] END_TURN" in line:
                        chosen_id = int(line.split("]")[0][1:])
                        chosen_label = "END_TURN"
                        break
                    if line.startswith("[0] DISCOVER"):
                        chosen_id = 0
                        chosen_label = "DISCOVER"
                actions_chosen.append(chosen_label)
                content = (
                    f"<think>Pick {chosen_label}.</think>\n"
                    f"<action>{chosen_id}</action>"
                )

            payload = {
                "id": f"chatcmpl-disc-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "default"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                        "logprobs": {"content": []},
                    }
                ],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 10,
                    "total_tokens": 50,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    disc_srv = ThreadingHTTPServer(("127.0.0.1", 0), _DiscoverAndFalseGameOverHandler)
    disc_port = disc_srv.server_address[1]
    disc_thread = threading.Thread(target=disc_srv.serve_forever, daemon=True)
    disc_thread.start()

    class _DiscoverAndCombatExecutor(DryRunExecutor):
        def __init__(self, path: Path):
            super().__init__()
            self.path = path
            self.confirm_clicks = 0
            self._saw_end_turn = False

        async def click(self, x: float, y: float) -> Any:
            res = await super().click(x, y)
            nx = (x - self.geometry.offset_x) / self.geometry.width
            ny = (y - self.geometry.offset_y) / self.geometry.height
            if abs(nx - 0.50) < 0.02 and abs(ny - 0.78) < 0.02:
                self.confirm_clicks += 1
            return res

        async def execute_action(self, action: Any, state: Any) -> Any:
            res = await super().execute_action(action, state)
            if action.action_type == "END_TURN" and not self._saw_end_turn:
                self._saw_end_turn = True
                # Enter combat so Power.log goes idle and triggers visual checks
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        _gs("TAG_CHANGE Entity=TestHero tag=BACON_IN_COMBAT value=1")
                        + "\n"
                    )
            return res

    async def _run_disc_and_false_go() -> None:
        tailer = PowerLogTailer(disc_log, poll_interval_s=0.01, from_end=False)
        ex = _DiscoverAndCombatExecutor(disc_log)
        ctrl = DuplexStreamController(ex, tailer=tailer, capture_hz=20.0)
        agent = BattlegroundsAgent(
            executor=ex,
            tailer=tailer,
            duplex_enabled=True,
            duplex_controller=ctrl,
            visual_ui_grounding=True,
            action_settle_s=0.02,
            power_idle_check_s=0.06,
            visual_gameover_confirm_delay_s=0.02,
            visual_gameover_confirmations=2,
        )

        # Finish the match cleanly with 1st-place WON right after 2nd visual check
        async def _finish_after_rejection() -> None:
            while visual_checks["count"] < 2:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.03)
            with disc_log.open("a", encoding="utf-8") as fh:
                fh.write(
                    _gs("TAG_CHANGE Entity=TestHero tag=PLAYSTATE value=WON") + "\n"
                )

        finisher = asyncio.create_task(_finish_after_rejection())
        try:
            await agent.run(
                {"mode": "vm"},
                base_url=f"http://127.0.0.1:{disc_port}/v1",
                api_key="test-key",
            )
        finally:
            await finisher

        # Stuck DISCOVER attempted 3 times (with Confirm click on #2), then cleared
        # and proceeded to END_TURN!
        assert actions_chosen.count("DISCOVER") == 3
        assert "END_TURN" in actions_chosen
        assert ex.confirm_clicks == 1
        # Single transient GAME_OVER check was REJECTED (match won as 1st place!)
        assert visual_checks["count"] >= 2
        assert agent.last_match_summary is not None
        assert agent.last_match_summary.placement == 1

    try:
        asyncio.run(_run_disc_and_false_go())
    finally:
        disc_srv.shutdown()
        disc_srv.server_close()
        disc_thread.join(timeout=5)
    # Silence unused import check for DiscoverOption by checking 5-opt signature
    assert DiscoverOption(201, "BG31_001", "Timewarped Elise", 0, "MINION").index == 0


def test_popup_auto_dismiss_and_ui_grounding_skips_archon_recording():
    from openai import AsyncOpenAI

    from skydive.archon import ArchonClient
    from skydive.duplex import (
        GAME_OVER_CONTINUE_COORDS,
        POPUP_DISMISS_COORDS,
        DuplexStreamController,
        apply_lobby_safety_guardrail,
        parse_ui_action,
    )

    # 1. Auto-dismiss POPUP (Daily Quests 你的任务) on WAIT or danger-zone click
    assert POPUP_DISMISS_COORDS == (0.50, 0.12)
    quest_wait = parse_ui_action(
        "<think>Daily quests overlay 你的任务 is shown.</think>\n"
        "<screen>POPUP</screen>\n"
        "<ui_action>WAIT</ui_action>"
    )
    for phase in ("lobby", "game_over", "recruiting"):
        dismissed = apply_lobby_safety_guardrail(quest_wait, phase=phase)
        assert dismissed.valid is True
        assert dismissed.kind == "click"
        assert (dismissed.x1, dismissed.y1) == POPUP_DISMISS_COORDS
        assert dismissed.screen == "POPUP"
        assert dismissed.guardrail_applied is True

    # Safe explicit non-danger click on POPUP passes through untouched
    safe_popup_click = parse_ui_action(
        "<think>Click centered claim button.</think>\n"
        "<screen>POPUP</screen>\n"
        "<ui_action>CLICK 0.50 0.50</ui_action>"
    )
    passthrough = apply_lobby_safety_guardrail(safe_popup_click, phase="lobby")
    assert passthrough.kind == "click"
    assert (passthrough.x1, passthrough.y1) == (0.50, 0.50)
    assert passthrough.guardrail_applied is False

    # Post-game POPUP danger-zone click still redirects to GAME_OVER_CONTINUE_COORDS
    post_popup = parse_ui_action(
        "<think>Bottom banner.</think>\n"
        "<screen>POPUP</screen>\n"
        "<ui_action>CLICK 0.50 0.88</ui_action>"
    )
    post_guarded = apply_lobby_safety_guardrail(post_popup, phase="game_over")
    assert (post_guarded.x1, post_guarded.y1) == GAME_OVER_CONTINUE_COORDS

    # 2. Lobby UI grounding runs on archon's base weights and is never recorded;
    #    the in-match multimodal policy decision is recorded and submittable
    def _responder(body: dict[str, Any]) -> str:
        if "Current UI phase:" in _user_text_of(body):
            return (
                "<think>Daily quests popup.</think>\n"
                "<screen>POPUP</screen>\n"
                "<ui_action>WAIT</ui_action>"
            )
        return "<think>Buy.</think>\n<action>0</action>"

    async def _run_skip_rl_record(url: str) -> dict[str, Any]:
        http = httpx.AsyncClient()
        openai_client = AsyncOpenAI(
            base_url=f"{url}/v1",
            api_key="archon",
            http_client=http,
            max_retries=0,
        )
        try:
            # Lobby visual UI grounding -> base weights, not recorded -> dismisses
            ex = DryRunExecutor()
            ctrl = DuplexStreamController(ex, capture_hz=10.0)
            ui_res = await ctrl.step_visual_ui_grounding(
                openai_client, "default", phase="lobby"
            )
            assert ui_res["ok"] is True
            assert ui_res["parsed"].kind == "click"
            assert (ui_res["parsed"].x1, ui_res["parsed"].y1) == POPUP_DISMISS_COORDS
            assert fake.open == set()

            # Real in-match multimodal turn at the train temperature -> recorded
            frame = await ctrl.ensure_latest_frame(force=True)
            assert frame is not None
            decision = await openai_client.chat.completions.create(
                model="default",
                temperature=0.7,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": frame.frame.data_url},
                            },
                            {"type": "text", "text": "Choose action."},
                        ],
                    }
                ],
            )
            assert fake.open == {decision.id}
            archon = ArchonClient(url, http_client=http)
            return await archon.submit_group(
                [
                    {"id": decision.id, "reward": 0.5, "group": "bg:early"},
                    {"id": fake.chat[0]["id"], "reward": 0.0, "group": "bg:early"},
                ],
                task="battlegrounds",
            )
        finally:
            await openai_client.close()
            await http.aclose()

    with _FakeArchon(responder=_responder) as fake:
        result = asyncio.run(_run_skip_rl_record(fake.url))
        ui_call, match_call = fake.chat
        assert ui_call["headers"]["x-archon-adapter"] == "base"
        assert ui_call["headers"]["x-archon-record"] == "0"
        assert ui_call["outcome"] == "skipped_base"
        assert match_call["outcome"] == "recorded"
        assert "x-archon-adapter" not in match_call["headers"]
        # The UI grounding response id was never recorded -> reported missing
        assert result["trajectories"] == 1
        assert result["missing"] == [ui_call["id"]]
        assert fake.recorder["skipped_base"] == 1
        assert fake.recorder["recorded"] == 1
        assert fake.open == set()


def test_bg_stream_live_rtmp_building_redaction_and_frame_grabber(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    import base64

    from scripts import bg_stream_live as stream_mod
    from skydive.executor import make_synthetic_jpeg_frame

    bili_base = "rtmp://live-push.bilivideo.com/live-bvc/"
    bili_key = (
        "?streamname=live_99887766_1234567"
        "&key=deadbeefcafebabe1234567890&schedule=rtmp"
    )
    yt_key = "abcd-efgh-ijkl-mnop-qrst"

    # 1. Bilibili query-string & path-segment RTMP URL joining
    bili_url = stream_mod.build_rtmp_url(bili_base, bili_key, provider="bilibili")
    assert bili_url == f"{bili_base}{bili_key}"
    assert (
        stream_mod.build_rtmp_url(
            "rtmp://live-push.bilivideo.com/live-bvc", bili_key, provider="bilibili"
        )
        == f"{bili_base}{bili_key}"
    )
    yt_url = stream_mod.build_rtmp_url(
        stream_mod.DEFAULT_YOUTUBE_RTMP_URL, yt_key, provider="youtube"
    )
    assert yt_url == f"rtmp://a.rtmp.youtube.com/live2/{yt_key}"

    with pytest.raises(ValueError, match="rtmp://"):
        stream_mod.build_rtmp_url(
            "https://example.com/live", "secret", provider="bilibili"
        )

    # 2. Single-provider & dual-push (-f tee) ffmpeg command building + redaction
    bili_targets = stream_mod.resolve_stream_targets(
        "bilibili",
        {"BILIBILI_RTMP_URL": bili_base, "BILIBILI_STREAM_KEY": bili_key},
    )
    bili_cmd = stream_mod.build_ffmpeg_command(bili_targets)
    assert "-c:v" in bili_cmd and "h264_videotoolbox" in bili_cmd
    assert "-pix_fmt" in bili_cmd and "yuv420p" in bili_cmd
    assert "-r" in bili_cmd and "24" in bili_cmd
    assert "-g" in bili_cmd and "48" in bili_cmd
    assert "-b:v" in bili_cmd and "2500k" in bili_cmd
    assert "-maxrate" in bili_cmd and "3000k" in bili_cmd
    assert "-bufsize" in bili_cmd and "5000k" in bili_cmd
    assert "-f" in bili_cmd and "flv" in bili_cmd
    assert bili_cmd[-1] == bili_url

    bili_redacted = " ".join(
        stream_mod.redact_command(bili_cmd, secrets=bili_targets.secrets)
    )
    assert "deadbeefcafebabe1234567890" not in bili_redacted
    assert "live_99887766_1234567" not in bili_redacted
    assert bili_key not in bili_redacted
    assert "rtmp://live-push.bilivideo.com/live-bvc/***REDACTED***" in bili_redacted

    both_targets = stream_mod.resolve_stream_targets(
        "both",
        {
            "BILIBILI_RTMP_URL": bili_base,
            "BILIBILI_STREAM_KEY": bili_key,
            "YOUTUBE_STREAM_KEY": yt_key,
        },
    )
    assert both_targets.is_dual is True
    both_cmd = stream_mod.build_ffmpeg_command(both_targets)
    assert "-flags" in both_cmd and "+global_header" in both_cmd
    assert "-f" in both_cmd and "tee" in both_cmd
    assert both_cmd[-1] == f"[f=flv]{bili_url}|[f=flv]{yt_url}"

    both_redacted = " ".join(
        stream_mod.redact_command(both_cmd, secrets=both_targets.secrets)
    )
    assert yt_key not in both_redacted
    assert "deadbeefcafebabe1234567890" not in both_redacted
    assert (
        "[f=flv]rtmp://live-push.bilivideo.com/live-bvc/***REDACTED***|"
        in both_redacted
    )
    assert (
        "|[f=flv]rtmp://a.rtmp.youtube.com/live2/***REDACTED***" in both_redacted
    )

    # 3. chmod 600 .env file enforcement & CLI --dry-run
    env_file = tmp_path / "stream.env"
    env_file.write_text(
        f'export BILIBILI_RTMP_URL="{bili_base}"\n'
        f"BILIBILI_STREAM_KEY='{bili_key}'\n"
        f"YOUTUBE_STREAM_KEY={yt_key}\n",
        encoding="utf-8",
    )
    if os.name == "posix":
        os.chmod(env_file, 0o644)
        with pytest.raises(PermissionError, match="chmod 600"):
            stream_mod.load_env_file(env_file)
        os.chmod(env_file, 0o600)

    loaded = stream_mod.load_env_file(env_file)
    assert loaded["BILIBILI_RTMP_URL"] == bili_base
    assert loaded["BILIBILI_STREAM_KEY"] == bili_key
    assert loaded["YOUTUBE_STREAM_KEY"] == yt_key

    rc = stream_mod.main(
        [
            "--provider",
            "both",
            "--executor-url",
            "http://192.168.64.2:8765",
            "--env-file",
            str(env_file),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "h264_videotoolbox" in out
    assert "-f tee" in out
    assert yt_key not in out
    assert "deadbeefcafebabe1234567890" not in out
    assert "***REDACTED***" in out

    # 4. FrameGrabber decodes BGExecutor JSON /frame, holds last good frame on hiccup,
    #    and reverts to dark standby frame after standby_after_s
    live_jpeg = make_synthetic_jpeg_frame(width=160, height=90, quality=75, step=3)
    state = {"fail": False}

    def _frame_transport(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/frame"
        assert request.url.params["width"] == "160"
        assert request.url.params["height"] == "90"
        assert request.url.params["quality"] == "82"
        if state["fail"]:
            return httpx.Response(503, json={"error": "restarting"})
        return httpx.Response(
            200,
            json={
                "ok": True,
                "image_b64": base64.b64encode(live_jpeg).decode("ascii"),
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(_frame_transport))
    grabber = stream_mod.FrameGrabber(
        executor_url="http://192.168.64.2:8765",
        width=160,
        height=90,
        quality=82,
        standby_after_s=10.0,
        client=client,
    )
    try:
        # Before first fetch -> dark standby JPEG
        standby = grabber.current_frame()
        assert standby[:2] == b"\xff\xd8"
        assert standby != live_jpeg

        # Successful fetch -> live frame
        fetched = grabber.fetch_once()
        assert fetched == live_jpeg
        assert grabber.current_frame() == live_jpeg

        # Brief hiccup -> holds last good frame
        state["fail"] = True
        assert grabber.fetch_once() is None
        assert grabber.current_frame() == live_jpeg

        # Prolonged outage beyond standby_after_s -> falls back to standby
        assert grabber.current_frame(now=time.monotonic() + 20.0) == standby
    finally:
        grabber.stop()
        client.close()

    assert stream_mod.compute_backoff(1, base_s=2.0, max_s=60.0) == pytest.approx(2.0)
    assert stream_mod.compute_backoff(3, base_s=2.0, max_s=60.0) == pytest.approx(8.0)
    assert stream_mod.compute_backoff(10, base_s=2.0, max_s=60.0) == pytest.approx(60.0)


def test_bg_vm_powerlog_mirror_directory_selection_and_tailer_compat(tmp_path: Path):
    from scripts import bg_vm_powerlog_mirror as mirror_mod

    remote_dir = "/Applications/Hearthstone/Logs"
    probe_stdout = "\n".join(
        [
            f"1700000100 4096 {remote_dir}/Hearthstone_2026_12_19_14_00_00/Power.log",
            f"1700000500 8192 {remote_dir}/Hearthstone_2026_12_19_16_30_00/Power.log",
            f"1700000500 2048 {remote_dir}/Hearthstone_2026_12_19_17_05_00/Power.log",
            # Unsafe / irrelevant paths must be ignored
            f"1700000999 9999 {remote_dir}/../etc/Power.log",
            f"1700000999 9999 {remote_dir}/Hearthstone_2026_12_19_18_00_00/Zone.log",
        ]
    )
    entries = mirror_mod.parse_remote_probe_output(probe_stdout, remote_dir)
    assert len(entries) == 3

    # Tied mtime (1700000500) breaks in favor of newer Hearthstone_<timestamp> dir
    newest = mirror_mod.select_newest_remote_power_log(entries)
    assert newest is not None
    assert newest.subdir_name == "Hearthstone_2026_12_19_17_05_00"
    assert (
        newest.remote_path == f"{remote_dir}/Hearthstone_2026_12_19_17_05_00/Power.log"
    )

    # Directory-name selector also rejects traversal and picks newest timestamp
    picked_dir = mirror_mod.select_newest_hearthstone_dir(
        [
            "Hearthstone_2026_12_19_09_00_00",
            "../Hearthstone_2099_01_01_00_00_00",
            "Hearthstone_2026_12_19_18_15_22",
            "OtherDir",
        ]
    )
    assert picked_dir == "Hearthstone_2026_12_19_18_15_22"

    # Local mirror path preserves <Hearthstone_timestamp>/Power.log structure
    local_logs = tmp_path / "vm-logs"
    local_target = mirror_mod.local_mirror_path_for(local_logs, newest)
    assert local_target == (
        local_logs.resolve() / "Hearthstone_2026_12_19_17_05_00" / "Power.log"
    )

    # Rejects unsafe subdir names
    with pytest.raises(ValueError, match="Unsafe"):
        mirror_mod.local_mirror_path_for(
            local_logs,
            mirror_mod.RemotePowerLogEntry(
                remote_path="/tmp/Power.log",
                subdir_name="../escape",
                mtime=1.0,
                size_bytes=10,
            ),
        )

    # Resume offset: new -> (1, False), existing <= remote -> (size+1, False),
    # shrank remote -> (1, True)
    assert mirror_mod.compute_resume_offset(local_target, remote_size=2048) == (
        1,
        False,
    )
    local_target.parent.mkdir(parents=True, exist_ok=True)
    local_target.write_text("CREATE_GAME\n", encoding="utf-8")
    written_len = local_target.stat().st_size
    assert mirror_mod.compute_resume_offset(local_target, remote_size=2048) == (
        written_len + 1,
        False,
    )
    assert mirror_mod.compute_resume_offset(local_target, remote_size=2) == (1, True)

    # Mirrored subdir structure is directly discovered by discover_latest_power_log
    # and PowerLogTailer, including rotation to a newer Hearthstone_* subdir
    assert discover_latest_power_log(local_logs) == local_target
    tailer = PowerLogTailer(local_logs, from_end=False)
    tailer.poll_once()
    assert tailer.current_log_path() == local_target

    newer_entry = mirror_mod.RemotePowerLogEntry(
        remote_path=f"{remote_dir}/Hearthstone_2026_12_19_18_00_00/Power.log",
        subdir_name="Hearthstone_2026_12_19_18_00_00",
        mtime=1700001000.0,
        size_bytes=128,
    )
    newer_local = mirror_mod.local_mirror_path_for(local_logs, newer_entry)
    newer_local.parent.mkdir(parents=True, exist_ok=True)
    newer_local.write_text("CREATE_GAME\n", encoding="utf-8")
    os.utime(newer_local, (time.time() + 5, time.time() + 5))
    tailer.poll_once()
    assert tailer.current_log_path() == newer_local


def test_stream_bilibili_room_validation_duplex_payload_and_remote_vm_focus_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import sqlite3

    from scripts.run_bg_online_rl import (
        build_arg_parser,
        parse_bilibili_room_id,
        run_online_rl,
    )
    from skydive.duplex import (
        build_duplex_telemetry,
        build_stream_telemetry,
        validate_bilibili_room_id,
    )

    # 1. Strictly numeric Bilibili room ID validation
    assert validate_bilibili_room_id(None) is None
    assert validate_bilibili_room_id("22637261") == "22637261"
    assert validate_bilibili_room_id("  12345  ") == "12345"
    assert parse_bilibili_room_id("987654") == "987654"

    bad_rooms = (
        "",
        "   ",
        "0",
        "-123",
        "abc",
        "123abc",
        "123?foo=1",
        "https://live.bilibili.com/123",
    )
    for bad in bad_rooms:
        with pytest.raises(ValueError):
            validate_bilibili_room_id(bad)

    parser = build_arg_parser()
    ok_args = parser.parse_args(["--stream-bilibili-room", "22637261"])
    assert ok_args.stream_bilibili_room == "22637261"
    with pytest.raises(SystemExit):
        parser.parse_args(["--stream-bilibili-room", "room-abc"])

    # 2. duplex.stream telemetry contract (Bilibili, YouTube, Both)
    bili_stream = build_stream_telemetry(bilibili_room_id="22637261")
    assert bili_stream == {
        "provider": "bilibili",
        "bilibili_room_id": "22637261",
        "youtube_video_id": None,
    }
    yt_stream = build_stream_telemetry(youtube_video_id="dQw4w9WgXcQ")
    assert yt_stream == {
        "provider": "youtube",
        "bilibili_room_id": None,
        "youtube_video_id": "dQw4w9WgXcQ",
    }
    both_stream = build_stream_telemetry(
        bilibili_room_id="22637261", youtube_video_id="dQw4w9WgXcQ"
    )
    assert both_stream == {
        "provider": "bilibili",
        "bilibili_room_id": "22637261",
        "youtube_video_id": "dQw4w9WgXcQ",
    }
    duplex_tel = build_duplex_telemetry(enabled=True, stream=bili_stream)
    assert duplex_tel["stream"] == bili_stream

    # 3. End-to-end bg_agent_status heartbeat carries current_board.duplex.stream
    with _FakeArchon() as fake:
        out_dir = tmp_path / "bili_rl_run"
        run_args = parser.parse_args(
            [
                "--mode",
                "dry-run",
                "--archon-url",
                fake.url,
                "--dry-run-turns",
                "1",
                "--max-matches",
                "1",
                "--stream-bilibili-room",
                "22637261",
                "--stream-youtube-id",
                "ytLive12345",
                "--output",
                str(out_dir),
            ]
        )
        asyncio.run(run_online_rl(run_args))

    with sqlite3.connect(str(out_dir / "battlegrounds.sqlite3")) as conn:
        row = conn.execute(
            "SELECT stream_youtube_id, current_board "
            "FROM bg_agent_status WHERE id = 'primary'"
        ).fetchone()
    assert row is not None
    assert row[0] == "ytLive12345"
    board_payload = json.loads(row[1])
    assert board_payload["duplex"]["stream"] == {
        "provider": "bilibili",
        "bilibili_room_id": "22637261",
        "youtube_video_id": "ytLive12345",
    }

    # 4. Remote VM URL (e.g. http://192.168.64.2:8765) NEVER runs host
    #    `open -a Hearthstone` even when auto_focus_hearthstone=True is passed.
    spawned_cmds: list[tuple[str, ...]] = []

    class _FakeProc:
        returncode = 0

        async def wait(self) -> int:
            return 0

    async def _fake_exec(*args: str, **_kwargs: Any) -> _FakeProc:
        spawned_cmds.append(tuple(args))
        return _FakeProc()

    monkeypatch.setattr("skydive.executor.sys.platform", "darwin")
    monkeypatch.setattr(
        "skydive.executor.get_frontmost_app_name",
        lambda: "Terminal",
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    async def _verify_remote_no_host_focus() -> None:
        def _ok_transport(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True, "interrupted": False})

        remote_ex = VMHttpExecutor(
            "http://192.168.64.2:8765",
            auto_focus_hearthstone=True,
        )
        assert remote_ex.auto_focus_hearthstone is False
        await remote_ex.aclose()
        remote_ex._client = httpx.AsyncClient(
            base_url="http://192.168.64.2:8765",
            transport=httpx.MockTransport(_ok_transport),
        )
        try:
            # Even if mutated directly, _ensure_hearthstone_focused guards remote URL
            remote_ex.auto_focus_hearthstone = True
            res_click = await remote_ex.click(640.0, 360.0)
            res_drag = await remote_ex.drag(100.0, 200.0, 300.0, 400.0)
            assert res_click.ok is True
            assert res_drag.ok is True
            assert spawned_cmds == []
        finally:
            await remote_ex.aclose()

        # Contrast: local 127.0.0.1 VM URL with auto_focus_hearthstone=True focuses
        local_ex = VMHttpExecutor(
            "http://127.0.0.1:8765",
            auto_focus_hearthstone=True,
        )
        assert local_ex.auto_focus_hearthstone is True
        await local_ex.aclose()
        local_ex._client = httpx.AsyncClient(
            base_url="http://127.0.0.1:8765",
            transport=httpx.MockTransport(_ok_transport),
        )
        try:
            res_local = await local_ex.click(640.0, 360.0)
            assert res_local.ok is True
            assert len(spawned_cmds) == 1
            assert spawned_cmds[0][:2] == ("open", "-a")
        finally:
            await local_ex.aclose()

    asyncio.run(_verify_remote_no_host_focus())


def test_bg_vm_executor_server_side_hearthstone_focus_before_click_and_drag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from types import SimpleNamespace

    from scripts import bg_vm_executor as bg_vm

    # 1. activate_hearthstone_sync prioritizes /Applications/Hearthstone/Hearthstone.app
    #    then falls back to /Volumes/workspace/... and `open -a Hearthstone`
    vm_app = tmp_path / "Applications" / "Hearthstone" / "Hearthstone.app"
    vm_app.mkdir(parents=True)
    host_app = tmp_path / "Volumes" / "workspace" / "Hearthstone" / "Hearthstone.app"
    host_app.mkdir(parents=True)

    run_calls: list[list[str]] = []
    frontmost = {"name": "Battle.net"}

    def _fake_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        run_calls.append(list(cmd))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bg_vm.sys, "platform", "darwin")
    monkeypatch.setattr(bg_vm, "get_frontmost_app_name", lambda: frontmost["name"])
    monkeypatch.setattr(bg_vm.subprocess, "run", _fake_run)

    ok_vm = bg_vm.activate_hearthstone_sync(
        app_paths=(str(vm_app), str(host_app)), settle_s=0.0
    )
    assert ok_vm is True
    assert run_calls == [["open", "-a", str(vm_app)]]

    # Fallback to host app path when VM path does not exist
    run_calls.clear()
    ok_host = bg_vm.activate_hearthstone_sync(
        app_paths=(str(tmp_path / "missing.app"), str(host_app)), settle_s=0.0
    )
    assert ok_host is True
    assert run_calls == [["open", "-a", str(host_app)]]

    # Fallback to `open -a Hearthstone` when no bundle paths exist
    run_calls.clear()
    ok_name = bg_vm.activate_hearthstone_sync(
        app_paths=(str(tmp_path / "missing1.app"), str(tmp_path / "missing2.app")),
        settle_s=0.0,
    )
    assert ok_name is True
    assert run_calls == [["open", "-a", "Hearthstone"]]

    # Already frontmost -> skips subprocess
    run_calls.clear()
    frontmost["name"] = "炉石传说"
    assert (
        bg_vm.activate_hearthstone_sync(app_paths=(str(vm_app),), settle_s=0.0) is True
    )
    assert run_calls == []

    # Non-darwin skips cleanly
    monkeypatch.setattr(bg_vm.sys, "platform", "linux")
    frontmost["name"] = "Google Chrome"
    assert (
        bg_vm.activate_hearthstone_sync(app_paths=(str(vm_app),), settle_s=0.0) is False
    )
    assert run_calls == []
    monkeypatch.setattr(bg_vm.sys, "platform", "darwin")

    # 2. PointerBackend activates Hearthstone BEFORE posting /click & /drag events,
    #    throttles to at most once per focus_throttle_s (3s), and is strictly non-fatal
    timeline: list[str] = []

    class _FakeBridge:
        def post(self, event: str, x: float, y: float) -> dict[str, Any]:
            timeline.append(f"post:{event}")
            return {"ok": True}

        def health(self) -> dict[str, Any]:
            return {"accessibility_trusted": True, "screen_recording_ready": True}

        def close(self) -> None:
            return None

    fake_clock = {"t": 100.0}
    monkeypatch.setattr(bg_vm.time, "monotonic", lambda: fake_clock["t"])
    monkeypatch.setattr(
        bg_vm,
        "VM_HEARTHSTONE_APP_PATHS",
        (str(vm_app), str(host_app)),
    )

    def _ordered_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        run_calls.append(list(cmd))
        timeline.append(f"focus:{cmd[-1]}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bg_vm.subprocess, "run", _ordered_run)

    # Verify production default when PYTEST_CURRENT_TEST is unset
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    prod_backend = bg_vm.PointerBackend(
        mock=False,
        native_bridge=_FakeBridge(),  # type: ignore[arg-type]
        focus_throttle_s=3.0,
        focus_settle_s=0.0,
    )
    assert prod_backend.auto_focus_hearthstone is True
    assert bg_vm.PointerBackend(mock=True).auto_focus_hearthstone is False

    # Click while Battle.net covers Hearthstone -> focus runs BEFORE any pointer post
    frontmost["name"] = "Battle.net"
    res1 = prod_backend.click(960.0, 450.0, step_delay_ms=0.0)
    assert res1["ok"] is True
    assert len(run_calls) == 1
    assert run_calls[0] == ["open", "-a", str(vm_app)]
    assert timeline[0] == f"focus:{vm_app}"
    assert "post:down" in timeline

    # Rapid drag 1s later (< 3s throttle) -> does NOT spam `open -a`
    fake_clock["t"] = 101.0
    frontmost["name"] = "Google Chrome"
    res2 = prod_backend.drag(400.0, 300.0, 600.0, 500.0, step_delay_ms=0.0)
    assert res2["ok"] is True
    assert len(run_calls) == 1

    # Drag after 3s throttle window elapses -> focuses Hearthstone again
    fake_clock["t"] = 104.5
    res3 = prod_backend.drag(400.0, 300.0, 600.0, 500.0, step_delay_ms=0.0)
    assert res3["ok"] is True
    assert len(run_calls) == 2

    # When Hearthstone is frontmost -> no `open -a` spawned even past throttle window
    fake_clock["t"] = 110.0
    frontmost["name"] = "Hearthstone"
    res4 = prod_backend.click(960.0, 450.0, step_delay_ms=0.0)
    assert res4["ok"] is True
    assert len(run_calls) == 2

    # Non-fatal when `open -a` raises OSError
    def _failing_run(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("open binary unavailable")

    monkeypatch.setattr(bg_vm.subprocess, "run", _failing_run)
    fake_clock["t"] = 120.0
    frontmost["name"] = "Battle.net"
    res5 = prod_backend.click(960.0, 450.0, step_delay_ms=0.0)
    assert res5["ok"] is True


def test_live_frame_500_resilience_and_episode_error_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import base64
    from types import SimpleNamespace

    from scripts.run_bg_online_rl import build_arg_parser, run_online_rl
    from skydive.duplex import DuplexStreamController
    from skydive.executor import make_synthetic_jpeg_frame

    # 1. Transient /frame 500s do NOT crash DuplexStreamController or _run_live
    frame_calls = {"count": 0}
    valid_jpeg = make_synthetic_jpeg_frame(width=160, height=90, quality=70, step=1)

    def _flaky_frame_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/frame":
            frame_calls["count"] += 1
            if frame_calls["count"] <= 3:
                return httpx.Response(500, json={"error": "window initializing"})
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "width": 160,
                    "height": 90,
                    "image_b64": base64.b64encode(valid_jpeg).decode("ascii"),
                    "window_bounds": {
                        "width": 1280.0,
                        "height": 720.0,
                        "offset_x": 0.0,
                        "offset_y": 0.0,
                    },
                },
            )
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "hearthstone_window": {
                        "width": 1280.0,
                        "height": 720.0,
                        "offset_x": 0.0,
                        "offset_y": 0.0,
                    },
                },
            )
        if request.url.path in ("/click", "/drag", "/interrupt"):
            return httpx.Response(200, json={"ok": True, "interrupted": False})
        return httpx.Response(404, json={"error": "not found"})

    log_file = tmp_path / "Power.log"
    log_file.write_text("", encoding="utf-8")
    tailer = PowerLogTailer(log_file, poll_interval_s=0.01, from_end=False)

    vm_exec = VMHttpExecutor("http://192.168.64.2:8765")
    stop_evt = asyncio.Event()

    class _LobbyThenStopHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            stop_evt.set()
            payload = {
                "id": "chatcmpl-resilience-1",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "mock-vlm",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>On BG lobby, clicking Play.</think>\n"
                                "<screen>BG_LOBBY</screen>\n"
                                "<ui_action>CLICK 0.805 0.795</ui_action>"
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _LobbyThenStopHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    async def _run_flaky_live() -> None:
        await vm_exec.aclose()
        vm_exec._client = httpx.AsyncClient(
            base_url="http://192.168.64.2:8765",
            transport=httpx.MockTransport(_flaky_frame_transport),
        )
        try:
            ctrl = DuplexStreamController(
                vm_exec,
                tailer=tailer,
                capture_hz=40.0,
            )
            # First direct ensure_latest_frame hits HTTP 500 -> returns None, no crash
            assert await ctrl.ensure_latest_frame() is None
            assert ctrl.consecutive_frame_failures == 1

            agent = BattlegroundsAgent(
                executor=vm_exec,
                tailer=tailer,
                duplex_enabled=True,
                duplex_controller=ctrl,
                visual_ui_grounding=True,
                action_settle_s=0.02,
                frame_failure_relaunch_threshold=10,
                missing_window_relaunch_s=0.0,
            )
            rewards = await agent.run(
                {"mode": "vm", "stop_event": stop_evt},
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="test-key",
            )
            assert isinstance(rewards, dict)
            assert frame_calls["count"] >= 4
            assert stop_evt.is_set()
        finally:
            await vm_exec.aclose()

    try:
        asyncio.run(_run_flaky_live())
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)

    # 2. run_online_rl catches unexpected agent.run exceptions in live/vm mode,
    #    discards the failed attempt's recorded decisions in archon and retries
    #    cleanly on the next match instead of crashing the 7x24 daemon.
    ep_attempts = {"n": 0}

    class _FlakyEpisodeAgent:
        def __init__(self, **kwargs: Any):
            self.temperature = kwargs["temperature"]
            self.policy_response_ids: list[str] = []
            self.last_match_summary: Any = None
            self.policy_version = kwargs["policy_version"]
            self.training_step = kwargs["training_step"]

        async def run(self, _data: dict[str, Any], **kw: Any) -> dict[str, float]:
            ep_attempts["n"] += 1
            self.policy_response_ids = []
            self.last_match_summary = None
            resp = await kw["http_client"].post(
                f"{kw['base_url']}/chat/completions",
                json={
                    "model": "default",
                    "messages": [{"role": "user", "content": "[0] END_TURN"}],
                    "temperature": self.temperature,
                },
            )
            rid = resp.json()["id"]
            self.policy_response_ids.append(rid)
            if ep_attempts["n"] == 1:
                raise RuntimeError("transient 500 during VM startup")
            self.last_match_summary = SimpleNamespace(
                placement=3,
                step_turns=[1],
                response_ids=[rid],
            )
            return {rid: 0.5}

    monkeypatch.setattr(
        "scripts.run_bg_online_rl.BattlegroundsAgent", _FlakyEpisodeAgent
    )

    parser = build_arg_parser()
    with _FakeArchon() as fake:
        run_args = parser.parse_args(
            [
                "--mode",
                "vm",
                "--power-log",
                str(log_file),
                "--archon-url",
                fake.url,
                "--max-matches",
                "1",
                "--output",
                str(tmp_path / "resilient_out"),
            ]
        )
        run_args.live_error_retry_s = 0.01
        summary = asyncio.run(run_online_rl(run_args))
        assert ep_attempts["n"] == 2
        assert summary["match_attempts"] == 2
        assert summary["matches_completed"] == 1
        assert len(summary["training_steps"]) == 1
        first_id, second_id = (c["id"] for c in fake.chat)
        assert fake.discarded_ids() == [first_id]
        assert [e["id"] for e in fake.submissions[0]["episodes"]] == [second_id]
        assert fake.open == set()


def test_launch_hearthstone_endpoint_and_disconnect_popup_auto_relaunch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from types import SimpleNamespace

    from scripts import bg_vm_executor as bg_vm
    from skydive.duplex import (
        VALID_UI_SCREENS,
        DuplexStreamController,
        apply_lobby_safety_guardrail,
        parse_ui_action,
    )

    # 1. DISCONNECT_POPUP screen parsing & safety guardrail
    assert "DISCONNECT_POPUP" in VALID_UI_SCREENS
    parsed_disc = parse_ui_action(
        "<think>游戏连接中断 / Closed popup shown.</think>\n"
        "<screen>DISCONNECT_POPUP</screen>\n"
        "<ui_action>CLICK 0.50 0.55</ui_action>"
    )
    assert parsed_disc.screen == "DISCONNECT_POPUP"
    guarded_disc = apply_lobby_safety_guardrail(parsed_disc, phase="lobby")
    assert guarded_disc.screen == "DISCONNECT_POPUP"
    assert guarded_disc.kind == "wait"
    assert guarded_disc.guardrail_applied is True

    alias_disc = parse_ui_action(
        "<think>Server closed dialog.</think>\n"
        "<screen>CLOSED</screen>\n"
        "<ui_action>WAIT</ui_action>"
    )
    assert alias_disc.screen == "DISCONNECT_POPUP"

    # 2. POST /launch-hearthstone on bg_vm_executor.py (force_restart=False & True)
    fake_bnet = tmp_path / "Battle.net"
    fake_bnet.write_text("#!/bin/sh\n", encoding="utf-8")

    run_cmds: list[list[str]] = []
    popen_cmds: list[list[str]] = []
    hs_running = {"value": False}

    def _fake_subproc_run(cmd: list[str], **_kw: Any) -> SimpleNamespace:
        run_cmds.append(list(cmd))
        return SimpleNamespace(returncode=0)

    def _fake_popen(cmd: list[str], **_kw: Any) -> SimpleNamespace:
        popen_cmds.append(list(cmd))
        return SimpleNamespace(pid=4242)

    monkeypatch.setattr(bg_vm, "BATTLE_NET_BIN_PATHS", (str(fake_bnet),))
    monkeypatch.setattr(bg_vm, "is_hearthstone_running", lambda: hs_running["value"])
    monkeypatch.setattr(bg_vm.subprocess, "run", _fake_subproc_run)
    monkeypatch.setattr(bg_vm.subprocess, "Popen", _fake_popen)

    backend = bg_vm.PointerBackend(
        mock=False,
        native_bridge=SimpleNamespace(  # type: ignore[arg-type]
            post=lambda *_a: {"ok": True},
            health=lambda: {"accessibility_trusted": True},
            close=lambda: None,
        ),
        restart_wait_s=0.0,
        focus_settle_s=0.0,
    )
    srv = bg_vm.VMExecutorHTTPServer(("127.0.0.1", 0), token="tok123", backend=backend)
    port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()

    async def _call_launch_endpoint() -> None:
        ex = VMHttpExecutor(f"http://127.0.0.1:{port}", token="tok123")
        try:
            # Not running -> spawns Battle.net --exec=launch WTCG without pkill
            ok1 = await ex.launch_hearthstone(force_restart=False)
            assert ok1 is True
            assert run_cmds == []
            assert popen_cmds == [[str(fake_bnet), "--exec=launch WTCG"]]

            # force_restart=True -> pkill -x Hearthstone + spawns Battle.net launcher
            ok2 = await ex.launch_hearthstone(force_restart=True)
            assert ok2 is True
            assert run_cmds == [["pkill", "-x", "Hearthstone"]]
            assert len(popen_cmds) == 2
        finally:
            await ex.aclose()

    try:
        asyncio.run(_call_launch_endpoint())
    finally:
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)

    # 3. BattlegroundsAgent._run_live triggers force_restart=True on DISCONNECT_POPUP
    #    and throttles repeat relaunches within 90s
    disconnect_calls = {"n": 0}
    stop_evt = asyncio.Event()

    class _DisconnectVLMHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            disconnect_calls["n"] += 1
            if disconnect_calls["n"] >= 2:
                stop_evt.set()
            payload = {
                "id": f"chatcmpl-disc-{disconnect_calls['n']}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "mock-vlm",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>关闭: 游戏连接中断 dialog visible.</think>\n"
                                "<screen>DISCONNECT_POPUP</screen>\n"
                                "<ui_action>WAIT</ui_action>"
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    vlm_srv = ThreadingHTTPServer(("127.0.0.1", 0), _DisconnectVLMHandler)
    vlm_port = vlm_srv.server_address[1]
    vlm_thread = threading.Thread(target=vlm_srv.serve_forever, daemon=True)
    vlm_thread.start()

    log_file = tmp_path / "disc_Power.log"
    log_file.write_text("", encoding="utf-8")
    tailer = PowerLogTailer(log_file, poll_interval_s=0.01, from_end=False)
    dry_exec = DryRunExecutor()
    ctrl = DuplexStreamController(dry_exec, tailer=tailer, capture_hz=40.0)
    agent = BattlegroundsAgent(
        executor=dry_exec,
        tailer=tailer,
        duplex_enabled=True,
        duplex_controller=ctrl,
        visual_ui_grounding=True,
        action_settle_s=0.02,
        relaunch_throttle_s=90.0,
        relaunch_wait_s=0.0,
        missing_window_relaunch_s=0.0,
    )
    try:
        asyncio.run(
            agent.run(
                {"mode": "vm", "stop_event": stop_evt},
                base_url=f"http://127.0.0.1:{vlm_port}/v1",
                api_key="test-key",
            )
        )
    finally:
        vlm_srv.shutdown()
        vlm_srv.server_close()
        vlm_thread.join(timeout=2.0)

    # Two DISCONNECT_POPUP frames within 90s -> relaunched exactly once (throttled!)
    assert disconnect_calls["n"] >= 2
    assert dry_exec.launch_history == [True]

    # 4. 5 consecutive /frame failures while idle triggers launch_hearthstone(False)
    fail_stop = asyncio.Event()
    fail_launches: list[bool] = []

    class _NoFrameExecutor(DryRunExecutor):
        async def capture_frame(
            self, width: int = 640, height: int = 360, quality: int = 70
        ) -> Any:
            return None

        async def launch_hearthstone(self, *, force_restart: bool = False) -> bool:
            fail_launches.append(bool(force_restart))
            fail_stop.set()
            return True

    nf_exec = _NoFrameExecutor()
    nf_tailer = PowerLogTailer(log_file, poll_interval_s=0.01, from_end=False)
    nf_ctrl = DuplexStreamController(nf_exec, tailer=nf_tailer, capture_hz=20.0)
    nf_agent = BattlegroundsAgent(
        executor=nf_exec,
        tailer=nf_tailer,
        duplex_enabled=True,
        duplex_controller=nf_ctrl,
        visual_ui_grounding=True,
        action_settle_s=0.01,
        relaunch_throttle_s=90.0,
        relaunch_wait_s=0.0,
        missing_window_relaunch_s=0.0,
        frame_failure_relaunch_threshold=5,
    )
    asyncio.run(
        nf_agent.run(
            {"mode": "vm", "stop_event": fail_stop},
            base_url="http://127.0.0.1:9/v1",
            api_key="test-key",
        )
    )
    assert fail_launches == [False]


def test_bg_vm_powerlog_mirror_clean_find_probe_without_powerlog(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    import logging
    import shutil
    import subprocess

    from scripts import bg_vm_powerlog_mirror as mirror_mod

    shell_bin = shutil.which("zsh") or shutil.which("sh")
    assert shell_bin is not None

    # 1. Missing directory -> exit 0, empty stdout, zero "no matches found" stderr
    missing_dir = tmp_path / "does_not_exist"
    probe_missing = mirror_mod.build_remote_probe_command(str(missing_dir))
    assert "find " in probe_missing
    res_missing = subprocess.run(
        [shell_bin, "-c", probe_missing],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing.returncode == 0
    assert res_missing.stdout.strip() == ""
    assert "no matches found" not in res_missing.stderr.lower()

    # 2. Existing Logs dir with NO Power.log yet -> exit 0, empty stdout, no zsh error
    empty_logs = tmp_path / "Logs"
    (empty_logs / "Hearthstone_2026_12_19_22_00_00").mkdir(parents=True)
    probe_empty = mirror_mod.build_remote_probe_command(str(empty_logs))
    res_empty = subprocess.run(
        [shell_bin, "-c", probe_empty],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_empty.returncode == 0
    assert res_empty.stdout.strip() == ""
    assert "no matches found" not in res_empty.stderr.lower()
    assert mirror_mod.parse_remote_probe_output(res_empty.stdout, str(empty_logs)) == []

    # 3. Once Match 1 creates Power.log, find probe returns it cleanly
    power_log = empty_logs / "Hearthstone_2026_12_19_22_00_00" / "Power.log"
    power_log.write_text("CREATE_GAME\n", encoding="utf-8")
    res_found = subprocess.run(
        [shell_bin, "-c", probe_empty],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_found.returncode == 0
    entries = mirror_mod.parse_remote_probe_output(res_found.stdout, str(empty_logs))
    assert len(entries) == 1
    assert entries[0].subdir_name == "Hearthstone_2026_12_19_22_00_00"

    # 4. Daemon logs INFO once (no spam) while polling cleanly with no Power.log yet
    daemon = mirror_mod.PowerLogMirrorDaemon(
        ssh_target="x@192.168.64.2",
        remote_logs_dir=str(empty_logs),
        local_logs_dir=tmp_path / "mirror-local",
        scan_interval_s=0.5,
    )
    stop_evt = threading.Event()
    probes = {"count": 0}

    def _empty_probe() -> Any:
        probes["count"] += 1
        if probes["count"] >= 3:
            stop_evt.set()
        return None

    daemon.probe_newest = _empty_probe  # type: ignore[method-assign]
    daemon.scan_interval_s = 0.01
    with caplog.at_level(logging.INFO, logger="bg_vm_powerlog_mirror"):
        rc = daemon.run_forever(stop_event=stop_evt)
    assert rc == 0
    assert probes["count"] == 3
    waiting_msgs = [
        rec.message
        for rec in caplog.records
        if "No Power.log found yet" in rec.message
    ]
    assert len(waiting_msgs) == 1


def test_game_over_popup_stuck_loop_rotates_all_five_safe_targets_including_main_menu():
    from skydive.duplex import (
        BATTLEGROUNDS_MENU_COORDS,
        BG_LOBBY_PLAY_COORDS,
        POPUP_DISMISS_COORDS,
        SAFE_BACK_COORDS,
        TUTORIAL_OK_COORDS,
        DuplexStreamController,
        apply_lobby_safety_guardrail,
        parse_ui_action,
    )

    # 1. Deterministic MAIN_MENU classification still targets (0.50, 0.375)
    main_menu_action = apply_lobby_safety_guardrail(
        parse_ui_action(
            "<think>On Hearthstone main menu.</think>\n"
            "<screen>MAIN_MENU</screen>\n"
            "<ui_action>CLICK 0.48 0.35</ui_action>"
        ),
        phase="lobby",
    )
    assert (main_menu_action.x1, main_menu_action.y1) == BATTLEGROUNDS_MENU_COORDS
    assert main_menu_action.screen == "MAIN_MENU"

    # 2. Misclassified GAME_OVER stuck-loop on relaunched MAIN_MENU cycles through
    #    all 5 safe unstuck targets in exact order, including (0.50, 0.375)
    ctrl = DuplexStreamController(DryRunExecutor(), stuck_click_threshold=3)
    raw_game_over = apply_lobby_safety_guardrail(
        parse_ui_action(
            "<think>Misclassified relaunched MAIN_MENU as GAME_OVER.</think>\n"
            "<screen>GAME_OVER</screen>\n"
            "<ui_action>CLICK 0.20 0.50</ui_action>"
        ),
        phase="lobby",
    )

    recovery_coords: list[tuple[float, float]] = []
    recovery_screens: list[str | None] = []
    for _ in range(15):
        out_action, triggered = ctrl._apply_stuck_click_safeguard(
            raw_game_over, frame_diff=0.0
        )
        if triggered:
            assert out_action.x1 is not None and out_action.y1 is not None
            recovery_coords.append((out_action.x1, out_action.y1))
            recovery_screens.append(out_action.screen)

    assert recovery_coords == [
        BG_LOBBY_PLAY_COORDS,
        BATTLEGROUNDS_MENU_COORDS,
        TUTORIAL_OK_COORDS,
        POPUP_DISMISS_COORDS,
        SAFE_BACK_COORDS,
    ]
    assert BATTLEGROUNDS_MENU_COORDS in recovery_coords
    assert recovery_screens == [
        "BG_LOBBY",
        "MAIN_MENU",
        "TUTORIAL_POPUP",
        "POPUP",
        "COLLECTION_OR_OTHER",
    ]

    # 3. POPUP and TUTORIAL_POPUP stuck-loops also visit (0.50, 0.375) while
    #    skipping their own already-stuck coordinate
    for screen_name, own_coords in (
        ("POPUP", POPUP_DISMISS_COORDS),
        ("TUTORIAL_POPUP", TUTORIAL_OK_COORDS),
    ):
        ctrl2 = DuplexStreamController(DryRunExecutor(), stuck_click_threshold=2)
        stuck_action = apply_lobby_safety_guardrail(
            parse_ui_action(
                f"<think>Stuck on {screen_name}.</think>\n"
                f"<screen>{screen_name}</screen>\n"
                f"<ui_action>CLICK {own_coords[0]:.2f} {own_coords[1]:.2f}</ui_action>"
            ),
            phase="lobby",
        )
        seen: list[tuple[float, float]] = []
        for _ in range(8):
            out_action, triggered = ctrl2._apply_stuck_click_safeguard(
                stuck_action, frame_diff=0.0
            )
            if triggered:
                assert out_action.x1 is not None and out_action.y1 is not None
                seen.append((out_action.x1, out_action.y1))
        assert BATTLEGROUNDS_MENU_COORDS in seen
        assert own_coords not in seen


def test_sft_dataset_recorder_multimodal_staging_backfill_and_text_fallback(
    tmp_path: Path,
) -> None:
    """Verify multimodal staging, JPEG save, text fallback, backfill, and I/O safety."""
    from skydive.dataset import (
        DATASET_SCHEMA_VERSION,
        BattlegroundsSFTDatasetRecorder,
        read_jsonl_records,
    )
    from skydive.executor import make_synthetic_jpeg_frame

    dataset_dir = tmp_path / "sft_dataset"
    recorder = BattlegroundsSFTDatasetRecorder(
        dataset_dir,
        model_name="mlx-community/Qwen3-VL-4B-Instruct-4bit",
        mode="vm",
        duplex=True,
        run_id="run-unit-001",
        adapter_path="/tmp/adapter-v1.safetensors",
    )

    jpeg_t1 = make_synthetic_jpeg_frame(width=64, height=36, step=11)
    rec1 = recorder.record_turn(
        match_id="bg-match-01",
        turn=1,
        step_in_match=0,
        system_prompt="You are a BG agent.",
        user_prompt="Turn 1 | Gold 3/3\nActions:\n[0] BUY Alleycat",
        raw_response="<think>Take economy.</think>\n<action>0</action>",
        think_text="Take economy.",
        action={"id": 0, "type": "BUY", "label": "BUY Alleycat", "params": {}},
        valid_action=True,
        phase="recruiting",
        hero="The Lich King",
        board_state={"turn": 1, "gold": 3, "board": []},
        policy_version="v1",
        image_bytes=jpeg_t1,
    )
    assert rec1 is not None
    assert rec1["id"] == "bg-match-01:t1:s0"
    assert rec1["images"] == ["images/bg-match-01/t01_s0000.jpg"]
    assert (dataset_dir / "images/bg-match-01/t01_s0000.jpg").read_bytes() == jpeg_t1
    assert rec1["messages"][1]["content"] == [
        {"type": "image", "image": "images/bg-match-01/t01_s0000.jpg"},
        {"type": "text", "text": "Turn 1 | Gold 3/3\nActions:\n[0] BUY Alleycat"},
    ]
    assert rec1["placement"] is None
    assert rec1["is_top4"] is None
    assert rec1["turn_reward"] is None
    assert rec1["match_final_reward"] is None

    # Turn 2: text-only fallback (no image_bytes) + invalid action
    rec2 = recorder.record_turn(
        match_id="bg-match-01",
        turn=2,
        step_in_match=1,
        system_prompt="You are a BG agent.",
        user_prompt="Turn 2 | Gold 4/4\nActions:\n[0] END_TURN",
        raw_response="<think>Oops invalid.</think>\n<action>99</action>",
        think_text="Oops invalid.",
        action={"id": 0, "type": "END_TURN", "label": "END_TURN", "params": {}},
        valid_action=False,
        phase="recruiting",
        hero="The Lich King",
        board_state={"turn": 2, "gold": 4, "board": []},
        policy_version="v1",
        image_bytes=None,
    )
    assert rec2 is not None
    assert rec2["images"] == []
    assert isinstance(rec2["messages"][1]["content"], str)
    assert rec2["messages"][1]["content"].startswith("Turn 2 | Gold 4/4")

    # Crash-safe live staging file exists immediately before finalize
    live_path = dataset_dir / "episodes_live" / "bg-match-01.jsonl"
    assert live_path.is_file()
    assert len(read_jsonl_records(live_path)) == 2

    # Finalize match: backfills placement, is_top4, turn_reward, match_final_reward
    ep = recorder.finalize_match(
        match_id="bg-match-01",
        started_at="2026-12-19T10:00:00+00:00",
        ended_at="2026-12-19T10:15:00+00:00",
        hero="The Lich King",
        placement=2,
        final_turn=2,
        final_reward=0.75,
        turn_rewards={0: 0.65, 1: 0.25},
        policy_version="v1",
    )
    assert ep is not None
    assert ep["match_id"] == "bg-match-01"
    assert ep["run_id"] == "run-unit-001"
    assert ep["placement"] == 2
    assert ep["is_top4"] is True
    assert ep["turns_count"] == 2
    assert ep["valid_actions_count"] == 1
    assert abs(ep["avg_reward"] - 0.45) < 1e-6
    assert ep["final_reward"] == 0.75
    assert ep["dataset_schema_version"] == DATASET_SCHEMA_VERSION
    assert not live_path.exists()

    sft_turns = read_jsonl_records(dataset_dir / "sft_turns.jsonl")
    assert len(sft_turns) == 2
    assert [t["placement"] for t in sft_turns] == [2, 2]
    assert [t["is_top4"] for t in sft_turns] == [True, True]
    assert [t["match_final_reward"] for t in sft_turns] == [0.75, 0.75]
    assert [t["turn_reward"] for t in sft_turns] == [0.65, 0.25]
    assert sft_turns[0]["images"] == ["images/bg-match-01/t01_s0000.jpg"]
    assert sft_turns[1]["images"] == []

    episodes = read_jsonl_records(dataset_dir / "episodes.jsonl")
    assert len(episodes) == 1
    assert episodes[0]["match_id"] == "bg-match-01"

    # Non-fatal I/O failure: unwritable path (file blocking directory) must not crash
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("occupied", encoding="utf-8")
    broken = BattlegroundsSFTDatasetRecorder(blocker / "child_ds")
    assert (
        broken.record_turn(
            match_id="bg-fail",
            turn=1,
            step_in_match=0,
            system_prompt="s",
            user_prompt="u",
            raw_response="a",
            think_text="t",
            action={},
            valid_action=True,
            phase="recruiting",
        )
        is None
    )
    assert (
        broken.finalize_match(
            match_id="bg-fail",
            started_at="2026-12-19T10:00:00+00:00",
            placement=4,
        )
        is None
    )


def test_sft_dataset_agent_records_only_gameplay_not_lobby_ui(
    tmp_path: Path,
) -> None:
    """Verify BattlegroundsAgent records gameplay turns (not lobby UI grounding)."""
    from skydive.dataset import (
        BattlegroundsSFTDatasetRecorder,
        read_jsonl_records,
    )
    from skydive.duplex import (
        DuplexStreamController,
        ParsedUIAction,
    )

    dataset_dir = tmp_path / "agent_sft_ds"
    recorder = BattlegroundsSFTDatasetRecorder(
        dataset_dir,
        model_name="mock-vlm",
        mode="dry-run",
        duplex=True,
        run_id="run-agent-test",
    )

    srv, _thread, mock_url = _start_mock_openai()
    try:
        agent = BattlegroundsAgent(
            executor=DryRunExecutor(),
            dataset_recorder=recorder,
            model_name="mock-vlm",
            policy_version="v2",
            adapter_path=str(tmp_path / "adapter.safetensors"),
            attach_frames=True,
            duplex_enabled=True,
        )
        rewards = asyncio.run(
            agent.run(
                {"mode": "dry-run", "seed": 7, "max_turns": 2},
                base_url=mock_url,
                api_key="test-key",
            )
        )
        assert rewards
    finally:
        srv.shutdown()
        srv.server_close()

    turns = read_jsonl_records(dataset_dir / "sft_turns.jsonl")
    episodes = read_jsonl_records(dataset_dir / "episodes.jsonl")
    assert len(episodes) == 1
    assert len(turns) == episodes[0]["turns_count"] >= 2
    assert all(t["policy_version"] == "v2" for t in turns)
    assert all(t["placement"] == episodes[0]["placement"] for t in turns)
    assert all(t["turn_reward"] is not None for t in turns)
    assert all(len(t["images"]) == 1 for t in turns)
    for t in turns:
        img_file = dataset_dir / t["images"][0]
        assert img_file.is_file() and img_file.stat().st_size > 0
    assert list((dataset_dir / "episodes_live").glob("*.jsonl")) == []

    # Live path: lobby visual UI grounding must NOT pollute sft_turns.jsonl
    live_ds = tmp_path / "live_sft_ds"
    live_recorder = BattlegroundsSFTDatasetRecorder(
        live_ds, model_name="mock-vlm", mode="vm", duplex=True
    )
    power_log = tmp_path / "lobby_then_match_Power.log"
    power_log.write_text("", encoding="utf-8")
    tailer = PowerLogTailer(power_log, from_end=False, poll_interval_s=0.01)

    ui_calls = {"n": 0}

    class _MockDuplexController(DuplexStreamController):
        async def step_visual_ui_grounding(
            self, *args: Any, **kwargs: Any
        ) -> dict[str, Any]:
            ui_calls["n"] += 1
            if ui_calls["n"] == 1:
                # Simulate clicking Play -> Hearthstone enters recruiting phase
                with power_log.open("a", encoding="utf-8") as fh:
                    fh.write(REALISTIC_POWER_LOG + "\n")
            return {
                "ok": True,
                "screen": "BG_LOBBY",
                "think_text": "Clicking Play in lobby.",
                "parsed": ParsedUIAction(
                    kind="click",
                    x1=0.805,
                    y1=0.795,
                    valid=True,
                    screen="BG_LOBBY",
                ),
            }

    class _FinishAfterFirstActionExecutor(DryRunExecutor):
        def __init__(self) -> None:
            super().__init__()
            self._ended = False

        async def execute_action(self, action: Any, state: Any) -> Any:
            res = await super().execute_action(action, state)
            if not self._ended:
                self._ended = True
                with power_log.open("a", encoding="utf-8") as fh:
                    fh.write("\n" + REALISTIC_POWER_LOG_PHASE2 + "\n")
            return res

    executor = _FinishAfterFirstActionExecutor()
    ctrl = _MockDuplexController(executor, tailer=tailer, capture_hz=10.0)
    srv2, _thread2, mock_url2 = _start_mock_openai()
    try:
        live_agent = BattlegroundsAgent(
            executor=executor,
            tailer=tailer,
            dataset_recorder=live_recorder,
            model_name="mock-vlm",
            policy_version="v3",
            action_settle_s=0.01,
            duplex_enabled=True,
            attach_frames=True,
            visual_ui_grounding=True,
            duplex_controller=ctrl,
        )
        asyncio.run(
            live_agent.run(
                {"mode": "vm"},
                base_url=mock_url2,
                api_key="test-key",
            )
        )
    finally:
        srv2.shutdown()
        srv2.server_close()

    assert ui_calls["n"] >= 1
    live_turns = read_jsonl_records(live_ds / "sft_turns.jsonl")
    assert len(live_turns) >= 1
    # Every recorded turn must be an actual gameplay phase, never lobby/menu UI click
    assert all(t["phase"] in ("recruiting", "hero_select") for t in live_turns)
    assert all("BG_LOBBY" not in t["raw_response"] for t in live_turns)


def test_sft_dataset_exporter_filtering_match_split_and_formats(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify stats, incomplete recovery, filters, match split, and 3 formats."""
    from scripts.export_bg_sft_dataset import (
        compute_dataset_stats,
        export_dataset,
        split_turns_by_match,
    )
    from scripts.export_bg_sft_dataset import (
        main as export_main,
    )
    from skydive.dataset import (
        BattlegroundsSFTDatasetRecorder,
        read_jsonl_records,
    )
    from skydive.executor import make_synthetic_jpeg_frame

    ds_dir = tmp_path / "export_src"
    rec = BattlegroundsSFTDatasetRecorder(
        ds_dir, model_name="qwen3-vl-4b", mode="vm", duplex=True, run_id="run-exp"
    )
    jpg = make_synthetic_jpeg_frame(width=64, height=36, step=3)

    # 6 finalized matches across placements 1..8 and versions v0..v2
    match_specs = [
        ("m1", 1, "v0", 0.9, True, True),
        ("m2", 2, "v1", 0.7, True, True),
        ("m3", 3, "v1", 0.5, True, False),
        ("m4", 4, "v2", 0.3, True, True),
        ("m5", 6, "v2", -0.3, True, True),
        ("m6", 8, "v2", -0.9, False, False),
    ]
    for mid, place, pv, rew, valid_second, with_img in match_specs:
        for step_idx in range(3):
            is_valid = True if step_idx == 0 else valid_second
            rec.record_turn(
                match_id=mid,
                turn=step_idx + 1,
                step_in_match=step_idx,
                system_prompt="SYS_BG",
                user_prompt=f"State {mid} turn {step_idx + 1}",
                raw_response=(
                    f"<think>Plan {mid} s{step_idx}</think>\n<action>0</action>"
                ),
                think_text=f"Plan {mid} s{step_idx}",
                action={"id": 0, "type": "BUY", "label": "BUY"},
                valid_action=is_valid,
                phase="recruiting",
                hero="Millhouse",
                board_state={"turn": step_idx + 1},
                policy_version=pv,
                image_bytes=jpg if with_img else None,
            )
        rec.finalize_match(
            match_id=mid,
            started_at="2026-12-19T10:00:00+00:00",
            ended_at="2026-12-19T10:10:00+00:00",
            hero="Millhouse",
            placement=place,
            final_turn=3,
            final_reward=rew,
            turn_rewards={0: rew, 1: rew - 0.1, 2: rew + 0.05},
            policy_version=pv,
        )

    # Plus 1 crashed/incomplete match left in episodes_live/
    rec.record_turn(
        match_id="m_live_crash",
        turn=1,
        step_in_match=0,
        system_prompt="SYS_BG",
        user_prompt="Crashed state",
        raw_response="<think>Before crash</think>\n<action>0</action>",
        think_text="Before crash",
        action={"id": 0, "type": "BUY", "label": "BUY"},
        valid_action=True,
        phase="recruiting",
        hero="Yogg",
        board_state={"turn": 1},
        policy_version="v2",
        image_bytes=jpg,
    )

    # 1. Stats (default finalized-only vs --include-incomplete)
    stats = compute_dataset_stats(ds_dir, include_incomplete=False)
    assert stats["matches_finalized"] == 6
    assert stats["matches_incomplete"] == 1
    assert stats["matches_total"] == 6
    assert stats["top4_count"] == 4
    assert abs(stats["top4_rate"] - (4 / 6)) < 1e-5
    assert stats["total_turns"] == 18
    assert stats["valid_actions_count"] == 16
    assert stats["image_files_count"] == 13  # 4 multimodal matches * 3 + 1 live crash
    assert stats["policy_version_distribution"] == {"v0": 3, "v1": 6, "v2": 9}
    assert stats["disk_size_bytes"] > 0

    stats_inc = compute_dataset_stats(ds_dir, include_incomplete=True)
    assert stats_inc["matches_total"] == 7
    assert stats_inc["total_turns"] == 19
    assert stats_inc["recovered_incomplete_turns"] == 1

    # 2. CLI --stats output contains key metrics
    rc = export_main(["--dataset-dir", str(ds_dir), "--stats"])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Matches: 6" in stdout
    assert "Top-4:   4/6" in stdout
    assert "Policy versions (turns): v0=3, v1=6, v2=9" in stdout

    # 3. Export Top-4 + valid-only + min-reward + match-level split in OpenAI format
    out_openai = tmp_path / "exp_openai"
    res_openai = export_dataset(
        dataset_dir=ds_dir,
        output_dir=out_openai,
        fmt="openai",
        max_placement=4,
        min_reward=0.25,
        valid_only=True,
        val_ratio=0.25,
        seed=123,
    )
    train_openai = read_jsonl_records(out_openai / "train.jsonl")
    val_openai = read_jsonl_records(out_openai / "val.jsonl")
    assert res_openai["train_turns"] == len(train_openai)
    assert res_openai["val_turns"] == len(val_openai)
    assert len(train_openai) > 0 and len(val_openai) > 0

    # Strict match-level split: zero overlap of match_ids between train and val
    train_mids = {r["match_id"] for r in train_openai}
    val_mids = {r["match_id"] for r in val_openai}
    assert train_mids.isdisjoint(val_mids)
    assert train_mids | val_mids <= {"m1", "m2", "m3", "m4"}
    for row in train_openai + val_openai:
        assert row["placement"] <= 4
        assert row["turn_reward"] >= 0.25
        assert row["valid_action"] is True
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        if row["images"]:
            assert isinstance(row["messages"][1]["content"], list)
            assert row["messages"][1]["content"][0] == {
                "type": "image",
                "image": row["images"][0],
            }
        else:
            assert isinstance(row["messages"][1]["content"], str)

    info_openai = json.loads((out_openai / "dataset_info.json").read_text("utf-8"))
    assert info_openai["battlegrounds_sft_train"]["file_name"] == "train.jsonl"
    assert info_openai["battlegrounds_sft_train"]["formatting"] == "openai"
    assert info_openai["battlegrounds_sft_val"]["file_name"] == "val.jsonl"

    # 4. ShareGPT format + --include-incomplete recovery
    out_sg = tmp_path / "exp_sharegpt"
    rc_sg = export_main(
        [
            "--dataset-dir",
            str(ds_dir),
            "--include-incomplete",
            "--valid-only",
            "--format",
            "sharegpt",
            "--val-ratio",
            "0.2",
            "--output-dir",
            str(out_sg),
        ]
    )
    assert rc_sg == 0
    _ = capsys.readouterr()
    sg_rows = read_jsonl_records(out_sg / "train.jsonl") + read_jsonl_records(
        out_sg / "val.jsonl"
    )
    assert any(r["match_id"] == "m_live_crash" for r in sg_rows)
    mm_sg = next(r for r in sg_rows if r["images"])
    assert mm_sg["system"] == "SYS_BG"
    assert mm_sg["conversations"][0]["from"] == "human"
    assert mm_sg["conversations"][0]["value"].startswith("<image>\n")
    assert mm_sg["conversations"][1]["from"] == "gpt"
    txt_sg = next(r for r in sg_rows if not r["images"])
    assert not txt_sg["conversations"][0]["value"].startswith("<image>")

    info_sg = json.loads((out_sg / "dataset_info.json").read_text("utf-8"))
    assert info_sg["battlegrounds_sft_train"]["formatting"] == "sharegpt"
    assert info_sg["battlegrounds_sft_train"]["columns"]["messages"] == "conversations"

    # 5. TRL format
    out_trl = tmp_path / "exp_trl"
    export_dataset(
        dataset_dir=ds_dir,
        output_dir=out_trl,
        fmt="trl",
        max_placement=4,
        val_ratio=0.0,
    )
    trl_rows = read_jsonl_records(out_trl / "train.jsonl")
    assert read_jsonl_records(out_trl / "val.jsonl") == []
    mm_trl = next(r for r in trl_rows if r["images"])
    assert mm_trl["messages"][1]["content"][0] == {"type": "image"}
    assert mm_trl["messages"][1]["content"][1]["type"] == "text"

    # 6. Single-match split never leaks across train/val
    single_turns = [r for r in trl_rows if r["match_id"] == "m1"]
    tr_s, va_s = split_turns_by_match(single_turns, val_ratio=0.5)
    assert len(tr_s) == len(single_turns) and va_s == []


def test_disconnect_prompt_and_stuck_recovery_force_restart_deadman(
    tmp_path: Path,
) -> None:
    """Verify reconnect prompt, 5-target force_restart deadman, and diff reset."""
    from types import SimpleNamespace

    from skydive.duplex import (
        VISUAL_UI_SYSTEM_PROMPT,
        DuplexStreamController,
        parse_ui_action,
    )
    from skydive.executor import (
        CapturedFrame,
        make_synthetic_jpeg_frame,
    )

    # 1. Visual grounding prompt explicitly lists CN/EN reconnect-failed & Wi-Fi X cues
    for token in (
        "重新连接失败",
        "无法重新连接",
        "请重新启动",
        "退出游戏",
        "游戏连接中断",
        "关闭",
        "Wi-Fi X",
    ):
        assert token in VISUAL_UI_SYSTEM_PROMPT

    parsed_reconnect = parse_ui_action(
        "<think>Reconnect failed popup with Wi-Fi X icon.</think>\n"
        "<screen>RECONNECT_FAILED</screen>\n"
        "<ui_action>WAIT</ui_action>"
    )
    assert parsed_reconnect.screen == "DISCONNECT_POPUP"

    # 2. Genuine screen change (diff >= 0.05) resets consecutive_stuck_recoveries
    ctrl_reset = DuplexStreamController(
        DryRunExecutor(),
        stuck_click_threshold=2,
        stuck_frame_diff_threshold=0.05,
        stuck_force_restart_threshold=5,
    )
    frozen_action = parse_ui_action(
        "<think>Misclassified reconnect modal as GAME_OVER.</think>\n"
        "<screen>GAME_OVER</screen>\n"
        "<ui_action>CLICK 0.50 0.50</ui_action>"
    )
    # Trigger 3 stuck recoveries on a frozen screen (diff=0.0)
    for _ in range(6):
        ctrl_reset._apply_stuck_click_safeguard(frozen_action, frame_diff=0.0)
    assert ctrl_reset.consecutive_stuck_recoveries == 3
    assert ctrl_reset._stuck_recovery_idx == 3

    # A genuine screen transition (diff=0.08 >= 0.05) resets stuck counters cleanly
    _, triggered = ctrl_reset._apply_stuck_click_safeguard(
        frozen_action, frame_diff=0.08
    )
    assert triggered is False
    assert ctrl_reset.consecutive_stuck_recoveries == 0
    assert ctrl_reset._stuck_recovery_idx == 0

    # 3. Exhausting all 5 stuck-recovery targets on a frozen screen triggers
    #    needs_force_restart=True -> executor.launch_hearthstone(force_restart=True)
    #    and respects stuck_force_restart_throttle_s cooldown!
    relaunch_calls: list[bool] = []
    frame_jpeg = make_synthetic_jpeg_frame(width=64, height=36, step=1)

    class _FrozenScreenExecutor(DryRunExecutor):
        async def capture_frame(
            self, width: int = 640, height: int = 360, quality: int = 70
        ) -> CapturedFrame:
            return CapturedFrame(
                jpeg_bytes=frame_jpeg,
                width=64,
                height=36,
                timestamp=time.monotonic(),
            )

        async def launch_hearthstone(self, *, force_restart: bool = False) -> bool:
            relaunch_calls.append(bool(force_restart))
            return True

    class _MisclassifyingClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        async def _create(self, **_kw: Any) -> SimpleNamespace:
            return SimpleNamespace(
                id="resp-frozen",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                "<think>Looks like game over.</think>\n"
                                "<screen>GAME_OVER</screen>\n"
                                "<ui_action>CLICK 0.50 0.50</ui_action>"
                            )
                        )
                    )
                ],
            )

    exec_frozen = _FrozenScreenExecutor()
    ctrl_deadman = DuplexStreamController(
        exec_frozen,
        stuck_click_threshold=2,
        stuck_frame_diff_threshold=0.05,
        stuck_force_restart_threshold=5,
    )
    fake_client = _MisclassifyingClient()
    frozen_frame = CapturedFrame(
        jpeg_bytes=frame_jpeg, width=64, height=36, timestamp=time.monotonic()
    )

    # First 4 recoveries (8 calls with threshold=2) must NOT request force_restart yet
    for i in range(8):
        ctrl_deadman.frame_buffer.push(frozen_frame, diff=0.0, scene_cut=False)
        res = asyncio.run(
            ctrl_deadman.step_visual_ui_grounding(
                fake_client, "mock-vlm", phase="lobby"
            )
        )
        assert res["ok"] is True
        assert res["needs_force_restart"] is False, f"Triggered too early at call {i}"

    assert ctrl_deadman.consecutive_stuck_recoveries == 4

    # Calls 9 & 10 hit the 5th stuck-recovery target -> needs_force_restart=True!
    ctrl_deadman.frame_buffer.push(frozen_frame, diff=0.0, scene_cut=False)
    res9 = asyncio.run(
        ctrl_deadman.step_visual_ui_grounding(fake_client, "mock-vlm", phase="lobby")
    )
    assert res9["needs_force_restart"] is False
    ctrl_deadman.frame_buffer.push(frozen_frame, diff=0.0, scene_cut=False)
    res10 = asyncio.run(
        ctrl_deadman.step_visual_ui_grounding(fake_client, "mock-vlm", phase="lobby")
    )
    assert res10["stuck_recovery"] is True
    assert res10["consecutive_stuck_recoveries"] == 5
    assert res10["needs_force_restart"] is True

    # 4. End-to-end BattlegroundsAgent live lobby loop:
    #    - 1st deadman exhaustion invokes launch_hearthstone(force_restart=True)
    #    - 2nd deadman exhaustion immediately after is throttled by 180s cooldown
    power_log = tmp_path / "deadman_Power.log"
    power_log.write_text("", encoding="utf-8")
    tailer = PowerLogTailer(power_log, from_end=False, poll_interval_s=0.005)
    stop_event = asyncio.Event()
    grounding_steps = {"n": 0}

    class _DeadmanAgentController(DuplexStreamController):
        async def step_visual_ui_grounding(
            self, *args: Any, **kwargs: Any
        ) -> dict[str, Any]:
            grounding_steps["n"] += 1
            # Push a fresh frozen frame every step so agent keeps advancing
            self.frame_buffer.push(frozen_frame, diff=0.0, scene_cut=False)
            res = await super().step_visual_ui_grounding(*args, **kwargs)
            # Stop after enough steps for 2 full 5-recovery deadman cycles (20 calls)
            if grounding_steps["n"] >= 22:
                stop_event.set()
            return res

    relaunch_calls.clear()
    agent_ctrl = _DeadmanAgentController(
        exec_frozen,
        tailer=tailer,
        capture_hz=20.0,
        stuck_click_threshold=2,
        stuck_frame_diff_threshold=0.05,
        stuck_force_restart_threshold=5,
    )
    agent_ctrl.frame_buffer.push(frozen_frame, diff=0.0, scene_cut=False)

    class _FrozenGameOverHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            payload = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "mock-vlm",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>Frozen popup misclassified.</think>\n"
                                "<screen>GAME_OVER</screen>\n"
                                "<ui_action>CLICK 0.50 0.50</ui_action>"
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 10,
                    "total_tokens": 20,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv_frozen = ThreadingHTTPServer(("127.0.0.1", 0), _FrozenGameOverHandler)
    port_frozen = srv_frozen.server_address[1]
    t_frozen = threading.Thread(target=srv_frozen.serve_forever, daemon=True)
    t_frozen.start()
    try:
        agent = BattlegroundsAgent(
            executor=exec_frozen,
            tailer=tailer,
            model_name="mock-vlm",
            action_settle_s=0.005,
            duplex_enabled=True,
            visual_ui_grounding=True,
            duplex_controller=agent_ctrl,
            relaunch_throttle_s=90.0,
            stuck_force_restart_throttle_s=180.0,
            relaunch_wait_s=0.0,
            missing_window_relaunch_s=0.0,
        )
        asyncio.run(
            agent.run(
                {"mode": "vm", "stop_event": stop_event},
                base_url=f"http://127.0.0.1:{port_frozen}/v1",
                api_key="test-key",
            )
        )
    finally:
        srv_frozen.shutdown()
        srv_frozen.server_close()

    # Two deadman cycles occurred (22 steps >= 20); 180s throttle limits to 1 restart
    assert grounding_steps["n"] >= 20
    assert relaunch_calls == [True]
    assert agent_ctrl.consecutive_stuck_recoveries < 5


def test_calibrated_coordinates_upgrade_timewarped_and_pickup_drop():
    from skydive.power_log import TimewarpedOffer

    # Verify normalized button coordinates against real 1920x1200 (t11_s0087.jpg)
    # 16:10 calibration AND aspect-projected 1280x720 (16:9) scaling
    for w, h in ((1920.0, 1200.0), (1440.0, 900.0)):
        geom = BoardGeometry(w, h)
        up = geom.upgrade_button()
        ref = geom.refresh_button()
        frz = geom.freeze_button()
        hp = geom.hero_power_button()
        end = geom.end_turn_button()

        # UPGRADE must hit real button center (~0.400, 0.182), strictly inside
        # real t11_s0087.jpg button bbox x=[0.370, 0.432], y=[0.130, 0.255]
        assert abs(up.x / w - 0.400) < 0.005
        assert abs(up.y / h - 0.182) < 0.008
        assert 0.375 <= up.x / w <= 0.425

        # REFRESH (~0.597, 0.182), FREEZE (~0.658, 0.164),
        # HERO_POWER (~0.591, 0.803), END_TURN (~0.842, 0.457)
        assert abs(ref.x / w - 0.597) < 0.006
        assert abs(ref.y / h - 0.182) < 0.008
        assert abs(frz.x / w - 0.658) < 0.006
        assert abs(frz.y / h - 0.164) < 0.010
        assert abs(hp.x / w - 0.591) < 0.006
        assert abs(hp.y / h - 0.803) < 0.008
        assert abs(end.x / w - 0.842) < 0.006
        assert abs(end.y / h - 0.457) < 0.008

        # Timewarped 5-card shop row (t15_s0003.jpg): centered at x=0.50, y=0.365,
        # spacing ~0.082
        tw_pts = [geom.timewarped_slot(i, 5) for i in range(5)]
        assert abs(tw_pts[2].x / w - 0.500) < 1e-4
        assert abs((tw_pts[0].x + tw_pts[4].x) / (2.0 * w) - 0.500) < 1e-4
        for pt in tw_pts:
            assert abs(pt.y / h - 0.365) < 0.005
        spacings = [(tw_pts[i + 1].x - tw_pts[i].x) / w for i in range(4)]
        for sp in spacings:
            assert abs(sp - 0.082) < 0.003

    # On 16:9 (1280x720 / 1920x1080), horizontal offsets contract by 1.6 / (16/9) = 0.9
    geom_16_9 = BoardGeometry(1280.0, 720.0)
    assert abs(geom_16_9.upgrade_button().x / 1280.0 - 0.410) < 0.003
    assert abs(geom_16_9.refresh_button().x / 1280.0 - 0.587) < 0.003
    assert abs(geom_16_9.freeze_button().x / 1280.0 - 0.642) < 0.003
    assert abs(geom_16_9.hero_power_button().x / 1280.0 - 0.582) < 0.003
    assert abs(geom_16_9.end_turn_button().x / 1280.0 - 0.808) < 0.003

    # Verify BUY_TIMEWARPED uses click-pickup -> Hero (0.50, 0.77) on pickup-drop
    tw_state = BattlegroundsState(
        turn=9,
        phase="recruiting",
        is_timewarped_shop=True,
        chronum_left=2,
        chronum_max=2,
        timewarped_cards=[
            TimewarpedOffer(
                entity_id=5338 + i,
                card_id=f"BG34_Giant_00{i}",
                name=f"Timewarped Card {i}",
                index=i,
                card_type="MINION",
                cost=1,
                atk=6,
                health=15,
            )
            for i in range(5)
        ],
    )
    actions = generate_legal_actions(tw_state)
    assert len(actions) == 5
    assert all(a.action_type == "BUY_TIMEWARPED" for a in actions)

    geom_1920 = BoardGeometry(1920.0, 1200.0)
    cmds = action_to_commands(actions[0], tw_state, geom_1920)
    assert len(cmds) == 1
    assert cmds[0].kind == "drag"
    expected_src = geom_1920.timewarped_slot(0, 5)
    expected_dst = geom_1920.hand_buy_drop_zone()
    assert cmds[0].x1 == expected_src.x and cmds[0].y1 == expected_src.y
    assert cmds[0].x2 == expected_dst.x and cmds[0].y2 == expected_dst.y

    class _PickupDropCaptureExecutor(DryRunExecutor):
        click_pickup_drop = True
        pickup_drop_delay_s = 0.0

    exec_pd = _PickupDropCaptureExecutor(geometry=geom_1920)
    res = asyncio.run(exec_pd.execute_action(actions[0], tw_state))
    assert res.ok
    assert res.detail.get("pickup_drop") is True
    assert len(exec_pd.history) == 2
    assert (
        exec_pd.history[0].kind,
        exec_pd.history[0].x1,
        exec_pd.history[0].y1,
    ) == ("click", expected_src.x, expected_src.y)
    assert (
        exec_pd.history[1].kind,
        exec_pd.history[1].x1,
        exec_pd.history[1].y1,
    ) == ("click", expected_dst.x, expected_dst.y)


def test_power_log_tavern_upgrade_and_timewarped_tavern_lifecycle():
    from skydive.state_prompt import SYSTEM_PROMPT

    assert "upgrade Tavern" in SYSTEM_PROMPT
    assert "Timewarped" in SYSTEM_PROMPT

    parser = PowerLogParser()
    # 1. Start game with real BG34 tags, local player id=5, Bob id=13
    init_lines = [
        _gs("CREATE_GAME"),
        _gs("    GameEntity EntityID=13"),
        _gs("        tag=CARDTYPE value=GAME"),
        _gs("        tag=BACON_ALT_TAVERN_SYSTEM_ACTIVE value=1"),
        _gs("    Player EntityID=14 PlayerID=5 GameAccountId=[hi=1 lo=2]"),
        _gs("        tag=CONTROLLER value=5"),
        _gs("        tag=CARDTYPE value=PLAYER"),
        _gs("        tag=PLAYER_ID value=5"),
        _gs("        tag=HERO_ENTITY value=91"),
        _gs("        tag=PLAYER_TECH_LEVEL value=1"),
        _gs("        tag=RESOURCES value=5"),
        _gs("    Player EntityID=15 PlayerID=13 GameAccountId=[hi=0 lo=0]"),
        _gs("        tag=CONTROLLER value=13"),
        _gs("        tag=CARDTYPE value=PLAYER"),
        _gs("        tag=PLAYER_ID value=13"),
        _gs("        tag=BACON_DUMMY_PLAYER value=1"),
        _gs("PlayerID=5, PlayerName=你", "GameState.DebugPrintGame"),
        _gs("PlayerID=13, PlayerName=调酒师鲍勃", "GameState.DebugPrintGame"),
        _gs("FULL_ENTITY - Creating ID=91 CardID=TB_BaconShop_HERO_92"),
        _gs("    tag=CONTROLLER value=5"),
        _gs("    tag=CARDTYPE value=HERO"),
        _gs("    tag=HEALTH value=30"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("    tag=PLAYER_TECH_LEVEL value=1"),
        _gs("FULL_ENTITY - Creating ID=210 CardID=TB_BaconShop_HP_103"),
        _gs("    tag=CONTROLLER value=5"),
        _gs("    tag=CARDTYPE value=HERO_POWER"),
        _gs("    tag=COST value=2"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("FULL_ENTITY - Creating ID=574 CardID=TB_BaconShopTechUp02_Button"),
        _gs("    tag=CONTROLLER value=5"),
        _gs("    tag=CARDTYPE value=GAME_MODE_BUTTON"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("    tag=TECH_LEVEL value=2"),
        _gs("    tag=COST value=4"),
        _gs("TAG_CHANGE Entity=GameEntity tag=TURN value=3"),
        _gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"),
    ]
    parser.feed_lines(init_lines)
    s0 = parser.state
    assert s0.tavern_tier == 1
    assert s0.upgrade_cost == 4
    assert s0.gold == 5

    # 2. Verify Tavern Upgrade T1 -> T2 -> T3 tracks PLAYER_TECH_LEVEL + TechUp button
    #    even when TAG_CHANGE uses BattleTag ("灵光一现#51539") after PlayerName="你"
    upgrade_lines = [
        _gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=4"),
        _gs(
            "TAG_CHANGE Entity=[entityName=亚煞极 id=91 zone=PLAY zonePos=0 "
            "cardId=TB_BaconShop_HERO_92 player=5] tag=PLAYER_TECH_LEVEL value=2"
        ),
        _gs("TAG_CHANGE Entity=574 tag=ZONE value=REMOVEDFROMGAME"),
        _gs("FULL_ENTITY - Creating ID=600 CardID=TB_BaconShopTechUp03_Button"),
        _gs("    tag=CONTROLLER value=5"),
        _gs("    tag=CARDTYPE value=GAME_MODE_BUTTON"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("    tag=TECH_LEVEL value=3"),
        _gs("    tag=COST value=7"),
    ]
    parser.feed_lines(upgrade_lines)
    s_up = parser.state
    assert s_up.tavern_tier == 2
    assert s_up.upgrade_cost == 7
    assert s_up.gold == 1

    # Upgrade to T3 via TechUp04 button + PLAYER_TECH_LEVEL on Player entity
    parser.feed_lines(
        [
            _gs("TAG_CHANGE Entity=灵光一现#51539 tag=PLAYER_TECH_LEVEL value=3"),
            _gs("TAG_CHANGE Entity=600 tag=ZONE value=REMOVEDFROMGAME"),
            _gs("FULL_ENTITY - Creating ID=700 CardID=TB_BaconShopTechUp04_Button"),
            _gs("    tag=CONTROLLER value=5"),
            _gs("    tag=CARDTYPE value=GAME_MODE_BUTTON"),
            _gs("    tag=ZONE value=PLAY"),
            _gs("    tag=TECH_LEVEL value=4"),
            _gs("    tag=COST value=8"),
        ]
    )
    assert parser.state.tavern_tier == 3
    assert parser.state.upgrade_cost == 8

    # 3. Combat animation starts (PowerTaskList) + Timewarped Tavern (BG34 BlackMarket)
    tw_open_lines = [
        _gs(
            "    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2",
            "PowerTaskList.DebugPrintPower",
        ),
        _gs(
            "BLOCK_START BlockType=TRIGGER Entity=[entityName=时空扭曲酒馆系统 id=326 "
            "zone=PLAY zonePos=0 cardId=BG34_BlackMarket player=5]"
        ),
        _gs(
            "    TAG_CHANGE Entity=GameEntity "
            "tag=BACON_ALT_TAVERN_IN_PROGRESS value=1"
        ),
        _gs("    TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=0"),
        _gs("    TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=0"),
        _gs("    TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=2"),
        _gs("    FULL_ENTITY - Creating ID=5338 CardID=BG34_Giant_042"),
        _gs("        tag=CONTROLLER value=5"),
        _gs("        tag=CARDTYPE value=MINION"),
        _gs("        tag=COST value=2"),
        _gs("        tag=ATK value=6"),
        _gs("        tag=HEALTH value=15"),
        _gs("        tag=ZONE value=SETASIDE"),
        _gs("        tag=BACON_TIMEWARPED value=1"),
        _gs("    TAG_CHANGE Entity=5338 tag=CARD_ALTERNATE_COST value=5"),
        _gs("    TAG_CHANGE Entity=5338 tag=BACON_OVERRIDE_BG_COST value=2"),
        _gs("    TAG_CHANGE Entity=5338 tag=IS_A_SHOP_CHOICE_CARD value=1"),
        _gs("    FULL_ENTITY - Creating ID=5340 CardID=BG34_Treasure_905"),
        _gs("        tag=CONTROLLER value=5"),
        _gs("        tag=CARDTYPE value=BATTLEGROUND_SPELL"),
        _gs("        tag=COST value=1"),
        _gs("        tag=ZONE value=SETASIDE"),
        _gs("        tag=BACON_TIMEWARPED value=1"),
        _gs("    TAG_CHANGE Entity=5340 tag=CARD_ALTERNATE_COST value=5"),
        _gs("    TAG_CHANGE Entity=5340 tag=BACON_OVERRIDE_BG_COST value=1"),
        _gs("    TAG_CHANGE Entity=5340 tag=IS_A_SHOP_CHOICE_CARD value=1"),
        _gs("    FULL_ENTITY - Creating ID=5342 CardID=BG37_Giant_826"),
        _gs("        tag=CONTROLLER value=5"),
        _gs("        tag=CARDTYPE value=MINION"),
        _gs("        tag=COST value=1"),
        _gs("        tag=ATK value=9"),
        _gs("        tag=HEALTH value=9"),
        _gs("        tag=ZONE value=SETASIDE"),
        _gs("        tag=BACON_TIMEWARPED value=1"),
        _gs("    TAG_CHANGE Entity=5342 tag=CARD_ALTERNATE_COST value=5"),
        _gs("    TAG_CHANGE Entity=5342 tag=BACON_OVERRIDE_BG_COST value=1"),
        _gs("    TAG_CHANGE Entity=5342 tag=IS_A_SHOP_CHOICE_CARD value=1"),
        _gs(
            "id=4 Player=灵光一现#51539 TaskList=321 ChoiceType=GENERAL "
            "CountMin=1 CountMax=1",
            "GameState.DebugPrintEntityChoices",
        ),
        _gs(
            "  Source=[entityName=时空扭曲酒馆系统 id=326 zone=PLAY zonePos=0 "
            "cardId=BG34_BlackMarket player=5]",
            "GameState.DebugPrintEntityChoices",
        ),
        _gs(
            "  Entities[0]=[entityName=时空扭曲变色龙 id=5338 zone=SETASIDE "
            "zonePos=0 cardId=BG34_Giant_042 player=5]",
            "GameState.DebugPrintEntityChoices",
        ),
        _gs(
            "  Entities[1]=[entityName=时空扭曲笼中之鼠 id=5340 zone=SETASIDE "
            "zonePos=0 cardId=BG34_Treasure_905 player=5]",
            "GameState.DebugPrintEntityChoices",
        ),
        _gs(
            "  Entities[2]=[entityName=时空扭曲镜像法师 id=5342 zone=SETASIDE "
            "zonePos=0 cardId=BG37_Giant_826 player=5]",
            "GameState.DebugPrintEntityChoices",
        ),
        _gs(
            "id=4 WAIT for taskList 321",
            "ChoiceCardMgr.WaitThenShowChoices",
        ),
    ]
    parser.feed_lines(tw_open_lines)
    assert parser.is_ui_transitioning is True
    assert parser.client_combat_animating is True
    assert parser.choice_waiting_for_ui is True

    # Client finishes combat animation and opens Timewarped Tavern UI
    parser.feed_line(_gs("id=4 BEGIN", "ChoiceCardMgr.WaitThenShowChoices"))
    assert parser.is_ui_transitioning is False

    s_tw = parser.state
    assert s_tw.is_timewarped_shop is True
    assert s_tw.chronum_left == 2
    assert s_tw.chronum_max == 2
    assert s_tw.discover_options == []
    assert [c.name for c in s_tw.timewarped_cards] == [
        "时空扭曲变色龙",
        "时空扭曲笼中之鼠",
        "时空扭曲镜像法师",
    ]
    assert [c.cost for c in s_tw.timewarped_cards] == [2, 1, 1]

    # Action masking: ONLY BUY_TIMEWARPED; ZERO locked normal-board actions
    tw_actions = generate_legal_actions(s_tw)
    assert [a.action_type for a in tw_actions] == [
        "BUY_TIMEWARPED",
        "BUY_TIMEWARPED",
        "BUY_TIMEWARPED",
    ]
    assert all(
        a.action_type not in ("HERO_POWER", "UPGRADE", "REFRESH", "PLAY", "SELL", "BUY")
        for a in tw_actions
    )
    prompt_txt = format_state_text(s_tw)
    assert "TIMEWARPED Chronum=2/2" in prompt_txt
    assert "TimewarpedShop:" in prompt_txt

    # 4. Buy 1-Chronum card (5340): Timewarped stays open with 1 Chronum left,
    #    2-Chronum card (5338) is now unaffordable and masked out
    parser.feed_lines(
        [
            _gs(
                "id=4 Player=灵光一现#51539 EntitiesCount=1",
                "GameState.DebugPrintEntitiesChosen",
            ),
            _gs(
                "  Entities[0]=[entityName=时空扭曲笼中之鼠 id=5340 zone=SETASIDE "
                "zonePos=0 cardId=BG34_Treasure_905 player=5]",
                "GameState.DebugPrintEntitiesChosen",
            ),
            _gs("TAG_CHANGE Entity=5340 tag=ZONE value=HAND"),
            _gs("TAG_CHANGE Entity=5340 tag=IS_A_SHOP_CHOICE_CARD value=0"),
            _gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=1"),
        ]
    )
    s_tw2 = parser.state
    assert s_tw2.is_timewarped_shop is True
    assert s_tw2.chronum_left == 1
    assert [c.entity_id for c in s_tw2.timewarped_cards] == [5338, 5342]
    tw_actions2 = generate_legal_actions(s_tw2)
    assert len(tw_actions2) == 1
    assert tw_actions2[0].action_type == "BUY_TIMEWARPED"
    assert tw_actions2[0].params["entity_id"] == 5342

    # 5. Close Timewarped Tavern & restore normal gold + Bob shop
    parser.feed_lines(
        [
            _gs(
                "TAG_CHANGE Entity=GameEntity "
                "tag=BACON_ALT_TAVERN_IN_PROGRESS value=0"
            ),
            _gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=0"),
            _gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=10"),
            _gs("FULL_ENTITY - Creating ID=5765 CardID=BG35_814"),
            _gs("    tag=CONTROLLER value=13"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs("    tag=ATK value=3"),
            _gs("    tag=HEALTH value=3"),
            _gs("    tag=ZONE value=PLAY"),
        ]
    )
    s_norm = parser.state
    assert s_norm.is_timewarped_shop is False
    assert s_norm.chronum_left == 0
    assert s_norm.gold == 10
    assert len(s_norm.shop) == 1
    norm_types = {a.action_type for a in generate_legal_actions(s_norm)}
    assert {"BUY", "UPGRADE", "HERO_POWER", "END_TURN"}.issubset(norm_types)
    assert "BUY_TIMEWARPED" not in norm_types

    # 6. Normal combat sync: PowerTaskList BOARD_VISUAL_STATE 2 -> 1 clears wait
    parser.feed_line(
        "D 11:25:00.0000000 PowerTaskList.DebugPrintPower() -     "
        "TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2"
    )
    assert parser.client_combat_animating is True
    assert parser.is_ui_transitioning is True
    parser.feed_line(
        "D 11:25:12.0000000 PowerTaskList.DebugPrintPower() -     "
        "TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=1"
    )
    assert parser.client_combat_animating is False
    assert parser.is_ui_transitioning is False


def test_live_combat_anim_sync_noop_guard_and_no_ghost_matches(tmp_path: Path):
    # --- Part A: Per-turn no-op guard prevents infinite dead clicks ---
    log_dir_a = tmp_path / "noop_logs" / "Hearthstone_2026_12_20_11_30_00"
    log_dir_a.mkdir(parents=True)
    power_log_a = log_dir_a / "Power.log"
    power_log_a.write_text(REALISTIC_POWER_LOG, encoding="utf-8")
    tailer_a = PowerLogTailer(tmp_path / "noop_logs", poll_interval_s=0.005)

    seen_action_menus: list[list[str]] = []

    class _AlwaysZeroHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_msg = body["messages"][-1]["content"]
            menu = [
                line.strip()
                for line in user_msg.splitlines()
                if line.strip().startswith("[")
            ]
            seen_action_menus.append(menu)
            # Always try to pick action 0 (which is BUY [1] Alleycat first; once
            # suppressed after 2 unchanged clicks, action 0 shifts to another action!)
            payload = {
                "id": f"resp-{len(seen_action_menus)}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body.get("model", "mock"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>Pick action 0.</think>\n<action>0</action>"
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 8,
                    "total_tokens": 18,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class _NoopCaptureExecutor(DryRunExecutor):
        def __init__(self) -> None:
            super().__init__()
            self.executed_actions: list[Any] = []

        async def execute_action(self, action: Any, state: Any) -> Any:
            self.executed_actions.append(action)
            res = await super().execute_action(action, state)
            # After 3 executed actions, end the match so we can inspect what happened
            if len(self.executed_actions) >= 3:
                with power_log_a.open("a", encoding="utf-8") as fh:
                    fh.write(REALISTIC_POWER_LOG_PHASE2)
            return res

    srv_a = ThreadingHTTPServer(("127.0.0.1", 0), _AlwaysZeroHandler)
    port_a = srv_a.server_address[1]
    t_a = threading.Thread(target=srv_a.serve_forever, daemon=True)
    t_a.start()
    exec_a = _NoopCaptureExecutor()
    try:
        agent_a = BattlegroundsAgent(
            executor=exec_a,
            tailer=tailer_a,
            action_settle_s=0.005,
            max_steps_per_turn=6,
            noop_repeat_suppress_threshold=2,
        )
        asyncio.run(
            agent_a.run(
                {"mode": "live"},
                base_url=f"http://127.0.0.1:{port_a}/v1",
                api_key="test-key",
            )
        )
    finally:
        srv_a.shutdown()
        srv_a.server_close()
        t_a.join(timeout=5)

    # First 2 attempts execute BUY [1] Alleycat with zero Power.log change;
    # 3rd attempt MUST have suppressed Alleycat so it executes a DIFFERENT action!
    assert len(exec_a.executed_actions) == 3
    assert exec_a.executed_actions[0].label == exec_a.executed_actions[1].label
    assert exec_a.executed_actions[2].label != exec_a.executed_actions[0].label
    assert not any("Alleycat" in item for item in seen_action_menus[2])

    # --- Part B: Combat/Timewarped animation sync waits for ChoiceCardMgr BEGIN ---
    log_dir_b = tmp_path / "tw_sync_logs" / "Hearthstone_2026_12_20_11_35_00"
    log_dir_b.mkdir(parents=True)
    power_log_b = log_dir_b / "Power.log"
    power_log_b.write_text(
        "\n".join(
            [
                _gs("CREATE_GAME"),
                _gs("    GameEntity EntityID=13"),
                _gs("    Player EntityID=14 PlayerID=5 GameAccountId=[hi=1 lo=2]"),
                _gs("        tag=CONTROLLER value=5"),
                _gs("        tag=PLAYER_ID value=5"),
                _gs("        tag=RESOURCES value=2"),
                _gs("    Player EntityID=15 PlayerID=13 GameAccountId=[hi=0 lo=0]"),
                _gs("        tag=BACON_DUMMY_PLAYER value=1"),
                _gs("TAG_CHANGE Entity=GameEntity tag=TURN value=17"),
                _gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"),
                _gs(
                    "    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2",
                    "PowerTaskList.DebugPrintPower",
                ),
                _gs(
                    "    TAG_CHANGE Entity=GameEntity "
                    "tag=BACON_ALT_TAVERN_IN_PROGRESS value=1"
                ),
                _gs("    FULL_ENTITY - Creating ID=5338 CardID=BG34_Giant_042"),
                _gs("        tag=CONTROLLER value=5"),
                _gs("        tag=CARDTYPE value=MINION"),
                _gs("        tag=COST value=2"),
                _gs("        tag=ATK value=6"),
                _gs("        tag=HEALTH value=15"),
                _gs("        tag=ZONE value=SETASIDE"),
                _gs("        tag=BACON_TIMEWARPED value=1"),
                _gs("    TAG_CHANGE Entity=5338 tag=IS_A_SHOP_CHOICE_CARD value=1"),
                _gs(
                    "id=4 Player=Player#1 TaskList=321 ChoiceType=GENERAL "
                    "CountMin=1 CountMax=1",
                    "GameState.DebugPrintEntityChoices",
                ),
                _gs(
                    "  Source=[entityName=时空扭曲酒馆系统 id=326 zone=PLAY "
                    "zonePos=0 cardId=BG34_BlackMarket player=5]",
                    "GameState.DebugPrintEntityChoices",
                ),
                _gs(
                    "  Entities[0]=[entityName=时空扭曲变色龙 id=5338 zone=SETASIDE "
                    "zonePos=0 cardId=BG34_Giant_042 player=5]",
                    "GameState.DebugPrintEntityChoices",
                ),
                _gs(
                    "id=4 WAIT for taskList 321",
                    "ChoiceCardMgr.WaitThenShowChoices",
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tailer_b = PowerLogTailer(tmp_path / "tw_sync_logs", poll_interval_s=0.01)
    begin_written_ts: dict[str, float] = {}
    action_exec_ts: list[float] = []

    class _SyncExec(DryRunExecutor):
        def __init__(self) -> None:
            super().__init__()
            self.executed_actions: list[Any] = []

        async def execute_action(self, action: Any, state: Any) -> Any:
            action_exec_ts.append(time.monotonic())
            self.executed_actions.append(action)
            res = await super().execute_action(action, state)
            with power_log_b.open("a", encoding="utf-8") as fh:
                fh.write(_gs("TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE\n"))
            return res

    async def _run_part_b() -> None:
        srv_b, thread_b, base_url_b = _start_mock_openai()
        exec_b = _SyncExec()

        async def _release_ui_after_delay() -> None:
            await asyncio.sleep(0.08)
            begin_written_ts["t"] = time.monotonic()
            with power_log_b.open("a", encoding="utf-8") as fh:
                fh.write(
                    _gs("id=4 BEGIN", "ChoiceCardMgr.WaitThenShowChoices") + "\n"
                )

        try:
            agent_b = BattlegroundsAgent(
                executor=exec_b,
                tailer=tailer_b,
                action_settle_s=0.005,
                max_combat_anim_wait_s=5.0,
            )
            releaser = asyncio.create_task(_release_ui_after_delay())
            await agent_b.run(
                {"mode": "live"},
                base_url=base_url_b,
                api_key="test-key",
            )
            await releaser
        finally:
            srv_b.shutdown()
            srv_b.server_close()
            thread_b.join(timeout=5)

        assert len(exec_b.executed_actions) == 1
        assert exec_b.executed_actions[0].action_type == "BUY_TIMEWARPED"
        assert action_exec_ts[0] >= begin_written_ts["t"]

    asyncio.run(_run_part_b())

    # --- Part C: No 0-turn ghost rows in bg_matches on stale/lobby CREATE_GAME ---
    log_dir_c = tmp_path / "ghost_logs" / "Hearthstone_2026_12_20_11_40_00"
    log_dir_c.mkdir(parents=True)
    power_log_c = log_dir_c / "Power.log"
    power_log_c.write_text(
        "\n".join(
            [
                _gs("CREATE_GAME"),
                _gs("    GameEntity EntityID=13"),
                _gs("    Player EntityID=14 PlayerID=5 GameAccountId=[hi=1 lo=2]"),
                _gs("        tag=HERO_ENTITY value=33"),
                _gs("    Player EntityID=15 PlayerID=13 GameAccountId=[hi=0 lo=0]"),
                _gs("        tag=BACON_DUMMY_PLAYER value=1"),
                _gs("FULL_ENTITY - Creating ID=33 CardID=TB_BaconShop_HERO_PH"),
                _gs("    tag=CONTROLLER value=5"),
                _gs("    tag=CARDTYPE value=HERO"),
                _gs("    tag=ZONE value=PLAY"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tailer_c = PowerLogTailer(tmp_path / "ghost_logs", poll_interval_s=0.01)
    remote_match_posts: list[dict[str, Any]] = []

    def _capture_transport(request: httpx.Request) -> httpx.Response:
        table = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8"))
        if table == "bg_matches":
            remote_match_posts.append(body)
        return httpx.Response(201)

    async def _run_part_c() -> None:
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_capture_transport))
        telemetry = SupabaseTelemetryClient(
            tmp_path / "ghost_check.sqlite3",
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
        )
        stop_ev = asyncio.Event()

        async def _stop_soon() -> None:
            await asyncio.sleep(0.05)
            stop_ev.set()

        srv_c, thread_c, base_url_c = _start_mock_openai()
        try:
            agent_c = BattlegroundsAgent(
                executor=DryRunExecutor(),
                tailer=tailer_c,
                telemetry=telemetry,
                action_settle_s=0.005,
            )
            stopper = asyncio.create_task(_stop_soon())
            await agent_c.run(
                {"mode": "live", "stop_event": stop_ev},
                base_url=base_url_c,
                api_key="test-key",
            )
            await stopper
            assert telemetry.read_table("bg_matches") == []
            assert remote_match_posts == []
        finally:
            await telemetry.aclose()
            await mock_http.aclose()
            srv_c.shutdown()
            srv_c.server_close()
            thread_c.join(timeout=5)

    asyncio.run(_run_part_c())


def test_timewarped_exit_combat_cleanup_and_empty_offer_safety_invariant():
    """Replay live L37377-L46929 Timewarped exit + post-combat tag-reset sequence."""
    parser = PowerLogParser()
    # 1. Setup game + open Timewarped Tavern (BG34 BlackMarket, local pid=1, Bob pid=9)
    parser.feed_lines(
        [
            _gs("CREATE_GAME"),
            _gs("    GameEntity EntityID=13"),
            _gs("        tag=CARDTYPE value=GAME"),
            _gs("        tag=BACON_ALT_TAVERN_SYSTEM_ACTIVE value=1"),
            _gs("    Player EntityID=14 PlayerID=1 GameAccountId=[hi=1 lo=2]"),
            _gs("        tag=CONTROLLER value=1"),
            _gs("        tag=CARDTYPE value=PLAYER"),
            _gs("        tag=PLAYER_ID value=1"),
            _gs("        tag=HERO_ENTITY value=100"),
            _gs("        tag=PLAYER_TECH_LEVEL value=2"),
            _gs("        tag=RESOURCES value=2"),
            _gs("    Player EntityID=15 PlayerID=9 GameAccountId=[hi=0 lo=0]"),
            _gs("        tag=CONTROLLER value=9"),
            _gs("        tag=CARDTYPE value=PLAYER"),
            _gs("        tag=PLAYER_ID value=9"),
            _gs("        tag=BACON_DUMMY_PLAYER value=1"),
            _gs("PlayerID=1, PlayerName=灵光一现#51539", "GameState.DebugPrintGame"),
            _gs("PlayerID=9, PlayerName=调酒师鲍勃", "GameState.DebugPrintGame"),
            _gs("FULL_ENTITY - Creating ID=100 CardID=TB_BaconShop_HERO_93"),
            _gs("    tag=CONTROLLER value=1"),
            _gs("    tag=CARDTYPE value=HERO"),
            _gs("    tag=HEALTH value=30"),
            _gs("    tag=ZONE value=PLAY"),
            _gs("FULL_ENTITY - Creating ID=600 CardID=TB_BaconShopTechUp03_Button"),
            _gs("    tag=CONTROLLER value=1"),
            _gs("    tag=CARDTYPE value=GAME_MODE_BUTTON"),
            _gs("    tag=ZONE value=PLAY"),
            _gs("    tag=TECH_LEVEL value=3"),
            _gs("    tag=COST value=6"),
            _gs("TAG_CHANGE Entity=GameEntity tag=TURN value=22"),
            _gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"),
            _gs(
                "TAG_CHANGE Entity=GameEntity "
                "tag=BACON_TURNS_UNTIL_ALT_TAVERN value=0"
            ),
            _gs(
                "TAG_CHANGE Entity=GameEntity "
                "tag=BACON_ALT_TAVERN_IN_PROGRESS value=1"
            ),
            _gs("FULL_ENTITY - Creating ID=2508 CardID=BG34_Giant_067"),
            _gs("    tag=CONTROLLER value=1"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs("    tag=COST value=2"),
            _gs("    tag=ATK value=8"),
            _gs("    tag=HEALTH value=8"),
            _gs("    tag=ZONE value=SETASIDE"),
            _gs("    tag=BACON_TIMEWARPED value=1"),
            _gs("TAG_CHANGE Entity=2508 tag=IS_A_SHOP_CHOICE_CARD value=1"),
            _gs("FULL_ENTITY - Creating ID=2509 CardID=BG34_Giant_302"),
            _gs("    tag=CONTROLLER value=1"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs("    tag=COST value=2"),
            _gs("    tag=ATK value=5"),
            _gs("    tag=HEALTH value=5"),
            _gs("    tag=ZONE value=SETASIDE"),
            _gs("    tag=BACON_TIMEWARPED value=1"),
            _gs("TAG_CHANGE Entity=2509 tag=IS_A_SHOP_CHOICE_CARD value=1"),
            _gs("FULL_ENTITY - Creating ID=2511 CardID=BG37_Giant_896"),
            _gs("    tag=CONTROLLER value=1"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs("    tag=COST value=1"),
            _gs("    tag=ATK value=7"),
            _gs("    tag=HEALTH value=7"),
            _gs("    tag=ZONE value=SETASIDE"),
            _gs("    tag=BACON_TIMEWARPED value=1"),
            _gs("TAG_CHANGE Entity=2511 tag=IS_A_SHOP_CHOICE_CARD value=1"),
        ]
    )
    assert parser.state.is_timewarped_shop is True
    assert [c.entity_id for c in parser.state.timewarped_cards] == [2508, 2509, 2511]

    # 2. Exact live L37378-L37441: buy id=2509 into HAND and exit Timewarped Tavern
    parser.feed_lines(
        [
            _gs(
                "id=2 Player=灵光一现#51539 EntitiesCount=1",
                "GameState.DebugPrintEntitiesChosen",
            ),
            _gs(
                "  Entities[0]=[entityName=时空扭曲旋翼机 id=2509 zone=SETASIDE "
                "zonePos=0 cardId=BG34_Giant_302 player=1]",
                "GameState.DebugPrintEntitiesChosen",
            ),
            _gs(
                "TAG_CHANGE Entity=[entityName=时空扭曲旋翼机 id=2509 zone=SETASIDE "
                "zonePos=0 cardId=BG34_Giant_302 player=1] tag=ZONE value=HAND"
            ),
            _gs(
                "TAG_CHANGE Entity=[entityName=时空扭曲旋翼机 id=2509 zone=SETASIDE "
                "zonePos=0 cardId=BG34_Giant_302 player=1] "
                "tag=IS_A_SHOP_CHOICE_CARD value=0"
            ),
            _gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=2"),
            _gs(
                "TAG_CHANGE Entity=GameEntity "
                "tag=BACON_ALT_TAVERN_IN_PROGRESS value=0"
            ),
            _gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=0"),
            _gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=0"),
            _gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=8"),
        ]
    )
    assert parser.state.is_timewarped_shop is False
    assert parser.state.timewarped_cards == []

    # 3. Exact live L38055 & L41154-L41247: combat starts, then Hearthstone destroys
    #    unbought offers (ZONE=REMOVEDFROMGAME) and resets card-def tags re-emitting
    #    IS_A_SHOP_CHOICE_CARD=1 on REMOVEDFROMGAME entities during combat!
    parser.feed_lines(
        [
            _gs("    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2"),
            _gs(
                "    TAG_CHANGE Entity=[entityName=时空扭曲商贩元素 id=2508 "
                "zone=SETASIDE zonePos=0 cardId=BG34_Giant_067 player=1] "
                "tag=ZONE value=REMOVEDFROMGAME"
            ),
            _gs(
                "    TAG_CHANGE Entity=[entityName=时空扭曲商贩元素 id=2508 "
                "zone=SETASIDE zonePos=0 cardId=BG34_Giant_067 player=1] "
                "tag=IS_A_SHOP_CHOICE_CARD value=0"
            ),
            _gs(
                "    TAG_CHANGE Entity=[entityName=时空扭曲商贩元素 id=2508 "
                "zone=SETASIDE zonePos=0 cardId=BG34_Giant_067 player=1] "
                "tag=IS_A_SHOP_CHOICE_CARD value=1"
            ),
            _gs(
                "    TAG_CHANGE Entity=[entityName=时空扭曲反射工程师 id=2511 "
                "zone=SETASIDE zonePos=0 cardId=BG37_Giant_896 player=1] "
                "tag=ZONE value=REMOVEDFROMGAME"
            ),
            _gs(
                "    TAG_CHANGE Entity=[entityName=时空扭曲反射工程师 id=2511 "
                "zone=SETASIDE zonePos=0 cardId=BG37_Giant_896 player=1] "
                "tag=IS_A_SHOP_CHOICE_CARD value=0"
            ),
            _gs(
                "    TAG_CHANGE Entity=[entityName=时空扭曲反射工程师 id=2511 "
                "zone=SETASIDE zonePos=0 cardId=BG37_Giant_896 player=1] "
                "tag=IS_A_SHOP_CHOICE_CARD value=1"
            ),
            # Return to Turn 26 normal recruiting (L41247, L41965, L42018)
            _gs("    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=1"),
            _gs("    TAG_CHANGE Entity=GameEntity tag=TURN value=26"),
            _gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_START_TRIGGERS"),
            _gs(
                "TAG_CHANGE Entity=GameEntity "
                "tag=BACON_TURNS_UNTIL_ALT_TAVERN value=4"
            ),
            _gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=9"),
            _gs("FULL_ENTITY - Creating ID=2972 CardID=BG35_814"),
            _gs("    tag=CONTROLLER value=9"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs("    tag=ATK value=4"),
            _gs("    tag=HEALTH value=4"),
            _gs("    tag=ZONE value=PLAY"),
            # PowerTaskList client replay (L46449-L46930)
            _gs(
                "    TAG_CHANGE Entity=[entityName=时空扭曲商贩元素 id=2508 "
                "zone=SETASIDE zonePos=0 cardId=BG34_Giant_067 player=1] "
                "tag=IS_A_SHOP_CHOICE_CARD value=1",
                "PowerTaskList.DebugPrintPower",
            ),
            _gs(
                "    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=1",
                "PowerTaskList.DebugPrintPower",
            ),
            _gs(
                "    TAG_CHANGE Entity=GameEntity "
                "tag=BACON_TURNS_UNTIL_ALT_TAVERN value=4",
                "PowerTaskList.DebugPrintPower",
            ),
        ]
    )
    s_t26 = parser.state
    assert s_t26.is_timewarped_shop is False
    assert s_t26.timewarped_cards == []
    t26_actions = generate_legal_actions(s_t26)
    t26_types = {a.action_type for a in t26_actions}
    assert {"UPGRADE", "BUY", "PLAY", "REFRESH", "END_TURN"}.issubset(t26_types)
    assert "BUY_TIMEWARPED" not in t26_types
    assert all("finish Timewarped Tavern" not in a.label for a in t26_actions)

    # 4. BACON_TURNS_UNTIL_ALT_TAVERN > 0 and STEP=MAIN_COMBAT both clear active TW
    parser.feed_lines(
        [
            _gs(
                "TAG_CHANGE Entity=GameEntity "
                "tag=BACON_TURNS_UNTIL_ALT_TAVERN value=0"
            ),
            _gs(
                "TAG_CHANGE Entity=GameEntity "
                "tag=BACON_ALT_TAVERN_IN_PROGRESS value=1"
            ),
            _gs("FULL_ENTITY - Creating ID=3100 CardID=BG34_Giant_042"),
            _gs("    tag=CONTROLLER value=1"),
            _gs("    tag=CARDTYPE value=MINION"),
            _gs("    tag=COST value=1"),
            _gs("    tag=ZONE value=SETASIDE"),
            _gs("TAG_CHANGE Entity=3100 tag=IS_A_SHOP_CHOICE_CARD value=1"),
        ]
    )
    assert parser.state.is_timewarped_shop is True
    parser.feed_line(
        _gs("TAG_CHANGE Entity=GameEntity tag=BACON_TURNS_UNTIL_ALT_TAVERN value=4")
    )
    assert parser.state.is_timewarped_shop is False

    parser.feed_lines(
        [
            _gs(
                "TAG_CHANGE Entity=GameEntity "
                "tag=BACON_TURNS_UNTIL_ALT_TAVERN value=0"
            ),
            _gs(
                "TAG_CHANGE Entity=GameEntity "
                "tag=BACON_ALT_TAVERN_IN_PROGRESS value=1"
            ),
            _gs("TAG_CHANGE Entity=3100 tag=IS_A_SHOP_CHOICE_CARD value=1"),
        ]
    )
    assert parser.state.is_timewarped_shop is True
    parser.feed_line(_gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_COMBAT"))
    assert parser.state.is_timewarped_shop is False

    # 5. state_prompt.py safety invariant: empty timewarped_cards NEVER masks recruiting
    stale_tw_state = BattlegroundsState(
        turn=26,
        phase="recruiting",
        gold=9,
        max_gold=9,
        tavern_tier=2,
        upgrade_cost=6,
        is_timewarped_shop=True,
        timewarped_cards=[],
        hand=[
            HandCardState(
                entity_id=2509,
                card_id="BG34_Giant_302",
                name="时空扭曲旋翼机",
                position=1,
                card_type="MINION",
                cost=0,
                atk=5,
                health=5,
            )
        ],
        shop=[
            MinionState(
                entity_id=2972,
                card_id="BG35_814",
                name="Shop Minion",
                position=1,
                atk=4,
                health=4,
                max_health=4,
                cost=3,
            )
        ],
    )
    safe_actions = generate_legal_actions(stale_tw_state)
    safe_types = {a.action_type for a in safe_actions}
    assert {"UPGRADE", "BUY", "PLAY", "REFRESH", "END_TURN"}.issubset(safe_types)
    assert "BUY_TIMEWARPED" not in safe_types
    assert all("finish Timewarped Tavern" not in a.label for a in safe_actions)
    prompt_txt = format_state_text(stale_tw_state)
    assert "Gold=9/9" in prompt_txt
    assert "TIMEWARPED" not in prompt_txt


def _make_test_jpeg(color: tuple[int, int, int]) -> bytes:
    import io

    from PIL import Image

    img = Image.new("RGB", (64, 36), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def test_live_view_relay_read_only_health_frame_mjpeg_fanout_and_viewer_cap():
    """Verify relay read-only boundary, /health, /frame.jpg, fan-out & viewer cap."""
    import base64
    from http import HTTPStatus
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    from scripts.bg_live_view_relay import FrameRelayHub, create_relay_server

    jpegs = [
        _make_test_jpeg((20, 40, 80)),
        _make_test_jpeg((80, 40, 20)),
        _make_test_jpeg((30, 90, 50)),
    ]
    vm_state: dict[str, Any] = {
        "calls": 0,
        "fail": False,
        "last_query": {},
    }
    vm_lock = threading.Lock()

    class _MockVMHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/frame":
                self.send_response(HTTPStatus.NOT_FOUND)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            with vm_lock:
                vm_state["calls"] += 1
                idx = vm_state["calls"] - 1
                vm_state["last_query"] = parse_qs(parsed.query)
                should_fail = bool(vm_state["fail"])
            if should_fail:
                body = json.dumps({"error": "vm busy"}).encode("utf-8")
                self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return
            frame_bytes = jpegs[idx % len(jpegs)]
            payload = json.dumps(
                {"image_b64": base64.b64encode(frame_bytes).decode("ascii")}
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

    vm_server = ThreadingHTTPServer(("127.0.0.1", 0), _MockVMHandler)
    vm_server.daemon_threads = True
    vm_port = vm_server.server_address[1]
    vm_thread = threading.Thread(target=vm_server.serve_forever, daemon=True)
    vm_thread.start()

    hub = FrameRelayHub(
        vm_url=f"http://127.0.0.1:{vm_port}",
        active_fps=12.0,
        idle_fps=0.5,
        stale_after_seconds=0.35,
        frame_active_window_seconds=0.25,
        max_viewers=2,
        upstream_timeout_s=1.0,
    )
    relay = create_relay_server(host="127.0.0.1", port=0, hub=hub)
    relay_port = relay.server_address[1]
    relay_url = f"http://127.0.0.1:{relay_port}"
    hub.start()
    relay_thread = threading.Thread(
        target=relay.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    relay_thread.start()

    try:
        with httpx.Client(timeout=3.0, trust_env=False) as client:
            # 1. Read-only boundary: mutating methods -> 405, unknown GET -> 404
            for method, path in (
                ("POST", "/click"),
                ("POST", "/drag"),
                ("POST", "/launch-hearthstone"),
                ("POST", "/health"),
                ("PUT", "/frame.jpg"),
                ("DELETE", "/stream.mjpg"),
                ("PATCH", "/health"),
            ):
                r = client.request(method, f"{relay_url}{path}", json={"x": 1, "y": 2})
                assert r.status_code == 405, f"{method} {path} returned {r.status_code}"
                assert r.headers.get("allow") == "GET, OPTIONS"
                assert "no-store" in (r.headers.get("cache-control") or "")
                assert r.headers.get("access-control-allow-origin") == "*"
                assert r.headers.get("x-content-type-options") == "nosniff"

            for bad_path in (
                "/click",
                "/drag",
                "/launch-hearthstone",
                "/",
                "/screenshot",
            ):
                r = client.get(f"{relay_url}{bad_path}")
                assert r.status_code == 404, f"GET {bad_path} returned {r.status_code}"
                assert r.headers.get("x-content-type-options") == "nosniff"

            opt_ok = client.options(f"{relay_url}/stream.mjpg")
            assert opt_ok.status_code == 204
            assert opt_ok.headers.get("access-control-allow-origin") == "*"
            assert "GET" in (opt_ok.headers.get("access-control-allow-methods") or "")
            opt_bad = client.options(f"{relay_url}/click")
            assert opt_bad.status_code == 404

            # 2. /frame.jpg returns valid JPEG bytes and queries 960x540 q=72
            r_frame = client.get(f"{relay_url}/frame.jpg")
            assert r_frame.status_code == 200
            assert r_frame.headers.get("content-type") == "image/jpeg"
            assert (
                r_frame.headers.get("cache-control")
                == "no-store, no-cache, must-revalidate"
            )
            assert r_frame.headers.get("access-control-allow-origin") == "*"
            assert r_frame.headers.get("x-content-type-options") == "nosniff"
            assert r_frame.content[:2] == b"\xff\xd8"
            assert r_frame.content[-2:] == b"\xff\xd9"
            with vm_lock:
                assert vm_state["last_query"] == {
                    "width": ["960"],
                    "height": ["540"],
                    "quality": ["72"],
                }

            # 3. /health reports upstream_ok, frame_age_ms, and active poll FPS
            r_health = client.get(f"{relay_url}/health")
            assert r_health.status_code == 200
            health = r_health.json()
            assert health["ok"] is True
            assert health["read_only"] is True
            assert health["upstream_ok"] is True
            assert isinstance(health["frame_age_ms"], int)
            assert health["frame_age_ms"] >= 0
            assert health["active_viewers"] == 0
            assert health["max_viewers"] == 2
            assert health["current_poll_fps"] == pytest.approx(12.0)

            # Adaptive throttling back to idle_fps once frame_active_window expires
            time.sleep(0.30)
            health_idle = client.get(f"{relay_url}/health").json()
            assert health_idle["current_poll_fps"] == pytest.approx(0.5)

            # 4. /stream.mjpg multipart fan-out + viewer cap (max=2 -> 3rd gets 503)
            viewer_frames: list[list[bytes]] = [[], []]
            viewer_ready = [threading.Event(), threading.Event()]
            viewer_release = threading.Event()
            viewer_errors: list[str] = []

            def _read_stream(slot: int) -> None:
                try:
                    with httpx.Client(timeout=4.0, trust_env=False) as sclient:
                        with sclient.stream("GET", f"{relay_url}/stream.mjpg") as resp:
                            assert resp.status_code == 200
                            ctype = resp.headers.get("content-type") or ""
                            assert "multipart/x-mixed-replace" in ctype
                            assert "boundary=frame" in ctype
                            assert (
                                resp.headers.get("access-control-allow-origin") == "*"
                            )
                            assert (
                                resp.headers.get("x-content-type-options") == "nosniff"
                            )
                            buf = bytearray()
                            for chunk in resp.iter_bytes():
                                buf.extend(chunk)
                                while True:
                                    marker = buf.find(b"--frame\r\n")
                                    if marker < 0:
                                        break
                                    hdr_end = buf.find(b"\r\n\r\n", marker)
                                    if hdr_end < 0:
                                        break
                                    hdr_txt = buf[marker:hdr_end].decode("ascii")
                                    cl = 0
                                    for line in hdr_txt.splitlines():
                                        if line.lower().startswith("content-length:"):
                                            cl = int(line.split(":", 1)[1].strip())
                                    body_start = hdr_end + 4
                                    body_end = body_start + cl
                                    if len(buf) < body_end + 2:
                                        break
                                    jpeg_part = bytes(buf[body_start:body_end])
                                    del buf[: body_end + 2]
                                    viewer_frames[slot].append(jpeg_part)
                                if len(viewer_frames[slot]) >= 2:
                                    viewer_ready[slot].set()
                                    if viewer_release.wait(timeout=3.0):
                                        return
                except Exception as exc:
                    viewer_errors.append(f"slot {slot}: {type(exc).__name__}: {exc}")
                    viewer_ready[slot].set()

            with vm_lock:
                calls_before_stream = vm_state["calls"]

            t0 = threading.Thread(target=_read_stream, args=(0,), daemon=True)
            t1 = threading.Thread(target=_read_stream, args=(1,), daemon=True)
            t0.start()
            t1.start()
            assert viewer_ready[0].wait(timeout=3.0)
            assert viewer_ready[1].wait(timeout=3.0)
            assert not viewer_errors

            # While 2 viewers are connected, a 3rd viewer must receive 503
            r_cap = client.get(f"{relay_url}/stream.mjpg")
            assert r_cap.status_code == 503
            health_live = client.get(f"{relay_url}/health").json()
            assert health_live["active_viewers"] == 2
            assert health_live["current_poll_fps"] == pytest.approx(12.0)

            viewer_release.set()
            t0.join(timeout=3.0)
            t1.join(timeout=3.0)

            for slot in (0, 1):
                assert len(viewer_frames[slot]) >= 2
                for img_bytes in viewer_frames[slot]:
                    assert img_bytes[:2] == b"\xff\xd8"
                    assert img_bytes[-2:] == b"\xff\xd9"

            with vm_lock:
                calls_during_stream = vm_state["calls"] - calls_before_stream
            # Single upstream poller shared across both viewers
            assert calls_during_stream >= 1

            # Wait briefly for disconnect cleanup
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if client.get(f"{relay_url}/health").json()["active_viewers"] == 0:
                    break
                time.sleep(0.05)
            assert client.get(f"{relay_url}/health").json()["active_viewers"] == 0

            # 5. Transient upstream error: serves cached frame until stale threshold
            with vm_lock:
                vm_state["fail"] = True
            assert hub.fetch_once() is None
            h_err = client.get(f"{relay_url}/health").json()
            assert h_err["ok"] is True
            assert h_err["upstream_ok"] is False
            assert h_err["consecutive_errors"] >= 1
            # Still fresh (< 0.35s) -> serves cached JPEG
            r_cached = client.get(f"{relay_url}/frame.jpg")
            assert r_cached.status_code == 200
            assert r_cached.content[:2] == b"\xff\xd8"

            # After stale_after_seconds -> returns 503 and reports frame_stale=True
            time.sleep(0.45)
            r_stale = client.get(f"{relay_url}/frame.jpg")
            assert r_stale.status_code == 503
            h_stale = client.get(f"{relay_url}/health").json()
            assert h_stale["frame_stale"] is True
            assert h_stale["upstream_ok"] is False
    finally:
        hub.stop()
        relay.shutdown()
        relay.server_close()
        relay_thread.join(timeout=3.0)
        vm_server.shutdown()
        vm_server.server_close()
        vm_thread.join(timeout=3.0)


def test_live_view_relay_trycloudflare_extraction_atomic_url_file_and_supervisor(
    tmp_path: Path,
):
    """Verify trycloudflare regex, atomic url-file write/clear, and supervisor."""
    import stat
    import sys

    from scripts.bg_live_view_relay import (
        CloudflaredSupervisor,
        clear_stream_url_file,
        extract_trycloudflare_url,
        write_stream_url_file,
    )

    sample_stderr = (
        "2026-12-20T08:00:00Z INF +------------------------------------------------+\n"
        "2026-12-20T08:00:00Z INF |  Your quick Tunnel has been created! Visit it: |\n"
        "2026-12-20T08:00:00Z INF |  https://hearth-rl-live-42.trycloudflare.com  |\n"
        "2026-12-20T08:00:00Z INF +------------------------------------------------+\n"
    )
    assert (
        extract_trycloudflare_url(sample_stderr)
        == "https://hearth-rl-live-42.trycloudflare.com"
    )
    assert extract_trycloudflare_url("no tunnel url here") is None
    assert extract_trycloudflare_url("http://insecure.trycloudflare.com") is None

    url_file = tmp_path / "nested" / "live-stream-url.txt"
    written = write_stream_url_file(
        url_file, "https://hearth-rl-live-42.trycloudflare.com"
    )
    assert written == "https://hearth-rl-live-42.trycloudflare.com/stream.mjpg"
    assert url_file.read_text(encoding="utf-8") == f"{written}\n"
    # No leftover temp files in directory
    assert [p.name for p in url_file.parent.iterdir()] == ["live-stream-url.txt"]

    clear_stream_url_file(url_file)
    assert url_file.read_text(encoding="utf-8") == ""

    # End-to-end supervisor test with a tiny fake cloudflared script:
    # run #1 emits URL #1 and exits; run #2 emits URL #2 and stays alive until SIGTERM.
    state_counter = tmp_path / "cf_runs.txt"
    fake_cf = tmp_path / "fake_cloudflared.py"
    fake_cf.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, signal, sys, time\n"
        f"counter = pathlib.Path({str(state_counter)!r})\n"
        "run_idx = int(counter.read_text()) + 1 if counter.exists() else 1\n"
        "counter.write_text(str(run_idx))\n"
        "if run_idx == 1:\n"
        "    print('INF | https://alpha-run-1.trycloudflare.com |',\n"
        "          file=sys.stderr, flush=True)\n"
        "    time.sleep(0.05)\n"
        "    sys.exit(1)\n"
        "print('INF | https://beta-run-2.trycloudflare.com |',\n"
        "      file=sys.stderr, flush=True)\n"
        "stop = False\n"
        "def _term(_s, _f):\n"
        "    global stop\n"
        "    stop = True\n"
        "signal.signal(signal.SIGTERM, _term)\n"
        "while not stop:\n"
        "    time.sleep(0.05)\n",
        encoding="utf-8",
    )
    fake_cf.chmod(fake_cf.stat().st_mode | stat.S_IXUSR)

    seen_urls: list[str | None] = []
    supervisor = CloudflaredSupervisor(
        target_url="http://127.0.0.1:8788",
        url_file=url_file,
        cloudflared_bin=str(fake_cf),
        on_url=seen_urls.append,
        initial_backoff_s=0.05,
        max_backoff_s=0.2,
    )
    supervisor.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if (
                url_file.is_file()
                and url_file.read_text(encoding="utf-8").strip()
                == "https://beta-run-2.trycloudflare.com/stream.mjpg"
            ):
                break
            time.sleep(0.05)
        assert (
            url_file.read_text(encoding="utf-8")
            == "https://beta-run-2.trycloudflare.com/stream.mjpg\n"
        )
        assert "https://alpha-run-1.trycloudflare.com/stream.mjpg" in seen_urls
        assert "https://beta-run-2.trycloudflare.com/stream.mjpg" in seen_urls
        assert supervisor.restart_count >= 1
    finally:
        supervisor.stop()

    assert url_file.read_text(encoding="utf-8") == ""
    assert seen_urls[-1] is None


def test_read_live_stream_url_mtime_cache_and_dynamic_heartbeat_publishing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify mtime-cached read_live_stream_url & zero-restart heartbeat updates."""
    from scripts.bg_live_view_relay import clear_stream_url_file, write_stream_url_file
    from scripts.run_bg_online_rl import build_arg_parser, run_online_rl
    from skydive.agent import BattlegroundsAgent
    from skydive.duplex import (
        build_duplex_telemetry,
        build_stream_telemetry,
    )
    from skydive.telemetry import (
        SupabaseTelemetryClient,
        read_live_stream_url,
        validate_live_stream_url,
    )

    # 1. URL validation allow-list & rejections
    for ok_url in (
        "https://abc-123.trycloudflare.com/stream.mjpg",
        "https://live.cormick.tech/stream.mjpg",
        "https://cormick.tech/bg",
        "https://stream.example.org/bg/stream.mjpg",
        "https://stream.example.org/bg/frame.jpg",
    ):
        assert validate_live_stream_url(ok_url) == ok_url

    for bad_url in (
        None,
        "",
        "   ",
        "http://abc-123.trycloudflare.com/stream.mjpg",
        "https://127.0.0.1:8788/stream.mjpg",
        "https://192.168.64.2:8765/frame.jpg",
        "https://evil.example.org/login",
        "javascript:alert(1)",
        "https://user:pass@abc.trycloudflare.com/stream.mjpg",
    ):
        assert validate_live_stream_url(bad_url) is None

    # 2. mtime cache skips re-reading unchanged file & reloads on atomic rewrite
    url_file = tmp_path / "live-stream-url.txt"
    assert read_live_stream_url(url_file, None) is None
    assert (
        read_live_stream_url(url_file, "https://live.cormick.tech/stream.mjpg")
        == "https://live.cormick.tech/stream.mjpg"
    )

    write_stream_url_file(url_file, "https://first-tunnel.trycloudflare.com")
    read_calls = 0
    orig_read_text = Path.read_text

    def _counting_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal read_calls
        if self == url_file:
            read_calls += 1
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _counting_read_text)

    assert (
        read_live_stream_url(url_file, None)
        == "https://first-tunnel.trycloudflare.com/stream.mjpg"
    )
    assert read_calls == 1
    assert (
        read_live_stream_url(url_file, None)
        == "https://first-tunnel.trycloudflare.com/stream.mjpg"
    )
    assert read_calls == 1  # served from mtime cache

    # Atomic replace with new tunnel URL immediately invalidates cache
    write_stream_url_file(url_file, "https://second-tunnel.trycloudflare.com")
    assert (
        read_live_stream_url(url_file, None)
        == "https://second-tunnel.trycloudflare.com/stream.mjpg"
    )
    assert read_calls == 2

    # Clearing file returns None (standby)
    clear_stream_url_file(url_file)
    assert read_live_stream_url(url_file, None) is None
    assert read_calls == 3

    # 3. build_stream_telemetry & build_duplex_telemetry carry live_mjpeg_url cleanly
    mjpeg_only = build_stream_telemetry(
        live_mjpeg_url="https://second-tunnel.trycloudflare.com/stream.mjpg"
    )
    assert mjpeg_only == {
        "provider": "mjpeg",
        "bilibili_room_id": None,
        "youtube_video_id": None,
        "live_mjpeg_url": "https://second-tunnel.trycloudflare.com/stream.mjpg",
    }
    combined = build_stream_telemetry(
        bilibili_room_id="22637261",
        live_mjpeg_url="https://second-tunnel.trycloudflare.com/stream.mjpg",
    )
    assert combined == {
        "provider": "bilibili",
        "bilibili_room_id": "22637261",
        "youtube_video_id": None,
        "live_mjpeg_url": "https://second-tunnel.trycloudflare.com/stream.mjpg",
    }
    assert build_duplex_telemetry(enabled=True, stream=combined)["stream"] == combined

    # 4. Dynamic hot-reload inside BattlegroundsAgent heartbeats (zero restart)
    write_stream_url_file(url_file, "https://hb-one.trycloudflare.com")
    agent = BattlegroundsAgent(
        stream_bilibili_room="22637261",
        stream_url_file=url_file,
    )
    snap_1 = agent._attach_duplex_snapshot({"turn": 1}, controller=None)
    assert snap_1["duplex"]["stream"]["bilibili_room_id"] == "22637261"
    assert (
        snap_1["duplex"]["stream"]["live_mjpeg_url"]
        == "https://hb-one.trycloudflare.com/stream.mjpg"
    )

    write_stream_url_file(url_file, "https://hb-two.trycloudflare.com")
    snap_2 = agent._attach_duplex_snapshot({"turn": 2}, controller=None)
    assert (
        snap_2["duplex"]["stream"]["live_mjpeg_url"]
        == "https://hb-two.trycloudflare.com/stream.mjpg"
    )

    clear_stream_url_file(url_file)
    snap_3 = agent._attach_duplex_snapshot({"turn": 3}, controller=None)
    assert "live_mjpeg_url" not in snap_3["duplex"]["stream"]
    assert snap_3["duplex"]["stream"]["bilibili_room_id"] == "22637261"

    # 5. End-to-end run_bg_online_rl CLI flags & Supabase heartbeat publication
    parser = build_arg_parser()
    parsed_cli = parser.parse_args(
        [
            "--stream-url-file",
            str(url_file),
            "--stream-live-url",
            "https://live.cormick.tech/stream.mjpg",
        ]
    )
    assert parsed_cli.stream_url_file == url_file
    assert parsed_cli.stream_live_url == "https://live.cormick.tech/stream.mjpg"

    write_stream_url_file(url_file, "https://runner-live.trycloudflare.com")
    status_posts: list[dict[str, Any]] = []

    def _capture_status(request: httpx.Request) -> httpx.Response:
        table = request.url.path.rsplit("/", 1)[-1]
        if table == "bg_agent_status":
            status_posts.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(201)

    orig_client_cls = SupabaseTelemetryClient

    def _patched_telemetry_client(db_path: Path | str, **kwargs: Any) -> Any:
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_capture_status))
        return orig_client_cls(
            db_path,
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
            **kwargs,
        )

    monkeypatch.setattr(
        "scripts.run_bg_online_rl.SupabaseTelemetryClient",
        _patched_telemetry_client,
    )

    with _FakeArchon() as fake:
        out_dir = tmp_path / "live_url_rl_run"
        run_args = parser.parse_args(
            [
                "--mode",
                "dry-run",
                "--archon-url",
                fake.url,
                "--dry-run-turns",
                "1",
                "--max-matches",
                "1",
                "--stream-bilibili-room",
                "22637261",
                "--stream-url-file",
                str(url_file),
                "--output",
                str(out_dir),
            ]
        )
        asyncio.run(run_online_rl(run_args))

    assert len(status_posts) >= 2
    for post in status_posts:
        stream_block = post["current_board"]["duplex"]["stream"]
        assert stream_block["bilibili_room_id"] == "22637261"
        assert (
            stream_block["live_mjpeg_url"]
            == "https://runner-live.trycloudflare.com/stream.mjpg"
        )


def test_supabase_realtime_presence_ping_ttl_and_frame_size_bound():
    """Verify Phoenix presence/ping TTL tracking, CLI flags, and <=200KB frame cap."""
    import base64
    import io

    import numpy as np
    from PIL import Image

    from scripts.bg_live_view_relay import (
        MAX_BROADCAST_B64_BYTES,
        FrameRelayHub,
        SupabaseRealtimeVideoPublisher,
        build_arg_parser,
        build_supabase_realtime_ws_url,
        prepare_broadcast_jpeg,
    )

    # 1. CLI flags & defaults
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--supabase-broadcast",
            "--supabase-url",
            "https://demo-proj.supabase.co",
            "--supabase-key",
            "sb_test_key_123",
            "--supabase-channel",
            "bg-live-video",
            "--broadcast-fps",
            "9.0",
            "--broadcast-width",
            "800",
            "--broadcast-height",
            "450",
            "--broadcast-quality",
            "62",
            "--viewer-ttl-seconds",
            "15.0",
        ]
    )
    assert args.supabase_broadcast is True
    assert args.supabase_channel == "bg-live-video"
    assert args.broadcast_width == 800
    assert args.broadcast_height == 450
    assert args.broadcast_quality == 62
    assert args.viewer_ttl_seconds == 15.0

    # 2. WS URL builder & secret redaction
    full_ws, redacted_ws = build_supabase_realtime_ws_url(
        "https://demo-proj.supabase.co", "sb_secret_xyz"
    )
    assert full_ws == (
        "wss://demo-proj.supabase.co/realtime/v1/websocket"
        "?apikey=sb_secret_xyz&vsn=1.0.0"
    )
    assert "sb_secret_xyz" not in redacted_ws
    assert redacted_ws.startswith(
        "wss://demo-proj.supabase.co/realtime/v1/websocket?"
    )

    # 3. Presence + viewer_ping TTL tracking (excluding self "relay-host")
    hub = FrameRelayHub(
        vm_url="http://127.0.0.1:1",
        active_fps=3.0,
        idle_fps=0.25,
    )
    pub = SupabaseRealtimeVideoPublisher(
        hub=hub,
        supabase_url="https://demo-proj.supabase.co",
        supabase_key="sb_secret_xyz",
        channel="bg-live-video",
        broadcast_fps=9.0,  # clamped to max safe 4.0
        viewer_ttl_seconds=20.0,
    )
    try:
        assert pub.broadcast_fps == pytest.approx(4.0)
        pub._connected = True
        t = 100.0

        # Own presence key "relay-host" must NOT count as a viewer
        assert (
            pub.handle_message(
                {
                    "event": "presence_state",
                    "payload": {"relay-host": {"metas": [{"phx_ref": "1"}]}},
                },
                now=t,
            )
            == 0
        )
        assert hub.current_poll_fps(now=t) == pytest.approx(0.25)

        # Presence join -> 1 viewer, wakes VM demand to broadcast_fps
        assert (
            pub.handle_message(
                {
                    "event": "presence_state",
                    "payload": {
                        "relay-host": {"metas": [{"phx_ref": "1"}]},
                        "viewer-a": {"metas": [{"phx_ref": "2"}]},
                    },
                },
                now=t,
            )
            == 1
        )
        assert hub.current_poll_fps(now=t) == pytest.approx(4.0)

        # presence_diff join + viewer_ping (deduped for viewer-a, new for viewer-c)
        assert (
            pub.handle_message(
                {
                    "event": "presence_diff",
                    "payload": {
                        "joins": {
                            "viewer-b": {"metas": [{"phx_ref": "3"}]},
                            "relay-host": {"metas": [{"phx_ref": "1"}]},
                        },
                        "leaves": {},
                    },
                },
                now=t + 1.0,
            )
            == 2
        )
        assert (
            pub.handle_message(
                {
                    "event": "broadcast",
                    "payload": {
                        "type": "broadcast",
                        "event": "viewer_ping",
                        "payload": {"viewer_id": "viewer-a"},
                    },
                },
                now=t + 2.0,
            )
            == 2
        )
        assert (
            pub.handle_message(
                {
                    "event": "broadcast",
                    "payload": {
                        "type": "broadcast",
                        "event": "viewer_ping",
                        "payload": {"viewer_id": "viewer-c"},
                    },
                },
                now=t + 2.0,
            )
            == 3
        )

        # Leave viewer-b -> 2 viewers
        assert (
            pub.handle_message(
                {
                    "event": "presence_diff",
                    "payload": {
                        "joins": {},
                        "leaves": {"viewer-b": {"metas": [{"phx_ref": "3"}]}},
                    },
                },
                now=t + 3.0,
            )
            == 2
        )

        # After TTL (t + 22.5 > t + 2.0 + 20.0), viewer-c expires; viewer-a remains
        assert pub.sync_demand(now=t + 22.5) == 1
        assert hub.current_poll_fps(now=t + 22.5) == pytest.approx(4.0)

        # Leave viewer-a -> 0 viewers -> hub returns to idle_fps
        assert (
            pub.handle_message(
                {
                    "event": "presence_diff",
                    "payload": {
                        "joins": {},
                        "leaves": {"viewer-a": {"metas": [{"phx_ref": "2"}]}},
                    },
                },
                now=t + 23.0,
            )
            == 0
        )
        assert hub.current_poll_fps(now=t + 23.0) == pytest.approx(0.25)

        # 4. Frame broadcast JSON contract & strict <= 200 KB base64 bound
        rng = np.random.default_rng(7)
        noisy = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
        raw_buf = io.BytesIO()
        Image.fromarray(noisy, mode="RGB").save(raw_buf, format="JPEG", quality=95)
        big_jpeg = raw_buf.getvalue()

        msg = pub.build_frame_broadcast_message(
            big_jpeg, seq=42, viewers=2, ts=1700000000.5
        )
        assert msg["topic"] == "realtime:bg-live-video"
        assert msg["event"] == "broadcast"
        assert msg["ref"] is None
        outer = msg["payload"]
        assert outer["type"] == "broadcast"
        assert outer["event"] == "frame"
        inner = outer["payload"]
        assert inner["mime"] == "image/jpeg"
        assert inner["w"] <= 800
        assert inner["h"] <= 450
        assert inner["seq"] == 42
        assert inner["ts"] == pytest.approx(1700000000.5)
        assert inner["fps"] == pytest.approx(4.0)
        assert inner["viewers"] == 2
        assert len(inner["b64"]) <= MAX_BROADCAST_B64_BYTES
        decoded = base64.b64decode(inner["b64"])
        assert decoded[:2] == b"\xff\xd8"
        assert decoded[-2:] == b"\xff\xd9"

        # Tight cap triggers iterative quality/size reduction
        tight_b64, tw, th = prepare_broadcast_jpeg(
            big_jpeg, max_width=800, max_height=450, quality=80, max_b64_bytes=16000
        )
        assert len(tight_b64) <= 16000
        assert tw <= 800 and th <= 450
    finally:
        hub.stop()


def test_supabase_realtime_ws_idle_gating_broadcast_and_health_secret_safety():
    """End-to-end Phoenix WS: idle gating, presence/ping broadcast, safe /health."""
    import base64
    from http import HTTPStatus
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import websockets

    from scripts.bg_live_view_relay import (
        MAX_BROADCAST_B64_BYTES,
        FrameRelayHub,
        SupabaseRealtimeVideoPublisher,
        create_relay_server,
    )

    secret_key = "sb_service_role_SUPER_SECRET_987654321"
    jpegs = [
        _make_test_jpeg((15, 30, 60)),
        _make_test_jpeg((70, 25, 30)),
        _make_test_jpeg((20, 80, 40)),
    ]
    vm_calls = {"count": 0}
    vm_lock = threading.Lock()

    class _MockVMHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            with vm_lock:
                idx = vm_calls["count"]
                vm_calls["count"] += 1
            payload = json.dumps(
                {
                    "image_b64": base64.b64encode(jpegs[idx % len(jpegs)]).decode(
                        "ascii"
                    )
                }
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

    vm_server = ThreadingHTTPServer(("127.0.0.1", 0), _MockVMHandler)
    vm_server.daemon_threads = True
    vm_port = vm_server.server_address[1]
    vm_thread = threading.Thread(target=vm_server.serve_forever, daemon=True)
    vm_thread.start()

    # Local mock Phoenix WebSocket server running on its own asyncio thread
    ws_records: dict[str, Any] = {
        "joins": [],
        "heartbeats": [],
        "broadcasts": [],
        "path": "",
        "active_ws": None,
    }
    ws_ready = threading.Event()
    ws_joined = threading.Event()
    ws_stop_holder: dict[str, Any] = {"loop": None, "stop_ev": None, "port": 0}

    def _run_mock_phoenix() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        stop_ev = asyncio.Event()
        ws_stop_holder["loop"] = loop
        ws_stop_holder["stop_ev"] = stop_ev

        async def _handler(websocket: Any) -> None:
            ws_records["active_ws"] = websocket
            ws_records["path"] = getattr(websocket.request, "path", "")
            async for raw in websocket:
                msg = json.loads(raw)
                ev = msg.get("event")
                if ev == "phx_join":
                    ws_records["joins"].append(msg)
                    await websocket.send(
                        json.dumps(
                            {
                                "topic": msg["topic"],
                                "event": "phx_reply",
                                "payload": {"status": "ok", "response": {}},
                                "ref": msg.get("ref"),
                            }
                        )
                    )
                    await websocket.send(
                        json.dumps(
                            {
                                "topic": msg["topic"],
                                "event": "presence_state",
                                "payload": {
                                    "relay-host": {"metas": [{"phx_ref": "self"}]}
                                },
                                "ref": None,
                            }
                        )
                    )
                    ws_joined.set()
                elif ev == "heartbeat":
                    ws_records["heartbeats"].append(msg)
                    await websocket.send(
                        json.dumps(
                            {
                                "topic": "phoenix",
                                "event": "phx_reply",
                                "payload": {"status": "ok", "response": {}},
                                "ref": msg.get("ref"),
                            }
                        )
                    )
                elif ev == "broadcast":
                    ws_records["broadcasts"].append(msg)

        async def _serve() -> None:
            async with websockets.serve(_handler, "127.0.0.1", 0) as srv:
                ws_stop_holder["port"] = srv.sockets[0].getsockname()[1]
                ws_ready.set()
                await stop_ev.wait()

        try:
            loop.run_until_complete(_serve())
        finally:
            loop.close()

    ws_thread = threading.Thread(target=_run_mock_phoenix, daemon=True)
    ws_thread.start()
    assert ws_ready.wait(timeout=3.0)
    ws_port = ws_stop_holder["port"]

    def _push_to_client(payload: dict[str, Any]) -> None:
        loop = ws_stop_holder["loop"]
        ws = ws_records["active_ws"]
        assert loop is not None and ws is not None
        fut = asyncio.run_coroutine_threadsafe(ws.send(json.dumps(payload)), loop)
        fut.result(timeout=2.0)

    hub = FrameRelayHub(
        vm_url=f"http://127.0.0.1:{vm_port}",
        active_fps=3.0,
        idle_fps=0.25,
        stale_after_seconds=10.0,
        upstream_timeout_s=1.0,
    )
    pub = SupabaseRealtimeVideoPublisher(
        hub=hub,
        supabase_url=f"http://127.0.0.1:{ws_port}",
        supabase_key=secret_key,
        channel="bg-live-video",
        broadcast_fps=4.0,
        broadcast_width=800,
        broadcast_height=450,
        broadcast_quality=62,
        viewer_ttl_seconds=0.35,
        heartbeat_interval_s=0.5,
        initial_backoff_s=0.1,
        max_backoff_s=0.5,
    )
    relay = create_relay_server(host="127.0.0.1", port=0, hub=hub)
    relay_port = relay.server_address[1]
    relay_url = f"http://127.0.0.1:{relay_port}"

    hub.start()
    pub.start()
    relay_thread = threading.Thread(
        target=relay.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    relay_thread.start()

    try:
        assert ws_joined.wait(timeout=4.0)
        assert f"apikey={secret_key}" in ws_records["path"]
        assert "vsn=1.0.0" in ws_records["path"]
        assert len(ws_records["joins"]) == 1
        join_msg = ws_records["joins"][0]
        assert join_msg["topic"] == "realtime:bg-live-video"
        assert join_msg["payload"] == {
            "config": {
                "broadcast": {"self": False, "ack": False},
                "presence": {"key": "relay-host"},
            }
        }

        with httpx.Client(timeout=3.0, trust_env=False) as client:
            # 1. Zero-viewer idle gating: 0 broadcasts sent & hub remains at idle_fps
            time.sleep(0.6)
            assert len(ws_records["broadcasts"]) == 0
            assert len(ws_records["heartbeats"]) >= 1
            h_idle_resp = client.get(f"{relay_url}/health")
            assert h_idle_resp.status_code == 200
            h_idle = h_idle_resp.json()
            assert h_idle["supabase_enabled"] is True
            assert h_idle["supabase_connected"] is True
            assert h_idle["supabase_viewers"] == 0
            assert h_idle["supabase_frames_sent"] == 0
            assert h_idle["current_poll_fps"] == pytest.approx(0.25)
            assert secret_key not in h_idle_resp.text
            assert "apikey" not in h_idle_resp.text

            # 2. Viewer joins via presence_diff + viewer_ping -> starts broadcasting
            _push_to_client(
                {
                    "topic": "realtime:bg-live-video",
                    "event": "presence_diff",
                    "payload": {
                        "joins": {"viewer-1": {"metas": [{"phx_ref": "v1"}]}},
                        "leaves": {},
                    },
                    "ref": None,
                }
            )
            _push_to_client(
                {
                    "topic": "realtime:bg-live-video",
                    "event": "broadcast",
                    "payload": {
                        "type": "broadcast",
                        "event": "viewer_ping",
                        "payload": {"viewer_id": "viewer-2"},
                    },
                    "ref": None,
                }
            )

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and len(ws_records["broadcasts"]) < 2:
                time.sleep(0.05)

            assert len(ws_records["broadcasts"]) >= 2
            frame_msg = ws_records["broadcasts"][0]
            assert frame_msg["topic"] == "realtime:bg-live-video"
            assert frame_msg["event"] == "broadcast"
            assert frame_msg["ref"] is None
            assert frame_msg["payload"]["type"] == "broadcast"
            assert frame_msg["payload"]["event"] == "frame"
            fp = frame_msg["payload"]["payload"]
            assert fp["mime"] == "image/jpeg"
            assert len(fp["b64"]) <= MAX_BROADCAST_B64_BYTES
            raw_jpg = base64.b64decode(fp["b64"])
            assert raw_jpg[:2] == b"\xff\xd8"
            assert raw_jpg[-2:] == b"\xff\xd9"
            assert fp["w"] <= 800 and fp["h"] <= 450
            assert fp["fps"] == pytest.approx(4.0)
            assert fp["viewers"] >= 1

            h_live_resp = client.get(f"{relay_url}/health")
            h_live = h_live_resp.json()
            assert h_live["supabase_enabled"] is True
            assert h_live["supabase_connected"] is True
            assert h_live["supabase_viewers"] >= 1
            assert h_live["supabase_frames_sent"] >= 2
            assert h_live["current_poll_fps"] == pytest.approx(4.0)
            assert secret_key not in h_live_resp.text

            # 3. Presence leaves + ping TTL expires -> returns to 0 viewers & idle_fps
            _push_to_client(
                {
                    "topic": "realtime:bg-live-video",
                    "event": "presence_diff",
                    "payload": {
                        "joins": {},
                        "leaves": {"viewer-1": {"metas": [{"phx_ref": "v1"}]}},
                    },
                    "ref": None,
                }
            )
            time.sleep(0.55)
            h_back = client.get(f"{relay_url}/health").json()
            assert h_back["supabase_viewers"] == 0
            assert h_back["current_poll_fps"] == pytest.approx(0.25)
            sent_after_idle = len(ws_records["broadcasts"])
            time.sleep(0.4)
            assert len(ws_records["broadcasts"]) == sent_after_idle
    finally:
        pub.stop()
        hub.stop()
        relay.shutdown()
        relay.server_close()
        relay_thread.join(timeout=3.0)
        if ws_stop_holder["loop"] is not None and ws_stop_holder["stop_ev"] is not None:
            ws_stop_holder["loop"].call_soon_threadsafe(ws_stop_holder["stop_ev"].set)
        ws_thread.join(timeout=3.0)
        vm_server.shutdown()
        vm_server.server_close()
        vm_thread.join(timeout=3.0)


def test_aspect_ratio_projection_1920x933_1080p_1440x900_and_gameplay():
    from skydive.duplex import (
        BATTLEGROUNDS_MENU_COORDS,
        BG_LOBBY_PLAY_COORDS,
        SAFE_BACK_COORDS,
    )
    from skydive.executor import (
        UI_REFERENCE_ASPECT,
        VMHttpExecutor,
        normalized_to_pixel,
        project_reference_coords,
    )
    from skydive.power_log import TimewarpedOffer

    # Measured glowing blue 开始 Play button bbox from live_stuck_check.jpg (1920x933)
    live_play_bbox_x = (0.6800, 0.7612)
    live_play_bbox_y = (0.7111, 0.8800)
    live_play_center = (0.7206, 0.7956)

    geom_live = BoardGeometry(1920.0, 933.0)
    geom_1080 = BoardGeometry(1920.0, 1080.0)
    geom_1440 = BoardGeometry(1440.0, 900.0)
    geom_1428 = BoardGeometry(1428.0, 963.0)

    # 1. Projected BG_LOBBY_PLAY_COORDS hits dead-center of live_stuck_check.jpg
    #    开始 button on 1920x933 AND matches exact geometry on 1080p, 1440x900, 1428x963
    p_live = project_reference_coords(*BG_LOBBY_PLAY_COORDS, geom_live)
    assert live_play_bbox_x[0] <= p_live[0] <= live_play_bbox_x[1]
    assert live_play_bbox_y[0] <= p_live[1] <= live_play_bbox_y[1]
    assert abs(p_live[0] - live_play_center[0]) < 0.002
    assert abs(p_live[1] - live_play_center[1]) < 0.002
    px_live = normalized_to_pixel(p_live[0], p_live[1], geom_live)
    assert 1305.0 <= px_live.x <= 1461.0
    assert 663.0 <= px_live.y <= 821.0

    # 1920x1080 (exact 16:9 reference) -> identity
    p_1080 = project_reference_coords(*BG_LOBBY_PLAY_COORDS, geom_1080)
    assert p_1080 == BG_LOBBY_PLAY_COORDS

    # 1440x900 (16:10, narrower than 16:9) -> expands outward symmetrically
    p_1440 = project_reference_coords(*BG_LOBBY_PLAY_COORDS, geom_1440)
    expected_1440_x = round(
        0.5 + (BG_LOBBY_PLAY_COORDS[0] - 0.5) * (UI_REFERENCE_ASPECT / 1.6), 4
    )
    assert p_1440 == (expected_1440_x, BG_LOBBY_PLAY_COORDS[1])
    assert p_1440[0] > p_1080[0] > p_live[0]

    # 1428x963 (legacy windowed Mac) -> recovers ~0.8057
    p_1428 = project_reference_coords(*BG_LOBBY_PLAY_COORDS, geom_1428)
    assert abs(p_1428[0] - 0.8057) < 0.002

    # Horizontally centered coordinates (x=0.50) stay invariant across all aspect ratios
    for g in (geom_live, geom_1080, geom_1440, geom_1428):
        assert project_reference_coords(*BATTLEGROUNDS_MENU_COORDS, g) == (0.5, 0.375)

    # Extreme aspect clamping stays safely within [0.01, 0.99]
    clamped_narrow = project_reference_coords(
        *SAFE_BACK_COORDS, BoardGeometry(500.0, 1000.0)
    )
    assert 0.01 <= clamped_narrow[0] <= 0.99
    assert clamped_narrow[0] == 0.99

    # 2. Gameplay buttons & Timewarped cards project on 1920x933 vs 16:9 vs 16:10
    for name, fn_name, ref_16_10_x, ref_y in (
        ("UPGRADE", "upgrade_button", 512.0 / 1280.0, 131.0 / 720.0),
        ("REFRESH", "refresh_button", 764.0 / 1280.0, 131.0 / 720.0),
        ("FREEZE", "freeze_button", 842.0 / 1280.0, 118.0 / 720.0),
        ("HERO_POWER", "hero_power_button", 756.0 / 1280.0, 578.0 / 720.0),
        ("END_TURN", "end_turn_button", 1078.0 / 1280.0, 329.0 / 720.0),
    ):
        pt_live = getattr(geom_live, fn_name)()
        pt_1080 = getattr(geom_1080, fn_name)()
        pt_1440 = getattr(geom_1440, fn_name)()
        exp_live_x = 0.5 + (ref_16_10_x - 0.5) * (1.6 / (1920.0 / 933.0))
        exp_1080_x = 0.5 + (ref_16_10_x - 0.5) * (1.6 / (16.0 / 9.0))
        assert abs(pt_live.x / 1920.0 - exp_live_x) < 1e-3, name
        assert abs(pt_1080.x / 1920.0 - exp_1080_x) < 1e-3, name
        assert abs(pt_1440.x / 1440.0 - ref_16_10_x) < 1e-3, name
        assert abs(pt_live.y / 933.0 - ref_y) < 1e-3, name

    # END_TURN on 1920x933 (~0.766) stays well inside the 4:3 board edge (~0.824)
    assert geom_live.end_turn_button().x / 1920.0 < 0.78

    # BUY_TIMEWARPED cards remain symmetric and properly spaced on 1920x933
    tw_state = BattlegroundsState(
        turn=9,
        phase="recruiting",
        is_timewarped_shop=True,
        chronum_left=2,
        chronum_max=2,
        timewarped_cards=[
            TimewarpedOffer(6000 + i, f"BG34_T_{i}", f"TW {i}", i, "MINION", 1, 5, 5)
            for i in range(5)
        ],
    )
    tw_actions = generate_legal_actions(tw_state)
    c0 = action_to_commands(tw_actions[0], tw_state, geom_live)[0]
    c2 = action_to_commands(tw_actions[2], tw_state, geom_live)[0]
    c4 = action_to_commands(tw_actions[4], tw_state, geom_live)[0]
    assert abs(c2.x1 / 1920.0 - 0.5) < 1e-3
    assert abs((c0.x1 + c4.x1) / (2.0 * 1920.0) - 0.5) < 1e-3
    # Card spacing contracts by 1.6 / (1920/933) = 0.7775 -> ~0.0638
    assert abs((c4.x1 - c0.x1) / (4.0 * 1920.0) - 0.0638) < 0.002

    # 3. VMHttpExecutor dynamically updates geometry from /health on window resize
    bounds_seq = [
        {"width": 1920.0, "height": 933.0, "offset_x": 0.0, "offset_y": 0.0},
        {"width": 1440.0, "height": 900.0, "offset_x": 40.0, "offset_y": 28.0},
    ]
    call_idx = {"n": 0}

    def _health_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            b = bounds_seq[min(call_idx["n"], len(bounds_seq) - 1)]
            call_idx["n"] += 1
            return httpx.Response(200, json={"ok": True, "hearthstone_window": b})
        return httpx.Response(200, json={"ok": True})

    async def _check_dynamic_health() -> None:
        ex = VMHttpExecutor("http://192.168.64.2:8765")
        await ex.aclose()
        ex._client = httpx.AsyncClient(
            base_url="http://192.168.64.2:8765",
            transport=httpx.MockTransport(_health_transport),
        )
        try:
            await ex.health()
            assert (ex.geometry.width, ex.geometry.height) == (1920.0, 933.0)
            end_wide = ex.geometry.end_turn_button()
            await ex.health()
            assert (
                ex.geometry.width,
                ex.geometry.height,
                ex.geometry.offset_x,
                ex.geometry.offset_y,
            ) == (1440.0, 900.0, 40.0, 28.0)
            end_16_10 = ex.geometry.end_turn_button()
            assert abs(end_wide.x / 1920.0 - 0.7661) < 0.002
            assert abs((end_16_10.x - 40.0) / 1440.0 - 0.8422) < 0.002
        finally:
            await ex.aclose()

    asyncio.run(_check_dynamic_health())


def test_vlm_grounding_no_double_projection_and_dynamic_fallback():
    from skydive.duplex import (
        BG_LOBBY_PLAY_COORDS,
        DuplexStreamController,
        apply_lobby_safety_guardrail,
        parse_ui_action,
    )
    from skydive.executor import project_reference_coords

    geom_live = BoardGeometry(1920.0, 933.0, 10.0, 20.0)
    geom_ultrawide = BoardGeometry(2560.0, 1080.0, 0.0, 0.0)

    # 1. VLM raw coords on BG_LOBBY / MAIN_MENU (centered band) / HERO_SELECT / POPUP
    #    must NEVER be overwritten or double-projected
    raw_cases = [
        (
            geom_live,
            "<think>Blue 开始 button visible at (0.721, 0.796).</think>\n"
            "<screen>BG_LOBBY</screen>\n"
            "<ui_action>CLICK 0.721 0.796</ui_action>",
            (0.721, 0.796),
            False,
        ),
        (
            geom_ultrawide,
            "<think>Blue 开始 button visible on ultrawide.</think>\n"
            "<screen>BG_LOBBY</screen>\n"
            "<ui_action>CLICK 0.691 0.795</ui_action>",
            (0.691, 0.795),
            False,
        ),
        (
            geom_live,
            "<think>Battlegrounds mode button on main menu.</think>\n"
            "<screen>MAIN_MENU</screen>\n"
            "<ui_action>CLICK 0.502 0.382</ui_action>",
            (0.502, 0.382),
            False,
        ),
        (
            geom_live,
            "<think>Selecting hero 2 on ultrawide.</think>\n"
            "<screen>HERO_SELECT</screen>\n"
            "<ui_action>CLICK 0.44 0.50</ui_action>",
            (0.44, 0.50),
            False,
        ),
        (
            geom_live,
            "<think>Safe popup dismiss click.</think>\n"
            "<screen>POPUP</screen>\n"
            "<ui_action>CLICK 0.52 0.15</ui_action>",
            (0.52, 0.15),
            False,
        ),
        (
            geom_live,
            "<think>Battlegrounds lobby with 开始 button.</think>\n"
            "<ui_action>CLICK 0.720 0.795</ui_action>",
            (0.720, 0.795),
            True,
        ),
    ]

    async def _check_no_double_proj() -> None:
        for geom, resp_text, (ex_x, ex_y), expect_guard in raw_cases:
            ex = DryRunExecutor(geometry=geom)
            ctrl = DuplexStreamController(ex)
            guarded = apply_lobby_safety_guardrail(
                parse_ui_action(resp_text), phase="lobby", geometry=geom
            )
            assert guarded.kind == "click"
            assert guarded.x1 == pytest.approx(ex_x)
            assert guarded.y1 == pytest.approx(ex_y)
            assert guarded.guardrail_applied is expect_guard
            await ctrl.execute_ui_action(guarded)
            cmd = ex.history[-1]
            # Exact single mapping to live pixels — ZERO double-projection!
            assert cmd.x1 == pytest.approx(round(geom.offset_x + ex_x * geom.width, 2))
            assert cmd.y1 == pytest.approx(round(geom.offset_y + ex_y * geom.height, 2))

    asyncio.run(_check_no_double_proj())

    # 2. Fallback paths (e.g. mistagged BG_INTRO clicking off-target, or GAME_OVER)
    #    project reference coords ONCE to live geometry
    off_target_intro = parse_ui_action(
        '<think>Shows 开始 Play button.</think>\n'
        "<screen>BG_INTRO</screen>\n"
        "<ui_action>CLICK 0.15 0.25</ui_action>"
    )
    projected_fb = apply_lobby_safety_guardrail(
        off_target_intro, phase="lobby", geometry=geom_live
    )
    expected_fb = project_reference_coords(*BG_LOBBY_PLAY_COORDS, geom_live)
    assert projected_fb.screen == "BG_LOBBY"
    assert (projected_fb.x1, projected_fb.y1) == expected_fb
    assert 0.6800 <= projected_fb.x1 <= 0.7612


def test_base_model_ui_grounding_headers_and_bg_lobby_gameover_guard():
    import io
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from openai.types.chat import ChatCompletion
    from PIL import Image, ImageDraw

    from skydive.duplex import (
        DuplexStreamController,
        FrameDiffGate,
        apply_lobby_safety_guardrail,
        detect_bg_lobby_play_button,
        parse_ui_action,
    )

    # 2. Synthetic BG_LOBBY frame at 1920x933 triggers detect_bg_lobby_play_button
    #    while desaturated GAME_OVER & solid blue screens return None
    def _make_bg_lobby_jpeg_1920x933() -> bytes:
        w, h = 640, 360
        img = Image.new("RGB", (w, h), (42, 30, 22))
        draw = ImageDraw.Draw(img)
        # Wooden BG panel + glowing round cyan-blue 开始 button at (0.720, 0.795)
        draw.rectangle([int(w * 0.18), 0, int(w * 0.82), h], fill=(95, 72, 48))
        cx, cy = int(w * 0.7206), int(h * 0.7956)
        rx, ry = int(w * 0.041), int(h * 0.085)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(40, 195, 255))
        draw.ellipse(
            [cx - rx // 2, cy - ry // 2, cx + rx // 2, cy + ry // 2],
            fill=(220, 235, 245),
        )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def _make_desaturated_gameover_jpeg() -> bytes:
        img = Image.new("RGB", (640, 360), (92, 88, 85))
        draw = ImageDraw.Draw(img)
        draw.ellipse([240, 100, 400, 260], fill=(130, 124, 118))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    geom_live = BoardGeometry(1920.0, 933.0)
    lobby_jpg = _make_bg_lobby_jpeg_1920x933()
    gameover_jpg = _make_desaturated_gameover_jpeg()
    solid_blue_jpg = _solid_jpeg((20, 180, 255))

    detected = detect_bg_lobby_play_button(lobby_jpg, geom_live)
    assert detected is not None
    assert 0.6800 <= detected[0] <= 0.7612
    assert 0.7111 <= detected[1] <= 0.8800
    assert detect_bg_lobby_play_button(gameover_jpg, geom_live) is None
    assert detect_bg_lobby_play_button(solid_blue_jpg, geom_live) is None

    # 3. Visual UI grounding asks archon for base weights + no RL recording
    #    (`x-archon-adapter: base`, `x-archon-record: 0`), never a repetition
    #    penalty, and the visual guard rescues a BG_LOBBY -> GAME_OVER misclass
    seen_upstream_headers: list[dict[str, str] | None] = []
    seen_upstream_kwargs: list[dict[str, Any]] = []

    async def _run_base_model_and_guard() -> None:
        call_n = {"n": 0}

        async def _fake_upstream(**kw: Any) -> ChatCompletion:
            call_n["n"] += 1
            seen_upstream_headers.append(kw.get("extra_headers"))
            seen_upstream_kwargs.append(kw)
            if call_n["n"] == 1:
                # Simulate misclassified GAME_OVER on real BG_LOBBY frame
                content = (
                    "<think>Looks like end of match.</think>\n"
                    "<screen>GAME_OVER</screen>\n"
                    "<ui_action>CLICK 0.20 0.50</ui_action>"
                )
            else:
                content = (
                    "<think>Click Play.</think>\n"
                    "<screen>BG_LOBBY</screen>\n"
                    "<ui_action>CLICK 0.721 0.795</ui_action>"
                )
            return ChatCompletion.model_validate(
                {
                    "id": f"ui-{call_n['n']}",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                }
            )

        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(side_effect=_fake_upstream)
                )
            )
        )
        ex = DryRunExecutor(
            geometry=geom_live,
            frame_provider=lambda _w, _h, _q, _s: lobby_jpg,
        )
        ctrl = DuplexStreamController(
            ex,
            diff_gate=FrameDiffGate(max_idle_interval_s=0.0),
            stuck_click_threshold=3,
        )
        res = await ctrl.step_visual_ui_grounding(
            client, "default", phase="lobby", force=True
        )
        assert res["ok"] is True
        # VisualGuard rescued GAME_OVER -> BG_LOBBY right on the blue 开始 button!
        assert res["screen"] == "BG_LOBBY"
        assert 0.6800 <= res["parsed"].x1 <= 0.7612
        assert 0.7111 <= res["parsed"].y1 <= 0.8800
        assert seen_upstream_headers[0] == {
            "x-archon-adapter": "base",
            "x-archon-record": "0",
        }
        assert "extra_body" not in seen_upstream_kwargs[0]

        # Explicit use_base_model=False keeps the policy adapter, still unrecorded
        res2 = await ctrl.step_visual_ui_grounding(
            client,
            "default",
            phase="lobby",
            force=True,
            use_base_model=False,
        )
        assert res2["ok"] is True
        assert seen_upstream_headers[1] == {"x-archon-record": "0"}
        assert (res2["parsed"].x1, res2["parsed"].y1) == (0.721, 0.795)

        # Opting back into recording on the policy adapter sends no archon headers
        await ctrl.step_visual_ui_grounding(
            client,
            "default",
            phase="lobby",
            force=True,
            use_base_model=False,
            skip_rl_record=False,
        )
        assert seen_upstream_headers[2] is None

    asyncio.run(_run_base_model_and_guard())

    # 4. Stuck recovery on 1920x933 projects BG_LOBBY_PLAY_COORDS inside live 开始 bbox
    ctrl_stuck = DuplexStreamController(
        DryRunExecutor(geometry=geom_live), stuck_click_threshold=3
    )
    raw_go = apply_lobby_safety_guardrail(
        parse_ui_action(
            "<think>End screen.</think>\n"
            "<screen>GAME_OVER</screen>\n"
            "<ui_action>CLICK 0.20 0.50</ui_action>"
        ),
        phase="lobby",
        geometry=geom_live,
    )
    first_recovery = None
    for _ in range(3):
        out_act, trig = ctrl_stuck._apply_stuck_click_safeguard(raw_go, frame_diff=0.0)
        if trig:
            first_recovery = out_act
    assert first_recovery is not None
    assert first_recovery.screen == "BG_LOBBY"
    assert 0.6800 <= first_recovery.x1 <= 0.7612
    assert 0.7111 <= first_recovery.y1 <= 0.8800
    assert abs(first_recovery.x1 - 0.7203) < 0.001


def test_bg_lobby_rating_box_projection_and_ocr_and_vlm_fallback(monkeypatch):
    """Aspect-projected rating ROI, macOS Vision OCR on real frame, and VLM fallback."""
    import io
    import sys
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from openai.types.chat import ChatCompletion
    from PIL import Image

    from skydive.duplex import (
        BG_LOBBY_RATING_BOX_REF,
        DuplexStreamController,
        FrameDiffGate,
        extract_bg_lobby_rating,
        extract_rating_from_text,
        parse_rating_int,
        parse_ui_action,
        project_bg_lobby_rating_box,
    )
    from skydive.executor import BoardGeometry, DryRunExecutor

    # 1. Aspect-projected BG_LOBBY_RATING_BOX_REF on 16:9, 1920x933, 16:10, 4:3
    assert project_bg_lobby_rating_box(None) == BG_LOBBY_RATING_BOX_REF
    assert (
        project_bg_lobby_rating_box(BoardGeometry(1920.0, 1080.0))
        == BG_LOBBY_RATING_BOX_REF
    )
    box_live = project_bg_lobby_rating_box(BoardGeometry(1920.0, 933.0))
    assert abs(box_live[0] - 0.6641) < 0.001
    assert box_live[1] == 0.18
    assert abs(box_live[2] - 0.7764) < 0.001
    assert box_live[3] == 0.255

    box_1610 = project_bg_lobby_rating_box(BoardGeometry(1920.0, 1200.0))
    assert box_1610[0] > BG_LOBBY_RATING_BOX_REF[0]
    assert box_1610[2] > BG_LOBBY_RATING_BOX_REF[2]

    # 2. Strict rating integer validation & <rating> tag parsing
    assert parse_rating_int(0) == 0
    assert parse_rating_int("0") == 0
    assert parse_rating_int("572") == 572
    assert parse_rating_int("6,420") == 6420
    assert parse_rating_int("30000") == 30000
    assert parse_rating_int("") is None
    assert parse_rating_int(None) is None
    assert parse_rating_int(True) is None
    assert parse_rating_int(-10) is None
    assert parse_rating_int("+95") is None
    assert parse_rating_int("-22") is None
    assert parse_rating_int("007") is None
    assert parse_rating_int("30001") is None
    assert parse_rating_int("等级 572") is None

    assert extract_rating_from_text("<rating>572</rating>") == 572
    assert extract_rating_from_text("<think>Clicked 0.72</think>") is None
    parsed = parse_ui_action(
        "<think>Lobby ready.</think>\n"
        "<screen>BG_LOBBY</screen>\n"
        "<rating>572</rating>\n"
        "<ui_action>CLICK 0.721 0.795</ui_action>"
    )
    assert parsed.valid is True
    assert parsed.screen == "BG_LOBBY"
    assert parsed.rating == 572

    # 3. Real macOS Vision OCR on live_stuck_check.jpg (800x450 and 640x360)
    geom_live = BoardGeometry(1920.0, 933.0)
    live_jpg_path = Path(
        "/Users/bear/Library/Application Support/orca/agy-sessions/"
        "4277c71461daaf8a76c64c27e94ecc80/brain/"
        "e62879dd-2cb2-4218-b43b-0048cfc9c027/scratch/live_stuck_check.jpg"
    )
    if sys.platform == "darwin" and live_jpg_path.is_file():
        live_bytes = live_jpg_path.read_bytes()
        assert extract_bg_lobby_rating(live_bytes, geom_live) == 572
        # Verify downscaled duplex 640x360 JPEG q=70 also reads exact 572
        with Image.open(io.BytesIO(live_bytes)) as img:
            buf640 = io.BytesIO()
            img.convert("RGB").resize((640, 360)).save(
                buf640, format="JPEG", quality=70
            )
        assert extract_bg_lobby_rating(buf640.getvalue(), geom_live) == 572

    # 4. Synthetic lobby frame with mocked OCR + VLM <rating> fallback + VisualGuard
    def _make_lobby_jpg() -> bytes:
        img = Image.new("RGB", (640, 360), (62, 42, 24))
        px = img.load()
        assert px is not None
        for y in range(256, 317):
            for x in range(435, 487):
                if ((x - 461) / 26.0) ** 2 + ((y - 286) / 30.0) ** 2 <= 1.0:
                    px[x, y] = (35, 175, 255)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    lobby_jpg = _make_lobby_jpg()
    assert (
        extract_bg_lobby_rating(
            lobby_jpg,
            geom_live,
            ocr_fn=lambda _crop: [("572", 0.99)],
        )
        == 572
    )
    # Non-BG_LOBBY frame without blue play button is gated out without calling OCR
    solid_dark = io.BytesIO()
    Image.new("RGB", (640, 360), (20, 20, 20)).save(solid_dark, format="JPEG")
    called = {"n": 0}

    def _fail_if_called(_crop: Any) -> list[tuple[str, float]]:
        called["n"] += 1
        return [("572", 1.0)]

    assert (
        extract_bg_lobby_rating(
            solid_dark.getvalue(), geom_live, ocr_fn=_fail_if_called
        )
        is None
    )
    assert called["n"] == 0

    async def _run_grounding() -> None:
        # Case A: VisualGuard rescues GAME_OVER -> BG_LOBBY and OCR extracts rating
        monkeypatch.setattr(
            "skydive.duplex._ocr_pil_image_macos_vision",
            lambda _crop: [("572", 0.98)],
        )
        client_guard = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(
                        return_value=ChatCompletion.model_validate(
                            {
                                "id": "ui-guard",
                                "object": "chat.completion",
                                "created": 0,
                                "model": "test",
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {
                                            "role": "assistant",
                                            "content": (
                                                "<think>End screen.</think>\n"
                                                "<screen>GAME_OVER</screen>\n"
                                                "<ui_action>CLICK 0.20 0.50</ui_action>"
                                            ),
                                        },
                                        "finish_reason": "stop",
                                    }
                                ],
                            }
                        )
                    )
                )
            )
        )
        ex = DryRunExecutor(
            geometry=geom_live,
            frame_provider=lambda _w, _h, _q, _s: lobby_jpg,
        )
        ctrl = DuplexStreamController(
            ex, diff_gate=FrameDiffGate(max_idle_interval_s=0.0)
        )
        res_guard = await ctrl.step_visual_ui_grounding(
            client_guard, "default", phase="lobby", force=True
        )
        assert res_guard["ok"] is True
        assert res_guard["screen"] == "BG_LOBBY"
        assert res_guard["rating"] == 572

        # Case B: OCR unavailable -> falls back to VLM <rating>572</rating>
        monkeypatch.setattr(
            "skydive.duplex._ocr_pil_image_macos_vision",
            lambda _crop: None,
        )
        vlm_content = (
            "<think>Lobby with 572.</think>\n"
            "<screen>BG_LOBBY</screen>\n"
            "<rating>572</rating>\n"
            "<ui_action>CLICK 0.721 0.795</ui_action>"
        )
        client_vlm = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(
                        return_value=ChatCompletion.model_validate(
                            {
                                "id": "ui-vlm",
                                "object": "chat.completion",
                                "created": 0,
                                "model": "test",
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {
                                            "role": "assistant",
                                            "content": vlm_content,
                                        },
                                        "finish_reason": "stop",
                                    }
                                ],
                            }
                        )
                    )
                )
            )
        )
        res_vlm = await ctrl.step_visual_ui_grounding(
            client_vlm, "default", phase="lobby", force=True
        )
        assert res_vlm["ok"] is True
        assert res_vlm["screen"] == "BG_LOBBY"
        assert res_vlm["rating"] == 572

    asyncio.run(_run_grounding())


def test_telemetry_mmr_non_clobber_and_match_backfill(tmp_path: Path):
    """upsert_agent_status preserves MMR when mmr=None; update_match_mmr patches."""
    requests_seen: list[tuple[str, str, str, Any]] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        query = request.url.query.decode("utf-8") if request.url.query else ""
        body = (
            json.loads(request.content.decode("utf-8")) if request.content else None
        )
        requests_seen.append((request.method, path, query, body))
        if request.method == "GET" and path.endswith("/bg_agent_status"):
            return httpx.Response(200, json=[{"mmr": 715}])
        return httpx.Response(201)

    async def _run() -> None:
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport))
        client = SupabaseTelemetryClient(
            tmp_path / "mmr_telemetry.sqlite3",
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
        )
        try:
            # 1. Fresh DB: latest_mmr() is None, fetch_latest_mmr() falls back to remote
            assert client.latest_mmr() is None
            assert await client.fetch_latest_mmr() == 715

            # 2. Fresh DB upsert with mmr=None still defaults to 0
            s0 = await client.upsert_agent_status(
                phase="matching",
                is_live=True,
                mmr=None,
                policy_version="v0",
                training_step=0,
                uptime_seconds=1.0,
                executor_mode="vm",
            )
            assert s0["mmr"] == 0

            # 3. Write positive mmr=572, then upsert with mmr=None -> must NOT clobber!
            s1 = await client.upsert_agent_status(
                phase="matching",
                is_live=True,
                mmr=572,
                policy_version="v0",
                training_step=0,
                uptime_seconds=5.0,
                executor_mode="vm",
            )
            assert s1["mmr"] == 572
            assert client.latest_mmr() == 572

            s2 = await client.upsert_agent_status(
                phase="recruiting",
                is_live=True,
                mmr=None,
                policy_version="v0",
                training_step=0,
                uptime_seconds=10.0,
                executor_mode="vm",
            )
            assert s2["mmr"] == 572
            assert client.read_table("bg_agent_status")[0]["mmr"] == 572

            # 4. Upsert match with mmr_before=572, then backfill mmr_after=640
            await client.upsert_match(
                match_id="bg-mmr-1",
                started_at="2026-12-23T12:00:00+00:00",
                ended_at="2026-12-23T12:20:00+00:00",
                hero_name="Patchwerk",
                placement=2,
                mmr_before=572,
                mmr_after=None,
                turns_played=11,
            )
            updated = await client.update_match_mmr(
                match_id="bg-mmr-1",
                mmr_before=None,
                mmr_after=640,
            )
            assert updated == {
                "id": "bg-mmr-1",
                "mmr_before": 572,
                "mmr_after": 640,
                "mmr_delta": 68,
            }
            rows = client.read_table("bg_matches")
            assert len(rows) == 1
            assert rows[0]["mmr_before"] == 572
            assert rows[0]["mmr_after"] == 640
            assert rows[0]["mmr_delta"] == 68

            patch_reqs = [
                r
                for r in requests_seen
                if r[0] == "PATCH" and r[1].endswith("/bg_matches")
            ]
            assert len(patch_reqs) == 1
            assert patch_reqs[0][2] == "id=eq.bg-mmr-1"
            assert patch_reqs[0][3] == {
                "mmr_before": 572,
                "mmr_after": 640,
                "mmr_delta": 68,
            }
        finally:
            await client.aclose()
            await mock_http.aclose()

    asyncio.run(_run())


def test_agent_cross_match_mmr_stamping_and_bg_lobby_backfill(tmp_path: Path):
    """BG_LOBBY MMR stamps match mmr_before and backfills mmr_after on next lobby."""
    from skydive.power_log import BattlegroundsState, HeroState

    patch_calls: list[tuple[str, dict[str, Any]]] = []
    status_mmrs: list[int] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        body = (
            json.loads(request.content.decode("utf-8")) if request.content else {}
        )
        if request.method == "PATCH" and request.url.path.endswith("/bg_matches"):
            query = request.url.query.decode("utf-8") if request.url.query else ""
            patch_calls.append((query, body))
        elif request.method == "POST" and request.url.path.endswith("/bg_agent_status"):
            status_mmrs.append(int(body["mmr"]))
        return httpx.Response(201)

    async def _run() -> None:
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport))
        telemetry = SupabaseTelemetryClient(
            tmp_path / "cross_match_mmr.sqlite3",
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
        )
        agent = BattlegroundsAgent(
            executor=DryRunExecutor(),
            telemetry=telemetry,
            model_name="test-model",
            policy_version="v1",
            duplex_enabled=False,
        )
        try:
            # 1. Pre-match BG_LOBBY observes 572
            await agent._record_observed_mmr(572)
            assert agent.current_mmr == 572

            # 2. Match 1 starts and finalizes before returning to BG_LOBBY
            m1_state = BattlegroundsState(
                game_id="bg-live-1",
                turn=10,
                phase="game_over",
                hero=HeroState(
                    entity_id=1,
                    card_id="TB_BaconShop_HERO_34",
                    name="帕奇维克",
                    health=0,
                    max_health=60,
                ),
                placement=2,
            )
            await agent._upsert_match_start(
                match_id="bg-live-1",
                started_at="2026-12-23T12:00:00+00:00",
                state=m1_state,
            )
            await agent._finalize_match(
                match_id="bg-live-1",
                started_at="2026-12-23T12:00:00+00:00",
                final_state=m1_state,
                steps=[],
                turn_records=[],
                turn_combat_deltas={},
                active_rule_ids=[],
            )
            assert agent._pending_mmr_match_id == "bg-live-1"
            assert agent._pending_mmr_before == 572
            assert status_mmrs[-1] == 572

            rows_mid = {r["id"]: r for r in telemetry.read_table("bg_matches")}
            assert rows_mid["bg-live-1"]["mmr_before"] == 572
            assert rows_mid["bg-live-1"]["mmr_after"] is None
            assert rows_mid["bg-live-1"]["mmr_delta"] is None

            # 3. Post-match BG_LOBBY observes 640 -> backfills Match 1 & seeds Match 2
            await agent._record_observed_mmr(640)
            await telemetry.upsert_agent_status(
                phase="matching",
                is_live=True,
                mmr=agent.current_mmr,
                policy_version=agent.policy_version,
                training_step=agent.training_step,
                uptime_seconds=60.0,
                executor_mode="dry-run",
            )
            assert agent.current_mmr == 640
            assert status_mmrs[-1] == 640
            assert agent._pending_mmr_match_id is None
            assert len(patch_calls) == 1
            assert patch_calls[0] == (
                "id=eq.bg-live-1",
                {"mmr_before": 572, "mmr_after": 640, "mmr_delta": 68},
            )

            # Second identical BG_LOBBY frame must not send duplicate PATCH
            await agent._record_observed_mmr(640)
            assert len(patch_calls) == 1

            # 4. Match 2 starts with mmr_before=640
            m2_state = BattlegroundsState(
                game_id="bg-live-2",
                turn=1,
                phase="recruiting",
                hero=HeroState(
                    entity_id=2,
                    card_id="TB_BaconShop_HERO_08",
                    name="伊利丹",
                    health=30,
                    max_health=30,
                ),
            )
            await agent._upsert_match_start(
                match_id="bg-live-2",
                started_at="2026-12-23T12:25:00+00:00",
                state=m2_state,
            )

            rows_after = {r["id"]: r for r in telemetry.read_table("bg_matches")}
            assert rows_after["bg-live-1"]["mmr_before"] == 572
            assert rows_after["bg-live-1"]["mmr_after"] == 640
            assert rows_after["bg-live-1"]["mmr_delta"] == 68
            assert rows_after["bg-live-2"]["mmr_before"] == 640

            # 5. Restarted BattlegroundsAgent seeds current_mmr from SQLite latest_mmr()
            restarted = BattlegroundsAgent(
                executor=DryRunExecutor(),
                telemetry=telemetry,
                model_name="test-model",
                policy_version="v1",
                duplex_enabled=False,
            )
            assert restarted.current_mmr == 640
        finally:
            await telemetry.aclose()
            await mock_http.aclose()

    asyncio.run(_run())


def test_finalize_match_not_clobbered_by_stale_game_over_upsert_and_mmr_backfill(
    tmp_path: Path,
):
    """Regression test for finalized bg_matches clobber on stale game_over start.

    Replays the exact live sequence:
    1. finalize_match(placement=2, turns=41) writes finalized match row.
    2. Spurious _upsert_match_start(phase="game_over") and direct start-only
       upsert_match() (both warm SQLite and cold restarted SQLite) run.
    3. BG_LOBBY Vision OCR observes 987 -> update_match_mmr(mmr_after=987).
    Asserts placement==2, turns_played==41, ended_at is not None, and
    mmr_after==987 in both SQLite and mocked PostgREST Supabase.
    """
    from urllib.parse import parse_qs

    from skydive.agent import _is_match_ready_to_register
    from skydive.power_log import BattlegroundsState, HeroState

    remote_matches: dict[str, dict[str, Any]] = {}
    remote_requests: list[tuple[str, str, str, dict[str, Any]]] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        body = (
            json.loads(request.content.decode("utf-8")) if request.content else {}
        )
        prefer = request.headers.get("prefer", "")
        query = request.url.query.decode("utf-8") if request.url.query else ""
        if request.url.path.endswith("/bg_matches"):
            remote_requests.append((request.method, query, prefer, dict(body)))
            if request.method == "POST":
                mid = str(body["id"])
                if "resolution=ignore-duplicates" in prefer:
                    if mid not in remote_matches:
                        remote_matches[mid] = dict(body)
                elif "resolution=merge-duplicates" in prefer:
                    merged = dict(remote_matches.get(mid, {}))
                    merged.update(body)
                    remote_matches[mid] = merged
                else:
                    remote_matches[mid] = dict(body)
            elif request.method == "PATCH":
                qs = parse_qs(query)
                id_filter = qs.get("id", [""])[0]
                mid = id_filter[3:] if id_filter.startswith("eq.") else ""
                row = remote_matches.get(mid)
                if row is not None:
                    matches_filter = True
                    if (
                        qs.get("placement") == ["is.null"]
                        and row.get("placement") is not None
                    ):
                        matches_filter = False
                    if (
                        qs.get("ended_at") == ["is.null"]
                        and row.get("ended_at") is not None
                    ):
                        matches_filter = False
                    if matches_filter:
                        row.update(body)
        return httpx.Response(200)

    async def _run() -> None:
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport))
        telemetry = SupabaseTelemetryClient(
            tmp_path / "clobber_guard.sqlite3",
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
        )
        agent = BattlegroundsAgent(
            executor=DryRunExecutor(),
            telemetry=telemetry,
            model_name="test-model",
            policy_version="v0",
            duplex_enabled=False,
        )
        cold_telemetry = SupabaseTelemetryClient(
            tmp_path / "cold_restarted.sqlite3",
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            http_client=mock_http,
        )
        try:
            match_id = "bg-27509e17939d"
            hero = HeroState(
                entity_id=1,
                card_id="BG20_HERO_280",
                name="库尔特鲁斯·陨烬",
                health=12,
                max_health=30,
            )
            active_state = BattlegroundsState(
                game_id=match_id,
                turn=20,
                phase="recruiting",
                hero=hero,
            )
            game_over_state = BattlegroundsState(
                game_id=match_id,
                turn=41,
                phase="game_over",
                hero=hero,
                placement=2,
            )
            assert _is_match_ready_to_register(active_state) is True
            assert _is_match_ready_to_register(game_over_state) is False

            # 1. Start match & finalize (placement=2, turns=41)
            await agent._upsert_match_start(
                match_id=match_id,
                started_at="2026-12-23T13:48:15+00:00",
                state=active_state,
            )
            assert "resolution=ignore-duplicates" in remote_requests[-1][2]

            await agent._finalize_match(
                match_id=match_id,
                started_at="2026-12-23T13:48:15+00:00",
                final_state=game_over_state,
                steps=[],
                turn_records=[],
                turn_combat_deltas={},
                active_rule_ids=[],
            )
            assert match_id in agent._finalized_match_ids

            # 2a. Spurious _upsert_match_start on stale game_over (must be no-op)
            req_count_before = len(remote_requests)
            await agent._upsert_match_start(
                match_id=match_id,
                started_at="2026-12-23T14:02:58+00:00",
                state=game_over_state,
            )
            # Also guarded even if phase were recruiting for an already-finalized id
            await agent._upsert_match_start(
                match_id=match_id,
                started_at="2026-12-23T14:02:58+00:00",
                state=active_state,
            )
            assert len(remote_requests) == req_count_before

            # 2b. Direct start-only upsert_match on warm SQLite (must not clobber)
            await telemetry.upsert_match(
                match_id=match_id,
                started_at="2026-12-23T14:02:58+00:00",
                hero_name=hero.name,
                hero_card_id=hero.card_id,
                policy_version="v0",
            )
            assert len(remote_requests) == req_count_before

            # 2c. Direct start-only upsert_match from a cold restarted SQLite DB
            # must use resolution=ignore-duplicates so Supabase stays intact!
            await cold_telemetry.upsert_match(
                match_id=match_id,
                started_at="2026-12-23T14:02:58+00:00",
                hero_name=hero.name,
                hero_card_id=hero.card_id,
                policy_version="v0",
            )
            assert "resolution=ignore-duplicates" in remote_requests[-1][2]

            # 3. BG_LOBBY OCR observes 987 -> backfills mmr_after without clobbering
            await agent._record_observed_mmr(987)

            mmr_patches = [
                r
                for r in remote_requests
                if r[0] == "PATCH" and r[1] == f"id=eq.{match_id}"
            ]
            assert len(mmr_patches) == 1
            assert set(mmr_patches[0][3].keys()).issubset(
                {"mmr_before", "mmr_after", "mmr_delta"}
            )
            assert mmr_patches[0][3]["mmr_after"] == 987

            # Verify SQLite row
            sqlite_rows = {r["id"]: r for r in telemetry.read_table("bg_matches")}
            sq = sqlite_rows[match_id]
            assert sq["placement"] == 2
            assert sq["turns_played"] == 41
            assert sq["ended_at"] is not None
            assert sq["mmr_after"] == 987

            # Verify mocked Supabase row
            rm = remote_matches[match_id]
            assert rm["placement"] == 2
            assert rm["turns_played"] == 41
            assert rm["ended_at"] is not None
            assert rm["mmr_after"] == 987
        finally:
            await cold_telemetry.aclose()
            await telemetry.aclose()
            await mock_http.aclose()

    asyncio.run(_run())



