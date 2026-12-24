from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import (
    CHOICES,
    FINISHED_TUTORIAL_GAME,
    REALISTIC_POWER_LOG,
    REALISTIC_POWER_LOG_PHASE2,
    discover_choice_lines,
    gs,
)

from skydive.power_log import (
    PowerLogParser,
    PowerLogTailer,
    check_log_config,
    discover_default_power_log,
    discover_latest_power_log,
)
from skydive.state_prompt import format_state_text, generate_legal_actions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHOSEN = "GameState.DebugPrintEntitiesChosen"
TASKLIST = "PowerTaskList.DebugPrintPower"


def parsed(*chunks: str) -> PowerLogParser:
    parser = PowerLogParser()
    for chunk in chunks:
        parser.feed_lines(chunk.splitlines())
    return parser


def write_log(path: Path, text: str, mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def alt_tavern_game_lines() -> list[str]:
    return [
        gs("CREATE_GAME"),
        gs("    GameEntity EntityID=13"),
        gs("        tag=CARDTYPE value=GAME"),
        gs("        tag=BACON_ALT_TAVERN_SYSTEM_ACTIVE value=1"),
        gs("    Player EntityID=14 PlayerID=5 GameAccountId=[hi=1 lo=2]"),
        gs("        tag=CONTROLLER value=5"),
        gs("        tag=CARDTYPE value=PLAYER"),
        gs("        tag=PLAYER_ID value=5"),
        gs("        tag=HERO_ENTITY value=91"),
        gs("        tag=PLAYER_TECH_LEVEL value=1"),
        gs("        tag=RESOURCES value=5"),
        gs("    Player EntityID=15 PlayerID=13 GameAccountId=[hi=0 lo=0]"),
        gs("        tag=CONTROLLER value=13"),
        gs("        tag=CARDTYPE value=PLAYER"),
        gs("        tag=PLAYER_ID value=13"),
        gs("        tag=BACON_DUMMY_PLAYER value=1"),
        gs("PlayerID=5, PlayerName=你", "GameState.DebugPrintGame"),
        gs("PlayerID=13, PlayerName=调酒师鲍勃", "GameState.DebugPrintGame"),
        gs("FULL_ENTITY - Creating ID=91 CardID=TB_BaconShop_HERO_92"),
        gs("    tag=CONTROLLER value=5"),
        gs("    tag=CARDTYPE value=HERO"),
        gs("    tag=HEALTH value=30"),
        gs("    tag=ZONE value=PLAY"),
        gs("    tag=PLAYER_TECH_LEVEL value=1"),
        gs("FULL_ENTITY - Creating ID=210 CardID=TB_BaconShop_HP_103"),
        gs("    tag=CONTROLLER value=5"),
        gs("    tag=CARDTYPE value=HERO_POWER"),
        gs("    tag=COST value=2"),
        gs("    tag=ZONE value=PLAY"),
        gs("FULL_ENTITY - Creating ID=574 CardID=TB_BaconShopTechUp02_Button"),
        gs("    tag=CONTROLLER value=5"),
        gs("    tag=CARDTYPE value=GAME_MODE_BUTTON"),
        gs("    tag=ZONE value=PLAY"),
        gs("    tag=TECH_LEVEL value=2"),
        gs("    tag=COST value=4"),
        gs("TAG_CHANGE Entity=GameEntity tag=TURN value=3"),
        gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"),
    ]


def timewarped_offer_lines() -> list[str]:
    lines = [
        gs(
            "    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2",
            TASKLIST,
        ),
        gs(
            "BLOCK_START BlockType=TRIGGER Entity=[entityName=时空扭曲酒馆系统 id=326 "
            "zone=PLAY zonePos=0 cardId=BG34_BlackMarket player=5]"
        ),
        gs("    TAG_CHANGE Entity=GameEntity tag=BACON_ALT_TAVERN_IN_PROGRESS value=1"),
        gs("    TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=0"),
        gs("    TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=0"),
        gs("    TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=2"),
    ]
    offers = [
        (5338, "BG34_Giant_042", "MINION", 2, 6, 15, 2),
        (5340, "BG34_Treasure_905", "BATTLEGROUND_SPELL", 1, None, None, 1),
        (5342, "BG37_Giant_826", "MINION", 1, 9, 9, 1),
    ]
    for eid, card_id, card_type, cost, atk, health, override in offers:
        lines += [
            gs(f"    FULL_ENTITY - Creating ID={eid} CardID={card_id}"),
            gs("        tag=CONTROLLER value=5"),
            gs(f"        tag=CARDTYPE value={card_type}"),
            gs(f"        tag=COST value={cost}"),
        ]
        if atk is not None:
            lines += [
                gs(f"        tag=ATK value={atk}"),
                gs(f"        tag=HEALTH value={health}"),
            ]
        lines += [
            gs("        tag=ZONE value=SETASIDE"),
            gs("        tag=BACON_TIMEWARPED value=1"),
            gs(f"    TAG_CHANGE Entity={eid} tag=CARD_ALTERNATE_COST value=5"),
            gs(
                f"    TAG_CHANGE Entity={eid} "
                f"tag=BACON_OVERRIDE_BG_COST value={override}"
            ),
            gs(f"    TAG_CHANGE Entity={eid} tag=IS_A_SHOP_CHOICE_CARD value=1"),
        ]
    lines += [
        gs(
            "id=4 Player=灵光一现#51539 TaskList=321 ChoiceType=GENERAL "
            "CountMin=1 CountMax=1",
            CHOICES,
        ),
        gs(
            "  Source=[entityName=时空扭曲酒馆系统 id=326 zone=PLAY zonePos=0 "
            "cardId=BG34_BlackMarket player=5]",
            CHOICES,
        ),
        gs(
            "  Entities[0]=[entityName=时空扭曲变色龙 id=5338 zone=SETASIDE "
            "zonePos=0 cardId=BG34_Giant_042 player=5]",
            CHOICES,
        ),
        gs(
            "  Entities[1]=[entityName=时空扭曲笼中之鼠 id=5340 zone=SETASIDE "
            "zonePos=0 cardId=BG34_Treasure_905 player=5]",
            CHOICES,
        ),
        gs(
            "  Entities[2]=[entityName=时空扭曲镜像法师 id=5342 zone=SETASIDE "
            "zonePos=0 cardId=BG37_Giant_826 player=5]",
            CHOICES,
        ),
        gs("id=4 WAIT for taskList 321", "ChoiceCardMgr.WaitThenShowChoices"),
    ]
    return lines


def test_feed_line_ignores_blank_and_processor_lines():
    parser = PowerLogParser()
    assert parser.feed_line("") == []
    assert parser.feed_line("   \r\n") == []
    assert (
        parser.feed_line(
            gs("anything", "PowerProcessor.PrepareHistoryForCurrentTaskList")
        )
        == []
    )
    assert parser.feed_line(gs("CREATE_GAME", TASKLIST)) == []
    assert parser.state.phase == "lobby"
    assert parser.state.turn == 0


def test_create_game_emits_game_started_and_resets_state():
    parser = parsed(REALISTIC_POWER_LOG, REALISTIC_POWER_LOG_PHASE2)
    old_game_id = parser.state.game_id
    events = parser.feed_line(gs("CREATE_GAME"))
    assert [e.kind for e in events] == ["game_started"]
    assert events[0].turn == 0
    assert events[0].phase == "lobby"
    assert events[0].detail["game_id"] == parser.state.game_id != old_game_id
    state = parser.state
    assert (state.phase, state.turn, state.board, state.shop, state.placement) == (
        "lobby",
        0,
        [],
        [],
        None,
    )


def test_recruit_phase_state_from_full_game_log():
    parser = PowerLogParser()
    events = parser.feed_lines(REALISTIC_POWER_LOG.splitlines())
    assert [(e.kind, e.turn, e.phase) for e in events] == [
        ("game_started", 0, "lobby"),
        ("turn_started", 1, "recruiting"),
    ]
    state = parser.state
    assert (state.phase, state.turn) == ("recruiting", 1)
    assert (state.local_player_id, state.bob_player_id) == (1, 2)
    assert (state.gold, state.max_gold, state.tavern_tier, state.upgrade_cost) == (
        3,
        3,
        1,
        5,
    )
    assert state.refresh_cost == 1
    assert state.hero is not None
    assert state.hero.name == "The Lich King"
    assert (state.hero.health, state.hero.armor, state.hero.effective_hp) == (
        30,
        10,
        40,
    )
    assert state.hero.hero_power_name == "Reborn Rites"
    assert [m.name for m in state.shop] == ["Alleycat", "Sellemental"]
    assert "Taunt" in state.shop[0].keywords
    assert state.shop[0].minion_type == "Beast"
    assert "Divine Shield" in state.shop[1].keywords
    assert state.shop_frozen is True
    assert state.board == []
    assert state.hand == []


def test_combat_and_game_over_events_and_damage_accounting():
    parser = parsed(REALISTIC_POWER_LOG)
    events = parser.feed_lines(REALISTIC_POWER_LOG_PHASE2.splitlines())
    kinds = [e.kind for e in events]
    assert kinds.index("phase_changed") < kinds.index("combat_ended")
    assert kinds.index("combat_ended") < kinds.index("game_over")
    combat = next(e for e in events if e.kind == "combat_ended")
    assert combat.detail == {"dealt": 6, "taken": 2, "combat_hp_delta": 4}
    game_over = next(e for e in events if e.kind == "game_over")
    assert game_over.detail == {"placement": 2}
    state = parser.state
    assert state.phase == "game_over"
    assert state.placement == 2
    assert state.tavern_tier == 2
    assert state.gold == 4
    assert [m.name for m in state.board] == ["Alleycat"]
    assert "Reborn" in state.board[0].keywords
    assert state.shop == []
    assert (
        state.last_opponent_damage_dealt,
        state.last_player_damage_taken,
        state.last_combat_hp_delta,
    ) == (6, 2, 4)


@pytest.mark.parametrize(
    ("playstate", "placement"),
    [("CONCEDED", None), ("WON", 1), ("LOST", None), ("TIED", None)],
)
def test_terminal_playstate_marks_game_over(playstate, placement):
    parser = parsed(REALISTIC_POWER_LOG)
    events = parser.feed_line(
        gs(f"TAG_CHANGE Entity=TestHero tag=PLAYSTATE value={playstate}")
    )
    assert [e.kind for e in events] == ["game_over"]
    assert events[0].detail == {"placement": placement}
    assert parser.state.phase == "game_over"
    assert parser.state.placement == placement
    assert (
        parser.feed_line(gs("TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE"))
        == []
    )


def test_state_complete_marks_game_over_once():
    parser = parsed(REALISTIC_POWER_LOG)
    events = parser.feed_line(
        gs("TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE")
    )
    assert [e.kind for e in events] == ["game_over"]
    assert parser.state.phase == "game_over"


@pytest.mark.parametrize("place", ["0", "9", "x"])
def test_out_of_range_leaderboard_place_is_ignored(place):
    parser = parsed(REALISTIC_POWER_LOG)
    parser.feed_line(
        gs(f"TAG_CHANGE Entity=TestHero tag=PLAYER_LEADERBOARD_PLACE value={place}")
    )
    assert parser.state.placement is None


@pytest.mark.parametrize(
    "combat_line",
    [
        gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_COMBAT"),
        gs("TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2"),
        gs("TAG_CHANGE Entity=TestHero tag=BACON_IN_COMBAT value=1"),
        gs("BLOCK_START BlockType=ATTACK Entity=71"),
    ],
)
def test_combat_entry_signals_switch_to_combat_and_back(combat_line):
    parser = parsed(REALISTIC_POWER_LOG)
    events = parser.feed_line(combat_line)
    assert [(e.kind, e.phase) for e in events] == [("phase_changed", "combat")]
    assert parser.state.phase == "combat"
    events = parser.feed_line(
        gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_READY")
    )
    assert [e.kind for e in events] == ["combat_ended", "turn_started"]
    assert events[1].turn == 2
    assert parser.state.phase == "recruiting"
    assert parser.state.turn == 2


def test_turn_tag_advances_turn_counter_outside_combat():
    parser = parsed(REALISTIC_POWER_LOG)
    events = parser.feed_line(gs("TAG_CHANGE Entity=GameEntity tag=TURN value=3"))
    assert [(e.kind, e.turn) for e in events] == [("turn_started", 2)]
    assert parser.feed_line(gs("TAG_CHANGE Entity=GameEntity tag=TURN value=3")) == []
    events = parser.feed_line(gs("TAG_CHANGE Entity=GameEntity tag=TURN value=9"))
    assert [(e.kind, e.turn) for e in events] == [("turn_started", 5)]


def test_discover_choices_open_and_close_on_send_choices():
    parser = parsed(REALISTIC_POWER_LOG)
    events = parser.feed_lines(discover_choice_lines())
    assert [e.kind for e in events] == ["discover_opened"]
    options = parser.state.discover_options
    assert [(o.name, o.index, o.entity_id) for o in options] == [
        ("Alleycat", 0, 71),
        ("Sellemental", 1, 72),
    ]
    legal = generate_legal_actions(parser.state)
    assert [a.action_type for a in legal] == ["DISCOVER", "DISCOVER"]
    events = parser.feed_line(
        "D 18:01:05.000 GameState.SendChoices() - id=5 ChoiceType=GENERAL"
    )
    assert [e.kind for e in events] == ["discover_closed"]
    assert parser.state.discover_options == []


def test_discover_choices_close_on_entities_chosen():
    parser = parsed(REALISTIC_POWER_LOG)
    parser.feed_lines(discover_choice_lines())
    events = parser.feed_line(gs("id=5 Player=TestHero EntitiesCount=1", CHOSEN))
    assert [e.kind for e in events] == ["discover_closed"]
    assert parser.state.discover_options == []
    assert parser.feed_line(gs("id=5 Player=TestHero EntitiesCount=1", CHOSEN)) == []


def test_hero_choices_before_first_turn_enter_hero_select():
    lines = [
        gs("CREATE_GAME"),
        gs("    GameEntity EntityID=1"),
        gs("        tag=CARDTYPE value=GAME"),
        gs("    Player EntityID=2 PlayerID=1 GameAccountId=[hi=1 lo=1]"),
        gs("    Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=0]"),
        gs("        tag=BACON_DUMMY_PLAYER value=1"),
        gs("FULL_ENTITY - Creating ID=80 CardID=TB_BaconShop_HERO_22"),
        gs("    tag=CONTROLLER value=1"),
        gs("    tag=CARDTYPE value=HERO"),
        gs("FULL_ENTITY - Creating ID=81 CardID=TB_BaconShop_HERO_16"),
        gs("    tag=CONTROLLER value=1"),
        gs("    tag=CARDTYPE value=HERO"),
    ]
    parser = parsed("\n".join(lines))
    events = parser.feed_lines(
        [
            gs(
                "id=1 Player=Me#1234 TaskList=2 ChoiceType=MULLIGAN "
                "CountMin=1 CountMax=1",
                CHOICES,
            ),
            gs(
                "  Entities[0]=[entityName=The Lich King id=80 zone=HAND "
                "zonePos=1 cardId=TB_BaconShop_HERO_22 player=1]",
                CHOICES,
            ),
            gs(
                "  Entities[1]=[entityName=A. F. Kay id=81 zone=HAND "
                "zonePos=2 cardId=TB_BaconShop_HERO_16 player=1]",
                CHOICES,
            ),
        ]
    )
    assert [(e.kind, e.phase, e.detail) for e in events] == [
        ("phase_changed", "hero_select", {"reason": "hero_select"})
    ]
    assert parser.state.phase == "hero_select"
    events = parser.feed_line(gs("TAG_CHANGE Entity=GameEntity tag=TURN value=1"))
    assert [(e.kind, e.turn, e.phase) for e in events] == [
        ("turn_started", 1, "recruiting")
    ]


def test_local_player_name_selects_local_seat():
    lines = [
        gs("CREATE_GAME"),
        gs("    GameEntity EntityID=1"),
        gs("    Player EntityID=2 PlayerID=1 GameAccountId=[hi=0 lo=0]"),
        gs("        tag=RESOURCES value=9"),
        gs("    Player EntityID=3 PlayerID=2 GameAccountId=[hi=1 lo=1]"),
        gs("        tag=RESOURCES value=4"),
        gs("PlayerID=1, PlayerName=Someone", "GameState.DebugPrintGame"),
        gs("PlayerID=2, PlayerName=Me#4242", "GameState.DebugPrintGame"),
    ]
    named = PowerLogParser(local_player_name="Me#4242")
    named.feed_lines(lines)
    assert (named.state.local_player_id, named.state.bob_player_id) == (2, 1)
    assert named.state.gold == 4
    anonymous = parsed("\n".join(lines))
    assert (anonymous.state.local_player_id, anonymous.state.bob_player_id) == (1, 2)
    assert anonymous.state.gold == 9


def test_spell_offers_appear_in_shop_with_spell_type():
    spell_shop_log = "\n".join(
        [
            REALISTIC_POWER_LOG.rstrip("\n"),
            gs("FULL_ENTITY - Creating ID=80 CardID=BG28_500"),
            gs("    tag=CONTROLLER value=2"),
            gs("    tag=CARDTYPE value=BATTLEGROUND_SPELL"),
            gs("    tag=ZONE value=PLAY"),
            gs("    tag=ZONE_POSITION value=3"),
            gs("    tag=COST value=2"),
        ]
    )
    state = parsed(spell_shop_log).state
    assert [s.card_type for s in state.shop] == [
        "MINION",
        "MINION",
        "BATTLEGROUND_SPELL",
    ]
    assert state.shop[2].cost == 2


def test_tavern_upgrade_tracks_tech_up_button():
    parser = PowerLogParser()
    parser.feed_lines(alt_tavern_game_lines())
    state = parser.state
    assert (state.tavern_tier, state.upgrade_cost, state.gold) == (1, 4, 5)
    parser.feed_lines(
        [
            gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=4"),
            gs(
                "TAG_CHANGE Entity=[entityName=亚煞极 id=91 zone=PLAY zonePos=0 "
                "cardId=TB_BaconShop_HERO_92 player=5] tag=PLAYER_TECH_LEVEL value=2"
            ),
            gs("TAG_CHANGE Entity=574 tag=ZONE value=REMOVEDFROMGAME"),
            gs("FULL_ENTITY - Creating ID=600 CardID=TB_BaconShopTechUp03_Button"),
            gs("    tag=CONTROLLER value=5"),
            gs("    tag=CARDTYPE value=GAME_MODE_BUTTON"),
            gs("    tag=ZONE value=PLAY"),
            gs("    tag=TECH_LEVEL value=3"),
            gs("    tag=COST value=7"),
        ]
    )
    state = parser.state
    assert (state.tavern_tier, state.upgrade_cost, state.gold) == (2, 7, 1)
    parser.feed_lines(
        [
            gs("TAG_CHANGE Entity=灵光一现#51539 tag=PLAYER_TECH_LEVEL value=3"),
            gs("TAG_CHANGE Entity=600 tag=ZONE value=REMOVEDFROMGAME"),
            gs("FULL_ENTITY - Creating ID=700 CardID=TB_BaconShopTechUp04_Button"),
            gs("    tag=CONTROLLER value=5"),
            gs("    tag=CARDTYPE value=GAME_MODE_BUTTON"),
            gs("    tag=ZONE value=PLAY"),
            gs("    tag=TECH_LEVEL value=4"),
            gs("    tag=COST value=8"),
        ]
    )
    assert (parser.state.tavern_tier, parser.state.upgrade_cost) == (3, 8)


def test_timewarped_tavern_offer_purchase_and_close():
    parser = PowerLogParser()
    parser.feed_lines(alt_tavern_game_lines())
    parser.feed_lines(timewarped_offer_lines())
    assert parser.is_ui_transitioning is True
    assert parser.client_combat_animating is True
    assert parser.choice_waiting_for_ui is True
    parser.feed_line(gs("id=4 BEGIN", "ChoiceCardMgr.WaitThenShowChoices"))
    assert parser.is_ui_transitioning is False

    state = parser.state
    assert state.is_timewarped_shop is True
    assert (state.chronum_left, state.chronum_max) == (2, 2)
    assert state.discover_options == []
    assert [c.name for c in state.timewarped_cards] == [
        "时空扭曲变色龙",
        "时空扭曲笼中之鼠",
        "时空扭曲镜像法师",
    ]
    assert [c.cost for c in state.timewarped_cards] == [2, 1, 1]
    assert [c.index for c in state.timewarped_cards] == [0, 1, 2]
    assert [a.action_type for a in generate_legal_actions(state)] == [
        "BUY_TIMEWARPED"
    ] * 3
    text = format_state_text(state)
    assert "TIMEWARPED Chronum=2/2" in text
    assert "TimewarpedShop:" in text

    parser.feed_lines(
        [
            gs("id=4 Player=灵光一现#51539 EntitiesCount=1", CHOSEN),
            gs(
                "  Entities[0]=[entityName=时空扭曲笼中之鼠 id=5340 zone=SETASIDE "
                "zonePos=0 cardId=BG34_Treasure_905 player=5]",
                CHOSEN,
            ),
            gs("TAG_CHANGE Entity=5340 tag=ZONE value=HAND"),
            gs("TAG_CHANGE Entity=5340 tag=IS_A_SHOP_CHOICE_CARD value=0"),
            gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=1"),
        ]
    )
    state = parser.state
    assert state.is_timewarped_shop is True
    assert state.chronum_left == 1
    assert [c.entity_id for c in state.timewarped_cards] == [5338, 5342]
    actions = generate_legal_actions(state)
    assert [(a.action_type, a.params["entity_id"]) for a in actions] == [
        ("BUY_TIMEWARPED", 5342)
    ]

    parser.feed_lines(
        [
            gs("TAG_CHANGE Entity=GameEntity tag=BACON_ALT_TAVERN_IN_PROGRESS value=0"),
            gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=0"),
            gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=10"),
            gs("FULL_ENTITY - Creating ID=5765 CardID=BG35_814"),
            gs("    tag=CONTROLLER value=13"),
            gs("    tag=CARDTYPE value=MINION"),
            gs("    tag=ATK value=3"),
            gs("    tag=HEALTH value=3"),
            gs("    tag=ZONE value=PLAY"),
        ]
    )
    state = parser.state
    assert state.is_timewarped_shop is False
    assert (state.chronum_left, state.chronum_max) == (0, 0)
    assert state.gold == 10
    assert len(state.shop) == 1
    types = {a.action_type for a in generate_legal_actions(state)}
    assert {"BUY", "UPGRADE", "HERO_POWER", "END_TURN"} <= types
    assert "BUY_TIMEWARPED" not in types


def timewarped_turn_lines() -> list[str]:
    lines = [
        gs("CREATE_GAME"),
        gs("    GameEntity EntityID=13"),
        gs("        tag=CARDTYPE value=GAME"),
        gs("        tag=BACON_ALT_TAVERN_SYSTEM_ACTIVE value=1"),
        gs("    Player EntityID=14 PlayerID=1 GameAccountId=[hi=1 lo=2]"),
        gs("        tag=CONTROLLER value=1"),
        gs("        tag=CARDTYPE value=PLAYER"),
        gs("        tag=PLAYER_ID value=1"),
        gs("        tag=HERO_ENTITY value=100"),
        gs("        tag=PLAYER_TECH_LEVEL value=2"),
        gs("        tag=RESOURCES value=2"),
        gs("    Player EntityID=15 PlayerID=9 GameAccountId=[hi=0 lo=0]"),
        gs("        tag=CONTROLLER value=9"),
        gs("        tag=CARDTYPE value=PLAYER"),
        gs("        tag=PLAYER_ID value=9"),
        gs("        tag=BACON_DUMMY_PLAYER value=1"),
        gs("PlayerID=1, PlayerName=灵光一现#51539", "GameState.DebugPrintGame"),
        gs("PlayerID=9, PlayerName=调酒师鲍勃", "GameState.DebugPrintGame"),
        gs("FULL_ENTITY - Creating ID=100 CardID=TB_BaconShop_HERO_93"),
        gs("    tag=CONTROLLER value=1"),
        gs("    tag=CARDTYPE value=HERO"),
        gs("    tag=HEALTH value=30"),
        gs("    tag=ZONE value=PLAY"),
        gs("FULL_ENTITY - Creating ID=600 CardID=TB_BaconShopTechUp03_Button"),
        gs("    tag=CONTROLLER value=1"),
        gs("    tag=CARDTYPE value=GAME_MODE_BUTTON"),
        gs("    tag=ZONE value=PLAY"),
        gs("    tag=TECH_LEVEL value=3"),
        gs("    tag=COST value=6"),
        gs("TAG_CHANGE Entity=GameEntity tag=TURN value=22"),
        gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"),
        gs("TAG_CHANGE Entity=GameEntity tag=BACON_TURNS_UNTIL_ALT_TAVERN value=0"),
        gs("TAG_CHANGE Entity=GameEntity tag=BACON_ALT_TAVERN_IN_PROGRESS value=1"),
    ]
    for eid, card_id, cost in (
        (2508, "BG34_Giant_067", 2),
        (2509, "BG34_Giant_302", 2),
        (2511, "BG37_Giant_896", 1),
    ):
        lines += [
            gs(f"FULL_ENTITY - Creating ID={eid} CardID={card_id}"),
            gs("    tag=CONTROLLER value=1"),
            gs("    tag=CARDTYPE value=MINION"),
            gs(f"    tag=COST value={cost}"),
            gs("    tag=ATK value=5"),
            gs("    tag=HEALTH value=5"),
            gs("    tag=ZONE value=SETASIDE"),
            gs("    tag=BACON_TIMEWARPED value=1"),
            gs(f"TAG_CHANGE Entity={eid} tag=IS_A_SHOP_CHOICE_CARD value=1"),
        ]
    return lines


def shop_choice_entity(eid: int, name: str, card_id: str) -> str:
    return (
        f"[entityName={name} id={eid} zone=SETASIDE zonePos=0 "
        f"cardId={card_id} player=1]"
    )


def test_timewarped_shop_closes_on_exit_and_ignores_late_echoes():
    parser = parsed("\n".join(timewarped_turn_lines()))
    assert parser.state.is_timewarped_shop is True
    assert [c.entity_id for c in parser.state.timewarped_cards] == [2508, 2509, 2511]

    rotor = shop_choice_entity(2509, "时空扭曲旋翼机", "BG34_Giant_302")
    parser.feed_lines(
        [
            gs("id=2 Player=灵光一现#51539 EntitiesCount=1", CHOSEN),
            gs(f"  Entities[0]={rotor}", CHOSEN),
            gs(f"TAG_CHANGE Entity={rotor} tag=ZONE value=HAND"),
            gs(f"TAG_CHANGE Entity={rotor} tag=IS_A_SHOP_CHOICE_CARD value=0"),
            gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=2"),
            gs("TAG_CHANGE Entity=GameEntity tag=BACON_ALT_TAVERN_IN_PROGRESS value=0"),
            gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=0"),
            gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES_USED value=0"),
            gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=8"),
        ]
    )
    assert parser.state.is_timewarped_shop is False
    assert parser.state.timewarped_cards == []

    vendor = shop_choice_entity(2508, "时空扭曲商贩元素", "BG34_Giant_067")
    engineer = shop_choice_entity(2511, "时空扭曲反射工程师", "BG37_Giant_896")
    parser.feed_lines(
        [
            gs("    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2"),
            gs(f"    TAG_CHANGE Entity={vendor} tag=ZONE value=REMOVEDFROMGAME"),
            gs(f"    TAG_CHANGE Entity={vendor} tag=IS_A_SHOP_CHOICE_CARD value=0"),
            gs(f"    TAG_CHANGE Entity={vendor} tag=IS_A_SHOP_CHOICE_CARD value=1"),
            gs(f"    TAG_CHANGE Entity={engineer} tag=ZONE value=REMOVEDFROMGAME"),
            gs(f"    TAG_CHANGE Entity={engineer} tag=IS_A_SHOP_CHOICE_CARD value=0"),
            gs(f"    TAG_CHANGE Entity={engineer} tag=IS_A_SHOP_CHOICE_CARD value=1"),
            gs("    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=1"),
            gs("    TAG_CHANGE Entity=GameEntity tag=TURN value=26"),
            gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_START_TRIGGERS"),
            gs("TAG_CHANGE Entity=GameEntity tag=BACON_TURNS_UNTIL_ALT_TAVERN value=4"),
            gs("TAG_CHANGE Entity=灵光一现#51539 tag=RESOURCES value=9"),
            gs("FULL_ENTITY - Creating ID=2972 CardID=BG35_814"),
            gs("    tag=CONTROLLER value=9"),
            gs("    tag=CARDTYPE value=MINION"),
            gs("    tag=ATK value=4"),
            gs("    tag=HEALTH value=4"),
            gs("    tag=ZONE value=PLAY"),
            gs(
                f"    TAG_CHANGE Entity={vendor} tag=IS_A_SHOP_CHOICE_CARD value=1",
                TASKLIST,
            ),
            gs(
                "    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=1",
                TASKLIST,
            ),
            gs(
                "    TAG_CHANGE Entity=GameEntity "
                "tag=BACON_TURNS_UNTIL_ALT_TAVERN value=4",
                TASKLIST,
            ),
        ]
    )
    state = parser.state
    assert state.is_timewarped_shop is False
    assert state.timewarped_cards == []
    assert [h.entity_id for h in state.hand] == [2509]
    actions = generate_legal_actions(state)
    types = {a.action_type for a in actions}
    assert {"UPGRADE", "BUY", "PLAY", "REFRESH", "END_TURN"} <= types
    assert "BUY_TIMEWARPED" not in types
    assert all("finish Timewarped Tavern" not in a.label for a in actions)


@pytest.mark.parametrize(
    "closing_line",
    [
        gs("TAG_CHANGE Entity=GameEntity tag=BACON_TURNS_UNTIL_ALT_TAVERN value=4"),
        gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_COMBAT"),
        gs("TAG_CHANGE Entity=GameEntity tag=BACON_ALT_TAVERN_IN_PROGRESS value=0"),
        gs("TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE"),
    ],
)
def test_timewarped_shop_closing_signals(closing_line):
    parser = parsed("\n".join(timewarped_turn_lines()))
    assert parser.state.is_timewarped_shop is True
    parser.feed_line(closing_line)
    state = parser.state
    assert state.is_timewarped_shop is False
    assert state.timewarped_cards == []
    assert (state.chronum_left, state.chronum_max) == (0, 0)


def test_shop_choice_flag_ignored_while_alt_tavern_countdown_runs():
    lines = timewarped_turn_lines()
    parser = parsed("\n".join(lines))
    parser.feed_line(
        gs("TAG_CHANGE Entity=GameEntity tag=BACON_TURNS_UNTIL_ALT_TAVERN value=4")
    )
    parser.feed_line(gs("TAG_CHANGE Entity=2508 tag=IS_A_SHOP_CHOICE_CARD value=1"))
    assert parser.state.is_timewarped_shop is False
    parser.feed_lines(
        [
            gs("TAG_CHANGE Entity=GameEntity tag=BACON_TURNS_UNTIL_ALT_TAVERN value=0"),
            gs("TAG_CHANGE Entity=GameEntity tag=BACON_ALT_TAVERN_IN_PROGRESS value=1"),
            gs("TAG_CHANGE Entity=2508 tag=IS_A_SHOP_CHOICE_CARD value=1"),
        ]
    )
    assert parser.state.is_timewarped_shop is True


@pytest.mark.parametrize(
    ("line", "animating"),
    [
        (
            gs(
                "    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2",
                TASKLIST,
            ),
            True,
        ),
        (
            gs(
                "    TAG_CHANGE Entity=GameEntity tag=BACON_IN_COMBAT_PHASE value=1",
                TASKLIST,
            ),
            True,
        ),
        (
            gs(
                "    TAG_CHANGE Entity=TestHero tag=BOARD_VISUAL_STATE value=2",
                TASKLIST,
            ),
            False,
        ),
        (gs("    TAG_CHANGE Entity=GameEntity tag=TURN value=2", TASKLIST), False),
    ],
)
def test_tasklist_board_visual_state_drives_client_animation(line, animating):
    parser = parsed(REALISTIC_POWER_LOG)
    assert parser.feed_line(line) == []
    assert parser.client_combat_animating is animating
    assert parser.is_ui_transitioning is animating
    assert parser.state.phase == "recruiting"


@pytest.mark.parametrize(
    "release_line",
    [
        gs("    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=1", TASKLIST),
        gs(
            "    TAG_CHANGE Entity=GameEntity tag=BACON_IN_COMBAT_PHASE value=0",
            TASKLIST,
        ),
        gs("    TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE", TASKLIST),
        gs("id=7 BEGIN", "ChoiceCardMgr.WaitThenShowChoices"),
    ],
)
def test_client_animation_released_by_tasklist_and_choice_begin(release_line):
    parser = parsed(REALISTIC_POWER_LOG)
    parser.feed_line(
        gs("    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2", TASKLIST)
    )
    assert parser.client_combat_animating is True
    parser.feed_line(release_line)
    assert parser.client_combat_animating is False
    assert parser.is_ui_transitioning is False


@pytest.mark.parametrize(
    "release_line",
    [
        gs("id=7 BEGIN", "ChoiceCardMgr.WaitThenShowChoices"),
        gs("id=7", "ChoiceCardMgr.WaitThenHideChoicesFromPacket"),
        gs("id=7", "ChoiceCardMgr.WaitThenHideChoices"),
        gs("    TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE", TASKLIST),
    ],
)
def test_choice_ui_wait_released(release_line):
    parser = parsed(REALISTIC_POWER_LOG)
    parser.feed_line(
        gs("id=7 WAIT for taskList 9", "ChoiceCardMgr.WaitThenShowChoices")
    )
    assert parser.choice_waiting_for_ui is True
    assert parser.is_ui_transitioning is True
    parser.feed_line(release_line)
    assert parser.choice_waiting_for_ui is False
    assert parser.is_ui_transitioning is False


def test_clear_ui_transition_wait_resets_both_flags():
    parser = parsed(REALISTIC_POWER_LOG)
    parser.feed_lines(
        [
            gs(
                "    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2",
                TASKLIST,
            ),
            gs("id=7 WAIT for taskList 9", "ChoiceCardMgr.WaitThenShowChoices"),
        ]
    )
    assert parser.client_combat_animating and parser.choice_waiting_for_ui
    parser.clear_ui_transition_wait()
    assert parser.client_combat_animating is False
    assert parser.choice_waiting_for_ui is False
    assert parser.is_ui_transitioning is False


def test_game_over_clears_ui_transition_flags():
    parser = parsed(REALISTIC_POWER_LOG)
    parser.feed_lines(
        [
            gs(
                "    TAG_CHANGE Entity=GameEntity tag=BOARD_VISUAL_STATE value=2",
                TASKLIST,
            ),
            gs("id=7 WAIT for taskList 9", "ChoiceCardMgr.WaitThenShowChoices"),
            gs("TAG_CHANGE Entity=TestHero tag=PLAYSTATE value=LOST"),
        ]
    )
    assert parser.is_ui_transitioning is False


def test_state_snapshot_is_json_serializable_contract():
    state = parsed(REALISTIC_POWER_LOG).state
    snap = state.snapshot()
    assert set(snap) == {
        "game_id",
        "turn",
        "phase",
        "hero",
        "gold",
        "max_gold",
        "tavern_tier",
        "upgrade_cost",
        "refresh_cost",
        "shop_frozen",
        "board",
        "hand",
        "shop",
        "discover_options",
        "is_timewarped_shop",
        "timewarped_cards",
        "chronum_left",
        "chronum_max",
        "last_combat_hp_delta",
        "placement",
    }
    assert json.loads(json.dumps(snap)) == snap
    assert snap["hero"]["effective_hp"] == 40
    assert [s["name"] for s in snap["shop"]] == ["Alleycat", "Sellemental"]


def test_discover_latest_power_log_picks_newest_candidate(tmp_path):
    old_log = write_log(
        tmp_path / "Hearthstone_2026_12_17_10_00_00" / "Power.log", "old\n", 1000
    )
    new_log = write_log(
        tmp_path / "Hearthstone_2026_12_18_12_00_00" / "Power.log",
        REALISTIC_POWER_LOG,
        2000,
    )
    write_log(tmp_path / "Hearthstone_2026_12_19_00_00_00" / "Other.log", "x\n", 3000)
    assert discover_latest_power_log(tmp_path) == new_log
    assert discover_latest_power_log(str(tmp_path)) == new_log
    assert discover_latest_power_log(old_log) == old_log
    direct = write_log(tmp_path / "Power.log", "direct\n", 4000)
    assert discover_latest_power_log(tmp_path) == direct


@pytest.mark.parametrize("layout", ["missing", "empty", "no_power_log"])
def test_discover_latest_power_log_none_without_candidates(tmp_path, layout):
    target = tmp_path / "logs"
    if layout != "missing":
        target.mkdir()
    if layout == "no_power_log":
        write_log(target / "Hearthstone_1" / "Zone.log", "zone\n")
    assert discover_latest_power_log(target) is None
    assert discover_default_power_log([target]) is None


def test_discover_default_power_log_across_search_dirs(tmp_path):
    dir_home = tmp_path / "home_logs"
    dir_ws = tmp_path / "workspace_hs_logs"
    dir_game = tmp_path / "workspace_game_hs_logs"
    log_home = write_log(
        dir_home / "Hearthstone_2026_12_10_01_00_00" / "Power.log", "home\n", 1000
    )
    write_log(
        dir_game / "Hearthstone_2026_12_15_12_00_00" / "Power.log", "game\n", 2000
    )
    log_ws = write_log(
        dir_ws / "Hearthstone_2026_12_19_06_20_00" / "Power.log",
        REALISTIC_POWER_LOG,
        3000,
    )
    dirs = [tmp_path / "does_not_exist", dir_home, dir_ws, dir_game, dir_ws]
    assert discover_default_power_log(dirs) == log_ws
    assert discover_default_power_log([str(d) for d in dirs]) == log_ws
    assert discover_default_power_log([dir_home]) == log_home
    assert discover_default_power_log([]) is None
    assert PowerLogTailer(dir_home).current_log_path() == log_home


def test_default_discovery_uses_home_library_logs(tmp_path):
    home = tmp_path / "home"
    far_future = 4_000_000_000
    log = write_log(
        home / "Library" / "Logs" / "Hearthstone" / "Hearthstone_2099" / "Power.log",
        REALISTIC_POWER_LOG,
        far_future,
    )
    script = (
        "import json\n"
        "from skydive.power_log import PowerLogTailer, discover_default_power_log, "
        "discover_latest_power_log\n"
        "t = PowerLogTailer(None)\n"
        "events = t.poll_once()\n"
        "print(json.dumps([str(discover_default_power_log()), "
        "str(discover_latest_power_log(None)), str(t.current_log_path()), "
        "[e.kind for e in events], t.state.phase]))\n"
    )
    env = {**os.environ, "HOME": str(home)}
    out = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    default, latest, current, kinds, phase = json.loads(
        out.stdout.strip().splitlines()[-1]
    )
    assert default == latest == current == str(log)
    assert "game_started" in kinds
    assert phase == "recruiting"


def test_tailer_reads_whole_file_then_appended_lines(tmp_path):
    log = write_log(tmp_path / "Hearthstone_1" / "Power.log", REALISTIC_POWER_LOG)
    tailer = PowerLogTailer(tmp_path)
    assert tailer.current_log_path() == log
    events = tailer.poll_once()
    assert any(e.kind == "game_started" for e in events)
    assert tailer.state.phase == "recruiting"
    assert tailer.poll_once() == []
    with log.open("a", encoding="utf-8") as fh:
        fh.write(REALISTIC_POWER_LOG_PHASE2)
    events = tailer.poll_once()
    assert any(e.kind == "game_over" for e in events)
    assert tailer.state.placement == 2


def test_tailer_buffers_partial_lines_until_newline(tmp_path):
    log = write_log(tmp_path / "Power.log", "")
    tailer = PowerLogTailer(log)
    assert tailer.poll_once() == []
    create = gs("CREATE_GAME")
    with log.open("a", encoding="utf-8") as fh:
        fh.write(create[:20])
    assert tailer.poll_once() == []
    with log.open("a", encoding="utf-8") as fh:
        fh.write(create[20:])
    assert tailer.poll_once() == []
    with log.open("a", encoding="utf-8") as fh:
        fh.write("\n")
    assert [e.kind for e in tailer.poll_once()] == ["game_started"]


def test_tailer_switches_to_newer_log_and_rereads_truncated_file(tmp_path):
    first = write_log(
        tmp_path / "Hearthstone_1" / "Power.log", REALISTIC_POWER_LOG, 1000
    )
    tailer = PowerLogTailer(tmp_path)
    tailer.poll_once()
    assert tailer.current_log_path() == first
    second = write_log(
        tmp_path / "Hearthstone_2" / "Power.log", REALISTIC_POWER_LOG, 2000
    )
    events = tailer.poll_once()
    assert tailer.current_log_path() == second
    assert any(e.kind == "game_started" for e in events)
    second.write_text(gs("CREATE_GAME") + "\n", encoding="utf-8")
    os.utime(second, (3000, 3000))
    assert [e.kind for e in tailer.poll_once()] == ["game_started"]
    assert tailer.state.phase == "lobby"


def test_tailer_without_log_file_yields_nothing(tmp_path):
    tailer = PowerLogTailer(tmp_path / "missing")
    assert tailer.current_log_path() is None
    assert tailer.poll_once() == []
    assert tailer.drain_stale_if_ended() is False


@pytest.mark.parametrize(
    ("content", "kwargs", "age_s", "resumes"),
    [
        ("finished+active", {}, 0.0, True),
        ("active", {"stale_game_seconds": 0.0}, 300.0, True),
        ("finished", {}, 0.0, False),
        ("active+phase2", {}, 0.0, False),
        ("finished+active", {"resume_active_game": False}, 0.0, False),
        ("active", {"stale_game_seconds": 120.0}, 300.0, False),
        ("noise", {}, 0.0, False),
    ],
)
def test_tailer_from_end_resumes_only_live_unfinished_game(
    tmp_path, content, kwargs, age_s, resumes
):
    text = {
        "finished+active": FINISHED_TUTORIAL_GAME + REALISTIC_POWER_LOG,
        "active": REALISTIC_POWER_LOG,
        "finished": FINISHED_TUTORIAL_GAME,
        "active+phase2": REALISTIC_POWER_LOG + REALISTIC_POWER_LOG_PHASE2,
        "noise": "hello\nworld\n",
    }[content]
    log = write_log(tmp_path / "Power.log", text, time.time() - age_s)
    tailer = PowerLogTailer(log, from_end=True, **kwargs)
    events = tailer.poll_once()
    if resumes:
        assert any(e.kind == "game_started" for e in events)
        assert tailer.state.phase == "recruiting"
        assert tailer.state.hero is not None
        assert tailer.state.hero.name == "The Lich King"
        assert len(tailer.state.shop) == 2
    else:
        assert events == []
        assert tailer.state.phase == "lobby"
    with log.open("a", encoding="utf-8") as fh:
        fh.write(gs("CREATE_GAME") + "\n")
    assert [e.kind for e in tailer.poll_once()] == ["game_started"]


def test_drain_stale_if_ended_detects_appended_game_over(tmp_path):
    log = write_log(tmp_path / "Power.log", REALISTIC_POWER_LOG)
    tailer = PowerLogTailer(log, from_end=True)
    assert tailer.drain_stale_if_ended() is False
    tailer.poll_once()
    assert tailer.state.phase == "recruiting"
    assert tailer.drain_stale_if_ended() is False
    with log.open("a", encoding="utf-8") as fh:
        fh.write("\n" + REALISTIC_POWER_LOG_PHASE2)
    assert tailer.drain_stale_if_ended() is True
    assert tailer.state.phase == "game_over"
    assert tailer.poll_once() == []
    assert tailer.drain_stale_if_ended() is True


def test_drain_stale_if_ended_treats_silent_log_as_ended(tmp_path):
    log = write_log(tmp_path / "Power.log", REALISTIC_POWER_LOG)
    tailer = PowerLogTailer(log, stale_game_seconds=60.0)
    tailer.poll_once()
    assert tailer.drain_stale_if_ended() is False
    old = time.time() - 600.0
    os.utime(log, (old, old))
    assert tailer.drain_stale_if_ended() is True
    assert tailer.state.phase == "game_over"
    patient = PowerLogTailer(log, stale_game_seconds=0.0)
    patient.poll_once()
    assert patient.drain_stale_if_ended() is False


def test_stream_events_yields_event_state_pairs_until_stopped(tmp_path):
    log = write_log(tmp_path / "Power.log", REALISTIC_POWER_LOG)
    tailer = PowerLogTailer(log, poll_interval_s=0.001)

    async def collect():
        stop = asyncio.Event()
        seen = []
        async for event, state in tailer.stream_events(stop):
            seen.append((event.kind, state.phase))
            if event.kind == "turn_started":
                stop.set()
        return seen

    seen = asyncio.run(asyncio.wait_for(collect(), timeout=5))
    assert seen == [("game_started", "recruiting"), ("turn_started", "recruiting")]


def test_check_log_config_missing_file(tmp_path):
    cfg = tmp_path / "log.config"
    assert check_log_config(cfg) == {
        "path": str(cfg),
        "exists": False,
        "power_section": False,
        "file_printing": False,
        "ready": False,
    }


@pytest.mark.parametrize(
    ("text", "power_section", "file_printing"),
    [
        ("[Power]\nLogLevel=1\nFilePrinting=True\n", True, True),
        ("[power]\nfileprinting = 1\n", True, True),
        ("[Zone]\nFilePrinting=true\n[Power]\nVerbose=true\n", True, False),
        ("[Power]\nFilePrinting=false\n", True, False),
        ("[Zone]\nFilePrinting=true\n", False, False),
        ("# [Power]\n; FilePrinting=true\n", False, False),
        ("[Power]\n# FilePrinting=true\nFilePrinting=true\n", True, True),
        ("", False, False),
    ],
)
def test_check_log_config_requires_power_section_file_printing(
    tmp_path, text, power_section, file_printing
):
    cfg = tmp_path / "log.config"
    cfg.write_text(text, encoding="utf-8")
    assert check_log_config(str(cfg)) == {
        "path": str(cfg),
        "exists": True,
        "power_section": power_section,
        "file_printing": file_printing,
        "ready": power_section and file_printing,
        "size_bytes": len(text.encode("utf-8")),
    }


def test_check_log_config_defaults_to_home_preferences(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = (
        tmp_path / "Library" / "Preferences" / "Blizzard" / "Hearthstone" / "log.config"
    )
    assert check_log_config()["path"] == str(cfg)
    assert check_log_config()["exists"] is False
    cfg.parent.mkdir(parents=True)
    cfg.write_text("[Power]\nFilePrinting=true\n", encoding="utf-8")
    assert check_log_config()["ready"] is True
