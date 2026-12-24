from __future__ import annotations

import pytest

from skydive.power_log import (
    BattlegroundsState,
    DiscoverOption,
    HandCardState,
    HeroState,
    MinionState,
    TimewarpedOffer,
)
from skydive.state_prompt import (
    SYSTEM_PROMPT,
    LegalAction,
    build_prompt,
    estimate_tokens,
    format_state_text,
    generate_legal_actions,
    parse_decision,
)


def _hero(**overrides) -> HeroState:
    fields = dict(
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
    )
    fields.update(overrides)
    return HeroState(**fields)


def _rich_state() -> BattlegroundsState:
    return BattlegroundsState(
        turn=5,
        phase="recruiting",
        hero=_hero(),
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
                golden=True,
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
                frozen=True,
            ),
        ],
    )


def _tw_offer(i: int, cost: int = 1, card_type: str = "MINION") -> TimewarpedOffer:
    return TimewarpedOffer(
        entity_id=5338 + i,
        card_id=f"BG34_Giant_00{i}",
        name=f"Timewarped Card {i}",
        index=i,
        card_type=card_type,
        cost=cost,
        atk=6,
        health=15,
    )


def _types(state: BattlegroundsState) -> list[str]:
    return [a.action_type for a in generate_legal_actions(state)]


def test_legal_actions_recruiting_menu_is_complete_ordered_and_deterministic():
    state = _rich_state()
    state.shop_frozen = True
    actions = generate_legal_actions(state)
    assert [a.action_id for a in actions] == list(range(len(actions)))
    assert generate_legal_actions(state) == actions
    assert [a.action_type for a in actions] == [
        "BUY",
        "BUY",
        "PLAY",
        "PLAY",
        "PLAY",
        "PLAY",
        "SELL",
        "SELL",
        "REORDER",
        "UPGRADE",
        "REFRESH",
        "FREEZE",
        "HERO_POWER",
        "END_TURN",
    ]
    assert actions[0].label == "BUY [1] Deck Swabbie (2/2 Pirate, 3g)"
    assert actions[0].params == {
        "shop_index": 0,
        "shop_count": 2,
        "entity_id": 301,
        "cost": 3,
    }
    assert actions[2].label == "PLAY [1] Sellemental (2/2) -> left (pos 1)"
    assert actions[3].params["board_pos"] == 3
    assert actions[4].label == "PLAY [2] Blood Gem -> Alleycat [pos 1]"
    assert actions[5].params["target_entity_id"] == 102
    assert actions[6].label == "SELL [1] Alleycat (3/3, +1g)"
    assert actions[8].label == "REORDER swap [1] Alleycat <-> [2] Deflect-o-Bot"
    assert actions[9].params == {"target_tier": 3, "cost": 6}
    assert actions[11].label == "UNFREEZE shop (0g)"
    assert actions[12].label == "HERO_POWER Reborn Rites (0g)"
    assert actions[-1].label == "END_TURN (finish recruiting)"
    assert actions[-1].to_dict() == {
        "id": 13,
        "type": "END_TURN",
        "label": "END_TURN (finish recruiting)",
        "params": {},
    }


@pytest.mark.parametrize("phase", ["lobby", "hero_select", "combat", "game_over"])
def test_legal_actions_empty_outside_recruiting(phase):
    state = _rich_state()
    state.phase = phase
    assert generate_legal_actions(state) == []


def test_legal_actions_minimal_recruiting_state_only_ends_turn():
    state = BattlegroundsState(phase="recruiting", gold=0, refresh_cost=1)
    assert _types(state) == ["END_TURN"]


def test_legal_actions_buy_requires_gold_and_free_hand_slot():
    state = _rich_state()
    state.gold = 2
    assert "BUY" not in _types(state)
    state.gold = 7
    state.hand = [
        HandCardState(200 + i, "X", f"c{i}", i + 1, "SPELL", 99) for i in range(10)
    ]
    assert "BUY" not in _types(state)


def test_legal_actions_play_positions_follow_board_size():
    minion = HandCardState(1, "X", "Minion", 1, "MINION", 0, 1, 1)
    empty_board = BattlegroundsState(phase="recruiting", hand=[minion])
    plays = [a for a in generate_legal_actions(empty_board) if a.action_type == "PLAY"]
    assert [(a.params["board_pos"], a.label.split("-> ")[1]) for a in plays] == [
        (1, "center (pos 1)")
    ]
    full_board = BattlegroundsState(
        phase="recruiting",
        hand=[minion],
        board=[MinionState(10 + i, "Y", f"m{i}", i + 1, 1, 1, 1) for i in range(7)],
    )
    assert "PLAY" not in _types(full_board)
    expensive = BattlegroundsState(
        phase="recruiting",
        gold=1,
        hand=[HandCardState(1, "X", "Pricey", 1, "SPELL", 2)],
    )
    assert "PLAY" not in _types(expensive)


def test_legal_actions_spells_target_board_or_cast_untargeted():
    targeted = HandCardState(1, "X", "Gem", 1, "SPELL", 0, needs_target=True)
    untargeted = HandCardState(2, "Y", "Coin", 2, "SPELL", 0)
    state = BattlegroundsState(phase="recruiting", hand=[targeted, untargeted])
    plays = [a for a in generate_legal_actions(state) if a.action_type == "PLAY"]
    assert [a.label for a in plays] == ["PLAY [2] Coin (spell)"]
    assert plays[0].params["card_type"] == "SPELL"


@pytest.mark.parametrize(
    ("tier", "gold", "upgrade_cost", "expected"),
    [(1, 5, 5, True), (1, 4, 5, False), (5, 10, 10, True), (6, 10, 0, False)],
)
def test_legal_actions_upgrade_requires_gold_below_max_tier(
    tier, gold, upgrade_cost, expected
):
    state = BattlegroundsState(
        phase="recruiting", tavern_tier=tier, gold=gold, upgrade_cost=upgrade_cost
    )
    assert ("UPGRADE" in _types(state)) is expected


def test_legal_actions_freeze_toggles_label_and_needs_shop():
    shop = [MinionState(1, "X", "S", 1, 1, 1, 1)]
    unfrozen = BattlegroundsState(phase="recruiting", shop=shop, gold=0)
    frozen = BattlegroundsState(phase="recruiting", shop=shop, gold=0, shop_frozen=True)
    assert [a.label for a in generate_legal_actions(unfrozen)][0] == "FREEZE shop (0g)"
    assert generate_legal_actions(frozen)[0].params == {"currently_frozen": True}
    assert "FREEZE" not in _types(BattlegroundsState(phase="recruiting"))


@pytest.mark.parametrize(
    ("hero_overrides", "gold", "expected"),
    [
        ({}, 0, True),
        ({"hero_power_cost": 2}, 1, False),
        ({"hero_power_exhausted": True}, 10, False),
        ({"hero_power_passive": True}, 10, False),
        ({"hero_power_id": None}, 10, False),
    ],
)
def test_legal_actions_hero_power_requires_active_affordable_power(
    hero_overrides, gold, expected
):
    state = BattlegroundsState(
        phase="recruiting", hero=_hero(**hero_overrides), gold=gold, refresh_cost=99
    )
    assert ("HERO_POWER" in _types(state)) is expected


def test_legal_actions_discover_options_replace_recruiting_menu():
    state = _rich_state()
    state.discover_options = [
        DiscoverOption(71, "CFM_315", "Alleycat", 0, atk=1, health=1),
        DiscoverOption(72, "BG_SPELL", "Coin", 1, card_type="SPELL"),
    ]
    actions = generate_legal_actions(state)
    assert [a.label for a in actions] == [
        "DISCOVER [1] Alleycat (1/1)",
        "DISCOVER [2] Coin",
    ]
    assert actions[1].params == {
        "choice_index": 1,
        "choice_count": 2,
        "entity_id": 72,
        "card_id": "BG_SPELL",
    }
    state.phase = "combat"
    assert len(generate_legal_actions(state)) == 2


def test_legal_actions_timewarped_shop_offers_only_affordable_chronum_buys():
    state = BattlegroundsState(
        turn=9,
        phase="recruiting",
        gold=10,
        is_timewarped_shop=True,
        chronum_left=1,
        chronum_max=2,
        timewarped_cards=[
            _tw_offer(0, cost=2),
            _tw_offer(1, cost=1, card_type="SPELL"),
        ],
        shop=[MinionState(1, "X", "S", 1, 1, 1, 1)],
    )
    actions = generate_legal_actions(state)
    assert len(actions) == 1
    assert actions[0].action_type == "BUY_TIMEWARPED"
    assert actions[0].label == "BUY_TIMEWARPED [2] Timewarped Card 1 (SPELL, 1 Chronum)"
    assert actions[0].params == {
        "shop_index": 1,
        "shop_count": 2,
        "entity_id": 5339,
        "card_id": "BG34_Giant_001",
        "cost": 1,
        "timewarped": True,
    }


def test_legal_actions_timewarped_shop_without_chronum_only_finishes_tavern():
    state = BattlegroundsState(
        phase="recruiting",
        is_timewarped_shop=True,
        chronum_left=0,
        timewarped_cards=[_tw_offer(0)],
    )
    actions = generate_legal_actions(state)
    assert [(a.action_type, a.label, a.params) for a in actions] == [
        ("END_TURN", "END_TURN (finish Timewarped Tavern)", {"timewarped": True})
    ]


def test_legal_actions_stale_timewarped_flag_without_offers_falls_back_to_recruiting():
    state = BattlegroundsState(
        turn=26,
        phase="recruiting",
        gold=9,
        max_gold=9,
        tavern_tier=2,
        upgrade_cost=6,
        is_timewarped_shop=True,
        timewarped_cards=[],
        hand=[HandCardState(2509, "BG34_Giant_302", "Rotor", 1, "MINION", 0, 5, 5)],
        shop=[MinionState(2972, "BG35_814", "Shop Minion", 1, 4, 4, 4, cost=3)],
    )
    actions = generate_legal_actions(state)
    types = {a.action_type for a in actions}
    assert {"UPGRADE", "BUY", "PLAY", "REFRESH", "END_TURN"} <= types
    assert "BUY_TIMEWARPED" not in types
    assert all("finish Timewarped Tavern" not in a.label for a in actions)
    text = format_state_text(state)
    assert "Gold=9/9" in text
    assert "TIMEWARPED" not in text


def test_format_state_text_renders_every_zone():
    state = _rich_state()
    state.last_combat_hp_delta = -3
    state.discover_options = [DiscoverOption(1, "A", "Opt", 0, atk=2, health=3)]
    assert format_state_text(state).splitlines() == [
        "T5 [recruiting] | The Lich King HP=28/30+4arm | HPwr=Reborn Rites(0g) | "
        "Gold=7/7 | Tier=2 (Up=6g) | LastCombatDelta=-3",
        "Board: 1:Alleycat 3/3(Beast;Reborn) | "
        "2:*Deflect-o-Bot 5/4(Mech;Divine Shield)",
        "Hand: 1:Sellemental 2/2 | 2:Blood Gem SPELL",
        "Shop: 1:Deck Swabbie 2/2 3g(Pirate) | 2:Sun-Bacon Relaxer 1/2 3g(Quilboar)[F]",
        "Discover: 1:Opt 2/3",
    ]


def test_format_state_text_empty_state_and_unknown_hero():
    assert format_state_text(BattlegroundsState(tavern_tier=6)).splitlines() == [
        "T0 [lobby] | Hero=Unknown | Gold=0/0 | Tier=6 (Up=MAX) | LastCombatDelta=+0",
        "Board: (empty)",
        "Hand: (empty)",
        "Shop: (empty)",
    ]


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"hero_power_passive": True}, "HPwr=Reborn Rites(passive)"),
        ({"hero_power_exhausted": True}, "HPwr=Reborn Rites(used)"),
        ({"hero_power_cost": 2}, "HPwr=Reborn Rites(2g)"),
        ({"armor": 0}, "HP=28/30 |"),
        ({"hero_power_name": ""}, "HP=28/30+4arm | Gold"),
    ],
)
def test_format_state_text_hero_power_status(overrides, fragment):
    state = BattlegroundsState(hero=_hero(**overrides))
    assert fragment in format_state_text(state)


def test_format_state_text_timewarped_shop_uses_chronum():
    state = BattlegroundsState(
        phase="recruiting",
        gold=3,
        max_gold=10,
        is_timewarped_shop=True,
        chronum_left=2,
        chronum_max=2,
        timewarped_cards=[_tw_offer(0, cost=2), _tw_offer(1, card_type="SPELL")],
    )
    lines = format_state_text(state).splitlines()
    assert "TIMEWARPED Chronum=2/2" in lines[0]
    assert "Gold=" not in lines[0]
    assert lines[1] == (
        "TimewarpedShop: 1:Timewarped Card 0 6/15 2Chronum | "
        "2:Timewarped Card 1 SPELL 1Chronum"
    )


@pytest.mark.parametrize(
    ("text", "expected"), [("", 1), ("a", 1), ("abcd", 2), ("x" * 300, 100)]
)
def test_estimate_tokens_heuristic(text, expected):
    assert estimate_tokens(text) == expected


class _CharTokenizer:
    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return type("Encoded", (), {"input_ids": list(text)})()


class _BrokenTokenizer:
    def __call__(self, text, add_special_tokens=False):
        raise RuntimeError("tokenizer offline")


def test_estimate_tokens_prefers_tokenizer_and_falls_back_on_error():
    assert estimate_tokens("hello", _CharTokenizer()) == 5
    assert estimate_tokens("hello", _BrokenTokenizer()) == estimate_tokens("hello")


def test_build_prompt_contains_system_state_rules_and_actions():
    state = _rich_state()
    actions = generate_legal_actions(state)
    messages = build_prompt(state, actions, ["  Rule A  ", "", "   ", "Rule B"])
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    for token in ("<think>", "<action>", "Example:", "upgrade Tavern", "Timewarped"):
        assert token in messages[0]["content"]
    user = messages[1]["content"]
    assert user.startswith(format_state_text(state))
    assert "Playbook:\n- Rule A\n- Rule B\n\nActions:" in user
    assert user.endswith("\n".join(f"[{a.action_id}] {a.label}" for a in actions))


def test_build_prompt_without_rules_omits_playbook_block():
    state = _rich_state()
    actions = generate_legal_actions(state)
    for rules in (None, [], ["", "  "]):
        user = build_prompt(state, actions, rules)[1]["content"]
        assert "Playbook:" not in user
        assert user == format_state_text(state) + "\n\nActions:\n" + "\n".join(
            f"[{a.action_id}] {a.label}" for a in actions
        )


def test_build_prompt_trims_rules_to_token_budget():
    state = _rich_state()
    actions = generate_legal_actions(state)
    rules = [
        f"Heuristic #{i}: prioritize tempo and triple efficiency on tavern tiers."
        for i in range(40)
    ]
    messages = build_prompt(state, actions, rules, max_prompt_tokens=1200)
    assert sum(estimate_tokens(m["content"]) for m in messages) <= 1200
    user = messages[1]["content"]
    assert "- Heuristic #0:" in user
    assert "- Heuristic #39:" not in user
    included = [line for line in user.splitlines() if line.startswith("- Heuristic")]
    assert included == [f"- {r}" for r in rules[: len(included)]]


def test_build_prompt_compacts_labels_when_over_budget():
    state = BattlegroundsState(phase="recruiting")
    actions = [
        LegalAction(i, "END_TURN", f"END_TURN {'x' * 200} {i}") for i in range(8)
    ]
    sys_tokens = estimate_tokens(SYSTEM_PROMPT)
    user = build_prompt(state, actions, max_prompt_tokens=sys_tokens + 16 + 300)[1][
        "content"
    ]
    assert user == format_state_text(state) + "\n\nActions:\n" + "\n".join(
        f"[{a.action_id}] {a.label[:48]}" for a in actions
    )


def test_build_prompt_hard_truncates_when_compact_still_over_budget():
    state = BattlegroundsState(phase="recruiting")
    actions = [LegalAction(i, "END_TURN", "END_TURN " + "y" * 60) for i in range(200)]
    user = build_prompt(state, actions, max_prompt_tokens=10)[1]["content"]
    assert len(user) == 128 * 3
    assert user.startswith(format_state_text(state))


def test_build_prompt_uses_supplied_tokenizer_for_budget():
    state = _rich_state()
    actions = generate_legal_actions(state)
    rules = ["r" * 50 for _ in range(20)]
    by_chars = build_prompt(
        state, actions, rules, max_prompt_tokens=2000, tokenizer=_CharTokenizer()
    )[1]["content"]
    by_heuristic = build_prompt(state, actions, rules, max_prompt_tokens=2000)[1][
        "content"
    ]
    assert by_chars.count("- rrr") < by_heuristic.count("- rrr")


def _actions():
    return generate_legal_actions(_rich_state())


def test_parse_decision_valid_think_and_action():
    actions = _actions()
    decision = parse_decision(
        "<think>Buy Deck Swabbie for economy.</think>\n<action>0</action>", actions
    )
    assert decision.valid is True
    assert decision.action_id == 0
    assert decision.action == actions[0]
    assert decision.think_text == "Buy Deck Swabbie for economy."
    assert decision.error is None


@pytest.mark.parametrize(
    ("text", "action_id"),
    [
        ("<THINK>x</THINK><ACTION> 3 </ACTION>", 3),
        ("<think>x</think><action>1</action> then <action>2</action>", 2),
        ("<action>\n13\n</action>", 13),
    ],
)
def test_parse_decision_tag_matching_is_case_insensitive_and_last_tag_wins(
    text, action_id
):
    decision = parse_decision(text, _actions())
    assert decision.valid is True
    assert decision.action_id == action_id


@pytest.mark.parametrize("raw", ["999", "-1", "14"])
def test_parse_decision_illegal_id_is_invalid_with_range_error(raw):
    decision = parse_decision(f"<think>Oops</think><action>{raw}</action>", _actions())
    assert decision.valid is False
    assert decision.action is None
    assert decision.action_id == int(raw)
    assert decision.error == f"Illegal action ID {int(raw)}; valid range 0..13"
    assert decision.think_text == "Oops"


def test_parse_decision_illegal_id_with_no_actions_reports_empty_range():
    decision = parse_decision("<action>0</action>", [])
    assert decision.valid is False
    assert decision.error == "Illegal action ID 0; valid range 0..-1"
    assert "ILLEGAL ID 0" in decision.think_text


@pytest.mark.parametrize(
    "text", ["I think we should buy slot 1", "", None, "<action>abc</action>"]
)
def test_parse_decision_missing_action_tag_is_invalid(text):
    decision = parse_decision(text, _actions())
    assert decision.valid is False
    assert decision.action_id is None
    assert decision.action is None
    assert decision.error == "Missing <action>ID</action> tag"
    assert decision.think_text


def test_parse_decision_think_falls_back_to_pre_tag_prose_capped_at_400():
    decision = parse_decision(f"{'A' * 450}\n<action>0</action>", _actions())
    assert decision.valid is True
    assert decision.think_text == "A" * 400


@pytest.mark.parametrize(
    "text", ["<action>0</action>", "<think>   </think>\n<action>0</action>"]
)
def test_parse_decision_think_falls_back_to_selected_action_label(text):
    actions = _actions()
    decision = parse_decision(text, actions)
    assert decision.valid is True
    assert decision.think_text == (
        f"Selected action: {actions[0].label} (direct model output without <think> tag)"
    )


def test_parse_decision_missing_tag_think_uses_prose_or_invalid_label():
    assert parse_decision("prose only", _actions()).think_text == "prose only"
    assert parse_decision("", _actions()).think_text == (
        "Selected action: INVALID (missing <action> tag) "
        "(direct model output without <think> tag)"
    )


def test_card_effect_text_in_power_log_and_prompt(tmp_path):
    import json

    from skydive.cards import CardDatabase
    from skydive.power_log import HandCardState, HeroState, MinionState, PowerLogParser

    cards_json = tmp_path / "cards.json"
    cards_json.write_text(
        json.dumps(
            [
                {
                    "id": "BGS_119",
                    "name": "Crackling Cyclone",
                    "type": "MINION",
                    "race": "ELEMENTAL",
                    "techLevel": 2,
                    "text": "<b>Divine Shield</b>, <b>Windfury</b>",
                },
                {
                    "id": "TB_BaconShop_HP_022",
                    "name": "Reborn Rites",
                    "type": "HERO_POWER",
                    "text": "Give a friendly minion <b>Reborn</b> for next combat.",
                },
                {
                    "id": "BGS_115",
                    "name": "Sellemental",
                    "type": "MINION",
                    "race": "ELEMENTAL",
                    "techLevel": 1,
                    "text": "When you sell this, add a 2/2 Elemental to your hand.",
                },
            ]
        ),
        encoding="utf-8",
    )
    db = CardDatabase(cache_path=cards_json)
    parser = PowerLogParser(card_db=db)
    assert parser.card_db.resolve("BGS_119").name == "Crackling Cyclone"
    assert "Divine Shield" in parser.card_db.resolve("BGS_119").text

    state = BattlegroundsState(
        game_id="g1",
        turn=3,
        phase="recruiting",
        hero=HeroState(
            entity_id=1,
            card_id="TB_BaconShop_HERO_22",
            name="The Lich King",
            health=30,
            max_health=30,
            hero_power_id=2,
            hero_power_card_id="TB_BaconShop_HP_022",
            hero_power_name="Reborn Rites",
            hero_power_cost=0,
            hero_power_text=db.resolve("TB_BaconShop_HP_022").text,
        ),
        gold=5,
        max_gold=5,
        tavern_tier=2,
        upgrade_cost=7,
        shop=[
            MinionState(
                entity_id=10,
                card_id="BGS_115",
                name="Sellemental",
                position=1,
                atk=2,
                health=2,
                max_health=2,
                minion_type="Elemental",
                text=db.resolve("BGS_115").text,
            )
        ],
        hand=[
            HandCardState(
                entity_id=11,
                card_id="GAME_005",
                name="The Coin",
                position=1,
                card_type="SPELL",
                cost=0,
                text="Gain 1 Gold this turn only.",
            )
        ],
    )
    txt = format_state_text(state)
    assert "Give a friendly minion Reborn" in txt
    assert "When you sell this, add a 2/2 Elemental" in txt
    assert "Gain 1 Gold this turn only." in txt

    actions = generate_legal_actions(state)
    buy_label = next(a.label for a in actions if a.action_type == "BUY")
    hp_label = next(a.label for a in actions if a.action_type == "HERO_POWER")
    spell_label = next(a.label for a in actions if a.action_type == "PLAY")
    assert "When you sell this" in buy_label
    assert "Reborn" in hp_label
    assert "Gain 1 Gold" in spell_label

    msgs = build_prompt(state, actions)
    assert len(msgs) == 2
    assert "When you sell this" in msgs[1]["content"]
