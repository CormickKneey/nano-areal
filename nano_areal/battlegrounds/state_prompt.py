"""Compact prompt builder, legal action menu generator, and strict output parser."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from nano_areal.battlegrounds.power_log import BattlegroundsState

ActionType = Literal[
    "BUY",
    "BUY_TIMEWARPED",
    "SELL",
    "PLAY",
    "REORDER",
    "UPGRADE",
    "REFRESH",
    "FREEZE",
    "HERO_POWER",
    "DISCOVER",
    "END_TURN",
]

SYSTEM_PROMPT = (
    "You are an expert Hearthstone Battlegrounds AI agent. "
    "Pick the single best legal action ID for the current state. "
    "Strategy: upgrade Tavern regularly (typically T2 on Turn 2, scaling to T3-T5 in "
    "midgame when affordable rather than staying at T1); during Special/Timewarped "
    "Tavern, prioritize buying strong Timewarped cards with Chronum. "
    "Be concise. Always include brief reasoning inside <think>...</think> "
    "before <action>ID</action>. Respond strictly in this format:\n"
    "<think>short strategic reasoning (max 2 sentences)</think>\n"
    "<action>ID</action>\n\n"
    "Example:\n"
    "<think>Turn 1 with 3 gold; buying Sellemental gives economy "
    "and a strong 2/2 body.</think>\n"
    "<action>0</action>"
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_ACTION_TAG_START_RE = re.compile(r"<action\b", re.IGNORECASE)
_ACTION_RE = re.compile(r"<action>\s*(-?\d+)\s*</action>", re.IGNORECASE)


@dataclass(frozen=True)
class LegalAction:
    """One legal Battlegrounds action with deterministic integer ID."""

    action_id: int
    action_type: ActionType
    label: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.action_id,
            "type": self.action_type,
            "label": self.label,
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class ParsedDecision:
    """Strict parse result from a model completion."""

    think_text: str
    action_id: int | None
    action: LegalAction | None
    valid: bool
    error: str | None = None


def generate_legal_actions(state: BattlegroundsState) -> list[LegalAction]:
    """Generate a deterministic, compact list of legal actions `[0..K]`."""
    raw_actions: list[tuple[ActionType, str, dict[str, Any]]] = []

    # 0. Special / Timewarped Tavern locks normal board actions (UPGRADE/HP/etc.)
    if state.is_timewarped_shop:
        for idx, offer in enumerate(state.timewarped_cards):
            if state.chronum_left >= offer.cost:
                tribe = f" {offer.minion_type}" if offer.minion_type else ""
                kw = f" [{','.join(offer.keywords)}]" if offer.keywords else ""
                stats = (
                    f"{offer.atk}/{offer.health}"
                    if offer.card_type == "MINION"
                    else offer.card_type
                )
                raw_actions.append(
                    (
                        "BUY_TIMEWARPED",
                        f"BUY_TIMEWARPED [{idx + 1}] {offer.name} "
                        f"({stats}{tribe}, {offer.cost} Chronum){kw}",
                        {
                            "shop_index": idx,
                            "shop_count": len(state.timewarped_cards),
                            "entity_id": offer.entity_id,
                            "card_id": offer.card_id,
                            "cost": offer.cost,
                            "timewarped": True,
                        },
                    )
                )
        if not raw_actions:
            raw_actions.append(
                (
                    "END_TURN",
                    "END_TURN (finish Timewarped Tavern)",
                    {"timewarped": True},
                )
            )
        return _number_actions(raw_actions)

    # 1. Discover / hero selection choices mask all other actions
    if state.discover_options:
        for opt in state.discover_options:
            stats = f" ({opt.atk}/{opt.health})" if opt.card_type == "MINION" else ""
            raw_actions.append(
                (
                    "DISCOVER",
                    f"DISCOVER [{opt.index + 1}] {opt.name}{stats}",
                    {
                        "choice_index": opt.index,
                        "choice_count": len(state.discover_options),
                        "entity_id": opt.entity_id,
                        "card_id": opt.card_id,
                    },
                )
            )
        return _number_actions(raw_actions)

    # Only recruiting phase exposes full shop/board/hand actions
    if state.phase != "recruiting":
        return []

    # 2. BUY from shop
    hand_full = len(state.hand) >= 10
    for idx, offer in enumerate(state.shop):
        if state.gold >= offer.cost and not hand_full:
            tribe = f" {offer.minion_type}" if offer.minion_type else ""
            kw = f" [{','.join(offer.keywords)}]" if offer.keywords else ""
            stats = (
                f"{offer.atk}/{offer.health}"
                if offer.card_type == "MINION"
                else offer.card_type
            )
            raw_actions.append(
                (
                    "BUY",
                    f"BUY [{idx + 1}] {offer.name} ({stats}{tribe}, {offer.cost}g){kw}",
                    {
                        "shop_index": idx,
                        "shop_count": len(state.shop),
                        "entity_id": offer.entity_id,
                        "cost": offer.cost,
                    },
                )
            )

    # 3. PLAY from hand
    board_count = len(state.board)
    for idx, card in enumerate(state.hand):
        if card.cost > state.gold:
            continue
        if card.card_type == "MINION":
            if board_count >= 7:
                continue
            if board_count == 0:
                positions = [(1, "center")]
            else:
                positions = [(1, "left"), (board_count + 1, "right")]
            for pos, side in positions:
                raw_actions.append(
                    (
                        "PLAY",
                        f"PLAY [{idx + 1}] {card.name} "
                        f"({card.atk}/{card.health}) -> {side} (pos {pos})",
                        {
                            "hand_index": idx,
                            "hand_count": len(state.hand),
                            "entity_id": card.entity_id,
                            "board_pos": pos,
                            "board_count": board_count,
                            "card_type": "MINION",
                        },
                    )
                )
        else:
            if card.needs_target and board_count > 0:
                for b_idx, target in enumerate(state.board):
                    raw_actions.append(
                        (
                            "PLAY",
                            f"PLAY [{idx + 1}] {card.name} "
                            f"-> {target.name} [pos {b_idx + 1}]",
                            {
                                "hand_index": idx,
                                "hand_count": len(state.hand),
                                "entity_id": card.entity_id,
                                "target_board_index": b_idx,
                                "target_entity_id": target.entity_id,
                                "board_count": board_count,
                                "card_type": card.card_type,
                            },
                        )
                    )
            elif not card.needs_target:
                raw_actions.append(
                    (
                        "PLAY",
                        f"PLAY [{idx + 1}] {card.name} (spell)",
                        {
                            "hand_index": idx,
                            "hand_count": len(state.hand),
                            "entity_id": card.entity_id,
                            "board_count": board_count,
                            "card_type": card.card_type,
                        },
                    )
                )

    # 4. SELL from board
    for idx, minion in enumerate(state.board):
        raw_actions.append(
            (
                "SELL",
                f"SELL [{idx + 1}] {minion.name} ({minion.atk}/{minion.health}, +1g)",
                {
                    "board_index": idx,
                    "board_count": board_count,
                    "entity_id": minion.entity_id,
                },
            )
        )

    # 5. REORDER adjacent minions on board (bounded: at most 6 actions)
    if board_count >= 2:
        for idx in range(board_count - 1):
            left = state.board[idx]
            right = state.board[idx + 1]
            raw_actions.append(
                (
                    "REORDER",
                    f"REORDER swap [{idx + 1}] {left.name} "
                    f"<-> [{idx + 2}] {right.name}",
                    {
                        "from_index": idx,
                        "to_index": idx + 1,
                        "board_count": board_count,
                    },
                )
            )

    # 6. Tavern controls: UPGRADE, REFRESH, FREEZE, HERO_POWER
    if state.tavern_tier < 6 and state.gold >= state.upgrade_cost:
        raw_actions.append(
            (
                "UPGRADE",
                f"UPGRADE Tavern to T{state.tavern_tier + 1} ({state.upgrade_cost}g)",
                {"target_tier": state.tavern_tier + 1, "cost": state.upgrade_cost},
            )
        )

    if state.gold >= state.refresh_cost:
        raw_actions.append(
            (
                "REFRESH",
                f"REFRESH shop ({state.refresh_cost}g)",
                {"cost": state.refresh_cost},
            )
        )

    if state.shop:
        verb = "UNFREEZE" if state.shop_frozen else "FREEZE"
        raw_actions.append(
            (
                "FREEZE",
                f"{verb} shop (0g)",
                {"currently_frozen": state.shop_frozen},
            )
        )

    hero = state.hero
    if (
        hero is not None
        and hero.hero_power_id is not None
        and not hero.hero_power_passive
        and not hero.hero_power_exhausted
        and state.gold >= hero.hero_power_cost
    ):
        raw_actions.append(
            (
                "HERO_POWER",
                f"HERO_POWER {hero.hero_power_name or 'Use'} ({hero.hero_power_cost}g)",
                {
                    "entity_id": hero.hero_power_id,
                    "cost": hero.hero_power_cost,
                },
            )
        )

    # 7. END_TURN is always available during recruiting
    raw_actions.append(("END_TURN", "END_TURN (finish recruiting)", {}))
    return _number_actions(raw_actions)


def _number_actions(
    raw_actions: list[tuple[ActionType, str, dict[str, Any]]],
) -> list[LegalAction]:
    return [
        LegalAction(
            action_id=idx,
            action_type=action_type,
            label=label,
            params=params,
        )
        for idx, (action_type, label, params) in enumerate(raw_actions)
    ]


def estimate_tokens(text: str, tokenizer: Any | None = None) -> int:
    """Count tokens using a HF tokenizer if available, else conservative heuristic."""
    if tokenizer is not None:
        try:
            ids = tokenizer(text, add_special_tokens=False).input_ids
            return len(ids)
        except Exception:
            pass
    # Conservative ~3.2 chars/token estimate plus small safety buffer
    return max(1, (len(text) + 2) // 3)


def format_state_text(state: BattlegroundsState) -> str:
    """Render BattlegroundsState into a compact, deterministic text block."""
    hero = state.hero
    if hero is not None:
        hp_part = f"{hero.health}/{hero.max_health}" + (
            f"+{hero.armor}arm" if hero.armor > 0 else ""
        )
        hero_line = f"{hero.name} HP={hp_part}"
        if hero.hero_power_name:
            hp_status = (
                "passive"
                if hero.hero_power_passive
                else (
                    "used" if hero.hero_power_exhausted else f"{hero.hero_power_cost}g"
                )
            )
            hero_line += f" | HPwr={hero.hero_power_name}({hp_status})"
    else:
        hero_line = "Hero=Unknown"

    upgrade_str = f"Up={state.upgrade_cost}g" if state.tavern_tier < 6 else "Up=MAX"
    currency_str = (
        f"TIMEWARPED Chronum={state.chronum_left}/{state.chronum_max}"
        if state.is_timewarped_shop
        else f"Gold={state.gold}/{state.max_gold}"
    )
    header = (
        f"T{state.turn} [{state.phase}] | {hero_line} | "
        f"{currency_str} | "
        f"Tier={state.tavern_tier} ({upgrade_str}) | "
        f"LastCombatDelta={state.last_combat_hp_delta:+d}"
    )

    lines = [header]

    if state.is_timewarped_shop:
        if state.timewarped_cards:
            tw_items = []
            for i, c in enumerate(state.timewarped_cards, start=1):
                meta = [x for x in (c.minion_type, ",".join(c.keywords)) if x]
                suffix = f"({';'.join(meta)})" if meta else ""
                stats = (
                    f"{c.atk}/{c.health}" if c.card_type == "MINION" else c.card_type
                )
                tw_items.append(f"{i}:{c.name} {stats} {c.cost}Chronum{suffix}")
            lines.append("TimewarpedShop: " + " | ".join(tw_items))
        else:
            lines.append("TimewarpedShop: (empty)")

    if state.board:
        board_items = []
        for i, m in enumerate(state.board, start=1):
            meta = [x for x in (m.minion_type, ",".join(m.keywords)) if x]
            suffix = f"({';'.join(meta)})" if meta else ""
            gold_tag = "*" if m.golden else ""
            board_items.append(f"{i}:{gold_tag}{m.name} {m.atk}/{m.health}{suffix}")
        lines.append("Board: " + " | ".join(board_items))
    else:
        lines.append("Board: (empty)")

    if state.hand:
        hand_items = []
        for i, c in enumerate(state.hand, start=1):
            stats = (
                f" {c.atk}/{c.health}" if c.card_type == "MINION" else f" {c.card_type}"
            )
            hand_items.append(f"{i}:{c.name}{stats}")
        lines.append("Hand: " + " | ".join(hand_items))
    else:
        lines.append("Hand: (empty)")

    if state.shop:
        shop_items = []
        for i, s in enumerate(state.shop, start=1):
            meta = [x for x in (s.minion_type, ",".join(s.keywords)) if x]
            suffix = f"({';'.join(meta)})" if meta else ""
            fz = "[F]" if s.frozen else ""
            stats = f"{s.atk}/{s.health}" if s.card_type == "MINION" else s.card_type
            shop_items.append(f"{i}:{s.name} {stats} {s.cost}g{suffix}{fz}")
        lines.append("Shop: " + " | ".join(shop_items))
    else:
        lines.append("Shop: (empty)")

    if state.discover_options:
        opts = [
            f"{d.index + 1}:{d.name}"
            + (f" {d.atk}/{d.health}" if d.card_type == "MINION" else "")
            for d in state.discover_options
        ]
        lines.append("Discover: " + " | ".join(opts))

    return "\n".join(lines)


def build_prompt(
    state: BattlegroundsState,
    legal_actions: list[LegalAction],
    playbook_rules: list[str] | None = None,
    *,
    max_prompt_tokens: int = 1200,
    tokenizer: Any | None = None,
) -> list[dict[str, str]]:
    """Build compact `[system, user]` chat messages within `max_prompt_tokens`."""
    state_block = format_state_text(state)
    actions_lines = ["Actions:"] + [f"[{a.action_id}] {a.label}" for a in legal_actions]
    actions_block = "\n".join(actions_lines)

    sys_tokens = estimate_tokens(SYSTEM_PROMPT, tokenizer)
    base_user = f"{state_block}\n\n{actions_block}"
    budget = max(128, max_prompt_tokens - sys_tokens - 16)

    # Fit as many active playbook rules as budget allows
    rules = [r.strip() for r in (playbook_rules or []) if r and r.strip()]
    included_rules: list[str] = []
    if rules:
        for rule in rules:
            candidate_rules = included_rules + [f"- {rule}"]
            rules_block = "Playbook:\n" + "\n".join(candidate_rules)
            candidate_user = f"{state_block}\n\n{rules_block}\n\n{actions_block}"
            if estimate_tokens(candidate_user, tokenizer) <= budget:
                included_rules = candidate_rules
            else:
                break

    if included_rules:
        user_content = (
            f"{state_block}\n\nPlaybook:\n"
            + "\n".join(included_rules)
            + f"\n\n{actions_block}"
        )
    else:
        user_content = base_user

    # Hard safeguard if actions + state alone exceed budget: compact action labels
    if estimate_tokens(user_content, tokenizer) > budget:
        compact_actions = ["Actions:"] + [
            f"[{a.action_id}] {a.label[:48]}" for a in legal_actions
        ]
        user_content = f"{state_block}\n\n" + "\n".join(compact_actions)
        if estimate_tokens(user_content, tokenizer) > budget:
            max_chars = max(120, budget * 3)
            user_content = user_content[:max_chars]

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _extract_decision_think(text: str, *, fallback_label: str) -> str:
    """Extract `<think>...</think>` with guaranteed non-empty CoT fallback."""
    think_match = _THINK_RE.search(text)
    if think_match:
        think_body = think_match.group(1).strip()
        if think_body:
            return think_body

    action_start = _ACTION_TAG_START_RE.search(text)
    pre_text = text[: action_start.start()] if action_start else text
    pre_text = _THINK_TAG_RE.sub("", pre_text).strip()
    if pre_text:
        return pre_text[:400]

    return (
        f"Selected action: {fallback_label} "
        "(direct model output without <think> tag)"
    )


def parse_decision(
    response_text: str,
    legal_actions: list[LegalAction],
) -> ParsedDecision:
    """Strictly parse `<think>...</think>` and `<action>id</action>` vs legal mask."""
    text = response_text or ""

    action_matches = _ACTION_RE.findall(text)
    if not action_matches:
        think_text = _extract_decision_think(
            text, fallback_label="INVALID (missing <action> tag)"
        )
        return ParsedDecision(
            think_text=think_text,
            action_id=None,
            action=None,
            valid=False,
            error="Missing <action>ID</action> tag",
        )

    # Use the final <action> tag if the model repeated it after revising its thought
    raw_id = action_matches[-1]
    try:
        action_id = int(raw_id)
    except ValueError:
        think_text = _extract_decision_think(
            text, fallback_label=f"INVALID ({raw_id!r})"
        )
        return ParsedDecision(
            think_text=think_text,
            action_id=None,
            action=None,
            valid=False,
            error=f"Non-integer action ID: {raw_id!r}",
        )

    by_id = {a.action_id: a for a in legal_actions}
    action = by_id.get(action_id)
    if action is None:
        think_text = _extract_decision_think(
            text, fallback_label=f"ILLEGAL ID {action_id}"
        )
        return ParsedDecision(
            think_text=think_text,
            action_id=action_id,
            action=None,
            valid=False,
            error=(
                f"Illegal action ID {action_id}; "
                f"valid range 0..{max(by_id) if by_id else -1}"
            ),
        )

    think_text = _extract_decision_think(text, fallback_label=action.label)
    return ParsedDecision(
        think_text=think_text,
        action_id=action_id,
        action=action,
        valid=True,
        error=None,
    )
