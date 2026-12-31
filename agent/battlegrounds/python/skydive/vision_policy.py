from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from skydive.executor import BoardGeometry, ExecutorCommand
from skydive.plugin import (
    PRIMITIVE_VISUAL_OPS,
    ParsedAction,
    VisualAction,
    ground_primitive_action,
    parse_primitive_visual_action,
)
from skydive.state_prompt import LegalAction

VISION_ONLY_SYSTEM_PROMPT = (
    "You are an autonomous vision-only Hearthstone Battlegrounds AI agent. "
    "Inspect the live game screenshot and recent self-generated actions to pick "
    "the single best screen-grounded visual action. "
    "Strategy: level up regularly on curve, spend coins efficiently, play "
    "minions from hand onto the board, and during Timewarped offers prioritize "
    "strong Timewarped picks. "
    "All slot indices are 0-based left-to-right as visible on screen.\n"
    "Allowed visual actions inside <action>...</action>:\n"
    "- PICK_HERO(0..3): choose hero portrait during hero selection\n"
    "- BUY(0..6): buy tavern offer by left-to-right slot index\n"
    "- PLAY(0..9): play hand card by left-to-right slot index\n"
    "- PLAY(hand_idx, board_idx): play hand card (0..9) to/on board slot (0..6)\n"
    "- SELL(0..6): sell board minion by left-to-right slot index\n"
    "- REORDER(from_idx, to_idx): swap two board minions (0..6)\n"
    "- UPGRADE: upgrade tavern level\n"
    "- REFRESH: roll new tavern offers\n"
    "- FREEZE: toggle tavern freeze\n"
    "- HERO_POWER: activate hero power\n"
    "- DISCOVER(0..2): pick discover choice left-to-right\n"
    "- BUY_TIMEWARPED(0..5): buy Timewarped tavern offer left-to-right\n"
    "- END_TURN: finish recruiting phase\n"
    "- CLICK(x, y) / DRAG(x1, y1, x2, y2) / WAIT: normalized [0.0, 1.0] fallback\n"
    "Always include brief visual reasoning in <think>...</think> before "
    "<action>OP</action>. Respond strictly in this format:\n"
    "<think>concise visual reasoning (1-2 sentences)</think>\n"
    "<action>OP</action>\n\n"
    "Example:\n"
    "<think>Turn 1 with 3 coins visible and three minions in the tavern; "
    "buying the leftmost economy minion gives the best opening.</think>\n"
    "<action>BUY(0)</action>"
)

POWER_LOG_LEAK_MARKERS: tuple[str, ...] = (
    "Entity",
    "Gold:",
    "Gold=",
    "Tavern Tier",
    "Tier=",
    "Shop (",
    "Shop:",
    "Board (",
    "Board:",
    "Hand:",
    "Hand (",
    "Legal Actions",
    "Actions:\n",
    "TimewarpedShop:",
    "Discover:",
    "LastCombatDelta=",
    "HPwr=",
    "Power.log",
)

BG_ZERO_ARG_OPS: frozenset[str] = frozenset(
    {"UPGRADE", "REFRESH", "FREEZE", "HERO_POWER", "END_TURN"}
)
BG_INDEX_LIMITS: dict[str, int] = {
    "PICK_HERO": 3,
    "BUY": 6,
    "BUY_TIMEWARPED": 5,
    "SELL": 6,
    "DISCOVER": 7,
}

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_ACTION_START_RE = re.compile(r"<action\b", re.IGNORECASE)
_ACTION_BODY_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL | re.IGNORECASE)
_OP_CALL_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?\s*$")
_INT_RE = re.compile(r"^\s*(-?\d+)\s*$")
_BRACKET_IDX_RE = re.compile(r"\[(\d+)\]")
_TARGET_POS_RE = re.compile(r"->.*\[pos\s+(\d+)\]", re.IGNORECASE)
_MINION_POS_RE = re.compile(
    r"->\s*(left|right|center)\s*\(pos\s+(\d+)\)", re.IGNORECASE
)
_REORDER_RE = re.compile(r"\[(\d+)\].*<->.*\[(\d+)\]")


def find_power_log_leakage(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    hits: list[str] = []
    seen: set[str] = set()
    for msg in messages:
        content = msg.get("content", "")
        texts: list[str] = []
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping) and block.get("type") == "text":
                    texts.append(str(block.get("text") or ""))
        joined = "\n".join(texts)
        for marker in POWER_LOG_LEAK_MARKERS:
            if marker in joined and marker not in seen:
                seen.add(marker)
                hits.append(marker)
    return hits


def build_vision_only_user_text(
    action_history: Sequence[str] = (),
    *,
    frame_changed: bool | None = None,
    history_window: int = 6,
) -> str:
    limit = max(0, int(history_window))
    recent = [str(a).strip() for a in action_history if str(a).strip()]
    if limit > 0:
        recent = recent[-limit:]
    else:
        recent = []
    hist_line = "Recent actions: " + (" -> ".join(recent) if recent else "none")
    lines = [hist_line]
    if frame_changed is not None:
        lines.append(f"Previous frame changed: {'yes' if frame_changed else 'no'}")
    lines.append("Inspect the screenshot and choose the next visual action.")
    return "\n".join(lines)


def build_vision_only_prompt(
    frame_ref: str,
    *,
    action_history: Sequence[str] = (),
    frame_changed: bool | None = None,
    history_window: int = 6,
    system_prompt: str = VISION_ONLY_SYSTEM_PROMPT,
    image_format: Literal["openai", "dataset"] = "openai",
) -> list[dict[str, Any]]:
    user_text = build_vision_only_user_text(
        action_history,
        frame_changed=frame_changed,
        history_window=history_window,
    )
    if image_format == "dataset":
        img_block: dict[str, Any] = {"type": "image", "image": frame_ref}
    else:
        img_block = {"type": "image_url", "image_url": {"url": frame_ref}}
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                img_block,
                {"type": "text", "text": user_text},
            ],
        },
    ]


def _extract_think(text: str, *, fallback_label: str) -> str:
    m = _THINK_RE.search(text)
    if m and m.group(1).strip():
        return m.group(1).strip()
    start = _ACTION_START_RE.search(text)
    pre = text[: start.start()] if start is not None else text
    pre = _THINK_TAG_RE.sub("", pre).strip()
    if pre:
        return pre[:400]
    return f"Selected visual action: {fallback_label}"


def _parse_int_arg(tok: str) -> int | None:
    cleaned = tok.strip().strip("[]").upper()
    if len(cleaned) >= 2 and cleaned[0] in ("S", "B", "H", "D", "C"):
        cleaned = cleaned[1:]
    m = _INT_RE.match(cleaned)
    if not m:
        return None
    return int(m.group(1))


def parse_vision_action(raw_text: str) -> ParsedAction:
    text = raw_text or ""
    matches = _ACTION_BODY_RE.findall(text)
    if not matches:
        return ParsedAction(
            action=None,
            think_text=_extract_think(text, fallback_label="INVALID"),
            valid=False,
            raw_text=text,
            error="Missing <action>...</action> tag",
        )

    body = matches[-1].strip()
    if not body:
        return ParsedAction(
            action=None,
            think_text=_extract_think(text, fallback_label="INVALID"),
            valid=False,
            raw_text=text,
            error="Empty <action> body",
        )

    m = _OP_CALL_RE.match(body)
    if m:
        op = m.group(1).upper()
        arg_raw = (m.group(2) or "").strip()
        raw_args = (
            [tok.strip() for tok in re.split(r"[\s,]+", arg_raw) if tok.strip()]
            if arg_raw
            else []
        )
    else:
        tokens = [tok.strip() for tok in re.split(r"[\s,]+", body) if tok.strip()]
        op = tokens[0].upper()
        raw_args = tokens[1:]

    if op == "UNFREEZE":
        op = "FREEZE"
    elif op == "ROLL":
        op = "REFRESH"
    elif op == "SWAP":
        op = "REORDER"

    if op in PRIMITIVE_VISUAL_OPS:
        prim = parse_primitive_visual_action(
            body,
            think_text=_extract_think(text, fallback_label=body),
            raw_text=text,
        )
        return prim

    if op in BG_ZERO_ARG_OPS:
        if raw_args:
            return ParsedAction(
                action=None,
                think_text=_extract_think(text, fallback_label=f"INVALID({op})"),
                valid=False,
                raw_text=text,
                error=f"{op} takes no arguments",
            )
        act = VisualAction(op=op, args=(), label=op, raw=body)
        return ParsedAction(
            action=act,
            think_text=_extract_think(text, fallback_label=op),
            valid=True,
            raw_text=text,
        )

    if op in BG_INDEX_LIMITS:
        if len(raw_args) != 1:
            return ParsedAction(
                action=None,
                think_text=_extract_think(text, fallback_label=f"INVALID({op})"),
                valid=False,
                raw_text=text,
                error=f"{op} requires 1 index argument",
            )
        idx = _parse_int_arg(raw_args[0])
        max_idx = BG_INDEX_LIMITS[op]
        if idx is None or not (0 <= idx <= max_idx):
            return ParsedAction(
                action=None,
                think_text=_extract_think(text, fallback_label=f"INVALID({op})"),
                valid=False,
                raw_text=text,
                error=f"{op} index must be in 0..{max_idx}, got {raw_args[0]!r}",
            )
        act = VisualAction(op=op, args=(idx,), label=f"{op}({idx})", raw=body)
        return ParsedAction(
            action=act,
            think_text=_extract_think(text, fallback_label=act.label),
            valid=True,
            raw_text=text,
        )

    if op == "PLAY":
        if len(raw_args) == 1:
            h_idx = _parse_int_arg(raw_args[0])
            if h_idx is None or not (0 <= h_idx <= 9):
                return ParsedAction(
                    action=None,
                    think_text=_extract_think(text, fallback_label="INVALID(PLAY)"),
                    valid=False,
                    raw_text=text,
                    error=f"PLAY hand_idx must be in 0..9, got {raw_args[0]!r}",
                )
            act = VisualAction(
                op="PLAY", args=(h_idx,), label=f"PLAY({h_idx})", raw=body
            )
            return ParsedAction(
                action=act,
                think_text=_extract_think(text, fallback_label=act.label),
                valid=True,
                raw_text=text,
            )
        if len(raw_args) == 2:
            h_idx = _parse_int_arg(raw_args[0])
            b_idx = _parse_int_arg(raw_args[1])
            if h_idx is None or not (0 <= h_idx <= 9):
                return ParsedAction(
                    action=None,
                    think_text=_extract_think(text, fallback_label="INVALID(PLAY)"),
                    valid=False,
                    raw_text=text,
                    error=f"PLAY hand_idx must be in 0..9, got {raw_args[0]!r}",
                )
            if b_idx is None or not (0 <= b_idx <= 6):
                return ParsedAction(
                    action=None,
                    think_text=_extract_think(text, fallback_label="INVALID(PLAY)"),
                    valid=False,
                    raw_text=text,
                    error=f"PLAY board_idx must be in 0..6, got {raw_args[1]!r}",
                )
            act = VisualAction(
                op="PLAY",
                args=(h_idx, b_idx),
                label=f"PLAY({h_idx}, {b_idx})",
                raw=body,
            )
            return ParsedAction(
                action=act,
                think_text=_extract_think(text, fallback_label=act.label),
                valid=True,
                raw_text=text,
            )
        return ParsedAction(
            action=None,
            think_text=_extract_think(text, fallback_label="INVALID(PLAY)"),
            valid=False,
            raw_text=text,
            error="PLAY requires 1 or 2 integer arguments",
        )

    if op == "REORDER":
        if len(raw_args) != 2:
            return ParsedAction(
                action=None,
                think_text=_extract_think(text, fallback_label="INVALID(REORDER)"),
                valid=False,
                raw_text=text,
                error="REORDER requires 2 integer arguments (from_idx, to_idx)",
            )
        a = _parse_int_arg(raw_args[0])
        b = _parse_int_arg(raw_args[1])
        if a is None or b is None or not (0 <= a <= 6 and 0 <= b <= 6) or a == b:
            return ParsedAction(
                action=None,
                think_text=_extract_think(text, fallback_label="INVALID(REORDER)"),
                valid=False,
                raw_text=text,
                error=(
                    "REORDER indices must be distinct ints in 0..6, "
                    f"got {raw_args!r}"
                ),
            )
        act = VisualAction(
            op="REORDER", args=(a, b), label=f"REORDER({a}, {b})", raw=body
        )
        return ParsedAction(
            action=act,
            think_text=_extract_think(text, fallback_label=act.label),
            valid=True,
            raw_text=text,
        )

    return ParsedAction(
        action=None,
        think_text=_extract_think(text, fallback_label=f"INVALID({op})"),
        valid=False,
        raw_text=text,
        error=f"Unsupported visual op: {op!r}",
    )


def ground_vision_action(
    action: VisualAction,
    geometry: BoardGeometry | None = None,
    *,
    shop_count: int = 5,
    hand_count: int = 4,
    board_count: int = 4,
    discover_count: int = 3,
    hero_count: int = 4,
    timewarped_count: int = 4,
) -> list[ExecutorCommand]:
    geom = geometry or BoardGeometry()
    op = action.op.upper()
    label = action.label or action.canonical_str()

    if op in PRIMITIVE_VISUAL_OPS:
        return ground_primitive_action(action, geom)

    if op == "PICK_HERO":
        idx = int(action.args[0])
        count = min(4, max(hero_count, idx + 1))
        pt = geom.discover_slot(idx, count)
        confirm = geom.hero_confirm_button()
        return [
            ExecutorCommand("click", pt.x, pt.y, description=label),
            ExecutorCommand(
                "click", confirm.x, confirm.y, description="Confirm hero"
            ),
        ]

    if op == "DISCOVER":
        idx = int(action.args[0])
        count = min(8, max(discover_count, idx + 1))
        pt = geom.discover_slot(idx, count)
        return [ExecutorCommand("click", pt.x, pt.y, description=label)]

    if op == "BUY":
        idx = int(action.args[0])
        count = min(7, max(shop_count, idx + 1))
        src = geom.shop_slot(idx, count)
        dst = geom.hand_buy_drop_zone()
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 380, label)]

    if op == "BUY_TIMEWARPED":
        idx = int(action.args[0])
        count = min(7, max(timewarped_count, idx + 1))
        src = geom.timewarped_slot(idx, count)
        dst = geom.hand_buy_drop_zone()
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 380, label)]

    if op == "PLAY":
        h_idx = int(action.args[0])
        h_cnt = min(10, max(hand_count, h_idx + 1))
        src = geom.hand_slot(h_idx, h_cnt)
        if len(action.args) >= 2:
            b_idx = int(action.args[1])
            b_cnt = min(7, max(board_count, b_idx + 1))
            dst = geom.board_slot(b_idx, b_cnt)
        else:
            dst = geom.board_drop_slot(1, 0)
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 380, label)]

    if op == "SELL":
        idx = int(action.args[0])
        count = min(7, max(board_count, idx + 1))
        src = geom.board_slot(idx, count)
        dst = geom.bob_sell_zone()
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 380, label)]

    if op == "REORDER":
        a, b = int(action.args[0]), int(action.args[1])
        count = min(7, max(board_count, a + 1, b + 1))
        src = geom.board_slot(a, count)
        dst = geom.board_slot(b, count)
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 380, label)]

    if op == "UPGRADE":
        pt = geom.upgrade_button()
        return [ExecutorCommand("click", pt.x, pt.y, description=label)]

    if op == "REFRESH":
        pt = geom.refresh_button()
        return [ExecutorCommand("click", pt.x, pt.y, description=label)]

    if op == "FREEZE":
        pt = geom.freeze_button()
        return [ExecutorCommand("click", pt.x, pt.y, description=label)]

    if op == "HERO_POWER":
        pt = geom.hero_power_button()
        return [ExecutorCommand("click", pt.x, pt.y, description=label)]

    if op == "END_TURN":
        pt = geom.end_turn_button()
        return [ExecutorCommand("click", pt.x, pt.y, description=label)]

    raise ValueError(f"Unsupported vision action op: {op!r}")


def legal_action_to_vision_action(
    action_type: str,
    label: str,
    params: Mapping[str, Any] | None = None,
    *,
    phase: str = "recruiting",
) -> VisualAction | None:
    atype = str(action_type or "").strip().upper()
    if atype == "UNFREEZE":
        atype = "FREEZE"
    p = dict(params or {})

    if atype in BG_ZERO_ARG_OPS:
        return VisualAction(op=atype, args=(), label=atype, raw=atype)

    if atype == "DISCOVER":
        idx = p.get("choice_index")
        if idx is None:
            m = _BRACKET_IDX_RE.search(label)
            if m is None:
                return None
            idx = int(m.group(1)) - 1
        idx_i = int(idx)
        if phase == "hero_select" and 0 <= idx_i <= 3:
            return VisualAction(
                op="PICK_HERO",
                args=(idx_i,),
                label=f"PICK_HERO({idx_i})",
                raw=f"PICK_HERO({idx_i})",
            )
        if 0 <= idx_i <= 7:
            return VisualAction(
                op="DISCOVER",
                args=(idx_i,),
                label=f"DISCOVER({idx_i})",
                raw=f"DISCOVER({idx_i})",
            )
        return None

    if atype == "BUY_TIMEWARPED" or (atype == "BUY" and p.get("timewarped")):
        idx = p.get("shop_index")
        if idx is None:
            m = _BRACKET_IDX_RE.search(label)
            if m is None:
                return None
            idx = int(m.group(1)) - 1
        idx_i = int(idx)
        if 0 <= idx_i <= 5:
            return VisualAction(
                op="BUY_TIMEWARPED",
                args=(idx_i,),
                label=f"BUY_TIMEWARPED({idx_i})",
                raw=f"BUY_TIMEWARPED({idx_i})",
            )
        return None

    if atype == "BUY":
        idx = p.get("shop_index")
        if idx is None:
            m = _BRACKET_IDX_RE.search(label)
            if m is None:
                return None
            idx = int(m.group(1)) - 1
        idx_i = int(idx)
        if 0 <= idx_i <= 6:
            return VisualAction(
                op="BUY", args=(idx_i,), label=f"BUY({idx_i})", raw=f"BUY({idx_i})"
            )
        return None

    if atype == "SELL":
        idx = p.get("board_index")
        if idx is None:
            m = _BRACKET_IDX_RE.search(label)
            if m is None:
                return None
            idx = int(m.group(1)) - 1
        idx_i = int(idx)
        if 0 <= idx_i <= 6:
            return VisualAction(
                op="SELL", args=(idx_i,), label=f"SELL({idx_i})", raw=f"SELL({idx_i})"
            )
        return None

    if atype == "PLAY":
        h_idx = p.get("hand_index")
        if h_idx is None:
            m = _BRACKET_IDX_RE.search(label)
            if m is None:
                return None
            h_idx = int(m.group(1)) - 1
        h_i = int(h_idx)
        if not (0 <= h_i <= 9):
            return None

        if "target_board_index" in p and p["target_board_index"] is not None:
            b_i = max(0, min(6, int(p["target_board_index"])))
            return VisualAction(
                op="PLAY",
                args=(h_i, b_i),
                label=f"PLAY({h_i}, {b_i})",
                raw=f"PLAY({h_i}, {b_i})",
            )
        tm = _TARGET_POS_RE.search(label)
        if tm is not None:
            b_i = max(0, min(6, int(tm.group(1)) - 1))
            return VisualAction(
                op="PLAY",
                args=(h_i, b_i),
                label=f"PLAY({h_i}, {b_i})",
                raw=f"PLAY({h_i}, {b_i})",
            )

        mm = _MINION_POS_RE.search(label)
        if mm is not None:
            side = mm.group(1).lower()
            pos_1based = int(mm.group(2))
            if side == "center":
                return VisualAction(
                    op="PLAY", args=(h_i,), label=f"PLAY({h_i})", raw=f"PLAY({h_i})"
                )
            b_i = max(0, min(6, pos_1based - 1))
            return VisualAction(
                op="PLAY",
                args=(h_i, b_i),
                label=f"PLAY({h_i}, {b_i})",
                raw=f"PLAY({h_i}, {b_i})",
            )

        if (
            p.get("card_type") == "MINION"
            and p.get("board_pos") is not None
            and int(p.get("board_count") or 0) > 0
        ):
            b_i = max(0, min(6, int(p["board_pos"]) - 1))
            return VisualAction(
                op="PLAY",
                args=(h_i, b_i),
                label=f"PLAY({h_i}, {b_i})",
                raw=f"PLAY({h_i}, {b_i})",
            )

        return VisualAction(
            op="PLAY", args=(h_i,), label=f"PLAY({h_i})", raw=f"PLAY({h_i})"
        )

    if atype == "REORDER":
        a = p.get("from_index")
        b = p.get("to_index")
        if a is None or b is None:
            rm = _REORDER_RE.search(label)
            if rm is None:
                return None
            a = int(rm.group(1)) - 1
            b = int(rm.group(2)) - 1
        a_i, b_i = int(a), int(b)
        if 0 <= a_i <= 6 and 0 <= b_i <= 6 and a_i != b_i:
            return VisualAction(
                op="REORDER",
                args=(a_i, b_i),
                label=f"REORDER({a_i}, {b_i})",
                raw=f"REORDER({a_i}, {b_i})",
            )
        return None

    return None


def match_vision_action_to_legal(
    action: VisualAction,
    legal_actions: Sequence[LegalAction],
    *,
    phase: str = "recruiting",
) -> LegalAction | None:
    op = action.op.upper()
    if op in BG_ZERO_ARG_OPS:
        return next((a for a in legal_actions if a.action_type == op), None)

    if op in ("PICK_HERO", "DISCOVER") and action.args:
        idx = int(action.args[0])
        if op == "PICK_HERO" and phase not in ("hero_select", "recruiting", ""):
            return None
        return next(
            (
                a
                for a in legal_actions
                if a.action_type == "DISCOVER"
                and int(a.params.get("choice_index", -1)) == idx
            ),
            None,
        )

    if op == "BUY" and action.args:
        idx = int(action.args[0])
        return next(
            (
                a
                for a in legal_actions
                if a.action_type == "BUY"
                and not a.params.get("timewarped")
                and int(a.params.get("shop_index", -1)) == idx
            ),
            None,
        )

    if op == "BUY_TIMEWARPED" and action.args:
        idx = int(action.args[0])
        return next(
            (
                a
                for a in legal_actions
                if (
                    a.action_type == "BUY_TIMEWARPED"
                    or (a.action_type == "BUY" and a.params.get("timewarped"))
                )
                and int(a.params.get("shop_index", -1)) == idx
            ),
            None,
        )

    if op == "SELL" and action.args:
        idx = int(action.args[0])
        return next(
            (
                a
                for a in legal_actions
                if a.action_type == "SELL"
                and int(a.params.get("board_index", -1)) == idx
            ),
            None,
        )

    if op == "PLAY" and action.args:
        h_idx = int(action.args[0])
        candidates = [
            a
            for a in legal_actions
            if a.action_type == "PLAY"
            and int(a.params.get("hand_index", -1)) == h_idx
        ]
        if not candidates:
            return None
        if len(action.args) >= 2:
            b_idx = int(action.args[1])
            for cand in candidates:
                if (
                    "target_board_index" in cand.params
                    and int(cand.params["target_board_index"]) == b_idx
                ):
                    return cand
            for cand in candidates:
                if (
                    "board_pos" in cand.params
                    and int(cand.params["board_pos"]) - 1 == b_idx
                ):
                    return cand
        return candidates[0]

    if op == "REORDER" and len(action.args) == 2:
        a_i, b_i = int(action.args[0]), int(action.args[1])
        return next(
            (
                a
                for a in legal_actions
                if a.action_type == "REORDER"
                and (
                    (
                        int(a.params.get("from_index", -1)) == a_i
                        and int(a.params.get("to_index", -1)) == b_i
                    )
                    or (
                        int(a.params.get("from_index", -1)) == b_i
                        and int(a.params.get("to_index", -1)) == a_i
                    )
                )
            ),
            None,
        )

    return None
