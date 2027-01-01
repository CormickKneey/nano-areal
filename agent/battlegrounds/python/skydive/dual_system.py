from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from skydive.plugin import VisualAction
from skydive.vision_policy import parse_vision_action
from skydive.visual_frontend import SomDetectionResult, VisualHudState

GOAL_EMBED_DIM: int = 128

TURN_PLAN_MODES: tuple[str, ...] = (
    "TEMPO_STABILIZE",
    "LEVEL_GREED",
    "ROLL_FOR_ENGINE",
    "TRIPLE_HUNT",
    "ENDGAME_SCAM",
)

TURN_PLAN_TRIBES: tuple[str, ...] = (
    "NONE",
    "BEAST",
    "DEMON",
    "DRAGON",
    "ELEMENTAL",
    "MECH",
    "MURLOC",
    "NAGA",
    "PIRATE",
    "QUILBOAR",
    "UNDEAD",
    "MENAGERIE",
)

JEPA_OP_ORDER: tuple[str, ...] = (
    "PICK_HERO",
    "BUY",
    "BUY_TIMEWARPED",
    "PLAY",
    "SELL",
    "REORDER",
    "UPGRADE",
    "REFRESH",
    "FREEZE",
    "HERO_POWER",
    "DISCOVER",
    "END_TURN",
    "CLICK",
    "DRAG",
    "KEY",
    "WAIT",
)

_JEPA_OP_INDEX: dict[str, int] = {op: idx for idx, op in enumerate(JEPA_OP_ORDER)}
_PHASE_INDEX: dict[str, int] = {
    "HERO_SELECT": 0,
    "RECRUIT": 1,
    "DISCOVER": 2,
    "COMBAT": 3,
    "GAME_OVER": 4,
    "BG_LOBBY": 5,
}

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_PLAN_RE = re.compile(r"<plan>(.*?)</plan>", re.DOTALL | re.IGNORECASE)
_SLOT_INDEX_RE = re.compile(r"([SBHDC])(\d+)", re.IGNORECASE)

HIERARCHICAL_PLAN_SYSTEM_PROMPT: str = (
    "You are System 2, the strategic planner for a pure-vision Hearthstone "
    "Battlegrounds agent. The 960x540 screenshot has Set-of-Mark (SoM) tags "
    "overlaid on every interactive slot: [S0]..[S6] tavern offers, [B0]..[B6] "
    "board minions, [H0]..[H9] hand cards, [D0]..[D2] discover picks, "
    "[C0]..[C3] hero portraits, and [UPG]/[ROLL]/[FRZ]/[HP]/[END] buttons. "
    "Allowed queue ops: PICK_HERO(Ci), BUY(Si), PLAY(Hi), PLAY(Hi, Bj), "
    "SELL(Bi), REORDER(Bi, Bj), DISCOVER(Di), UPGRADE, REFRESH, FREEZE, "
    "HERO_POWER, END_TURN. "
    "Output ONLY brief visual reasoning inside <think>...</think> followed by "
    "a structured JSON TurnPlan inside <plan>...</plan>:\n"
    '<plan>{"mode":"TEMPO_STABILIZE|LEVEL_GREED|ROLL_FOR_ENGINE|TRIPLE_HUNT|'
    'ENDGAME_SCAM","target_tribe":"NONE|BEAST|DEMON|DRAGON|ELEMENTAL|MECH|'
    'MURLOC|NAGA|PIRATE|QUILBOAR|UNDEAD|MENAGERIE","queue":["UPGRADE",'
    '"BUY(S1)","PLAY(H0)"],"roll_budget":1,"keep_slots":["B0"],'
    '"sell_priority":["B2"]}</plan>\n'
    "Example:\n"
    "<think>Turn 3 with 5 coins; upgrading tavern then buying S0 and playing "
    "H0 maximizes tempo.</think>\n"
    '<plan>{"mode":"LEVEL_GREED","target_tribe":"NONE","queue":["UPGRADE",'
    '"BUY(S0)","PLAY(H0)"],"roll_budget":0,"keep_slots":["B0"],'
    '"sell_priority":[]}</plan>'
)

_QUEUE_OP_ALIASES: dict[str, str] = {
    "END": "END_TURN",
    "UPG": "UPGRADE",
    "FRZ": "FREEZE",
    "HP": "HERO_POWER",
    "ROLL": "REFRESH",
}


@dataclass(frozen=True)
class TurnPlan:
    mode: str = "TEMPO_STABILIZE"
    target_tribe: str = "NONE"
    queue: tuple[str, ...] = ()
    roll_budget: int = 0
    keep_slots: tuple[str, ...] = ()
    sell_priority: tuple[str, ...] = ()
    source: str = "plan"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "target_tribe": self.target_tribe,
            "queue": list(self.queue),
            "roll_budget": int(self.roll_budget),
            "keep_slots": list(self.keep_slots),
            "sell_priority": list(self.sell_priority),
            "source": self.source,
        }


@dataclass(frozen=True)
class ParsedTurnPlan:
    plan: TurnPlan | None
    first_action: VisualAction | None
    queue_actions: tuple[VisualAction, ...]
    think_text: str
    valid: bool
    from_plan_tag: bool
    raw_text: str
    error: str | None = None


@dataclass(frozen=True)
class System1Decision:
    action: VisualAction
    should_escalate: bool
    escalation_reason: str | None
    total_score: float
    causal_prob: float
    fast_policy_prob: float
    fast_policy_entropy: float
    matched_queue: bool
    predicted_placement: float = 4.5
    combat_win_prob: float = 0.5
    expected_hp_delta: float = 0.0
    latency_ms: float = 0.0


@dataclass
class DualSystemState:
    active_plan: TurnPlan | None = None
    plan_turn: int = 0
    plan_queue: list[VisualAction] = field(default_factory=list)
    goal_embed: list[float] = field(default_factory=lambda: [0.0] * GOAL_EMBED_DIM)
    rolls_used_in_turn: int = 0
    post_roll_pending: bool = False
    last_phase: str = "UNKNOWN"
    last_gold: int | None = None
    last_board_count: int = 0
    last_hand_count: int = 0
    last_shop_count: int = 0
    last_shop_signature: str = ""
    last_action_op: str = ""
    sys2_calls_in_turn: int = 0

    def reset_for_turn(self, turn: int) -> None:
        self.plan_turn = int(turn)
        self.active_plan = None
        self.plan_queue.clear()
        self.rolls_used_in_turn = 0
        self.post_roll_pending = False
        self.last_action_op = ""
        self.sys2_calls_in_turn = 0


@dataclass
class DualSystemTelemetry:
    sys1_actions: int = 0
    sys2_calls: int = 0
    sys1_escalations: int = 0
    sys1_latencies_ms: list[float] = field(default_factory=list)
    sys2_latencies_ms: list[float] = field(default_factory=list)
    per_turn_actions: dict[int, int] = field(default_factory=dict)
    jepa_values: list[float] = field(default_factory=list)
    jepa_td_errors: list[float] = field(default_factory=list)

    def record_sys1(self, turn: int, latency_ms: float) -> None:
        self.sys1_actions += 1
        self.sys1_latencies_ms.append(max(0.0, float(latency_ms)))
        self.per_turn_actions[turn] = self.per_turn_actions.get(turn, 0) + 1

    def record_sys2(
        self, turn: int, latency_ms: float, *, escalated: bool = False
    ) -> None:
        self.sys2_calls += 1
        if escalated:
            self.sys1_escalations += 1
        self.sys2_latencies_ms.append(max(0.0, float(latency_ms)))
        self.per_turn_actions[turn] = self.per_turn_actions.get(turn, 0) + 1

    def record_value(self, value: float) -> None:
        if math.isfinite(value):
            self.jepa_values.append(float(value))

    def record_td_errors(self, td_errors: Sequence[float]) -> None:
        for err in td_errors:
            if math.isfinite(err):
                self.jepa_td_errors.append(abs(float(err)))

    def summary(self) -> dict[str, float]:
        total = self.sys1_actions + self.sys2_calls
        sys1_ratio = float(self.sys1_actions) / float(total) if total > 0 else 0.0
        p50 = _percentile(self.sys1_latencies_ms, 50.0)
        p95 = _percentile(self.sys1_latencies_ms, 95.0)
        mean_lat = (
            sum(self.sys1_latencies_ms) / len(self.sys1_latencies_ms)
            if self.sys1_latencies_ms
            else 0.0
        )
        max_apm = max(self.per_turn_actions.values()) if self.per_turn_actions else 0
        v_mean = (
            sum(self.jepa_values) / len(self.jepa_values) if self.jepa_values else 0.0
        )
        td_err = (
            sum(self.jepa_td_errors) / len(self.jepa_td_errors)
            if self.jepa_td_errors
            else 0.0
        )
        return {
            "sys1_actions": float(self.sys1_actions),
            "sys2_calls": float(self.sys2_calls),
            "sys1_escalations": float(self.sys1_escalations),
            "sys1_ratio": round(sys1_ratio, 6),
            "sys1_latency_ms": round(mean_lat, 4),
            "sys1_latency_ms_p50": round(p50, 4),
            "sys1_latency_ms_p95": round(p95, 4),
            "max_turn_apm": float(max_apm),
            "jepa_v_mean": round(v_mean, 6),
            "jepa_td_err": round(td_err, 6),
        }


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _normalize_mode(raw: Any) -> str:
    s = str(raw or "").strip().upper().replace("-", "_").replace(" ", "_")
    return s if s in TURN_PLAN_MODES else "TEMPO_STABILIZE"


def _normalize_tribe(raw: Any) -> str:
    s = str(raw or "").strip().upper().replace("-", "_").replace(" ", "_")
    return s if s in TURN_PLAN_TRIBES else "NONE"


def _normalize_slot_list(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[str] = []
    for item in raw:
        m = _SLOT_INDEX_RE.search(str(item or "").strip())
        if m:
            tag = f"{m.group(1).upper()}{int(m.group(2))}"
            if tag not in out:
                out.append(tag)
    return tuple(out)


def _infer_mode_from_action(action: VisualAction) -> str:
    op = action.op.upper()
    if op == "UPGRADE":
        return "LEVEL_GREED"
    if op == "REFRESH":
        return "ROLL_FOR_ENGINE"
    return "TEMPO_STABILIZE"


def _extract_think_text(text: str) -> str:
    m = _THINK_RE.search(text)
    if m and m.group(1).strip():
        return m.group(1).strip()
    close_idx = text.lower().find("</think>")
    if close_idx > 0:
        head = re.sub(r"<[^>]+>", "", text[:close_idx]).strip(" .\n\t")
        if head:
            return head[:400]
    return ""


def _normalize_queue_item(raw: Any) -> str:
    s = str(raw or "").strip().strip("[]")
    upper = s.upper()
    if upper in _QUEUE_OP_ALIASES:
        return _QUEUE_OP_ALIASES[upper]
    return s


def parse_turn_plan(raw_text: str) -> ParsedTurnPlan:
    text = raw_text or ""
    think = _extract_think_text(text)
    plan_matches = _PLAN_RE.findall(text)
    if plan_matches:
        body = plan_matches[-1].strip()
        if body.startswith("```"):
            body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body, flags=re.IGNORECASE)
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            fallback = parse_vision_action(text)
            if fallback.valid and fallback.action is not None:
                act = fallback.action
                plan = TurnPlan(
                    mode=_infer_mode_from_action(act),
                    target_tribe="NONE",
                    queue=(act.canonical_str(),),
                    roll_budget=1 if act.op.upper() == "REFRESH" else 0,
                    source="action_fallback",
                )
                return ParsedTurnPlan(
                    plan=plan,
                    first_action=act,
                    queue_actions=(act,),
                    think_text=fallback.think_text,
                    valid=True,
                    from_plan_tag=False,
                    raw_text=text,
                )
            return ParsedTurnPlan(
                plan=None,
                first_action=None,
                queue_actions=(),
                think_text=think or "Invalid TurnPlan JSON",
                valid=False,
                from_plan_tag=True,
                raw_text=text,
                error=f"Invalid <plan> JSON: {exc}",
            )
        if not isinstance(payload, Mapping):
            return ParsedTurnPlan(
                plan=None,
                first_action=None,
                queue_actions=(),
                think_text=think or "Invalid TurnPlan object",
                valid=False,
                from_plan_tag=True,
                raw_text=text,
                error="<plan> payload must be a JSON object",
            )
        mode = _normalize_mode(payload.get("mode"))
        tribe = _normalize_tribe(payload.get("target_tribe"))
        raw_queue = payload.get("queue")
        queue_actions: list[VisualAction] = []
        queue_labels: list[str] = []
        if isinstance(raw_queue, (list, tuple)):
            for item in raw_queue:
                s = _normalize_queue_item(item)
                if not s:
                    continue
                parsed_item = parse_vision_action(f"<action>{s}</action>")
                if parsed_item.valid and parsed_item.action is not None:
                    queue_actions.append(parsed_item.action)
                    queue_labels.append(parsed_item.action.canonical_str())
        if not queue_actions:
            act_fallback = parse_vision_action(text)
            if act_fallback.valid and act_fallback.action is not None:
                queue_actions.append(act_fallback.action)
                queue_labels.append(act_fallback.action.canonical_str())
        try:
            roll_budget = max(0, min(12, int(payload.get("roll_budget", 0) or 0)))
        except (TypeError, ValueError):
            roll_budget = 0
        keep_slots = _normalize_slot_list(payload.get("keep_slots"))
        sell_priority = _normalize_slot_list(payload.get("sell_priority"))
        if not queue_actions:
            return ParsedTurnPlan(
                plan=None,
                first_action=None,
                queue_actions=(),
                think_text=think or "Empty TurnPlan queue",
                valid=False,
                from_plan_tag=True,
                raw_text=text,
                error="<plan> queue has no valid actions",
            )
        plan = TurnPlan(
            mode=mode,
            target_tribe=tribe,
            queue=tuple(queue_labels),
            roll_budget=roll_budget,
            keep_slots=keep_slots,
            sell_priority=sell_priority,
            source="plan",
        )
        return ParsedTurnPlan(
            plan=plan,
            first_action=queue_actions[0],
            queue_actions=tuple(queue_actions),
            think_text=think or f"TurnPlan {mode}: {', '.join(queue_labels[:3])}",
            valid=True,
            from_plan_tag=True,
            raw_text=text,
        )

    parsed_act = parse_vision_action(text)
    if parsed_act.valid and parsed_act.action is not None:
        act = parsed_act.action
        plan = TurnPlan(
            mode=_infer_mode_from_action(act),
            target_tribe="NONE",
            queue=(act.canonical_str(),),
            roll_budget=1 if act.op.upper() == "REFRESH" else 0,
            source="action_fallback",
        )
        return ParsedTurnPlan(
            plan=plan,
            first_action=act,
            queue_actions=(act,),
            think_text=parsed_act.think_text,
            valid=True,
            from_plan_tag=False,
            raw_text=text,
        )
    return ParsedTurnPlan(
        plan=None,
        first_action=None,
        queue_actions=(),
        think_text=parsed_act.think_text,
        valid=False,
        from_plan_tag=False,
        raw_text=text,
        error=parsed_act.error or "Missing <plan> or <action> tag",
    )


def encode_turn_plan_goal(
    plan: TurnPlan | None,
    hud: VisualHudState | None = None,
    som: SomDetectionResult | None = None,
) -> list[float]:
    vec = [0.0] * GOAL_EMBED_DIM
    if plan is not None:
        if plan.mode in TURN_PLAN_MODES:
            vec[TURN_PLAN_MODES.index(plan.mode)] = 1.0
        if plan.target_tribe in TURN_PLAN_TRIBES:
            vec[5 + TURN_PLAN_TRIBES.index(plan.target_tribe)] = 1.0
        vec[17] = min(1.0, max(0.0, float(plan.roll_budget) / 10.0))
        vec[18] = min(1.0, float(len(plan.queue)) / 8.0)
        vec[19] = 1.0 if plan.source == "plan" else 0.35

        for q_idx, item in enumerate(plan.queue[:8]):
            parsed = parse_vision_action(f"<action>{item}</action>")
            if not (parsed.valid and parsed.action is not None):
                continue
            act = parsed.action
            op_idx = _JEPA_OP_INDEX.get(act.op.upper(), 15)
            vec[20 + op_idx] += 1.0 / float(q_idx + 1)
            if q_idx == 0:
                vec[36 + op_idx] = 1.0
                if act.args and isinstance(act.args[0], int):
                    slot_i = int(act.args[0])
                    if act.op.upper() in ("BUY", "BUY_TIMEWARPED") and 0 <= slot_i < 7:
                        vec[52 + slot_i] = 1.0
                    elif act.op.upper() == "PLAY" and 0 <= slot_i < 7:
                        vec[59 + slot_i] = 1.0
                    elif act.op.upper() == "SELL" and 0 <= slot_i < 7:
                        vec[59 + slot_i] = -1.0
                    elif 0 <= slot_i < 2:
                        vec[66 + slot_i] = 1.0

        for tag in plan.keep_slots:
            m = _SLOT_INDEX_RE.match(tag)
            if m and m.group(1).upper() == "B":
                idx = int(m.group(2))
                if 0 <= idx < 7:
                    vec[68 + idx] = 1.0
        for tag in plan.sell_priority:
            m = _SLOT_INDEX_RE.match(tag)
            if m and m.group(1).upper() == "B":
                idx = int(m.group(2))
                if 0 <= idx < 7:
                    vec[75 + idx] = 1.0

        sig_text = f"{plan.mode}|{plan.target_tribe}|{'/'.join(plan.queue[:4])}"
        digest = hashlib.sha256(sig_text.encode("utf-8")).digest()
        for k in range(14):
            byte_val = digest[k]
            vec[114 + k] = (float(byte_val) / 127.5 - 1.0) * 0.5

    if hud is not None:
        p_idx = _PHASE_INDEX.get(hud.phase, 1)
        vec[82 + p_idx] = 1.0
        vec[88] = min(1.0, float(hud.gold_cur or 0) / 10.0)
        vec[89] = min(1.0, float(hud.gold_max or 0) / 10.0)
        vec[90] = min(1.0, float(hud.hp_cur or 0) / 40.0)
        vec[91] = min(1.0, float(hud.armor_cur or 0) / 20.0)
        vec[92] = min(1.0, float(hud.tavern_tier or 1) / 6.0)
        vec[93] = min(1.0, float(hud.upgrade_cost or 0) / 10.0)
        vec[94] = min(1.0, float(hud.shop_count) / 7.0)
        vec[95] = min(1.0, float(hud.board_count) / 7.0)
        vec[96] = min(1.0, float(hud.hand_count) / 10.0)
        vec[97] = 1.0 if hud.timer_rope_active else 0.0

    if som is not None:
        vec[98] = min(1.0, float(len(som.shop)) / 7.0)
        vec[99] = min(1.0, float(len(som.board)) / 7.0)
        vec[100] = min(1.0, float(len(som.hand)) / 10.0)
        vec[101] = min(1.0, float(len(som.discover)) / 4.0)
        vec[102] = min(1.0, float(len(som.hero_choices)) / 4.0)
        for slot in som.shop[:4]:
            vec[103 + slot.index] = float(slot.confidence)
        for slot in som.board[:4]:
            vec[107 + slot.index] = float(slot.confidence)
        if som.hand:
            vec[111] = sum(s.confidence for s in som.hand) / float(len(som.hand))
        if som.shop:
            vec[112] = sum(s.cx for s in som.shop) / float(len(som.shop))
        if som.board:
            vec[113] = sum(s.cx for s in som.board) / float(len(som.board))

    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 1e-6:
        vec = [round(x / norm, 6) for x in vec]
    return vec


def som_shop_signature(som: SomDetectionResult) -> str:
    parts = [f"{s.tag}:{round(s.cx, 2)}:{round(s.confidence, 1)}" for s in som.shop]
    return "|".join(parts)


def is_visual_action_feasible(
    action: VisualAction,
    som: SomDetectionResult,
    hud: VisualHudState,
) -> tuple[bool, str]:
    op = action.op.upper()
    if op == "BUY":
        if not som.shop or (action.args and int(action.args[0]) >= len(som.shop)):
            return False, "empty_shop_slot"
        if hud.gold_cur is not None and hud.gold_cur < 3:
            return False, f"coins={hud.gold_cur}<3"
    elif op == "BUY_TIMEWARPED":
        if not som.shop or (action.args and int(action.args[0]) >= len(som.shop)):
            return False, "empty_shop_slot"
    elif op == "REFRESH":
        if hud.gold_cur is not None and hud.gold_cur < 1:
            return False, "coins=0<1"
    elif op == "UPGRADE":
        if (
            hud.gold_cur is not None
            and hud.upgrade_cost is not None
            and hud.gold_cur < hud.upgrade_cost
        ):
            return False, f"coins={hud.gold_cur}<upg={hud.upgrade_cost}"
        if hud.gold_cur == 0:
            return False, "coins=0"
    elif op == "PLAY":
        if not som.hand or (action.args and int(action.args[0]) >= len(som.hand)):
            return False, "empty_hand_slot"
    elif op == "SELL":
        if not som.board or (action.args and int(action.args[0]) >= len(som.board)):
            return False, "empty_board_slot"
    elif op in ("REORDER", "SWAP"):
        if len(som.board) < 2:
            return False, "board_lt_2"
    elif op == "DISCOVER":
        if not som.discover or (
            action.args and int(action.args[0]) >= len(som.discover)
        ):
            return False, "empty_discover_slot"
    elif op == "PICK_HERO":
        if not som.hero_choices or (
            action.args and int(action.args[0]) >= len(som.hero_choices)
        ):
            return False, "empty_hero_slot"
    return True, ""


def build_feasible_candidates(
    som: SomDetectionResult,
    hud: VisualHudState,
    *,
    plan_queue: Sequence[VisualAction] = (),
    max_candidates: int = 16,
) -> list[VisualAction]:
    ordered: list[VisualAction] = []
    seen: set[str] = set()

    def _add(act: VisualAction) -> None:
        if len(ordered) >= max_candidates:
            return
        ok, _ = is_visual_action_feasible(act, som, hud)
        if not ok:
            return
        lbl = act.canonical_str()
        if lbl not in seen:
            seen.add(lbl)
            ordered.append(act)

    for act in plan_queue:
        _add(act)

    if hud.phase == "HERO_SELECT":
        for s in som.hero_choices[:4]:
            _add(VisualAction(op="PICK_HERO", args=(s.index,)))
        return ordered

    if hud.phase == "DISCOVER":
        for s in som.discover[:4]:
            _add(VisualAction(op="DISCOVER", args=(s.index,)))
        return ordered

    for s in som.hand[:6]:
        _add(VisualAction(op="PLAY", args=(s.index,)))
    for s in som.shop[:6]:
        _add(VisualAction(op="BUY", args=(s.index,)))
    _add(VisualAction(op="UPGRADE"))
    _add(VisualAction(op="REFRESH"))
    _add(VisualAction(op="HERO_POWER"))
    for s in som.board[:4]:
        _add(VisualAction(op="SELL", args=(s.index,)))
    _add(VisualAction(op="FREEZE"))
    _add(VisualAction(op="END_TURN"))
    return ordered


def should_invoke_system2(
    state: DualSystemState,
    hud: VisualHudState,
    som: SomDetectionResult,
    *,
    current_turn: int,
    last_escalate: bool = False,
    unexpected_shift: bool = False,
) -> tuple[bool, str]:
    if hud.phase == "HERO_SELECT":
        return True, "hero_select"
    if hud.phase == "DISCOVER":
        return True, "discover"
    if state.active_plan is None or state.plan_turn != int(current_turn):
        return True, "turn_start"
    if last_escalate:
        return True, "system1_escalation"
    shop_sig = som_shop_signature(som)
    if state.post_roll_pending and (
        shop_sig != state.last_shop_signature or len(som.shop) != state.last_shop_count
    ):
        return True, "post_roll_new_shop"
    if unexpected_shift:
        return True, "unexpected_state_shift"
    if (
        state.last_phase not in ("UNKNOWN", hud.phase)
        and hud.phase == "RECRUIT"
        and state.last_phase in ("DISCOVER", "COMBAT", "HERO_SELECT")
    ):
        return True, "phase_transition"
    feasible_queue = [
        a for a in state.plan_queue if is_visual_action_feasible(a, som, hud)[0]
    ]
    if not feasible_queue:
        has_gold = hud.gold_cur is not None and hud.gold_cur >= 3
        has_hand = len(som.hand) > 0
        if (has_gold or has_hand) and state.last_action_op != "END_TURN":
            return True, "queue_exhausted_with_gold"
        if (
            state.active_plan.roll_budget > state.rolls_used_in_turn
            and (hud.gold_cur is None or hud.gold_cur >= 1)
            and state.last_action_op != "END_TURN"
        ):
            return True, "roll_budget_available"
    return False, "system1_fast_exec"


def _plan_queue_match_score(
    action: VisualAction,
    *,
    plan_queue: Sequence[VisualAction],
    keep_slots: Sequence[str],
    sell_priority: Sequence[str],
) -> tuple[float, bool]:
    lbl = action.canonical_str()
    if plan_queue and plan_queue[0].canonical_str() == lbl:
        return 1.0, True
    for item in plan_queue[1:]:
        if item.canonical_str() == lbl:
            return 0.5, True
    if action.op.upper() == "SELL" and action.args:
        b_tag = f"B{int(action.args[0])}"
        if b_tag in keep_slots:
            return -0.75, False
        if b_tag in sell_priority:
            return 0.45, False
    return 0.0, False


def _candidate_scalar_value(entry: Mapping[str, Any]) -> float:
    nv = entry.get("next_value")
    if isinstance(nv, Mapping):
        p_norm = max(0.0, min(1.0, float(nv.get("expected_placement_norm", 0.5))))
    else:
        pred_p = float(entry.get("predicted_placement", 4.5))
        p_norm = max(0.0, min(1.0, (8.0 - pred_p) / 7.0))
    c_win = max(0.0, min(1.0, float(entry.get("combat_win_prob", 0.5))))
    hp_d = max(-1.0, min(1.0, float(entry.get("expected_hp_delta", 0.0))))
    return max(
        -1.0,
        min(
            1.0, 0.60 * (2.0 * p_norm - 1.0) + 0.25 * (2.0 * c_win - 1.0) + 0.15 * hp_d
        ),
    )


def select_system1_action(
    score_response: Mapping[str, Any],
    candidates: Sequence[VisualAction],
    *,
    plan_queue: Sequence[VisualAction] = (),
    keep_slots: Sequence[str] = (),
    sell_priority: Sequence[str] = (),
    w_v: float = 0.45,
    w_p: float = 0.30,
    w_q: float = 0.25,
    causal_floor: float = 0.35,
    entropy_threshold: float | None = None,
) -> System1Decision:
    ranked = list(score_response.get("ranked") or [])
    latency_ms = float(score_response.get("latency_ms", 0.0))
    if not ranked or not candidates:
        return System1Decision(
            action=VisualAction(op="END_TURN"),
            should_escalate=True,
            escalation_reason="no_candidates",
            total_score=0.0,
            causal_prob=0.0,
            fast_policy_prob=0.0,
            fast_policy_entropy=0.0,
            matched_queue=False,
            latency_ms=latency_ms,
        )

    best_score = float("-inf")
    best_decision: System1Decision | None = None
    max_causal = 0.0
    policy_entropy = float(score_response.get("fast_policy_entropy", 0.0))

    for entry in ranked:
        idx = int(entry.get("candidate_index", -1))
        if not (0 <= idx < len(candidates)):
            continue
        act = candidates[idx]
        c_prob = float(entry.get("causal_prob", entry.get("state_changed_prob", 0.5)))
        c_prob = max(0.0, min(1.0, c_prob))
        max_causal = max(max_causal, c_prob)
        p_prob = max(
            1e-4, min(1.0, float(entry.get("fast_policy_prob", 1.0 / len(candidates))))
        )
        ent = float(entry.get("fast_policy_entropy", policy_entropy))
        policy_entropy = ent
        v_psi = _candidate_scalar_value(entry)
        v_pos = 0.5 * (v_psi + 1.0)
        log_floor = math.log(1e-4)
        p_pos = max(0.0, min(1.0, (math.log(p_prob) - log_floor) / (-log_floor)))
        q_match, matched_queue = _plan_queue_match_score(
            act,
            plan_queue=plan_queue,
            keep_slots=keep_slots,
            sell_priority=sell_priority,
        )
        utility = max(0.0, w_v * v_pos + w_p * p_pos + w_q * max(0.0, q_match))
        if q_match < 0.0:
            utility = max(0.0, utility + w_q * q_match)
        combined = c_prob * utility
        if combined > best_score:
            best_score = combined
            best_decision = System1Decision(
                action=act,
                should_escalate=False,
                escalation_reason=None,
                total_score=round(combined, 6),
                causal_prob=round(c_prob, 6),
                fast_policy_prob=round(p_prob, 6),
                fast_policy_entropy=round(ent, 6),
                matched_queue=matched_queue,
                predicted_placement=float(entry.get("predicted_placement", 4.5)),
                combat_win_prob=float(entry.get("combat_win_prob", 0.5)),
                expected_hp_delta=float(entry.get("expected_hp_delta", 0.0)),
                latency_ms=latency_ms,
            )

    if best_decision is None:
        return System1Decision(
            action=candidates[0],
            should_escalate=True,
            escalation_reason="no_valid_ranked_candidate",
            total_score=0.0,
            causal_prob=0.0,
            fast_policy_prob=0.0,
            fast_policy_entropy=policy_entropy,
            matched_queue=False,
            latency_ms=latency_ms,
        )

    escalate = bool(score_response.get("should_escalate_system2", False))
    esc_reason = score_response.get("escalation_reason")
    if max_causal < causal_floor:
        escalate = True
        esc_reason = "low_causal_prob"
    elif (
        entropy_threshold is not None
        and len(candidates) > 1
        and policy_entropy > entropy_threshold
    ):
        escalate = True
        esc_reason = "high_policy_entropy"

    if best_decision.matched_queue and best_decision.causal_prob >= causal_floor:
        if esc_reason == "high_policy_entropy":
            escalate = False
            esc_reason = None

    return System1Decision(
        action=best_decision.action,
        should_escalate=escalate,
        escalation_reason=str(esc_reason) if esc_reason else None,
        total_score=best_decision.total_score,
        causal_prob=best_decision.causal_prob,
        fast_policy_prob=best_decision.fast_policy_prob,
        fast_policy_entropy=best_decision.fast_policy_entropy,
        matched_queue=best_decision.matched_queue,
        predicted_placement=best_decision.predicted_placement,
        combat_win_prob=best_decision.combat_win_prob,
        expected_hp_delta=best_decision.expected_hp_delta,
        latency_ms=best_decision.latency_ms,
    )


def build_dual_system_prompt(
    frame_ref: str,
    *,
    som: SomDetectionResult,
    hud: VisualHudState,
    action_history: Sequence[str] = (),
    frame_changed: bool | None = None,
    history_window: int = 6,
    trigger_reason: str = "turn_start",
    system_prompt: str = HIERARCHICAL_PLAN_SYSTEM_PROMPT,
    image_format: str = "openai",
) -> list[dict[str, Any]]:
    limit = max(0, int(history_window))
    recent = [str(a).strip() for a in action_history if str(a).strip()]
    recent = recent[-limit:] if limit > 0 else []
    lines = [
        f"Phase: {hud.phase} | Trigger: {trigger_reason}",
        f"Visible slots: {som.summary_text()}",
        "Recent actions: " + (" -> ".join(recent) if recent else "none"),
    ]
    if frame_changed is not None:
        lines.append(f"Previous frame changed: {'yes' if frame_changed else 'no'}")
    lines.append(
        "Inspect the SoM screenshot and output <think>...</think> followed by "
        "<plan>{...}</plan>."
    )
    user_text = "\n".join(lines)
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
