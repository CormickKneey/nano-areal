from __future__ import annotations

import asyncio
import io
import json
import math

import httpx
import numpy as np
import pytest
from PIL import Image

from skydive.agent import BattlegroundsAgent
from skydive.archon import ArchonClient
from skydive.dual_system import (
    GOAL_EMBED_DIM,
    HIERARCHICAL_PLAN_SYSTEM_PROMPT,
    DualSystemState,
    DualSystemTelemetry,
    TurnPlan,
    build_dual_system_prompt,
    build_feasible_candidates,
    encode_turn_plan_goal,
    parse_turn_plan,
    select_system1_action,
    should_invoke_system2,
)
from skydive.executor import (
    CapturedFrame,
    DryRunExecutor,
    ExecutionResult,
    ExecutorCommand,
)
from skydive.plugin import VisualAction
from skydive.vision_policy import find_power_log_leakage
from skydive.visual_frontend import SomDetectionResult, SomSlot, VisualHudState


def _sample_som(
    *, shop_n: int = 3, board_n: int = 2, hand_n: int = 1, discover_n: int = 0
) -> SomDetectionResult:
    shop = tuple(
        SomSlot(
            f"S{i}",
            "shop",
            i,
            0.3 + 0.1 * i,
            0.36,
            0.27 + 0.1 * i,
            0.28,
            0.33 + 0.1 * i,
            0.44,
            0.9,
        )
        for i in range(shop_n)
    )
    board = tuple(
        SomSlot(
            f"B{i}",
            "board",
            i,
            0.35 + 0.1 * i,
            0.56,
            0.32 + 0.1 * i,
            0.48,
            0.38 + 0.1 * i,
            0.64,
            0.85,
        )
        for i in range(board_n)
    )
    hand = tuple(
        SomSlot(
            f"H{i}",
            "hand",
            i,
            0.45 + 0.05 * i,
            0.92,
            0.43 + 0.05 * i,
            0.85,
            0.47 + 0.05 * i,
            0.99,
            0.8,
        )
        for i in range(hand_n)
    )
    discover = tuple(
        SomSlot(
            f"D{i}",
            "discover",
            i,
            0.3 + 0.2 * i,
            0.48,
            0.25 + 0.2 * i,
            0.35,
            0.35 + 0.2 * i,
            0.60,
            0.9,
        )
        for i in range(discover_n)
    )
    return SomDetectionResult(
        width=960,
        height=540,
        slots=shop + board + hand + discover,
        shop=shop,
        board=board,
        hand=hand,
        discover=discover,
        hero_choices=(),
        buttons={},
        latency_ms=1.0,
    )


def test_parse_turn_plan_structured_and_action_fallback():
    raw_plan = (
        "<think>Upgrade then buy strong shop minion and play hand card.</think>\n"
        '<plan>{"mode":"LEVEL_GREED","target_tribe":"MECH",'
        '"queue":["UPGRADE","BUY(S1)","PLAY(H0)"],"roll_budget":2,'
        '"keep_slots":["B0"],"sell_priority":["B2"]}</plan>'
    )
    parsed = parse_turn_plan(raw_plan)
    assert parsed.valid is True
    assert parsed.from_plan_tag is True
    assert parsed.plan is not None
    assert parsed.plan.mode == "LEVEL_GREED"
    assert parsed.plan.target_tribe == "MECH"
    assert parsed.plan.queue == ("UPGRADE", "BUY(1)", "PLAY(0)")
    assert parsed.plan.roll_budget == 2
    assert parsed.plan.keep_slots == ("B0",)
    assert parsed.plan.sell_priority == ("B2",)
    assert parsed.first_action is not None
    assert parsed.first_action.canonical_str() == "UPGRADE"
    assert len(parsed.queue_actions) == 3

    legacy_raw = (
        "<think>Buy leftmost minion on turn 1.</think>\n<action>BUY(0)</action>"
    )
    fallback = parse_turn_plan(legacy_raw)
    assert fallback.valid is True
    assert fallback.from_plan_tag is False
    assert fallback.plan is not None
    assert fallback.plan.source == "action_fallback"
    assert fallback.plan.queue == ("BUY(0)",)
    assert fallback.first_action is not None
    assert fallback.first_action.canonical_str() == "BUY(0)"

    invalid = parse_turn_plan("<think>Broken</think><plan>{not json}</plan>")
    assert invalid.valid is False
    assert invalid.plan is None

    alias_raw = (
        "<think>Upgrade, roll, freeze, hp, end.</think>\n"
        '<plan>{"mode":"TEMPO_STABILIZE","queue":["UPG","ROLL","FRZ","HP","END"]}</plan>'
    )
    aliased = parse_turn_plan(alias_raw)
    assert aliased.valid is True and aliased.plan is not None
    assert aliased.plan.queue == (
        "UPGRADE",
        "REFRESH",
        "FREEZE",
        "HERO_POWER",
        "END_TURN",
    )


def test_hierarchical_prompt_has_zero_power_log_leakage():
    som = _sample_som()
    hud = VisualHudState(
        phase="RECRUIT", gold_cur=6, gold_max=6, hp_cur=30, tavern_tier=2
    )
    msgs = build_dual_system_prompt(
        "data:image/jpeg;base64,AAAA",
        som=som,
        hud=hud,
        action_history=["UPGRADE", "BUY(0)"],
        trigger_reason="turn_start",
        system_prompt=HIERARCHICAL_PLAN_SYSTEM_PROMPT,
    )
    assert find_power_log_leakage(msgs) == []


def test_encode_turn_plan_goal_is_deterministic_normalized_128d():
    som = _sample_som()
    hud = VisualHudState(
        phase="RECRUIT", gold_cur=7, gold_max=7, hp_cur=32, tavern_tier=3
    )
    p1 = TurnPlan(
        mode="LEVEL_GREED",
        target_tribe="MECH",
        queue=("UPGRADE", "BUY(1)"),
        roll_budget=1,
        keep_slots=("B0",),
        sell_priority=("B1",),
    )
    p2 = TurnPlan(
        mode="ROLL_FOR_ENGINE",
        target_tribe="BEAST",
        queue=("REFRESH", "BUY(0)", "PLAY(0)"),
        roll_budget=3,
        keep_slots=("B1",),
    )
    g1a = encode_turn_plan_goal(p1, hud, som)
    g1b = encode_turn_plan_goal(p1, hud, som)
    g2 = encode_turn_plan_goal(p2, hud, som)
    assert len(g1a) == GOAL_EMBED_DIM
    assert g1a == g1b
    assert g1a != g2
    norm1 = math.sqrt(sum(x * x for x in g1a))
    assert norm1 == pytest.approx(1.0, abs=1e-4)
    assert all(math.isfinite(x) for x in g1a)


def test_event_triggered_system2_scheduler_clauses():
    som = _sample_som(shop_n=3, board_n=2, hand_n=1)
    hud = VisualHudState(phase="RECRUIT", gold_cur=6, gold_max=6, tavern_tier=2)
    state = DualSystemState()

    inv, reason = should_invoke_system2(state, hud, som, current_turn=2)
    assert inv is True and reason == "turn_start"

    state.active_plan = TurnPlan(
        mode="TEMPO_STABILIZE", queue=("BUY(0)", "PLAY(0)"), roll_budget=1
    )
    state.plan_turn = 2
    state.plan_queue = [
        VisualAction(op="BUY", args=(0,)),
        VisualAction(op="PLAY", args=(0,)),
    ]
    state.last_phase = "RECRUIT"
    inv, reason = should_invoke_system2(state, hud, som, current_turn=2)
    assert inv is False and reason == "system1_fast_exec"

    inv, reason = should_invoke_system2(
        state, hud, som, current_turn=2, last_escalate=True
    )
    assert inv is True and reason == "system1_escalation"

    inv, reason = should_invoke_system2(
        state,
        VisualHudState(phase="DISCOVER"),
        _sample_som(discover_n=3),
        current_turn=2,
    )
    assert inv is True and reason == "discover"

    inv, reason = should_invoke_system2(
        state, VisualHudState(phase="HERO_SELECT"), som, current_turn=1
    )
    assert inv is True and reason == "hero_select"

    state.post_roll_pending = True
    state.last_shop_signature = "different"
    inv, reason = should_invoke_system2(state, hud, som, current_turn=2)
    assert inv is True and reason == "post_roll_new_shop"

    state.post_roll_pending = False
    state.plan_queue = []
    inv, reason = should_invoke_system2(state, hud, som, current_turn=2)
    assert inv is True and reason == "queue_exhausted_with_gold"

    inv, reason = should_invoke_system2(state, hud, som, current_turn=3)
    assert inv is True and reason == "turn_start"


def test_select_system1_action_combines_scores_and_escalation():
    cands = [
        VisualAction(op="BUY", args=(0,)),
        VisualAction(op="PLAY", args=(0,)),
        VisualAction(op="SELL", args=(0,)),
    ]
    score_resp = {
        "ranked": [
            {
                "candidate_index": 0,
                "causal_prob": 0.92,
                "predicted_placement": 2.4,
                "combat_win_prob": 0.78,
                "expected_hp_delta": 0.15,
                "fast_policy_prob": 0.65,
                "fast_policy_entropy": 0.72,
            },
            {
                "candidate_index": 1,
                "causal_prob": 0.85,
                "predicted_placement": 3.5,
                "combat_win_prob": 0.60,
                "expected_hp_delta": 0.05,
                "fast_policy_prob": 0.25,
                "fast_policy_entropy": 0.72,
            },
            {
                "candidate_index": 2,
                "causal_prob": 0.80,
                "predicted_placement": 4.2,
                "combat_win_prob": 0.50,
                "expected_hp_delta": -0.05,
                "fast_policy_prob": 0.10,
                "fast_policy_entropy": 0.72,
            },
        ],
        "fast_policy_entropy": 0.72,
        "max_causal_prob": 0.92,
        "should_escalate_system2": False,
        "latency_ms": 4.2,
    }
    dec = select_system1_action(
        score_resp,
        cands,
        plan_queue=[VisualAction(op="BUY", args=(0,))],
        keep_slots=("B0",),
    )
    assert dec.action.canonical_str() == "BUY(0)"
    assert dec.matched_queue is True
    assert dec.should_escalate is False

    low_causal = {
        "ranked": [
            {
                "candidate_index": 0,
                "causal_prob": 0.12,
                "predicted_placement": 4.5,
                "combat_win_prob": 0.5,
                "expected_hp_delta": 0.0,
                "fast_policy_prob": 0.9,
                "fast_policy_entropy": 0.3,
            }
        ],
        "fast_policy_entropy": 0.3,
        "max_causal_prob": 0.12,
        "should_escalate_system2": True,
        "escalation_reason": "low_causal_prob",
        "latency_ms": 3.1,
    }
    esc = select_system1_action(low_causal, cands[:1], causal_floor=0.35)
    assert esc.should_escalate is True
    assert esc.escalation_reason == "low_causal_prob"


def test_dual_system_telemetry_summary():
    telem = DualSystemTelemetry()
    telem.record_sys2(1, 380.0)
    for lat in (18.0, 22.0, 35.0, 48.0):
        telem.record_sys1(1, lat)
    telem.record_sys2(2, 410.0)
    telem.record_value(0.4)
    telem.record_value(0.6)
    telem.record_td_errors([0.1, -0.3])
    s = telem.summary()
    assert s["sys1_actions"] == 4.0
    assert s["sys2_calls"] == 2.0
    assert s["sys1_ratio"] == pytest.approx(4.0 / 6.0, abs=1e-4)
    assert s["max_turn_apm"] == 5.0
    assert s["sys1_latency_ms_p50"] == pytest.approx(28.5, abs=1e-3)
    assert s["sys1_latency_ms_p95"] >= 45.0
    assert s["jepa_v_mean"] == pytest.approx(0.5, abs=1e-5)
    assert s["jepa_td_err"] == pytest.approx(0.2, abs=1e-5)


def test_build_feasible_candidates_respects_gold_and_slots():
    som = _sample_som(shop_n=3, board_n=2, hand_n=2)
    hud_broke = VisualHudState(
        phase="RECRUIT", gold_cur=0, gold_max=5, tavern_tier=2, upgrade_cost=5
    )
    cands_broke = build_feasible_candidates(som, hud_broke)
    ops_broke = {a.op for a in cands_broke}
    assert "BUY" not in ops_broke
    assert "UPGRADE" not in ops_broke
    assert "REFRESH" not in ops_broke
    assert "PLAY" in ops_broke
    assert "END_TURN" in ops_broke


def _make_recruit_frame(variant: int = 0) -> bytes:
    arr = np.full((540, 960, 3), (196, 140, 94), dtype=np.uint8)
    arr[0:60, :, :] = (40, 45, 55)
    arr[485:520, 610:680, :] = (230, 200, 80)
    for k in range(3):
        x0 = 260 + k * 140
        arr[150:240, x0 : x0 + 90, :] = (70 + variant * 15, 160, 220)
    for k in range(2):
        x0 = 320 + k * 140
        arr[260:350, x0 : x0 + 90, :] = (90, 200, 110 + variant * 20)
    arr[460:535, 380:460, :] = (230, 180, 60)
    arr[460:535, 480:560, :] = (210, 150, 90)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_gameover_frame() -> bytes:
    arr = np.full((540, 960, 3), (20, 24, 38), dtype=np.uint8)
    arr[390:470, 680:785, :] = (30, 120, 250)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class _SequenceExecutor(DryRunExecutor):
    mode = "dry-run"

    def __init__(self, frames: list[bytes]) -> None:
        super().__init__()
        self.frames = frames
        self.idx = 0
        self.executed: list[str] = []

    async def capture_frame(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
        quality: int = 80,
    ) -> CapturedFrame | None:
        i = min(self.idx, len(self.frames) - 1)
        self.idx += 1
        return CapturedFrame(
            jpeg_bytes=self.frames[i], width=960, height=540, timestamp=float(i)
        )

    async def execute_commands(
        self,
        commands: list[ExecutorCommand],
        *,
        label: str = "",
        pickup_drop: bool = True,
    ) -> ExecutionResult:
        self.executed.append(label)
        return await super().execute_commands(
            commands, label=label, pickup_drop=pickup_drop
        )


def test_agent_dual_vision_runs_system1_fast_exec_and_jepa_value_gae():
    frames = [
        _make_recruit_frame(0),
        _make_recruit_frame(1),
        _make_recruit_frame(1),
        _make_recruit_frame(2),
        _make_recruit_frame(2),
        _make_recruit_frame(3),
        _make_gameover_frame(),
        _make_gameover_frame(),
        _make_gameover_frame(),
    ]
    executor = _SequenceExecutor(frames)
    jepa_calls: dict[str, int] = {
        "encode": 0,
        "encode_cached_vision": 0,
        "score": 0,
        "value": 0,
        "chat": 0,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        if path == "/v1/chat/completions":
            jepa_calls["chat"] += 1
            return httpx.Response(
                200,
                json={
                    "id": f"chat-{jepa_calls['chat']}",
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "<think>Play hand cards then end turn.</think>\n"
                                    '<plan>{"mode":"TEMPO_STABILIZE","target_tribe":"NONE",'
                                    '"queue":["PLAY(H0)","END_TURN"],"roll_budget":0}</plan>'
                                )
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        if path == "/v1/jepa/encode":
            jepa_calls["encode"] += 1
            if "vision_features" in body and "image_base64" not in body:
                jepa_calls["encode_cached_vision"] += 1
            return httpx.Response(
                200,
                json={
                    "latent": [0.1] * 24,
                    "vision_features": [0.2] * 32,
                    "latency_ms": 2.5,
                },
            )
        if path == "/v1/jepa/value":
            jepa_calls["value"] += 1
            return httpx.Response(
                200,
                json={
                    "expected_placement": 2.5,
                    "expected_placement_norm": 0.78,
                    "combat_win_prob": 0.7,
                    "combat_win_logit": 0.85,
                    "expected_hp_delta": 0.1,
                    "scalar_value": 0.45,
                    "latency_ms": 1.2,
                },
            )
        if path == "/v1/jepa/score":
            jepa_calls["score"] += 1
            cands = body.get("candidates") or []
            ranked = [
                {
                    "candidate_index": i,
                    "label": c.get("label", ""),
                    "op": c.get("op", "WAIT"),
                    "total_score": 1.0 - 0.05 * i,
                    "state_changed_logit": 2.0,
                    "state_changed_prob": 0.88,
                    "causal_prob": 0.88,
                    "predicted_placement": 2.8,
                    "combat_win_prob": 0.72,
                    "expected_hp_delta": 0.1,
                    "fast_policy_logit": 1.5 - 0.4 * i,
                    "fast_policy_prob": 0.6 if i == 0 else 0.4 / max(1, len(cands) - 1),
                    "fast_policy_entropy": 0.45,
                }
                for i, c in enumerate(cands)
            ]
            return httpx.Response(
                200,
                json={
                    "ranked": ranked,
                    "fast_policy_entropy": 0.45,
                    "max_causal_prob": 0.88,
                    "should_escalate_system2": False,
                    "latency_ms": 3.0,
                },
            )
        return httpx.Response(404, json={"error": path})

    async def _run() -> tuple[dict[str, float], BattlegroundsAgent]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            archon = ArchonClient("http://test.local", http_client=http)
            agent = BattlegroundsAgent(
                executor=executor,
                policy_mode="dual-vision",
                jepa_client=archon,
                jepa_fast_exec=True,
                jepa_online_train=False,
                jepa_gae_weight=0.5,
                gae_lambda=0.95,
                action_settle_s=0.0,
                visual_ui_grounding=False,
                max_total_steps=6,
            )
            rewards = await agent.run(
                {"mode": "vm", "match_id": "dual-sys-test"},
                base_url=archon.openai_base_url,
                api_key="test",
                http_client=http,
            )
            return rewards, agent

    rewards, agent = asyncio.run(_run())
    assert jepa_calls["chat"] == 1
    assert jepa_calls["value"] >= 1
    assert jepa_calls["score"] >= 2
    assert jepa_calls["encode_cached_vision"] >= 1
    assert agent.last_dual_telemetry["sys1_actions"] >= 1.0
    assert agent.last_dual_telemetry["sys1_ratio"] > 0.0
    assert agent.last_match_summary is not None
    assert rewards
    for rid in agent.last_match_summary.response_ids:
        info = agent.last_match_summary.step_info[rid]
        assert "sys1_ratio" in info
        assert "sys1_latency_ms" in info
        assert "max_turn_apm" in info
        assert "jepa_v_mean" in info
        assert "jepa_td_err" in info


def test_select_system1_action_prefers_high_causal_queued_over_low_causal_noop():
    cands = [
        VisualAction(op="BUY", args=(0,)),
        VisualAction(op="END_TURN"),
    ]
    score_resp = {
        "ranked": [
            {
                "candidate_index": 0,
                "causal_prob": 0.90,
                "fast_policy_prob": 0.05,
                "fast_policy_entropy": 2.0,
                "predicted_placement": 4.5,
                "combat_win_prob": 0.5,
                "expected_hp_delta": 0.0,
            },
            {
                "candidate_index": 1,
                "causal_prob": 0.25,
                "fast_policy_prob": 0.20,
                "fast_policy_entropy": 2.0,
                "predicted_placement": 4.5,
                "combat_win_prob": 0.5,
                "expected_hp_delta": 0.0,
            },
        ],
        "fast_policy_entropy": 2.0,
        "max_causal_prob": 0.90,
        "should_escalate_system2": True,
        "escalation_reason": "high_policy_entropy",
        "latency_ms": 4.2,
    }
    dec = select_system1_action(
        score_resp,
        cands,
        plan_queue=[VisualAction(op="BUY", args=(0,))],
        causal_floor=0.35,
    )
    assert dec.action == VisualAction(op="BUY", args=(0,))
    assert dec.matched_queue is True
    assert dec.should_escalate is False
