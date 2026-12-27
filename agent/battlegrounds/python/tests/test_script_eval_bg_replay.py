from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
from openai import AsyncOpenAI

from scripts import eval_bg_replay
from skydive.state_prompt import LegalAction


def test_eval_bg_replay_redlines_and_gate() -> None:
    legal = [
        LegalAction(0, "BUY", "BUY [1] Sellemental (2/2, 3g)"),
        LegalAction(1, "SELL", "SELL [1] Alleycat (1/1, +1g)"),
        LegalAction(2, "END_TURN", "END_TURN"),
    ]
    board_state = {
        "turn": 3,
        "gold": 5,
        "board": [{"card_id": "CFM_315", "name": "Alleycat", "atk": 1, "health": 1}],
        "hand": [
            {
                "card_id": "BGS_115",
                "name": "Sellemental",
                "card_type": "MINION",
                "cost": 0,
            }
        ],
    }
    sell_flags = eval_bg_replay.check_sanity_redlines(legal[1], legal, board_state)
    assert sell_flags["premature_sell"] is True
    end_flags = eval_bg_replay.check_sanity_redlines(legal[2], legal, board_state)
    assert end_flags["high_gold_end_turn"] is True
    assert end_flags["unplayed_minion_end_turn"] is True
    buy_flags = eval_bg_replay.check_sanity_redlines(legal[0], legal, board_state)
    assert not any(buy_flags.values())

    rows = [
        {
            "id": "m1:t3:s0",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "user prompt"},
            ],
            "legal_actions": [a.to_dict() for a in legal],
            "teacher_action_id": 0,
            "teacher_action_type": "BUY",
            "board_state": board_state,
        }
    ]
    ui_rows = [
        {
            "expected_screen": "BG_LOBBY",
            "messages": [
                {"role": "system", "content": "ui"},
                {"role": "user", "content": "lobby"},
            ],
        }
    ]

    recorded_headers: list[dict[str, str]] = []

    def eval_handler(request: httpx.Request) -> httpx.Response:
        recorded_headers.append(
            {
                k.lower(): v
                for k, v in request.headers.items()
                if k.lower().startswith("x-archon-")
            }
        )
        body = json.loads(request.content.decode("utf-8"))
        sys_txt = body["messages"][0]["content"]
        if sys_txt == "ui":
            content = (
                "<think>In BG lobby.</think>\n"
                "<screen>BG_LOBBY</screen>\n"
                "<ui_action>CLICK 0.50 0.80</ui_action>"
            )
        else:
            content = "<think>Buy unit.</think>\n<action>0</action>"
        return httpx.Response(
            200,
            json={
                "id": "eval-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "qwen3-vl-8b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async def _run_eval() -> dict[str, Any]:
        http = httpx.AsyncClient(transport=httpx.MockTransport(eval_handler))
        client = AsyncOpenAI(
            base_url="http://127.0.0.1:8000/v1", api_key="archon", http_client=http
        )
        try:
            return await eval_bg_replay.evaluate_replay(
                rows,
                client=client,
                model="qwen3-vl-8b",
                ui_rows=ui_rows,
                send_archon_headers=True,
            )
        finally:
            await client.close()
            await http.aclose()

    report = asyncio.run(_run_eval())
    assert report["passed"] is True
    assert report["format_compliance_rate"] == 1.0
    assert report["think_rate"] == 1.0
    assert report["teacher_agreement_rate"] == 1.0
    assert report["ui_accuracy"] == 1.0
    assert {"x-archon-record": "0"} in recorded_headers
    assert {"x-archon-adapter": "base", "x-archon-record": "0"} in recorded_headers


def test_eval_bg_replay_vision_only_mode(tmp_path) -> None:
    from skydive import (
        build_vision_only_prompt,
        find_power_log_leakage,
        make_synthetic_jpeg_frame,
    )

    img_path = tmp_path / "frame.jpg"
    img_path.write_bytes(make_synthetic_jpeg_frame(width=160, height=90, step=1))

    legal = [
        LegalAction(
            0,
            "BUY",
            "BUY [1] Sellemental (2/2, 3g)",
            {"shop_index": 0, "shop_count": 3},
        ),
        LegalAction(
            1,
            "SELL",
            "SELL [1] Alleycat (1/1, +1g)",
            {"board_index": 0, "board_count": 1},
        ),
        LegalAction(2, "END_TURN", "END_TURN"),
    ]
    board_state = {
        "turn": 3,
        "phase": "recruiting",
        "gold": 5,
        "board": [{"card_id": "CFM_315", "name": "Alleycat", "atk": 1, "health": 1}],
        "hand": [],
    }
    vis_prompt = build_vision_only_prompt(
        str(img_path),
        action_history=("UPGRADE",),
        frame_changed=True,
        image_format="dataset",
    )
    rows = [
        {
            "id": "v1:t3:s0",
            "images": [str(img_path)],
            "messages": vis_prompt,
            "legal_actions": [a.to_dict() for a in legal],
            "teacher_action_id": 0,
            "teacher_action_type": "BUY",
            "teacher_visual_action": "BUY(0)",
            "board_state": board_state,
        },
        {
            "id": "v1:t3:s1",
            "images": [str(img_path)],
            "messages": [
                {"role": "system", "content": "Legacy system"},
                {
                    "role": "user",
                    "content": "T3 [recruiting] | Gold=5/5 | Shop: 1:Unit",
                },
            ],
            "legal_actions": [a.to_dict() for a in legal],
            "teacher_action_id": 0,
            "teacher_action_type": "BUY",
            "board_state": board_state,
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert find_power_log_leakage(body["messages"]) == []
        assert request.headers.get("x-archon-adapter") == "base"
        assert request.headers.get("x-archon-record") == "0"
        return httpx.Response(
            200,
            json={
                "id": "vis-eval-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "qwen3-vl-8b",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>Buy leftmost minion.</think>\n"
                                "<action>BUY(0)</action>"
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async def _run() -> dict[str, Any]:
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        client = AsyncOpenAI(
            base_url="http://127.0.0.1:8000/v1", api_key="archon", http_client=http
        )
        try:
            return await eval_bg_replay.evaluate_replay(
                rows,
                client=client,
                model="qwen3-vl-8b",
                policy_mode="vision-only",
                use_base_adapter=True,
            )
        finally:
            await client.close()
            await http.aclose()

    report = asyncio.run(_run())
    assert report["policy_mode"] == "vision-only"
    assert report["passed"] is True
    assert report["zero_leakage_violations"] == 0
    assert report["format_compliance_rate"] == 1.0
    assert report["think_rate"] == 1.0
    assert report["teacher_agreement_rate"] == 1.0
    assert report["teacher_type_agreement_rate"] == 1.0
    assert report["legal_match_rate"] == 1.0

