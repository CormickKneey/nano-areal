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
