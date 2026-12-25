from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI
from PIL import Image

from scripts import harvest_bg_opd
from skydive.cards import CardDatabase
from skydive.dataset import read_jsonl_records


def _make_board(
    *,
    game_id: str,
    turn: int,
    gold: int = 5,
    tavern_tier: int = 1,
    upgrade_cost: int = 5,
    hand: list[dict[str, Any]] | None = None,
    board: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "game_id": game_id,
        "turn": turn,
        "phase": "recruiting",
        "hero": {
            "entity_id": 1,
            "card_id": "TB_BaconShop_HERO_22",
            "name": "The Lich King",
            "health": 25,
            "max_health": 30,
            "armor": 3,
            "hero_power_card_id": "TB_BaconShop_HP_022",
            "hero_power_name": "Reborn Rites",
            "hero_power_cost": 0,
        },
        "gold": gold,
        "max_gold": max(gold, 5),
        "tavern_tier": tavern_tier,
        "upgrade_cost": upgrade_cost,
        "shop": [
            {
                "entity_id": 10,
                "card_id": "BGS_115",
                "name": "Sellemental",
                "atk": 2,
                "health": 2,
                "cost": 3,
            }
        ],
        "board": board or [],
        "hand": hand or [],
    }


def test_harvest_opd_filters_excludes_val_keeps_disagreements_and_resumes(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "live_ds"
    img_rel = "images/m_bad/t02_s0001.jpg"
    img_path = ds_dir / img_rel
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 36), (110, 130, 180)).save(img_path, format="JPEG")

    base_img = tmp_path / "base_sft" / "base.jpg"
    base_img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 36), (90, 90, 90)).save(base_img, format="JPEG")

    val_jsonl = tmp_path / "val_replay.jsonl"
    val_jsonl.write_text(
        json.dumps({"id": "val-1", "match_id": "match-val-leak", "turn": 3}) + "\n",
        encoding="utf-8",
    )

    base_sft_jsonl = tmp_path / "base_sft" / "chunk_5.jsonl"
    base_sft_rows = [
        {
            "id": "base-ok",
            "match_id": "match-base-1",
            "images": [str(base_img)],
            "messages": [
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(base_img)},
                        {"type": "text", "text": "state"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": "<think>Base play.</think>\n<action>0</action>",
                },
            ],
        },
        {
            "id": "base-leak",
            "match_id": "match-val-leak",
            "images": [str(base_img)],
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "state"},
                {"role": "assistant", "content": "<action>0</action>"},
            ],
        },
    ]
    base_sft_jsonl.write_text(
        "".join(json.dumps(r) + "\n" for r in base_sft_rows), encoding="utf-8"
    )

    turns_jsonl = ds_dir / "sft_turns.jsonl"
    turns = [
        {
            "id": "t-val-leak",
            "match_id": "match-val-leak",
            "turn": 3,
            "step_in_match": 0,
            "placement": 8,
            "valid_action": False,
            "action": {"id": 4, "type": "END_TURN", "params": {}},
            "images": [img_rel],
            "board_state": _make_board(game_id="match-val-leak", turn=3, gold=5),
        },
        {
            "id": "t-clean-top4",
            "match_id": "match-top1",
            "turn": 2,
            "step_in_match": 0,
            "placement": 1,
            "valid_action": True,
            "action": {"id": 0, "type": "BUY", "params": {"entity_id": 10}},
            "images": [img_rel],
            "board_state": _make_board(game_id="match-top1", turn=2, gold=3),
        },
        {
            "id": "t-disagree-blunder",
            "match_id": "match-bot7",
            "turn": 2,
            "step_in_match": 1,
            "placement": 7,
            "valid_action": True,
            "action": {"id": 4, "type": "END_TURN", "params": {}},
            "images": [img_rel],
            "board_state": _make_board(
                game_id="match-bot7",
                turn=2,
                gold=5,
                hand=[
                    {
                        "entity_id": 20,
                        "card_id": "BGS_115",
                        "name": "Sellemental",
                        "card_type": "MINION",
                        "cost": 0,
                        "atk": 2,
                        "health": 2,
                    }
                ],
            ),
        },
        {
            "id": "t-agree-bot6",
            "match_id": "match-bot6",
            "turn": 2,
            "step_in_match": 0,
            "placement": 6,
            "valid_action": True,
            "action": {"id": 0, "type": "BUY", "params": {"entity_id": 10}},
            "images": [img_rel],
            "board_state": _make_board(game_id="match-bot6", turn=2, gold=5),
        },
        {
            "id": "t-top4-invalid",
            "match_id": "match-top3",
            "turn": 4,
            "step_in_match": 2,
            "placement": 3,
            "valid_action": False,
            "action": {"id": 99, "type": "END_TURN", "params": {}},
            "images": [img_rel],
            "board_state": _make_board(game_id="match-top3", turn=4, gold=5),
        },
    ]
    turns_jsonl.write_text(
        "".join(json.dumps(r) + "\n" for r in turns), encoding="utf-8"
    )

    calls = 0

    def teacher_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "id": f"teacher-{calls}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "spark-deepseek-v4.1-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Buy Sellemental instead of wasting gold.\n"
                                "<action>0</action>"
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    out_dir = tmp_path / "opd_out"
    out_replay = out_dir / "opd_sft_replay.jsonl"
    opd_jsonl = out_dir / "opd_corrections.jsonl"
    state_file = out_dir / "opd_state.json"
    card_db = CardDatabase()

    async def _run_twice() -> tuple[dict[str, Any], dict[str, Any]]:
        http = httpx.AsyncClient(transport=httpx.MockTransport(teacher_handler))
        client = AsyncOpenAI(
            base_url="https://teacher.test/v1", api_key="dummy", http_client=http
        )
        try:
            s1 = await harvest_bg_opd.harvest_opd(
                turns_jsonl=turns_jsonl,
                dataset_dir=ds_dir,
                out_replay_jsonl=out_replay,
                opd_jsonl=opd_jsonl,
                state_file=state_file,
                client=client,
                model="spark-deepseek-v4.1-flash",
                card_db=card_db,
                exclude_jsonls=[val_jsonl],
                base_sft_jsonl=base_sft_jsonl,
                opd_repeat=2,
                workers=2,
            )
            s2 = await harvest_bg_opd.harvest_opd(
                turns_jsonl=turns_jsonl,
                dataset_dir=ds_dir,
                out_replay_jsonl=out_replay,
                opd_jsonl=opd_jsonl,
                state_file=state_file,
                client=client,
                model="spark-deepseek-v4.1-flash",
                card_db=card_db,
                exclude_jsonls=[val_jsonl],
                base_sft_jsonl=base_sft_jsonl,
                opd_repeat=2,
                workers=2,
            )
            return s1, s2
        finally:
            await client.close()
            await http.aclose()

    s1, s2 = asyncio.run(_run_twice())
    assert s1["excluded_val_turns"] == 1
    assert s1["non_candidate"] == 1
    assert s1["queried"] == 3
    assert s1["agreed"] == 1
    assert s1["disagreed"] == 2
    assert s1["disagreement_rate"] == round(2 / 3, 4)
    assert s1["base_sft_rows"] == 1
    assert s1["total_opd_corrections"] == 2
    assert s1["merged_replay_rows"] == 1 + 2 * 2
    assert calls == 3

    assert s2["queried"] == 0
    assert s2["skipped_processed"] == 3
    assert s2["total_opd_corrections"] == 2
    assert calls == 3

    opd_rows = read_jsonl_records(opd_jsonl)
    assert {r["id"] for r in opd_rows} == {"t-disagree-blunder", "t-top4-invalid"}
    for row in opd_rows:
        assert row["match_id"] != "match-val-leak"
        assert Path(row["images"][0]).is_absolute()
        asst = row["messages"][2]["content"]
        assert asst == (
            "<think>Buy Sellemental instead of wasting gold.</think>\n"
            "<action>0</action>"
        )

    merged_rows = read_jsonl_records(out_replay)
    assert len(merged_rows) == 5
    assert all(r.get("match_id") != "match-val-leak" for r in merged_rows)
    assert not any(p.name.endswith(".tmp") for p in out_dir.iterdir())
