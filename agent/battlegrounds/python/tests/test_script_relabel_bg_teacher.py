from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI
from PIL import Image

from scripts import relabel_bg_teacher
from skydive.cards import CardDatabase


def test_relabel_env_split_enrichment_resume_and_canonicalize(tmp_path: Path) -> None:
    env_file = tmp_path / ".teacher.env"
    env_file.write_text(
        "TEACHER_BASE_URL=https://teacher.test/v1\n"
        "TEACHER_MODEL=spark-deepseek-v4.1-flash\n"
        "export TEACHER_API_KEY='secret-xyz'\n",
        encoding="utf-8",
    )
    loaded_env = relabel_bg_teacher.load_env_file(env_file)
    assert loaded_env["TEACHER_BASE_URL"] == "https://teacher.test/v1"
    assert loaded_env["TEACHER_MODEL"] == "spark-deepseek-v4.1-flash"
    assert loaded_env["TEACHER_API_KEY"] == "secret-xyz"

    ds_dir = tmp_path / "dataset"
    img_rel = "images/m1/t01_s0000.jpg"
    img_path = ds_dir / img_rel
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 36), (100, 140, 200)).save(img_path, format="JPEG")

    records: list[dict[str, Any]] = []
    for m_idx in range(4):
        mid = f"match-{m_idx}"
        for turn in (1, 5, 10):
            records.append(
                {
                    "id": f"{mid}:t{turn}:s0",
                    "match_id": mid,
                    "turn": turn,
                    "step_in_match": 0,
                    "placement": 2 if m_idx % 2 == 0 else 7,
                    "images": [img_rel],
                    "board_state": {
                        "game_id": mid,
                        "turn": turn,
                        "phase": "recruiting",
                        "hero": {
                            "entity_id": 1,
                            "card_id": "TB_BaconShop_HERO_22",
                            "name": "The Lich King",
                            "health": 30,
                            "max_health": 30,
                            "hero_power_card_id": "TB_BaconShop_HP_022",
                            "hero_power_name": "Reborn Rites",
                            "hero_power_cost": 0,
                        },
                        "gold": 5,
                        "max_gold": 5,
                        "tavern_tier": 1,
                        "upgrade_cost": 5,
                        "shop": [
                            {
                                "entity_id": 10,
                                "card_id": "BGS_115",
                                "name": "BGS_115",
                                "atk": 2,
                                "health": 2,
                                "cost": 3,
                            }
                        ],
                        "board": [],
                        "hand": [],
                    },
                }
            )

    train_turns, val_turns = relabel_bg_teacher.stratified_sample_and_split(
        records, max_turns=6, val_matches=1, val_max_turns=3, seed=7
    )
    train_mids = {r["match_id"] for r in train_turns}
    val_mids = {r["match_id"] for r in val_turns}
    assert train_mids.isdisjoint(val_mids)
    assert len(val_turns) == 3

    calls = 0

    def teacher_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        user_content = body["messages"][1]["content"]
        text_part = " ".join(
            b.get("text", "") for b in user_content if isinstance(b, dict)
        )
        assert "Sellemental" in text_part
        assert "When you sell this" in text_part
        return httpx.Response(
            200,
            json={
                "id": f"chat-{calls}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "spark-deepseek-v4.1-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>Buy Sellemental for economy.</think>\n"
                                "<action>0</action>"
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    out_val = tmp_path / "val_replay.jsonl"
    db = CardDatabase()

    async def _run_relabel() -> tuple[dict[str, int], dict[str, int]]:
        http = httpx.AsyncClient(transport=httpx.MockTransport(teacher_handler))
        client = AsyncOpenAI(
            base_url="https://teacher.test/v1", api_key="dummy", http_client=http
        )
        try:
            s1 = await relabel_bg_teacher.relabel_split(
                val_turns,
                dataset_dir=ds_dir,
                out_path=out_val,
                client=client,
                model="spark-deepseek-v4.1-flash",
                card_db=db,
                workers=2,
                include_eval_fields=True,
            )
            s2 = await relabel_bg_teacher.relabel_split(
                val_turns,
                dataset_dir=ds_dir,
                out_path=out_val,
                client=client,
                model="spark-deepseek-v4.1-flash",
                card_db=db,
                workers=2,
                include_eval_fields=True,
            )
            return s1, s2
        finally:
            await client.close()
            await http.aclose()

    s1, s2 = asyncio.run(_run_relabel())
    assert s1["succeeded"] == 3
    assert s2["skipped_existing"] == 3
    assert calls == 3

    plain = "Upgrade to T2 while affordable.\n<action>7</action>"
    think = relabel_bg_teacher.extract_teacher_reasoning(plain)
    assert think == "Upgrade to T2 while affordable."
    assert (
        relabel_bg_teacher.canonicalize_teacher_output(think, 7)
        == "<think>Upgrade to T2 while affordable.</think>\n<action>7</action>"
    )
