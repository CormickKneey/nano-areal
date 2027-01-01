from __future__ import annotations

import asyncio
import json
from pathlib import Path

from PIL import Image

from scripts.harvest_bg_vision_opd import (
    classify_vision_opd_candidate,
    harvest_vision_opd,
)
from skydive.dual_system import parse_turn_plan
from skydive.vision_policy import find_power_log_leakage


def _write_dummy_jpeg(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (960, 540), color=(180, 130, 90)).save(path, format="JPEG")
    return path


def _sample_dual_turn(
    *,
    match_id: str,
    turn: int,
    step: int,
    image_rel: str,
    phase: str = "RECRUIT",
    visual_action: str = "END_TURN",
    gold_cur: int | None = 5,
    placement: int | None = 6,
    jepa_td_err: float | None = -0.35,
    reranked: bool = False,
) -> dict:
    return {
        "id": f"{match_id}:t{turn}:s{step}",
        "match_id": match_id,
        "turn": turn,
        "step_in_match": step,
        "phase": phase,
        "placement": placement,
        "valid_action": True,
        "jepa_td_err": jepa_td_err,
        "images": [image_rel],
        "action": {
            "type": visual_action,
            "visual_action": visual_action,
            "policy_mode": "dual-vision",
            "visual_hud": {
                "phase": phase,
                "gold_cur": gold_cur,
                "gold_max": 6,
                "hp_cur": 28,
                "armor_cur": 2,
                "tavern_tier": 2,
                "upgrade_cost": 5,
                "shop_count": 2,
                "board_count": 2,
                "hand_count": 1,
            },
            "som_slots": {
                "width": 960,
                "height": 540,
                "shop": [
                    {
                        "tag": "S0",
                        "category": "shop",
                        "index": 0,
                        "cx": 0.35,
                        "cy": 0.36,
                        "bbox": [0.3, 0.3, 0.4, 0.42],
                        "confidence": 0.9,
                    },
                    {
                        "tag": "S1",
                        "category": "shop",
                        "index": 1,
                        "cx": 0.55,
                        "cy": 0.36,
                        "bbox": [0.5, 0.3, 0.6, 0.42],
                        "confidence": 0.85,
                    },
                ],
                "board": [
                    {
                        "tag": "B0",
                        "category": "board",
                        "index": 0,
                        "cx": 0.4,
                        "cy": 0.56,
                        "bbox": [0.35, 0.5, 0.45, 0.62],
                        "confidence": 0.85,
                    },
                ],
                "hand": [
                    {
                        "tag": "H0",
                        "category": "hand",
                        "index": 0,
                        "cx": 0.48,
                        "cy": 0.92,
                        "bbox": [0.44, 0.86, 0.52, 0.98],
                        "confidence": 0.8,
                    },
                ],
                "discover": [],
                "hero_choices": [],
            },
            "jepa": {
                "vlm_causal_prob": 0.22 if reranked else 0.85,
                "reranked": reranked,
            },
        },
    }


def test_classify_vision_opd_candidate_detects_strategic_and_blunder_turns():
    rec = _sample_dual_turn(
        match_id="m1",
        turn=3,
        step=2,
        image_rel="images/m1/f.jpg",
        visual_action="END_TURN",
        gold_cur=5,
        placement=6,
        jepa_td_err=-0.4,
        reranked=True,
    )
    reasons = classify_vision_opd_candidate(rec, is_turn_start=True)
    assert "turn_start" in reasons
    assert "negative_td_blunder" in reasons
    assert "jepa_reranked" in reasons
    assert "visual_unspent_gold" in reasons
    assert "visual_unplayed_hand" in reasons
    assert "bottom4" in reasons


def test_harvest_vision_opd_dry_run_enforces_zero_powerlog_and_val_exclusion(
    tmp_path: Path,
):
    dataset_dir = tmp_path / "dataset"
    _write_dummy_jpeg(dataset_dir / "images" / "m_train" / "t1_s0.jpg")
    _write_dummy_jpeg(dataset_dir / "images" / "m_val" / "t1_s0.jpg")

    turns_path = dataset_dir / "sft_turns.jsonl"
    rows = [
        _sample_dual_turn(
            match_id="m_train",
            turn=2,
            step=0,
            image_rel="images/m_train/t1_s0.jpg",
        ),
        _sample_dual_turn(
            match_id="m_val",
            turn=2,
            step=0,
            image_rel="images/m_val/t1_s0.jpg",
        ),
    ]
    turns_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    exclude_path = tmp_path / "val_exclude.jsonl"
    exclude_path.write_text(json.dumps({"match_id": "m_val"}) + "\n", encoding="utf-8")
    out_replay = tmp_path / "out" / "vision_opd_replay.jsonl"

    summary = asyncio.run(
        harvest_vision_opd(
            turns_jsonl=turns_path,
            dataset_dir=dataset_dir,
            out_replay_jsonl=out_replay,
            exclude_jsonls=[exclude_path],
            max_turns=10,
            opd_repeat=2,
            dry_run=True,
        )
    )
    assert summary["pure_vision_zero_powerlog"] is True
    assert summary["new_opd_rows"] == 1
    assert summary["power_log_leak_rows"] == 0
    assert summary["val_leakage_rows"] == 0
    assert summary["scan"]["excluded_val_turns"] == 1
    assert out_replay.is_file()

    emitted = [
        json.loads(line)
        for line in out_replay.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(emitted) == 2
    for row in emitted:
        assert row["match_id"] == "m_train"
        assert find_power_log_leakage(row["messages"]) == []
        assistant_msg = row["messages"][-1]["content"]
        parsed = parse_turn_plan(assistant_msg)
        assert parsed.valid is True
        assert parsed.from_plan_tag is True
