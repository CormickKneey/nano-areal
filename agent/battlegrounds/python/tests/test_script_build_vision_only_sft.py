from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts import build_vision_only_sft
from skydive import (
    find_power_log_leakage,
    make_synthetic_jpeg_frame,
    parse_vision_action,
    read_jsonl_records,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _make_img(path: Path, step: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(make_synthetic_jpeg_frame(width=160, height=90, step=step))
    return path


def _make_source_row(
    *,
    rec_id: str,
    match_id: str,
    turn: int,
    step: int,
    placement: int,
    image_ref: str,
    phase: str,
    actions_lines: list[str],
    chosen_id: int,
    think: str,
    legal_actions: list[dict[str, Any]] | None = None,
    board_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    header = (
        f"T{turn} [{phase}] | Hero HP=30/30 | Gold=5/5 | Tier=1 (Up=5g) "
        "| LastCombatDelta=+0\nBoard: (empty)\nHand: (empty)\nShop: 1:Unit 2/2 3g\n\n"
        "Actions:\n" + "\n".join(actions_lines)
    )
    row: dict[str, Any] = {
        "id": rec_id,
        "match_id": match_id,
        "turn": turn,
        "step_in_match": step,
        "placement": placement,
        "images": [image_ref],
        "messages": [
            {"role": "system", "content": "Legacy hybrid prompt"},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_ref},
                    {"type": "text", "text": header},
                ],
            },
            {
                "role": "assistant",
                "content": f"<think>{think}</think>\n<action>{chosen_id}</action>",
            },
        ],
    }
    if legal_actions is not None:
        row["legal_actions"] = legal_actions
        row["teacher_action_id"] = chosen_id
    if board_state is not None:
        row["board_state"] = board_state
    return row


def test_build_vision_only_datasets_e2e_zero_leakage_and_no_overlap(
    tmp_path: Path,
) -> None:
    img_root = tmp_path / "images_root"
    _make_img(img_root / "images" / "m_train_1" / "t00_s0.jpg", 0)
    _make_img(img_root / "images" / "m_train_1" / "t01_s1.jpg", 1)
    _make_img(img_root / "images" / "m_train_1" / "t01_s2.jpg", 2)
    _make_img(img_root / "images" / "m_train_1" / "t02_s3.jpg", 3)
    opd_img = _make_img(tmp_path / "opd_imgs" / "t05_s10.jpg", 4)
    _make_img(img_root / "images" / "m_top4" / "t03_s0.jpg", 5)
    _make_img(img_root / "images" / "m_bot4" / "t03_s0.jpg", 6)
    _make_img(img_root / "images" / "m_val_1" / "t01_s0.jpg", 7)
    _make_img(img_root / "images" / "m_val_1" / "t02_s1.jpg", 8)

    train_sft_path = tmp_path / "sft" / "train_sft.jsonl"
    _write_jsonl(
        train_sft_path,
        [
            _make_source_row(
                rec_id="m_train_1:t0:s0",
                match_id="m_train_1",
                turn=0,
                step=0,
                placement=3,
                image_ref="images/m_train_1/t00_s0.jpg",
                phase="hero_select",
                actions_lines=[
                    "[0] DISCOVER [1] Lich King",
                    "[1] DISCOVER [2] Omu",
                ],
                chosen_id=1,
                think="Pick Omu for economy.",
            ),
            _make_source_row(
                rec_id="m_train_1:t1:s1",
                match_id="m_train_1",
                turn=1,
                step=1,
                placement=3,
                image_ref="images/m_train_1/t01_s1.jpg",
                phase="recruiting",
                actions_lines=[
                    "[0] BUY [1] Alleycat (1/1 Beast, 3g)",
                    "[1] BUY [2] Sellemental (2/2 Elemental, 3g)",
                    "[2] END_TURN (finish recruiting)",
                ],
                chosen_id=1,
                think="Buy Sellemental.",
            ),
            _make_source_row(
                rec_id="m_train_1:t1:s2",
                match_id="m_train_1",
                turn=1,
                step=2,
                placement=3,
                image_ref="images/m_train_1/t01_s2.jpg",
                phase="recruiting",
                actions_lines=[
                    "[0] PLAY [1] Sellemental (2/2) -> center (pos 1)",
                    "[1] END_TURN (finish recruiting)",
                ],
                chosen_id=0,
                think="Play Sellemental.",
            ),
            _make_source_row(
                rec_id="m_train_1:t2:s3",
                match_id="m_train_1",
                turn=2,
                step=3,
                placement=3,
                image_ref="images/m_train_1/t02_s3.jpg",
                phase="recruiting",
                actions_lines=[
                    "[0] PLAY [1] Banana -> Sellemental [pos 1]",
                    "[1] UPGRADE Tavern to T2 (4g)",
                ],
                chosen_id=0,
                think="Buff board slot 0.",
            ),
            _make_source_row(
                rec_id="m_val_1:t1:s0",
                match_id="m_val_1",
                turn=1,
                step=0,
                placement=2,
                image_ref="images/m_val_1/t01_s0.jpg",
                phase="recruiting",
                actions_lines=["[0] END_TURN (finish recruiting)"],
                chosen_id=0,
                think="Should be excluded due to val match_id overlap.",
            ),
        ],
    )

    teacher_live_path = tmp_path / "teacher_live" / "sft_turns.jsonl"
    _write_jsonl(
        teacher_live_path,
        [
            _make_source_row(
                rec_id="m_top4:t3:s0",
                match_id="m_top4",
                turn=3,
                step=0,
                placement=2,
                image_ref="images/m_top4/t03_s0.jpg",
                phase="recruiting",
                actions_lines=[
                    "[0] BUY_TIMEWARPED [2] Chrono Dragon (6/6, 2 Chronum)",
                    "[1] END_TURN (finish recruiting)",
                ],
                chosen_id=0,
                think="Buy strong Timewarped offer.",
            ),
            _make_source_row(
                rec_id="m_bot4:t3:s0",
                match_id="m_bot4",
                turn=3,
                step=0,
                placement=7,
                image_ref="images/m_bot4/t03_s0.jpg",
                phase="recruiting",
                actions_lines=["[0] END_TURN (finish recruiting)"],
                chosen_id=0,
                think="Filtered out because placement > 4.",
            ),
        ],
    )

    opd_path = tmp_path / "opd" / "opd_corrections.jsonl"
    _write_jsonl(
        opd_path,
        [
            _make_source_row(
                rec_id="m_opd:t5:s10",
                match_id="m_opd",
                turn=5,
                step=10,
                placement=5,
                image_ref=str(opd_img),
                phase="recruiting",
                actions_lines=[
                    "[0] UPGRADE Tavern to T3 (5g)",
                    "[1] END_TURN (finish recruiting)",
                ],
                chosen_id=0,
                think="Upgrade on curve.",
            ),
        ],
    )

    val_path = tmp_path / "sft" / "val_replay.jsonl"
    _write_jsonl(
        val_path,
        [
            _make_source_row(
                rec_id="m_val_1:t1:s0",
                match_id="m_val_1",
                turn=1,
                step=0,
                placement=2,
                image_ref="images/m_val_1/t01_s0.jpg",
                phase="recruiting",
                actions_lines=[
                    "[0] BUY [1] Alleycat (1/1 Beast, 3g)",
                    "[1] END_TURN (finish recruiting)",
                ],
                chosen_id=0,
                think="Buy Alleycat.",
                legal_actions=[
                    {
                        "id": 0,
                        "type": "BUY",
                        "label": "BUY [1] Alleycat (1/1 Beast, 3g)",
                        "params": {"shop_index": 0},
                    },
                    {
                        "id": 1,
                        "type": "END_TURN",
                        "label": "END_TURN (finish recruiting)",
                        "params": {},
                    },
                ],
                board_state={"turn": 1, "gold": 3, "phase": "recruiting"},
            ),
            _make_source_row(
                rec_id="m_val_1:t2:s1",
                match_id="m_val_1",
                turn=2,
                step=1,
                placement=2,
                image_ref="images/m_val_1/t02_s1.jpg",
                phase="recruiting",
                actions_lines=[
                    "[0] UPGRADE Tavern to T2 (4g)",
                    "[1] END_TURN (finish recruiting)",
                ],
                chosen_id=0,
                think="Level to T2.",
                legal_actions=[
                    {
                        "id": 0,
                        "type": "UPGRADE",
                        "label": "UPGRADE Tavern to T2 (4g)",
                        "params": {"target_tier": 2},
                    },
                    {
                        "id": 1,
                        "type": "END_TURN",
                        "label": "END_TURN (finish recruiting)",
                        "params": {},
                    },
                ],
                board_state={"turn": 2, "gold": 4, "phase": "recruiting"},
            ),
            _make_source_row(
                rec_id="m_val_missing:t2:s0",
                match_id="m_val_missing",
                turn=2,
                step=0,
                placement=6,
                image_ref="images/does_not_exist.jpg",
                phase="recruiting",
                actions_lines=["[0] END_TURN (finish recruiting)"],
                chosen_id=0,
                think="Missing image should be dropped.",
            ),
        ],
    )

    out_dir = tmp_path / "vision_out"
    rc = build_vision_only_sft.main(
        [
            "--train-sft-jsonl",
            str(train_sft_path),
            "--teacher-live-jsonl",
            str(teacher_live_path),
            "--teacher-live-max-placement",
            "4",
            "--opd-jsonl",
            str(opd_path),
            "--val-replay-jsonl",
            str(val_path),
            "--out-dir",
            str(out_dir),
            "--image-root",
            str(img_root),
        ]
    )
    assert rc == 0

    train_rows = read_jsonl_records(out_dir / "train_vision_sft.jsonl")
    val_rows = read_jsonl_records(out_dir / "val_vision_replay.jsonl")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    assert summary["integrity"]["train_val_match_id_overlap"] == 0
    assert summary["integrity"]["excluded_val_overlap_train_rows"] == 1
    assert summary["integrity"]["missing_or_relative_images"] == 0
    assert summary["integrity"]["power_log_leakage_violations"] == 0

    assert len(train_rows) == 6
    assert len(val_rows) == 2

    train_by_id = {r["id"]: r for r in train_rows}
    assert "m_bot4:t3:s0" not in train_by_id
    assert "m_val_1:t1:s0" not in train_by_id

    assert train_by_id["m_train_1:t0:s0"]["teacher_visual_action"] == "PICK_HERO(1)"
    assert train_by_id["m_train_1:t0:s0"]["action_history"] == []
    assert train_by_id["m_train_1:t1:s1"]["teacher_visual_action"] == "BUY(1)"
    assert train_by_id["m_train_1:t1:s1"]["action_history"] == ["PICK_HERO(1)"]
    assert train_by_id["m_train_1:t1:s2"]["teacher_visual_action"] == "PLAY(0)"
    assert train_by_id["m_train_1:t1:s2"]["action_history"] == [
        "PICK_HERO(1)",
        "BUY(1)",
    ]
    assert train_by_id["m_train_1:t2:s3"]["teacher_visual_action"] == "PLAY(0, 0)"
    assert train_by_id["m_train_1:t2:s3"]["action_history"] == [
        "PICK_HERO(1)",
        "BUY(1)",
        "PLAY(0)",
    ]
    assert train_by_id["m_top4:t3:s0"]["teacher_visual_action"] == "BUY_TIMEWARPED(1)"
    assert train_by_id["m_opd:t5:s10"]["teacher_visual_action"] == "UPGRADE"

    assert val_rows[0]["teacher_visual_action"] == "BUY(0)"
    assert val_rows[1]["teacher_visual_action"] == "UPGRADE"
    assert val_rows[1]["action_history"] == ["BUY(0)"]

    for row in (*train_rows, *val_rows):
        img_p = Path(row["images"][0])
        assert img_p.is_absolute() and img_p.is_file()
        prompt_only = [m for m in row["messages"] if m["role"] != "assistant"]
        assert find_power_log_leakage(prompt_only) == []
        asst = row["messages"][-1]["content"]
        parsed = parse_vision_action(asst)
        assert parsed.valid is True
        assert parsed.action is not None
        assert parsed.action.canonical_str() == row["teacher_visual_action"]
