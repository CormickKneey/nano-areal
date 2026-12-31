from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_jepa_transitions as bjt  # noqa: E402


def _write_frame(path: Path, shift: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (640, 360), (45, 36, 48))
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 36, 540, 306], fill=(196, 140, 94))
    draw.rectangle([100, 306, 540, 360], fill=(42, 48, 74))
    draw.ellipse([240 + shift * 25, 110, 300 + shift * 25, 160], fill=(50, 120, 230))
    img.save(path, format="JPEG", quality=85)


def test_build_pure_vision_transitions_match_disjoint(tmp_path: Path):
    ds = tmp_path / "sft-dataset"
    ds.mkdir()
    records = []
    for m_idx in range(4):
        mid = f"match-{m_idx:02d}"
        for step in range(4):
            rel = f"images/{mid}/t02_s{step:04d}.jpg"
            _write_frame(ds / rel, shift=step if step % 2 == 1 else 0)
            records.append(
                {
                    "match_id": mid,
                    "step_in_match": step,
                    "images": [rel],
                    "action": {"visual_action": "BUY(0)" if step % 2 == 0 else "WAIT"},
                    "raw_response": "<think>x</think><action>BUY(0)</action>",
                }
            )
    (ds / "sft_turns.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "jepa-out"
    summary = bjt.build_pure_vision_transitions(
        [ds], out_dir, val_ratio=0.25, enable_ocr=False, seed=7
    )
    assert summary["pure_vision_zero_powerlog"] is True
    assert summary["match_disjoint"] is True
    assert summary["train_count"] > 0
    assert summary["val_count"] > 0

    train_rows = [
        json.loads(line)
        for line in (out_dir / "train_transitions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    val_rows = [
        json.loads(line)
        for line in (out_dir / "val_transitions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert {r["match_id"] for r in train_rows}.isdisjoint(
        {r["match_id"] for r in val_rows}
    )
    assert len(train_rows[0]["vision_t"]) == bjt.VISION_PATCH_DIM
    assert len(train_rows[0]["hud_t"]) == 64
    assert "board_state" not in train_rows[0]
