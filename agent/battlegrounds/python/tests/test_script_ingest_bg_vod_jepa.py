from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.ingest_bg_vod_jepa import (
    infer_pseudo_action,
    ingest_vod_files,
    ingest_vod_frames,
)
from skydive.dual_system import GOAL_EMBED_DIM
from skydive.visual_frontend import SomDetectionResult, SomSlot, VisualHudState


def _slot(tag: str, cat: str, idx: int, cx: float, cy: float) -> SomSlot:
    return SomSlot(
        tag, cat, idx, cx, cy, cx - 0.03, cy - 0.05, cx + 0.03, cy + 0.05, 0.9
    )


def _blank_frame(color: tuple[int, int, int] = (196, 140, 94)) -> np.ndarray:
    return np.full((540, 960, 3), color, dtype=np.uint8)


def _make_som(
    *,
    shop: tuple[SomSlot, ...] = (),
    board: tuple[SomSlot, ...] = (),
    hand: tuple[SomSlot, ...] = (),
    discover: tuple[SomSlot, ...] = (),
    hero_choices: tuple[SomSlot, ...] = (),
) -> SomDetectionResult:
    return SomDetectionResult(
        width=960,
        height=540,
        slots=shop + board + hand + discover + hero_choices,
        shop=shop,
        board=board,
        hand=hand,
        discover=discover,
        hero_choices=hero_choices,
        buttons={},
        latency_ms=1.0,
    )


def test_infer_pseudo_action_covers_core_battlegrounds_ops():
    f0 = _blank_frame()
    f1 = f0.copy()
    f1[160:240, 300:380, :] = (20, 220, 240)

    som_hero = _make_som(
        hero_choices=(
            _slot("C0", "hero", 0, 0.35, 0.45),
            _slot("C1", "hero", 1, 0.55, 0.45),
        ),
    )
    act, chg, _ = infer_pseudo_action(
        f0,
        f1,
        som_hero,
        VisualHudState(phase="HERO_SELECT"),
        _make_som(),
        VisualHudState(phase="RECRUIT"),
    )
    assert act.op == "PICK_HERO" and chg is True

    som_disc = _make_som(
        discover=(
            _slot("D0", "discover", 0, 0.35, 0.45),
            _slot("D1", "discover", 1, 0.55, 0.45),
        ),
    )
    act, chg, _ = infer_pseudo_action(
        f0,
        f1,
        som_disc,
        VisualHudState(phase="DISCOVER"),
        _make_som(),
        VisualHudState(phase="RECRUIT"),
    )
    assert act.op == "DISCOVER" and chg is True

    act, chg, _ = infer_pseudo_action(
        f0,
        f1,
        _make_som(),
        VisualHudState(phase="RECRUIT"),
        _make_som(),
        VisualHudState(phase="COMBAT"),
    )
    assert act.op == "END_TURN" and chg is True

    act, chg, _ = infer_pseudo_action(
        f0,
        f1,
        _make_som(),
        VisualHudState(phase="RECRUIT", tavern_tier=1, gold_cur=5),
        _make_som(),
        VisualHudState(phase="RECRUIT", tavern_tier=2, gold_cur=0),
    )
    assert act.op == "UPGRADE" and chg is True

    som_shop = _make_som(
        shop=(_slot("S0", "shop", 0, 0.35, 0.36), _slot("S1", "shop", 1, 0.55, 0.36)),
    )
    act, chg, _ = infer_pseudo_action(
        f0,
        f1,
        som_shop,
        VisualHudState(phase="RECRUIT", shop_count=2, hand_count=0, gold_cur=6),
        _make_som(shop=(_slot("S0", "shop", 0, 0.55, 0.36),)),
        VisualHudState(phase="RECRUIT", shop_count=1, hand_count=1, gold_cur=3),
    )
    assert act.op == "BUY" and act.args == (0,) and chg is True

    som_hand = _make_som(hand=(_slot("H0", "hand", 0, 0.45, 0.90),))
    act, chg, _ = infer_pseudo_action(
        f0,
        f1,
        som_hand,
        VisualHudState(phase="RECRUIT", board_count=1, hand_count=1),
        _make_som(),
        VisualHudState(phase="RECRUIT", board_count=2, hand_count=0),
    )
    assert act.op == "PLAY" and act.args == (0,) and chg is True

    som_board = _make_som(board=(_slot("B0", "board", 0, 0.40, 0.56),))
    act, chg, _ = infer_pseudo_action(
        f0,
        f1,
        som_board,
        VisualHudState(phase="RECRUIT", board_count=2, gold_cur=2),
        _make_som(),
        VisualHudState(phase="RECRUIT", board_count=1, gold_cur=3),
    )
    assert act.op == "SELL" and chg is True

    f_ref = f0.copy()
    f_ref[150:250, 200:760, :] = (20, 40, 200)
    act, chg, _ = infer_pseudo_action(
        f0,
        f_ref,
        som_shop,
        VisualHudState(
            phase="RECRUIT", shop_count=2, board_count=2, hand_count=0, gold_cur=5
        ),
        som_shop,
        VisualHudState(
            phase="RECRUIT", shop_count=2, board_count=2, hand_count=0, gold_cur=4
        ),
    )
    assert act.op == "REFRESH" and chg is True

    act, chg, _ = infer_pseudo_action(
        f0,
        f0.copy(),
        _make_som(),
        VisualHudState(phase="RECRUIT"),
        _make_som(),
        VisualHudState(phase="RECRUIT"),
    )
    assert act.op == "WAIT" and chg is False


def test_ingest_vod_frames_and_ffmpeg_mp4_e2e(tmp_path: Path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    raw_frames: list[tuple[int, float, np.ndarray]] = []
    for k in range(6):
        arr = _blank_frame()
        arr[0:50, :, :] = (30, 35, 50)
        for s in range(max(1, 3 - (k % 3))):
            x0 = 260 + s * 140
            arr[150:240, x0 : x0 + 90, :] = (40 + k * 30, 150, 210)
        for b in range(1 + (k // 2)):
            x0 = 260 + b * 140
            arr[260:350, x0 : x0 + 90, :] = (80, 210, 100 + k * 15)
        raw_frames.append((k, float(k), arr))
        Image.fromarray(arr, mode="RGB").save(frames_dir / f"frame_{k:04d}.png")

    rows, stats = ingest_vod_frames(
        raw_frames, source_id="unit_vod", skip_static_ratio=0.0
    )
    assert stats["pure_vision_zero_powerlog"] is True
    assert stats["frames_processed"] == 6
    assert len(rows) >= 1
    assert len(rows[0]["goal_embed"]) == GOAL_EMBED_DIM
    assert len(rows[0]["hud_t"]) == 64

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg unavailable")

    mp4_path = tmp_path / "sample_bg.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            "1",
            "-i",
            str(frames_dir / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        check=True,
    )
    out_dir = tmp_path / "vod_out"
    summary = ingest_vod_files([mp4_path], out_dir, fps=1.0, val_ratio=0.0)
    assert summary["pure_vision_zero_powerlog"] is True
    assert summary["videos_ingested"] == 1
    assert summary["total_frames"] >= 4
    assert summary["total_transitions"] >= 1
    train_jsonl = Path(summary["train_jsonl"])
    assert train_jsonl.is_file()
    first = json.loads(train_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert "vision_t" in first and "hud_t" in first and "action" in first
    assert len(first["goal_embed"]) == GOAL_EMBED_DIM
