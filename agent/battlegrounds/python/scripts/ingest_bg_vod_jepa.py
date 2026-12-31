#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np

REPO_PY_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_PY_ROOT))

from scripts.build_jepa_transitions import (  # noqa: E402
    VISION_PATCH_DIM,
    action_to_jepa_dict,
    compute_visual_state_changed,
    extract_pure_vision_descriptor,
    extract_vit_features_via_archon,
    sample_negative_action,
)
from skydive.dual_system import TurnPlan, encode_turn_plan_goal  # noqa: E402
from skydive.plugin import VisualAction  # noqa: E402
from skydive.visual_frontend import (  # noqa: E402
    VISUAL_FRONTEND_HEIGHT,
    VISUAL_FRONTEND_WIDTH,
    SomDetectionResult,
    SomSlot,
    VisualFrontend,
    VisualHudState,
    decode_rgb_frame,
)

SUPPORTED_VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mkv", ".webm", ".mov"})


def iter_video_frames_ffmpeg(
    video_path: Path,
    *,
    fps: float = 1.0,
    width: int = VISUAL_FRONTEND_WIDTH,
    height: int = VISUAL_FRONTEND_HEIGHT,
    max_frames: int = 0,
    ffmpeg_bin: str | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    binary = ffmpeg_bin or shutil.which("ffmpeg")
    if not binary:
        raise RuntimeError("ffmpeg binary not found in PATH")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    rate = max(0.1, float(fps))
    cmd = [
        binary,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={rate},scale={width}:{height}:flags=bilinear",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    frame_bytes = width * height * 3
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    idx = 0
    try:
        assert proc.stdout is not None
        while True:
            if max_frames > 0 and idx >= max_frames:
                break
            chunk = proc.stdout.read(frame_bytes)
            if not chunk or len(chunk) < frame_bytes:
                break
            arr = (
                np.frombuffer(chunk, dtype=np.uint8).reshape((height, width, 3)).copy()
            )
            yield idx, float(idx) / rate, arr
            idx += 1
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        if proc.stderr is not None:
            proc.stderr.close()


def _slot_local_diff(
    rgb_t: np.ndarray,
    rgb_next: np.ndarray,
    slots: Sequence[SomSlot],
) -> int:
    if not slots:
        return 0
    h, w, _ = rgb_t.shape
    a = rgb_t.astype(np.float32) / 255.0
    b = rgb_next.astype(np.float32) / 255.0
    best_idx = int(slots[0].index)
    best_diff = -1.0
    for slot in slots:
        x1 = max(0, min(w - 1, int(slot.x1 * w)))
        x2 = max(x1 + 1, min(w, int(slot.x2 * w)))
        y1 = max(0, min(h - 1, int(slot.y1 * h)))
        y2 = max(y1 + 1, min(h, int(slot.y2 * h)))
        diff = float(np.abs(a[y1:y2, x1:x2] - b[y1:y2, x1:x2]).mean())
        if diff > best_diff:
            best_diff = diff
            best_idx = int(slot.index)
    return best_idx


def _shop_region_diff(rgb_t: np.ndarray, rgb_next: np.ndarray) -> float:
    a = decode_rgb_frame(rgb_t, target_size=(160, 90)).astype(np.float32) / 255.0
    b = decode_rgb_frame(rgb_next, target_size=(160, 90)).astype(np.float32) / 255.0
    return float(np.abs(a[24:42, 32:128] - b[24:42, 32:128]).mean())


def infer_pseudo_action(
    rgb_t: np.ndarray,
    rgb_next: np.ndarray,
    som_t: SomDetectionResult,
    hud_t: VisualHudState,
    som_next: SomDetectionResult,
    hud_next: VisualHudState,
    *,
    pixel_threshold: float = 0.042,
) -> tuple[VisualAction, bool, str]:
    changed, diff = compute_visual_state_changed(
        rgb_t,
        rgb_next,
        hud_t,
        hud_next,
        pixel_threshold=pixel_threshold,
    )

    if hud_t.phase == "HERO_SELECT" and hud_next.phase != "HERO_SELECT":
        idx = _slot_local_diff(rgb_t, rgb_next, som_t.hero_choices)
        return VisualAction(op="PICK_HERO", args=(idx,)), True, "hero_select_exit"

    if hud_t.phase == "DISCOVER" and hud_next.phase != "DISCOVER":
        idx = _slot_local_diff(rgb_t, rgb_next, som_t.discover)
        return VisualAction(op="DISCOVER", args=(idx,)), True, "discover_exit"

    if hud_t.phase == "RECRUIT" and hud_next.phase == "COMBAT":
        return VisualAction(op="END_TURN"), True, "recruit_to_combat"

    if (
        hud_t.tavern_tier is not None
        and hud_next.tavern_tier is not None
        and hud_next.tavern_tier > hud_t.tavern_tier
    ):
        return VisualAction(op="UPGRADE"), True, "tavern_tier_increase"

    gold_drop = (
        int(hud_t.gold_cur - hud_next.gold_cur)
        if (hud_t.gold_cur is not None and hud_next.gold_cur is not None)
        else None
    )
    if (
        gold_drop is not None
        and hud_t.upgrade_cost is not None
        and hud_t.upgrade_cost >= 2
        and gold_drop == hud_t.upgrade_cost
        and hud_next.hand_count == hud_t.hand_count
        and hud_next.board_count == hud_t.board_count
    ):
        return VisualAction(op="UPGRADE"), True, "upgrade_gold_drop"

    if hud_next.board_count > hud_t.board_count and (
        hud_next.hand_count < hud_t.hand_count or len(som_t.hand) > 0
    ):
        h_idx = _slot_local_diff(rgb_t, rgb_next, som_t.hand)
        return VisualAction(op="PLAY", args=(h_idx,)), True, "board_increase_play"

    if (
        hud_next.hand_count > hud_t.hand_count
        and (
            hud_next.shop_count < hud_t.shop_count
            or (gold_drop is not None and gold_drop >= 2)
        )
        and len(som_t.shop) > 0
    ):
        s_idx = _slot_local_diff(rgb_t, rgb_next, som_t.shop)
        return VisualAction(op="BUY", args=(s_idx,)), True, "hand_gain_shop_buy"

    if (
        hud_next.shop_count < hud_t.shop_count
        and len(som_t.shop) > 0
        and (gold_drop is None or gold_drop >= 2)
    ):
        s_idx = _slot_local_diff(rgb_t, rgb_next, som_t.shop)
        return VisualAction(op="BUY", args=(s_idx,)), True, "shop_count_drop_buy"

    if (
        hud_next.board_count < hud_t.board_count
        and len(som_t.board) > 0
        and (hud_next.phase == "RECRUIT" and (gold_drop is None or gold_drop <= 0))
    ):
        b_idx = _slot_local_diff(rgb_t, rgb_next, som_t.board)
        return VisualAction(op="SELL", args=(b_idx,)), True, "board_drop_sell"

    shop_diff = _shop_region_diff(rgb_t, rgb_next)
    if (
        hud_t.phase == "RECRUIT"
        and hud_next.phase == "RECRUIT"
        and hud_t.board_count == hud_next.board_count
        and hud_t.hand_count == hud_next.hand_count
        and (gold_drop == 1 or (gold_drop is None and shop_diff >= 0.085))
        and shop_diff >= 0.055
    ):
        return VisualAction(op="REFRESH"), True, "shop_refresh_diff"

    if not changed:
        return VisualAction(op="WAIT"), False, f"static_diff_{diff:.3f}"

    if (
        hud_t.phase == "RECRUIT"
        and len(som_t.hand) > 0
        and hud_next.hand_count < hud_t.hand_count
    ):
        h_idx = _slot_local_diff(rgb_t, rgb_next, som_t.hand)
        return VisualAction(op="PLAY", args=(h_idx,)), True, "hand_drop_play"

    if hud_t.phase == "RECRUIT" and len(som_t.shop) > 0 and shop_diff >= 0.06:
        s_idx = _slot_local_diff(rgb_t, rgb_next, som_t.shop)
        return VisualAction(op="BUY", args=(s_idx,)), True, "shop_visual_delta_buy"

    return VisualAction(op="WAIT"), changed, f"visual_delta_{diff:.3f}"


def _pseudo_plan_for_action(action: VisualAction) -> TurnPlan:
    op = action.op.upper()
    if op == "UPGRADE":
        mode = "LEVEL_GREED"
    elif op == "REFRESH":
        mode = "ROLL_FOR_ENGINE"
    else:
        mode = "TEMPO_STABILIZE"
    return TurnPlan(
        mode=mode,
        target_tribe="NONE",
        queue=(action.canonical_str(),),
        roll_budget=1 if op == "REFRESH" else 0,
        source="vod_inferred",
    )


def _match_is_val(match_id: str, val_ratio: float) -> bool:
    digest = hashlib.sha256(match_id.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big") / float(1 << 32)
    return val < val_ratio


def ingest_vod_frames(
    frames: Sequence[tuple[int, float, np.ndarray]],
    *,
    source_id: str,
    frontend: VisualFrontend | None = None,
    vit_encode_url: str | None = None,
    pixel_threshold: float = 0.042,
    skip_static_ratio: float = 0.5,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.monotonic()
    fe = frontend or VisualFrontend(
        width=VISUAL_FRONTEND_WIDTH,
        height=VISUAL_FRONTEND_HEIGHT,
        enable_ocr=False,
    )
    rng = random.Random(seed)
    vit_http = httpx.Client(trust_env=False, timeout=60.0) if vit_encode_url else None

    parsed_frames: list[dict[str, Any]] = []
    phase_counts: Counter[str] = Counter()
    try:
        for f_idx, ts_s, rgb in frames:
            out = fe.process_frame(rgb)
            if vit_encode_url:
                vis_feat = extract_vit_features_via_archon(
                    rgb, vit_encode_url, client=vit_http
                )
            else:
                vis_feat = extract_pure_vision_descriptor(rgb, dim=VISION_PATCH_DIM)
            phase_counts[out.hud.phase] += 1
            parsed_frames.append(
                {
                    "frame_idx": f_idx,
                    "ts_s": ts_s,
                    "rgb": rgb,
                    "som": out.som,
                    "hud": out.hud,
                    "hud_vec": list(out.feature_vector),
                    "vis_feat": vis_feat,
                }
            )
    finally:
        if vit_http is not None:
            vit_http.close()

    segments: list[list[dict[str, Any]]] = []
    cur_seg: list[dict[str, Any]] = []
    in_match = False
    for item in parsed_frames:
        phase = item["hud"].phase
        if phase in ("BG_LOBBY", "GAME_OVER"):
            if in_match and cur_seg:
                if phase == "GAME_OVER":
                    cur_seg.append(item)
                segments.append(cur_seg)
                cur_seg = []
                in_match = False
            continue
        if phase == "HERO_SELECT" and in_match and len(cur_seg) >= 3:
            last_phase = cur_seg[-1]["hud"].phase
            if last_phase != "HERO_SELECT":
                segments.append(cur_seg)
                cur_seg = []
        in_match = True
        cur_seg.append(item)
    if cur_seg:
        segments.append(cur_seg)

    transitions: list[dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    total_turns = 0
    matches_stats: list[dict[str, Any]] = []

    for seg_i, seg in enumerate(segments):
        if len(seg) < 2:
            continue
        match_id = f"{source_id}_m{seg_i:03d}"
        turns = 1
        turn_hp_deltas: dict[int, int] = {}
        frame_turns: list[int] = [1] * len(seg)
        last_recruit_hp: int | None = None
        prev_phase = seg[0]["hud"].phase
        prev_gold_max = seg[0]["hud"].gold_max
        observed_placement: int | None = None
        last_lb_rank: int | None = None

        for k, entry in enumerate(seg):
            hud: VisualHudState = entry["hud"]
            if hud.leaderboard_rank is not None:
                last_lb_rank = hud.leaderboard_rank
            if hud.placement is not None:
                observed_placement = hud.placement
            if k > 0:
                if (prev_phase == "COMBAT" and hud.phase == "RECRUIT") or (
                    prev_gold_max is not None
                    and hud.gold_max is not None
                    and hud.gold_max > prev_gold_max
                    and prev_phase != "HERO_SELECT"
                ):
                    eff_now = hud.effective_hp()
                    if last_recruit_hp is not None and eff_now is not None:
                        turn_hp_deltas[turns] = int(eff_now - last_recruit_hp)
                    turns += 1
            frame_turns[k] = turns
            if hud.phase == "RECRUIT" and hud.effective_hp() is not None:
                last_recruit_hp = hud.effective_hp()
            if hud.gold_max is not None:
                prev_gold_max = hud.gold_max
            prev_phase = hud.phase

        if observed_placement is None and last_lb_rank is not None:
            observed_placement = last_lb_rank
        if observed_placement is not None and 1 <= observed_placement <= 8:
            placement_norm = float(8 - observed_placement) / 7.0
        else:
            placement_norm = min(1.0, max(0.0, float(turns) / 12.0))
        total_turns += turns

        seg_transitions = 0
        for k in range(len(seg) - 1):
            cur = seg[k]
            nxt = seg[k + 1]
            hud_t: VisualHudState = cur["hud"]
            hud_n: VisualHudState = nxt["hud"]
            if hud_t.phase in ("COMBAT", "GAME_OVER", "BG_LOBBY"):
                continue

            act, changed, reason = infer_pseudo_action(
                cur["rgb"],
                nxt["rgb"],
                cur["som"],
                hud_t,
                nxt["som"],
                hud_n,
                pixel_threshold=pixel_threshold,
            )
            if not changed and rng.random() < skip_static_ratio:
                continue

            t_num = frame_turns[k]
            hp_delta_raw = turn_hp_deltas.get(t_num)
            if hp_delta_raw is not None:
                combat_win = 1.0 if hp_delta_raw >= 0 else 0.0
                hp_delta = max(-1.0, min(1.0, float(hp_delta_raw) / 20.0))
            else:
                board_gain = float(hud_n.board_count - hud_t.board_count)
                tier_gain = (
                    float(hud_n.tavern_tier - hud_t.tavern_tier)
                    if (hud_t.tavern_tier is not None and hud_n.tavern_tier is not None)
                    else 0.0
                )
                strong = bool(
                    hud_n.board_count >= 3
                    or (hud_n.tavern_tier is not None and hud_n.tavern_tier >= 3)
                )
                combat_win = 1.0 if strong else 0.0
                hp_delta = max(-1.0, min(1.0, 0.15 * board_gain + 0.25 * tier_gain))

            act_dict = action_to_jepa_dict(act, cur["som"])
            neg_dict = sample_negative_action(act, cur["som"], rng)
            goal_embed = encode_turn_plan_goal(
                _pseudo_plan_for_action(act), hud_t, cur["som"]
            )
            row = {
                "match_id": match_id,
                "vision_t": cur["vis_feat"],
                "hud_t": cur["hud_vec"],
                "action": act_dict,
                "vision_next": nxt["vis_feat"],
                "hud_next": nxt["hud_vec"],
                "state_changed": bool(changed),
                "placement_norm": round(placement_norm, 5),
                "combat_win": combat_win,
                "hp_delta": round(hp_delta, 5),
                "negative_action": neg_dict,
                "goal_embed": goal_embed,
                "pseudo_action_reason": reason,
                "turn": t_num,
                "ts_s": round(float(cur["ts_s"]), 3),
            }
            transitions.append(row)
            action_counts[act.op.upper()] += 1
            seg_transitions += 1

        matches_stats.append(
            {
                "match_id": match_id,
                "frames": len(seg),
                "turns": turns,
                "transitions": seg_transitions,
                "observed_placement": observed_placement,
                "placement_norm": round(placement_norm, 4),
            }
        )

    elapsed_s = max(1e-6, time.monotonic() - t0)
    changed_n = sum(1 for r in transitions if r["state_changed"])
    stats: dict[str, Any] = {
        "pure_vision_zero_powerlog": True,
        "source_id": source_id,
        "frames_processed": len(parsed_frames),
        "elapsed_s": round(elapsed_s, 3),
        "throughput_fps": round(len(parsed_frames) / elapsed_s, 2),
        "matches_segmented": len(matches_stats),
        "total_turns": total_turns,
        "transitions_emitted": len(transitions),
        "state_changed_positive": changed_n,
        "state_changed_ratio": round(float(changed_n) / max(1, len(transitions)), 4),
        "phase_counts": dict(phase_counts),
        "pseudo_action_counts": dict(action_counts),
        "matches": matches_stats,
    }
    return transitions, stats


def ingest_vod_files(
    video_paths: Sequence[Path],
    out_dir: Path,
    *,
    fps: float = 1.0,
    max_frames_per_video: int = 0,
    val_ratio: float = 0.2,
    enable_ocr: bool = False,
    vit_encode_url: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    fe = VisualFrontend(
        width=VISUAL_FRONTEND_WIDTH,
        height=VISUAL_FRONTEND_HEIGHT,
        enable_ocr=enable_ocr,
    )
    all_rows: list[dict[str, Any]] = []
    per_video: list[dict[str, Any]] = []
    total_frames = 0
    t0 = time.monotonic()
    for path in video_paths:
        frames = list(
            iter_video_frames_ffmpeg(
                path,
                fps=fps,
                width=VISUAL_FRONTEND_WIDTH,
                height=VISUAL_FRONTEND_HEIGHT,
                max_frames=max_frames_per_video,
            )
        )
        total_frames += len(frames)
        rows, st = ingest_vod_frames(
            frames,
            source_id=path.stem,
            frontend=fe,
            vit_encode_url=vit_encode_url,
            seed=seed,
        )
        all_rows.extend(rows)
        per_video.append(st)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for row in all_rows:
        if _match_is_val(str(row["match_id"]), val_ratio):
            val_rows.append(row)
        else:
            train_rows.append(row)
    if not train_rows and val_rows:
        train_rows, val_rows = val_rows, []

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "vod_train_transitions.jsonl"
    val_path = out_dir / "vod_val_transitions.jsonl"
    with train_path.open("w", encoding="utf-8") as ft:
        for row in train_rows:
            ft.write(json.dumps(row) + "\n")
    with val_path.open("w", encoding="utf-8") as fv:
        for row in val_rows:
            fv.write(json.dumps(row) + "\n")

    elapsed_s = max(1e-6, time.monotonic() - t0)
    action_totals: Counter[str] = Counter()
    for st in per_video:
        action_totals.update(st["pseudo_action_counts"])
    summary = {
        "pure_vision_zero_powerlog": True,
        "videos_ingested": len(video_paths),
        "sample_fps": float(fps),
        "total_frames": total_frames,
        "elapsed_s": round(elapsed_s, 3),
        "throughput_fps": round(total_frames / elapsed_s, 2),
        "train_transitions": len(train_rows),
        "val_transitions": len(val_rows),
        "total_transitions": len(all_rows),
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
        "pseudo_action_counts": dict(action_totals),
        "videos": per_video,
    }
    stats_path = out_dir / "vod_ingest_stats.json"
    stats_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Pure-vision Battlegrounds VOD ingestion into archon JEPA "
            "transitions (zero Power.log)."
        )
    )
    p.add_argument(
        "--video",
        action="append",
        type=Path,
        required=True,
        help=(
            "Input video file (.mp4/.mkv/.webm) or directory containing "
            "videos (repeatable)"
        ),
    )
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--out-stats-json", type=Path, default=None)
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--max-frames-per-video", type=int, default=0)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--enable-ocr", action="store_true", default=False)
    p.add_argument("--vit-encode-url", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p


def _expand_video_paths(inputs: Sequence[Path]) -> list[Path]:
    out: list[Path] = []
    for raw in inputs:
        if raw.is_dir():
            for child in sorted(raw.iterdir()):
                if child.is_file() and child.suffix.lower() in SUPPORTED_VIDEO_EXTS:
                    out.append(child)
        elif raw.is_file():
            out.append(raw)
        else:
            raise FileNotFoundError(f"Video path does not exist: {raw}")
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    videos = _expand_video_paths(args.video)
    if not videos:
        raise SystemExit("No video files found")
    summary = ingest_vod_files(
        videos,
        args.out_dir,
        fps=args.fps,
        max_frames_per_video=args.max_frames_per_video,
        val_ratio=args.val_ratio,
        enable_ocr=args.enable_ocr,
        vit_encode_url=args.vit_encode_url,
        seed=args.seed,
    )
    if args.out_stats_json is not None:
        args.out_stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_stats_json.write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
