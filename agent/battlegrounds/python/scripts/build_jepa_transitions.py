#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_PY_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_PY_ROOT))

from skydive.executor import BoardGeometry  # noqa: E402
from skydive.plugin import VisualAction  # noqa: E402
from skydive.vision_policy import (  # noqa: E402
    legal_action_to_vision_action,
    parse_vision_action,
)
from skydive.visual_frontend import (  # noqa: E402
    VISUAL_FRONTEND_HEIGHT,
    VISUAL_FRONTEND_WIDTH,
    SomDetectionResult,
    VisualFrontend,
    VisualHudState,
    build_visual_feature_vector,
    decode_rgb_frame,
    detect_som_slots,
    extract_visual_hud,
    resolve_som_action,
)

VISION_PATCH_DIM: int = 256
_STEP_RE = re.compile(r"t(\d+)_s(\d+)")


def extract_pure_vision_descriptor(
    image_rgb: np.ndarray,
    *,
    dim: int = VISION_PATCH_DIM,
) -> list[float]:
    arr = decode_rgb_frame(image_rgb, target_size=(160, 90)).astype(np.float32) / 255.0
    gh, gw = 6, 8
    h, w, _ = arr.shape
    bh, bw = h // gh, w // gw
    crop = arr[: bh * gh, : bw * gw]
    blocks = crop.reshape(gh, bh, gw, bw, 3)
    rgb_mean = blocks.mean(axis=(1, 3))
    rgb_std = blocks.std(axis=(1, 3))
    gx = np.abs(np.diff(crop, axis=1, prepend=crop[:, :1, :])).mean(axis=-1)
    gy = np.abs(np.diff(crop, axis=0, prepend=crop[:1, :, :])).mean(axis=-1)
    edge = (gx + gy).reshape(gh, bh, gw, bw).mean(axis=(1, 3))

    feat = np.concatenate(
        [
            rgb_mean.reshape(-1),
            rgb_std[..., 0].reshape(-1),
            edge.reshape(-1),
        ],
        axis=0,
    )
    if len(feat) < dim:
        extra_zones = [
            arr[24:40, 32:128].mean(axis=(0, 1)),
            arr[43:58, 32:128].mean(axis=(0, 1)),
            arr[78:90, 45:105].mean(axis=(0, 1)),
            arr[80:86, 104:138].mean(axis=(0, 1)),
            arr[10:23, 58:78].mean(axis=(0, 1)),
            arr[36:46, 126:144].mean(axis=(0, 1)),
        ]
        z_vec = np.concatenate(extra_zones, axis=0)
        pad = np.zeros(dim - len(feat), dtype=np.float32)
        n_copy = min(len(pad), len(z_vec))
        pad[:n_copy] = z_vec[:n_copy]
        feat = np.concatenate([feat, pad], axis=0)
    feat = feat[:dim]
    norm = float(np.linalg.norm(feat))
    if norm > 1e-6:
        feat = feat / norm * math.sqrt(float(dim))
    return [round(float(x), 5) for x in feat.tolist()]


def compute_visual_state_changed(
    rgb_t: np.ndarray,
    rgb_next: np.ndarray,
    hud_t: VisualHudState,
    hud_next: VisualHudState,
    *,
    pixel_threshold: float = 0.042,
) -> tuple[bool, float]:
    a = decode_rgb_frame(rgb_t, target_size=(160, 90)).astype(np.float32) / 255.0
    b = decode_rgb_frame(rgb_next, target_size=(160, 90)).astype(np.float32) / 255.0
    board_a = a[22:88, 28:138]
    board_b = b[22:88, 28:138]
    diff = float(np.abs(board_a - board_b).mean())

    hud_changed = (
        hud_t.phase != hud_next.phase
        or hud_t.shop_count != hud_next.shop_count
        or hud_t.board_count != hud_next.board_count
        or hud_t.hand_count != hud_next.hand_count
        or (
            hud_t.gold_cur is not None
            and hud_next.gold_cur is not None
            and hud_t.gold_cur != hud_next.gold_cur
        )
        or (
            hud_t.tavern_tier is not None
            and hud_next.tavern_tier is not None
            and hud_t.tavern_tier != hud_next.tavern_tier
        )
    )
    return bool(diff >= pixel_threshold or hud_changed), diff


def parse_visual_action_from_record(record: dict[str, Any]) -> VisualAction:
    act = record.get("action")
    if isinstance(act, dict):
        vis_str = act.get("visual_action")
        if isinstance(vis_str, str) and vis_str.strip():
            parsed = parse_vision_action(f"<action>{vis_str.strip()}</action>")
            if parsed.valid and parsed.action is not None:
                return parsed.action
        atype = str(act.get("type") or act.get("op") or "").strip().upper()
        label = str(act.get("label") or "")
        params = act.get("params") if isinstance(act.get("params"), dict) else None
        if atype:
            mapped = legal_action_to_vision_action(atype, label, params)
            if mapped is not None:
                return mapped
    raw_resp = record.get("raw_response")
    if isinstance(raw_resp, str) and raw_resp.strip():
        parsed = parse_vision_action(raw_resp)
        if parsed.valid and parsed.action is not None:
            return parsed.action
    return VisualAction(op="WAIT", args=(), label="WAIT", raw="WAIT")


def action_to_jepa_dict(
    action: VisualAction,
    som: SomDetectionResult,
) -> dict[str, Any]:
    geom = BoardGeometry(width=1.0, height=1.0)
    cmds = resolve_som_action(action, som, geom)
    x1, y1, x2, y2 = 0.5, 0.5, 0.5, 0.5
    is_drag = False
    if cmds:
        cmd = cmds[0]
        x1 = max(0.0, min(1.0, float(cmd.x1)))
        y1 = max(0.0, min(1.0, float(cmd.y1)))
        if cmd.kind == "drag" and cmd.x2 is not None and cmd.y2 is not None:
            x2 = max(0.0, min(1.0, float(cmd.x2)))
            y2 = max(0.0, min(1.0, float(cmd.y2)))
            is_drag = True
        else:
            x2, y2 = x1, y1
    slot_idx = (
        int(action.args[0]) if action.args and isinstance(action.args[0], int) else -1
    )
    target_idx = (
        int(action.args[1])
        if len(action.args) >= 2 and isinstance(action.args[1], int)
        else -1
    )
    return {
        "op": action.op.upper(),
        "slot_index": slot_idx,
        "target_slot_index": target_idx,
        "x1": round(x1, 4),
        "y1": round(y1, 4),
        "x2": round(x2, 4),
        "y2": round(y2, 4),
        "is_drag": is_drag,
        "label": action.canonical_str(),
    }


def sample_negative_action(
    pos: VisualAction,
    som: SomDetectionResult,
    rng: random.Random,
) -> dict[str, Any]:
    pool: list[VisualAction] = [
        VisualAction(op="WAIT", label="WAIT"),
        VisualAction(op="END_TURN", label="END_TURN"),
        VisualAction(op="REFRESH", label="REFRESH"),
        VisualAction(op="UPGRADE", label="UPGRADE"),
        VisualAction(op="FREEZE", label="FREEZE"),
    ]
    if som.shop:
        pool.append(VisualAction(op="BUY", args=(rng.randrange(len(som.shop)),)))
    if som.board:
        pool.append(VisualAction(op="SELL", args=(rng.randrange(len(som.board)),)))
    if som.hand:
        pool.append(VisualAction(op="PLAY", args=(rng.randrange(len(som.hand)),)))
    filtered = [a for a in pool if a.canonical_str() != pos.canonical_str()]
    chosen = rng.choice(filtered) if filtered else VisualAction(op="WAIT")
    return action_to_jepa_dict(chosen, som)


def _match_split_is_val(match_id: str, val_ratio: float) -> bool:
    digest = hashlib.sha256(match_id.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big") / float(1 << 32)
    return val < val_ratio


def _load_match_frames(
    dataset_roots: list[Path],
) -> dict[str, list[tuple[int, int, Path, VisualAction]]]:
    by_match: dict[str, list[tuple[int, int, Path, VisualAction]]] = {}
    seen_paths: set[str] = set()
    for root in dataset_roots:
        turns_file = root / "sft_turns.jsonl"
        if not turns_file.is_file():
            continue
        with turns_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                imgs = rec.get("images") or []
                if not imgs:
                    continue
                img_path = Path(imgs[0])
                if not img_path.is_absolute():
                    img_path = root / img_path
                if not img_path.is_file():
                    continue
                key = str(img_path.resolve())
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                match_id = str(rec.get("match_id") or img_path.parent.name)
                m = _STEP_RE.search(img_path.name)
                turn_idx = int(m.group(1)) if m else 0
                step_idx = int(m.group(2)) if m else int(rec.get("step_in_match") or 0)
                vis_act = parse_visual_action_from_record(rec)
                by_match.setdefault(match_id, []).append(
                    (turn_idx, step_idx, img_path, vis_act)
                )
    for match_id, items in by_match.items():
        items.sort(key=lambda x: (x[0], x[1], x[2].name))
    return by_match


def build_pure_vision_transitions(
    dataset_roots: list[Path],
    out_dir: Path,
    *,
    val_ratio: float = 0.20,
    max_matches: int = 0,
    max_transitions: int = 0,
    enable_ocr: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    by_match = _load_match_frames(dataset_roots)
    match_ids = sorted(by_match.keys())
    if max_matches > 0:
        match_ids = match_ids[:max_matches]

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    train_matches: set[str] = set()
    val_matches: set[str] = set()

    _ = VisualFrontend(
        width=VISUAL_FRONTEND_WIDTH,
        height=VISUAL_FRONTEND_HEIGHT,
        enable_ocr=enable_ocr,
    )

    total_written = 0
    for match_id in match_ids:
        steps = by_match[match_id]
        if len(steps) < 2:
            continue
        is_val = _match_split_is_val(match_id, val_ratio)

        frames_data: list[
            tuple[
                int,
                np.ndarray,
                SomDetectionResult,
                VisualHudState,
                list[float],
                list[float],
                VisualAction,
            ]
        ] = []
        for turn_i, _step_i, img_path, vis_act in steps:
            try:
                with Image.open(img_path) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            except Exception:
                continue
            som = detect_som_slots(rgb)
            hud = extract_visual_hud(rgb, som=som, enable_ocr=enable_ocr)
            vis_desc = extract_pure_vision_descriptor(rgb, dim=VISION_PATCH_DIM)
            hud_vec = list(build_visual_feature_vector(som, hud))
            frames_data.append((turn_i, rgb, som, hud, vis_desc, hud_vec, vis_act))

        if len(frames_data) < 2:
            continue

        visual_turns = 1
        for k in range(1, len(frames_data)):
            prev_h = frames_data[k - 1][3]
            cur_h = frames_data[k][3]
            if (prev_h.phase == "COMBAT" and cur_h.phase == "RECRUIT") or (
                prev_h.gold_max is not None
                and cur_h.gold_max is not None
                and cur_h.gold_max > prev_h.gold_max
            ):
                visual_turns += 1
        survival_norm = min(1.0, max(0.0, float(visual_turns) / 12.0))

        for k in range(len(frames_data) - 1):
            turn_t, rgb_t, som_t, hud_t, v_t, h_t, act_t = frames_data[k]
            turn_n, rgb_n, _som_n, hud_n, v_n, h_n, _act_n = frames_data[k + 1]
            if turn_t != turn_n and act_t.op.upper() not in ("END_TURN", "PICK_HERO"):
                continue
            changed, _diff = compute_visual_state_changed(rgb_t, rgb_n, hud_t, hud_n)

            board_gain = float(hud_n.board_count - hud_t.board_count)
            tier_gain = (
                float(hud_n.tavern_tier - hud_t.tavern_tier)
                if (hud_t.tavern_tier is not None and hud_n.tavern_tier is not None)
                else 0.0
            )
            gold_spent = (
                float(max(0, hud_t.gold_cur - hud_n.gold_cur))
                if (hud_t.gold_cur is not None and hud_n.gold_cur is not None)
                else 0.0
            )
            tempo_pos = (
                board_gain > 0.0
                or tier_gain > 0.0
                or gold_spent >= 2.0
                or (
                    changed
                    and act_t.op.upper() in ("BUY", "PLAY", "UPGRADE", "DISCOVER")
                )
            )
            hp_t = hud_t.effective_hp()
            hp_n = hud_n.effective_hp()
            if hp_t is not None and hp_n is not None:
                hp_delta = max(-1.0, min(1.0, float(hp_n - hp_t) / 20.0))
            else:
                hp_delta = max(-1.0, min(1.0, 0.15 * board_gain + 0.25 * tier_gain))

            row = {
                "match_id": match_id,
                "vision_t": v_t,
                "hud_t": h_t,
                "action": action_to_jepa_dict(act_t, som_t),
                "vision_next": v_n,
                "hud_next": h_n,
                "state_changed": bool(changed),
                "placement_norm": round(survival_norm, 5),
                "combat_win": 1.0 if tempo_pos else 0.0,
                "hp_delta": round(hp_delta, 5),
                "negative_action": sample_negative_action(act_t, som_t, rng),
            }
            if is_val:
                val_rows.append(row)
                val_matches.add(match_id)
            else:
                train_rows.append(row)
                train_matches.add(match_id)
            total_written += 1
            if max_transitions > 0 and total_written >= max_transitions:
                break
        if max_transitions > 0 and total_written >= max_transitions:
            break

    if not val_rows and len(train_rows) >= 2:
        last_m = sorted(train_matches)[-1]
        moved = [r for r in train_rows if r["match_id"] == last_m]
        keep = [r for r in train_rows if r["match_id"] != last_m]
        if keep and moved:
            train_rows = keep
            val_rows = moved
            train_matches.discard(last_m)
            val_matches.add(last_m)

    assert train_matches.isdisjoint(val_matches)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_transitions.jsonl"
    val_path = out_dir / "val_transitions.jsonl"
    with train_path.open("w", encoding="utf-8") as ft:
        for row in train_rows:
            ft.write(json.dumps(row) + "\n")
    with val_path.open("w", encoding="utf-8") as fv:
        for row in val_rows:
            fv.write(json.dumps(row) + "\n")

    train_changed = sum(1 for r in train_rows if r["state_changed"])
    val_changed = sum(1 for r in val_rows if r["state_changed"])
    summary = {
        "pure_vision_zero_powerlog": True,
        "vision_dim": VISION_PATCH_DIM,
        "hud_dim": 64,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_matches": len(train_matches),
        "val_matches": len(val_matches),
        "match_disjoint": train_matches.isdisjoint(val_matches),
        "train_state_changed_rate": round(train_changed / max(1, len(train_rows)), 4),
        "val_state_changed_rate": round(val_changed / max(1, len(val_rows)), 4),
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build pure-vision JEPA transitions JSONL (zero Power.log)"
    )
    parser.add_argument(
        "--dataset-dir",
        action="append",
        required=True,
        help="Input sft-dataset directory containing images/ and sft_turns.jsonl",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for match-disjoint train/val JSONL",
    )
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--max-matches", type=int, default=0)
    parser.add_argument("--max-transitions", type=int, default=0)
    parser.add_argument("--enable-ocr", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    roots = [Path(p).resolve() for p in args.dataset_dir]
    summary = build_pure_vision_transitions(
        roots,
        Path(args.out).resolve(),
        val_ratio=float(args.val_ratio),
        max_matches=int(args.max_matches),
        max_transitions=int(args.max_transitions),
        enable_ocr=bool(args.enable_ocr),
        seed=int(args.seed),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
