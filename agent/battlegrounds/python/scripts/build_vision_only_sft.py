#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.relabel_bg_teacher import extract_teacher_reasoning
from skydive.dataset import read_jsonl_records
from skydive.harness import VisualFramePacer
from skydive.plugin import VisualAction
from skydive.vision_policy import (
    VISION_ONLY_SYSTEM_PROMPT,
    build_vision_only_prompt,
    find_power_log_leakage,
    legal_action_to_vision_action,
)

logger = logging.getLogger(__name__)

DEFAULT_TRAIN_SFT = Path(
    "/Volumes/workspace/bg-rl-live/v03-exp/sft-relabel/train_sft.jsonl"
)
DEFAULT_TEACHER_LIVE = Path(
    "/Volumes/workspace/bg-rl-live/v03-exp/teacher-live/sft-dataset/sft_turns.jsonl"
)
DEFAULT_OPD_CORRECTIONS = Path(
    "/Volumes/workspace/bg-rl-live/v03-exp/opd/opd_corrections.jsonl"
)
DEFAULT_VAL_REPLAY = Path(
    "/Volumes/workspace/bg-rl-live/v03-exp/sft-relabel/val_replay.jsonl"
)
DEFAULT_OUT_DIR = Path("/Volumes/workspace/bg-rl-live/v03-exp/vision-only")
DEFAULT_IMAGE_ROOTS: tuple[Path, ...] = (
    Path("/Volumes/workspace/bg-rl-live/sft-dataset"),
    Path("/Volumes/workspace/bg-rl-live/v03-exp/teacher-live/sft-dataset"),
    Path("/Volumes/workspace/bg-rl-live/v03-exp/sft-relabel"),
)

_ACTION_ID_RE = re.compile(r"<action>\s*(-?\d+)\s*</action>", re.IGNORECASE)
_ACTION_LINE_RE = re.compile(r"^\[(\d+)\]\s+(.*)$")
_PHASE_HDR_RE = re.compile(r"\[([a-z_]+)\]", re.IGNORECASE)


@dataclass(frozen=True)
class TranslatedTurn:
    record_id: str
    source: str
    match_id: str
    turn: int
    step_in_match: int
    placement: int | None
    phase: str
    image_abs: Path
    visual_action: VisualAction
    think_text: str
    teacher_action_id: int | None
    teacher_action_type: str
    teacher_action_label: str
    teacher_model: str | None
    legal_actions: list[dict[str, Any]]
    board_state: dict[str, Any]
    orig_index: int


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    atomic_write_text(path, payload)


def parse_actions_table(user_text: str) -> dict[int, tuple[str, str]]:
    table: dict[int, tuple[str, str]] = {}
    in_actions = False
    for raw_line in (user_text or "").splitlines():
        line = raw_line.strip()
        if line == "Actions:":
            in_actions = True
            continue
        if not in_actions:
            continue
        m = _ACTION_LINE_RE.match(line)
        if not m:
            continue
        aid = int(m.group(1))
        label = m.group(2).strip()
        verb = label.split()[0].upper() if label else ""
        if verb == "UNFREEZE":
            verb = "FREEZE"
        table[aid] = (verb, label)
    return table


def extract_user_and_assistant_text(
    row: Mapping[str, Any],
) -> tuple[str, str]:
    user_text = ""
    assistant_text = ""
    for msg in row.get("messages") or ():
        if not isinstance(msg, Mapping):
            continue
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            if isinstance(content, str):
                user_text = content
            elif isinstance(content, list):
                parts = [
                    str(b.get("text") or "")
                    for b in content
                    if isinstance(b, Mapping) and b.get("type") == "text"
                ]
                user_text = "\n".join(parts)
        elif role == "assistant":
            assistant_text = str(content or "")
    if not assistant_text and isinstance(row.get("raw_response"), str):
        assistant_text = str(row["raw_response"])
    return user_text, assistant_text


def resolve_existing_image(
    row: Mapping[str, Any],
    search_roots: Sequence[Path],
) -> Path | None:
    candidates: list[str] = []
    for img in row.get("images") or ():
        if img:
            candidates.append(str(img))
    for msg in row.get("messages") or ():
        if isinstance(msg, Mapping) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, Mapping) and block.get("type") == "image":
                        if block.get("image"):
                            candidates.append(str(block["image"]))

    for raw in candidates:
        p = Path(raw)
        if p.is_absolute():
            if p.is_file():
                return p.resolve()
            continue
        for root in search_roots:
            resolved = (root / p).resolve()
            if resolved.is_file():
                return resolved
    return None


def infer_phase(row: Mapping[str, Any], user_text: str) -> str:
    raw_phase = row.get("phase")
    if isinstance(raw_phase, str) and raw_phase.strip():
        return raw_phase.strip().lower()
    board_state = row.get("board_state")
    if isinstance(board_state, Mapping) and board_state.get("phase"):
        return str(board_state["phase"]).strip().lower()
    first_line = (user_text or "").splitlines()[0] if user_text else ""
    m = _PHASE_HDR_RE.search(first_line)
    if m:
        return m.group(1).strip().lower()
    return "recruiting"


def translate_record(
    row: Mapping[str, Any],
    *,
    source: str,
    search_roots: Sequence[Path],
    orig_index: int = 0,
    max_placement: int | None = None,
) -> tuple[TranslatedTurn | None, str | None]:
    if row.get("valid_action") is False:
        return None, "invalid_action"

    placement_raw = row.get("placement")
    placement: int | None = None
    if placement_raw is not None and not isinstance(placement_raw, bool):
        try:
            placement = int(placement_raw)
        except (TypeError, ValueError):
            placement = None

    if max_placement is not None:
        if placement is None or placement > max_placement:
            return None, "filtered_placement"

    image_abs = resolve_existing_image(row, search_roots)
    if image_abs is None:
        return None, "missing_image"

    user_text, assistant_text = extract_user_and_assistant_text(row)
    phase = infer_phase(row, user_text)

    action_id: int | None = None
    m_ids = _ACTION_ID_RE.findall(assistant_text)
    if m_ids:
        action_id = int(m_ids[-1])
    elif row.get("teacher_action_id") is not None:
        action_id = int(row["teacher_action_id"])
    elif isinstance(row.get("action"), Mapping) and row["action"].get("id") is not None:
        action_id = int(row["action"]["id"])

    if action_id is None:
        return None, "missing_action_id"

    atype = ""
    label = ""
    params: dict[str, Any] = {}

    raw_legal = row.get("legal_actions")
    legal_list: list[dict[str, Any]] = (
        [dict(item) for item in raw_legal if isinstance(item, Mapping)]
        if isinstance(raw_legal, list)
        else []
    )
    for item in legal_list:
        if item.get("id") is not None and int(item["id"]) == action_id:
            atype = str(item.get("type") or "")
            label = str(item.get("label") or "")
            if isinstance(item.get("params"), Mapping):
                params = dict(item["params"])
            break

    if not atype and isinstance(row.get("action"), Mapping):
        act_obj = row["action"]
        if act_obj.get("id") is None or int(act_obj["id"]) == action_id:
            atype = str(act_obj.get("type") or "")
            label = str(act_obj.get("label") or "")
            if isinstance(act_obj.get("params"), Mapping):
                params = dict(act_obj["params"])

    if not atype:
        table = parse_actions_table(user_text)
        entry = table.get(action_id)
        if entry is not None:
            atype, label = entry

    if not atype:
        return None, "action_id_not_in_table"

    vis_action = legal_action_to_vision_action(atype, label, params, phase=phase)
    if vis_action is None:
        return None, "untranslatable_action"

    think = extract_teacher_reasoning(assistant_text)
    if not think and isinstance(row.get("think_text"), str):
        think = " ".join(str(row["think_text"]).split())
    if not think:
        think = (
            f"Inspecting the visible board state, {vis_action.canonical_str()} "
            "is the strongest play."
        )

    match_id = str(row.get("match_id") or "").strip()
    if not match_id:
        match_id = f"__orphan_{source}_{orig_index}"
    turn = int(row.get("turn") or 0)
    step_in_match = int(row.get("step_in_match") or orig_index)
    record_id = str(row.get("id") or f"{match_id}:t{turn}:s{step_in_match}")
    board_state = (
        dict(row["board_state"]) if isinstance(row.get("board_state"), Mapping) else {}
    )
    teacher_model = (
        str(row["teacher_model"])
        if row.get("teacher_model") is not None
        else (str(row["model_name"]) if row.get("model_name") is not None else None)
    )

    return (
        TranslatedTurn(
            record_id=record_id,
            source=source,
            match_id=match_id,
            turn=turn,
            step_in_match=step_in_match,
            placement=placement,
            phase=phase,
            image_abs=image_abs,
            visual_action=vis_action,
            think_text=think,
            teacher_action_id=action_id,
            teacher_action_type=vis_action.op,
            teacher_action_label=label or vis_action.canonical_str(),
            teacher_model=teacher_model,
            legal_actions=legal_list,
            board_state=board_state,
            orig_index=orig_index,
        ),
        None,
    )


def materialize_vision_rows(
    turns: Sequence[TranslatedTurn],
    *,
    history_window: int = 6,
    include_eval_fields: bool = False,
    compute_frame_diff: bool = True,
) -> list[dict[str, Any]]:
    by_match: dict[str, list[TranslatedTurn]] = defaultdict(list)
    for t in turns:
        by_match[t.match_id].append(t)

    rows: list[dict[str, Any]] = []
    for match_id in sorted(by_match.keys()):
        ordered = sorted(
            by_match[match_id],
            key=lambda item: (item.turn, item.step_in_match, item.orig_index),
        )
        history: list[str] = []
        pacer = VisualFramePacer() if compute_frame_diff else None
        for item in ordered:
            frame_changed: bool | None = None
            if pacer is not None:
                try:
                    sample = pacer.observe(item.image_abs.read_bytes())
                    frame_changed = sample.changed
                except Exception:
                    frame_changed = True
            recent_snapshot = history[-history_window:] if history_window > 0 else []
            prompt_msgs = build_vision_only_prompt(
                str(item.image_abs),
                action_history=recent_snapshot,
                frame_changed=frame_changed,
                history_window=history_window,
                system_prompt=VISION_ONLY_SYSTEM_PROMPT,
                image_format="dataset",
            )
            leaks = find_power_log_leakage(prompt_msgs)
            if leaks:
                raise RuntimeError(
                    f"Zero-leakage check failed for {item.record_id}: {leaks}"
                )

            assistant_content = (
                f"<think>{item.think_text}</think>\n"
                f"<action>{item.visual_action.canonical_str()}</action>"
            )
            row: dict[str, Any] = {
                "id": item.record_id,
                "source": item.source,
                "policy_mode": "vision-only",
                "match_id": item.match_id,
                "turn": item.turn,
                "step_in_match": item.step_in_match,
                "placement": item.placement,
                "phase": item.phase,
                "action_history": list(recent_snapshot),
                "frame_changed": frame_changed,
                "teacher_visual_action": item.visual_action.canonical_str(),
                "teacher_action_type": item.teacher_action_type,
                "images": [str(item.image_abs)],
                "messages": [
                    *prompt_msgs,
                    {"role": "assistant", "content": assistant_content},
                ],
            }
            if item.teacher_model is not None:
                row["teacher_model"] = item.teacher_model
            if include_eval_fields:
                row["teacher_action_id"] = item.teacher_action_id
                row["teacher_action_label"] = item.teacher_action_label
                row["legal_actions"] = item.legal_actions
                row["board_state"] = item.board_state
            rows.append(row)
            history.append(item.visual_action.canonical_str())
    return rows


def build_vision_only_datasets(
    *,
    train_sources: Sequence[tuple[str, Path, int | None]],
    val_source: Path,
    out_dir: Path,
    image_roots: Sequence[Path] = DEFAULT_IMAGE_ROOTS,
    history_window: int = 6,
    compute_frame_diff: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    extra_roots = list(image_roots)

    val_search_roots = [val_source.parent, *extra_roots]
    val_raw = read_jsonl_records(val_source) if val_source.is_file() else []
    val_turns: list[TranslatedTurn] = []
    val_drop_reasons: Counter[str] = Counter()
    for idx, rec in enumerate(val_raw):
        translated, drop_reason = translate_record(
            rec,
            source="val_replay",
            search_roots=val_search_roots,
            orig_index=idx,
            max_placement=None,
        )
        if translated is None:
            val_drop_reasons[drop_reason or "unknown"] += 1
        else:
            val_turns.append(translated)

    val_match_ids = {t.match_id for t in val_turns}
    for rec in val_raw:
        mid = rec.get("match_id")
        if mid is not None and str(mid).strip():
            val_match_ids.add(str(mid).strip())

    source_stats: dict[str, dict[str, Any]] = {}
    train_by_key: dict[tuple[str, int, int], TranslatedTurn] = {}
    overlap_excluded_rows = 0

    for source_name, path, max_placement in train_sources:
        raw_rows = read_jsonl_records(path) if path.is_file() else []
        roots = [path.parent, *extra_roots]
        converted = 0
        dedup_replaced = 0
        excluded_val = 0
        drops: Counter[str] = Counter()

        for idx, rec in enumerate(raw_rows):
            mid = str(rec.get("match_id") or "").strip()
            if mid and mid in val_match_ids:
                excluded_val += 1
                overlap_excluded_rows += 1
                continue
            translated, drop_reason = translate_record(
                rec,
                source=source_name,
                search_roots=roots,
                orig_index=idx,
                max_placement=max_placement,
            )
            if translated is None:
                drops[drop_reason or "unknown"] += 1
                continue
            key = (translated.match_id, translated.turn, translated.step_in_match)
            if key in train_by_key:
                dedup_replaced += 1
            train_by_key[key] = translated
            converted += 1

        eligible = max(
            0, len(raw_rows) - drops.get("filtered_placement", 0) - excluded_val
        )
        source_stats[source_name] = {
            "path": str(path),
            "input_rows": len(raw_rows),
            "eligible_rows": eligible,
            "converted_rows": converted,
            "conversion_coverage_pct": round(
                100.0 * converted / max(1, eligible), 2
            ),
            "excluded_val_overlap": excluded_val,
            "dedup_overwrites": dedup_replaced,
            "drop_reasons": dict(drops),
        }

    train_turns = list(train_by_key.values())
    train_rows = materialize_vision_rows(
        train_turns,
        history_window=history_window,
        include_eval_fields=False,
        compute_frame_diff=compute_frame_diff,
    )
    rng = random.Random(seed)
    rng.shuffle(train_rows)

    val_rows = materialize_vision_rows(
        val_turns,
        history_window=history_window,
        include_eval_fields=True,
        compute_frame_diff=compute_frame_diff,
    )

    train_mids = {str(r["match_id"]) for r in train_rows}
    final_val_mids = {str(r["match_id"]) for r in val_rows}
    overlap_mids = train_mids & final_val_mids
    if overlap_mids:
        raise RuntimeError(
            f"Train/val match_id overlap detected: {sorted(overlap_mids)[:5]}"
        )

    missing_images = 0
    leakage_violations = 0
    for row in (*train_rows, *val_rows):
        imgs = row.get("images") or []
        if not imgs:
            missing_images += 1
        else:
            p = Path(imgs[0])
            if not p.is_absolute() or not p.is_file():
                missing_images += 1
        prompt_only = [
            m for m in row.get("messages") or [] if m.get("role") != "assistant"
        ]
        if find_power_log_leakage(prompt_only):
            leakage_violations += 1

    if missing_images > 0:
        raise RuntimeError(f"Found {missing_images} rows with missing/non-abs images")
    if leakage_violations > 0:
        raise RuntimeError(
            f"Found {leakage_violations} rows with Power.log text leakage"
        )

    train_out = out_dir / "train_vision_sft.jsonl"
    val_out = out_dir / "val_vision_replay.jsonl"
    summary_out = out_dir / "summary.json"
    atomic_write_jsonl(train_out, train_rows)
    atomic_write_jsonl(val_out, val_rows)

    train_action_dist = Counter(str(r["teacher_action_type"]) for r in train_rows)
    val_action_dist = Counter(str(r["teacher_action_type"]) for r in val_rows)
    train_source_dist = Counter(str(r["source"]) for r in train_rows)

    summary: dict[str, Any] = {
        "milestone": "v0.3-m3-phase1",
        "policy_mode": "vision-only",
        "history_window": history_window,
        "outputs": {
            "train_vision_sft": str(train_out),
            "val_vision_replay": str(val_out),
            "summary": str(summary_out),
        },
        "train": {
            "rows": len(train_rows),
            "unique_matches": len(train_mids),
            "by_source": dict(train_source_dist.most_common()),
            "action_type_distribution": dict(train_action_dist.most_common()),
            "sources": source_stats,
        },
        "val": {
            "path": str(val_source),
            "input_rows": len(val_raw),
            "rows": len(val_rows),
            "conversion_coverage_pct": round(
                100.0 * len(val_rows) / max(1, len(val_raw)), 2
            ),
            "unique_matches": len(final_val_mids),
            "drop_reasons": dict(val_drop_reasons),
            "action_type_distribution": dict(val_action_dist.most_common()),
        },
        "integrity": {
            "train_val_match_id_overlap": len(overlap_mids),
            "excluded_val_overlap_train_rows": overlap_excluded_rows,
            "missing_or_relative_images": missing_images,
            "power_log_leakage_violations": leakage_violations,
        },
    }
    atomic_write_text(
        summary_out, json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert privileged Hearthstone Battlegrounds trajectories into "
            "zero-Power.log vision-only SFT and held-out eval JSONL datasets."
        )
    )
    parser.add_argument(
        "--train-sft-jsonl",
        type=Path,
        default=DEFAULT_TRAIN_SFT,
        help="Verified relabeled multimodal train_sft.jsonl",
    )
    parser.add_argument(
        "--teacher-live-jsonl",
        type=Path,
        default=DEFAULT_TEACHER_LIVE,
        help="Live Teacher sft_turns.jsonl (filtered to Top-4 by default)",
    )
    parser.add_argument(
        "--teacher-live-max-placement",
        type=int,
        default=4,
        help="Maximum placement kept from --teacher-live-jsonl (default: 4)",
    )
    parser.add_argument(
        "--opd-jsonl",
        type=Path,
        default=DEFAULT_OPD_CORRECTIONS,
        help="Verified OPD/DAgger corrections JSONL",
    )
    parser.add_argument(
        "--val-replay-jsonl",
        type=Path,
        default=DEFAULT_VAL_REPLAY,
        help="Held-out val_replay.jsonl for apples-to-apples ablation",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=(
            "Output directory for train_vision_sft.jsonl, "
            "val_vision_replay.jsonl, summary.json"
        ),
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        action="append",
        default=[],
        help=(
            "Additional root directory for resolving relative image paths "
            "(repeatable)"
        ),
    )
    parser.add_argument("--history-window", type=int, default=6)
    parser.add_argument(
        "--no-frame-diff",
        action="store_true",
        default=False,
        help="Skip computing pixel diff between consecutive frames of each match",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    train_sources: list[tuple[str, Path, int | None]] = [
        ("teacher_live_top4", args.teacher_live_jsonl, args.teacher_live_max_placement),
        ("sft_relabel", args.train_sft_jsonl, None),
        ("opd_corrections", args.opd_jsonl, None),
    ]
    roots = [*args.image_root, *DEFAULT_IMAGE_ROOTS]
    summary = build_vision_only_datasets(
        train_sources=train_sources,
        val_source=args.val_replay_jsonl,
        out_dir=args.out_dir,
        image_roots=roots,
        history_window=args.history_window,
        compute_frame_diff=not args.no_frame_diff,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
