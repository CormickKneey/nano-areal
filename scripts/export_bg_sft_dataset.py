#!/usr/bin/env python3
"""Inspect and export Battlegrounds multimodal SFT datasets.

Supports:
  - Dataset statistics (`--stats`): match count, Top-4 count/rate, total turns,
    valid action rate, image count, policy version distribution, and disk size.
  - Crash recovery (`--include-incomplete`): recovers unfinalized turns from
    `episodes_live/*.jsonl` without duplicating finalized matches.
  - Quality filtering (`--max-placement`, `--min-reward`, `--valid-only`).
  - Match-level train/val splitting (`--val-ratio`) so turns from the same match
    never leak across splits.
  - Export formats (`--format openai|sharegpt|trl`) + `dataset_info.json`
    compatible with LLaMA-Factory and HuggingFace `datasets`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from nano_areal.battlegrounds.dataset import read_jsonl_records

VALID_FORMATS = ("openai", "sharegpt", "trl")
_VERSION_SORT_RE = re.compile(r"^v?(\d+)$", re.IGNORECASE)


def _version_sort_key(version: str) -> tuple[int, int, str]:
    m = _VERSION_SORT_RE.match(version.strip())
    if m:
        return (0, int(m.group(1)), version)
    return (1, 0, version)


def _format_bytes(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{int(num_bytes)} B"


def _compute_disk_usage(root: Path) -> tuple[int, int]:
    """Return `(total_bytes, image_files_count)` under `root`."""
    total_bytes = 0
    image_files = 0
    if not root.exists():
        return 0, 0
    images_root = root / "images"
    for dirpath, _dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        in_images = dp == images_root or images_root in dp.parents
        for fname in filenames:
            fpath = dp / fname
            try:
                total_bytes += fpath.stat().st_size
            except OSError:
                continue
            if in_images and fpath.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                image_files += 1
    return total_bytes, image_files


def load_dataset_turns(
    dataset_dir: Path | str,
    *,
    include_incomplete: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Load `sft_turns.jsonl` and optionally recover `episodes_live/*.jsonl`."""
    root = Path(dataset_dir)
    turns: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    finalized_match_ids: set[str] = set()

    for rec in read_jsonl_records(root / "sft_turns.jsonl"):
        rec_id = str(rec.get("id") or "")
        if rec_id and rec_id in seen_ids:
            continue
        if rec_id:
            seen_ids.add(rec_id)
        mid = str(rec.get("match_id") or "")
        if mid:
            finalized_match_ids.add(mid)
        turns.append(rec)

    recovered = 0
    if include_incomplete:
        live_dir = root / "episodes_live"
        if live_dir.is_dir():
            for live_file in sorted(live_dir.glob("*.jsonl")):
                for rec in read_jsonl_records(live_file):
                    mid = str(rec.get("match_id") or "")
                    if mid and mid in finalized_match_ids:
                        continue
                    rec_id = str(rec.get("id") or "")
                    if rec_id and rec_id in seen_ids:
                        continue
                    if rec_id:
                        seen_ids.add(rec_id)
                    cleaned = dict(rec)
                    cleaned.pop("_response_id", None)
                    turns.append(cleaned)
                    recovered += 1

    return turns, recovered


def compute_dataset_stats(
    dataset_dir: Path | str,
    *,
    include_incomplete: bool = False,
) -> dict[str, Any]:
    """Compute comprehensive statistics for a Battlegrounds SFT dataset directory."""
    root = Path(dataset_dir)
    episodes = read_jsonl_records(root / "episodes.jsonl")
    finalized_match_ids = {
        str(ep.get("match_id") or "") for ep in episodes if ep.get("match_id")
    }

    turns, recovered_turns = load_dataset_turns(
        root, include_incomplete=include_incomplete
    )
    for rec in turns:
        if rec.get("placement") is not None and rec.get("match_id"):
            finalized_match_ids.add(str(rec["match_id"]))

    # Count incomplete live match files not already finalized
    live_dir = root / "episodes_live"
    incomplete_match_ids: set[str] = set()
    if live_dir.is_dir():
        for live_file in sorted(live_dir.glob("*.jsonl")):
            live_recs = read_jsonl_records(live_file)
            if not live_recs:
                continue
            mid = str(live_recs[0].get("match_id") or live_file.stem)
            if mid not in finalized_match_ids:
                incomplete_match_ids.add(mid)

    matches_finalized = len(episodes)
    matches_incomplete = len(incomplete_match_ids)
    matches_total = (
        matches_finalized + matches_incomplete
        if include_incomplete
        else matches_finalized
    )

    matches_with_placement = 0
    top4_count = 0
    match_pv_counter: Counter[str] = Counter()
    for ep in episodes:
        pv = str(ep.get("policy_version") or "unknown")
        match_pv_counter[pv] += 1
        placement = ep.get("placement")
        if placement is not None:
            matches_with_placement += 1
            if ep.get("is_top4") is True or int(placement) <= 4:
                top4_count += 1

    top4_rate = (
        top4_count / matches_with_placement if matches_with_placement > 0 else 0.0
    )

    total_turns = len(turns)
    valid_actions_count = sum(1 for r in turns if r.get("valid_action") is True)
    valid_action_rate = valid_actions_count / total_turns if total_turns > 0 else 0.0
    multimodal_turns_count = sum(
        1 for r in turns if isinstance(r.get("images"), list) and len(r["images"]) > 0
    )

    pv_counter: Counter[str] = Counter(
        str(r.get("policy_version") or "unknown") for r in turns
    )
    policy_version_dist = {
        k: pv_counter[k] for k in sorted(pv_counter, key=_version_sort_key)
    }
    match_policy_version_dist = {
        k: match_pv_counter[k] for k in sorted(match_pv_counter, key=_version_sort_key)
    }

    disk_bytes, image_files_count = _compute_disk_usage(root)

    return {
        "dataset_dir": str(root),
        "matches_total": matches_total,
        "matches_finalized": matches_finalized,
        "matches_incomplete": matches_incomplete,
        "matches_with_placement": matches_with_placement,
        "top4_count": top4_count,
        "top4_rate": round(top4_rate, 6),
        "total_turns": total_turns,
        "recovered_incomplete_turns": recovered_turns,
        "valid_actions_count": valid_actions_count,
        "valid_action_rate": round(valid_action_rate, 6),
        "multimodal_turns_count": multimodal_turns_count,
        "image_files_count": image_files_count,
        "policy_version_distribution": policy_version_dist,
        "match_policy_version_distribution": match_policy_version_dist,
        "disk_size_bytes": disk_bytes,
        "disk_size_human": _format_bytes(disk_bytes),
    }


def format_stats_report(stats: dict[str, Any]) -> str:
    """Render a human-readable dataset statistics report."""
    lines = [
        f"Battlegrounds SFT Dataset Stats: {stats['dataset_dir']}",
        f"  Matches: {stats['matches_total']} "
        f"(finalized={stats['matches_finalized']}, "
        f"incomplete_live={stats['matches_incomplete']})",
        f"  Top-4:   {stats['top4_count']}/{stats['matches_with_placement']} "
        f"({stats['top4_rate'] * 100.0:.1f}%)",
        f"  Turns:   {stats['total_turns']} "
        f"(recovered_incomplete={stats['recovered_incomplete_turns']})",
        f"  Valid actions: {stats['valid_actions_count']}/{stats['total_turns']} "
        f"({stats['valid_action_rate'] * 100.0:.1f}%)",
        f"  Images:  {stats['image_files_count']} files on disk "
        f"({stats['multimodal_turns_count']} multimodal turns)",
        f"  Disk size: {stats['disk_size_human']} ({stats['disk_size_bytes']} bytes)",
    ]
    pv_dist = stats.get("policy_version_distribution") or {}
    if pv_dist:
        pv_str = ", ".join(f"{k}={v}" for k, v in pv_dist.items())
        lines.append(f"  Policy versions (turns): {pv_str}")
    else:
        lines.append("  Policy versions (turns): (none)")
    return "\n".join(lines)


def filter_turns(
    turns: list[dict[str, Any]],
    *,
    max_placement: int | None = None,
    min_reward: float | None = None,
    valid_only: bool = False,
) -> list[dict[str, Any]]:
    """Filter turn records by validity, match placement, and turn reward."""
    result: list[dict[str, Any]] = []
    for rec in turns:
        if valid_only and rec.get("valid_action") is not True:
            continue
        if max_placement is not None:
            placement = rec.get("placement")
            if placement is None or int(placement) > int(max_placement):
                continue
        if min_reward is not None:
            reward = rec.get("turn_reward")
            if reward is None or float(reward) < float(min_reward):
                continue
        result.append(rec)
    return result


def split_turns_by_match(
    turns: list[dict[str, Any]],
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split turns into `(train, val)` at match granularity so matches never leak."""
    if val_ratio < 0.0 or val_ratio >= 1.0:
        raise ValueError(f"--val-ratio must be in [0.0, 1.0), got {val_ratio}")

    by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(turns):
        mid = str(rec.get("match_id") or f"__orphan_{idx}")
        by_match[mid].append(rec)

    match_ids = sorted(by_match.keys())
    if val_ratio == 0.0 or len(match_ids) <= 1:
        ordered: list[dict[str, Any]] = []
        for mid in match_ids:
            ordered.extend(by_match[mid])
        return ordered, []

    rng = random.Random(seed)
    shuffled = list(match_ids)
    rng.shuffle(shuffled)

    val_count = int(round(len(shuffled) * val_ratio))
    val_count = max(1, min(val_count, len(shuffled) - 1))
    val_match_ids = set(shuffled[:val_count])

    train_turns: list[dict[str, Any]] = []
    val_turns: list[dict[str, Any]] = []
    for mid in match_ids:
        if mid in val_match_ids:
            val_turns.extend(by_match[mid])
        else:
            train_turns.extend(by_match[mid])
    return train_turns, val_turns


def _extract_prompt_parts(
    record: dict[str, Any],
) -> tuple[str, str, str, list[str]]:
    """Extract `(system_text, user_text, assistant_text, images)` from a turn record."""
    messages = record.get("messages") or []
    system_text = ""
    user_text = ""
    assistant_text = str(record.get("raw_response") or "")
    images = [str(p) for p in (record.get("images") or []) if p]

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "system" and isinstance(content, str):
            system_text = content
        elif role == "user":
            if isinstance(content, str):
                user_text = content
            elif isinstance(content, list):
                text_parts: list[str] = []
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text":
                        text_parts.append(str(block.get("text") or ""))
                    elif btype == "image" and not images and block.get("image"):
                        images.append(str(block["image"]))
                user_text = "\n".join(text_parts)
        elif role == "assistant":
            if isinstance(content, str):
                assistant_text = content
            elif isinstance(content, list):
                assistant_text = "\n".join(
                    str(b.get("text") or "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
    return system_text, user_text, assistant_text, images


def format_turn_record(
    record: dict[str, Any],
    *,
    fmt: str = "openai",
) -> dict[str, Any]:
    """Convert one recorded SFT turn into `openai`, `sharegpt`, or `trl` format."""
    if fmt not in VALID_FORMATS:
        raise ValueError(f"Unsupported format {fmt!r}; choose from {VALID_FORMATS}")

    system_text, user_text, assistant_text, images = _extract_prompt_parts(record)
    meta = {
        "id": record.get("id"),
        "match_id": record.get("match_id"),
        "turn": record.get("turn"),
        "step_in_match": record.get("step_in_match"),
        "policy_version": record.get("policy_version"),
        "placement": record.get("placement"),
        "is_top4": record.get("is_top4"),
        "turn_reward": record.get("turn_reward"),
        "match_final_reward": record.get("match_final_reward"),
        "valid_action": record.get("valid_action"),
    }

    if fmt == "openai":
        user_content: Any
        if images:
            user_content = [
                *({"type": "image", "image": img} for img in images),
                {"type": "text", "text": user_text},
            ]
        else:
            user_content = user_text
        return {
            **meta,
            "images": list(images),
            "messages": [
                {"role": "system", "content": system_text},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_text},
            ],
        }

    if fmt == "sharegpt":
        image_prefix = "".join("<image>\n" for _ in images)
        return {
            **meta,
            "system": system_text,
            "images": list(images),
            "conversations": [
                {"from": "human", "value": f"{image_prefix}{user_text}"},
                {"from": "gpt", "value": assistant_text},
            ],
        }

    # fmt == "trl" (HuggingFace TRL SFTTrainer multimodal convention)
    trl_user_content: list[dict[str, Any]] = [
        *({"type": "image"} for _ in images),
        {"type": "text", "text": user_text},
    ]
    return {
        **meta,
        "images": list(images),
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system_text}]},
            {"role": "user", "content": trl_user_content},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": assistant_text}],
            },
        ],
    }


def build_dataset_info(fmt: str) -> dict[str, Any]:
    """Build a LLaMA-Factory and HuggingFace `datasets` `dataset_info.json`."""
    if fmt == "sharegpt":
        base_entry: dict[str, Any] = {
            "formatting": "sharegpt",
            "columns": {
                "messages": "conversations",
                "system": "system",
                "images": "images",
            },
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
            },
        }
    else:
        base_entry = {
            "formatting": "openai",
            "columns": {
                "messages": "messages",
                "images": "images",
            },
        }

    return {
        "battlegrounds_sft_train": {
            "file_name": "train.jsonl",
            **base_entry,
        },
        "battlegrounds_sft_val": {
            "file_name": "val.jsonl",
            **base_entry,
        },
    }


def _write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
    tmp.replace(path)


def export_dataset(
    *,
    dataset_dir: Path | str,
    output_dir: Path | str,
    fmt: str = "openai",
    include_incomplete: bool = False,
    max_placement: int | None = None,
    min_reward: float | None = None,
    valid_only: bool = False,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Load, filter, match-split, format, and write SFT JSONL + dataset_info.json."""
    turns, recovered = load_dataset_turns(
        dataset_dir, include_incomplete=include_incomplete
    )
    filtered = filter_turns(
        turns,
        max_placement=max_placement,
        min_reward=min_reward,
        valid_only=valid_only,
    )
    train_raw, val_raw = split_turns_by_match(
        filtered, val_ratio=val_ratio, seed=seed
    )
    train_formatted = [format_turn_record(r, fmt=fmt) for r in train_raw]
    val_formatted = [format_turn_record(r, fmt=fmt) for r in val_raw]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.jsonl"
    val_path = out / "val.jsonl"
    info_path = out / "dataset_info.json"

    _write_jsonl_atomic(train_path, train_formatted)
    _write_jsonl_atomic(val_path, val_formatted)

    dataset_info = build_dataset_info(fmt)
    tmp_info = info_path.with_name(f".{info_path.name}.tmp")
    tmp_info.write_text(
        json.dumps(dataset_info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_info.replace(info_path)

    train_matches = {
        str(r.get("match_id") or "") for r in train_raw if r.get("match_id")
    }
    val_matches = {str(r.get("match_id") or "") for r in val_raw if r.get("match_id")}
    return {
        "dataset_dir": str(Path(dataset_dir)),
        "output_dir": str(out),
        "format": fmt,
        "total_loaded_turns": len(turns),
        "recovered_incomplete_turns": recovered,
        "filtered_turns": len(filtered),
        "train_turns": len(train_formatted),
        "val_turns": len(val_formatted),
        "train_matches": len(train_matches),
        "val_matches": len(val_matches),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "dataset_info_path": str(info_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("artifacts/battlegrounds/sft_dataset"),
        help="Path to recorded Battlegrounds SFT dataset directory",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        default=False,
        help="Print dataset statistics report",
    )
    parser.add_argument(
        "--include-incomplete",
        action="store_true",
        default=False,
        help="Recover unfinalized turns from episodes_live/*.jsonl",
    )
    parser.add_argument(
        "--max-placement",
        type=int,
        default=None,
        help=(
            "Keep only turns from matches finishing at or better than this placement "
            "(e.g. 4 for Top-4)"
        ),
    )
    parser.add_argument(
        "--min-reward",
        type=float,
        default=None,
        help="Keep only turns with turn_reward >= this threshold",
    )
    parser.add_argument(
        "--valid-only",
        action="store_true",
        default=False,
        help="Keep only turns where the model emitted a valid legal action",
    )
    parser.add_argument(
        "--format",
        choices=VALID_FORMATS,
        default="openai",
        help="Export record format (openai, sharegpt, trl)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help=(
            "Fraction of matches reserved for validation split "
            "(match-level, default 0.1)"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic match-level train/val split",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for train.jsonl, val.jsonl, and dataset_info.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.stats and args.output_dir is None:
        args.stats = True

    if args.stats:
        stats = compute_dataset_stats(
            args.dataset_dir,
            include_incomplete=args.include_incomplete,
        )
        print(format_stats_report(stats))

    if args.output_dir is not None:
        summary = export_dataset(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            fmt=args.format,
            include_incomplete=args.include_incomplete,
            max_placement=args.max_placement,
            min_reward=args.min_reward,
            valid_only=args.valid_only,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
