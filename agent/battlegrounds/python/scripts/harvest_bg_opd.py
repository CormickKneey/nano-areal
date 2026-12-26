#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import mimetypes
import os
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

from scripts.relabel_bg_teacher import (
    canonicalize_teacher_output,
    enrich_turn_prompt,
    extract_teacher_reasoning,
    load_env_file,
)
from skydive.cards import CardDatabase
from skydive.dataset import read_jsonl_records
from skydive.duplex import build_hybrid_multimodal_prompt
from skydive.reward import extract_board_metrics, is_premature_sell
from skydive.state_prompt import LegalAction, parse_decision

logger = logging.getLogger(__name__)


def load_excluded_match_ids(paths: Sequence[Path]) -> set[str]:
    excluded: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        for rec in read_jsonl_records(path):
            mid = rec.get("match_id")
            if mid is not None and str(mid).strip():
                excluded.add(str(mid).strip())
    return excluded


def turn_record_id(rec: Mapping[str, Any], fallback_idx: int = 0) -> str:
    raw_id = rec.get("id")
    if raw_id is not None and str(raw_id).strip():
        return str(raw_id).strip()
    mid = str(rec.get("match_id") or "unknown")
    turn = int(rec.get("turn") or 0)
    step = int(rec.get("step_in_match") or fallback_idx)
    return f"{mid}:t{turn}:s{step}"


def classify_opd_candidate(
    rec: Mapping[str, Any],
    *,
    min_placement: int = 5,
) -> list[str]:
    board_state = rec.get("board_state")
    if not isinstance(board_state, Mapping):
        return []
    reasons: list[str] = []
    placement = rec.get("placement")
    if placement is not None:
        try:
            if int(placement) >= min_placement:
                reasons.append("bottom4")
        except (TypeError, ValueError):
            pass

    valid_action = rec.get("valid_action")
    if valid_action is False:
        reasons.append("invalid_action")

    action = rec.get("action")
    action_type = (
        str(action.get("type") or "").upper() if isinstance(action, Mapping) else ""
    )
    metrics = extract_board_metrics(board_state)
    turn = int(rec.get("turn") or board_state.get("turn") or 1)
    gold = int(metrics["gold"])
    board_count = int(metrics["board_count"])
    tavern_tier = int(metrics["tavern_tier"])
    upgrade_cost = int(metrics["upgrade_cost"])
    min_shop_cost = metrics["min_shop_cost"]
    has_buy = bool(metrics["has_affordable_shop_buy"])
    can_upgrade = bool(metrics["can_upgrade_tavern"])
    playable_hand = int(metrics["playable_hand_minions"])

    if action_type == "END_TURN":
        if playable_hand > 0 and board_count < 7:
            reasons.append("unplayed_minion")
        if turn >= 2 and gold >= 3 and (has_buy or can_upgrade):
            reasons.append("excess_gold")
    if action_type == "SELL" and is_premature_sell(
        board_count, gold, upgrade_cost, min_shop_cost
    ):
        reasons.append("premature_sell")
    if action_type != "UPGRADE" and can_upgrade:
        if (turn >= 4 and tavern_tier <= 1) or (turn >= 7 and tavern_tier <= 2):
            reasons.append("low_tier_stall")

    return reasons


def actions_match(
    student_action: Mapping[str, Any] | None,
    teacher_action: LegalAction,
    *,
    student_valid: bool = True,
) -> bool:
    if not student_valid or not isinstance(student_action, Mapping):
        return False
    s_type = str(student_action.get("type") or "").upper()
    t_type = teacher_action.action_type.upper()
    if s_type != t_type:
        return False
    if s_type in ("END_TURN", "UPGRADE", "REFRESH", "FREEZE"):
        return True
    s_params = student_action.get("params")
    t_params = teacher_action.params
    if isinstance(s_params, Mapping):
        if s_type == "REORDER":
            return (
                s_params.get("from_index") == t_params.get("from_index")
                and s_params.get("to_index") == t_params.get("to_index")
            )
        if (
            s_params.get("entity_id") is not None
            and t_params.get("entity_id") is not None
        ):
            if int(s_params["entity_id"]) != int(t_params["entity_id"]):
                return False
            if s_type == "PLAY":
                s_tgt = s_params.get("target_entity_id")
                t_tgt = t_params.get("target_entity_id")
                if s_tgt is not None or t_tgt is not None:
                    return s_tgt == t_tgt
            return True
    s_id = student_action.get("id")
    return s_id is not None and int(s_id) == teacher_action.action_id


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


def load_opd_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "processed_ids": [],
            "agreed_ids": [],
            "disagreed_ids": [],
            "invalid_teacher_ids": [],
            "mistake_breakdown": {},
        }
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except (OSError, ValueError):
        pass
    return {
        "processed_ids": [],
        "agreed_ids": [],
        "disagreed_ids": [],
        "invalid_teacher_ids": [],
        "mistake_breakdown": {},
    }


def _resolve_image_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def _image_to_data_url(image_path: Path) -> str | None:
    if not image_path.is_file():
        return None
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/jpeg"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _normalize_row_images(row: Mapping[str, Any], base_dir: Path) -> dict[str, Any]:
    out = dict(row)
    raw_images = [str(p) for p in (out.get("images") or []) if p]
    abs_images = [str(_resolve_image_path(p, base_dir)) for p in raw_images]
    out["images"] = abs_images
    msgs = out.get("messages")
    if isinstance(msgs, list):
        new_msgs = []
        img_cursor = 0
        for msg in msgs:
            if not isinstance(msg, Mapping):
                new_msgs.append(msg)
                continue
            m = dict(msg)
            content = m.get("content")
            if isinstance(content, list):
                new_blocks = []
                for block in content:
                    if isinstance(block, Mapping) and block.get("type") == "image":
                        b = dict(block)
                        if b.get("image"):
                            b["image"] = str(
                                _resolve_image_path(str(b["image"]), base_dir)
                            )
                        elif img_cursor < len(abs_images):
                            b["image"] = abs_images[img_cursor]
                        img_cursor += 1
                        new_blocks.append(b)
                    else:
                        new_blocks.append(block)
                m["content"] = new_blocks
            new_msgs.append(m)
        out["messages"] = new_msgs
    return out


def build_merged_replay(
    *,
    opd_rows: Sequence[Mapping[str, Any]],
    base_sft_jsonl: Path | None = None,
    base_sft_limit: int = 0,
    opd_repeat: int = 2,
    excluded_match_ids: set[str] | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], int]:
    excluded = excluded_match_ids or set()
    rng = random.Random(seed)
    base_rows: list[dict[str, Any]] = []
    if base_sft_jsonl is not None and base_sft_jsonl.is_file():
        base_dir = base_sft_jsonl.parent
        for rec in read_jsonl_records(base_sft_jsonl):
            mid = rec.get("match_id")
            if mid is not None and str(mid).strip() in excluded:
                continue
            base_rows.append(_normalize_row_images(rec, base_dir))
        if base_sft_limit > 0 and len(base_rows) > base_sft_limit:
            rng.shuffle(base_rows)
            base_rows = base_rows[:base_sft_limit]

    merged: list[dict[str, Any]] = list(base_rows)
    repeat = max(1, int(opd_repeat))
    filtered_opd = [
        dict(r)
        for r in opd_rows
        if r.get("match_id") is None or str(r.get("match_id")).strip() not in excluded
    ]
    for _ in range(repeat):
        merged.extend(dict(r) for r in filtered_opd)
    rng.shuffle(merged)
    return merged, len(base_rows)


def select_candidates(
    turns: Sequence[Mapping[str, Any]],
    *,
    excluded_match_ids: set[str],
    processed_ids: set[str],
    min_placement: int = 5,
    max_turns: int = 250,
) -> tuple[list[tuple[str, dict[str, Any], list[str]]], dict[str, int], Counter[str]]:
    counts = {
        "total_turns": len(turns),
        "excluded_val_turns": 0,
        "skipped_processed": 0,
        "non_candidate": 0,
        "eligible_candidates": 0,
    }
    reason_counts: Counter[str] = Counter()
    blunder_first: list[tuple[str, dict[str, Any], list[str]]] = []
    bottom4_only: list[tuple[str, dict[str, Any], list[str]]] = []
    seen_in_scan: set[str] = set()

    for idx, raw in enumerate(turns):
        rec = dict(raw)
        mid = rec.get("match_id")
        if mid is not None and str(mid).strip() in excluded_match_ids:
            counts["excluded_val_turns"] += 1
            continue
        rid = turn_record_id(rec, idx)
        if rid in processed_ids or rid in seen_in_scan:
            counts["skipped_processed"] += 1
            continue
        reasons = classify_opd_candidate(rec, min_placement=min_placement)
        if not reasons:
            counts["non_candidate"] += 1
            continue
        seen_in_scan.add(rid)
        counts["eligible_candidates"] += 1
        for r in reasons:
            reason_counts[r] += 1
        has_blunder = any(r != "bottom4" for r in reasons)
        if has_blunder:
            blunder_first.append((rid, rec, reasons))
        else:
            bottom4_only.append((rid, rec, reasons))

    ordered = blunder_first + bottom4_only
    if max_turns > 0 and len(ordered) > max_turns:
        ordered = ordered[:max_turns]
    return ordered, counts, reason_counts


async def harvest_opd(
    *,
    turns_jsonl: Path,
    dataset_dir: Path,
    out_replay_jsonl: Path,
    opd_jsonl: Path,
    state_file: Path,
    client: AsyncOpenAI,
    model: str,
    card_db: CardDatabase,
    exclude_jsonls: Sequence[Path] = (),
    base_sft_jsonl: Path | None = None,
    base_sft_limit: int = 0,
    opd_repeat: int = 2,
    min_placement: int = 5,
    max_turns: int = 250,
    workers: int = 6,
    max_prompt_tokens: int = 1800,
    max_output_tokens: int = 384,
    temperature: float = 0.2,
    require_think: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    excluded_match_ids = load_excluded_match_ids(exclude_jsonls)
    state = load_opd_state(state_file)
    processed_ids: set[str] = {str(x) for x in state.get("processed_ids", [])}
    agreed_ids: set[str] = {str(x) for x in state.get("agreed_ids", [])}
    disagreed_ids: set[str] = {str(x) for x in state.get("disagreed_ids", [])}
    invalid_teacher_ids: set[str] = {
        str(x) for x in state.get("invalid_teacher_ids", [])
    }
    mistake_breakdown: Counter[str] = Counter(
        {str(k): int(v) for k, v in (state.get("mistake_breakdown") or {}).items()}
    )

    existing_opd_rows: list[dict[str, Any]] = []
    if opd_jsonl.is_file():
        for rec in read_jsonl_records(opd_jsonl):
            mid = rec.get("match_id")
            if mid is not None and str(mid).strip() in excluded_match_ids:
                continue
            existing_opd_rows.append(rec)
            if rec.get("id") is not None:
                rid = str(rec["id"])
                processed_ids.add(rid)
                disagreed_ids.add(rid)

    turns = read_jsonl_records(turns_jsonl) if turns_jsonl.is_file() else []
    selected, scan_counts, reason_counts = select_candidates(
        turns,
        excluded_match_ids=excluded_match_ids,
        processed_ids=processed_ids,
        min_placement=min_placement,
        max_turns=max_turns,
    )

    sem = asyncio.Semaphore(max(1, workers))
    lock = asyncio.Lock()
    run_stats = {
        "queried": 0,
        "skipped_unactionable": 0,
        "agreed": 0,
        "disagreed": 0,
        "invalid_teacher": 0,
        "errors": 0,
    }
    run_mistakes: Counter[str] = Counter()
    new_opd_rows: list[dict[str, Any]] = []

    async def _process_one(
        rid: str, rec: dict[str, Any], reasons: list[str]
    ) -> None:
        enriched = enrich_turn_prompt(
            rec, card_db, max_prompt_tokens=max_prompt_tokens
        )
        if enriched is None:
            async with lock:
                run_stats["skipped_unactionable"] += 1
                processed_ids.add(rid)
            return
        text_msgs, legal_actions = enriched

        rel_images = [str(p) for p in (rec.get("images") or []) if p]
        api_messages: list[dict[str, Any]] = list(text_msgs)
        kept_abs_images: list[str] = []
        if rel_images:
            img_abs = _resolve_image_path(rel_images[0], dataset_dir)
            data_url = _image_to_data_url(img_abs)
            if data_url is not None:
                api_messages = build_hybrid_multimodal_prompt(text_msgs, data_url)
                kept_abs_images = [str(img_abs)]

        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=api_messages,  # type: ignore[arg-type]
                    max_tokens=max_output_tokens,
                    temperature=temperature,
                )
            except Exception as exc:
                async with lock:
                    run_stats["errors"] += 1
                logger.warning(
                    "OPD Teacher call failed for id=%s: %s: %s",
                    rid,
                    type(exc).__name__,
                    exc,
                )
                return

        msg_obj = resp.choices[0].message
        content = (msg_obj.content or "").strip()
        reasoning_content = getattr(msg_obj, "reasoning_content", None)
        parsed = parse_decision(content, legal_actions)
        think_body = extract_teacher_reasoning(content, reasoning_content)

        async with lock:
            run_stats["queried"] += 1
            if (
                not parsed.valid
                or parsed.action is None
                or (require_think and not think_body)
            ):
                run_stats["invalid_teacher"] += 1
                invalid_teacher_ids.add(rid)
                processed_ids.add(rid)
                return

            student_action = rec.get("action")
            student_valid = rec.get("valid_action") is not False
            if actions_match(
                student_action if isinstance(student_action, Mapping) else None,
                parsed.action,
                student_valid=student_valid,
            ):
                run_stats["agreed"] += 1
                agreed_ids.add(rid)
                processed_ids.add(rid)
                return

            s_type = (
                "INVALID"
                if not student_valid
                else str(
                    (student_action or {}).get("type")
                    if isinstance(student_action, Mapping)
                    else "UNKNOWN"
                ).upper()
            )
            t_type = parsed.action.action_type.upper()
            pair_key = f"{s_type}->{t_type}"
            run_mistakes[pair_key] += 1
            mistake_breakdown[pair_key] += 1
            for reason in reasons:
                if reason != "bottom4":
                    run_mistakes[f"blunder:{reason}"] += 1
                    mistake_breakdown[f"blunder:{reason}"] += 1

            canonical_assistant = canonicalize_teacher_output(
                think_body, parsed.action.action_id
            )
            user_text = text_msgs[1]["content"]
            user_content: Any
            if kept_abs_images:
                user_content = [
                    {"type": "image", "image": kept_abs_images[0]},
                    {"type": "text", "text": user_text},
                ]
            else:
                user_content = user_text

            opd_row: dict[str, Any] = {
                "id": rid,
                "match_id": rec.get("match_id"),
                "turn": rec.get("turn"),
                "step_in_match": rec.get("step_in_match"),
                "placement": rec.get("placement"),
                "source": "opd_dagger",
                "teacher_model": model,
                "candidate_reasons": reasons,
                "student_action_type": s_type,
                "teacher_action_type": t_type,
                "teacher_action_id": parsed.action.action_id,
                "images": kept_abs_images,
                "messages": [
                    {"role": "system", "content": text_msgs[0]["content"]},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": canonical_assistant},
                ],
            }
            new_opd_rows.append(opd_row)
            run_stats["disagreed"] += 1
            disagreed_ids.add(rid)
            processed_ids.add(rid)

    await asyncio.gather(
        *(_process_one(rid, rec, reasons) for rid, rec, reasons in selected)
    )

    all_opd_rows = existing_opd_rows + new_opd_rows
    atomic_write_jsonl(opd_jsonl, all_opd_rows)

    merged_rows, base_sft_count = build_merged_replay(
        opd_rows=all_opd_rows,
        base_sft_jsonl=base_sft_jsonl,
        base_sft_limit=base_sft_limit,
        opd_repeat=opd_repeat,
        excluded_match_ids=excluded_match_ids,
        seed=seed,
    )
    atomic_write_jsonl(out_replay_jsonl, merged_rows)

    next_state = {
        "processed_ids": sorted(processed_ids),
        "agreed_ids": sorted(agreed_ids),
        "disagreed_ids": sorted(disagreed_ids),
        "invalid_teacher_ids": sorted(invalid_teacher_ids),
        "mistake_breakdown": dict(mistake_breakdown.most_common()),
    }
    atomic_write_text(
        state_file, json.dumps(next_state, indent=2, ensure_ascii=False) + "\n"
    )

    valid_compared = run_stats["agreed"] + run_stats["disagreed"]
    disagreement_rate = (
        round(run_stats["disagreed"] / valid_compared, 4)
        if valid_compared > 0
        else 0.0
    )
    return {
        "turns_jsonl": str(turns_jsonl),
        "out_replay_jsonl": str(out_replay_jsonl),
        "opd_jsonl": str(opd_jsonl),
        "state_file": str(state_file),
        "teacher_model": model,
        "excluded_match_ids_count": len(excluded_match_ids),
        **scan_counts,
        "selected_for_query": len(selected),
        **run_stats,
        "disagreement_rate": disagreement_rate,
        "new_opd_corrections": len(new_opd_rows),
        "total_opd_corrections": len(all_opd_rows),
        "base_sft_rows": base_sft_count,
        "opd_repeat": max(1, int(opd_repeat)),
        "merged_replay_rows": len(merged_rows),
        "candidate_reason_breakdown": dict(reason_counts.most_common()),
        "run_mistake_breakdown": dict(run_mistakes.most_common()),
        "total_mistake_breakdown": dict(mistake_breakdown.most_common()),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Harvest on-policy Battlegrounds failure/blunder turns, query Teacher "
            "for disagreement-only DAgger corrections, and atomically update "
            "archon's hot-reloadable SFT replay JSONL."
        )
    )
    parser.add_argument(
        "--turns-jsonl",
        type=Path,
        default=Path(
            "/Volumes/workspace/bg-rl-live/v03-exp/rl-8b-v1-driver/sft-dataset/sft_turns.jsonl"
        ),
        help="Input live sft_turns.jsonl recorded by BattlegroundsAgent",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help=(
            "Base directory for relative image paths "
            "(default: parent of --turns-jsonl)"
        ),
    )
    parser.add_argument(
        "--out-replay-jsonl",
        type=Path,
        required=True,
        help="Atomic output merged replay JSONL for archon --sft-replay-jsonl",
    )
    parser.add_argument(
        "--opd-jsonl",
        type=Path,
        default=None,
        help=(
            "Persistent JSONL of kept OPD corrections "
            "(default: <out_dir>/opd_corrections.jsonl)"
        ),
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help=(
            "Resumable state JSON tracking processed turn IDs "
            "(default: <out_dir>/opd_state.json)"
        ),
    )
    parser.add_argument(
        "--exclude-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Validation JSONL whose match_ids must be strictly excluded (repeatable)",
    )
    parser.add_argument(
        "--base-sft-jsonl",
        type=Path,
        default=None,
        help="Optional base SFT JSONL (e.g. chunk_5.jsonl) merged with OPD corrections",
    )
    parser.add_argument(
        "--base-sft-limit",
        type=int,
        default=0,
        help="Optional cap on base SFT rows included in merged replay (0 = all)",
    )
    parser.add_argument(
        "--opd-repeat",
        type=int,
        default=2,
        help="Upweight repetition factor for OPD corrections in merged replay JSONL",
    )
    parser.add_argument(
        "--teacher-env-file",
        "--env-file",
        dest="teacher_env_file",
        type=Path,
        default=None,
        help="Optional .env file with TEACHER_BASE_URL, TEACHER_MODEL, TEACHER_API_KEY",
    )
    parser.add_argument(
        "--teacher-base-url",
        default=None,
        help="Override TEACHER_BASE_URL",
    )
    parser.add_argument(
        "--teacher-model",
        default=None,
        help="Override TEACHER_MODEL",
    )
    parser.add_argument(
        "--teacher-api-key",
        default=None,
        help="Override TEACHER_API_KEY (prefer --teacher-env-file or env var)",
    )
    parser.add_argument("--cards-json", type=Path, default=None)
    parser.add_argument("--min-placement", type=int, default=5)
    parser.add_argument("--max-turns", type=int, default=250)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-prompt-tokens", type=int, default=1800)
    parser.add_argument("--max-output-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser


async def _run_async(args: argparse.Namespace) -> dict[str, Any]:
    env_vals: dict[str, str] = {}
    if args.teacher_env_file is not None:
        env_vals = load_env_file(args.teacher_env_file)
    base_url = (
        args.teacher_base_url
        or env_vals.get("TEACHER_BASE_URL")
        or os.environ.get("TEACHER_BASE_URL")
    )
    model = (
        args.teacher_model
        or env_vals.get("TEACHER_MODEL")
        or os.environ.get("TEACHER_MODEL")
    )
    api_key = (
        args.teacher_api_key
        or env_vals.get("TEACHER_API_KEY")
        or os.environ.get("TEACHER_API_KEY")
    )
    if not base_url or not model or not api_key:
        raise RuntimeError(
            "Missing Teacher config: provide TEACHER_BASE_URL, TEACHER_MODEL, "
            "and TEACHER_API_KEY via environment, CLI, or --teacher-env-file"
        )

    dataset_dir = args.dataset_dir or args.turns_jsonl.parent
    out_dir = args.out_replay_jsonl.parent
    opd_jsonl = args.opd_jsonl or (out_dir / "opd_corrections.jsonl")
    state_file = args.state_file or (out_dir / "opd_state.json")
    card_db = CardDatabase(cache_path=args.cards_json)

    http = httpx.AsyncClient(
        trust_env=False, timeout=httpx.Timeout(120.0, connect=15.0)
    )
    client = AsyncOpenAI(
        base_url=base_url, api_key=api_key, max_retries=2, http_client=http
    )
    try:
        return await harvest_opd(
            turns_jsonl=args.turns_jsonl,
            dataset_dir=dataset_dir,
            out_replay_jsonl=args.out_replay_jsonl,
            opd_jsonl=opd_jsonl,
            state_file=state_file,
            client=client,
            model=model,
            card_db=card_db,
            exclude_jsonls=args.exclude_jsonl,
            base_sft_jsonl=args.base_sft_jsonl,
            base_sft_limit=args.base_sft_limit,
            opd_repeat=args.opd_repeat,
            min_placement=args.min_placement,
            max_turns=args.max_turns,
            workers=args.workers,
            max_prompt_tokens=args.max_prompt_tokens,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
            seed=args.seed,
        )
    finally:
        await client.close()
        await http.aclose()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    summary = asyncio.run(_run_async(args))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
