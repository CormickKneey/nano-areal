#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import mimetypes
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

from skydive.archon import archon_headers
from skydive.dataset import read_jsonl_records
from skydive.duplex import build_hybrid_multimodal_prompt, parse_ui_action
from skydive.plugin import PolicyMode, VisualAction, normalize_policy_mode
from skydive.state_prompt import LegalAction, parse_decision
from skydive.vision_policy import (
    build_vision_only_prompt,
    find_power_log_leakage,
    legal_action_to_vision_action,
    match_vision_action_to_legal,
    parse_vision_action,
)

logger = logging.getLogger(__name__)

_THINK_EXPLICIT_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class GateThresholds:
    min_format: float = 0.99
    min_think: float = 0.95
    min_teacher_agree: float = 0.70
    max_premature_sell: float = 0.15
    max_high_gold_end_turn: float = 0.10
    max_unplayed_end_turn: float = 0.10
    min_ui_accuracy: float = 0.85


def _has_explicit_think(text: str) -> bool:
    m = _THINK_EXPLICIT_RE.search(text or "")
    return bool(m and m.group(1).strip())


def _legal_actions_from_row(row: dict[str, Any]) -> list[LegalAction]:
    raw = row.get("legal_actions") or []
    out: list[LegalAction] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        out.append(
            LegalAction(
                action_id=int(item["id"]),
                action_type=item["type"],
                label=str(item.get("label") or ""),
                params=dict(item.get("params") or {}),
            )
        )
    return out


def check_sanity_redlines(
    action: LegalAction | None,
    legal_actions: list[LegalAction],
    board_state: dict[str, Any],
) -> dict[str, bool]:
    flags = {
        "premature_sell": False,
        "high_gold_end_turn": False,
        "unplayed_minion_end_turn": False,
    }
    if action is None:
        return flags

    board = board_state.get("board") or []
    hand = board_state.get("hand") or []
    gold = int(board_state.get("gold") or 0)
    turn = int(board_state.get("turn") or 1)
    board_count = len(board) if isinstance(board, list) else 0

    if action.action_type == "SELL":
        if board_count < 7 and turn <= 6 and gold >= 3:
            flags["premature_sell"] = True

    if action.action_type == "END_TURN":
        has_productive_spend = any(
            a.action_type in ("BUY", "UPGRADE", "PLAY") for a in legal_actions
        )
        if gold >= 3 and has_productive_spend:
            flags["high_gold_end_turn"] = True
        has_playable_minion = board_count < 7 and any(
            isinstance(c, dict)
            and str(c.get("card_type") or "MINION") == "MINION"
            and int(c.get("cost") or 0) <= gold
            for c in (hand if isinstance(hand, list) else [])
        )
        if has_playable_minion:
            flags["unplayed_minion_end_turn"] = True

    return flags


def _extract_prompt_messages(
    row: dict[str, Any], dataset_dir: Path | None
) -> list[dict[str, Any]]:
    msgs = row.get("messages") or []
    system_text = ""
    user_text = ""
    image_rel = None
    images = row.get("images") or []
    if isinstance(images, list) and images:
        image_rel = str(images[0])

    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content", "")
        if role == "system" and isinstance(content, str):
            system_text = content
        elif role == "user":
            if isinstance(content, str):
                user_text = content
            elif isinstance(content, list):
                parts: list[str] = []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "text":
                        parts.append(str(b.get("text") or ""))
                    elif b.get("type") == "image" and not image_rel and b.get("image"):
                        image_rel = str(b["image"])
                user_text = "\n".join(parts)

    base = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    if image_rel:
        img_path = (
            Path(image_rel)
            if Path(image_rel).is_absolute()
            else ((dataset_dir / image_rel) if dataset_dir else Path(image_rel))
        )
        if img_path.is_file():
            mime, _ = mimetypes.guess_type(str(img_path))
            mime = mime or "image/jpeg"
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            return build_hybrid_multimodal_prompt(base, f"data:{mime};base64,{b64}")
    return base


def check_gate(metrics: dict[str, Any], thresholds: GateThresholds) -> list[str]:
    failures: list[str] = []
    if metrics["format_compliance_rate"] < thresholds.min_format:
        failures.append(
            f"format_compliance_rate {metrics['format_compliance_rate']:.3f} "
            f"< {thresholds.min_format:.3f}"
        )
    if metrics["think_rate"] < thresholds.min_think:
        failures.append(
            f"think_rate {metrics['think_rate']:.3f} < {thresholds.min_think:.3f}"
        )
    if (
        metrics.get("teacher_labeled", 0) > 0
        and metrics["teacher_agreement_rate"] < thresholds.min_teacher_agree
    ):
        failures.append(
            f"teacher_agreement_rate {metrics['teacher_agreement_rate']:.3f} "
            f"< {thresholds.min_teacher_agree:.3f}"
        )
    if metrics["premature_sell_rate"] > thresholds.max_premature_sell:
        failures.append(
            f"premature_sell_rate {metrics['premature_sell_rate']:.3f} "
            f"> {thresholds.max_premature_sell:.3f}"
        )
    if metrics["high_gold_end_turn_rate"] > thresholds.max_high_gold_end_turn:
        failures.append(
            f"high_gold_end_turn_rate {metrics['high_gold_end_turn_rate']:.3f} "
            f"> {thresholds.max_high_gold_end_turn:.3f}"
        )
    if metrics["unplayed_minion_end_turn_rate"] > thresholds.max_unplayed_end_turn:
        failures.append(
            f"unplayed_minion_end_turn_rate "
            f"{metrics['unplayed_minion_end_turn_rate']:.3f} "
            f"> {thresholds.max_unplayed_end_turn:.3f}"
        )
    if (
        metrics.get("ui_total", 0) > 0
        and metrics["ui_accuracy"] < thresholds.min_ui_accuracy
    ):
        failures.append(
            f"ui_accuracy {metrics['ui_accuracy']:.3f} "
            f"< {thresholds.min_ui_accuracy:.3f}"
        )
    return failures


def _resolve_row_image_data_url(
    row: dict[str, Any], dataset_dir: Path | None
) -> str | None:
    image_rel = None
    images = row.get("images") or []
    if isinstance(images, list) and images:
        image_rel = str(images[0])
    if not image_rel:
        for m in row.get("messages") or []:
            if isinstance(m, dict) and m.get("role") == "user":
                content = m.get("content")
                if isinstance(content, list):
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "image":
                            if b.get("image"):
                                image_rel = str(b["image"])
                                break
    if not image_rel:
        return None
    img_path = (
        Path(image_rel)
        if Path(image_rel).is_absolute()
        else ((dataset_dir / image_rel) if dataset_dir else Path(image_rel))
    )
    if not img_path.is_file():
        return None
    mime, _ = mimetypes.guess_type(str(img_path))
    mime = mime or "image/jpeg"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _extract_vision_prompt_messages(
    row: dict[str, Any], dataset_dir: Path | None
) -> list[dict[str, Any]]:
    data_url = _resolve_row_image_data_url(row, dataset_dir)
    base = _extract_prompt_messages(row, dataset_dir)
    if not find_power_log_leakage(base):
        return base
    action_history = row.get("action_history") or ()
    return build_vision_only_prompt(
        data_url or "",
        action_history=action_history,
        frame_changed=row.get("frame_changed"),
    )


def _target_visual_action_from_row(
    row: dict[str, Any], legal_actions: list[LegalAction]
) -> VisualAction | None:
    raw_vis = row.get("teacher_visual_action")
    if isinstance(raw_vis, str) and raw_vis.strip():
        parsed = parse_vision_action(f"<action>{raw_vis.strip()}</action>")
        if parsed.valid and parsed.action is not None:
            return parsed.action
    t_id = row.get("teacher_action_id")
    if t_id is None:
        return None
    phase = str(
        row.get("phase")
        or (
            row.get("board_state", {}).get("phase")
            if isinstance(row.get("board_state"), dict)
            else ""
        )
        or "recruiting"
    )
    for la in legal_actions:
        if la.action_id == int(t_id):
            return legal_action_to_vision_action(
                la.action_type, la.label, la.params, phase=phase
            )
    return None


def check_vision_sanity_redlines(
    action: VisualAction | None,
    legal_actions: list[LegalAction],
    board_state: dict[str, Any],
) -> dict[str, bool]:
    if action is None:
        return {
            "premature_sell": False,
            "high_gold_end_turn": False,
            "unplayed_minion_end_turn": False,
        }
    phase = str(board_state.get("phase") or "recruiting")
    matched = match_vision_action_to_legal(action, legal_actions, phase=phase)
    if matched is not None:
        return check_sanity_redlines(matched, legal_actions, board_state)
    synthetic_type = (
        action.op
        if action.op in ("SELL", "END_TURN", "BUY", "PLAY", "UPGRADE")
        else "REFRESH"
    )
    return check_sanity_redlines(
        LegalAction(-1, synthetic_type, action.canonical_str()),  # type: ignore[arg-type]
        legal_actions,
        board_state,
    )


async def evaluate_replay(
    rows: list[dict[str, Any]],
    *,
    client: AsyncOpenAI,
    model: str,
    dataset_dir: Path | None = None,
    ui_rows: list[dict[str, Any]] | None = None,
    workers: int = 8,
    max_output_tokens: int = 256,
    send_archon_headers: bool = True,
    use_base_adapter: bool = False,
    thresholds: GateThresholds | None = None,
    policy_mode: PolicyMode = "hybrid",
) -> dict[str, Any]:
    t0 = time.monotonic()
    mode = normalize_policy_mode(policy_mode)
    sem = asyncio.Semaphore(max(1, workers))

    policy_headers = (
        archon_headers(base_model=use_base_adapter, record=False)
        if send_archon_headers
        else {}
    )
    ui_headers = (
        archon_headers(base_model=True, record=False) if send_archon_headers else {}
    )

    counts = {
        "total": 0,
        "valid": 0,
        "think": 0,
        "teacher_labeled": 0,
        "teacher_exact": 0,
        "teacher_type": 0,
        "legal_match": 0,
        "zero_leakage_violations": 0,
        "premature_sell": 0,
        "high_gold_end_turn": 0,
        "unplayed_minion_end_turn": 0,
        "errors": 0,
    }

    async def _eval_gameplay(row: dict[str, Any]) -> None:
        legal_actions = _legal_actions_from_row(row)
        if mode == "hybrid" and not legal_actions:
            return
        counts["total"] += 1
        if mode == "vision-only":
            messages = _extract_vision_prompt_messages(row, dataset_dir)
            if find_power_log_leakage(messages):
                counts["zero_leakage_violations"] += 1
        else:
            messages = _extract_prompt_messages(row, dataset_dir)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_output_tokens,
            "temperature": 0.0,
        }
        if policy_headers:
            kwargs["extra_headers"] = policy_headers
        async with sem:
            try:
                resp = await client.chat.completions.create(**kwargs)
            except Exception as exc:
                counts["errors"] += 1
                logger.warning(
                    "Replay eval request failed: %s: %s", type(exc).__name__, exc
                )
                return

        content = (resp.choices[0].message.content or "").strip()
        if _has_explicit_think(content):
            counts["think"] += 1

        board_state = (
            row.get("board_state") if isinstance(row.get("board_state"), dict) else {}
        )
        if mode == "vision-only":
            parsed_vis = parse_vision_action(content)
            if parsed_vis.valid and parsed_vis.action is not None:
                counts["valid"] += 1
                phase = str(
                    board_state.get("phase") or row.get("phase") or "recruiting"
                )
                if legal_actions and (
                    match_vision_action_to_legal(
                        parsed_vis.action, legal_actions, phase=phase
                    )
                    is not None
                ):
                    counts["legal_match"] += 1

            target_vis = _target_visual_action_from_row(row, legal_actions)
            if target_vis is not None:
                counts["teacher_labeled"] += 1
                if parsed_vis.valid and parsed_vis.action is not None:
                    if parsed_vis.action.canonical_str() == target_vis.canonical_str():
                        counts["teacher_exact"] += 1
                    pred_op = parsed_vis.action.op.upper()
                    tgt_op = target_vis.op.upper()
                    if pred_op == tgt_op or (
                        {pred_op, tgt_op} == {"PICK_HERO", "DISCOVER"}
                    ):
                        counts["teacher_type"] += 1

            redlines = check_vision_sanity_redlines(
                parsed_vis.action if parsed_vis.valid else None,
                legal_actions,
                board_state,
            )
        else:
            parsed = parse_decision(content, legal_actions)
            if parsed.valid and parsed.action is not None:
                counts["valid"] += 1
                counts["legal_match"] += 1

            t_id = row.get("teacher_action_id")
            t_type = row.get("teacher_action_type")
            if t_id is not None:
                counts["teacher_labeled"] += 1
                if parsed.valid and parsed.action is not None:
                    if parsed.action.action_id == int(t_id):
                        counts["teacher_exact"] += 1
                    if t_type and parsed.action.action_type == str(t_type):
                        counts["teacher_type"] += 1

            redlines = check_sanity_redlines(
                parsed.action if parsed.valid else None,
                legal_actions,
                board_state,
            )

        for k, hit in redlines.items():
            if hit:
                counts[k] += 1

    ui_total = 0
    ui_correct = 0

    async def _eval_ui(row: dict[str, Any]) -> None:
        nonlocal ui_total, ui_correct
        expected_screen = str(row.get("expected_screen") or "").strip().upper()
        if not expected_screen:
            return
        ui_total += 1
        messages = _extract_prompt_messages(row, dataset_dir)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": 128,
            "temperature": 0.0,
        }
        if ui_headers:
            kwargs["extra_headers"] = ui_headers
        async with sem:
            try:
                resp = await client.chat.completions.create(**kwargs)
            except Exception:
                return
        content = (resp.choices[0].message.content or "").strip()
        parsed_ui = parse_ui_action(content)
        if (parsed_ui.screen or "").upper() == expected_screen:
            ui_correct += 1

    tasks = [_eval_gameplay(r) for r in rows]
    if ui_rows:
        tasks.extend(_eval_ui(r) for r in ui_rows)
    await asyncio.gather(*tasks)

    n = max(1, counts["total"])
    n_t = max(1, counts["teacher_labeled"])
    metrics: dict[str, Any] = {
        "policy_mode": mode,
        "total": counts["total"],
        "errors": counts["errors"],
        "format_compliance_rate": round(counts["valid"] / n, 6),
        "think_rate": round(counts["think"] / n, 6),
        "legal_match_rate": round(counts["legal_match"] / n, 6),
        "zero_leakage_violations": counts["zero_leakage_violations"],
        "teacher_labeled": counts["teacher_labeled"],
        "teacher_agreement_rate": (
            round(counts["teacher_exact"] / n_t, 6)
            if counts["teacher_labeled"]
            else 0.0
        ),
        "teacher_type_agreement_rate": (
            round(counts["teacher_type"] / n_t, 6)
            if counts["teacher_labeled"]
            else 0.0
        ),
        "premature_sell_rate": round(counts["premature_sell"] / n, 6),
        "high_gold_end_turn_rate": round(counts["high_gold_end_turn"] / n, 6),
        "unplayed_minion_end_turn_rate": round(
            counts["unplayed_minion_end_turn"] / n, 6
        ),
        "ui_total": ui_total,
        "ui_accuracy": round(ui_correct / max(1, ui_total), 6) if ui_total else 1.0,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    failures = check_gate(metrics, thresholds or GateThresholds())
    metrics["passed"] = len(failures) == 0
    metrics["failures"] = failures
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--replay-jsonl",
        type=Path,
        required=True,
        help="Frozen val_replay.jsonl produced by relabel_bg_teacher.py",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Base directory for relative image paths in --replay-jsonl",
    )
    parser.add_argument(
        "--ui-replay-jsonl",
        type=Path,
        default=None,
        help=(
            "Optional frozen UI lobby grounding JSONL "
            "(expected_screen + messages/images)"
        ),
    )
    parser.add_argument(
        "--policy-mode",
        choices=("hybrid", "vision-only"),
        default="hybrid",
        help="Evaluation policy mode: 'hybrid' or 'vision-only'",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default=os.environ.get("ARCHON_API_KEY", "archon"))
    parser.add_argument("--model", default="default")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument(
        "--use-base-adapter",
        action="store_true",
        default=False,
        help="Send x-archon-adapter: base to evaluate raw base weights without LoRA",
    )
    parser.add_argument(
        "--no-archon-headers",
        action="store_true",
        default=False,
        help=(
            "Do not send x-archon-record / x-archon-adapter headers "
            "(for external APIs)"
        ),
    )
    parser.add_argument("--min-format", type=float, default=0.99)
    parser.add_argument("--min-think", type=float, default=0.95)
    parser.add_argument("--min-teacher-agree", type=float, default=0.70)
    parser.add_argument("--max-premature-sell", type=float, default=0.15)
    parser.add_argument("--max-high-gold-end-turn", type=float, default=0.10)
    parser.add_argument("--max-unplayed-end-turn", type=float, default=0.10)
    parser.add_argument("--min-ui-accuracy", type=float, default=0.85)
    return parser


async def _run_async(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_jsonl_records(args.replay_jsonl)
    if not rows:
        raise RuntimeError(f"No replay rows in {args.replay_jsonl}")
    ui_rows = (
        read_jsonl_records(args.ui_replay_jsonl)
        if args.ui_replay_jsonl is not None
        else None
    )
    thresholds = GateThresholds(
        min_format=args.min_format,
        min_think=args.min_think,
        min_teacher_agree=args.min_teacher_agree,
        max_premature_sell=args.max_premature_sell,
        max_high_gold_end_turn=args.max_high_gold_end_turn,
        max_unplayed_end_turn=args.max_unplayed_end_turn,
        min_ui_accuracy=args.min_ui_accuracy,
    )
    base_url = str(args.base_url).rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    http = httpx.AsyncClient(
        trust_env=False, timeout=httpx.Timeout(120.0, connect=10.0)
    )
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=args.api_key or "archon",
        max_retries=0,
        http_client=http,
    )
    try:
        return await evaluate_replay(
            rows,
            client=client,
            model=args.model,
            dataset_dir=args.dataset_dir,
            ui_rows=ui_rows,
            workers=args.workers,
            max_output_tokens=args.max_output_tokens,
            send_archon_headers=not args.no_archon_headers,
            use_base_adapter=args.use_base_adapter,
            thresholds=thresholds,
            policy_mode=args.policy_mode,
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
    report = asyncio.run(_run_async(args))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
