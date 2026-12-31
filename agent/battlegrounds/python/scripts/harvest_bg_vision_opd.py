#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import mimetypes
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

REPO_PY_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_PY_ROOT))

from scripts.harvest_bg_opd import (  # noqa: E402
    atomic_write_jsonl,
    atomic_write_text,
    build_merged_replay,
    load_excluded_match_ids,
    load_opd_state,
    turn_record_id,
)
from scripts.relabel_bg_teacher import load_env_file  # noqa: E402
from skydive.dataset import read_jsonl_records  # noqa: E402
from skydive.dual_system import (  # noqa: E402
    HIERARCHICAL_PLAN_SYSTEM_PROMPT,
    TurnPlan,
    build_dual_system_prompt,
    parse_turn_plan,
)
from skydive.vision_policy import find_power_log_leakage  # noqa: E402
from skydive.visual_frontend import (  # noqa: E402
    SomDetectionResult,
    SomSlot,
    VisualHudState,
)

logger = logging.getLogger(__name__)


def _som_from_dict(raw: Mapping[str, Any] | None) -> SomDetectionResult:
    if not isinstance(raw, Mapping):
        return SomDetectionResult(
            width=960,
            height=540,
            slots=(),
            shop=(),
            board=(),
            hand=(),
            discover=(),
            hero_choices=(),
            buttons={},
            latency_ms=0.0,
        )

    def _slots(key: str) -> tuple[SomSlot, ...]:
        items = raw.get(key)
        if not isinstance(items, list):
            return ()
        out: list[SomSlot] = []
        for s in items:
            if not isinstance(s, Mapping):
                continue
            bbox = s.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                x1, y1, x2, y2 = (
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                )
            else:
                cx = float(s.get("cx", 0.5))
                cy = float(s.get("cy", 0.5))
                x1, y1, x2, y2 = cx - 0.03, cy - 0.05, cx + 0.03, cy + 0.05
            out.append(
                SomSlot(
                    tag=str(s.get("tag", "")),
                    category=str(s.get("category", key)),
                    index=int(s.get("index", len(out))),
                    cx=float(s.get("cx", 0.5)),
                    cy=float(s.get("cy", 0.5)),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=float(s.get("confidence", 1.0)),
                )
            )
        return tuple(out)

    shop = _slots("shop")
    board = _slots("board")
    hand = _slots("hand")
    discover = _slots("discover")
    hero_choices = _slots("hero_choices")
    return SomDetectionResult(
        width=int(raw.get("width", 960)),
        height=int(raw.get("height", 540)),
        slots=shop + board + hand + discover + hero_choices,
        shop=shop,
        board=board,
        hand=hand,
        discover=discover,
        hero_choices=hero_choices,
        buttons={},
        latency_ms=float(raw.get("latency_ms", 0.0)),
    )


def _hud_from_dict(
    raw: Mapping[str, Any] | None, *, fallback_phase: str = "RECRUIT"
) -> VisualHudState:
    if not isinstance(raw, Mapping):
        return VisualHudState(phase=fallback_phase)
    return VisualHudState(
        phase=str(raw.get("phase") or fallback_phase).upper(),
        gold_cur=raw.get("gold_cur"),
        gold_max=raw.get("gold_max"),
        hp_cur=raw.get("hp_cur"),
        armor_cur=raw.get("armor_cur"),
        tavern_tier=raw.get("tavern_tier"),
        upgrade_cost=raw.get("upgrade_cost"),
        shop_count=int(raw.get("shop_count") or 0),
        board_count=int(raw.get("board_count") or 0),
        hand_count=int(raw.get("hand_count") or 0),
        discover_count=int(raw.get("discover_count") or 0),
        hero_choice_count=int(raw.get("hero_choice_count") or 0),
        timer_rope_active=bool(raw.get("timer_rope_active", False)),
        leaderboard_rank=raw.get("leaderboard_rank"),
        placement=raw.get("placement"),
        mmr=raw.get("mmr"),
    )


def classify_vision_opd_candidate(
    rec: Mapping[str, Any],
    *,
    is_turn_start: bool = False,
    min_placement: int = 5,
    td_error_threshold: float = -0.15,
) -> list[str]:
    action = rec.get("action")
    if not isinstance(action, Mapping):
        return []
    raw_hud = action.get("visual_hud")
    raw_som = action.get("som_slots")
    if not isinstance(raw_hud, Mapping) and not isinstance(raw_som, Mapping):
        return []

    hud = _hud_from_dict(raw_hud, fallback_phase=str(rec.get("phase") or "RECRUIT"))
    som = _som_from_dict(raw_som)
    jepa = action.get("jepa") if isinstance(action.get("jepa"), Mapping) else {}
    vis_act = str(action.get("visual_action") or action.get("type") or "").upper()
    reasons: list[str] = []

    if hud.phase == "DISCOVER":
        reasons.append("discover")
    elif hud.phase == "HERO_SELECT":
        reasons.append("hero_select")
    if is_turn_start and hud.phase == "RECRUIT":
        reasons.append("turn_start")

    if rec.get("valid_action") is False:
        reasons.append("invalid_action")
    if jepa.get("reranked"):
        reasons.append("jepa_reranked")
    vlm_p = jepa.get("vlm_causal_prob")
    if vlm_p is not None:
        try:
            if float(vlm_p) < 0.35:
                reasons.append("low_causal_prob")
        except (TypeError, ValueError):
            pass

    td_err = rec.get("jepa_td_err", jepa.get("jepa_td_err"))
    if td_err is not None:
        try:
            if float(td_err) <= td_error_threshold:
                reasons.append("negative_td_blunder")
        except (TypeError, ValueError):
            pass

    turn_reward = rec.get("turn_reward")
    if turn_reward is not None:
        try:
            if float(turn_reward) <= -0.25:
                reasons.append("low_turn_reward")
        except (TypeError, ValueError):
            pass

    if vis_act == "END_TURN":
        if hud.gold_cur is not None and hud.gold_cur >= 3 and len(som.shop) > 0:
            reasons.append("visual_unspent_gold")
        if len(som.hand) > 0 and len(som.board) < 7:
            reasons.append("visual_unplayed_hand")

    placement = rec.get("placement", hud.placement)
    if placement is not None:
        try:
            if int(placement) >= min_placement:
                reasons.append("bottom4")
        except (TypeError, ValueError):
            pass

    return reasons


def select_vision_opd_candidates(
    turns: Sequence[Mapping[str, Any]],
    *,
    excluded_match_ids: set[str],
    processed_ids: set[str],
    min_placement: int = 5,
    max_turns: int = 200,
) -> tuple[list[tuple[str, dict[str, Any], list[str]]], dict[str, int], Counter[str]]:
    counts = {
        "total_turns": len(turns),
        "excluded_val_turns": 0,
        "skipped_processed": 0,
        "non_candidate": 0,
        "eligible_candidates": 0,
    }
    reason_counts: Counter[str] = Counter()
    high_priority: list[tuple[str, dict[str, Any], list[str]]] = []
    strategic_pool: list[tuple[str, dict[str, Any], list[str]]] = []
    seen_ids: set[str] = set()
    last_turn_by_match: dict[str, int] = {}

    for idx, raw in enumerate(turns):
        rec = dict(raw)
        mid = str(rec.get("match_id") or "").strip()
        if mid and mid in excluded_match_ids:
            counts["excluded_val_turns"] += 1
            continue
        rid = turn_record_id(rec, idx)
        if rid in processed_ids or rid in seen_ids:
            counts["skipped_processed"] += 1
            continue
        turn_num = int(rec.get("turn") or 0)
        is_turn_start = last_turn_by_match.get(mid) != turn_num
        if mid:
            last_turn_by_match[mid] = turn_num
        reasons = classify_vision_opd_candidate(
            rec,
            is_turn_start=is_turn_start,
            min_placement=min_placement,
        )
        if not reasons:
            counts["non_candidate"] += 1
            continue
        seen_ids.add(rid)
        for r in reasons:
            reason_counts[r] += 1
        blunder_tags = {
            "invalid_action",
            "jepa_reranked",
            "low_causal_prob",
            "negative_td_blunder",
            "visual_unspent_gold",
            "visual_unplayed_hand",
            "low_turn_reward",
        }
        if any(r in blunder_tags for r in reasons):
            high_priority.append((rid, rec, reasons))
        else:
            strategic_pool.append((rid, rec, reasons))

    selected = high_priority + strategic_pool
    counts["eligible_candidates"] = len(selected)
    if max_turns > 0:
        selected = selected[:max_turns]
    return selected, counts, reason_counts


def synthesize_offline_vision_plan(
    som: SomDetectionResult,
    hud: VisualHudState,
    reasons: Sequence[str],
) -> str:
    queue: list[str] = []
    mode = "TEMPO_STABILIZE"
    roll_budget = 0
    keep_slots = [s.tag for s in som.board[:2]]
    sell_priority = [som.board[-1].tag] if len(som.board) >= 7 else []

    if hud.phase == "HERO_SELECT" and som.hero_choices:
        queue.append(f"PICK_HERO({som.hero_choices[0].index})")
        think = "Hero selection screen visible; picking the strongest tempo hero slot."
    elif hud.phase == "DISCOVER" and som.discover:
        queue.append(f"DISCOVER({som.discover[0].index})")
        think = (
            "Discover choice open; selecting the highest-value visible discover card."
        )
    else:
        gold = hud.gold_cur
        if (
            gold is not None
            and hud.upgrade_cost is not None
            and gold >= hud.upgrade_cost
            and (hud.tavern_tier or 1) < 5
        ):
            queue.append("UPGRADE")
            mode = "LEVEL_GREED"
        if som.shop and (gold is None or gold >= 3):
            queue.append(f"BUY({som.shop[0].tag})")
        if som.hand:
            queue.append(f"PLAY({som.hand[0].tag})")
        if not queue:
            if gold is not None and gold >= 1:
                queue.append("REFRESH")
                mode = "ROLL_FOR_ENGINE"
                roll_budget = 1
            else:
                queue.append("END_TURN")
        think = (
            f"Pure-vision strategic plan for {', '.join(reasons[:2]) or 'turn'}: "
            f"executing {' -> '.join(queue)} from visible SoM slots."
        )

    plan = TurnPlan(
        mode=mode,
        target_tribe="NONE",
        queue=tuple(queue),
        roll_budget=roll_budget,
        keep_slots=tuple(keep_slots),
        sell_priority=tuple(sell_priority),
        source="plan",
    )
    payload = {
        "mode": plan.mode,
        "target_tribe": plan.target_tribe,
        "queue": list(plan.queue),
        "roll_budget": plan.roll_budget,
        "keep_slots": list(plan.keep_slots),
        "sell_priority": list(plan.sell_priority),
    }
    plan_json = json.dumps(payload, ensure_ascii=False)
    return f"<think>{think}</think>\n<plan>{plan_json}</plan>"


def _resolve_turn_image(rec: Mapping[str, Any], dataset_dir: Path) -> Path | None:
    images = rec.get("images")
    if isinstance(images, list) and images:
        p = Path(str(images[0]))
        if not p.is_absolute():
            p = (dataset_dir / p).resolve()
        if p.is_file():
            return p
    return None


def _encode_data_url(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/jpeg"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_vision_opd_sft_row(
    *,
    rec: Mapping[str, Any],
    rid: str,
    reasons: Sequence[str],
    image_path: Path,
    teacher_text: str,
) -> dict[str, Any] | None:
    parsed = parse_turn_plan(teacher_text)
    if not parsed.valid or not parsed.from_plan_tag or parsed.plan is None:
        return None
    action = rec.get("action") if isinstance(rec.get("action"), Mapping) else {}
    hud = _hud_from_dict(
        action.get("visual_hud") if isinstance(action, Mapping) else None,
        fallback_phase=str(rec.get("phase") or "RECRUIT"),
    )
    som = _som_from_dict(
        action.get("som_slots") if isinstance(action, Mapping) else None
    )
    trigger = reasons[0] if reasons else "turn_start"
    msgs = build_dual_system_prompt(
        str(image_path.resolve()),
        som=som,
        hud=hud,
        trigger_reason=trigger,
        system_prompt=HIERARCHICAL_PLAN_SYSTEM_PROMPT,
        image_format="dataset",
    )
    canonical_plan = {
        "mode": parsed.plan.mode,
        "target_tribe": parsed.plan.target_tribe,
        "queue": list(parsed.plan.queue),
        "roll_budget": parsed.plan.roll_budget,
        "keep_slots": list(parsed.plan.keep_slots),
        "sell_priority": list(parsed.plan.sell_priority),
    }
    assistant_text = (
        f"<think>{parsed.think_text}</think>\n"
        f"<plan>{json.dumps(canonical_plan, ensure_ascii=False)}</plan>"
    )
    msgs.append({"role": "assistant", "content": assistant_text})
    if find_power_log_leakage(msgs):
        return None
    return {
        "id": rid,
        "match_id": rec.get("match_id"),
        "turn": int(rec.get("turn") or 0),
        "step_in_match": int(rec.get("step_in_match") or 0),
        "pure_vision": True,
        "opd_reasons": list(reasons),
        "images": [str(image_path.resolve())],
        "messages": msgs,
    }


async def harvest_vision_opd(
    *,
    turns_jsonl: Path,
    dataset_dir: Path,
    out_replay_jsonl: Path,
    out_opd_jsonl: Path | None = None,
    state_json: Path | None = None,
    base_sft_jsonl: Path | None = None,
    exclude_jsonls: Sequence[Path] = (),
    teacher_env_file: Path | None = None,
    teacher_base_url: str | None = None,
    teacher_api_key: str | None = None,
    teacher_model: str | None = None,
    teacher_extra_headers: Mapping[str, str] | None = None,
    min_placement: int = 5,
    max_turns: int = 40,
    opd_repeat: int = 2,
    concurrency: int = 4,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    if teacher_env_file is not None and teacher_env_file.is_file():
        env_map = load_env_file(teacher_env_file)
        teacher_base_url = (
            teacher_base_url
            or env_map.get("TEACHER_BASE_URL")
            or env_map.get("OPENAI_BASE_URL")
        )
        teacher_api_key = (
            teacher_api_key
            or env_map.get("TEACHER_API_KEY")
            or env_map.get("OPENAI_API_KEY")
        )
        teacher_model = (
            teacher_model or env_map.get("TEACHER_MODEL") or env_map.get("OPENAI_MODEL")
        )

    excluded_match_ids = load_excluded_match_ids(exclude_jsonls)
    state_path = state_json or out_replay_jsonl.with_suffix(".vision_opd_state.json")
    opd_path = out_opd_jsonl or out_replay_jsonl.with_suffix(".vision_opd_rows.jsonl")

    state = load_opd_state(state_path)
    processed_ids = set(str(x) for x in state.get("processed_ids", []))
    existing_opd_rows = list(read_jsonl_records(opd_path)) if opd_path.is_file() else []

    all_turns = list(read_jsonl_records(turns_jsonl)) if turns_jsonl.is_file() else []
    selected, scan_counts, reason_counts = select_vision_opd_candidates(
        all_turns,
        excluded_match_ids=excluded_match_ids,
        processed_ids=processed_ids,
        min_placement=min_placement,
        max_turns=max_turns,
    )

    new_rows: list[dict[str, Any]] = []
    invalid_teacher = 0
    missing_images = 0

    if dry_run:
        for rid, rec, reasons in selected:
            img_path = _resolve_turn_image(rec, dataset_dir)
            if img_path is None:
                missing_images += 1
                continue
            action = rec.get("action") if isinstance(rec.get("action"), Mapping) else {}
            hud = _hud_from_dict(
                action.get("visual_hud") if isinstance(action, Mapping) else None,
                fallback_phase=str(rec.get("phase") or "RECRUIT"),
            )
            som = _som_from_dict(
                action.get("som_slots") if isinstance(action, Mapping) else None
            )
            teacher_out = synthesize_offline_vision_plan(som, hud, reasons)
            row = build_vision_opd_sft_row(
                rec=rec,
                rid=rid,
                reasons=reasons,
                image_path=img_path,
                teacher_text=teacher_out,
            )
            processed_ids.add(rid)
            if row is not None:
                new_rows.append(row)
            else:
                invalid_teacher += 1
    else:
        base_url = (
            teacher_base_url
            or os.environ.get("TEACHER_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
        )
        api_key = (
            teacher_api_key
            or os.environ.get("TEACHER_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        model = (
            teacher_model
            or os.environ.get("TEACHER_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "gpt-4o"
        )
        if not base_url or not api_key:
            raise RuntimeError(
                "Vision OPD requires teacher credentials (--teacher-env-file "
                "or TEACHER_BASE_URL/TEACHER_API_KEY) unless --dry-run"
            )
        sem = asyncio.Semaphore(max(1, int(concurrency)))
        extra_hdrs = {
            str(k): str(v) for k, v in (teacher_extra_headers or {}).items()
        }
        async with httpx.AsyncClient(
            trust_env=False, timeout=90.0, headers=extra_hdrs
        ) as http_client:
            client = AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                http_client=http_client,
            )

            async def _query_one(
                rid: str, rec: dict[str, Any], reasons: list[str]
            ) -> tuple[str, dict[str, Any] | None, bool]:
                img_path = _resolve_turn_image(rec, dataset_dir)
                if img_path is None:
                    return rid, None, True
                action = (
                    rec.get("action") if isinstance(rec.get("action"), Mapping) else {}
                )
                hud = _hud_from_dict(
                    action.get("visual_hud") if isinstance(action, Mapping) else None,
                    fallback_phase=str(rec.get("phase") or "RECRUIT"),
                )
                som = _som_from_dict(
                    action.get("som_slots") if isinstance(action, Mapping) else None
                )
                msgs = build_dual_system_prompt(
                    _encode_data_url(img_path),
                    som=som,
                    hud=hud,
                    trigger_reason=reasons[0] if reasons else "turn_start",
                    system_prompt=HIERARCHICAL_PLAN_SYSTEM_PROMPT,
                    image_format="openai",
                )
                async with sem:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=msgs,  # type: ignore[arg-type]
                        max_tokens=320,
                        temperature=0.2,
                    )
                text = (resp.choices[0].message.content or "").strip()
                row = build_vision_opd_sft_row(
                    rec=rec,
                    rid=rid,
                    reasons=reasons,
                    image_path=img_path,
                    teacher_text=text,
                )
                return rid, row, False

            results = await asyncio.gather(
                *(_query_one(rid, rec, reasons) for rid, rec, reasons in selected),
                return_exceptions=True,
            )
            for item in results:
                if isinstance(item, BaseException):
                    invalid_teacher += 1
                    continue
                rid, row, img_missing = item
                if img_missing:
                    missing_images += 1
                    continue
                processed_ids.add(rid)
                if row is not None:
                    new_rows.append(row)
                else:
                    invalid_teacher += 1

    all_opd_rows = existing_opd_rows + new_rows
    atomic_write_jsonl(opd_path, all_opd_rows)
    merged, base_count = build_merged_replay(
        opd_rows=all_opd_rows,
        base_sft_jsonl=base_sft_jsonl,
        opd_repeat=opd_repeat,
        excluded_match_ids=excluded_match_ids,
        seed=seed,
    )
    atomic_write_jsonl(out_replay_jsonl, merged)

    state["processed_ids"] = sorted(processed_ids)
    state["mistake_breakdown"] = dict(reason_counts)
    atomic_write_text(state_path, json.dumps(state, indent=2) + "\n")

    leaked = sum(1 for r in new_rows if find_power_log_leakage(r.get("messages", [])))
    excluded_overlap = sum(
        1
        for r in merged
        if r.get("match_id") is not None
        and str(r.get("match_id")).strip() in excluded_match_ids
    )
    return {
        "pure_vision_zero_powerlog": True,
        "dry_run": bool(dry_run),
        "scan": scan_counts,
        "reason_counts": dict(reason_counts),
        "selected_candidates": len(selected),
        "new_opd_rows": len(new_rows),
        "total_opd_rows": len(all_opd_rows),
        "base_sft_rows": base_count,
        "merged_replay_rows": len(merged),
        "invalid_teacher_outputs": invalid_teacher,
        "missing_images": missing_images,
        "power_log_leak_rows": leaked,
        "val_leakage_rows": excluded_overlap,
        "out_replay_jsonl": str(out_replay_jsonl),
        "out_opd_jsonl": str(opd_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="100% pure-vision Strategic OPD harvester (zero Power.log)."
    )
    p.add_argument("--turns-jsonl", type=Path, required=True)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--out-replay-jsonl", type=Path, required=True)
    p.add_argument("--out-opd-jsonl", type=Path, default=None)
    p.add_argument("--state-json", type=Path, default=None)
    p.add_argument("--base-sft-jsonl", type=Path, default=None)
    p.add_argument("--exclude-jsonl", action="append", type=Path, default=[])
    p.add_argument("--teacher-env-file", type=Path, default=None)
    p.add_argument("--teacher-base-url", type=str, default=None)
    p.add_argument("--teacher-api-key", type=str, default=None)
    p.add_argument("--teacher-model", type=str, default=None)
    p.add_argument(
        "--archon-base-teacher",
        action="store_true",
        default=False,
        help="Send x-archon-adapter=base and x-archon-record=0 headers",
    )
    p.add_argument("--min-placement", type=int, default=5)
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--opd-repeat", type=int, default=2)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--dry-run", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-stats-json", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    summary = asyncio.run(
        harvest_vision_opd(
            turns_jsonl=args.turns_jsonl,
            dataset_dir=args.dataset_dir,
            out_replay_jsonl=args.out_replay_jsonl,
            out_opd_jsonl=args.out_opd_jsonl,
            state_json=args.state_json,
            base_sft_jsonl=args.base_sft_jsonl,
            exclude_jsonls=args.exclude_jsonl,
            teacher_env_file=args.teacher_env_file,
            teacher_base_url=args.teacher_base_url,
            teacher_api_key=args.teacher_api_key,
            teacher_model=args.teacher_model,
            teacher_extra_headers=(
                {"x-archon-adapter": "base", "x-archon-record": "0"}
                if args.archon_base_teacher
                else None
            ),
            min_placement=args.min_placement,
            max_turns=args.max_turns,
            opd_repeat=args.opd_repeat,
            concurrency=args.concurrency,
            dry_run=args.dry_run,
            seed=args.seed,
        )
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
