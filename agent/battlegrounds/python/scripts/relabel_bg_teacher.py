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
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

from skydive.cards import CardDatabase
from skydive.dataset import read_jsonl_records
from skydive.duplex import build_hybrid_multimodal_prompt
from skydive.power_log import (
    BattlegroundsState,
    DiscoverOption,
    HandCardState,
    HeroState,
    MinionState,
    TimewarpedOffer,
)
from skydive.reward import turn_bucket
from skydive.state_prompt import (
    LegalAction,
    build_prompt,
    generate_legal_actions,
    parse_decision,
)

logger = logging.getLogger(__name__)

_THINK_EXPLICIT_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ACTION_TAG_START_RE = re.compile(r"<action\b", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


def extract_teacher_reasoning(
    content: str, reasoning_content: str | None = None
) -> str:
    m = _THINK_EXPLICIT_RE.search(content or "")
    if m and m.group(1).strip():
        return " ".join(m.group(1).strip().split())
    if isinstance(reasoning_content, str) and reasoning_content.strip():
        return " ".join(reasoning_content.strip().split())[:600]
    text = content or ""
    action_start = _ACTION_TAG_START_RE.search(text)
    if action_start is not None:
        pre = _THINK_TAG_RE.sub("", text[: action_start.start()]).strip()
        if pre:
            return " ".join(pre.split())[:600]
    return ""


def canonicalize_teacher_output(think_body: str, action_id: int) -> str:
    if think_body:
        return f"<think>{think_body}</think>\n<action>{action_id}</action>"
    return f"<action>{action_id}</action>"


def load_env_file(path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    if not path.is_file():
        raise FileNotFoundError(f"Env file not found: {path}")
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def _has_explicit_think(text: str) -> bool:
    return bool(extract_teacher_reasoning(text))


def state_from_board_dict(
    board_state: dict[str, Any],
    card_db: CardDatabase,
) -> BattlegroundsState:
    hero: HeroState | None = None
    raw_hero = board_state.get("hero")
    if isinstance(raw_hero, dict):
        h_cid = str(raw_hero.get("card_id") or "")
        h_info = card_db.resolve(h_cid, fallback_name=str(raw_hero.get("name") or ""))
        hp_cid = str(raw_hero.get("hero_power_card_id") or "")
        hp_name = str(raw_hero.get("hero_power_name") or "")
        hp_text = str(raw_hero.get("hero_power_text") or "")
        if hp_cid:
            hp_info = card_db.resolve(hp_cid, fallback_name=hp_name)
            hp_name = hp_info.name
            hp_text = hp_text or hp_info.text
        hero = HeroState(
            entity_id=int(raw_hero.get("entity_id") or 0),
            card_id=h_cid,
            name=h_info.name,
            health=int(raw_hero.get("health") or 30),
            max_health=int(raw_hero.get("max_health") or 30),
            armor=int(raw_hero.get("armor") or 0),
            damage=int(raw_hero.get("damage") or 0),
            hero_power_id=(
                int(raw_hero["hero_power_id"])
                if raw_hero.get("hero_power_id") is not None
                else None
            ),
            hero_power_card_id=hp_cid,
            hero_power_name=hp_name,
            hero_power_cost=int(raw_hero.get("hero_power_cost") or 0),
            hero_power_exhausted=bool(raw_hero.get("hero_power_exhausted", False)),
            hero_power_passive=bool(raw_hero.get("hero_power_passive", False)),
            hero_power_text=hp_text,
        )

    def _to_minion(raw: dict[str, Any], default_pos: int) -> MinionState:
        cid = str(raw.get("card_id") or "")
        info = card_db.resolve(cid, fallback_name=str(raw.get("name") or ""))
        return MinionState(
            entity_id=int(raw.get("entity_id") or 0),
            card_id=cid,
            name=info.name,
            position=int(raw.get("position") or default_pos),
            atk=int(raw.get("atk") or 0),
            health=int(raw.get("health") or 0),
            max_health=int(raw.get("max_health") or raw.get("health") or 0),
            cost=int(raw.get("cost") if raw.get("cost") is not None else 3),
            tech_level=int(raw.get("tech_level") or info.tech_level or 1),
            minion_type=str(raw.get("minion_type") or info.minion_type or ""),
            keywords=[str(k) for k in (raw.get("keywords") or [])],
            frozen=bool(raw.get("frozen", False)),
            golden=bool(raw.get("golden", False)),
            card_type=str(raw.get("card_type") or info.card_type or "MINION"),
            text=str(raw.get("text") or info.text or ""),
        )

    def _to_hand(raw: dict[str, Any], default_pos: int) -> HandCardState:
        cid = str(raw.get("card_id") or "")
        info = card_db.resolve(cid, fallback_name=str(raw.get("name") or ""))
        return HandCardState(
            entity_id=int(raw.get("entity_id") or 0),
            card_id=cid,
            name=info.name,
            position=int(raw.get("position") or default_pos),
            card_type=str(raw.get("card_type") or info.card_type or "MINION"),
            cost=int(raw.get("cost") or 0),
            atk=int(raw.get("atk") or 0),
            health=int(raw.get("health") or 0),
            minion_type=str(raw.get("minion_type") or info.minion_type or ""),
            keywords=[str(k) for k in (raw.get("keywords") or [])],
            needs_target=bool(raw.get("needs_target", False)),
            text=str(raw.get("text") or info.text or ""),
        )

    def _to_discover(raw: dict[str, Any], idx: int) -> DiscoverOption:
        cid = str(raw.get("card_id") or "")
        info = card_db.resolve(cid, fallback_name=str(raw.get("name") or ""))
        return DiscoverOption(
            entity_id=int(raw.get("entity_id") or 0),
            card_id=cid,
            name=info.name,
            index=int(raw.get("index") if raw.get("index") is not None else idx),
            card_type=str(raw.get("card_type") or info.card_type or "MINION"),
            atk=int(raw.get("atk") or 0),
            health=int(raw.get("health") or 0),
            text=str(raw.get("text") or info.text or ""),
        )

    def _to_tw(raw: dict[str, Any], idx: int) -> TimewarpedOffer:
        cid = str(raw.get("card_id") or "")
        info = card_db.resolve(cid, fallback_name=str(raw.get("name") or ""))
        return TimewarpedOffer(
            entity_id=int(raw.get("entity_id") or 0),
            card_id=cid,
            name=info.name,
            index=int(raw.get("index") if raw.get("index") is not None else idx),
            card_type=str(raw.get("card_type") or info.card_type or "MINION"),
            cost=int(raw.get("cost") if raw.get("cost") is not None else 1),
            atk=int(raw.get("atk") or 0),
            health=int(raw.get("health") or 0),
            tech_level=int(raw.get("tech_level") or info.tech_level or 1),
            minion_type=str(raw.get("minion_type") or info.minion_type or ""),
            keywords=[str(k) for k in (raw.get("keywords") or [])],
            text=str(raw.get("text") or info.text or ""),
        )

    board = [
        _to_minion(m, i)
        for i, m in enumerate(board_state.get("board") or [], start=1)
        if isinstance(m, dict)
    ]
    hand = [
        _to_hand(c, i)
        for i, c in enumerate(board_state.get("hand") or [], start=1)
        if isinstance(c, dict)
    ]
    shop = [
        _to_minion(s, i)
        for i, s in enumerate(board_state.get("shop") or [], start=1)
        if isinstance(s, dict)
    ]
    discover = [
        _to_discover(d, i)
        for i, d in enumerate(board_state.get("discover_options") or [])
        if isinstance(d, dict)
    ]
    tw_cards = [
        _to_tw(c, i)
        for i, c in enumerate(board_state.get("timewarped_cards") or [])
        if isinstance(c, dict)
    ]

    phase = str(board_state.get("phase") or "recruiting")
    if phase not in ("lobby", "hero_select", "recruiting", "combat", "game_over"):
        phase = "recruiting"
    return BattlegroundsState(
        game_id=str(board_state.get("game_id") or ""),
        turn=int(board_state.get("turn") or 1),
        phase=phase,  # type: ignore[arg-type]
        hero=hero,
        gold=int(board_state.get("gold") or 0),
        max_gold=int(board_state.get("max_gold") or 0),
        tavern_tier=int(board_state.get("tavern_tier") or 1),
        upgrade_cost=int(board_state.get("upgrade_cost") or 0),
        refresh_cost=int(board_state.get("refresh_cost") or 1),
        shop_frozen=bool(board_state.get("shop_frozen", False)),
        is_timewarped_shop=bool(board_state.get("is_timewarped_shop", False)),
        chronum_left=int(board_state.get("chronum_left") or 0),
        chronum_max=int(board_state.get("chronum_max") or 0),
        timewarped_cards=tw_cards,
        board=board,
        hand=hand,
        shop=shop,
        discover_options=discover,
        last_combat_hp_delta=int(board_state.get("last_combat_hp_delta") or 0),
        placement=(
            int(board_state["placement"])
            if board_state.get("placement") is not None
            else None
        ),
    )


def enrich_turn_prompt(
    record: dict[str, Any],
    card_db: CardDatabase,
    *,
    max_prompt_tokens: int = 1800,
) -> tuple[list[dict[str, str]], list[LegalAction]] | None:
    board_state = record.get("board_state")
    if not isinstance(board_state, dict):
        return None
    state = state_from_board_dict(board_state, card_db)
    legal_actions = generate_legal_actions(state)
    if not legal_actions:
        return None
    messages = build_prompt(
        state,
        legal_actions,
        max_prompt_tokens=max_prompt_tokens,
    )
    return messages, legal_actions


def stratified_sample_and_split(
    turns: list[dict[str, Any]],
    *,
    max_turns: int = 2500,
    val_matches: int = 15,
    val_max_turns: int = 200,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(turns):
        mid = str(rec.get("match_id") or f"__orphan_{idx}")
        by_match[mid].append(rec)

    match_ids = sorted(by_match.keys())
    rng.shuffle(match_ids)

    n_val = 0
    if val_matches > 0 and len(match_ids) > 1:
        n_val = min(val_matches, max(1, len(match_ids) // 5))
    val_match_ids = set(match_ids[:n_val])

    train_pool: list[dict[str, Any]] = []
    val_pool: list[dict[str, Any]] = []
    for mid in match_ids:
        if mid in val_match_ids:
            val_pool.extend(by_match[mid])
        else:
            train_pool.extend(by_match[mid])

    def _stratified(pool: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        if cap <= 0 or len(pool) <= cap:
            out = list(pool)
            rng.shuffle(out)
            return out
        strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in pool:
            tb = turn_bucket(int(rec.get("turn") or 1))
            pl = rec.get("placement")
            pg = (
                "top4"
                if pl is not None and int(pl) <= 4
                else ("bottom4" if pl is not None else "unknown")
            )
            strata[(tb, pg)].append(rec)
        for items in strata.values():
            rng.shuffle(items)
        keys = sorted(strata.keys())
        selected: list[dict[str, Any]] = []
        while len(selected) < cap:
            progressed = False
            for k in keys:
                if strata[k]:
                    selected.append(strata[k].pop())
                    progressed = True
                    if len(selected) >= cap:
                        break
            if not progressed:
                break
        return selected

    return _stratified(train_pool, max_turns), _stratified(val_pool, val_max_turns)


def _image_to_data_url(image_path: Path) -> str | None:
    if not image_path.is_file():
        return None
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/jpeg"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _load_existing_ids(path: Path) -> set[str]:
    return {
        str(rec["id"])
        for rec in read_jsonl_records(path)
        if rec.get("id") is not None
    }


def _append_jsonl_line(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


async def relabel_split(
    records: list[dict[str, Any]],
    *,
    dataset_dir: Path,
    out_path: Path,
    client: AsyncOpenAI,
    model: str,
    card_db: CardDatabase,
    workers: int = 8,
    max_prompt_tokens: int = 1800,
    max_output_tokens: int = 384,
    temperature: float = 0.2,
    require_think: bool = True,
    include_eval_fields: bool = False,
) -> dict[str, int]:
    done_ids = _load_existing_ids(out_path)
    sem = asyncio.Semaphore(max(1, workers))
    write_lock = asyncio.Lock()
    stats = {
        "total": len(records),
        "skipped_existing": 0,
        "skipped_unactionable": 0,
        "succeeded": 0,
        "invalid_teacher": 0,
        "errors": 0,
    }

    async def _one(rec: dict[str, Any]) -> None:
        rec_id = str(rec.get("id") or "")
        if rec_id and rec_id in done_ids:
            stats["skipped_existing"] += 1
            return
        enriched = enrich_turn_prompt(
            rec, card_db, max_prompt_tokens=max_prompt_tokens
        )
        if enriched is None:
            stats["skipped_unactionable"] += 1
            return
        text_msgs, legal_actions = enriched

        rel_images = [str(p) for p in (rec.get("images") or []) if p]
        api_messages: list[dict[str, Any]] = list(text_msgs)
        kept_images: list[str] = []
        if rel_images:
            img_rel = rel_images[0]
            img_abs = (
                Path(img_rel)
                if Path(img_rel).is_absolute()
                else dataset_dir / img_rel
            )
            data_url = _image_to_data_url(img_abs)
            if data_url is not None:
                api_messages = build_hybrid_multimodal_prompt(text_msgs, data_url)
                kept_images = [img_rel]

        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=api_messages,  # type: ignore[arg-type]
                    max_tokens=max_output_tokens,
                    temperature=temperature,
                )
            except Exception as exc:
                stats["errors"] += 1
                logger.warning(
                    "Teacher call failed for id=%s: %s: %s",
                    rec_id,
                    type(exc).__name__,
                    exc,
                )
                return

        msg_obj = resp.choices[0].message
        content = (msg_obj.content or "").strip()
        reasoning_content = getattr(msg_obj, "reasoning_content", None)
        parsed = parse_decision(content, legal_actions)
        think_body = extract_teacher_reasoning(content, reasoning_content)
        if (
            not parsed.valid
            or parsed.action is None
            or (require_think and not think_body)
        ):
            stats["invalid_teacher"] += 1
            return

        canonical_assistant = canonicalize_teacher_output(
            think_body, parsed.action.action_id
        )

        user_text = text_msgs[1]["content"]
        user_content: Any
        if kept_images:
            user_content = [
                {"type": "image", "image": kept_images[0]},
                {"type": "text", "text": user_text},
            ]
        else:
            user_content = user_text

        row: dict[str, Any] = {
            "id": rec_id,
            "match_id": rec.get("match_id"),
            "turn": rec.get("turn"),
            "step_in_match": rec.get("step_in_match"),
            "placement": rec.get("placement"),
            "teacher_model": model,
            "images": kept_images,
            "messages": [
                {"role": "system", "content": text_msgs[0]["content"]},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": canonical_assistant},
            ],
        }
        if include_eval_fields:
            row["teacher_action_id"] = parsed.action.action_id
            row["teacher_action_type"] = parsed.action.action_type
            row["teacher_action_label"] = parsed.action.label
            row["legal_actions"] = [a.to_dict() for a in legal_actions]
            row["board_state"] = rec.get("board_state") or {}

        async with write_lock:
            _append_jsonl_line(out_path, row)
            if rec_id:
                done_ids.add(rec_id)
            stats["succeeded"] += 1

    await asyncio.gather(*(_one(r) for r in records))
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/Volumes/workspace/bg-rl-live/sft-dataset"),
        help="Input Battlegrounds SFT dataset directory containing sft_turns.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for train_sft.jsonl and val_replay.jsonl",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env file with TEACHER_BASE_URL, TEACHER_MODEL, TEACHER_API_KEY",
    )
    parser.add_argument("--base-url", default=None, help="Override TEACHER_BASE_URL")
    parser.add_argument("--model", default=None, help="Override TEACHER_MODEL")
    parser.add_argument("--cards-json", type=Path, default=None)
    parser.add_argument("--max-turns", type=int, default=2500)
    parser.add_argument("--val-matches", type=int, default=15)
    parser.add_argument("--val-max-turns", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-prompt-tokens", type=int, default=1800)
    parser.add_argument("--max-output-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser


async def _run_async(args: argparse.Namespace) -> dict[str, Any]:
    env_vals: dict[str, str] = {}
    if args.env_file is not None:
        env_vals = load_env_file(args.env_file)
    base_url = (
        args.base_url
        or env_vals.get("TEACHER_BASE_URL")
        or os.environ.get("TEACHER_BASE_URL")
    )
    model = (
        args.model
        or env_vals.get("TEACHER_MODEL")
        or os.environ.get("TEACHER_MODEL")
    )
    api_key = (
        env_vals.get("TEACHER_API_KEY")
        or os.environ.get("TEACHER_API_KEY")
    )
    if not base_url or not model or not api_key:
        raise RuntimeError(
            "Missing Teacher config: provide TEACHER_BASE_URL, TEACHER_MODEL, "
            "and TEACHER_API_KEY via environment or --env-file"
        )

    turns = read_jsonl_records(args.dataset_dir / "sft_turns.jsonl")
    if not turns:
        raise RuntimeError(f"No turns found in {args.dataset_dir / 'sft_turns.jsonl'}")

    train_turns, val_turns = stratified_sample_and_split(
        turns,
        max_turns=args.max_turns,
        val_matches=args.val_matches,
        val_max_turns=args.val_max_turns,
        seed=args.seed,
    )
    card_db = CardDatabase(cache_path=args.cards_json)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_sft.jsonl"
    val_path = out_dir / "val_replay.jsonl"

    http = httpx.AsyncClient(
        trust_env=False, timeout=httpx.Timeout(120.0, connect=15.0)
    )
    client = AsyncOpenAI(
        base_url=base_url, api_key=api_key, max_retries=2, http_client=http
    )
    try:
        train_stats = await relabel_split(
            train_turns,
            dataset_dir=args.dataset_dir,
            out_path=train_path,
            client=client,
            model=model,
            card_db=card_db,
            workers=args.workers,
            max_prompt_tokens=args.max_prompt_tokens,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
            include_eval_fields=False,
        )
        val_stats = await relabel_split(
            val_turns,
            dataset_dir=args.dataset_dir,
            out_path=val_path,
            client=client,
            model=model,
            card_db=card_db,
            workers=args.workers,
            max_prompt_tokens=args.max_prompt_tokens,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
            include_eval_fields=True,
        )
    finally:
        await client.close()
        await http.aclose()

    return {
        "teacher_base_url": base_url,
        "teacher_model": model,
        "dataset_dir": str(args.dataset_dir),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "train": train_stats,
        "val": val_stats,
    }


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
