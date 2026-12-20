"""Multimodal SFT dataset recorder for Hearthstone Battlegrounds online RL.

Self-contained, append-only, crash-safe directory layout under ``dataset_dir``::

    dataset_dir/
      images/<match_id>/t<turn:02d>_s<step:04d>.jpg
      episodes_live/<match_id>.jsonl
      episodes.jsonl
      sft_turns.jsonl

All file I/O is non-fatal (errors are caught and logged as warnings) so dataset
recording can never interrupt a 7x24 online RL loop.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DATASET_SCHEMA_VERSION = "1.0"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_match_id(match_id: str) -> str:
    """Return a filesystem-safe directory/file stem for ``match_id``."""
    cleaned = _SAFE_NAME_RE.sub("_", str(match_id or "").strip()).strip("._")
    return cleaned or "unknown_match"


def read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Read valid JSON object lines from ``path``, skipping corrupt/blank lines."""
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Skipping malformed JSONL line %d in %s: %s",
                        line_no,
                        path,
                        exc,
                    )
                    continue
                if isinstance(parsed, dict):
                    records.append(parsed)
    except OSError as exc:
        logger.warning("Failed reading JSONL file %s: %s", path, exc)
    return records


def _coerce_hero_name(hero: Any) -> str:
    if hero is None:
        return ""
    if isinstance(hero, str):
        return hero.strip()
    if isinstance(hero, dict):
        return str(hero.get("name") or "").strip()
    name = getattr(hero, "name", None)
    return str(name).strip() if name is not None else str(hero).strip()


class BattlegroundsSFTDatasetRecorder:
    """Append-only, crash-safe multimodal SFT dataset recorder for gameplay turns."""

    def __init__(
        self,
        dataset_dir: Path | str,
        model_name: str = "",
        mode: str = "vm",
        duplex: bool = True,
        run_id: str | None = None,
        adapter_path: Path | str | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.model_name = str(model_name or "")
        self.mode = str(mode or "vm")
        self.duplex = bool(duplex)
        self.run_id = (
            str(run_id)
            if run_id
            else (
                f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
                f"-{uuid.uuid4().hex[:8]}"
            )
        )
        self.adapter_path = str(adapter_path) if adapter_path else ""

        self.images_dir = self.dataset_dir / "images"
        self.episodes_live_dir = self.dataset_dir / "episodes_live"
        self.episodes_path = self.dataset_dir / "episodes.jsonl"
        self.sft_turns_path = self.dataset_dir / "sft_turns.jsonl"

        self._ensure_base_dirs()

    def _ensure_base_dirs(self) -> bool:
        try:
            self.dataset_dir.mkdir(parents=True, exist_ok=True)
            self.images_dir.mkdir(parents=True, exist_ok=True)
            self.episodes_live_dir.mkdir(parents=True, exist_ok=True)
            return True
        except OSError as exc:
            logger.warning(
                "SFT dataset directory initialization failed for %s: %s",
                self.dataset_dir,
                exc,
            )
            return False

    def live_episode_path(self, match_id: str) -> Path:
        return self.episodes_live_dir / f"{sanitize_match_id(match_id)}.jsonl"

    def has_live_match(self, match_id: str) -> bool:
        try:
            return self.live_episode_path(match_id).is_file()
        except OSError:
            return False

    def _save_keyframe(
        self,
        *,
        match_id: str,
        turn: int,
        step_in_match: int,
        image_bytes: bytes | None,
    ) -> str | None:
        if not image_bytes:
            return None
        safe_mid = sanitize_match_id(match_id)
        rel_path = f"images/{safe_mid}/t{int(turn):02d}_s{int(step_in_match):04d}.jpg"
        abs_path = self.dataset_dir / rel_path
        try:
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = abs_path.with_suffix(".jpg.tmp")
            with tmp_path.open("wb") as fh:
                fh.write(image_bytes)
                fh.flush()
            tmp_path.replace(abs_path)
            return rel_path
        except OSError as exc:
            logger.warning(
                "Failed saving SFT keyframe %s (falling back to text-only): %s",
                abs_path,
                exc,
            )
            return None

    def record_turn(
        self,
        *,
        match_id: str,
        turn: int,
        step_in_match: int,
        system_prompt: str,
        user_prompt: str,
        raw_response: str,
        think_text: str,
        action: dict[str, Any],
        valid_action: bool,
        phase: str,
        hero: Any = "",
        board_state: dict[str, Any] | None = None,
        policy_version: str = "v0",
        adapter_path: Path | str | None = None,
        image_bytes: bytes | None = None,
        timestamp: str | None = None,
        response_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Record one gameplay decision immediately into crash-safe live staging."""
        try:
            if not self._ensure_base_dirs():
                return None

            turn_int = int(turn)
            step_int = int(step_in_match)
            rel_image = self._save_keyframe(
                match_id=match_id,
                turn=turn_int,
                step_in_match=step_int,
                image_bytes=image_bytes,
            )
            images: list[str] = [rel_image] if rel_image else []
            user_content: Any
            if rel_image:
                user_content = [
                    {"type": "image", "image": rel_image},
                    {"type": "text", "text": str(user_prompt)},
                ]
            else:
                user_content = str(user_prompt)

            messages = [
                {"role": "system", "content": str(system_prompt)},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": str(raw_response)},
            ]
            eff_adapter = (
                str(adapter_path) if adapter_path is not None else self.adapter_path
            )
            record: dict[str, Any] = {
                "id": f"{match_id}:t{turn_int}:s{step_int}",
                "match_id": str(match_id),
                "run_id": self.run_id,
                "turn": turn_int,
                "step_in_match": step_int,
                "timestamp": timestamp or _utc_now(),
                "policy_version": str(policy_version),
                "model_name": self.model_name,
                "adapter_path": eff_adapter,
                "mode": self.mode,
                "duplex": self.duplex,
                "hero": _coerce_hero_name(hero),
                "phase": str(phase),
                "placement": None,
                "is_top4": None,
                "turn_reward": None,
                "match_final_reward": None,
                "valid_action": bool(valid_action),
                "action": dict(action) if isinstance(action, dict) else {},
                "think_text": str(think_text or ""),
                "raw_response": str(raw_response or ""),
                "board_state": (
                    dict(board_state) if isinstance(board_state, dict) else {}
                ),
                "images": images,
                "messages": messages,
            }
            if response_id is not None:
                record["_response_id"] = str(response_id)

            live_path = self.live_episode_path(match_id)
            line = json.dumps(record, ensure_ascii=False) + "\n"
            with live_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            return record
        except Exception as exc:
            logger.warning(
                "SFT record_turn failed (non-fatal) match=%s turn=%s step=%s: %s: %s",
                match_id,
                turn,
                step_in_match,
                type(exc).__name__,
                exc,
            )
            return None

    def _lookup_turn_reward(
        self,
        rec: dict[str, Any],
        idx: int,
        turn_rewards: dict[int, float] | dict[str, float] | list[float] | None,
        default_reward: float,
    ) -> float:
        if turn_rewards is None:
            return float(default_reward)
        if isinstance(turn_rewards, list):
            if 0 <= idx < len(turn_rewards):
                return float(turn_rewards[idx])
            return float(default_reward)
        if isinstance(turn_rewards, dict):
            step_key = int(rec.get("step_in_match", idx))
            if step_key in turn_rewards:
                return float(turn_rewards[step_key])  # type: ignore[index]
            if str(step_key) in turn_rewards:
                return float(turn_rewards[str(step_key)])  # type: ignore[index]
            rid = rec.get("_response_id")
            if rid is not None and rid in turn_rewards:
                return float(turn_rewards[rid])  # type: ignore[index]
            rec_id = rec.get("id")
            if rec_id is not None and rec_id in turn_rewards:
                return float(turn_rewards[rec_id])  # type: ignore[index]
        return float(default_reward)

    def finalize_match(
        self,
        *,
        match_id: str,
        started_at: str,
        ended_at: str | None = None,
        hero: Any = "",
        placement: int | None = None,
        final_turn: int = 0,
        final_reward: float = 0.0,
        turn_rewards: dict[int, float] | dict[str, float] | list[float] | None = None,
        policy_version: str = "v0",
        adapter_path: Path | str | None = None,
    ) -> dict[str, Any] | None:
        """Backfill match outcome onto staged turns, commit to JSONL, clean staging."""
        try:
            if not self._ensure_base_dirs():
                return None

            live_path = self.live_episode_path(match_id)
            staged_turns = read_jsonl_records(live_path)
            is_top4: bool | None = (
                bool(1 <= int(placement) <= 4) if placement is not None else None
            )
            placement_val: int | None = (
                int(placement) if placement is not None else None
            )
            final_reward_val = float(final_reward)
            hero_name = _coerce_hero_name(hero)
            eff_adapter = (
                str(adapter_path) if adapter_path is not None else self.adapter_path
            )

            finalized_turns: list[dict[str, Any]] = []
            for idx, raw_rec in enumerate(staged_turns):
                rec = dict(raw_rec)
                turn_rew = self._lookup_turn_reward(
                    rec, idx, turn_rewards, default_reward=0.0
                )
                rec.pop("_response_id", None)
                rec["placement"] = placement_val
                rec["is_top4"] = is_top4
                rec["turn_reward"] = turn_rew
                rec["match_final_reward"] = final_reward_val
                if not rec.get("hero") and hero_name:
                    rec["hero"] = hero_name
                finalized_turns.append(rec)

            if finalized_turns:
                with self.sft_turns_path.open("a", encoding="utf-8") as fh:
                    for rec in finalized_turns:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError:
                        pass

            turns_count = len(finalized_turns)
            valid_actions_count = sum(
                1 for r in finalized_turns if r.get("valid_action") is True
            )
            if turns_count > 0:
                avg_reward = (
                    sum(float(r.get("turn_reward") or 0.0) for r in finalized_turns)
                    / turns_count
                )
                inferred_final_turn = max(
                    int(final_turn),
                    max(int(r.get("turn") or 0) for r in finalized_turns),
                )
            else:
                avg_reward = final_reward_val
                inferred_final_turn = int(final_turn)

            episode_summary: dict[str, Any] = {
                "match_id": str(match_id),
                "run_id": self.run_id,
                "started_at": str(started_at),
                "ended_at": str(ended_at or _utc_now()),
                "hero": hero_name,
                "placement": placement_val,
                "is_top4": is_top4,
                "final_turn": inferred_final_turn,
                "turns_count": turns_count,
                "valid_actions_count": valid_actions_count,
                "avg_reward": avg_reward,
                "final_reward": final_reward_val,
                "policy_version": str(policy_version),
                "model_name": self.model_name,
                "adapter_path": eff_adapter,
                "mode": self.mode,
                "duplex": self.duplex,
                "dataset_schema_version": DATASET_SCHEMA_VERSION,
            }

            with self.episodes_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(episode_summary, ensure_ascii=False) + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass

            if live_path.exists():
                try:
                    live_path.unlink()
                except OSError as exc:
                    logger.warning(
                        "Failed removing live staging file %s: %s", live_path, exc
                    )

            return episode_summary
        except Exception as exc:
            logger.warning(
                "SFT finalize_match failed (non-fatal) match=%s: %s: %s",
                match_id,
                type(exc).__name__,
                exc,
            )
            return None
