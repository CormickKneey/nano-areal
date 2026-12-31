#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import signal
import sys
import time
from collections.abc import Awaitable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import httpx

from skydive.agent import BattlegroundsAgent
from skydive.archon import DEFAULT_ARCHON_URL, ArchonClient, ArchonError
from skydive.dataset import BattlegroundsSFTDatasetRecorder
from skydive.duplex import (
    build_duplex_telemetry,
    build_stream_telemetry,
    validate_bilibili_room_id,
)
from skydive.executor import create_executor
from skydive.playbook import PlaybookStore
from skydive.plugin import normalize_policy_mode
from skydive.power_log import PowerLogTailer
from skydive.reward import build_turn_group_ids
from skydive.telemetry import (
    SupabaseTelemetryClient,
    normalize_telemetry_algorithm,
    read_live_stream_url,
    validate_live_stream_url,
)

logger = logging.getLogger(__name__)

RL_TASK = "battlegrounds"

ALGORITHM_MAP: dict[str, str] = {
    "grpo": "grpo",
    "dr_grpo": "drgrpo",
    "drgrpo": "drgrpo",
    "cispo": "cispo",
    "gspo": "gspo",
}


def normalize_algorithm(name: str) -> str:
    key = name.strip().lower()
    if key not in ALGORITHM_MAP:
        raise ValueError(
            f"Unsupported algorithm {name!r}; choose from {sorted(ALGORITHM_MAP)}"
        )
    return ALGORITHM_MAP[key]


class MatchStep(NamedTuple):
    response_id: str
    reward: float
    turn: int
    state_changed: bool = True
    action_valid: bool = True
    info: dict[str, float] | None = None


class CrossMatchEmaBaseline:
    def __init__(self, alpha: float = 0.15, min_std: float = 0.15, clip: float = 3.0):
        self.alpha = max(0.01, min(1.0, float(alpha)))
        self.min_std = max(1e-4, float(min_std))
        self.clip = max(0.5, float(clip))
        self.mean: dict[str, float] = {}
        self.var: dict[str, float] = {}

    def advantage(self, bucket: str, reward: float) -> float:
        m = self.mean.get(bucket, 0.0)
        v = self.var.get(bucket, self.min_std * self.min_std)
        std = max(self.min_std, math.sqrt(max(v, 0.0)))
        adv = (float(reward) - m) / std
        return max(-self.clip, min(self.clip, round(adv, 6)))

    def update(self, bucket_rewards: Sequence[tuple[str, float]]) -> None:
        by_bucket: dict[str, list[float]] = {}
        for bucket, reward in bucket_rewards:
            by_bucket.setdefault(bucket, []).append(float(reward))
        for bucket, vals in by_bucket.items():
            batch_mean = sum(vals) / len(vals)
            prev_m = self.mean.get(bucket, 0.0)
            prev_v = self.var.get(bucket, self.min_std * self.min_std)
            new_m = (1.0 - self.alpha) * prev_m + self.alpha * batch_mean
            batch_var = sum((x - new_m) ** 2 for x in vals) / len(vals)
            new_v = (1.0 - self.alpha) * prev_v + self.alpha * batch_var
            self.mean[bucket] = new_m
            self.var[bucket] = new_v


T = TypeVar("T")


def _reward_of(item: Any) -> float:
    return float(item.reward)


def subsample_trajectories(items: Sequence[T], max_trajs: int) -> list[T]:
    if max_trajs <= 0 or len(items) <= max_trajs:
        return list(items)
    if max_trajs == 1:
        return [items[-1]]

    n = len(items)
    indices = [round(i * (n - 1) / (max_trajs - 1)) for i in range(max_trajs)]

    full_rewards = {round(_reward_of(t), 6) for t in items}
    sel_rewards = {round(_reward_of(items[i]), 6) for i in indices}
    if len(full_rewards) > 1 and len(sel_rewards) <= 1 and max_trajs >= 3:
        base_r = _reward_of(items[indices[0]])
        chosen_set = set(indices)
        best_idx = max(
            (i for i in range(n) if i not in chosen_set),
            key=lambda i: abs(_reward_of(items[i]) - base_r),
        )
        replace_slot = min(
            range(1, len(indices) - 1),
            key=lambda slot: abs(indices[slot] - best_idx),
        )
        indices[replace_slot] = best_idx
        indices.sort()

    return [items[i] for i in indices]


def build_match_steps(
    response_ids: Sequence[str],
    step_turns: Sequence[int],
    rewards: dict[str, float],
    *,
    step_state_changed: Sequence[bool] | None = None,
    step_action_valid: Sequence[bool] | None = None,
    step_info: Mapping[str, Mapping[str, float]] | None = None,
) -> list[MatchStep]:
    turns = list(step_turns) if len(step_turns) == len(response_ids) else []
    changed = (
        list(step_state_changed)
        if step_state_changed is not None
        and len(step_state_changed) == len(response_ids)
        else []
    )
    valid = (
        list(step_action_valid)
        if step_action_valid is not None and len(step_action_valid) == len(response_ids)
        else []
    )
    steps: list[MatchStep] = []
    for idx, rid in enumerate(response_ids):
        reward = float(rewards.get(rid, 0.0))
        if not math.isfinite(reward):
            reward = 0.0
        raw_info = step_info.get(rid) if step_info is not None else None
        clean_info: dict[str, float] | None = None
        if isinstance(raw_info, Mapping) and raw_info:
            filtered = {
                str(k): float(v) for k, v in raw_info.items() if math.isfinite(float(v))
            }
            if filtered:
                clean_info = filtered
        steps.append(
            MatchStep(
                rid,
                reward,
                int(turns[idx]) if turns else 1,
                bool(changed[idx]) if changed else True,
                bool(valid[idx]) if valid else True,
                clean_info,
            )
        )
    return steps


def build_group_episodes(
    steps: Sequence[MatchStep],
    *,
    placement: int | None = None,
    ema_baseline: CrossMatchEmaBaseline | None = None,
) -> list[dict[str, Any]]:
    group_ids = build_turn_group_ids([s.turn for s in steps])
    outcome: str | None = None
    if placement is not None:
        outcome = f"top4:p{placement}" if placement <= 4 else f"bottom4:p{placement}"
    episodes: list[dict[str, Any]] = []
    for s, gid in zip(steps, group_ids):
        ep: dict[str, Any] = {
            "id": s.response_id,
            "reward": s.reward,
            "group": gid,
            "state_changed": s.state_changed,
            "action_valid": s.action_valid,
            "decision_kind": "gameplay",
        }
        if s.info:
            ep["info"] = dict(s.info)
        if outcome is not None:
            ep["episode_outcome"] = outcome
        if ema_baseline is not None:
            ep["advantage"] = ema_baseline.advantage(gid, s.reward)
        episodes.append(ep)
    if ema_baseline is not None and steps:
        ema_baseline.update([(gid, s.reward) for s, gid in zip(steps, group_ids)])
    return episodes


def should_tail_from_end(mode: str, *, from_beginning: bool = False) -> bool:
    if mode in ("vm", "local"):
        return not bool(from_beginning)
    return False


def build_power_log_tailer(
    mode: str,
    power_log: Path | str | None = None,
    *,
    from_beginning: bool = False,
) -> PowerLogTailer | None:
    from_end = should_tail_from_end(mode, from_beginning=from_beginning)
    if mode in ("vm", "local"):
        return PowerLogTailer(power_log, from_end=from_end)
    if power_log is not None:
        return PowerLogTailer(power_log, from_end=False)
    return None


def training_step_row_fields(last_step: dict[str, Any]) -> dict[str, float]:
    train = last_step.get("train") if isinstance(last_step.get("train"), dict) else {}
    loss = train.get("loss") if isinstance(train.get("loss"), dict) else {}

    def _num(value: Any, default: float = 0.0) -> float:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return default
        return out if math.isfinite(out) else default

    return {
        "policy_loss": _num(loss.get("loss")),
        "kl_divergence": _num(loss.get("kl")),
        "avg_reward": _num(last_step.get("reward_mean", loss.get("reward_mean"))),
        "avg_advantage": 0.0,
        "duration_seconds": _num(last_step.get("step_s")),
        "peak_memory_gb": 0.0,
    }


async def _until_stopped(
    awaitable: Awaitable[T], stop_event: asyncio.Event
) -> tuple[bool, T | None]:
    task = asyncio.ensure_future(awaitable)
    stopper = asyncio.ensure_future(stop_event.wait())
    try:
        await asyncio.wait({task, stopper}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stopper.cancel()
    if task.done():
        return True, task.result()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.debug("Cancelled call raised", exc_info=True)
    return False, None


async def _sleep_unless_stopped(stop_event: asyncio.Event, seconds: float) -> None:
    if seconds <= 0.0:
        return
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        pass


async def run_online_rl(
    args: argparse.Namespace,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / "battlegrounds.sqlite3"
    dataset_dir_arg = getattr(args, "dataset_dir", None)
    dataset_dir = (
        Path(dataset_dir_arg).resolve()
        if dataset_dir_arg is not None
        else (output_dir / "sft_dataset")
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_stop(signum: int) -> None:
        stop_event.set()
        print(
            json.dumps({"event": "signal_received", "signal": signum}),
            flush=True,
        )

    installed_signals: list[int] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop, sig)
            installed_signals.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            pass

    start_mono = time.monotonic()
    algorithm = normalize_algorithm(args.algorithm)
    telemetry_algorithm = normalize_telemetry_algorithm(algorithm)
    telemetry = SupabaseTelemetryClient(db_path)
    playbook = PlaybookStore(db_path)
    executor = create_executor(
        args.mode,
        vm_url=args.vm_url,
        vm_token=args.vm_token,
        idle_guard_seconds=args.idle_guard_seconds,
    )
    policy_mode = normalize_policy_mode(getattr(args, "policy_mode", "hybrid"))
    tailer = (
        None
        if policy_mode == "dual-vision"
        else build_power_log_tailer(
            args.mode,
            args.power_log,
            from_beginning=bool(getattr(args, "from_beginning", False)),
        )
    )

    owns_http = http_client is None
    http = http_client or httpx.AsyncClient(
        trust_env=False, timeout=httpx.Timeout(600.0, connect=10.0)
    )
    api_key = getattr(args, "archon_api_key", None) or None
    archon = ArchonClient(args.archon_url, api_key=api_key, http_client=http)

    duplex_enabled = bool(getattr(args, "duplex", False))
    multimodal_train = bool(getattr(args, "multimodal_train", False))
    attach_frames = multimodal_train or policy_mode in ("vision-only", "dual-vision")
    capture_hz = float(getattr(args, "capture_hz", 2.5))
    frame_diff_threshold = float(getattr(args, "frame_diff_threshold", 0.025))
    scene_cut_threshold = float(getattr(args, "scene_cut_threshold", 0.12))
    max_idle_interval_s = float(getattr(args, "max_idle_interval_s", 4.0))
    visual_ui_grounding = bool(getattr(args, "visual_ui_grounding", True))
    stream_bilibili_room = validate_bilibili_room_id(
        getattr(args, "stream_bilibili_room", None)
    )
    stream_url_file = getattr(args, "stream_url_file", None)
    stream_live_url = getattr(args, "stream_live_url", None)
    if stream_live_url and validate_live_stream_url(stream_live_url) is None:
        logger.warning(
            "Ignoring invalid --stream-live-url %r (must be HTTPS trycloudflare.com, "
            "cormick.tech, or /stream.mjpg|/frame.jpg)",
            stream_live_url,
        )

    def _current_stream_telemetry() -> dict[str, Any] | None:
        return build_stream_telemetry(
            bilibili_room_id=stream_bilibili_room,
            youtube_video_id=getattr(args, "stream_youtube_id", None),
            live_mjpeg_url=read_live_stream_url(stream_url_file, stream_live_url),
        )

    def _base_status_board() -> dict[str, Any]:
        stream_telemetry = _current_stream_telemetry()
        if not duplex_enabled and stream_telemetry is None:
            return {}
        return {
            "duplex": build_duplex_telemetry(
                enabled=duplex_enabled,
                capture_hz=capture_hz if duplex_enabled else 0.0,
                multimodal_train=multimodal_train,
                visual_mode=(
                    "visual"
                    if policy_mode in ("vision-only", "dual-vision")
                    else (
                        ("hybrid" if attach_frames else "text")
                        if duplex_enabled
                        else "text"
                    )
                ),
                stream=stream_telemetry,
            )
        }

    is_live_mode = args.mode in ("vm", "local")
    eval_only = bool(getattr(args, "eval_only", False))
    process_reward_weight = float(getattr(args, "process_reward_weight", 0.0))
    return_gamma = float(getattr(args, "return_gamma", 1.0))
    jepa_gae_weight = float(getattr(args, "jepa_gae_weight", 0.5))
    gae_lambda = float(getattr(args, "gae_lambda", 0.95))
    jepa_fast_exec = bool(getattr(args, "jepa_fast_exec", True))
    hierarchical_plan_prompt = bool(getattr(args, "hierarchical_plan_prompt", False))
    opd_every_matches = int(getattr(args, "opd_every_matches", 0) or 0)
    opd_out_replay = getattr(args, "opd_out_replay_jsonl", None)
    opd_base_sft = getattr(args, "opd_base_sft_jsonl", None)
    opd_exclude = getattr(args, "opd_exclude_jsonl", None)
    opd_teacher_env = getattr(args, "opd_teacher_env_file", None)
    opd_max_turns = int(getattr(args, "opd_max_turns", 40) or 40)
    opd_repeat = int(getattr(args, "opd_repeat", 2) or 2)
    opd_task: asyncio.Task[None] | None = None
    vision_opd_every_matches = int(getattr(args, "vision_opd_every_matches", 0) or 0)
    vision_opd_out_replay = getattr(args, "vision_opd_out_replay_jsonl", None)
    vision_opd_base_sft = getattr(args, "vision_opd_base_sft_jsonl", None)
    vision_opd_exclude = getattr(args, "vision_opd_exclude_jsonl", None)
    vision_opd_teacher_env = getattr(args, "vision_opd_teacher_env_file", None)
    vision_opd_max_turns = int(getattr(args, "vision_opd_max_turns", 40) or 40)
    vision_opd_repeat = int(getattr(args, "vision_opd_repeat", 2) or 2)
    vision_opd_task: asyncio.Task[None] | None = None
    use_ema_baseline = bool(getattr(args, "ema_baseline", False))
    ema_baseline = (
        CrossMatchEmaBaseline(alpha=float(getattr(args, "ema_alpha", 0.15)))
        if use_ema_baseline
        else None
    )
    max_matches = int(getattr(args, "max_matches", 0))
    max_trajs_per_match = int(getattr(args, "max_trajs_per_match", 16))
    retry_delay_s = float(getattr(args, "live_error_retry_s", 10.0))
    temperature = float(getattr(args, "temperature", 0.7))
    top_p = float(getattr(args, "top_p", 0.85))
    seed_base = int(getattr(args, "seed", 0))

    policy_version = 0
    training_step = 0
    seen_steps = 0
    pending_matches: list[tuple[int | None, int]] = []
    attempt = 0
    summary: dict[str, Any] = {
        "mode": args.mode,
        "policy_mode": policy_mode,
        "eval_only": eval_only,
        "ema_baseline": use_ema_baseline,
        "process_reward_weight": process_reward_weight,
        "return_gamma": return_gamma,
        "jepa_gae_weight": jepa_gae_weight,
        "gae_lambda": gae_lambda,
        "jepa_fast_exec": jepa_fast_exec,
        "algorithm": algorithm,
        "archon_url": archon.root_url,
        "model_name": None,
        "temperature": temperature,
        "duplex": duplex_enabled,
        "multimodal_train": multimodal_train,
        "policy_version": 0,
        "matches_completed": 0,
        "match_attempts": 0,
        "groups_submitted": 0,
        "episodes_submitted": 0,
        "trajectories_submitted": 0,
        "episodes_missing": 0,
        "episodes_discarded": 0,
        "placements": [],
        "dataset_dir": str(dataset_dir),
        "stopped_reason": None,
        "training_steps": [],
        "archon_status": None,
        "opd_runs_triggered": 0,
        "vision_opd_runs_triggered": 0,
    }

    async def _run_opd_harvest_bg() -> None:
        if opd_out_replay is None:
            return
        script_path = Path(__file__).resolve().parent / "harvest_bg_opd.py"
        cmd = [
            sys.executable,
            "-u",
            str(script_path),
            "--turns-jsonl",
            str(dataset_dir / "sft_turns.jsonl"),
            "--dataset-dir",
            str(dataset_dir),
            "--out-replay-jsonl",
            str(opd_out_replay),
            "--max-turns",
            str(opd_max_turns),
            "--opd-repeat",
            str(opd_repeat),
        ]
        if opd_base_sft is not None:
            cmd.extend(["--base-sft-jsonl", str(opd_base_sft)])
        if opd_exclude is not None:
            cmd.extend(["--exclude-jsonl", str(opd_exclude)])
        if opd_teacher_env is not None:
            cmd.extend(["--teacher-env-file", str(opd_teacher_env)])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await proc.communicate()
        except asyncio.CancelledError:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                proc.kill()
            raise
        if proc.returncode == 0:
            logger.info(
                "Background OPD harvest completed: %s",
                stdout.decode("utf-8", errors="replace").strip()[-400:],
            )
        else:
            logger.warning(
                "Background OPD harvest exited with rc=%s: %s",
                proc.returncode,
                stderr.decode("utf-8", errors="replace").strip()[-400:],
            )

    def _maybe_trigger_opd() -> None:
        nonlocal opd_task
        if opd_every_matches <= 0 or opd_out_replay is None:
            return
        if summary["matches_completed"] <= 0:
            return
        if summary["matches_completed"] % opd_every_matches != 0:
            return
        if opd_task is not None and not opd_task.done():
            logger.info("Skipping OPD trigger: prior harvest still running")
            return
        summary["opd_runs_triggered"] += 1
        opd_task = asyncio.create_task(_run_opd_harvest_bg())

    async def _run_vision_opd_harvest_bg() -> None:
        if vision_opd_out_replay is None:
            return
        script_path = Path(__file__).resolve().parent / "harvest_bg_vision_opd.py"
        cmd = [
            sys.executable,
            "-u",
            str(script_path),
            "--turns-jsonl",
            str(dataset_dir / "sft_turns.jsonl"),
            "--dataset-dir",
            str(dataset_dir),
            "--out-replay-jsonl",
            str(vision_opd_out_replay),
            "--max-turns",
            str(vision_opd_max_turns),
            "--opd-repeat",
            str(vision_opd_repeat),
        ]
        if vision_opd_base_sft is not None:
            cmd.extend(["--base-sft-jsonl", str(vision_opd_base_sft)])
        if vision_opd_exclude is not None:
            cmd.extend(["--exclude-jsonl", str(vision_opd_exclude)])
        if vision_opd_teacher_env is not None:
            cmd.extend(["--teacher-env-file", str(vision_opd_teacher_env)])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await proc.communicate()
        except asyncio.CancelledError:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                proc.kill()
            raise
        if proc.returncode == 0:
            logger.info(
                "Background Vision OPD harvest completed: %s",
                stdout.decode("utf-8", errors="replace").strip()[-400:],
            )
        else:
            logger.warning(
                "Background Vision OPD harvest exited with rc=%s: %s",
                proc.returncode,
                stderr.decode("utf-8", errors="replace").strip()[-400:],
            )

    def _maybe_trigger_vision_opd() -> None:
        nonlocal vision_opd_task
        if vision_opd_every_matches <= 0 or vision_opd_out_replay is None:
            return
        if summary["matches_completed"] <= 0:
            return
        if summary["matches_completed"] % vision_opd_every_matches != 0:
            return
        if vision_opd_task is not None and not vision_opd_task.done():
            logger.info("Skipping Vision OPD trigger: prior harvest still running")
            return
        summary["vision_opd_runs_triggered"] += 1
        vision_opd_task = asyncio.create_task(_run_vision_opd_harvest_bg())

    async def _discard(ids: Sequence[str]) -> None:
        if eval_only or not ids:
            return
        try:
            summary["episodes_discarded"] += await archon.discard(ids)
        except (ArchonError, httpx.HTTPError) as exc:
            logger.warning("archon discard of %d ids failed: %s", len(ids), exc)

    async def _poll_status() -> dict[str, Any] | None:
        nonlocal policy_version, training_step, seen_steps
        if eval_only:
            return None
        try:
            status = await archon.status()
        except (ArchonError, httpx.HTTPError) as exc:
            if not is_live_mode:
                raise
            logger.warning("archon status poll failed: %s", exc)
            return None
        summary["archon_status"] = status
        policy_version = int(status.get("version") or 0)
        summary["policy_version"] = policy_version
        steps = int(status.get("steps") or 0)
        training_step = steps
        last_step = status.get("last_step")
        if steps > seen_steps and isinstance(last_step, dict):
            new_steps = steps - seen_steps
            fields = training_step_row_fields(last_step)
            step_version = int(last_step.get("version") or policy_version)
            per_step = int(last_step.get("groups") or 0) + int(
                last_step.get("discarded_groups") or 0
            )
            n_taken = len(pending_matches)
            if per_step > 0:
                n_taken = min(n_taken, per_step * new_steps)
            taken = pending_matches[:n_taken]
            del pending_matches[:n_taken]
            placements = [p for p, _ in taken if p is not None]
            avg_place = sum(placements) / len(placements) if placements else None
            trained = last_step.get("trajectories")
            if new_steps == 1 and trained is not None:
                turns_included = int(trained)
            else:
                turns_included = sum(n for _, n in taken)
            row = await telemetry.insert_training_step(
                step=steps,
                policy_version=f"v{step_version}",
                parent_version=f"v{max(0, step_version - 1)}",
                algorithm=telemetry_algorithm,
                matches_included=n_taken,
                turns_included=turns_included,
                avg_placement=avg_place,
                **fields,
            )
            if new_steps > 1:
                logger.info(
                    "archon took %d steps since the last poll; logged step %d only",
                    new_steps,
                    steps,
                )
            seen_steps = steps
            summary["training_steps"].append(row)
            logger.info(
                "archon training step %d: policy=v%d loss=%.4f kl=%.4f "
                "avg_reward=%.4f avg_placement=%s step=%.1fs",
                steps,
                step_version,
                fields["policy_loss"],
                fields["kl_divergence"],
                fields["avg_reward"],
                avg_place,
                fields["duration_seconds"],
            )
            print(json.dumps({"event": "training_step_complete", **row}), flush=True)
        elif steps > seen_steps:
            seen_steps = steps
        return status

    agent: BattlegroundsAgent | None = None
    dataset_recorder: BattlegroundsSFTDatasetRecorder | None = None
    try:
        if not eval_only:
            await archon.health()
            try:
                initial_status = await archon.status()
            except ArchonError as exc:
                if exc.status_code == 404:
                    raise RuntimeError(
                        f"archon at {archon.root_url} does not serve /v1/rl/*; "
                        "start it with `archon serve --train --out <dir>`"
                    ) from exc
                raise
            summary["archon_status"] = initial_status
            policy_version = int(initial_status.get("version") or 0)
            seen_steps = training_step = int(initial_status.get("steps") or 0)
            summary["policy_version"] = policy_version

        model_name = getattr(args, "model_name", None)
        if not model_name:
            try:
                models = await archon.models()
            except (ArchonError, httpx.HTTPError):
                models = []
            model_name = str(models[0].get("id")) if models else "default"
        summary["model_name"] = model_name

        dataset_recorder = BattlegroundsSFTDatasetRecorder(
            dataset_dir=dataset_dir,
            model_name=model_name,
            mode=args.mode,
            duplex=duplex_enabled,
            adapter_path="",
        )
        agent = BattlegroundsAgent(
            executor=executor,
            tailer=tailer if is_live_mode else None,
            telemetry=telemetry,
            playbook=playbook,
            dataset_recorder=dataset_recorder,
            model_name=model_name,
            policy_version=f"v{policy_version}",
            training_step=training_step,
            stream_youtube_id=args.stream_youtube_id,
            stream_bilibili_room=stream_bilibili_room,
            stream_url_file=stream_url_file,
            stream_live_url=stream_live_url,
            max_prompt_tokens=args.max_prompt_tokens,
            max_output_tokens=args.max_output_tokens,
            gamma=return_gamma,
            process_reward_weight=process_reward_weight,
            start_monotonic=start_mono,
            duplex_enabled=duplex_enabled,
            multimodal_train=multimodal_train,
            attach_frames=attach_frames,
            policy_mode=policy_mode,
            capture_hz=capture_hz,
            frame_diff_threshold=frame_diff_threshold,
            scene_cut_threshold=scene_cut_threshold,
            max_idle_interval_s=max_idle_interval_s,
            visual_ui_grounding=visual_ui_grounding,
            temperature=temperature,
            top_p=top_p,
            send_archon_headers=not eval_only,
            vm_ssh_target=getattr(args, "vm_ssh_target", None),
            archon_status_fn=None if eval_only else archon.status,
            training_poll_interval_s=float(
                getattr(args, "training_poll_interval_s", 15.0)
            ),
            jepa_client=(
                archon if policy_mode == "dual-vision" and not eval_only else None
            ),
            jepa_causal_filter=bool(getattr(args, "jepa_causal_filter", True)),
            jepa_online_train=bool(getattr(args, "jepa_online_train", True)),
            jepa_fast_exec=jepa_fast_exec,
            jepa_gae_weight=jepa_gae_weight,
            gae_lambda=gae_lambda,
            hierarchical_plan_prompt=hierarchical_plan_prompt,
        )
        logger.info(
            "archon %s: policy v%d, %d steps; model=%r temperature=%.3f "
            "(must equal archon --train-temperature)",
            archon.root_url,
            policy_version,
            training_step,
            model_name,
            temperature,
        )

        while not stop_event.is_set():
            if max_matches > 0 and summary["matches_completed"] >= max_matches:
                break
            attempt += 1
            summary["match_attempts"] = attempt
            agent.policy_version = f"v{policy_version}"
            agent.training_step = training_step
            await telemetry.upsert_agent_status(
                phase="matching",
                is_live=True,
                stream_youtube_id=args.stream_youtube_id,
                mmr=getattr(agent, "current_mmr", None),
                policy_version=f"v{policy_version}",
                training_step=training_step,
                uptime_seconds=time.monotonic() - start_mono,
                executor_mode=args.mode,
                current_board=_base_status_board(),
            )

            episode_data: dict[str, Any] = {
                "mode": args.mode,
                "seed": seed_base + attempt,
                "max_turns": args.dry_run_turns,
            }
            if is_live_mode:
                episode_data["stop_event"] = stop_event
                episode_data["drain_stale_log"] = not bool(
                    getattr(args, "from_beginning", False)
                )

            try:
                rewards = await agent.run(
                    episode_data,
                    base_url=archon.openai_base_url,
                    api_key=api_key or "archon",
                    http_client=http,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                await _discard(list(agent.policy_response_ids))
                if not is_live_mode:
                    raise
                logger.exception(
                    "Live match attempt #%d raised an unexpected error; "
                    "sleeping %.1fs before retrying",
                    attempt,
                    retry_delay_s,
                )
                await _sleep_unless_stopped(stop_event, retry_delay_s)
                continue

            ms = agent.last_match_summary
            issued_ids = list(agent.policy_response_ids)
            if ms is None or not ms.response_ids:
                await _discard(issued_ids)
                if stop_event.is_set():
                    break
                logger.warning(
                    "Match attempt #%d yielded 0 policy decisions (stale/empty "
                    "match); continuing to next match",
                    attempt,
                )
                if not is_live_mode:
                    break
                await _sleep_unless_stopped(stop_event, 1.0)
                continue

            if eval_only:
                summary["matches_completed"] += 1
                if ms.placement is not None:
                    summary["placements"].append(ms.placement)
                print(
                    json.dumps(
                        {
                            "event": "eval_match_complete",
                            "match": summary["matches_completed"],
                            "placement": ms.placement,
                            "turns": ms.turns_played,
                            "decisions": len(ms.response_ids),
                            "total_reward": ms.total_reward,
                        }
                    ),
                    flush=True,
                )
                continue

            steps = build_match_steps(
                ms.response_ids,
                ms.step_turns,
                rewards,
                step_state_changed=getattr(ms, "step_state_changed", None),
                step_action_valid=getattr(ms, "step_action_valid", None),
                step_info=(
                    getattr(ms, "step_info", None)
                    if (process_reward_weight > 0.0 or policy_mode == "dual-vision")
                    else None
                ),
            )
            selected = subsample_trajectories(steps, max_trajs_per_match)
            if len(selected) < len(steps):
                logger.info(
                    "Subsampled %d -> %d decisions (--max-trajs-per-match=%d)",
                    len(steps),
                    len(selected),
                    max_trajs_per_match,
                )
            selected_ids = {s.response_id for s in selected}
            await _discard([rid for rid in issued_ids if rid not in selected_ids])

            episodes = build_group_episodes(
                selected,
                placement=ms.placement,
                ema_baseline=ema_baseline,
            )
            try:
                completed, result = await _until_stopped(
                    archon.submit_group(episodes, task=RL_TASK), stop_event
                )
            except ArchonError as exc:
                if exc.status_code == 503:
                    logger.warning("archon stopped training: %s", exc.body)
                    summary["stopped_reason"] = "training_over"
                    break
                if not is_live_mode:
                    raise
                logger.exception("Submitting match attempt #%d failed", attempt)
                await _discard(list(selected_ids))
                await _sleep_unless_stopped(stop_event, retry_delay_s)
                continue
            except httpx.HTTPError:
                if not is_live_mode:
                    raise
                logger.exception("Submitting match attempt #%d failed", attempt)
                await _discard(list(selected_ids))
                await _sleep_unless_stopped(stop_event, retry_delay_s)
                continue
            if not completed or result is None:
                await _discard(list(selected_ids))
                break

            missing = [str(m) for m in result.get("missing") or []]
            trajectories = int(result.get("trajectories") or 0)
            summary["matches_completed"] += 1
            summary["groups_submitted"] += 1
            summary["episodes_submitted"] += len(episodes)
            summary["trajectories_submitted"] += trajectories
            summary["episodes_missing"] += len(missing)
            if ms.placement is not None:
                summary["placements"].append(ms.placement)
            if trajectories > 0:
                pending_matches.append((ms.placement, trajectories))
            if missing:
                logger.warning(
                    "archon did not record %d/%d decisions (base weights, "
                    "opted out, temperature != --train-temperature, or evicted): %s",
                    len(missing),
                    len(episodes),
                    missing[:8],
                )
            print(
                json.dumps(
                    {
                        "event": "group_submitted",
                        "match": summary["matches_completed"],
                        "placement": ms.placement,
                        "episodes": len(episodes),
                        "trajectories": trajectories,
                        "missing": len(missing),
                        "version": result.get("version"),
                    }
                ),
                flush=True,
            )

            await _poll_status()
            _maybe_trigger_opd()
            _maybe_trigger_vision_opd()

            groups_per_step = int(getattr(args, "groups_per_step", 0) or 0)
            poll_interval = float(getattr(args, "training_poll_interval_s", 15.0))
            if (
                groups_per_step > 0
                and summary["groups_submitted"] > 0
                and summary["groups_submitted"] % groups_per_step == 0
                and seen_steps < (summary["groups_submitted"] // groups_per_step)
                and not stop_event.is_set()
            ):
                target_step = seen_steps + 1
                logger.info(
                    "Submitted group #%d (multiple of --groups-per-step=%d); "
                    "entering clean TRAINING_PAUSE until archon step %d completes",
                    summary["groups_submitted"],
                    groups_per_step,
                    target_step,
                )
                while not stop_event.is_set() and seen_steps < target_step:
                    await telemetry.upsert_agent_status(
                        phase="training",
                        is_live=True,
                        stream_youtube_id=args.stream_youtube_id,
                        mmr=getattr(agent, "current_mmr", None),
                        policy_version=f"v{policy_version}",
                        training_step=training_step,
                        uptime_seconds=time.monotonic() - start_mono,
                        executor_mode=args.mode,
                        current_board=_base_status_board(),
                    )
                    await _sleep_unless_stopped(stop_event, poll_interval)
                    if stop_event.is_set():
                        break
                    await _poll_status()

        wait_final_s = float(getattr(args, "wait_final_step_s", 0.0))
        if (
            wait_final_s > 0.0
            and not stop_event.is_set()
            and summary["groups_submitted"] > 0
        ):
            deadline = time.monotonic() + wait_final_s
            target = seen_steps + 1
            while time.monotonic() < deadline and not stop_event.is_set():
                await _poll_status()
                if seen_steps >= target and not pending_matches:
                    break
                await _sleep_unless_stopped(stop_event, 0.5)
        else:
            await _poll_status()

        if summary["stopped_reason"] is None:
            summary["stopped_reason"] = (
                "signal" if stop_event.is_set() else "max_matches"
            )
        await telemetry.upsert_agent_status(
            phase="offline",
            is_live=False,
            stream_youtube_id=args.stream_youtube_id,
            mmr=getattr(agent, "current_mmr", None),
            policy_version=f"v{policy_version}",
            training_step=training_step,
            uptime_seconds=time.monotonic() - start_mono,
            executor_mode=args.mode,
            current_board=_base_status_board(),
        )
    finally:
        if opd_task is not None and not opd_task.done():
            opd_task.cancel()
            try:
                await opd_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Cancelled OPD harvest task raised", exc_info=True)
        if vision_opd_task is not None and not vision_opd_task.done():
            vision_opd_task.cancel()
            try:
                await vision_opd_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Cancelled Vision OPD harvest task raised", exc_info=True)
        for sig in installed_signals:
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        await executor.aclose()
        await telemetry.aclose()
        if owns_http:
            await http.aclose()

    return summary


def parse_bilibili_room_id(value: str) -> str:
    try:
        validated = validate_bilibili_room_id(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if validated is None:
        raise argparse.ArgumentTypeError("Bilibili room ID cannot be empty")
    return validated


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=("vm", "local", "dry-run"), default="dry-run")
    parser.add_argument(
        "--policy-mode",
        choices=("hybrid", "vision-only", "dual-vision"),
        default="hybrid",
        help=(
            "Policy observation mode: 'hybrid' (Power.log text + screenshot), "
            "'vision-only' (screenshot + rolling recent actions, zero Power.log text), "
            "or 'dual-vision' (960x540 SoM overlay + pure-vision HUD/reward oracle)"
        ),
    )
    parser.add_argument(
        "--archon-url",
        "--base-url",
        dest="archon_url",
        default=DEFAULT_ARCHON_URL,
        help="archon server root (or external OpenAI /v1 base URL with --eval-only)",
    )
    parser.add_argument(
        "--archon-api-key",
        "--api-key",
        dest="archon_api_key",
        default=os.environ.get("ARCHON_API_KEY"),
        help=(
            "Bearer key when archon/external API requires auth "
            "(default: $ARCHON_API_KEY)"
        ),
    )
    parser.add_argument(
        "--eval-only",
        "--no-rl",
        dest="eval_only",
        action="store_true",
        default=False,
        help=(
            "Evaluation/Teacher benchmark mode: skip /health & /v1/rl/*, disable "
            "x-archon-* headers, keep SFT dataset recording & telemetry active"
        ),
    )
    parser.add_argument(
        "--ema-baseline",
        action="store_true",
        default=False,
        help=(
            "Compute cross-match per-bucket EMA advantages (sent via /v1/rl/groups "
            "`advantage`) so all-bottom-4 batches never reinforce bad actions"
        ),
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.15,
        help="EMA decay factor for --ema-baseline (default: 0.15)",
    )
    parser.add_argument(
        "--process-reward-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for dense turn-level process reward shaping "
            "(default: 0.0 for legacy ablation; recommended live: 0.35)"
        ),
    )
    parser.add_argument(
        "--return-gamma",
        type=float,
        default=1.0,
        help=(
            "Discount factor gamma in (0, 1] for terminal return credit assignment "
            "(default: 1.0 for backwards compatibility; recommended live: 0.95)"
        ),
    )
    parser.add_argument(
        "--jepa-gae-weight",
        type=float,
        default=0.5,
        help=(
            "Blending weight in [0, 1] for JEPA Value-Bootstrapped TD-lambda/GAE "
            "returns in dual-vision mode (default: 0.5)"
        ),
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE lambda in [0, 1] for JEPA value bootstrapping (default: 0.95)",
    )
    parser.add_argument(
        "--jepa-fast-exec",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable System 1 JEPA millisecond fast execution between "
            "System 2 triggers"
        ),
    )
    parser.add_argument(
        "--hierarchical-plan-prompt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Prompt System 2 for structured <plan>{...}</plan> TurnPlans "
            "(default: false for seamless fallback)"
        ),
    )
    parser.add_argument(
        "--vision-opd-every-matches",
        type=int,
        default=0,
        help=(
            "Trigger pure-vision Strategic OPD harvest every N completed "
            "matches (0 = disabled)"
        ),
    )
    parser.add_argument(
        "--vision-opd-out-replay-jsonl",
        type=Path,
        default=None,
        help="Atomic replay JSONL output path for periodic pure-vision Strategic OPD",
    )
    parser.add_argument(
        "--vision-opd-base-sft-jsonl",
        type=Path,
        default=None,
        help=(
            "Optional base SFT JSONL merged into periodic pure-vision OPD "
            "replay output"
        ),
    )
    parser.add_argument(
        "--vision-opd-exclude-jsonl",
        type=Path,
        default=None,
        help=(
            "Optional validation JSONL whose match_ids are excluded from "
            "Vision OPD harvest"
        ),
    )
    parser.add_argument(
        "--vision-opd-teacher-env-file",
        type=Path,
        default=None,
        help="Optional Teacher credentials .env file for periodic pure-vision OPD",
    )
    parser.add_argument(
        "--vision-opd-max-turns",
        type=int,
        default=40,
        help="Max new candidate turns per pure-vision OPD harvest invocation",
    )
    parser.add_argument(
        "--vision-opd-repeat",
        type=int,
        default=2,
        help=(
            "Upweight repetition factor for Vision OPD corrections in "
            "merged replay JSONL"
        ),
    )
    parser.add_argument(
        "--opd-every-matches",
        type=int,
        default=0,
        help=(
            "Trigger background OPD harvest every N completed matches (0 = disabled)"
        ),
    )
    parser.add_argument(
        "--opd-out-replay-jsonl",
        type=Path,
        default=None,
        help="Atomic replay JSONL output path for periodic background OPD harvest",
    )
    parser.add_argument(
        "--opd-base-sft-jsonl",
        type=Path,
        default=None,
        help="Optional base SFT JSONL merged into periodic OPD replay output",
    )
    parser.add_argument(
        "--opd-exclude-jsonl",
        type=Path,
        default=None,
        help="Optional validation JSONL whose match_ids are excluded from OPD harvest",
    )
    parser.add_argument(
        "--opd-teacher-env-file",
        type=Path,
        default=None,
        help="Optional Teacher credentials .env file for periodic background OPD",
    )
    parser.add_argument(
        "--opd-max-turns",
        type=int,
        default=40,
        help="Max new candidate turns per background OPD harvest invocation",
    )
    parser.add_argument(
        "--opd-repeat",
        type=int,
        default=2,
        help="Upweight repetition factor for OPD corrections in merged replay JSONL",
    )
    parser.add_argument("--vm-url", default="http://127.0.0.1:8765")
    parser.add_argument("--vm-token", default=None)
    parser.add_argument(
        "--vm-ssh-target",
        default=os.environ.get("BG_VM_SSH_TARGET"),
        help=(
            "Optional SSH target (e.g. x@192.168.64.2) for Stage 2 wedged "
            "Battle.net recovery when /launch-hearthstone fails repeatedly"
        ),
    )
    parser.add_argument(
        "--groups-per-step",
        type=int,
        default=0,
        help=(
            "Optional hint matching archon --groups-per-step so the driver "
            "enters clean TRAINING_PAUSE right after submitting the Nth match"
        ),
    )
    parser.add_argument(
        "--training-poll-interval-s",
        type=float,
        default=15.0,
        help="Poll interval on /v1/rl/status while paused for archon GPU training",
    )
    parser.add_argument("--idle-guard-seconds", type=float, default=0.0)
    parser.add_argument("--power-log", type=Path, default=None)
    parser.add_argument(
        "--from-beginning",
        action="store_true",
        default=False,
        help="Replay an existing Power.log from the start even in live vm/local modes",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help=(
            "`model` sent with each request (archon serves one model and ignores "
            "it; default: the first id of GET /v1/models)"
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help=(
            "Policy sampling temperature; must equal archon's --train-temperature "
            "or archon will not record (train on) the decisions"
        ),
    )
    parser.add_argument("--top-p", type=float, default=0.85)
    parser.add_argument(
        "--max-trajs-per-match",
        type=int,
        default=16,
        help=(
            "Cap rewarded decisions submitted per match via even, contrast-"
            "preserving subsampling; the rest are discarded (0 = unlimited)"
        ),
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=0,
        help=(
            "Stop after this many submitted matches (0 = infinite 24/7 loop). "
            "Each match is one /v1/rl/groups submission; archon's "
            "--groups-per-step sets how many matches make one update"
        ),
    )
    parser.add_argument(
        "--algorithm",
        choices=("grpo", "dr_grpo", "drgrpo", "cispo", "gspo"),
        default="grpo",
        help=(
            "Telemetry label only; the loss is archon's --loss and this must match it"
        ),
    )
    parser.add_argument(
        "--live-error-retry-s",
        type=float,
        default=10.0,
        help="Live modes: wait this long after a failed match before retrying",
    )
    parser.add_argument(
        "--wait-final-step-s",
        type=float,
        default=0.0,
        help=(
            "After the last match, poll /v1/rl/status up to this long for the "
            "next training step so it is logged (0 = no wait)"
        ),
    )
    parser.add_argument(
        "--duplex",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Open-Skydive full-duplex video-stream perception & barge-in",
    )
    parser.add_argument(
        "--multimodal-train",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Attach a 640x360 keyframe to every policy decision (archon trains "
            "on the image tokens too)"
        ),
    )
    parser.add_argument(
        "--capture-hz",
        type=float,
        default=2.5,
        help="Full-duplex frame capture frequency in Hz",
    )
    parser.add_argument(
        "--frame-diff-threshold",
        type=float,
        default=0.025,
        help="L1 MAD threshold to accept a changed frame",
    )
    parser.add_argument(
        "--scene-cut-threshold",
        type=float,
        default=0.12,
        help="L1 MAD threshold triggering a Barge-In interrupt",
    )
    parser.add_argument(
        "--max-idle-interval-s",
        type=float,
        default=4.0,
        help="Force-accept a keyframe after this many seconds of static video",
    )
    parser.add_argument(
        "--visual-ui-grounding",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable visual UI grounding in lobby/hero_select/tutorial when "
            "--duplex (base weights, never recorded)"
        ),
    )
    parser.add_argument("--max-prompt-tokens", type=int, default=1800)
    parser.add_argument("--max-output-tokens", type=int, default=150)
    parser.add_argument("--output", type=Path, default=Path("artifacts/battlegrounds"))
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help=(
            "Directory for multimodal SFT dataset recording "
            "(default: <output>/sft_dataset)"
        ),
    )
    parser.add_argument("--stream-youtube-id", default=None)
    parser.add_argument(
        "--stream-bilibili-room",
        type=parse_bilibili_room_id,
        default=None,
        help="Bilibili live room ID (strictly numeric digits) for dashboard telemetry",
    )
    parser.add_argument(
        "--stream-url-file",
        type=Path,
        default=None,
        help=(
            "Optional file path containing a dynamic live HTTPS stream URL "
            "(e.g. /Volumes/workspace/bg-rl-live/live-stream-url.txt); "
            "cached by mtime and published on every heartbeat"
        ),
    )
    parser.add_argument(
        "--stream-live-url",
        default=None,
        help=(
            "Optional static HTTPS live stream URL "
            "(trycloudflare.com, cormick.tech, or HTTPS /stream.mjpg|/frame.jpg)"
        ),
    )
    parser.add_argument("--dry-run-turns", type=int, default=3)
    parser.add_argument(
        "--seed", type=int, default=0, help="Dry-run simulator seed offset"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.max_matches < 0:
        parser.error("--max-matches must be >= 0")
    if args.max_trajs_per_match < 0:
        parser.error("--max-trajs-per-match must be >= 0")
    if args.process_reward_weight < 0.0:
        parser.error("--process-reward-weight must be >= 0")
    if not 0.0 < args.return_gamma <= 1.0:
        parser.error("--return-gamma must be in (0, 1]")
    if not 0.0 <= args.jepa_gae_weight <= 1.0:
        parser.error("--jepa-gae-weight must be in [0, 1]")
    if not 0.0 <= args.gae_lambda <= 1.0:
        parser.error("--gae-lambda must be in [0, 1]")
    if args.opd_every_matches < 0:
        parser.error("--opd-every-matches must be >= 0")
    if args.vision_opd_every_matches < 0:
        parser.error("--vision-opd-every-matches must be >= 0")
    logger.info(
        "Starting Battlegrounds online RL driver: mode=%s archon=%s algorithm=%s "
        "duplex=%s multimodal_train=%s max_matches=%d",
        args.mode,
        args.archon_url,
        args.algorithm,
        args.duplex,
        args.multimodal_train,
        args.max_matches,
    )
    result = asyncio.run(run_online_rl(args))
    print(json.dumps(result, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
