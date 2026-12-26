from __future__ import annotations

import asyncio
import io
import logging
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from openai import AsyncOpenAI

from skydive.archon import ArchonClient, sampling_extra_body
from skydive.executor import BaseExecutor
from skydive.plugin import (
    EpisodeOutcome,
    GamePlugin,
    PolicyMode,
    TelemetrySink,
    TrajectoryStep,
    VisualAction,
    VisualObservation,
    normalize_policy_mode,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VisualDiffSample:
    diff: float
    changed: bool
    scene_cut: bool


class VisualFramePacer:
    def __init__(
        self,
        *,
        diff_threshold: float = 0.025,
        scene_cut_threshold: float = 0.12,
        max_idle_interval_s: float = 4.0,
        downsample_size: tuple[int, int] = (64, 36),
    ):
        self.diff_threshold = max(0.0, float(diff_threshold))
        self.scene_cut_threshold = max(self.diff_threshold, float(scene_cut_threshold))
        self.max_idle_interval_s = max(0.0, float(max_idle_interval_s))
        self.downsample_size = downsample_size
        self._last_arr: np.ndarray | None = None
        self._last_ts: float | None = None

    def reset(self) -> None:
        self._last_arr = None
        self._last_ts = None

    def observe(
        self, frame_jpeg: bytes, *, timestamp: float | None = None
    ) -> VisualDiffSample:
        from PIL import Image

        now = time.monotonic() if timestamp is None else float(timestamp)
        with Image.open(io.BytesIO(frame_jpeg)) as img:
            small = img.convert("RGB").resize(self.downsample_size)
            arr = np.asarray(small, dtype=np.float32) / 255.0

        if self._last_arr is None or self._last_ts is None:
            self._last_arr = arr
            self._last_ts = now
            return VisualDiffSample(diff=1.0, changed=True, scene_cut=False)

        diff = float(np.abs(arr - self._last_arr).mean())
        elapsed = now - self._last_ts
        scene_cut = diff >= self.scene_cut_threshold
        changed = diff >= self.diff_threshold
        if changed or scene_cut or elapsed >= self.max_idle_interval_s:
            self._last_arr = arr
            self._last_ts = now
        return VisualDiffSample(diff=diff, changed=changed, scene_cut=scene_cut)


class FullDuplexHarness:
    def __init__(
        self,
        plugin: GamePlugin,
        executor: BaseExecutor,
        *,
        archon_client: ArchonClient | None = None,
        openai_client: AsyncOpenAI | None = None,
        telemetry_sink: TelemetrySink | None = None,
        policy_mode: PolicyMode = "vision-only",
        model_name: str = "default",
        action_history_window: int = 6,
        max_steps: int = 120,
        frame_width: int = 640,
        frame_height: int = 360,
        frame_diff_threshold: float = 0.025,
        scene_cut_threshold: float = 0.12,
        max_idle_interval_s: float = 4.0,
        step_interval_s: float = 0.0,
        max_output_tokens: int = 180,
        temperature: float = 0.7,
        top_p: float = 0.85,
        repetition_penalty: float = 1.0,
        training_poll_interval_s: float = 5.0,
        submit_rl_group: bool = True,
        rl_task: str | None = None,
        privileged_context_fn: Callable[[], Any] | None = None,
        max_consecutive_errors: int = 5,
    ):
        self.plugin = plugin
        self.executor = executor
        self.archon_client = archon_client
        self.openai_client = openai_client
        self.telemetry_sink = telemetry_sink
        self.policy_mode: PolicyMode = normalize_policy_mode(policy_mode)
        self.model_name = model_name
        self.action_history_window = max(0, int(action_history_window))
        self.max_steps = max(1, int(max_steps))
        self.frame_width = max(16, int(frame_width))
        self.frame_height = max(16, int(frame_height))
        self.step_interval_s = max(0.0, float(step_interval_s))
        self.max_output_tokens = max(16, int(max_output_tokens))
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.repetition_penalty = float(repetition_penalty)
        self.training_poll_interval_s = max(0.01, float(training_poll_interval_s))
        self.submit_rl_group = bool(submit_rl_group)
        self.rl_task = rl_task or plugin.name
        self.privileged_context_fn = privileged_context_fn
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self._pacer = VisualFramePacer(
            diff_threshold=frame_diff_threshold,
            scene_cut_threshold=scene_cut_threshold,
            max_idle_interval_s=max_idle_interval_s,
        )
        self.last_trajectory: list[TrajectoryStep] = []
        self.last_outcome: EpisodeOutcome | None = None
        self.last_group_submission: dict[str, Any] | None = None
        self.training_pause_events: int = 0
        self.recovery_calls: int = 0

    @staticmethod
    def _is_timeout_error(exc: BaseException) -> bool:
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
            return True
        name = type(exc).__name__.lower()
        msg = str(exc).lower()
        return "timeout" in name or "timed out" in msg

    async def _sleep(
        self, seconds: float, stop_event: asyncio.Event | None = None
    ) -> None:
        if seconds <= 0.0:
            return
        if stop_event is None:
            await asyncio.sleep(seconds)
            return
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    async def _publish_status(self, phase: str, detail: dict[str, Any]) -> None:
        if self.telemetry_sink is not None:
            await self.telemetry_sink.on_status(phase, detail)

    async def _maybe_wait_training_pause(
        self, stop_event: asyncio.Event | None
    ) -> bool:
        if self.archon_client is None:
            return False
        try:
            status = await self.archon_client.status()
        except asyncio.CancelledError:
            raise
        except Exception:
            return False
        if not isinstance(status, dict):
            return False

        init_steps = int(status.get("steps") or 0)
        init_version = int(status.get("version") or 0)
        submitted = status.get("submitted") or {}
        sub_groups = (
            int(submitted.get("groups") or 0) if isinstance(submitted, dict) else 0
        )
        queued = int(status.get("queued") or 0)
        self.training_pause_events += 1
        await self._publish_status(
            "training",
            {
                "version": init_version,
                "steps": init_steps,
                "groups": sub_groups,
                "queued": queued,
            },
        )
        if sub_groups <= 0 and queued <= 0:
            await self._sleep(self.training_poll_interval_s, stop_event)
            return True

        while stop_event is None or not stop_event.is_set():
            await self._sleep(self.training_poll_interval_s, stop_event)
            if stop_event is not None and stop_event.is_set():
                break
            try:
                cur = await self.archon_client.status()
            except asyncio.CancelledError:
                raise
            except Exception:
                break
            if not isinstance(cur, dict):
                break
            cur_steps = int(cur.get("steps") or 0)
            cur_version = int(cur.get("version") or 0)
            if cur_steps > init_steps or cur_version > init_version:
                await self._publish_status(
                    "running",
                    {"version": cur_version, "steps": cur_steps},
                )
                break
        return True

    async def _capture_observation(
        self,
        episode_id: str,
        step_idx: int,
        action_history: deque[str],
    ) -> VisualObservation | None:
        frame = await self.executor.capture_frame(
            width=self.frame_width, height=self.frame_height
        )
        if frame is None:
            return None
        diff_sample = self._pacer.observe(frame.jpeg_bytes)
        priv_ctx = (
            self.privileged_context_fn()
            if self.privileged_context_fn is not None
            else None
        )
        return VisualObservation(
            frame_jpeg=frame.jpeg_bytes,
            width=frame.width,
            height=frame.height,
            timestamp=frame.timestamp,
            episode_id=episode_id,
            step_idx=step_idx,
            action_history=tuple(action_history),
            frame_changed=diff_sample.changed,
            frame_diff=diff_sample.diff,
            privileged_context=priv_ctx,
        )

    async def run_episode(
        self,
        episode_id: str | None = None,
        *,
        stop_event: asyncio.Event | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> EpisodeOutcome:
        ep_id = episode_id or f"{self.plugin.name}-{uuid.uuid4().hex[:10]}"
        self._pacer.reset()
        action_history: deque[str] = deque(maxlen=max(1, self.action_history_window))
        trajectory: list[TrajectoryStep] = []
        self.last_trajectory = trajectory
        self.last_outcome = None
        self.last_group_submission = None

        owns_openai = False
        client = self.openai_client
        if client is None:
            resolved_url = base_url or (
                self.archon_client.openai_base_url
                if self.archon_client is not None
                else None
            )
            if not resolved_url:
                raise RuntimeError(
                    "FullDuplexHarness requires openai_client, archon_client, "
                    "or base_url"
                )
            resolved_key = api_key or (
                self.archon_client.api_key if self.archon_client is not None else None
            ) or "archon"
            client_kwargs: dict[str, Any] = {
                "base_url": resolved_url,
                "api_key": resolved_key,
                "max_retries": 0,
            }
            if self.archon_client is not None:
                client_kwargs["http_client"] = self.archon_client.http_client
            client = AsyncOpenAI(**client_kwargs)
            owns_openai = True

        oracle = self.plugin.reward_oracle()
        consecutive_errors = 0
        await self._publish_status(
            "running", {"episode_id": ep_id, "plugin": self.plugin.name}
        )

        try:
            for step_idx in range(self.max_steps):
                if stop_event is not None and stop_event.is_set():
                    break

                try:
                    obs = await self._capture_observation(
                        ep_id, step_idx, action_history
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    consecutive_errors += 1
                    self.recovery_calls += 1
                    await self.plugin.recover_if_needed(
                        None, executor=self.executor, error=exc
                    )
                    if consecutive_errors >= self.max_consecutive_errors:
                        break
                    await self._sleep(self.step_interval_s, stop_event)
                    continue

                if obs is None:
                    consecutive_errors += 1
                    self.recovery_calls += 1
                    await self.plugin.recover_if_needed(
                        None, executor=self.executor, error=None
                    )
                    if consecutive_errors >= self.max_consecutive_errors:
                        break
                    await self._sleep(self.step_interval_s, stop_event)
                    continue

                if not self.plugin.is_episode_active(obs):
                    break

                messages = self.plugin.build_prompt(obs, self.policy_mode)
                create_kwargs: dict[str, Any] = {
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": self.max_output_tokens,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                }
                extra_body = sampling_extra_body(self.repetition_penalty)
                if extra_body is not None:
                    create_kwargs["extra_body"] = extra_body

                t0 = time.monotonic()
                try:
                    response = await client.chat.completions.create(**create_kwargs)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if self._is_timeout_error(exc) and (
                        await self._maybe_wait_training_pause(stop_event)
                    ):
                        continue
                    consecutive_errors += 1
                    self.recovery_calls += 1
                    await self.plugin.recover_if_needed(
                        obs, executor=self.executor, error=exc
                    )
                    if consecutive_errors >= self.max_consecutive_errors:
                        break
                    await self._sleep(self.step_interval_s, stop_event)
                    continue

                latency_ms = (time.monotonic() - t0) * 1000.0
                consecutive_errors = 0
                raw_text = (response.choices[0].message.content or "").strip()
                parsed = self.plugin.parse_action(raw_text, obs, self.policy_mode)
                commands = self.plugin.ground_action(
                    parsed, obs, self.executor.geometry
                )
                effective_action = parsed.action or VisualAction(
                    op="WAIT", label="WAIT", raw="WAIT"
                )
                exec_res = await self.executor.execute_commands(
                    commands,
                    label=effective_action.label or effective_action.canonical_str(),
                    pickup_drop=not effective_action.is_primitive,
                )

                if self.action_history_window > 0:
                    hist_entry = (
                        effective_action.canonical_str()
                        if parsed.valid and parsed.action is not None
                        else "INVALID"
                    )
                    action_history.append(hist_entry)

                feedback = oracle.on_step(obs, effective_action, exec_res)
                step = TrajectoryStep(
                    response_id=str(response.id),
                    step_idx=step_idx,
                    turn=feedback.turn,
                    observation=obs,
                    parsed=parsed,
                    action=effective_action,
                    execution_ok=exec_res.ok,
                    latency_ms=latency_ms,
                    feedback=feedback,
                )
                trajectory.append(step)
                if self.telemetry_sink is not None:
                    await self.telemetry_sink.on_step(ep_id, step)

                if feedback.done:
                    break
                if self.step_interval_s > 0.0:
                    await self._sleep(self.step_interval_s, stop_event)

            outcome = oracle.on_episode_end(ep_id, trajectory)
            self.last_outcome = outcome
            if self.telemetry_sink is not None:
                await self.telemetry_sink.on_episode_end(outcome)

            if (
                self.submit_rl_group
                and self.archon_client is not None
                and trajectory
            ):
                episodes_payload: list[dict[str, Any]] = []
                for step in trajectory:
                    reward = outcome.step_rewards.get(
                        step.response_id, step.feedback.reward
                    )
                    ep_item: dict[str, Any] = {
                        "id": step.response_id,
                        "reward": float(reward),
                        "group": f"{self.rl_task}:t{step.turn}",
                        "state_changed": step.feedback.state_changed,
                        "action_valid": bool(
                            step.parsed.valid and step.feedback.action_valid
                        ),
                        "decision_kind": "gameplay",
                    }
                    info = outcome.step_info.get(step.response_id) or step.feedback.info
                    if info:
                        ep_item["info"] = dict(info)
                    if outcome.outcome_tag:
                        ep_item["episode_outcome"] = outcome.outcome_tag
                    episodes_payload.append(ep_item)
                self.last_group_submission = await self.archon_client.submit_group(
                    episodes_payload, task=self.rl_task
                )

            return outcome
        finally:
            if owns_openai and client is not None:
                await client.close()
