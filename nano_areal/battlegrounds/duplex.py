"""Open-Skydive full-duplex video-stream perception, barge-in & visual UI grounding.

Architecture:
  - `FrameDiffGate`: fast downsampled L1 mean-absolute-difference gate that skips
    static frames (`threshold=0.025`, `max_idle_interval_s=4.0`) and detects abrupt
    UI transitions (`scene_cut_threshold=0.12` -> Barge-In interrupt!).
  - `RollingFrameBuffer`: bounded rolling window of the latest N (default 2)
    640x360 keyframes with timestamps and diff scores.
  - `DuplexStreamController`: runs two decoupled `asyncio` tasks concurrently:
      1. Perception task polling `/frame` at `capture_hz` (default 2.5 Hz) AND
         polling `PowerLogTailer`, triggering `executor.interrupt()` on scene cuts
         or unexpected combat/popup transitions while an action is in-flight.
      2. Action task consuming decisions asynchronously without blocking frame
         ingestion, supporting both Hybrid Battlegrounds mode and Visual UI
         Grounding mode (`<ui_action>CLICK/DRAG/WAIT</ui_action>`).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import math
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np

from nano_areal.battlegrounds.executor import (
    BaseExecutor,
    CapturedFrame,
    ExecutionResult,
    clamp01,
    normalize_overlay_coords,
    normalized_to_pixel,
)
from nano_areal.battlegrounds.power_log import PowerLogTailer

VISUAL_UI_SYSTEM_PROMPT = (
    "You are an autonomous Hearthstone Battlegrounds visual UI agent. "
    "Inspect the 640x360 game screenshot and choose one normalized UI action "
    "to progress through lobbies, hero selection, tutorials, matchmaking, or popups. "
    "Coordinates are normalized floats in [0.0, 1.0] relative to the client viewport. "
    "Respond strictly in this format:\n"
    "<think>brief visual observation (max 2 sentences)</think>\n"
    "<ui_action>CLICK x y</ui_action>\n"
    "or <ui_action>DRAG x1 y1 x2 y2</ui_action>\n"
    "or <ui_action>WAIT</ui_action>"
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_UI_ACTION_RE = re.compile(r"<ui_action>(.*?)</ui_action>", re.DOTALL | re.IGNORECASE)
_NUM_SEP_RE = re.compile(r"[\s,]+")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _decode_downsampled_rgb(
    frame_bytes: bytes, size: tuple[int, int] = (64, 36)
) -> np.ndarray:
    """Decode JPEG/PNG bytes into a float32 RGB array in [0.0, 1.0]."""
    from PIL import Image

    with Image.open(io.BytesIO(frame_bytes)) as img:
        small = img.convert("RGB").resize(size)
        return np.asarray(small, dtype=np.float32) / 255.0


@dataclass(frozen=True)
class FrameDiffResult:
    """Output of `FrameDiffGate.evaluate` for a single captured frame."""

    diff: float
    accepted: bool
    scene_cut: bool
    reason: Literal["initial", "scene_cut", "motion", "max_idle", "static"]
    timestamp: float


class FrameDiffGate:
    """Fast downsampled RGB/grayscale L1 MAD gate for full-duplex video streams."""

    def __init__(
        self,
        *,
        threshold: float = 0.025,
        scene_cut_threshold: float = 0.12,
        max_idle_interval_s: float = 4.0,
        downsample_size: tuple[int, int] = (64, 36),
        grayscale: bool = False,
    ):
        self.threshold = max(0.0, float(threshold))
        self.scene_cut_threshold = max(self.threshold, float(scene_cut_threshold))
        self.max_idle_interval_s = max(0.0, float(max_idle_interval_s))
        self.downsample_size = downsample_size
        self.grayscale = bool(grayscale)
        self._last_accepted: np.ndarray | None = None
        self._last_accepted_ts: float | None = None

    def reset(self) -> None:
        self._last_accepted = None
        self._last_accepted_ts = None

    def _extract_array(self, frame_bytes: bytes) -> np.ndarray:
        arr = _decode_downsampled_rgb(frame_bytes, self.downsample_size)
        if self.grayscale:
            return arr.mean(axis=-1)
        return arr

    def evaluate(
        self, frame_bytes: bytes, *, timestamp: float | None = None
    ) -> FrameDiffResult:
        now = time.monotonic() if timestamp is None else float(timestamp)
        arr = self._extract_array(frame_bytes)
        if self._last_accepted is None or self._last_accepted_ts is None:
            self._last_accepted = arr
            self._last_accepted_ts = now
            return FrameDiffResult(
                diff=1.0,
                accepted=True,
                scene_cut=False,
                reason="initial",
                timestamp=now,
            )

        diff = float(np.abs(arr - self._last_accepted).mean())
        elapsed = now - self._last_accepted_ts

        if diff >= self.scene_cut_threshold:
            self._last_accepted = arr
            self._last_accepted_ts = now
            return FrameDiffResult(
                diff=diff,
                accepted=True,
                scene_cut=True,
                reason="scene_cut",
                timestamp=now,
            )

        if diff >= self.threshold:
            self._last_accepted = arr
            self._last_accepted_ts = now
            return FrameDiffResult(
                diff=diff,
                accepted=True,
                scene_cut=False,
                reason="motion",
                timestamp=now,
            )

        if elapsed >= self.max_idle_interval_s:
            self._last_accepted = arr
            self._last_accepted_ts = now
            return FrameDiffResult(
                diff=diff,
                accepted=True,
                scene_cut=False,
                reason="max_idle",
                timestamp=now,
            )

        return FrameDiffResult(
            diff=diff,
            accepted=False,
            scene_cut=False,
            reason="static",
            timestamp=now,
        )


@dataclass(frozen=True)
class BufferedFrame:
    """One accepted keyframe stored in `RollingFrameBuffer`."""

    frame: CapturedFrame
    diff: float
    scene_cut: bool
    timestamp: float
    seq: int


class RollingFrameBuffer:
    """Maintains the last `N` (default 2) 640x360 keyframes for bounded context."""

    def __init__(self, max_frames: int = 2):
        if max_frames < 1:
            raise ValueError("max_frames must be >= 1")
        self.max_frames = int(max_frames)
        self._buf: deque[BufferedFrame] = deque(maxlen=self.max_frames)
        self._seq = 0

    def push(
        self,
        frame: CapturedFrame,
        *,
        diff: float,
        scene_cut: bool = False,
        timestamp: float | None = None,
    ) -> BufferedFrame:
        self._seq += 1
        item = BufferedFrame(
            frame=frame,
            diff=float(diff),
            scene_cut=bool(scene_cut),
            timestamp=frame.timestamp if timestamp is None else float(timestamp),
            seq=self._seq,
        )
        self._buf.append(item)
        return item

    def latest(self) -> BufferedFrame | None:
        return self._buf[-1] if self._buf else None

    def frames(self) -> list[BufferedFrame]:
        return list(self._buf)

    def clear(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)


@dataclass(frozen=True)
class ParsedUIAction:
    """Parsed Visual UI Grounding decision (`CLICK`, `DRAG`, or `WAIT`)."""

    kind: Literal["click", "drag", "wait"] | None
    x1: float | None = None
    y1: float | None = None
    x2: float | None = None
    y2: float | None = None
    think_text: str = ""
    valid: bool = False
    raw_action: str = ""
    error: str | None = None

    @property
    def label(self) -> str:
        if not self.valid or self.kind is None:
            return "UI_INVALID"
        if self.kind == "wait":
            return "UI WAIT"
        if self.kind == "click":
            return f"UI CLICK ({self.x1:.2f}, {self.y1:.2f})"
        return (
            f"UI DRAG ({self.x1:.2f}, {self.y1:.2f}) -> "
            f"({self.x2:.2f}, {self.y2:.2f})"
        )


def _parse_unit_float(token: str) -> float | None:
    try:
        value = float(token)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        return None
    return round(value, 4)


def parse_ui_action(response_text: str) -> ParsedUIAction:
    """Strictly parse `<think>...</think>` and `<ui_action>...</ui_action>`."""
    text = response_text or ""
    think_match = _THINK_RE.search(text)
    think_text = think_match.group(1).strip() if think_match else ""

    matches = _UI_ACTION_RE.findall(text)
    if not matches:
        return ParsedUIAction(
            kind=None,
            think_text=think_text,
            valid=False,
            error="Missing <ui_action>...</ui_action> tag",
        )

    raw = matches[-1].strip()
    tokens = [tok for tok in _NUM_SEP_RE.split(raw) if tok]
    if not tokens:
        return ParsedUIAction(
            kind=None,
            think_text=think_text,
            valid=False,
            raw_action=raw,
            error="Empty <ui_action> body",
        )

    verb = tokens[0].upper()
    if verb == "WAIT":
        if len(tokens) != 1:
            return ParsedUIAction(
                kind=None,
                think_text=think_text,
                valid=False,
                raw_action=raw,
                error="WAIT takes no arguments",
            )
        return ParsedUIAction(
            kind="wait",
            think_text=think_text,
            valid=True,
            raw_action=raw,
        )

    if verb == "CLICK":
        if len(tokens) != 3:
            return ParsedUIAction(
                kind=None,
                think_text=think_text,
                valid=False,
                raw_action=raw,
                error="CLICK requires exactly 2 normalized coordinates (x y)",
            )
        x1 = _parse_unit_float(tokens[1])
        y1 = _parse_unit_float(tokens[2])
        if x1 is None or y1 is None:
            return ParsedUIAction(
                kind=None,
                think_text=think_text,
                valid=False,
                raw_action=raw,
                error="CLICK coordinates must be finite floats in [0.0, 1.0]",
            )
        return ParsedUIAction(
            kind="click",
            x1=x1,
            y1=y1,
            x2=x1,
            y2=y1,
            think_text=think_text,
            valid=True,
            raw_action=raw,
        )

    if verb == "DRAG":
        if len(tokens) != 5:
            return ParsedUIAction(
                kind=None,
                think_text=think_text,
                valid=False,
                raw_action=raw,
                error="DRAG requires exactly 4 normalized coordinates (x1 y1 x2 y2)",
            )
        coords = [_parse_unit_float(tok) for tok in tokens[1:5]]
        if any(c is None for c in coords):
            return ParsedUIAction(
                kind=None,
                think_text=think_text,
                valid=False,
                raw_action=raw,
                error="DRAG coordinates must be finite floats in [0.0, 1.0]",
            )
        x1, y1, x2, y2 = coords
        assert x1 is not None and y1 is not None and x2 is not None and y2 is not None
        return ParsedUIAction(
            kind="drag",
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            think_text=think_text,
            valid=True,
            raw_action=raw,
        )

    return ParsedUIAction(
        kind=None,
        think_text=think_text,
        valid=False,
        raw_action=raw,
        error=f"Unsupported UI action verb: {verb!r}",
    )


def build_hybrid_multimodal_prompt(
    text_messages: list[dict[str, Any]],
    frame_data_url: str,
) -> list[dict[str, Any]]:
    """Attach a single 640x360 keyframe `image_url` to Battlegrounds chat messages."""
    if not text_messages:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": frame_data_url}},
                    {"type": "text", "text": ""},
                ],
            }
        ]
    result = [dict(msg) for msg in text_messages]
    last = dict(result[-1])
    content = last.get("content", "")
    if isinstance(content, str):
        last["content"] = [
            {"type": "image_url", "image_url": {"url": frame_data_url}},
            {"type": "text", "text": content},
        ]
    elif isinstance(content, list):
        # Preserve only text blocks and inject the single latest keyframe
        text_blocks = [
            block
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        last["content"] = [
            {"type": "image_url", "image_url": {"url": frame_data_url}},
            *text_blocks,
        ]
    result[-1] = last
    return result


def build_visual_ui_prompt(
    frame_data_url: str,
    *,
    phase: str = "lobby",
    context_hint: str = "",
) -> list[dict[str, Any]]:
    """Build a Visual UI Grounding prompt for lobby/hero_select/tutorial/popups."""
    hint = f" Context: {context_hint.strip()}" if context_hint.strip() else ""
    user_text = (
        f"Current UI phase: {phase}.{hint}\n"
        "Decide whether to CLICK a button/card, DRAG an element, or WAIT."
    )
    return [
        {"role": "system", "content": VISUAL_UI_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": frame_data_url}},
                {"type": "text", "text": user_text},
            ],
        },
    ]


def ui_action_to_overlay(
    action: ParsedUIAction,
    *,
    label: str = "",
    interrupted: bool = False,
    timestamp: str | None = None,
) -> dict[str, Any] | None:
    """Convert a parsed `CLICK` or `DRAG` UI action into a normalized HUD overlay."""
    if not action.valid or action.kind not in ("click", "drag"):
        return None
    x1 = round(clamp01(action.x1 or 0.0), 4)
    y1 = round(clamp01(action.y1 or 0.0), 4)
    x2 = round(clamp01(action.x2 if action.x2 is not None else x1), 4)
    y2 = round(clamp01(action.y2 if action.y2 is not None else y1), 4)
    bw = 0.10 if action.kind == "drag" else 0.08
    bh = 0.18 if action.kind == "drag" else 0.10
    bx = round(clamp01(x1 - bw / 2.0), 4)
    by = round(clamp01(y1 - bh / 2.0), 4)
    bw = round(clamp01(min(bw, 1.0 - bx)), 4)
    bh = round(clamp01(min(bh, 1.0 - by)), 4)
    return {
        "kind": action.kind,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "box": [bx, by, bw, bh],
        "label": label or action.label,
        "interrupted": bool(interrupted),
        "timestamp": timestamp or _utc_now(),
    }


def build_duplex_telemetry(
    *,
    enabled: bool = True,
    capture_hz: float = 2.5,
    vision_latency_ms: float = 0.0,
    frame_diff: float = 0.0,
    interrupts: int = 0,
    multimodal_train: bool = False,
    visual_mode: Literal["hybrid", "visual", "text"] = "hybrid",
    overlay: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct the zero-migration `duplex` JSONB contract for Supabase HUD."""
    clean_overlay: dict[str, Any] | None = None
    if isinstance(overlay, dict):
        x1 = round(clamp01(float(overlay.get("x1", 0.0))), 4)
        y1 = round(clamp01(float(overlay.get("y1", 0.0))), 4)
        x2 = round(clamp01(float(overlay.get("x2", x1))), 4)
        y2 = round(clamp01(float(overlay.get("y2", y1))), 4)
        raw_box = overlay.get("box")
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            box = [round(clamp01(float(v)), 4) for v in raw_box]
        else:
            box = [
                round(clamp01(x1 - 0.04), 4),
                round(clamp01(y1 - 0.05), 4),
                0.08,
                0.10,
            ]
        clean_overlay = {
            "kind": str(overlay.get("kind", "click")),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "box": box,
            "label": str(overlay.get("label", "")),
            "interrupted": bool(overlay.get("interrupted", False)),
            "timestamp": str(overlay.get("timestamp") or _utc_now()),
        }
    return {
        "enabled": bool(enabled),
        "capture_hz": round(float(capture_hz), 2),
        "vision_latency_ms": max(0, int(round(float(vision_latency_ms)))),
        "frame_diff": round(max(0.0, float(frame_diff)), 4),
        "interrupts": max(0, int(interrupts)),
        "multimodal_train": bool(multimodal_train),
        "visual_mode": visual_mode,
        "overlay": clean_overlay,
    }


@dataclass
class InterruptEvent:
    """Record of one Barge-In interrupt issued by the perception loop."""

    reason: str
    frame_diff: float
    timestamp: float
    phase: str | None = None


class DuplexStreamController:
    """Decoupled perception & action asyncio controller with Barge-In interrupts."""

    def __init__(
        self,
        executor: BaseExecutor,
        *,
        tailer: PowerLogTailer | None = None,
        capture_hz: float = 2.5,
        frame_width: int = 640,
        frame_height: int = 360,
        jpeg_quality: int = 70,
        diff_gate: FrameDiffGate | None = None,
        frame_buffer: RollingFrameBuffer | None = None,
        on_decision: Callable[[BufferedFrame | None], Awaitable[None]] | None = None,
    ):
        if capture_hz <= 0:
            raise ValueError("capture_hz must be > 0")
        self.executor = executor
        self.tailer = tailer
        self.capture_hz = float(capture_hz)
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.jpeg_quality = int(jpeg_quality)
        self.diff_gate = diff_gate or FrameDiffGate()
        self.frame_buffer = frame_buffer or RollingFrameBuffer(max_frames=2)
        self.on_decision = on_decision

        self._stop_event = asyncio.Event()
        self._decision_signal = asyncio.Event()
        self._perception_task: asyncio.Task[None] | None = None
        self._action_task: asyncio.Task[None] | None = None

        self._action_in_flight = False
        self._last_action_interrupted = False
        self._last_phase: str | None = (
            tailer.state.phase if tailer is not None else None
        )
        self._last_discover_count: int = (
            len(tailer.state.discover_options) if tailer is not None else 0
        )

        # Live observability metrics
        self.frames_captured = 0
        self.frames_accepted = 0
        self.frames_skipped = 0
        self.interrupt_count = 0
        self.last_frame_diff = 0.0
        self.last_vision_latency_ms = 0.0
        self.last_overlay: dict[str, Any] | None = None
        self.interrupt_events: list[InterruptEvent] = []

    @property
    def action_in_flight(self) -> bool:
        return self._action_in_flight

    @property
    def running(self) -> bool:
        return self._perception_task is not None and not self._perception_task.done()

    async def start(self) -> None:
        if self.running:
            return
        self._stop_event.clear()
        self._perception_task = asyncio.create_task(
            self._perception_loop(), name="duplex-perception"
        )
        self._action_task = asyncio.create_task(
            self._action_loop(), name="duplex-action"
        )

    async def stop(self) -> None:
        self._stop_event.set()
        self._decision_signal.set()
        tasks = [
            t
            for t in (self._perception_task, self._action_task)
            if t is not None and not t.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._perception_task = None
        self._action_task = None

    async def __aenter__(self) -> DuplexStreamController:
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.stop()

    @contextlib.asynccontextmanager
    async def action_guard(self):
        """Mark an executor pointer action as in-flight so Barge-In can abort it."""
        self._action_in_flight = True
        self._last_action_interrupted = False
        try:
            yield
        finally:
            self._action_in_flight = False

    async def trigger_barge_in(
        self, reason: str, *, frame_diff: float, phase: str | None = None
    ) -> dict[str, Any]:
        """Immediately abort an in-flight pointer action."""
        self.interrupt_count += 1
        self._last_action_interrupted = True
        self.interrupt_events.append(
            InterruptEvent(
                reason=reason,
                frame_diff=frame_diff,
                timestamp=time.monotonic(),
                phase=phase,
            )
        )
        return await self.executor.interrupt()

    async def perceive_once(self) -> BufferedFrame | None:
        """Run one perception cycle (frame capture + diff gate + Power.log poll)."""
        phase_barge_reason: str | None = None
        current_phase: str | None = None
        if self.tailer is not None:
            self.tailer.poll_once()
            state = self.tailer.state
            current_phase = state.phase
            discover_count = len(state.discover_options)
            if self._last_phase is not None and current_phase != self._last_phase:
                if current_phase in ("combat", "game_over"):
                    phase_barge_reason = (
                        f"phase_transition:{self._last_phase}->{current_phase}"
                    )
            if discover_count > 0 and self._last_discover_count == 0:
                phase_barge_reason = "discover_popup"
            self._last_phase = current_phase
            self._last_discover_count = discover_count

        frame = await self.executor.capture_frame(
            width=self.frame_width,
            height=self.frame_height,
            quality=self.jpeg_quality,
        )
        if frame is None:
            if phase_barge_reason and self._action_in_flight:
                await self.trigger_barge_in(
                    phase_barge_reason,
                    frame_diff=self.last_frame_diff,
                    phase=current_phase,
                )
            return None

        self.frames_captured += 1
        self.last_vision_latency_ms = float(frame.latency_ms)
        diff_res = self.diff_gate.evaluate(frame.jpeg_bytes)
        self.last_frame_diff = diff_res.diff

        barge_reason: str | None = None
        if diff_res.scene_cut:
            barge_reason = "scene_cut"
        elif phase_barge_reason is not None:
            barge_reason = phase_barge_reason

        if barge_reason is not None and self._action_in_flight:
            await self.trigger_barge_in(
                barge_reason,
                frame_diff=diff_res.diff,
                phase=current_phase,
            )

        if diff_res.accepted:
            self.frames_accepted += 1
            buffered = self.frame_buffer.push(
                frame,
                diff=diff_res.diff,
                scene_cut=diff_res.scene_cut,
            )
            self._decision_signal.set()
            return buffered

        self.frames_skipped += 1
        return None

    async def _perception_loop(self) -> None:
        interval = 1.0 / self.capture_hz
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                await self.perceive_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Never crash perception loop on transient frame/IO errors
                pass
            elapsed = time.monotonic() - t0
            sleep_for = max(0.005, interval - elapsed)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_for)
            except asyncio.TimeoutError:
                pass

    async def _action_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._decision_signal.wait(), timeout=0.2)
            except asyncio.TimeoutError:
                continue
            self._decision_signal.clear()
            if self._stop_event.is_set():
                break
            if self.on_decision is not None:
                latest = self.frame_buffer.latest()
                try:
                    await self.on_decision(latest)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass

    async def ensure_latest_frame(self) -> BufferedFrame | None:
        """Return latest buffered keyframe, capturing immediately if buffer is empty."""
        latest = self.frame_buffer.latest()
        if latest is not None:
            return latest
        return await self.perceive_once()

    async def execute_ui_action(self, action: ParsedUIAction) -> ExecutionResult:
        """Execute a normalized Visual UI Grounding CLICK or DRAG interruptibly."""
        if not action.valid or action.kind == "wait" or action.kind is None:
            return ExecutionResult(
                ok=True,
                mode=self.executor.mode,
                latency_ms=0.0,
                detail={"ui_action": "wait"},
            )
        geom = self.executor.geometry
        if action.kind == "click":
            assert action.x1 is not None and action.y1 is not None
            pt = normalized_to_pixel(action.x1, action.y1, geom)
            async with self.action_guard():
                res = await self.executor.click(pt.x, pt.y)
            interrupted = bool(res.interrupted or self._last_action_interrupted)
            overlay = normalize_overlay_coords(
                "click",
                pt.x,
                pt.y,
                pt.x,
                pt.y,
                geom,
                label=action.label,
                interrupted=interrupted,
            )
            res.detail["normalized_overlay"] = overlay
            res.interrupted = interrupted
            self.last_overlay = overlay
            return res

        assert (
            action.x1 is not None
            and action.y1 is not None
            and action.x2 is not None
            and action.y2 is not None
        )
        p1 = normalized_to_pixel(action.x1, action.y1, geom)
        p2 = normalized_to_pixel(action.x2, action.y2, geom)
        async with self.action_guard():
            res = await self.executor.drag(p1.x, p1.y, p2.x, p2.y)
        interrupted = bool(res.interrupted or self._last_action_interrupted)
        overlay = normalize_overlay_coords(
            "drag",
            p1.x,
            p1.y,
            p2.x,
            p2.y,
            geom,
            label=action.label,
            interrupted=interrupted,
        )
        res.detail["normalized_overlay"] = overlay
        res.interrupted = interrupted
        self.last_overlay = overlay
        return res

    async def step_visual_ui_grounding(
        self,
        client: Any,
        model_name: str,
        *,
        max_tokens: int = 120,
        phase: str = "lobby",
        context_hint: str = "",
    ) -> dict[str, Any]:
        """Run one Visual UI Grounding step using the latest 640x360 keyframe."""
        buffered = await self.ensure_latest_frame()
        if buffered is None:
            return {"ok": False, "error": "No frame available for visual UI grounding"}
        messages = build_visual_ui_prompt(
            buffered.frame.data_url,
            phase=phase,
            context_hint=context_hint,
        )
        t0 = time.monotonic()
        response = await client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
            temperature=1.0,
            top_p=1.0,
        )
        latency_ms = (time.monotonic() - t0) * 1000.0
        content = response.choices[0].message.content or ""
        parsed = parse_ui_action(content)
        exec_result = await self.execute_ui_action(parsed)
        overlay = exec_result.detail.get("normalized_overlay") or ui_action_to_overlay(
            parsed, interrupted=exec_result.interrupted
        )
        if overlay is not None:
            self.last_overlay = overlay
        return {
            "ok": True,
            "response_id": response.id,
            "parsed": parsed,
            "execution": exec_result,
            "overlay": overlay,
            "latency_ms": latency_ms,
            "visual_mode": "visual",
        }

    def telemetry_dict(
        self,
        *,
        multimodal_train: bool = False,
        visual_mode: Literal["hybrid", "visual", "text"] = "hybrid",
        overlay: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the `duplex` JSONB block for `current_board` and `board_snapshot`."""
        return build_duplex_telemetry(
            enabled=True,
            capture_hz=self.capture_hz,
            vision_latency_ms=self.last_vision_latency_ms,
            frame_diff=self.last_frame_diff,
            interrupts=self.interrupt_count,
            multimodal_train=multimodal_train,
            visual_mode=visual_mode,
            overlay=overlay if overlay is not None else self.last_overlay,
        )
