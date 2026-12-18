"""Dual-mode non-intrusive Battlegrounds GUI executor (VM HTTP, Quartz, Dry-Run)."""

from __future__ import annotations

import asyncio
import ctypes
import math
import os
import random
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from nano_areal.battlegrounds.power_log import BattlegroundsState
from nano_areal.battlegrounds.state_prompt import LegalAction


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True)
class ExecutorCommand:
    """Low-level pointer action derived from a Battlegrounds LegalAction."""

    kind: Literal["click", "drag"]
    x1: float
    y1: float
    x2: float | None = None
    y2: float | None = None
    duration_ms: int = 240
    description: str = ""


@dataclass
class ExecutionResult:
    """Result of executing an action or low-level pointer command."""

    ok: bool
    mode: str
    latency_ms: float = 0.0
    commands: list[ExecutorCommand] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class BoardGeometry:
    """Deterministic 1280x720 geometric coordinate calculator for Battlegrounds.

    Supports optional window offset `(offset_x, offset_y)` and uniform scaling
    if the Hearthstone window is positioned elsewhere or resized.
    """

    BASE_WIDTH = 1280.0
    BASE_HEIGHT = 720.0

    def __init__(
        self,
        width: float = 1280.0,
        height: float = 720.0,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
    ):
        self.width = float(width)
        self.height = float(height)
        self.offset_x = float(offset_x)
        self.offset_y = float(offset_y)
        self._sx = self.width / self.BASE_WIDTH
        self._sy = self.height / self.BASE_HEIGHT

    def _pt(self, x: float, y: float) -> Point:
        return Point(
            round(self.offset_x + x * self._sx, 2),
            round(self.offset_y + y * self._sy, 2),
        )

    @staticmethod
    def _centered_x(index: int, count: int, center_x: float, spacing: float) -> float:
        if count <= 1:
            return center_x
        idx = max(0, min(index, count - 1))
        start = center_x - ((count - 1) * spacing) / 2.0
        return start + idx * spacing

    def shop_slot(self, index: int, count: int) -> Point:
        """Center coordinate of tavern shop offer `index` (0-based) out of `count`."""
        n = max(1, min(count, 7))
        spacing = 108.0 if n <= 6 else 96.0
        x = self._centered_x(index, n, center_x=640.0, spacing=spacing)
        return self._pt(x, 265.0)

    def board_slot(self, index: int, count: int) -> Point:
        """Center coordinate of board minion `index` (0-based) for `count` in 1..7."""
        n = max(1, min(count, 7))
        spacing = 110.0 if n <= 6 else 98.0
        x = self._centered_x(index, n, center_x=640.0, spacing=spacing)
        return self._pt(x, 420.0)

    def board_drop_slot(self, insert_pos_1based: int, current_count: int) -> Point:
        """Drop target for playing a minion at 1-based position `insert_pos_1based`."""
        if current_count <= 0:
            return self._pt(640.0, 420.0)
        n = min(current_count, 7)
        spacing = 110.0 if n <= 6 else 98.0
        left_edge = 640.0 - ((n - 1) * spacing) / 2.0
        if insert_pos_1based <= 1:
            x = left_edge - spacing * 0.55
        elif insert_pos_1based > n:
            x = left_edge + (n - 1) * spacing + spacing * 0.55
        else:
            x = left_edge + (insert_pos_1based - 1.5) * spacing
        x = max(230.0, min(1050.0, x))
        return self._pt(x, 420.0)

    def hand_slot(self, index: int, count: int) -> Point:
        """Center coordinate of hand card `index` (0-based) for `count` in 1..10."""
        n = max(1, min(count, 10))
        # Narrow spacing gracefully as hand fills up
        span = min(440.0, max(72.0, (n - 1) * 68.0))
        spacing = span / max(1, n - 1) if n > 1 else 0.0
        x = self._centered_x(index, n, center_x=615.0, spacing=spacing)
        return self._pt(x, 675.0)

    def discover_slot(self, index: int, count: int) -> Point:
        """Center coordinate for discover / hero-select option `index` (0-based)."""
        n = max(1, min(count, 4))
        spacing = {1: 0.0, 2: 260.0, 3: 240.0, 4: 195.0}[n]
        x = self._centered_x(index, n, center_x=640.0, spacing=spacing)
        return self._pt(x, 360.0)

    def upgrade_button(self) -> Point:
        return self._pt(465.0, 165.0)

    def refresh_button(self) -> Point:
        return self._pt(770.0, 165.0)

    def freeze_button(self) -> Point:
        return self._pt(855.0, 165.0)

    def hero_power_button(self) -> Point:
        return self._pt(760.0, 560.0)

    def end_turn_button(self) -> Point:
        return self._pt(1045.0, 345.0)

    def bob_sell_zone(self) -> Point:
        """Drag target over Bartender Bob to sell a board minion."""
        return self._pt(640.0, 165.0)

    def hand_buy_drop_zone(self) -> Point:
        """Drag target over the player's hero/hand area to purchase a shop card."""
        return self._pt(640.0, 620.0)

    def spell_cast_zone(self) -> Point:
        """Neutral board center target for untargeted spells."""
        return self._pt(640.0, 360.0)

    def to_dict(self) -> dict[str, float]:
        return {
            "width": self.width,
            "height": self.height,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
        }


def detect_hearthstone_window_bounds(
    quartz_module: Any = None,
    titlebar_height: float = 28.0,
) -> BoardGeometry | None:
    """Detect the on-screen Hearthstone window and return its BoardGeometry.

    Queries `CGWindowListCopyWindowInfo` with `kCGWindowListOptionOnScreenOnly`
    and `kCGNullWindowID` for the largest layer-0 window whose
    `kCGWindowOwnerName` contains `"hearthstone"` (case-insensitive) or
    `"炉石"` with width >= 400 and height >= 300.

    Subtracts `titlebar_height` (default 28.0px) from height and shifts
    `offset_y` down by `titlebar_height` when `y > 0` (windowed mode); skips
    titlebar subtraction when `y <= 0` (fullscreen).
    """
    quartz = quartz_module
    if quartz is None:
        try:
            import Quartz as quartz  # type: ignore
        except ImportError:
            return None

    try:
        options = getattr(quartz, "kCGWindowListOptionOnScreenOnly", 1)
        null_id = getattr(quartz, "kCGNullWindowID", 0)
        windows = quartz.CGWindowListCopyWindowInfo(options, null_id)
    except Exception:
        return None

    if not windows:
        return None

    best_area = -1.0
    best_rect: tuple[float, float, float, float] | None = None

    for win in windows:
        if not hasattr(win, "get"):
            continue
        layer = win.get("kCGWindowLayer")
        if layer is None or isinstance(layer, bool):
            continue
        try:
            if int(layer) != 0:
                continue
        except (TypeError, ValueError):
            continue

        owner = str(win.get("kCGWindowOwnerName") or "")
        if "hearthstone" not in owner.lower() and "炉石" not in owner:
            continue

        bounds = win.get("kCGWindowBounds")
        if not bounds or not hasattr(bounds, "get"):
            continue
        try:
            x = float(bounds.get("X", 0.0))
            y = float(bounds.get("Y", 0.0))
            w = float(bounds.get("Width", 0.0))
            h = float(bounds.get("Height", 0.0))
        except (TypeError, ValueError):
            continue

        if w < 400.0 or h < 300.0:
            continue

        area = w * h
        if area > best_area:
            best_area = area
            best_rect = (x, y, w, h)

    if best_rect is None:
        return None

    x, y, w, h = best_rect
    tb = max(0.0, float(titlebar_height)) if y > 0.0 else 0.0
    return BoardGeometry(
        width=w,
        height=max(300.0, h - tb),
        offset_x=x,
        offset_y=y + tb,
    )


def check_accessibility_trusted() -> bool | None:
    """Return macOS Accessibility trust via AXIsProcessTrusted, or None off macOS."""
    if sys.platform != "darwin":
        return None
    try:
        app_services = ctypes.CDLL(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        fn = app_services.AXIsProcessTrusted
        fn.restype = ctypes.c_bool
        fn.argtypes = []
        return bool(fn())
    except Exception:
        return None


def bezier_path(
    start: Point,
    end: Point,
    *,
    steps: int = 18,
    rng: random.Random | None = None,
) -> list[Point]:
    """Generate a smooth cubic Bezier mouse trajectory between `start` and `end`."""
    if steps < 2:
        return [start, end]
    gen = rng or random.Random()
    dx = end.x - start.x
    dy = end.y - start.y
    dist = math.hypot(dx, dy)
    # Perpendicular slight arc so movement looks natural rather than laser-straight
    jitter = min(40.0, max(4.0, dist * 0.08))
    c1 = Point(
        start.x + dx * 0.33 + gen.uniform(-jitter, jitter),
        start.y + dy * 0.33 + gen.uniform(-jitter, jitter),
    )
    c2 = Point(
        start.x + dx * 0.66 + gen.uniform(-jitter, jitter),
        start.y + dy * 0.66 + gen.uniform(-jitter, jitter),
    )
    points: list[Point] = []
    for i in range(steps + 1):
        t = i / steps
        # Ease-in-out cubic parameter
        u = t * t * (3.0 - 2.0 * t)
        inv = 1.0 - u
        x = (
            inv**3 * start.x
            + 3 * inv**2 * u * c1.x
            + 3 * inv * u**2 * c2.x
            + u**3 * end.x
        )
        y = (
            inv**3 * start.y
            + 3 * inv**2 * u * c1.y
            + 3 * inv * u**2 * c2.y
            + u**3 * end.y
        )
        points.append(Point(round(x, 2), round(y, 2)))
    return points


def action_to_commands(
    action: LegalAction,
    state: BattlegroundsState,
    geometry: BoardGeometry | None = None,
) -> list[ExecutorCommand]:
    """Translate a high-level Battlegrounds LegalAction into pointer commands."""
    geom = geometry or BoardGeometry()
    p = action.params

    if action.action_type == "DISCOVER":
        idx = int(p.get("choice_index", 0))
        count = int(p.get("choice_count", max(1, len(state.discover_options))))
        pt = geom.discover_slot(idx, count)
        return [ExecutorCommand("click", pt.x, pt.y, description=action.label)]

    if action.action_type == "BUY":
        idx = int(p.get("shop_index", 0))
        count = int(p.get("shop_count", max(1, len(state.shop))))
        src = geom.shop_slot(idx, count)
        dst = geom.hand_buy_drop_zone()
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 260, action.label)]

    if action.action_type == "SELL":
        idx = int(p.get("board_index", 0))
        count = int(p.get("board_count", max(1, len(state.board))))
        src = geom.board_slot(idx, count)
        dst = geom.bob_sell_zone()
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 260, action.label)]

    if action.action_type == "PLAY":
        h_idx = int(p.get("hand_index", 0))
        h_count = int(p.get("hand_count", max(1, len(state.hand))))
        b_count = int(p.get("board_count", len(state.board)))
        src = geom.hand_slot(h_idx, h_count)
        if "target_board_index" in p:
            dst = geom.board_slot(int(p["target_board_index"]), max(1, b_count))
        elif p.get("card_type") == "MINION":
            dst = geom.board_drop_slot(int(p.get("board_pos", b_count + 1)), b_count)
        else:
            dst = geom.spell_cast_zone()
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 280, action.label)]

    if action.action_type == "REORDER":
        from_idx = int(p.get("from_index", 0))
        to_idx = int(p.get("to_index", 1))
        count = int(p.get("board_count", max(2, len(state.board))))
        src = geom.board_slot(from_idx, count)
        dst = geom.board_slot(to_idx, count)
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 240, action.label)]

    if action.action_type == "UPGRADE":
        pt = geom.upgrade_button()
        return [ExecutorCommand("click", pt.x, pt.y, description=action.label)]

    if action.action_type == "REFRESH":
        pt = geom.refresh_button()
        return [ExecutorCommand("click", pt.x, pt.y, description=action.label)]

    if action.action_type == "FREEZE":
        pt = geom.freeze_button()
        return [ExecutorCommand("click", pt.x, pt.y, description=action.label)]

    if action.action_type == "HERO_POWER":
        pt = geom.hero_power_button()
        return [ExecutorCommand("click", pt.x, pt.y, description=action.label)]

    if action.action_type == "END_TURN":
        pt = geom.end_turn_button()
        return [ExecutorCommand("click", pt.x, pt.y, description=action.label)]

    raise ValueError(f"Unsupported action_type: {action.action_type!r}")


class BaseExecutor(ABC):
    """Abstract interface for Battlegrounds action executors."""

    mode: str = "base"

    def __init__(self, geometry: BoardGeometry | None = None):
        self.geometry = geometry or BoardGeometry()

    async def execute_action(
        self, action: LegalAction, state: BattlegroundsState
    ) -> ExecutionResult:
        t0 = time.monotonic()
        commands = action_to_commands(action, state, self.geometry)
        last_result: ExecutionResult | None = None
        for cmd in commands:
            if cmd.kind == "click":
                last_result = await self.click(cmd.x1, cmd.y1)
            else:
                assert cmd.x2 is not None and cmd.y2 is not None
                last_result = await self.drag(
                    cmd.x1, cmd.y1, cmd.x2, cmd.y2, duration_ms=cmd.duration_ms
                )
            if not last_result.ok:
                return ExecutionResult(
                    ok=False,
                    mode=self.mode,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    commands=commands,
                    detail=last_result.detail,
                    error=last_result.error,
                )
        return ExecutionResult(
            ok=True,
            mode=self.mode,
            latency_ms=(time.monotonic() - t0) * 1000.0,
            commands=commands,
            detail=(last_result.detail if last_result else {}),
        )

    @abstractmethod
    async def click(self, x: float, y: float) -> ExecutionResult: ...

    @abstractmethod
    async def drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        duration_ms: int = 240,
    ) -> ExecutionResult: ...

    @abstractmethod
    async def screenshot(self) -> bytes | None: ...

    @abstractmethod
    async def health(self) -> dict[str, Any]: ...

    async def aclose(self) -> None:
        return None


class VMHttpExecutor(BaseExecutor):
    """Forwards click/drag/screenshot over HTTP to `scripts/bg_vm_executor.py`."""

    mode = "vm"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        token: str | None = None,
        *,
        geometry: BoardGeometry | None = None,
        timeout_s: float = 10.0,
    ):
        super().__init__(geometry=geometry)
        self.base_url = base_url.rstrip("/")
        self.token = (
            token if token is not None else os.environ.get("BG_VM_EXECUTOR_TOKEN", "")
        )
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout_s,
            trust_env=False,
        )

    def _headers(self) -> dict[str, str]:
        if not self.token:
            return {}
        return {"Authorization": f"Bearer {self.token}"}

    async def click(self, x: float, y: float) -> ExecutionResult:
        t0 = time.monotonic()
        try:
            resp = await self._client.post(
                "/click",
                json={"x": x, "y": y},
                headers=self._headers(),
            )
            resp.raise_for_status()
            return ExecutionResult(
                ok=True,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[ExecutorCommand("click", x, y)],
                detail=resp.json(),
            )
        except Exception as exc:
            return ExecutionResult(
                ok=False,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[ExecutorCommand("click", x, y)],
                error=f"{type(exc).__name__}: {exc}",
            )

    async def drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        duration_ms: int = 240,
    ) -> ExecutionResult:
        t0 = time.monotonic()
        try:
            resp = await self._client.post(
                "/drag",
                json={
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "duration_ms": duration_ms,
                },
                headers=self._headers(),
            )
            resp.raise_for_status()
            return ExecutionResult(
                ok=True,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[ExecutorCommand("drag", x1, y1, x2, y2, duration_ms)],
                detail=resp.json(),
            )
        except Exception as exc:
            return ExecutionResult(
                ok=False,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[ExecutorCommand("drag", x1, y1, x2, y2, duration_ms)],
                error=f"{type(exc).__name__}: {exc}",
            )

    async def screenshot(self) -> bytes | None:
        resp = await self._client.get("/screenshot", headers=self._headers())
        resp.raise_for_status()
        return resp.content

    async def health(self) -> dict[str, Any]:
        resp = await self._client.get("/health", headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    async def aclose(self) -> None:
        await self._client.aclose()


class LocalMacExecutor(BaseExecutor):
    """Local macOS executor using Quartz CGEvent with Bezier motion & idle guard."""

    mode = "local"

    def __init__(
        self,
        *,
        geometry: BoardGeometry | None = None,
        auto_detect_window: bool | None = None,
        min_jitter_ms: int = 80,
        max_jitter_ms: int = 220,
        idle_guard_seconds: float = 0.0,
        rng: random.Random | None = None,
    ):
        super().__init__(geometry=geometry)
        self.auto_detect_window = (
            (geometry is None)
            if auto_detect_window is None
            else bool(auto_detect_window)
        )
        self.min_jitter_ms = min_jitter_ms
        self.max_jitter_ms = max_jitter_ms
        self.idle_guard_seconds = idle_guard_seconds
        self._rng = rng or random.Random()
        self._last_pos = Point(640.0, 360.0)

    def refresh_window_geometry(self, quartz: Any = None) -> BoardGeometry | None:
        """Refresh `self.geometry` from live Hearthstone window bounds if detected."""
        try:
            q = quartz if quartz is not None else self._import_quartz()
        except Exception:
            return None
        detected = detect_hearthstone_window_bounds(q)
        if detected is not None:
            self.geometry = detected
        return detected

    async def execute_action(
        self, action: LegalAction, state: BattlegroundsState
    ) -> ExecutionResult:
        if self.auto_detect_window:
            self.refresh_window_geometry()
        return await super().execute_action(action, state)

    def _import_quartz(self):
        try:
            import Quartz  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "LocalMacExecutor requires pyobjc-framework-Quartz on macOS"
            ) from exc
        return Quartz

    def _host_idle_seconds(self, quartz: Any) -> float:
        return float(
            quartz.CGEventSourceSecondsSinceLastEventType(
                quartz.kCGEventSourceStateCombinedSessionState,
                quartz.kCGAnyInputEventType,
            )
        )

    async def _wait_for_idle_guard(self, quartz: Any) -> None:
        if self.idle_guard_seconds <= 0:
            return
        while self._host_idle_seconds(quartz) < self.idle_guard_seconds:
            await asyncio.sleep(0.25)

    async def _jitter_sleep(self) -> None:
        ms = self._rng.uniform(self.min_jitter_ms, self.max_jitter_ms)
        await asyncio.sleep(ms / 1000.0)

    def _post_mouse(self, quartz: Any, event_type: Any, pt: Point) -> None:
        ev = quartz.CGEventCreateMouseEvent(
            None, event_type, (pt.x, pt.y), quartz.kCGMouseButtonLeft
        )
        quartz.CGEventPost(quartz.kCGHIDEventTap, ev)

    async def click(self, x: float, y: float) -> ExecutionResult:
        t0 = time.monotonic()
        try:
            quartz = self._import_quartz()
            await self._wait_for_idle_guard(quartz)
            target = Point(x, y)
            path = bezier_path(self._last_pos, target, steps=12, rng=self._rng)
            for pt in path:
                self._post_mouse(quartz, quartz.kCGEventMouseMoved, pt)
                await asyncio.sleep(0.008)
            self._post_mouse(quartz, quartz.kCGEventLeftMouseDown, target)
            await asyncio.sleep(self._rng.uniform(0.03, 0.07))
            self._post_mouse(quartz, quartz.kCGEventLeftMouseUp, target)
            self._last_pos = target
            await self._jitter_sleep()
            return ExecutionResult(
                ok=True,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[ExecutorCommand("click", x, y)],
            )
        except Exception as exc:
            return ExecutionResult(
                ok=False,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[ExecutorCommand("click", x, y)],
                error=f"{type(exc).__name__}: {exc}",
            )

    async def drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        duration_ms: int = 240,
    ) -> ExecutionResult:
        t0 = time.monotonic()
        try:
            quartz = self._import_quartz()
            await self._wait_for_idle_guard(quartz)
            start = Point(x1, y1)
            end = Point(x2, y2)
            # Move to start, mouse down, follow Bezier curve while dragging, mouse up
            for pt in bezier_path(self._last_pos, start, steps=10, rng=self._rng):
                self._post_mouse(quartz, quartz.kCGEventMouseMoved, pt)
                await asyncio.sleep(0.006)
            self._post_mouse(quartz, quartz.kCGEventLeftMouseDown, start)
            await asyncio.sleep(0.03)
            steps = 18
            step_delay = max(0.004, (duration_ms / 1000.0) / steps)
            for pt in bezier_path(start, end, steps=steps, rng=self._rng):
                self._post_mouse(quartz, quartz.kCGEventLeftMouseDragged, pt)
                await asyncio.sleep(step_delay)
            self._post_mouse(quartz, quartz.kCGEventLeftMouseUp, end)
            self._last_pos = end
            await self._jitter_sleep()
            return ExecutionResult(
                ok=True,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[ExecutorCommand("drag", x1, y1, x2, y2, duration_ms)],
            )
        except Exception as exc:
            return ExecutionResult(
                ok=False,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[ExecutorCommand("drag", x1, y1, x2, y2, duration_ms)],
                error=f"{type(exc).__name__}: {exc}",
            )

    async def screenshot(self) -> bytes | None:
        proc = await asyncio.create_subprocess_exec(
            "screencapture",
            "-x",
            "-t",
            "png",
            "-",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        return stdout if proc.returncode == 0 else None

    async def health(self) -> dict[str, Any]:
        accessibility_trusted = check_accessibility_trusted()
        try:
            quartz = self._import_quartz()
            idle = self._host_idle_seconds(quartz)
            detected = detect_hearthstone_window_bounds(quartz)
            result: dict[str, Any] = {
                "ok": True,
                "mode": self.mode,
                "backend": "quartz",
                "host_idle_seconds": idle,
                "accessibility_trusted": accessibility_trusted,
            }
            if detected is not None:
                result["hearthstone_window"] = detected.to_dict()
            return result
        except Exception as exc:
            return {
                "ok": False,
                "mode": self.mode,
                "accessibility_trusted": accessibility_trusted,
                "error": str(exc),
            }


class DryRunExecutor(BaseExecutor):
    """Deterministic in-memory executor for offline testing and CI."""

    mode = "dry-run"

    def __init__(self, *, geometry: BoardGeometry | None = None):
        super().__init__(geometry=geometry)
        self.history: list[ExecutorCommand] = []

    async def click(self, x: float, y: float) -> ExecutionResult:
        cmd = ExecutorCommand("click", x, y)
        self.history.append(cmd)
        return ExecutionResult(
            ok=True,
            mode=self.mode,
            latency_ms=0.1,
            commands=[cmd],
            detail={"simulated": True},
        )

    async def drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        duration_ms: int = 240,
    ) -> ExecutionResult:
        cmd = ExecutorCommand("drag", x1, y1, x2, y2, duration_ms)
        self.history.append(cmd)
        return ExecutionResult(
            ok=True,
            mode=self.mode,
            latency_ms=0.1,
            commands=[cmd],
            detail={"simulated": True},
        )

    async def screenshot(self) -> bytes | None:
        # Minimal valid 1x1 transparent PNG
        return (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
            b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )

    async def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "mode": self.mode,
            "backend": "dry-run",
            "executed_commands": len(self.history),
        }


def create_executor(
    mode: Literal["vm", "local", "dry-run"],
    *,
    vm_url: str = "http://127.0.0.1:8765",
    vm_token: str | None = None,
    geometry: BoardGeometry | None = None,
    idle_guard_seconds: float = 0.0,
) -> BaseExecutor:
    """Factory creating the requested Battlegrounds executor."""
    if mode == "vm":
        return VMHttpExecutor(base_url=vm_url, token=vm_token, geometry=geometry)
    if mode == "local":
        return LocalMacExecutor(
            geometry=geometry, idle_guard_seconds=idle_guard_seconds
        )
    if mode == "dry-run":
        return DryRunExecutor(geometry=geometry)
    raise ValueError(f"Unknown executor mode: {mode!r}")
