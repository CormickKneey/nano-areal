#!/usr/bin/env python3
"""Standalone permission-isolated macOS/VM HTTP executor daemon (`BGExecutor.app`).

Serves on `127.0.0.1:8765` (configurable) so macOS TCC Accessibility & Screen
Recording permissions can be granted solely to `BGExecutor.app` (or inside a
UTM VM) without granting Accessibility to Orca or other host processes:
    BG_VM_EXECUTOR_TOKEN=<secret> python3 scripts/bg_vm_executor.py --port 8765

Endpoints:
  - GET  /health
  - GET  /frame?width=640&height=360&quality=70
  - GET  /screenshot
  - POST /click
  - POST /drag
  - POST /interrupt
"""

from __future__ import annotations

import argparse
import base64
import hmac
import io
import json
import math
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

# Ensure repo root is importable when launched directly from BGExecutor.app
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nano_areal.battlegrounds.executor import (  # noqa: E402
    BoardGeometry,
    _is_hearthstone_app_name,
    check_accessibility_trusted,
    check_screen_recording_ready,
    detect_hearthstone_window_bounds,
    detect_hearthstone_window_info,
    get_frontmost_app_name,
    make_synthetic_jpeg_frame,
    normalize_overlay_coords,
)

# VM-first Hearthstone app bundle paths for server-side focus activation
VM_HEARTHSTONE_APP_PATHS: tuple[str, ...] = (
    "/Applications/Hearthstone/Hearthstone.app",
    "/Volumes/workspace/Hearthstone/Hearthstone.app",
    "/Applications/Hearthstone.app",
)

BATTLE_NET_BIN_PATHS: tuple[str, ...] = (
    "/Applications/Battle.net.app/Contents/MacOS/Battle.net",
    "/Volumes/workspace/Battle.net.app/Contents/MacOS/Battle.net",
)


def is_hearthstone_running() -> bool:
    """Return True if a `Hearthstone` process is currently running."""
    try:
        res = subprocess.run(
            ["pgrep", "-x", "Hearthstone"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False

# Minimal valid 1x1 transparent PNG for --mock /screenshot responses
MOCK_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def activate_hearthstone_sync(
    *,
    app_paths: tuple[str, ...] = VM_HEARTHSTONE_APP_PATHS,
    settle_s: float = 0.15,
) -> bool:
    """Bring Hearthstone to the foreground on macOS without extra TCC prompts.

    Checks `/Applications/Hearthstone/Hearthstone.app` first (standard UTM VM
    install), then `/Volumes/workspace/Hearthstone/Hearthstone.app`, then
    `/Applications/Hearthstone.app`, with fallback to `open -a Hearthstone`.
    Strictly non-fatal: returns False if activation fails.
    """
    if sys.platform != "darwin":
        return False
    try:
        if _is_hearthstone_app_name(get_frontmost_app_name()):
            return True
    except Exception:
        pass

    candidates: list[str] = []
    for candidate in app_paths:
        try:
            if Path(candidate).exists():
                candidates.append(candidate)
                break
        except OSError:
            continue
    candidates.append("Hearthstone")

    for target in candidates:
        try:
            proc = subprocess.run(
                ["open", "-a", target],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0:
                if settle_s > 0:
                    time.sleep(settle_s)
                return True
        except Exception:
            continue
    return False


def _bezier_points(
    x1: float, y1: float, x2: float, y2: float, steps: int = 16
) -> list[tuple[float, float]]:
    dx, dy = x2 - x1, y2 - y1
    jitter = min(36.0, max(4.0, math.hypot(dx, dy) * 0.07))
    c1x = x1 + dx * 0.33 + random.uniform(-jitter, jitter)
    c1y = y1 + dy * 0.33 + random.uniform(-jitter, jitter)
    c2x = x1 + dx * 0.66 + random.uniform(-jitter, jitter)
    c2y = y1 + dy * 0.66 + random.uniform(-jitter, jitter)
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        u = t * t * (3.0 - 2.0 * t)
        inv = 1.0 - u
        x = inv**3 * x1 + 3 * inv**2 * u * c1x + 3 * inv * u**2 * c2x + u**3 * x2
        y = inv**3 * y1 + 3 * inv**2 * u * c1y + 3 * inv * u**2 * c2y + u**3 * y2
        pts.append((x, y))
    return pts


def _cgimage_to_pil(quartz: Any, cg_image: Any) -> Any | None:
    """Convert a Quartz CGImageRef to a PIL RGB Image."""
    from PIL import Image

    width = int(quartz.CGImageGetWidth(cg_image))
    height = int(quartz.CGImageGetHeight(cg_image))
    if width <= 0 or height <= 0:
        return None
    bytes_per_row = int(quartz.CGImageGetBytesPerRow(cg_image))
    provider = quartz.CGImageGetDataProvider(cg_image)
    raw = quartz.CGDataProviderCopyData(provider)
    buf = bytes(raw)
    img = Image.frombuffer(
        "RGBA",
        (width, height),
        buf,
        "raw",
        "BGRA",
        bytes_per_row,
        1,
    )
    return img.convert("RGB")


class NativePointerBridgeClient:
    """Thread-safe newline-delimited JSON client for BGExecutor.app's AF_UNIX bridge."""

    def __init__(self, socket_path: str | Path, *, timeout_s: float = 2.0):
        self.socket_path = str(socket_path)
        self.timeout_s = max(0.1, float(timeout_s))
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._rfile: Any = None

    @classmethod
    def from_env(cls, *, timeout_s: float = 2.0) -> NativePointerBridgeClient | None:
        raw = os.environ.get("BG_NATIVE_POINTER_SOCK", "").strip()
        if not raw:
            return None
        path = Path(raw)
        if not path.exists():
            return None
        return cls(path, timeout_s=timeout_s)

    def _close_locked(self) -> None:
        if self._rfile is not None:
            try:
                self._rfile.close()
            except OSError:
                pass
            self._rfile = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _ensure_connected_locked(self) -> None:
        if self._sock is not None and self._rfile is not None:
            return
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_s)
        sock.connect(self.socket_path)
        self._sock = sock
        self._rfile = sock.makefile("rb")

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    self._ensure_connected_locked()
                    assert self._sock is not None and self._rfile is not None
                    self._sock.sendall(raw)
                    line = self._rfile.readline()
                    if not line:
                        raise ConnectionError(
                            "Native pointer bridge closed connection "
                            f"({self.socket_path})"
                        )
                    resp = json.loads(line.decode("utf-8"))
                    if not isinstance(resp, dict):
                        raise ValueError(
                            "Native pointer bridge returned non-object JSON"
                        )
                    return resp
                except (OSError, ConnectionError, ValueError) as exc:
                    last_exc = exc
                    self._close_locked()
                    if attempt == 1:
                        break
            raise RuntimeError(
                f"Native pointer bridge request failed: {last_exc}"
            ) from last_exc

    def health(self) -> dict[str, Any]:
        return self.request({"op": "health"})

    def post(self, event: str, x: float, y: float) -> dict[str, Any]:
        return self.request(
            {"op": "post", "event": str(event), "x": float(x), "y": float(y)}
        )


class PointerBackend:
    """Interruptible click/drag + Hearthstone window frame capture backend."""

    def __init__(
        self,
        *,
        mock: bool = False,
        mock_step_delay_s: float = 0.0,
        native_bridge: NativePointerBridgeClient | None = None,
        auto_focus_hearthstone: bool | None = None,
        focus_throttle_s: float = 3.0,
        focus_settle_s: float = 0.15,
        restart_wait_s: float = 2.0,
    ):
        self.mock = mock
        self.mock_step_delay_s = max(0.0, float(mock_step_delay_s))
        self._quartz: Any = None
        self._native_bridge: NativePointerBridgeClient | None = None
        self.recorded_events: list[dict[str, Any]] = []
        self._last_xy = (640.0, 360.0)
        self._frame_seq = 0
        self._cancel_event = threading.Event()
        self._state_lock = threading.Lock()
        self._focus_lock = threading.Lock()
        self._last_focus_ts: float = 0.0
        self.focus_throttle_s = max(0.0, float(focus_throttle_s))
        self.focus_settle_s = max(0.0, float(focus_settle_s))
        self.restart_wait_s = max(0.0, float(restart_wait_s))
        self._active_action_id: str | None = None
        self._geometry = BoardGeometry()
        if not mock:
            self._native_bridge = (
                native_bridge
                if native_bridge is not None
                else NativePointerBridgeClient.from_env()
            )
            try:
                import Quartz  # type: ignore

                self._quartz = Quartz
            except ImportError:
                self._quartz = None
            if self._native_bridge is None and self._quartz is None:
                self.mock = True
        self.auto_focus_hearthstone = (
            (not self.mock and not os.environ.get("PYTEST_CURRENT_TEST"))
            if auto_focus_hearthstone is None
            else bool(auto_focus_hearthstone)
        )

    @property
    def backend_name(self) -> str:
        if self.mock:
            return "mock"
        if self._native_bridge is not None:
            return "native-cocoa-bridge"
        if self._quartz is not None:
            return "quartz"
        return "mock"

    def close(self) -> None:
        if self._native_bridge is not None:
            self._native_bridge.close()

    @property
    def active_action_id(self) -> str | None:
        with self._state_lock:
            return self._active_action_id

    def _begin_action(self) -> str:
        action_id = f"act-{uuid.uuid4().hex[:10]}"
        with self._state_lock:
            self._cancel_event.clear()
            self._active_action_id = action_id
        return action_id

    def _end_action(self, action_id: str) -> None:
        with self._state_lock:
            if self._active_action_id == action_id:
                self._active_action_id = None

    def interrupt(self) -> dict[str, Any]:
        """Immediately trigger the cancel event to abort any in-flight click/drag."""
        with self._state_lock:
            active_id = self._active_action_id
            self._cancel_event.set()
        return {
            "ok": True,
            "interrupted_action_id": active_id,
            "was_active": active_id is not None,
        }

    def launch_hearthstone(
        self,
        *,
        force_restart: bool = False,
        bnet_paths: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Launch or restart Hearthstone via Battle.net `--exec=launch WTCG`."""
        force = bool(force_restart)
        resolved_bnet_paths = (
            BATTLE_NET_BIN_PATHS if bnet_paths is None else bnet_paths
        )
        event: dict[str, Any] = {
            "action": "launch_hearthstone",
            "force_restart": force,
            "ts": time.time(),
        }
        self.recorded_events.append(event)
        if self.backend_name == "mock":
            return {
                "ok": True,
                "launched": True,
                "restarted": force,
                "backend": "mock",
            }
        try:
            if force:
                subprocess.run(
                    ["pkill", "-x", "Hearthstone"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    check=False,
                )
                if self.restart_wait_s > 0.0:
                    time.sleep(self.restart_wait_s)
            elif is_hearthstone_running():
                activate_hearthstone_sync(
                    app_paths=VM_HEARTHSTONE_APP_PATHS,
                    settle_s=self.focus_settle_s,
                )
                return {
                    "ok": True,
                    "launched": False,
                    "already_running": True,
                    "restarted": False,
                    "backend": self.backend_name,
                }

            bnet_bin = next(
                (p for p in resolved_bnet_paths if Path(p).is_file()), None
            )
            if bnet_bin is not None:
                launch_cmd = [bnet_bin, "--exec=launch WTCG"]
            else:
                launch_cmd = [
                    "open",
                    "-a",
                    "Battle.net",
                    "--args",
                    "--exec=launch WTCG",
                ]
            subprocess.Popen(
                launch_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return {
                "ok": True,
                "launched": True,
                "restarted": force,
                "launcher": launch_cmd[0],
                "backend": self.backend_name,
            }
        except Exception as exc:
            return {
                "ok": False,
                "launched": False,
                "restarted": force,
                "error": f"{type(exc).__name__}: {exc}",
                "backend": self.backend_name,
            }

    def _detect_window_info(self) -> dict[str, Any] | None:
        if self.backend_name == "mock":
            return {
                "geometry": self._geometry,
                "window_id": None,
                "owner_name": "Hearthstone (mock)",
                "raw_bounds": {
                    "x": self._geometry.offset_x,
                    "y": self._geometry.offset_y,
                    "width": self._geometry.width,
                    "height": self._geometry.height,
                },
                "titlebar_height": 0.0,
                "on_screen": True,
            }
        if self._quartz is None:
            return None
        info = detect_hearthstone_window_info(self._quartz)
        if info is not None:
            self._geometry = info["geometry"]
            return info
        bounds = detect_hearthstone_window_bounds(self._quartz)
        if bounds is not None:
            self._geometry = bounds
            return {
                "geometry": bounds,
                "window_id": None,
                "owner_name": "Hearthstone",
                "raw_bounds": bounds.to_dict(),
                "titlebar_height": 0.0,
                "on_screen": False,
            }
        return None

    def health_info(self) -> dict[str, Any]:
        win_info = self._detect_window_info()
        hs_window: dict[str, Any] | None = None
        if win_info is not None:
            hs_window = dict(win_info["geometry"].to_dict())
            if win_info.get("window_id") is not None:
                hs_window["window_id"] = win_info["window_id"]
            if "on_screen" in win_info:
                hs_window["on_screen"] = bool(win_info["on_screen"])
        if self.backend_name == "mock":
            accessibility_trusted: bool | None = True
            screen_recording_ready: bool | None = True
        elif self._native_bridge is not None:
            try:
                bridge_health = self._native_bridge.health()
                accessibility_trusted = bool(
                    bridge_health.get("accessibility_trusted", False)
                )
                screen_recording_ready = bool(
                    bridge_health.get("screen_recording_ready", False)
                )
            except Exception:
                accessibility_trusted = check_accessibility_trusted()
                screen_recording_ready = check_screen_recording_ready()
        else:
            accessibility_trusted = check_accessibility_trusted()
            screen_recording_ready = check_screen_recording_ready()
        return {
            "ok": True,
            "backend": self.backend_name,
            "events_count": len(self.recorded_events),
            "accessibility_trusted": accessibility_trusted,
            "screen_recording_ready": bool(screen_recording_ready),
            "hearthstone_window": hs_window,
            "active_action_id": self.active_action_id,
        }

    def _resolve_event_name(self, event_type: Any) -> str:
        if isinstance(event_type, str):
            key = event_type.strip().lower()
            if key in ("move", "down", "drag", "up"):
                return key
            raise ValueError(f"Unsupported pointer event name: {event_type!r}")
        if self._quartz is not None:
            mapping = {
                self._quartz.kCGEventMouseMoved: "move",
                self._quartz.kCGEventLeftMouseDown: "down",
                self._quartz.kCGEventLeftMouseDragged: "drag",
                self._quartz.kCGEventLeftMouseUp: "up",
            }
            if event_type in mapping:
                return mapping[event_type]
        raise ValueError(f"Unsupported pointer event type: {event_type!r}")

    def _resolve_quartz_event_type(self, event_type: Any) -> Any:
        if not isinstance(event_type, str):
            return event_type
        key = event_type.strip().lower()
        mapping = {
            "move": self._quartz.kCGEventMouseMoved,
            "down": self._quartz.kCGEventLeftMouseDown,
            "drag": self._quartz.kCGEventLeftMouseDragged,
            "up": self._quartz.kCGEventLeftMouseUp,
        }
        if key not in mapping:
            raise ValueError(f"Unsupported pointer event name: {event_type!r}")
        return mapping[key]

    def _post(self, event_type: Any, x: float, y: float) -> None:
        if self._native_bridge is not None:
            event_name = self._resolve_event_name(event_type)
            resp = self._native_bridge.post(event_name, float(x), float(y))
            if not resp.get("ok", False):
                err_msg = resp.get("error", resp)
                raise RuntimeError(
                    f"Native pointer bridge rejected {event_name}: {err_msg}"
                )
            return
        cg_type = self._resolve_quartz_event_type(event_type)
        ev = self._quartz.CGEventCreateMouseEvent(
            None, cg_type, (float(x), float(y)), self._quartz.kCGMouseButtonLeft
        )
        self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, ev)

    def _wait_step(self, seconds: float) -> bool:
        """Sleep up to `seconds`; returns True immediately if cancel event fires."""
        if self._cancel_event.is_set():
            return True
        if seconds <= 0.0:
            return self._cancel_event.is_set()
        return self._cancel_event.wait(timeout=seconds)

    def _ensure_hearthstone_focused(self) -> bool:
        """Throttled, non-fatal macOS Hearthstone activation before click/drag."""
        if (
            not self.auto_focus_hearthstone
            or sys.platform != "darwin"
            or self.backend_name == "mock"
        ):
            return False
        try:
            frontmost = get_frontmost_app_name()
            if _is_hearthstone_app_name(frontmost):
                return True
            now = time.monotonic()
            with self._focus_lock:
                if (
                    self._last_focus_ts > 0.0
                    and (now - self._last_focus_ts) < self.focus_throttle_s
                ):
                    return False
                self._last_focus_ts = now
            ok = activate_hearthstone_sync(
                app_paths=VM_HEARTHSTONE_APP_PATHS,
                settle_s=self.focus_settle_s,
            )
            with self._focus_lock:
                self._last_focus_ts = time.monotonic()
            return ok
        except Exception:
            return False

    def click(
        self,
        x: float,
        y: float,
        *,
        label: str = "",
        step_delay_ms: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        action_id = self._begin_action()
        self._ensure_hearthstone_focused()
        self._detect_window_info()
        interrupted = False
        event = {"action": "click", "x": float(x), "y": float(y), "ts": time.time()}
        self.recorded_events.append(event)
        try:
            pts = _bezier_points(self._last_xy[0], self._last_xy[1], x, y, steps=10)
            if self.backend_name in ("quartz", "native-cocoa-bridge"):
                delay = (
                    0.006
                    if step_delay_ms is None
                    else max(0.0, step_delay_ms / 1000.0)
                )
                for px, py in pts:
                    if self._cancel_event.is_set():
                        interrupted = True
                        break
                    self._post("move", px, py)
                    if self._wait_step(delay):
                        interrupted = True
                        break
                if not interrupted:
                    self._post("down", x, y)
                    if self._wait_step(random.uniform(0.03, 0.06)):
                        interrupted = True
                    self._post("up", x, y)
                    if not interrupted:
                        self._wait_step(random.uniform(0.08, 0.18))
                        if self._cancel_event.is_set():
                            interrupted = True
            else:
                delay = (
                    self.mock_step_delay_s
                    if step_delay_ms is None
                    else max(0.0, step_delay_ms / 1000.0)
                )
                for _ in pts:
                    if self._wait_step(delay):
                        interrupted = True
                        break
            if not interrupted:
                self._last_xy = (float(x), float(y))
            event["interrupted"] = interrupted
            overlay = normalize_overlay_coords(
                "click",
                float(x),
                float(y),
                float(x),
                float(y),
                self._geometry,
                label=label,
                interrupted=interrupted,
            )
            return {
                "ok": True,
                "interrupted": interrupted,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "action_id": action_id,
                "backend": self.backend_name,
                "x": float(x),
                "y": float(y),
                "normalized_overlay": overlay,
            }
        finally:
            self._end_action(action_id)

    def drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration_ms: int = 240,
        *,
        label: str = "",
        step_delay_ms: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        action_id = self._begin_action()
        self._ensure_hearthstone_focused()
        self._detect_window_info()
        interrupted = False
        mouse_down = False
        current_xy = self._last_xy
        event = {
            "action": "drag",
            "x1": float(x1),
            "y1": float(y1),
            "x2": float(x2),
            "y2": float(y2),
            "duration_ms": int(duration_ms),
            "ts": time.time(),
        }
        self.recorded_events.append(event)
        try:
            steps = 16
            move_pts = _bezier_points(
                self._last_xy[0], self._last_xy[1], x1, y1, steps=8
            )
            drag_pts = _bezier_points(x1, y1, x2, y2, steps=steps)
            if self.backend_name in ("quartz", "native-cocoa-bridge"):
                move_sleep = (
                    0.005
                    if step_delay_ms is None
                    else max(0.0, step_delay_ms / 1000.0)
                )
                for px, py in move_pts:
                    if self._cancel_event.is_set():
                        interrupted = True
                        break
                    self._post("move", px, py)
                    current_xy = (px, py)
                    if self._wait_step(move_sleep):
                        interrupted = True
                        break
                if not interrupted:
                    self._post("down", x1, y1)
                    mouse_down = True
                    current_xy = (float(x1), float(y1))
                    if self._wait_step(0.03):
                        interrupted = True
                step_sleep = (
                    max(0.004, (duration_ms / 1000.0) / steps)
                    if step_delay_ms is None
                    else max(0.0, step_delay_ms / 1000.0)
                )
                if not interrupted:
                    for px, py in drag_pts:
                        if self._cancel_event.is_set():
                            interrupted = True
                            break
                        self._post("drag", px, py)
                        current_xy = (px, py)
                        if self._wait_step(step_sleep):
                            interrupted = True
                            break
                if mouse_down:
                    up_x, up_y = current_xy if interrupted else (float(x2), float(y2))
                    self._post("up", up_x, up_y)
                    mouse_down = False
                if not interrupted:
                    self._wait_step(random.uniform(0.08, 0.18))
                    if self._cancel_event.is_set():
                        interrupted = True
            else:
                step_sleep = (
                    self.mock_step_delay_s
                    if step_delay_ms is None
                    else max(0.0, step_delay_ms / 1000.0)
                )
                for px, py in drag_pts:
                    current_xy = (px, py)
                    if self._wait_step(step_sleep):
                        interrupted = True
                        break
            self._last_xy = current_xy if interrupted else (float(x2), float(y2))
            event["interrupted"] = interrupted
            overlay = normalize_overlay_coords(
                "drag",
                float(x1),
                float(y1),
                float(x2),
                float(y2),
                self._geometry,
                label=label,
                interrupted=interrupted,
            )
            return {
                "ok": True,
                "interrupted": interrupted,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "action_id": action_id,
                "backend": self.backend_name,
                "from": [float(x1), float(y1)],
                "to": [float(x2), float(y2)],
                "normalized_overlay": overlay,
            }
        finally:
            if mouse_down and self.backend_name in ("quartz", "native-cocoa-bridge"):
                try:
                    self._post("up", current_xy[0], current_xy[1])
                except Exception:
                    pass
            self._end_action(action_id)

    def screenshot(self) -> bytes:
        if self.backend_name == "mock":
            return MOCK_PNG_BYTES
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_path = tf.name
            proc = subprocess.run(
                ["screencapture", "-x", "-t", "png", tmp_path],
                capture_output=True,
                check=False,
            )
            data = (
                Path(tmp_path).read_bytes()
                if proc.returncode == 0 and os.path.exists(tmp_path)
                else b""
            )
            if proc.returncode != 0 or not data:
                stderr = proc.stderr.decode(errors="replace").strip()
                raise RuntimeError(
                    f"screencapture failed (rc={proc.returncode}): {stderr}"
                )
            return data
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def capture_frame(
        self,
        width: int = 640,
        height: int = 360,
        quality: int = 70,
    ) -> dict[str, Any]:
        """Capture Hearthstone window resized to `width x height` JPEG."""
        t0 = time.monotonic()
        w = max(64, min(1920, int(width)))
        h = max(64, min(1080, int(height)))
        q = max(10, min(95, int(quality)))
        win_info = self._detect_window_info()
        geom = win_info["geometry"] if win_info is not None else self._geometry

        if self.backend_name == "mock":
            step = self._frame_seq
            self._frame_seq += 1
            jpeg = make_synthetic_jpeg_frame(width=w, height=h, quality=q, step=step)
        else:
            jpeg = self._capture_live_jpeg(win_info, width=w, height=h, quality=q)

        b64 = base64.b64encode(jpeg).decode("ascii")
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "mime_type": "image/jpeg",
            "width": w,
            "height": h,
            "quality": q,
            "image_b64": b64,
            "data_url": f"data:image/jpeg;base64,{b64}",
            "window_bounds": geom.to_dict(),
            "latency_ms": latency_ms,
            "timestamp": _utc_now(),
        }

    def _capture_live_jpeg(
        self,
        win_info: dict[str, Any] | None,
        *,
        width: int,
        height: int,
        quality: int,
    ) -> bytes:
        from PIL import Image

        pil_img = None
        wid = win_info.get("window_id") if win_info else None
        titlebar = float(win_info.get("titlebar_height", 0.0)) if win_info else 0.0

        # 1. Preferred: fast Quartz CGWindowListCreateImage for the Hearthstone window
        if wid is not None and self._quartz is not None and hasattr(
            self._quartz, "CGWindowListCreateImage"
        ):
            try:
                cg_img = self._quartz.CGWindowListCreateImage(
                    self._quartz.CGRectNull,
                    self._quartz.kCGWindowListOptionIncludingWindow,
                    int(wid),
                    getattr(self._quartz, "kCGWindowImageBoundsIgnoreFraming", 1),
                )
                if cg_img is not None:
                    pil_img = _cgimage_to_pil(self._quartz, cg_img)
            except Exception:
                pil_img = None

        # 2. Fallback: `screencapture -x -o -l <window_id>` via temp file
        if pil_img is None and wid is not None:
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                    tmp_path = tf.name
                proc = subprocess.run(
                    [
                        "screencapture",
                        "-x",
                        "-o",
                        "-l",
                        str(wid),
                        "-t",
                        "jpg",
                        tmp_path,
                    ],
                    capture_output=True,
                    check=False,
                )
                if proc.returncode == 0 and os.path.exists(tmp_path):
                    raw_jpg = Path(tmp_path).read_bytes()
                    if raw_jpg:
                        with Image.open(io.BytesIO(raw_jpg)) as img:
                            pil_img = img.convert("RGB")
            except Exception:
                pil_img = None
            finally:
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

        # 3. Last resort: full display capture
        if pil_img is None:
            raw_png = self.screenshot()
            with Image.open(io.BytesIO(raw_png)) as img:
                pil_img = img.convert("RGB")
            titlebar = 0.0

        # Trim macOS titlebar from windowed capture when applicable
        if titlebar > 0 and win_info is not None:
            raw_h = float(win_info.get("raw_bounds", {}).get("height", 0.0))
            if raw_h > titlebar and pil_img.height > 40:
                scale = pil_img.height / raw_h
                crop_top = int(round(titlebar * scale))
                if 0 < crop_top < pil_img.height - 20:
                    pil_img = pil_img.crop((0, crop_top, pil_img.width, pil_img.height))

        resized = pil_img.resize((width, height))
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()


class VMExecutorHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        token: str,
        backend: PointerBackend,
    ):
        self.auth_token = token
        self.backend = backend
        super().__init__(server_address, _VMExecutorHandler)


class _VMExecutorHandler(BaseHTTPRequestHandler):
    server: VMExecutorHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _check_auth(self) -> bool:
        expected = self.server.auth_token
        if not expected:
            return True
        header = self.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Missing Bearer token"})
            return False
        provided = header[len("Bearer ") :].strip()
        if not hmac.compare_digest(expected, provided):
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid Bearer token"})
            return False
        return True

    def _read_json(self, *, allow_empty: bool = False) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0 and allow_empty:
            return {}
        if length <= 0 or length > 1_000_000:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return None
        try:
            body = self.rfile.read(length)
            parsed = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return None
        if not isinstance(parsed, dict):
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"}
            )
            return None
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/health":
            self._send_json(HTTPStatus.OK, self.server.backend.health_info())
            return
        if path == "/frame":
            if not self._check_auth():
                return
            qs = parse_qs(parsed.query)
            try:
                width = int(qs.get("width", ["640"])[0])
                height = int(qs.get("height", ["360"])[0])
                quality = int(qs.get("quality", ["70"])[0])
            except ValueError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "width, height, and quality must be integers"},
                )
                return
            try:
                frame = self.server.backend.capture_frame(
                    width=width, height=height, quality=quality
                )
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, frame)
            return
        if path == "/screenshot":
            if not self._check_auth():
                return
            try:
                png = self.server.backend.screenshot()
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.end_headers()
            self.wfile.write(png)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_auth():
            return
        path = urlparse(self.path).path
        if path == "/interrupt":
            _ = self._read_json(allow_empty=True)
            result = self.server.backend.interrupt()
            self._send_json(HTTPStatus.OK, result)
            return
        if path == "/launch-hearthstone":
            body = self._read_json(allow_empty=True)
            if body is None:
                return
            result = self.server.backend.launch_hearthstone(
                force_restart=bool(body.get("force_restart", False))
            )
            status = (
                HTTPStatus.OK
                if result.get("ok")
                else HTTPStatus.INTERNAL_SERVER_ERROR
            )
            self._send_json(status, result)
            return
        body = self._read_json()
        if body is None:
            return
        if path == "/click":
            if "x" not in body or "y" not in body:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "x and y required"})
                return
            step_delay = (
                float(body["step_delay_ms"])
                if body.get("step_delay_ms") is not None
                else None
            )
            result = self.server.backend.click(
                float(body["x"]),
                float(body["y"]),
                label=str(body.get("label", "")),
                step_delay_ms=step_delay,
            )
            self._send_json(HTTPStatus.OK, result)
            return
        if path == "/drag":
            required = ("x1", "y1", "x2", "y2")
            if not all(k in body for k in required):
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "x1, y1, x2, y2 required"}
                )
                return
            step_delay = (
                float(body["step_delay_ms"])
                if body.get("step_delay_ms") is not None
                else None
            )
            result = self.server.backend.drag(
                float(body["x1"]),
                float(body["y1"]),
                float(body["x2"]),
                float(body["y2"]),
                duration_ms=int(body.get("duration_ms", 240)),
                label=str(body.get("label", "")),
                step_delay_ms=step_delay,
            )
            self._send_json(HTTPStatus.OK, result)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    token: str = "",
    mock: bool = False,
    mock_step_delay_s: float = 0.0,
    auto_focus_hearthstone: bool | None = None,
    focus_throttle_s: float = 3.0,
) -> VMExecutorHTTPServer:
    """Create a configured VMExecutorHTTPServer (use port=0 for ephemeral port)."""
    backend = PointerBackend(
        mock=mock,
        mock_step_delay_s=mock_step_delay_s,
        auto_focus_hearthstone=auto_focus_hearthstone,
        focus_throttle_s=focus_throttle_s,
    )
    return VMExecutorHTTPServer((host, port), token=token, backend=backend)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--token",
        default=os.environ.get("BG_VM_EXECUTOR_TOKEN", ""),
        help="Bearer auth token (defaults to BG_VM_EXECUTOR_TOKEN env var)",
    )
    parser.add_argument(
        "--mock", action="store_true", help="Use mock pointer backend"
    )
    args = parser.parse_args()
    server = create_server(args.host, args.port, token=args.token, mock=args.mock)
    actual_host, actual_port = server.server_address[:2]
    print(
        json.dumps(
            {
                "status": "listening",
                "host": actual_host,
                "port": actual_port,
                "backend": server.backend.backend_name,
                "auth_enabled": bool(args.token),
            }
        ),
        flush=True,
    )
    shutdown_started = threading.Event()

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        if not shutdown_started.is_set():
            shutdown_started.set()
            threading.Thread(target=server.shutdown, daemon=True).start()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.backend.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
