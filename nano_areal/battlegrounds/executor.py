"""Dual-mode non-intrusive Battlegrounds GUI executor (VM HTTP, Quartz, Dry-Run)."""

from __future__ import annotations

import asyncio
import base64
import ctypes
import io
import logging
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from nano_areal.battlegrounds.power_log import BattlegroundsState
from nano_areal.battlegrounds.state_prompt import LegalAction

logger = logging.getLogger(__name__)

BATTLE_NET_BIN_PATHS: tuple[str, ...] = (
    "/Applications/Battle.net.app/Contents/MacOS/Battle.net",
    "/Volumes/workspace/Battle.net.app/Contents/MacOS/Battle.net",
)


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
    interrupted: bool = False


@dataclass(frozen=True)
class CapturedFrame:
    """One captured Hearthstone client frame resized for VLM perception."""

    jpeg_bytes: bytes
    width: int
    height: int
    timestamp: float
    latency_ms: float = 0.0
    window_bounds: dict[str, float] | None = None

    @property
    def data_url(self) -> str:
        encoded = base64.b64encode(self.jpeg_bytes).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


REFERENCE_ASPECT_16_9: float = 16.0 / 9.0
REFERENCE_ASPECT_16_10: float = 16.0 / 10.0
# Calibrated reference aspect ratio for `BoardGeometry` tavern coordinates
# (measured against 1920x1200 live screenshots `t11_s0087.jpg` / `t15_s0003.jpg`).
BOARD_REFERENCE_ASPECT: float = REFERENCE_ASPECT_16_10
# Standard 16:9 reference aspect ratio for fallback lobby/menu UI coordinates.
UI_REFERENCE_ASPECT: float = REFERENCE_ASPECT_16_9


def clamp01(value: float) -> float:
    """Clamp a normalized coordinate strictly into [0.0, 1.0]."""
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def project_reference_coords(
    x_ref: float,
    y_ref: float,
    geometry: BoardGeometry | None = None,
    *,
    ref_aspect: float = UI_REFERENCE_ASPECT,
    min_coord: float = 0.01,
    max_coord: float = 0.99,
    round_digits: int | None = 4,
) -> tuple[float, float]:
    """Project reference-aspect normalized coords onto a live window's aspect ratio.

    Hearthstone scales its fixed-aspect UI to window height `H` and centers it
    horizontally, adding wider side wooden pillarboxes on wider windows
    (`W / H > ref_aspect`) and narrower margins on taller windows.

    CRITICAL: Call this ONLY for hardcoded reference-space coordinates. Never
    call this on VLM-predicted coordinates from a live captured frame (those
    are already in actual window normalized space).
    """
    lo = float(min_coord)
    hi = float(max_coord)

    def _fmt(val: float) -> float:
        clamped = max(lo, min(hi, float(val)))
        return round(clamped, round_digits) if round_digits is not None else clamped

    if not (math.isfinite(x_ref) and math.isfinite(y_ref)):
        mid = _fmt(0.5)
        return (mid, mid)
    if (
        geometry is None
        or not (math.isfinite(geometry.width) and math.isfinite(geometry.height))
        or geometry.width <= 0.0
        or geometry.height <= 0.0
        or not math.isfinite(ref_aspect)
        or ref_aspect <= 0.0
    ):
        return (_fmt(x_ref), _fmt(y_ref))
    actual_aspect = float(geometry.width) / float(geometry.height)
    if not math.isfinite(actual_aspect) or actual_aspect <= 0.0:
        return (_fmt(x_ref), _fmt(y_ref))
    if abs(actual_aspect - ref_aspect) < 1e-6:
        x_actual = float(x_ref)
    else:
        x_actual = 0.5 + (float(x_ref) - 0.5) * (ref_aspect / actual_aspect)
    y_actual = float(y_ref)
    return (_fmt(x_actual), _fmt(y_actual))


def _build_normalized_box(
    x: float, y: float, *, kind: str
) -> list[float]:
    bw = 0.10 if kind == "drag" else 0.08
    bh = 0.18 if kind == "drag" else 0.10
    bx = clamp01(x - bw / 2.0)
    by = clamp01(y - bh / 2.0)
    bw = clamp01(min(bw, 1.0 - bx))
    bh = clamp01(min(bh, 1.0 - by))
    return [round(bx, 4), round(by, 4), round(bw, 4), round(bh, 4)]


def normalize_overlay_coords(
    kind: Literal["click", "drag"],
    x1: float,
    y1: float,
    x2: float | None,
    y2: float | None,
    geometry: BoardGeometry,
    *,
    label: str = "",
    interrupted: bool = False,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Convert pixel coordinates to normalized [0.0, 1.0] HUD overlay metadata."""
    w = max(1.0, float(geometry.width))
    h = max(1.0, float(geometry.height))
    nx1 = round(clamp01((float(x1) - geometry.offset_x) / w), 4)
    ny1 = round(clamp01((float(y1) - geometry.offset_y) / h), 4)
    if x2 is None or y2 is None:
        nx2, ny2 = nx1, ny1
    else:
        nx2 = round(clamp01((float(x2) - geometry.offset_x) / w), 4)
        ny2 = round(clamp01((float(y2) - geometry.offset_y) / h), 4)
    return {
        "kind": kind,
        "x1": nx1,
        "y1": ny1,
        "x2": nx2,
        "y2": ny2,
        "box": _build_normalized_box(nx1, ny1, kind=kind),
        "label": label,
        "interrupted": bool(interrupted),
        "timestamp": timestamp or _utc_now(),
    }


def normalize_overlay(
    cmd: ExecutorCommand,
    geometry: BoardGeometry,
    *,
    label: str = "",
    interrupted: bool = False,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Convert an ExecutorCommand into normalized [0.0, 1.0] HUD overlay metadata."""
    return normalize_overlay_coords(
        cmd.kind,
        cmd.x1,
        cmd.y1,
        cmd.x2,
        cmd.y2,
        geometry,
        label=label or cmd.description,
        interrupted=interrupted,
        timestamp=timestamp,
    )


def normalized_to_pixel(
    nx: float, ny: float, geometry: BoardGeometry
) -> Point:
    """Map normalized [0.0, 1.0] viewport coordinates to screen pixels."""
    cx = clamp01(nx)
    cy = clamp01(ny)
    return Point(
        round(geometry.offset_x + cx * geometry.width, 2),
        round(geometry.offset_y + cy * geometry.height, 2),
    )


def make_synthetic_jpeg_frame(
    width: int = 640,
    height: int = 360,
    quality: int = 70,
    step: int = 0,
) -> bytes:
    """Create a valid, deterministic, changing RGB JPEG frame for dry-run/mock tests."""
    from PIL import Image, ImageDraw

    w = max(16, int(width))
    h = max(16, int(height))
    bg_r = (32 + (step * 29)) % 180 + 20
    bg_g = (48 + (step * 43)) % 180 + 20
    bg_b = (72 + (step * 61)) % 180 + 20
    img = Image.new("RGB", (w, h), (bg_r, bg_g, bg_b))
    draw = ImageDraw.Draw(img)
    # Moving tavern-card-like rectangles so consecutive frames have clear visual diff
    card_w = max(8, w // 8)
    card_h = max(8, h // 4)
    offset = (step * max(12, w // 12)) % max(1, w - card_w)
    draw.rectangle(
        [offset, h // 4, offset + card_w, h // 4 + card_h],
        fill=(240 - bg_r % 120, 190, 70),
        outline=(255, 255, 255),
        width=2,
    )
    draw.rectangle(
        [w // 3, (h * 2) // 3, (w * 2) // 3, min(h - 2, (h * 2) // 3 + h // 5)],
        fill=(70, (120 + step * 37) % 240, 210),
    )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=max(10, min(95, int(quality))))
    return buf.getvalue()


class BoardGeometry:
    """Deterministic aspect-ratio-aware geometric coordinate calculator for BG.

    Reference coordinates are stored on a 1280x720 virtual grid calibrated on
    1920x1200 (16:10) Hearthstone Battlegrounds screenshots (`t11_s0087.jpg` and
    `t15_s0003.jpg`), then projected dynamically to the live Hearthstone window
    aspect ratio (`width / height`) and offset `(offset_x, offset_y)`.
    """

    BASE_WIDTH = 1280.0
    BASE_HEIGHT = 720.0
    REF_ASPECT = BOARD_REFERENCE_ASPECT

    def __init__(
        self,
        width: float = 1280.0,
        height: float = 720.0,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        *,
        ref_aspect: float | None = None,
    ):
        self.width = float(width)
        self.height = float(height)
        self.offset_x = float(offset_x)
        self.offset_y = float(offset_y)
        self.ref_aspect = (
            self.REF_ASPECT if ref_aspect is None else float(ref_aspect)
        )
        self._sx = self.width / self.BASE_WIDTH
        self._sy = self.height / self.BASE_HEIGHT

    @property
    def aspect_ratio(self) -> float:
        if self.height <= 0.0 or not math.isfinite(self.height):
            return self.ref_aspect
        return self.width / self.height

    def _pt(self, x: float, y: float) -> Point:
        x_ref = float(x) / self.BASE_WIDTH
        y_ref = float(y) / self.BASE_HEIGHT
        nx, ny = project_reference_coords(
            x_ref,
            y_ref,
            self,
            ref_aspect=self.ref_aspect,
            round_digits=None,
        )
        return Point(
            round(self.offset_x + nx * self.width, 2),
            round(self.offset_y + ny * self.height, 2),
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
        spacing = 105.0 if n <= 6 else 95.0
        x = self._centered_x(index, n, center_x=640.0, spacing=spacing)
        return self._pt(x, 263.0)

    def timewarped_slot(self, index: int, count: int) -> Point:
        """Center coordinate of Timewarped Tavern offer `index` of `count`.

        Calibrated against 1920x1200 live screenshots (`t15_s0003.jpg`):
        5 glowing cards centered at x=0.50 with spacing ~0.082 (~105px at 1280w)
        and y=0.365 (~262.8px at 720h).
        """
        n = max(1, min(count, 7))
        spacing = 105.0 if n <= 6 else 95.0
        x = self._centered_x(index, n, center_x=640.0, spacing=spacing)
        return self._pt(x, 262.8)

    def board_slot(self, index: int, count: int) -> Point:
        """Center coordinate of board minion `index` (0-based) for `count` in 1..7."""
        n = max(1, min(count, 7))
        spacing = 108.0 if n <= 6 else 96.0
        x = self._centered_x(index, n, center_x=640.0, spacing=spacing)
        return self._pt(x, 400.0)

    def board_drop_slot(self, insert_pos_1based: int, current_count: int) -> Point:
        """Drop target for playing a minion at 1-based position `insert_pos_1based`."""
        if current_count <= 0:
            return self._pt(640.0, 403.2)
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
        return self._pt(x, 403.2)

    def hand_slot(self, index: int, count: int) -> Point:
        """Center coordinate of hand card `index` (0-based) for `count` in 1..10."""
        n = max(1, min(count, 10))
        # Narrow spacing gracefully as hand fills up
        span = min(440.0, max(72.0, (n - 1) * 68.0))
        spacing = span / max(1, n - 1) if n > 1 else 0.0
        x = self._centered_x(index, n, center_x=615.0, spacing=spacing)
        return self._pt(x, 669.6)

    def discover_slot(self, index: int, count: int) -> Point:
        """Center coordinate for discover / hero-select option `index` (0-based)."""
        n = max(1, min(count, 8))
        if n <= 4:
            spacing = {1: 0.0, 2: 260.0, 3: 240.0, 4: 195.0}[n]
        else:
            spacing = min(165.0, 820.0 / max(1, n - 1))
        x = self._centered_x(index, n, center_x=640.0, spacing=spacing)
        return self._pt(x, 360.0)

    def upgrade_button(self) -> Point:
        """Tavern Upgrade button center — calibrated on t11_s0087.jpg (0.400, 0.182)."""
        return self._pt(512.0, 131.0)

    def refresh_button(self) -> Point:
        """Tavern Refresh button center — calibrated on t11_s0087.jpg (0.597, 0.182)."""
        return self._pt(764.0, 131.0)

    def freeze_button(self) -> Point:
        """Tavern Freeze button center — calibrated on t11_s0087.jpg (0.658, 0.164)."""
        return self._pt(842.0, 118.0)

    def hero_power_button(self) -> Point:
        """Hero Power button center — calibrated on t11_s0087.jpg (0.591, 0.803)."""
        return self._pt(756.0, 578.0)

    def end_turn_button(self) -> Point:
        """End Turn / timer button — calibrated on t11_s0087.jpg (0.842, 0.457)."""
        return self._pt(1078.0, 329.0)

    def bob_sell_zone(self) -> Point:
        """Drag target over Bartender Bob (0.500, 0.194) to sell a board minion."""
        return self._pt(640.0, 140.0)

    def hand_buy_drop_zone(self) -> Point:
        """Drop target over the player's hero portrait (0.50, 0.77) to buy a card."""
        return self._pt(640.0, 554.4)

    def spell_cast_zone(self) -> Point:
        """Neutral board center target for untargeted spells."""
        return self._pt(640.0, 360.0)

    def hero_confirm_button(self) -> Point:
        """Centered Confirm (确认) button below hero portraits on HERO_SELECT."""
        return self._pt(640.0, 554.0)

    def to_dict(self) -> dict[str, float]:
        return {
            "width": self.width,
            "height": self.height,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
        }


DEFAULT_HEARTHSTONE_APP_PATHS: tuple[str, ...] = (
    "/Volumes/workspace/Hearthstone/Hearthstone.app",
    "/Applications/Hearthstone/Hearthstone.app",
    "/Applications/Hearthstone.app",
)


def is_local_vm_url(url: str) -> bool:
    """Return True if `url` targets the local host (`127.0.0.1`, `localhost`, `::1`)."""
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def get_frontmost_app_name() -> str | None:
    """Return the active macOS frontmost application name without TCC prompts."""
    if sys.platform != "darwin":
        return None
    try:
        from AppKit import NSWorkspace  # type: ignore

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        if app is None:
            return None
        name = app.localizedName()
        return str(name) if name else None
    except Exception:
        return None


def _is_hearthstone_app_name(name: str | None) -> bool:
    if not name:
        return False
    low = name.lower()
    return "hearthstone" in low or "炉石" in name


async def activate_hearthstone_app(
    *,
    app_paths: tuple[str, ...] = DEFAULT_HEARTHSTONE_APP_PATHS,
    settle_s: float = 0.15,
) -> bool:
    """Bring Hearthstone to the foreground on macOS without Accessibility TCC.

    Uses non-blocking `open -a` on `/Volumes/workspace/Hearthstone/Hearthstone.app`
    (or existing standard paths) with fallback to `open -a Hearthstone`.
    """
    if sys.platform != "darwin":
        return False
    if _is_hearthstone_app_name(get_frontmost_app_name()):
        return True

    candidates: list[str] = []
    for candidate in app_paths:
        if Path(candidate).exists():
            candidates.append(candidate)
            break
    candidates.append("Hearthstone")

    for target in candidates:
        try:
            proc = await asyncio.create_subprocess_exec(
                "open",
                "-a",
                target,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.wait(), timeout=3.0)
            if proc.returncode == 0:
                if settle_s > 0:
                    await asyncio.sleep(settle_s)
                return True
        except Exception:
            continue
    return False


def _find_best_hearthstone_window(
    windows: Any,
) -> tuple[float, float, float, float, int | None, str] | None:
    if not windows:
        return None

    best_area = -1.0
    best_match: tuple[float, float, float, float, int | None, str] | None = None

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

        raw_wid = win.get("kCGWindowNumber")
        window_id: int | None = None
        if raw_wid is not None and not isinstance(raw_wid, bool):
            try:
                window_id = int(raw_wid)
            except (TypeError, ValueError):
                window_id = None

        area = w * h
        if area > best_area:
            best_area = area
            best_match = (x, y, w, h, window_id, owner)

    return best_match


def detect_hearthstone_window_info(
    quartz_module: Any = None,
    titlebar_height: float = 28.0,
) -> dict[str, Any] | None:
    """Detect the Hearthstone window and return geometry, window_id, and on_screen.

    Checks `kCGWindowListOptionOnScreenOnly` first (`on_screen=True`), and falls
    back to `kCGWindowListOptionAll` (`on_screen=False`) when Hearthstone is on
    another Space or in the background.
    """
    quartz = quartz_module
    if quartz is None:
        try:
            import Quartz as quartz  # type: ignore
        except ImportError:
            return None

    null_id = getattr(quartz, "kCGNullWindowID", 0)
    on_screen_opt = getattr(quartz, "kCGWindowListOptionOnScreenOnly", 1)
    all_opt = getattr(quartz, "kCGWindowListOptionAll", 0)

    best_match: tuple[float, float, float, float, int | None, str] | None = None
    on_screen = True

    for options, is_on_screen in ((on_screen_opt, True), (all_opt, False)):
        try:
            windows = quartz.CGWindowListCopyWindowInfo(options, null_id)
        except Exception:
            continue
        match = _find_best_hearthstone_window(windows)
        if match is not None:
            best_match = match
            on_screen = is_on_screen
            break

    if best_match is None:
        return None

    x, y, w, h, window_id, owner = best_match
    tb = max(0.0, float(titlebar_height)) if y > 0.0 else 0.0
    geometry = BoardGeometry(
        width=w,
        height=max(300.0, h - tb),
        offset_x=x,
        offset_y=y + tb,
    )
    return {
        "geometry": geometry,
        "window_id": window_id,
        "owner_name": owner,
        "raw_bounds": {"x": x, "y": y, "width": w, "height": h},
        "titlebar_height": tb,
        "on_screen": on_screen,
    }


def detect_hearthstone_window_bounds(
    quartz_module: Any = None,
    titlebar_height: float = 28.0,
) -> BoardGeometry | None:
    """Detect the Hearthstone window and return its BoardGeometry.

    Queries `CGWindowListCopyWindowInfo` with `kCGWindowListOptionOnScreenOnly`
    first (falling back to `kCGWindowListOptionAll` if off-screen) and
    `kCGNullWindowID` for the largest layer-0 window whose
    `kCGWindowOwnerName` contains `"hearthstone"` (case-insensitive) or
    `"炉石"` with width >= 400 and height >= 300.

    Subtracts `titlebar_height` (default 28.0px) from height and shifts
    `offset_y` down by `titlebar_height` when `y > 0` (windowed mode); skips
    titlebar subtraction when `y <= 0` (fullscreen).
    """
    info = detect_hearthstone_window_info(
        quartz_module=quartz_module,
        titlebar_height=titlebar_height,
    )
    if info is None:
        return None
    return info["geometry"]


def check_screen_recording_ready() -> bool | None:
    """Return macOS Screen Recording preflight status, or None off macOS."""
    if sys.platform != "darwin":
        return None
    try:
        cg = ctypes.CDLL(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        fn = cg.CGPreflightScreenCaptureAccess
        fn.restype = ctypes.c_bool
        fn.argtypes = []
        return bool(fn())
    except Exception:
        return None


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
        cmds = [ExecutorCommand("click", pt.x, pt.y, description=action.label)]
        if state.phase == "hero_select":
            confirm = geom.hero_confirm_button()
            cmds.append(
                ExecutorCommand(
                    "click",
                    confirm.x,
                    confirm.y,
                    description="Confirm hero (确认)",
                )
            )
        return cmds

    if action.action_type == "BUY_TIMEWARPED" or (
        action.action_type == "BUY" and p.get("timewarped")
    ):
        idx = int(p.get("shop_index", 0))
        count = int(p.get("shop_count", max(1, len(state.timewarped_cards))))
        src = geom.timewarped_slot(idx, count)
        dst = geom.hand_buy_drop_zone()
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 380, action.label)]

    if action.action_type == "BUY":
        idx = int(p.get("shop_index", 0))
        count = int(p.get("shop_count", max(1, len(state.shop))))
        src = geom.shop_slot(idx, count)
        dst = geom.hand_buy_drop_zone()
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 380, action.label)]

    if action.action_type == "SELL":
        idx = int(p.get("board_index", 0))
        count = int(p.get("board_count", max(1, len(state.board))))
        src = geom.board_slot(idx, count)
        dst = geom.bob_sell_zone()
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 380, action.label)]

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
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 380, action.label)]

    if action.action_type == "REORDER":
        from_idx = int(p.get("from_index", 0))
        to_idx = int(p.get("to_index", 1))
        count = int(p.get("board_count", max(2, len(state.board))))
        src = geom.board_slot(from_idx, count)
        dst = geom.board_slot(to_idx, count)
        return [ExecutorCommand("drag", src.x, src.y, dst.x, dst.y, 380, action.label)]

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
    click_pickup_drop: bool = False
    pickup_drop_delay_s: float = 0.18

    def __init__(self, geometry: BoardGeometry | None = None):
        self.geometry = geometry or BoardGeometry()

    def update_geometry_from_bounds(self, bounds: Any) -> bool:
        """Update `self.geometry` from a `{width, height, offset_x, offset_y}` dict."""
        if not isinstance(bounds, dict):
            return False
        if not all(k in bounds for k in ("width", "height", "offset_x", "offset_y")):
            return False
        try:
            w = float(bounds["width"])
            h = float(bounds["height"])
            ox = float(bounds["offset_x"])
            oy = float(bounds["offset_y"])
        except (TypeError, ValueError):
            return False
        if not (
            math.isfinite(w)
            and math.isfinite(h)
            and math.isfinite(ox)
            and math.isfinite(oy)
            and w > 0.0
            and h > 0.0
        ):
            return False
        self.geometry = BoardGeometry(
            width=w,
            height=h,
            offset_x=ox,
            offset_y=oy,
            ref_aspect=self.geometry.ref_aspect,
        )
        return True

    async def execute_action(
        self, action: LegalAction, state: BattlegroundsState
    ) -> ExecutionResult:
        t0 = time.monotonic()
        commands = action_to_commands(action, state, self.geometry)
        last_result: ExecutionResult | None = None
        for cmd in commands:
            if cmd.kind == "click":
                last_result = await self.click(cmd.x1, cmd.y1)
            elif self.click_pickup_drop and action.action_type in (
                "BUY",
                "BUY_TIMEWARPED",
                "PLAY",
                "SELL",
            ):
                assert cmd.x2 is not None and cmd.y2 is not None
                pick_res = await self.click(cmd.x1, cmd.y1)
                if not pick_res.ok:
                    return ExecutionResult(
                        ok=False,
                        mode=self.mode,
                        latency_ms=(time.monotonic() - t0) * 1000.0,
                        commands=commands,
                        detail=pick_res.detail,
                        error=pick_res.error,
                        interrupted=pick_res.interrupted,
                    )
                if self.pickup_drop_delay_s > 0:
                    await asyncio.sleep(self.pickup_drop_delay_s)
                last_result = await self.click(cmd.x2, cmd.y2)
                if last_result.ok:
                    last_result.detail = {
                        **last_result.detail,
                        "pickup_drop": True,
                        "normalized_overlay": normalize_overlay(
                            cmd,
                            self.geometry,
                            label=action.label,
                            interrupted=bool(
                                pick_res.interrupted or last_result.interrupted
                            ),
                        ),
                    }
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
                    interrupted=last_result.interrupted,
                )
        detail = dict(last_result.detail) if last_result else {}
        if commands and "normalized_overlay" not in detail:
            detail["normalized_overlay"] = normalize_overlay(
                commands[-1],
                self.geometry,
                label=action.label,
                interrupted=bool(last_result.interrupted if last_result else False),
            )
        return ExecutionResult(
            ok=True,
            mode=self.mode,
            latency_ms=(time.monotonic() - t0) * 1000.0,
            commands=commands,
            detail=detail,
            interrupted=bool(last_result.interrupted if last_result else False),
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

    async def interrupt(self) -> dict[str, Any]:
        """Abort any in-flight pointer action (Barge-In)."""
        return {"ok": True, "interrupted": False}

    async def launch_hearthstone(self, *, force_restart: bool = False) -> bool:
        """Attempt to launch or restart Hearthstone (no-op on base executor)."""
        _ = force_restart
        return False

    async def capture_frame(
        self,
        width: int = 640,
        height: int = 360,
        quality: int = 70,
    ) -> CapturedFrame | None:
        """Capture and resize a Hearthstone viewport frame to JPEG."""
        t0 = time.monotonic()
        raw = await self.screenshot()
        if not raw:
            return None
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB").resize((width, height))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=max(10, min(95, int(quality))))
        return CapturedFrame(
            jpeg_bytes=buf.getvalue(),
            width=width,
            height=height,
            timestamp=time.time(),
            latency_ms=(time.monotonic() - t0) * 1000.0,
            window_bounds=self.geometry.to_dict(),
        )

    async def aclose(self) -> None:
        return None


class VMHttpExecutor(BaseExecutor):
    """Forwards click/drag/screenshot over HTTP to `scripts/bg_vm_executor.py`."""

    mode = "vm"
    click_pickup_drop = True

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        token: str | None = None,
        *,
        geometry: BoardGeometry | None = None,
        timeout_s: float = 10.0,
        auto_focus_hearthstone: bool | None = None,
        focus_throttle_s: float = 3.0,
    ):
        super().__init__(geometry=geometry)
        self.base_url = base_url.rstrip("/")
        self.token = (
            token if token is not None else os.environ.get("BG_VM_EXECUTOR_TOKEN", "")
        )
        local_url = is_local_vm_url(self.base_url)
        self.auto_focus_hearthstone = (
            (local_url and not os.environ.get("PYTEST_CURRENT_TEST"))
            if auto_focus_hearthstone is None
            else (bool(auto_focus_hearthstone) and local_url)
        )
        self.focus_throttle_s = max(0.0, float(focus_throttle_s))
        self._last_focus_ts: float = 0.0
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout_s,
            trust_env=False,
        )

    async def _ensure_hearthstone_focused(self) -> None:
        if (
            not self.auto_focus_hearthstone
            or not is_local_vm_url(self.base_url)
            or sys.platform != "darwin"
        ):
            return
        now = time.monotonic()
        frontmost = get_frontmost_app_name()
        if _is_hearthstone_app_name(frontmost):
            self._last_focus_ts = now
            return
        unfocused_min_gap = min(0.5, self.focus_throttle_s)
        elapsed = now - self._last_focus_ts
        need_focus = (
            self._last_focus_ts == 0.0
            or (frontmost is not None and elapsed >= unfocused_min_gap)
            or elapsed >= self.focus_throttle_s
        )
        if need_focus:
            await activate_hearthstone_app()
            self._last_focus_ts = time.monotonic()

    def _headers(self) -> dict[str, str]:
        if not self.token:
            return {}
        return {"Authorization": f"Bearer {self.token}"}

    async def click(self, x: float, y: float) -> ExecutionResult:
        t0 = time.monotonic()
        try:
            await self._ensure_hearthstone_focused()
            resp = await self._client.post(
                "/click",
                json={"x": x, "y": y},
                headers=self._headers(),
            )
            resp.raise_for_status()
            data = resp.json()
            return ExecutionResult(
                ok=bool(data.get("ok", True)),
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[ExecutorCommand("click", x, y)],
                detail=data,
                interrupted=bool(data.get("interrupted", False)),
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
            await self._ensure_hearthstone_focused()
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
            data = resp.json()
            return ExecutionResult(
                ok=bool(data.get("ok", True)),
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[ExecutorCommand("drag", x1, y1, x2, y2, duration_ms)],
                detail=data,
                interrupted=bool(data.get("interrupted", False)),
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

    async def capture_frame(
        self,
        width: int = 640,
        height: int = 360,
        quality: int = 70,
    ) -> CapturedFrame | None:
        t0 = time.monotonic()
        resp = await self._client.get(
            "/frame",
            params={"width": width, "height": height, "quality": quality},
            headers=self._headers(),
        )
        resp.raise_for_status()
        data = resp.json()
        b64 = data.get("image_b64")
        if not b64:
            return None
        jpeg_bytes = base64.b64decode(b64)
        bounds = data.get("window_bounds")
        self.update_geometry_from_bounds(bounds)
        return CapturedFrame(
            jpeg_bytes=jpeg_bytes,
            width=int(data.get("width", width)),
            height=int(data.get("height", height)),
            timestamp=time.time(),
            latency_ms=float(data.get("latency_ms", (time.monotonic() - t0) * 1000.0)),
            window_bounds=bounds if isinstance(bounds, dict) else None,
        )

    async def interrupt(self) -> dict[str, Any]:
        resp = await self._client.post(
            "/interrupt",
            json={},
            headers=self._headers(),
        )
        resp.raise_for_status()
        return resp.json()

    async def health(self) -> dict[str, Any]:
        resp = await self._client.get("/health", headers=self._headers())
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict):
            self.update_geometry_from_bounds(data.get("hearthstone_window"))
        return data

    async def launch_hearthstone(self, *, force_restart: bool = False) -> bool:
        """Ask BGExecutor (`POST /launch-hearthstone`) to launch/restart Hearthstone."""
        try:
            resp = await self._client.post(
                "/launch-hearthstone",
                json={"force_restart": bool(force_restart)},
                headers=self._headers(),
            )
            resp.raise_for_status()
            data = resp.json()
            return bool(data.get("ok", False))
        except Exception as exc:
            logger.warning(
                "POST /launch-hearthstone failed (force_restart=%s): %s: %s",
                force_restart,
                type(exc).__name__,
                exc,
            )
            return False

    async def aclose(self) -> None:
        await self._client.aclose()


VMRemoteExecutor = VMHttpExecutor


class LocalMacExecutor(BaseExecutor):
    """Local macOS executor using Quartz CGEvent with Bezier motion & idle guard."""

    mode = "local"
    click_pickup_drop = True

    def __init__(
        self,
        *,
        geometry: BoardGeometry | None = None,
        auto_detect_window: bool | None = None,
        auto_focus_hearthstone: bool | None = None,
        focus_throttle_s: float = 3.0,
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
        self.auto_focus_hearthstone = (
            (not os.environ.get("PYTEST_CURRENT_TEST"))
            if auto_focus_hearthstone is None
            else bool(auto_focus_hearthstone)
        )
        self.focus_throttle_s = max(0.0, float(focus_throttle_s))
        self._last_focus_ts: float = 0.0
        self.min_jitter_ms = min_jitter_ms
        self.max_jitter_ms = max_jitter_ms
        self.idle_guard_seconds = idle_guard_seconds
        self._rng = rng or random.Random()
        self._last_pos = Point(640.0, 360.0)
        self._cancel_event = asyncio.Event()
        self._action_active = False

    async def _ensure_hearthstone_focused(self) -> None:
        if not self.auto_focus_hearthstone or sys.platform != "darwin":
            return
        now = time.monotonic()
        frontmost = get_frontmost_app_name()
        if _is_hearthstone_app_name(frontmost):
            self._last_focus_ts = now
            return
        unfocused_min_gap = min(0.5, self.focus_throttle_s)
        elapsed = now - self._last_focus_ts
        need_focus = (
            self._last_focus_ts == 0.0
            or (frontmost is not None and elapsed >= unfocused_min_gap)
            or elapsed >= self.focus_throttle_s
        )
        if need_focus:
            await activate_hearthstone_app()
            self._last_focus_ts = time.monotonic()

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

    async def interrupt(self) -> dict[str, Any]:
        was_active = self._action_active
        self._cancel_event.set()
        return {"ok": True, "interrupted": was_active, "was_active": was_active}

    async def _sleep_interruptible(self, seconds: float) -> bool:
        """Sleep up to `seconds`; returns True if interrupted by cancel_event."""
        if self._cancel_event.is_set():
            return True
        try:
            await asyncio.wait_for(self._cancel_event.wait(), timeout=max(0.0, seconds))
            return True
        except asyncio.TimeoutError:
            return self._cancel_event.is_set()

    async def click(self, x: float, y: float) -> ExecutionResult:
        t0 = time.monotonic()
        self._cancel_event.clear()
        self._action_active = True
        cmd = ExecutorCommand("click", x, y)
        try:
            await self._ensure_hearthstone_focused()
            quartz = self._import_quartz()
            await self._wait_for_idle_guard(quartz)
            target = Point(x, y)
            path = bezier_path(self._last_pos, target, steps=12, rng=self._rng)
            for pt in path:
                if self._cancel_event.is_set():
                    return ExecutionResult(
                        ok=True,
                        mode=self.mode,
                        latency_ms=(time.monotonic() - t0) * 1000.0,
                        commands=[cmd],
                        detail={
                            "interrupted": True,
                            "normalized_overlay": normalize_overlay(
                                cmd, self.geometry, interrupted=True
                            ),
                        },
                        interrupted=True,
                    )
                self._post_mouse(quartz, quartz.kCGEventMouseMoved, pt)
                if await self._sleep_interruptible(0.008):
                    return ExecutionResult(
                        ok=True,
                        mode=self.mode,
                        latency_ms=(time.monotonic() - t0) * 1000.0,
                        commands=[cmd],
                        detail={
                            "interrupted": True,
                            "normalized_overlay": normalize_overlay(
                                cmd, self.geometry, interrupted=True
                            ),
                        },
                        interrupted=True,
                    )
            self._post_mouse(quartz, quartz.kCGEventLeftMouseDown, target)
            await asyncio.sleep(self._rng.uniform(0.03, 0.07))
            self._post_mouse(quartz, quartz.kCGEventLeftMouseUp, target)
            self._last_pos = target
            await self._jitter_sleep()
            return ExecutionResult(
                ok=True,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[cmd],
                detail={
                    "interrupted": False,
                    "normalized_overlay": normalize_overlay(
                        cmd, self.geometry, interrupted=False
                    ),
                },
                interrupted=False,
            )
        except Exception as exc:
            return ExecutionResult(
                ok=False,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[cmd],
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._action_active = False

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
        self._cancel_event.clear()
        self._action_active = True
        cmd = ExecutorCommand("drag", x1, y1, x2, y2, duration_ms)
        mouse_down = False
        current_pt = self._last_pos
        try:
            await self._ensure_hearthstone_focused()
            quartz = self._import_quartz()
            await self._wait_for_idle_guard(quartz)
            start = Point(x1, y1)
            end = Point(x2, y2)
            # Move to start, mouse down, follow Bezier curve while dragging, mouse up
            for pt in bezier_path(self._last_pos, start, steps=10, rng=self._rng):
                if self._cancel_event.is_set():
                    return ExecutionResult(
                        ok=True,
                        mode=self.mode,
                        latency_ms=(time.monotonic() - t0) * 1000.0,
                        commands=[cmd],
                        detail={
                            "interrupted": True,
                            "normalized_overlay": normalize_overlay(
                                cmd, self.geometry, interrupted=True
                            ),
                        },
                        interrupted=True,
                    )
                self._post_mouse(quartz, quartz.kCGEventMouseMoved, pt)
                current_pt = pt
                if await self._sleep_interruptible(0.006):
                    return ExecutionResult(
                        ok=True,
                        mode=self.mode,
                        latency_ms=(time.monotonic() - t0) * 1000.0,
                        commands=[cmd],
                        detail={
                            "interrupted": True,
                            "normalized_overlay": normalize_overlay(
                                cmd, self.geometry, interrupted=True
                            ),
                        },
                        interrupted=True,
                    )
            self._post_mouse(quartz, quartz.kCGEventLeftMouseDown, start)
            mouse_down = True
            current_pt = start
            await asyncio.sleep(0.03)
            steps = 18
            step_delay = max(0.004, (duration_ms / 1000.0) / steps)
            for pt in bezier_path(start, end, steps=steps, rng=self._rng):
                if self._cancel_event.is_set():
                    self._post_mouse(quartz, quartz.kCGEventLeftMouseUp, current_pt)
                    mouse_down = False
                    self._last_pos = current_pt
                    return ExecutionResult(
                        ok=True,
                        mode=self.mode,
                        latency_ms=(time.monotonic() - t0) * 1000.0,
                        commands=[cmd],
                        detail={
                            "interrupted": True,
                            "normalized_overlay": normalize_overlay(
                                cmd, self.geometry, interrupted=True
                            ),
                        },
                        interrupted=True,
                    )
                self._post_mouse(quartz, quartz.kCGEventLeftMouseDragged, pt)
                current_pt = pt
                if await self._sleep_interruptible(step_delay):
                    self._post_mouse(quartz, quartz.kCGEventLeftMouseUp, current_pt)
                    mouse_down = False
                    self._last_pos = current_pt
                    return ExecutionResult(
                        ok=True,
                        mode=self.mode,
                        latency_ms=(time.monotonic() - t0) * 1000.0,
                        commands=[cmd],
                        detail={
                            "interrupted": True,
                            "normalized_overlay": normalize_overlay(
                                cmd, self.geometry, interrupted=True
                            ),
                        },
                        interrupted=True,
                    )
            self._post_mouse(quartz, quartz.kCGEventLeftMouseUp, end)
            mouse_down = False
            self._last_pos = end
            await self._jitter_sleep()
            return ExecutionResult(
                ok=True,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[cmd],
                detail={
                    "interrupted": False,
                    "normalized_overlay": normalize_overlay(
                        cmd, self.geometry, interrupted=False
                    ),
                },
                interrupted=False,
            )
        except Exception as exc:
            if mouse_down:
                try:
                    quartz = self._import_quartz()
                    self._post_mouse(quartz, quartz.kCGEventLeftMouseUp, current_pt)
                except Exception:
                    pass
            return ExecutionResult(
                ok=False,
                mode=self.mode,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                commands=[cmd],
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._action_active = False

    async def screenshot(self) -> bytes | None:
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_path = tf.name
            proc = await asyncio.create_subprocess_exec(
                "screencapture",
                "-x",
                "-t",
                "png",
                tmp_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()
            if proc.returncode != 0 or not os.path.exists(tmp_path):
                return None
            data = Path(tmp_path).read_bytes()
            return data if data else None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    async def capture_frame(
        self,
        width: int = 640,
        height: int = 360,
        quality: int = 70,
    ) -> CapturedFrame | None:
        t0 = time.monotonic()
        info = None
        try:
            quartz = self._import_quartz()
            info = detect_hearthstone_window_info(quartz)
        except Exception:
            info = None
        if info is not None:
            self.geometry = info["geometry"]

        raw_img_bytes: bytes | None = None
        wid = info.get("window_id") if info else None
        if wid is not None:
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                    tmp_path = tf.name
                proc = await asyncio.create_subprocess_exec(
                    "screencapture",
                    "-x",
                    "-o",
                    "-l",
                    str(wid),
                    "-t",
                    "jpg",
                    tmp_path,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await proc.communicate()
                if proc.returncode == 0 and os.path.exists(tmp_path):
                    data = Path(tmp_path).read_bytes()
                    if data:
                        raw_img_bytes = data
            finally:
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

        if raw_img_bytes is None:
            raw_img_bytes = await self.screenshot()
        if not raw_img_bytes:
            return None

        from PIL import Image

        with Image.open(io.BytesIO(raw_img_bytes)) as img:
            rgb = img.convert("RGB").resize((width, height))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=max(10, min(95, int(quality))))
        return CapturedFrame(
            jpeg_bytes=buf.getvalue(),
            width=width,
            height=height,
            timestamp=time.time(),
            latency_ms=(time.monotonic() - t0) * 1000.0,
            window_bounds=self.geometry.to_dict(),
        )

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
                if self.auto_detect_window:
                    self.geometry = detected
                result["hearthstone_window"] = detected.to_dict()
            return result
        except Exception as exc:
            return {
                "ok": False,
                "mode": self.mode,
                "accessibility_trusted": accessibility_trusted,
                "error": str(exc),
            }

    async def launch_hearthstone(
        self,
        *,
        force_restart: bool = False,
        bnet_paths: tuple[str, ...] | None = None,
        restart_wait_s: float = 2.0,
    ) -> bool:
        """Launch or restart local macOS Hearthstone via Battle.net launcher."""
        if sys.platform != "darwin":
            return False
        resolved_bnet_paths = (
            BATTLE_NET_BIN_PATHS if bnet_paths is None else bnet_paths
        )
        try:
            if force_restart:
                proc = await asyncio.create_subprocess_exec(
                    "pkill",
                    "-x",
                    "Hearthstone",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(proc.wait(), timeout=5.0)
                if restart_wait_s > 0.0:
                    await asyncio.sleep(restart_wait_s)
            else:
                probe = await asyncio.create_subprocess_exec(
                    "pgrep",
                    "-x",
                    "Hearthstone",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                if await asyncio.wait_for(probe.wait(), timeout=3.0) == 0:
                    await activate_hearthstone_app()
                    return True

            bnet_bin = next(
                (p for p in resolved_bnet_paths if Path(p).is_file()), None
            )
            launch_cmd = (
                [bnet_bin, "--exec=launch WTCG"]
                if bnet_bin is not None
                else ["open", "-a", "Battle.net", "--args", "--exec=launch WTCG"]
            )
            subprocess.Popen(
                launch_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        except Exception as exc:
            logger.warning(
                "Local Hearthstone launch failed (force_restart=%s): %s: %s",
                force_restart,
                type(exc).__name__,
                exc,
            )
            return False


class DryRunExecutor(BaseExecutor):
    """Deterministic in-memory executor for offline testing and CI."""

    mode = "dry-run"

    def __init__(
        self,
        *,
        geometry: BoardGeometry | None = None,
        simulated_action_delay_s: float = 0.0,
        frame_provider: Callable[[int, int, int, int], bytes] | None = None,
    ):
        super().__init__(geometry=geometry)
        self.history: list[ExecutorCommand] = []
        self.simulated_action_delay_s = max(0.0, float(simulated_action_delay_s))
        self._frame_provider = frame_provider
        self._frame_counter = 0
        self._cancel_event = asyncio.Event()
        self.interrupt_count = 0
        self._action_active = False
        self.launch_history: list[bool] = []

    async def launch_hearthstone(self, *, force_restart: bool = False) -> bool:
        self.launch_history.append(bool(force_restart))
        return True

    async def interrupt(self) -> dict[str, Any]:
        was_active = self._action_active
        self._cancel_event.set()
        self.interrupt_count += 1
        return {
            "ok": True,
            "interrupted": True,
            "was_active": was_active,
            "interrupt_count": self.interrupt_count,
        }

    async def _run_simulated_delay(self) -> bool:
        if self.simulated_action_delay_s <= 0.0:
            return self._cancel_event.is_set()
        try:
            await asyncio.wait_for(
                self._cancel_event.wait(), timeout=self.simulated_action_delay_s
            )
            return True
        except asyncio.TimeoutError:
            return self._cancel_event.is_set()

    async def click(self, x: float, y: float) -> ExecutionResult:
        t0 = time.monotonic()
        self._cancel_event.clear()
        self._action_active = True
        cmd = ExecutorCommand("click", x, y)
        try:
            self.history.append(cmd)
            interrupted = await self._run_simulated_delay()
            return ExecutionResult(
                ok=True,
                mode=self.mode,
                latency_ms=max(0.1, (time.monotonic() - t0) * 1000.0),
                commands=[cmd],
                detail={
                    "simulated": True,
                    "interrupted": interrupted,
                    "normalized_overlay": normalize_overlay(
                        cmd, self.geometry, interrupted=interrupted
                    ),
                },
                interrupted=interrupted,
            )
        finally:
            self._action_active = False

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
        self._cancel_event.clear()
        self._action_active = True
        cmd = ExecutorCommand("drag", x1, y1, x2, y2, duration_ms)
        try:
            self.history.append(cmd)
            interrupted = await self._run_simulated_delay()
            return ExecutionResult(
                ok=True,
                mode=self.mode,
                latency_ms=max(0.1, (time.monotonic() - t0) * 1000.0),
                commands=[cmd],
                detail={
                    "simulated": True,
                    "interrupted": interrupted,
                    "normalized_overlay": normalize_overlay(
                        cmd, self.geometry, interrupted=interrupted
                    ),
                },
                interrupted=interrupted,
            )
        finally:
            self._action_active = False

    async def screenshot(self) -> bytes | None:
        # Minimal valid 1x1 transparent PNG
        return (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
            b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )

    async def capture_frame(
        self,
        width: int = 640,
        height: int = 360,
        quality: int = 70,
    ) -> CapturedFrame | None:
        t0 = time.monotonic()
        step = self._frame_counter
        self._frame_counter += 1
        if self._frame_provider is not None:
            jpeg_bytes = self._frame_provider(width, height, quality, step)
        else:
            jpeg_bytes = make_synthetic_jpeg_frame(
                width=width, height=height, quality=quality, step=step
            )
        return CapturedFrame(
            jpeg_bytes=jpeg_bytes,
            width=width,
            height=height,
            timestamp=time.time(),
            latency_ms=max(0.1, (time.monotonic() - t0) * 1000.0),
            window_bounds=self.geometry.to_dict(),
        )

    async def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "mode": self.mode,
            "backend": "dry-run",
            "executed_commands": len(self.history),
            "interrupt_count": self.interrupt_count,
        }


def create_executor(
    mode: Literal["vm", "local", "dry-run"],
    *,
    vm_url: str = "http://127.0.0.1:8765",
    vm_token: str | None = None,
    geometry: BoardGeometry | None = None,
    idle_guard_seconds: float = 0.0,
    auto_focus_hearthstone: bool | None = None,
) -> BaseExecutor:
    """Factory creating the requested Battlegrounds executor."""
    if mode == "vm":
        return VMHttpExecutor(
            base_url=vm_url,
            token=vm_token,
            geometry=geometry,
            auto_focus_hearthstone=auto_focus_hearthstone,
        )
    if mode == "local":
        return LocalMacExecutor(
            geometry=geometry,
            idle_guard_seconds=idle_guard_seconds,
            auto_focus_hearthstone=auto_focus_hearthstone,
        )
    if mode == "dry-run":
        return DryRunExecutor(geometry=geometry)
    raise ValueError(f"Unknown executor mode: {mode!r}")
