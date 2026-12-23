#!/usr/bin/env python3
"""Read-only ultra-low-latency Live View Relay + Cloudflare Tunnel URL publisher.

Security boundary:
  - Binds to `127.0.0.1` by default (never exposed directly on LAN; publish only
    via a local Cloudflare Tunnel).
  - Strictly READ-ONLY: serves ONLY `GET /stream.mjpg`, `GET /frame.jpg`,
    `GET /health`, and CORS `OPTIONS` for those paths. Every other path returns
    `404` and every other HTTP method (`POST`, `PUT`, `DELETE`, `PATCH`, etc.)
    returns `405`.
  - Single upstream fan-out fetcher polls the VM `/frame` endpoint once and
    broadcasts frames to all connected viewers (capped at `--max-viewers`).
  - Adaptive polling: polls at `--active-fps` (default 3.0 FPS) while viewers
    are connected or `/frame.jpg` was hit within the last 10s; throttles down
    to `--idle-fps` (default 0.25 FPS) when nobody is watching.
  - Optional `--cloudflared` supervisor runs a quick tunnel, extracts the
    `https://*.trycloudflare.com` URL from stderr, atomically writes
    `<base_url>/stream.mjpg` to `--url-file`, auto-restarts with backoff on
    exit, and clears `--url-file` on clean SIGINT/SIGTERM shutdown.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import io
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import httpx

logger = logging.getLogger("bg_live_view_relay")

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8788
DEFAULT_VM_URL = "http://192.168.64.2:8765"
DEFAULT_WIDTH = 960
DEFAULT_HEIGHT = 540
DEFAULT_QUALITY = 72
DEFAULT_ACTIVE_FPS = 3.0
DEFAULT_IDLE_FPS = 0.25
DEFAULT_STALE_AFTER_SECONDS = 30.0
DEFAULT_FRAME_ACTIVE_WINDOW_SECONDS = 10.0
DEFAULT_MAX_VIEWERS = 24
DEFAULT_UPSTREAM_TIMEOUT_SECONDS = 2.5
DEFAULT_URL_FILE = Path("/Volumes/workspace/bg-rl-live/live-stream-url.txt")

DEFAULT_SUPABASE_CHANNEL = "bg-live-video"
DEFAULT_BROADCAST_FPS = 2.0
MAX_BROADCAST_FPS = 4.0
DEFAULT_BROADCAST_WIDTH = 800
DEFAULT_BROADCAST_HEIGHT = 450
DEFAULT_BROADCAST_QUALITY = 62
DEFAULT_VIEWER_TTL_SECONDS = 20.0
DEFAULT_PHOENIX_HEARTBEAT_SECONDS = 25.0
MAX_BROADCAST_B64_BYTES = 200 * 1024
SELF_PRESENCE_KEY = "relay-host"

MJPEG_BOUNDARY = b"frame"
ALLOWED_PATHS: frozenset[str] = frozenset({"/stream.mjpg", "/frame.jpg", "/health"})
TRYCLOUDFLARE_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
_MAX_DRAIN_BYTES = 65536


def extract_jpeg_from_response(resp: httpx.Response) -> bytes | None:
    """Extract raw JPEG bytes from VM `/frame` (raw JPEG or JSON `image_b64`)."""
    raw = resp.content
    if not raw:
        return None
    content_type = (resp.headers.get("content-type") or "").lower()
    if content_type.startswith("image/jpeg") or raw[:2] == b"\xff\xd8":
        return raw if raw[:2] == b"\xff\xd8" else None

    try:
        data: Any = resp.json()
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    b64 = data.get("image_b64")
    if not b64 and isinstance(data.get("data_url"), str):
        _, _, b64 = data["data_url"].partition(",")
    if not isinstance(b64, str) or not b64:
        return None
    try:
        decoded = base64.b64decode(b64)
    except (ValueError, TypeError):
        return None
    if decoded[:2] != b"\xff\xd8":
        return None
    return decoded


def extract_trycloudflare_url(text: str) -> str | None:
    """Extract the first `https://<subdom>.trycloudflare.com` URL from text."""
    if not text:
        return None
    match = TRYCLOUDFLARE_URL_RE.search(text)
    if match is None:
        return None
    return match.group(0)


def detect_cloudflared_bin(explicit_bin: str | None = None) -> str:
    """Locate the `cloudflared` executable."""
    if explicit_bin:
        cleaned = str(explicit_bin).strip()
        if cleaned:
            found = shutil.which(cleaned)
            if found:
                return found
            if Path(cleaned).is_file():
                return cleaned
            raise FileNotFoundError(f"cloudflared binary not found: {cleaned}")

    for candidate in (
        shutil.which("cloudflared"),
        "/opt/homebrew/bin/cloudflared",
        "/usr/local/bin/cloudflared",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "cloudflared binary not found in PATH or /opt/homebrew/bin/cloudflared; "
        "install via `brew install cloudflared` or pass --cloudflared-bin"
    )


def atomic_write_text(path: Path | str, content: str) -> Path:
    """Atomically write UTF-8 text to `path` via temp file + fsync + replace."""
    dst = Path(path).expanduser()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def write_stream_url_file(url_file: Path | str, base_url: str) -> str:
    """Atomically write `<base_url>/stream.mjpg\\n` to `url_file`."""
    cleaned = base_url.strip().rstrip("/")
    stream_url = (
        cleaned if cleaned.endswith("/stream.mjpg") else f"{cleaned}/stream.mjpg"
    )
    atomic_write_text(url_file, f"{stream_url}\n")
    return stream_url


def clear_stream_url_file(url_file: Path | str) -> None:
    """Atomically clear `url_file` (empty string) so viewers return to standby."""
    atomic_write_text(url_file, "")


def build_supabase_realtime_ws_url(
    supabase_url: str, api_key: str
) -> tuple[str, str]:
    """Build `(full_ws_url_with_apikey, redacted_ws_url)` for Supabase Realtime."""
    cleaned_url = str(supabase_url or "").strip()
    cleaned_key = str(api_key or "").strip()
    if not cleaned_url:
        raise ValueError("Missing SUPABASE_URL / --supabase-url")
    if not cleaned_key:
        raise ValueError("Missing SUPABASE_SERVICE_ROLE_KEY / --supabase-key")
    parsed = urlparse(cleaned_url)
    scheme = parsed.scheme.lower()
    if scheme == "https":
        ws_scheme = "wss"
    elif scheme == "http":
        ws_scheme = "ws"
    elif scheme in ("wss", "ws"):
        ws_scheme = scheme
    else:
        raise ValueError(f"Unsupported Supabase URL scheme: {parsed.scheme!r}")
    if not parsed.netloc:
        raise ValueError(f"Invalid Supabase URL (missing host): {cleaned_url!r}")
    base_ws = f"{ws_scheme}://{parsed.netloc}/realtime/v1/websocket"
    full_ws = f"{base_ws}?apikey={quote(cleaned_key, safe='')}&vsn=1.0.0"
    return full_ws, f"{base_ws}?apikey=***&vsn=1.0.0"


def prepare_broadcast_jpeg(
    jpeg_bytes: bytes,
    *,
    max_width: int = DEFAULT_BROADCAST_WIDTH,
    max_height: int = DEFAULT_BROADCAST_HEIGHT,
    quality: int = DEFAULT_BROADCAST_QUALITY,
    max_b64_bytes: int = MAX_BROADCAST_B64_BYTES,
) -> tuple[str, int, int]:
    """Resize/re-encode JPEG for Realtime broadcast, enforcing `<= max_b64_bytes`."""
    from PIL import Image

    target_w = max(64, int(max_width))
    target_h = max(64, int(max_height))
    q = max(20, min(90, int(quality)))
    limit = max(4096, int(max_b64_bytes))

    with Image.open(io.BytesIO(jpeg_bytes)) as src:
        rgb = src.convert("RGB")
        if rgb.width > target_w or rgb.height > target_h:
            rgb.thumbnail((target_w, target_h))
        work = rgb
        cur_q = q
        for _ in range(10):
            buf = io.BytesIO()
            work.save(buf, format="JPEG", quality=cur_q, optimize=True)
            b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
            if len(b64_str) <= limit:
                return b64_str, work.width, work.height
            if cur_q > 28:
                cur_q = max(24, cur_q - 12)
            else:
                new_w = max(160, int(work.width * 0.8))
                new_h = max(90, int(work.height * 0.8))
                if (new_w, new_h) == (work.width, work.height):
                    return b64_str, work.width, work.height
                work = work.resize((new_w, new_h))
        return b64_str, work.width, work.height


class FrameRelayHub:
    """Single upstream `/frame` poller with adaptive FPS and multi-viewer fan-out."""

    def __init__(
        self,
        *,
        vm_url: str = DEFAULT_VM_URL,
        vm_token: str | None = None,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        quality: int = DEFAULT_QUALITY,
        active_fps: float = DEFAULT_ACTIVE_FPS,
        idle_fps: float = DEFAULT_IDLE_FPS,
        stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS,
        frame_active_window_seconds: float = DEFAULT_FRAME_ACTIVE_WINDOW_SECONDS,
        max_viewers: int = DEFAULT_MAX_VIEWERS,
        upstream_timeout_s: float = DEFAULT_UPSTREAM_TIMEOUT_SECONDS,
        http_client: httpx.Client | None = None,
    ):
        self.vm_url = vm_url.rstrip("/")
        self.vm_token = (vm_token or "").strip()
        self.width = max(64, int(width))
        self.height = max(64, int(height))
        self.quality = max(10, min(95, int(quality)))
        self.active_fps = max(0.1, float(active_fps))
        self.idle_fps = max(0.05, min(self.active_fps, float(idle_fps)))
        self.stale_after_seconds = max(0.05, float(stale_after_seconds))
        self.frame_active_window_seconds = max(0.05, float(frame_active_window_seconds))
        self.max_viewers = max(1, int(max_viewers))
        self.upstream_timeout_s = max(0.2, float(upstream_timeout_s))

        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=self.upstream_timeout_s,
            trust_env=False,
        )
        self._start_mono = time.monotonic()
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._frame_bytes: bytes | None = None
        self._frame_seq: int = 0
        self._frame_ts: float = 0.0
        self._last_frame_request_ts: float = 0.0
        self._active_viewers: int = 0
        self._upstream_ok: bool = False
        self._frames_fetched: int = 0
        self._consecutive_errors: int = 0
        self._last_error: str | None = None
        self._tunnel_url: str | None = None
        self._supabase_demand_fps: float = 0.0
        self._supabase_status_fn: Callable[[], dict[str, Any]] | None = None

    def _headers(self) -> dict[str, str]:
        if not self.vm_token:
            return {}
        return {"Authorization": f"Bearer {self.vm_token}"}

    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    def _is_local_active_locked(self, now: float) -> bool:
        if self._active_viewers > 0:
            return True
        return (
            self._last_frame_request_ts > 0.0
            and (now - self._last_frame_request_ts) <= self.frame_active_window_seconds
        )

    def _is_active_locked(self, now: float) -> bool:
        return self._is_local_active_locked(now) or self._supabase_demand_fps > 0.0

    def _desired_poll_fps_locked(self, now: float) -> float:
        if self._is_local_active_locked(now):
            return max(self.active_fps, self._supabase_demand_fps)
        if self._supabase_demand_fps > 0.0:
            return max(self.idle_fps, self._supabase_demand_fps)
        return self.idle_fps

    def is_active(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else float(now)
        with self._cond:
            return self._is_active_locked(ts)

    def current_poll_fps(self, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else float(now)
        with self._cond:
            return self._desired_poll_fps_locked(ts)

    def set_tunnel_url(self, url: str | None) -> None:
        with self._cond:
            self._tunnel_url = url

    def set_supabase_status_provider(
        self, fn: Callable[[], dict[str, Any]] | None
    ) -> None:
        with self._cond:
            self._supabase_status_fn = fn

    def set_supabase_demand(self, active_viewers: int, *, fps: float) -> None:
        """Update VM polling demand from Supabase Realtime presence/ping viewers."""
        new_fps = max(0.0, float(fps)) if int(active_viewers) > 0 else 0.0
        with self._cond:
            prev_fps = self._supabase_demand_fps
            self._supabase_demand_fps = new_fps
            should_wake = new_fps > prev_fps and new_fps > 0.0
        if should_wake:
            self._wake_event.set()

    def acquire_viewer(self) -> bool:
        """Reserve a concurrent `/stream.mjpg` slot, or return False if at cap."""
        with self._cond:
            if self._active_viewers >= self.max_viewers:
                return False
            self._active_viewers += 1
        self._wake_event.set()
        return True

    def release_viewer(self) -> None:
        with self._cond:
            self._active_viewers = max(0, self._active_viewers - 1)

    def record_frame_request(self) -> None:
        with self._cond:
            self._last_frame_request_ts = time.monotonic()
        self._wake_event.set()

    def fetch_once(self) -> bytes | None:
        """Poll upstream VM `/frame` once and broadcast to waiting viewers."""
        try:
            resp = self._client.get(
                f"{self.vm_url}/frame",
                params={
                    "width": self.width,
                    "height": self.height,
                    "quality": self.quality,
                },
                headers=self._headers(),
            )
            resp.raise_for_status()
            jpeg = extract_jpeg_from_response(resp)
            if jpeg is None:
                raise ValueError("Upstream /frame returned invalid or empty JPEG")
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            with self._cond:
                self._upstream_ok = False
                self._consecutive_errors += 1
                self._last_error = err_msg
                err_count = self._consecutive_errors
            if err_count in (1, 5, 20) or err_count % 50 == 0:
                logger.warning(
                    "Upstream /frame fetch failed (#%d): %s", err_count, err_msg
                )
            return None

        now = time.monotonic()
        with self._cond:
            recovered = self._consecutive_errors
            self._frame_bytes = jpeg
            self._frame_seq += 1
            self._frame_ts = now
            self._frames_fetched += 1
            self._upstream_ok = True
            self._consecutive_errors = 0
            self._last_error = None
            self._cond.notify_all()
        if recovered > 0:
            logger.info(
                "Recovered upstream /frame capture after %d error(s)", recovered
            )
        return jpeg

    def get_latest_frame(
        self, *, wait_timeout_s: float = 1.5
    ) -> tuple[bytes, int, float] | None:
        """Return `(jpeg_bytes, seq, age_seconds)` if fresh within stale threshold."""
        self.record_frame_request()
        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        with self._cond:
            while self._frame_bytes is None and not self._stop_event.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=rem)
            if self._frame_bytes is None:
                return None
            age = max(0.0, time.monotonic() - self._frame_ts)
            if age > self.stale_after_seconds:
                return None
            return self._frame_bytes, self._frame_seq, age

    def wait_for_next_frame(
        self, last_seq: int, *, timeout_s: float = 1.0
    ) -> tuple[bytes, int] | None:
        """Wait for a fresh frame newer than `last_seq` (or `None` on timeout)."""
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        with self._cond:
            while not self._stop_event.is_set():
                if self._frame_bytes is not None and self._frame_seq != last_seq:
                    age = max(0.0, time.monotonic() - self._frame_ts)
                    if age <= self.stale_after_seconds:
                        return self._frame_bytes, self._frame_seq
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return None
                self._cond.wait(timeout=rem)
            return None

    def health_snapshot(self) -> dict[str, Any]:
        """Build `/health` JSON payload (never includes keys or secrets)."""
        now = time.monotonic()
        with self._cond:
            has_frame = self._frame_bytes is not None
            frame_age_s = max(0.0, now - self._frame_ts) if has_frame else None
            frame_age_ms = (
                int(round(frame_age_s * 1000.0)) if frame_age_s is not None else None
            )
            frame_stale = (
                True
                if frame_age_s is None
                else (frame_age_s > self.stale_after_seconds)
            )
            poll_fps = self._desired_poll_fps_locked(now)
            status_fn = self._supabase_status_fn
            snapshot: dict[str, Any] = {
                "ok": True,
                "read_only": True,
                "upstream_ok": bool(self._upstream_ok and not frame_stale),
                "frame_age_ms": frame_age_ms,
                "frame_stale": frame_stale,
                "frame_seq": self._frame_seq,
                "frame_bytes": len(self._frame_bytes) if self._frame_bytes else 0,
                "active_viewers": self._active_viewers,
                "max_viewers": self.max_viewers,
                "current_poll_fps": poll_fps,
                "active_fps": self.active_fps,
                "idle_fps": self.idle_fps,
                "frames_fetched": self._frames_fetched,
                "consecutive_errors": self._consecutive_errors,
                "last_error": self._last_error,
                "tunnel_url": self._tunnel_url,
                "uptime_seconds": max(0, int(round(now - self._start_mono))),
            }
        sb_status: dict[str, Any] = {
            "supabase_enabled": False,
            "supabase_connected": False,
            "supabase_viewers": 0,
            "supabase_frames_sent": 0,
        }
        if status_fn is not None:
            try:
                sb_raw = status_fn()
                sb_status = {
                    "supabase_enabled": bool(sb_raw.get("supabase_enabled", True)),
                    "supabase_connected": bool(sb_raw.get("supabase_connected", False)),
                    "supabase_viewers": max(0, int(sb_raw.get("supabase_viewers", 0))),
                    "supabase_frames_sent": max(
                        0, int(sb_raw.get("supabase_frames_sent", 0))
                    ),
                }
            except Exception:
                pass
        snapshot.update(sb_status)
        return snapshot

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            self.fetch_once()
            prev_fps = self.current_poll_fps()
            interval = 1.0 / max(prev_fps, 1e-3)
            deadline = t0 + interval
            while not self._stop_event.is_set():
                now = time.monotonic()
                if now >= deadline:
                    break
                cur_fps = self.current_poll_fps(now)
                if cur_fps > prev_fps:
                    # Immediately accelerate when local or Supabase viewers arrive.
                    fast_deadline = t0 + (1.0 / max(cur_fps, 1e-3))
                    if now >= fast_deadline:
                        break
                    deadline = min(deadline, fast_deadline)
                    prev_fps = cur_fps
                wait_s = deadline - now
                if prev_fps <= self.idle_fps:
                    wait_s = min(wait_s, 0.25)
                if self._wake_event.wait(timeout=max(0.005, wait_s)):
                    self._wake_event.clear()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._wake_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="bg-live-view-poller",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                pass


class LiveViewRelayServer(ThreadingHTTPServer):
    """Multi-threaded read-only HTTP server with daemon threads."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        hub: FrameRelayHub,
    ):
        self.hub = hub
        super().__init__(server_address, ReadOnlyLiveViewHandler)


class ReadOnlyLiveViewHandler(BaseHTTPRequestHandler):
    """Strict read-only HTTP handler for `/stream.mjpg`, `/frame.jpg`, `/health`."""

    protocol_version = "HTTP/1.1"
    server: LiveViewRelayServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug("HTTP %s - " + format, self.address_string(), *args)

    def _drain_small_body(self) -> None:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return
        try:
            length = int(raw_len)
        except ValueError:
            return
        if 0 < length <= _MAX_DRAIN_BYTES:
            try:
                self.rfile.read(length)
            except OSError:
                pass

    def _send_security_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")

    def _send_json(
        self,
        status: HTTPStatus,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_security_headers()
            if extra_headers:
                for key, val in extra_headers.items():
                    self.send_header(key, val)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def _send_method_not_allowed(self) -> None:
        self._drain_small_body()
        self._send_json(
            HTTPStatus.METHOD_NOT_ALLOWED,
            {"error": "Method not allowed", "read_only": True},
            extra_headers={"Allow": "GET, OPTIONS"},
        )

    def do_OPTIONS(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path not in ALLOWED_PATHS:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        try:
            self.send_response(int(HTTPStatus.NO_CONTENT))
            self._send_security_headers()
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/health":
            self._send_json(HTTPStatus.OK, self.server.hub.health_snapshot())
            return

        if path == "/frame.jpg":
            frame = self.server.hub.get_latest_frame()
            if frame is None:
                health = self.server.hub.health_snapshot()
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "error": "No fresh frame available",
                        "upstream_ok": health["upstream_ok"],
                        "frame_age_ms": health["frame_age_ms"],
                    },
                )
                return
            jpeg, seq, _age = frame
            try:
                self.send_response(int(HTTPStatus.OK))
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.send_header("X-Frame-Seq", str(seq))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(jpeg)
            except (
                BrokenPipeError,
                ConnectionResetError,
                ConnectionAbortedError,
                OSError,
            ):
                pass
            return

        if path == "/stream.mjpg":
            if not self.server.hub.acquire_viewer():
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "error": "Max concurrent viewers reached",
                        "max_viewers": self.server.hub.max_viewers,
                    },
                )
                return
            try:
                boundary = MJPEG_BOUNDARY.decode("ascii")
                self.send_response(int(HTTPStatus.OK))
                self.send_header(
                    "Content-Type",
                    f"multipart/x-mixed-replace; boundary={boundary}",
                )
                self.send_header("Pragma", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self._send_security_headers()
                self.end_headers()

                last_seq = 0
                while not self.server.hub.is_stopped():
                    nxt = self.server.hub.wait_for_next_frame(last_seq, timeout_s=1.0)
                    if nxt is None:
                        continue
                    jpeg, seq = nxt
                    header = (
                        b"--"
                        + MJPEG_BOUNDARY
                        + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode("ascii")
                        + b"\r\n\r\n"
                    )
                    self.wfile.write(header)
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    last_seq = seq
            except (
                BrokenPipeError,
                ConnectionResetError,
                ConnectionAbortedError,
                OSError,
            ):
                pass
            finally:
                self.server.hub.release_viewer()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        self._send_method_not_allowed()

    def do_PUT(self) -> None:  # noqa: N802
        self._send_method_not_allowed()

    def do_DELETE(self) -> None:  # noqa: N802
        self._send_method_not_allowed()

    def do_PATCH(self) -> None:  # noqa: N802
        self._send_method_not_allowed()

    def do_HEAD(self) -> None:  # noqa: N802
        self._send_method_not_allowed()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("do_"):
            return self._send_method_not_allowed
        raise AttributeError(name)


class CloudflaredSupervisor:
    """Supervise `cloudflared tunnel --no-autoupdate --url <local_url>`."""

    def __init__(
        self,
        *,
        target_url: str,
        url_file: Path | str = DEFAULT_URL_FILE,
        cloudflared_bin: str | None = None,
        on_url: Callable[[str | None], None] | None = None,
        initial_backoff_s: float = 2.0,
        max_backoff_s: float = 30.0,
        popen_factory: Callable[..., Any] = subprocess.Popen,
    ):
        self.target_url = target_url
        self.url_file = Path(url_file).expanduser()
        self.cloudflared_bin = cloudflared_bin
        self.on_url = on_url
        self.initial_backoff_s = max(0.05, float(initial_backoff_s))
        self.max_backoff_s = max(self.initial_backoff_s, float(max_backoff_s))
        self._popen_factory = popen_factory

        self._stop_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._proc: Any = None
        self._thread: threading.Thread | None = None
        self.current_stream_url: str | None = None
        self.restart_count: int = 0

    def build_command(self) -> list[str]:
        binary = detect_cloudflared_bin(self.cloudflared_bin)
        return [
            binary,
            "tunnel",
            "--no-autoupdate",
            "--url",
            self.target_url,
        ]

    def _terminate_proc(self, proc: Any) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except Exception:
            pass

    def _run_loop(self) -> None:
        backoff = self.initial_backoff_s
        while not self._stop_event.is_set():
            try:
                cmd = self.build_command()
                proc = self._popen_factory(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
            except Exception as exc:
                logger.error(
                    "Failed to start cloudflared: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                if self._stop_event.wait(timeout=backoff):
                    break
                backoff = min(self.max_backoff_s, backoff * 2.0)
                continue

            with self._proc_lock:
                self._proc = proc
            started_mono = time.monotonic()
            published_this_run = False

            try:
                stderr_stream = proc.stderr
                if stderr_stream is not None:
                    for line in stderr_stream:
                        if self._stop_event.is_set():
                            break
                        if not published_this_run:
                            base_url = extract_trycloudflare_url(line)
                            if base_url is not None:
                                stream_url = write_stream_url_file(
                                    self.url_file, base_url
                                )
                                published_this_run = True
                                self.current_stream_url = stream_url
                                logger.info(
                                    "Cloudflare Tunnel live view URL: %s "
                                    "(written to %s)",
                                    stream_url,
                                    self.url_file,
                                )
                                if self.on_url is not None:
                                    self.on_url(stream_url)
                rc = proc.wait()
            finally:
                with self._proc_lock:
                    if self._proc is proc:
                        self._proc = None

            if self._stop_event.is_set():
                break

            self.current_stream_url = None
            if self.on_url is not None:
                self.on_url(None)
            ran_for_s = time.monotonic() - started_mono
            if published_this_run and ran_for_s >= 30.0:
                backoff = self.initial_backoff_s
            self.restart_count += 1
            logger.warning(
                "cloudflared exited unexpectedly (rc=%s, uptime=%.1fs); "
                "restarting in %.1fs (restart #%d)",
                rc,
                ran_for_s,
                backoff,
                self.restart_count,
            )
            if self._stop_event.wait(timeout=backoff):
                break
            backoff = min(self.max_backoff_s, backoff * 2.0)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="bg-cloudflared-supervisor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._proc_lock:
            proc = self._proc
        self._terminate_proc(proc)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self.current_stream_url = None
        if self.on_url is not None:
            self.on_url(None)
        try:
            clear_stream_url_file(self.url_file)
            logger.info("Cleared live view URL file: %s", self.url_file)
        except Exception as exc:
            logger.warning(
                "Failed to clear live view URL file %s: %s", self.url_file, exc
            )


class SupabaseRealtimeVideoPublisher:
    """Presence-gated Supabase Realtime Phoenix WebSocket video frame publisher."""

    def __init__(
        self,
        *,
        hub: FrameRelayHub,
        supabase_url: str,
        supabase_key: str,
        channel: str = DEFAULT_SUPABASE_CHANNEL,
        broadcast_fps: float = DEFAULT_BROADCAST_FPS,
        broadcast_width: int = DEFAULT_BROADCAST_WIDTH,
        broadcast_height: int = DEFAULT_BROADCAST_HEIGHT,
        broadcast_quality: int = DEFAULT_BROADCAST_QUALITY,
        viewer_ttl_seconds: float = DEFAULT_VIEWER_TTL_SECONDS,
        heartbeat_interval_s: float = DEFAULT_PHOENIX_HEARTBEAT_SECONDS,
        max_b64_bytes: int = MAX_BROADCAST_B64_BYTES,
        initial_backoff_s: float = 2.0,
        max_backoff_s: float = 30.0,
    ):
        self.hub = hub
        self.supabase_url = str(supabase_url or "").strip()
        self.supabase_key = str(supabase_key or "").strip()
        self._ws_url, self._redacted_ws_url = build_supabase_realtime_ws_url(
            self.supabase_url, self.supabase_key
        )
        self.channel = str(channel or DEFAULT_SUPABASE_CHANNEL).strip()
        if not self.channel:
            raise ValueError("Supabase channel name cannot be empty")
        self.topic = f"realtime:{self.channel}"
        self.broadcast_fps = max(
            0.1, min(MAX_BROADCAST_FPS, float(broadcast_fps))
        )
        self.broadcast_width = max(64, int(broadcast_width))
        self.broadcast_height = max(64, int(broadcast_height))
        self.broadcast_quality = max(20, min(90, int(broadcast_quality)))
        self.viewer_ttl_seconds = max(0.05, float(viewer_ttl_seconds))
        self.heartbeat_interval_s = max(0.5, float(heartbeat_interval_s))
        self.max_b64_bytes = max(4096, int(max_b64_bytes))
        self.initial_backoff_s = max(0.05, float(initial_backoff_s))
        self.max_backoff_s = max(self.initial_backoff_s, float(max_backoff_s))

        self._lock = threading.Lock()
        self._ref_seq: int = 0
        self._presence_keys: set[str] = set()
        self._ping_viewers: dict[str, float] = {}
        self._connected: bool = False
        self._frames_sent: int = 0
        self._reconnect_count: int = 0

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._async_stop: asyncio.Event | None = None
        self._viewers_active_event: asyncio.Event | None = None

        self.hub.set_supabase_status_provider(self.status_snapshot)

    def _redact_secret(self, text: str) -> str:
        result = str(text)
        if self.supabase_key:
            result = result.replace(self.supabase_key, "***")
            quoted = quote(self.supabase_key, safe="")
            if quoted:
                result = result.replace(quoted, "***")
        return result

    def _next_ref(self) -> str:
        with self._lock:
            self._ref_seq += 1
            return str(self._ref_seq)

    def build_join_message(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "event": "phx_join",
            "payload": {
                "config": {
                    "broadcast": {"self": False, "ack": False},
                    "presence": {"key": SELF_PRESENCE_KEY},
                }
            },
            "ref": self._next_ref(),
        }

    def build_heartbeat_message(self) -> dict[str, Any]:
        return {
            "topic": "phoenix",
            "event": "heartbeat",
            "payload": {},
            "ref": self._next_ref(),
        }

    def build_frame_broadcast_message(
        self,
        jpeg_bytes: bytes,
        *,
        seq: int,
        viewers: int,
        ts: float | None = None,
    ) -> dict[str, Any]:
        b64_str, out_w, out_h = prepare_broadcast_jpeg(
            jpeg_bytes,
            max_width=self.broadcast_width,
            max_height=self.broadcast_height,
            quality=self.broadcast_quality,
            max_b64_bytes=self.max_b64_bytes,
        )
        return {
            "topic": self.topic,
            "event": "broadcast",
            "payload": {
                "type": "broadcast",
                "event": "frame",
                "payload": {
                    "mime": "image/jpeg",
                    "b64": b64_str,
                    "w": out_w,
                    "h": out_h,
                    "seq": int(seq),
                    "ts": time.time() if ts is None else float(ts),
                    "fps": self.broadcast_fps,
                    "viewers": int(viewers),
                },
            },
            "ref": None,
        }

    def _prune_and_count_locked(self, now: float) -> int:
        expired = [k for k, exp in self._ping_viewers.items() if exp <= now]
        for key in expired:
            self._ping_viewers.pop(key, None)
        active = (self._presence_keys | set(self._ping_viewers.keys())) - {
            SELF_PRESENCE_KEY
        }
        return len(active)

    def active_viewer_count(self, now: float | None = None) -> int:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            return self._prune_and_count_locked(ts)

    def _signal_viewers_active(self) -> None:
        loop = self._loop
        ev = self._viewers_active_event
        if loop is not None and ev is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass

    def sync_demand(self, now: float | None = None) -> int:
        """Prune expired viewer pings and sync VM polling demand on `self.hub`."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            connected = self._connected
            viewers = self._prune_and_count_locked(ts)
        effective = viewers if connected else 0
        self.hub.set_supabase_demand(effective, fps=self.broadcast_fps)
        return viewers

    def handle_message(
        self, msg: dict[str, Any], *, now: float | None = None
    ) -> int:
        """Process an incoming Phoenix message and return updated viewer count."""
        ts = time.monotonic() if now is None else float(now)
        event = str(msg.get("event") or "")
        payload = msg.get("payload")
        if not isinstance(payload, dict):
            return self.active_viewer_count(ts)

        with self._lock:
            if event == "presence_state":
                keys: set[str] = set()
                for key, meta in payload.items():
                    key_str = str(key).strip()
                    if not key_str or key_str == SELF_PRESENCE_KEY:
                        continue
                    if isinstance(meta, dict):
                        metas = meta.get("metas")
                        if metas is not None and len(metas) == 0:
                            continue
                    keys.add(key_str)
                self._presence_keys = keys
            elif event == "presence_diff":
                leaves = payload.get("leaves")
                if isinstance(leaves, dict):
                    for key in leaves:
                        self._presence_keys.discard(str(key).strip())
                joins = payload.get("joins")
                if isinstance(joins, dict):
                    for key in joins:
                        key_str = str(key).strip()
                        if key_str and key_str != SELF_PRESENCE_KEY:
                            self._presence_keys.add(key_str)
            elif event == "broadcast":
                bc_event = str(payload.get("event") or "")
                if bc_event == "viewer_ping":
                    inner = payload.get("payload")
                    viewer_id = ""
                    if isinstance(inner, dict):
                        for field in ("viewer_id", "id", "client_id", "key"):
                            raw_id = inner.get(field)
                            if raw_id is not None and str(raw_id).strip():
                                viewer_id = str(raw_id).strip()
                                break
                    if not viewer_id:
                        viewer_id = "anon-viewer"
                    if viewer_id != SELF_PRESENCE_KEY:
                        self._ping_viewers[viewer_id] = ts + self.viewer_ttl_seconds

            connected = self._connected
            viewers = self._prune_and_count_locked(ts)

        if connected:
            self.hub.set_supabase_demand(viewers, fps=self.broadcast_fps)
        else:
            self.hub.set_supabase_demand(0, fps=0.0)
        if viewers > 0:
            self._signal_viewers_active()
        return viewers

    def status_snapshot(self, now: float | None = None) -> dict[str, Any]:
        """Safe `/health` summary (never exposes keys, URLs, or secrets)."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            viewers = self._prune_and_count_locked(ts)
            return {
                "supabase_enabled": True,
                "supabase_connected": self._connected,
                "supabase_viewers": viewers,
                "supabase_frames_sent": self._frames_sent,
            }

    async def _recv_loop(
        self, ws: Any, joined_event: asyncio.Event, join_ref: str
    ) -> None:
        async for raw in ws:
            if self._stop_event.is_set():
                return
            if isinstance(raw, bytes):
                try:
                    raw = raw.decode("utf-8")
                except UnicodeDecodeError:
                    continue
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue

            event = str(msg.get("event") or "")
            topic = str(msg.get("topic") or "")
            payload = msg.get("payload")

            if event == "phx_reply" and topic == self.topic:
                status = (
                    str(payload.get("status") or "")
                    if isinstance(payload, dict)
                    else ""
                )
                if status == "ok":
                    with self._lock:
                        self._connected = True
                    joined_event.set()
                    viewers = self.sync_demand()
                    if viewers > 0:
                        self._signal_viewers_active()
                    logger.info(
                        "Supabase Realtime joined %s (ref=%s)",
                        self.topic,
                        join_ref,
                    )
                else:
                    raise RuntimeError(
                        f"Supabase Realtime phx_join rejected: status={status!r}"
                    )
            elif event in ("presence_state", "presence_diff", "broadcast"):
                self.handle_message(msg)
            elif event in ("phx_error", "phx_close"):
                raise RuntimeError(f"Supabase Realtime channel closed: {event}")

    async def _heartbeat_loop(self, ws: Any) -> None:
        assert self._async_stop is not None
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._async_stop.wait(), timeout=self.heartbeat_interval_s
                )
                return
            except asyncio.TimeoutError:
                pass
            await ws.send(json.dumps(self.build_heartbeat_message()))

    async def _broadcast_loop(self, ws: Any, joined_event: asyncio.Event) -> None:
        assert self._async_stop is not None
        assert self._viewers_active_event is not None

        while not joined_event.is_set() and not self._stop_event.is_set():
            try:
                await asyncio.wait_for(joined_event.wait(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
        if self._stop_event.is_set():
            return

        interval = 1.0 / max(self.broadcast_fps, 0.1)
        last_sent_seq = 0

        while not self._stop_event.is_set():
            viewers = self.sync_demand()
            if viewers <= 0:
                self._viewers_active_event.clear()
                wait_task = asyncio.create_task(self._viewers_active_event.wait())
                stop_task = asyncio.create_task(self._async_stop.wait())
                try:
                    await asyncio.wait(
                        {wait_task, stop_task},
                        timeout=0.5,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for t in (wait_task, stop_task):
                        if not t.done():
                            t.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await t
                continue

            t0 = time.monotonic()
            nxt = await asyncio.to_thread(
                self.hub.wait_for_next_frame,
                last_sent_seq,
                timeout_s=min(interval, 0.5),
            )
            if self._stop_event.is_set():
                return
            viewers = self.sync_demand()
            if viewers <= 0:
                continue
            if nxt is not None:
                jpeg_bytes, seq = nxt
                msg = await asyncio.to_thread(
                    self.build_frame_broadcast_message,
                    jpeg_bytes,
                    seq=seq,
                    viewers=viewers,
                )
                await ws.send(json.dumps(msg, separators=(",", ":")))
                with self._lock:
                    self._frames_sent += 1
                last_sent_seq = seq

            rem = interval - (time.monotonic() - t0)
            if rem > 0.0:
                try:
                    await asyncio.wait_for(self._async_stop.wait(), timeout=rem)
                    return
                except asyncio.TimeoutError:
                    pass

    async def _connect_once(self) -> float:
        import websockets

        started_mono = time.monotonic()
        joined_event = asyncio.Event()
        logger.info(
            "Connecting to Supabase Realtime %s (channel=%s)",
            self._redacted_ws_url,
            self.channel,
        )
        async with websockets.connect(
            self._ws_url,
            ping_interval=20,
            ping_timeout=20,
            max_size=2**20,
        ) as ws:
            join_msg = self.build_join_message()
            await ws.send(json.dumps(join_msg))
            tasks = [
                asyncio.create_task(
                    self._recv_loop(ws, joined_event, str(join_msg["ref"]))
                ),
                asyncio.create_task(self._heartbeat_loop(ws)),
                asyncio.create_task(self._broadcast_loop(ws, joined_event)),
            ]
            try:
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                for task in pending:
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
                for task in done:
                    exc = task.exception()
                    if exc is not None:
                        raise exc
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task
        return time.monotonic() - started_mono

    async def _run_async(self) -> None:
        self._async_stop = asyncio.Event()
        self._viewers_active_event = asyncio.Event()
        backoff = self.initial_backoff_s

        while not self._stop_event.is_set():
            ran_for_s = 0.0
            try:
                ran_for_s = await self._connect_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                safe_err = self._redact_secret(f"{type(exc).__name__}: {exc}")
                logger.warning(
                    "Supabase Realtime publisher disconnected: %s", safe_err
                )
            finally:
                with self._lock:
                    self._connected = False
                    self._presence_keys.clear()
                self.hub.set_supabase_demand(0, fps=0.0)

            if self._stop_event.is_set():
                break

            if ran_for_s >= 30.0:
                backoff = self.initial_backoff_s
            with self._lock:
                self._reconnect_count += 1
                rc = self._reconnect_count
            logger.info(
                "Reconnecting Supabase Realtime in %.1fs (attempt #%d)", backoff, rc
            )
            try:
                await asyncio.wait_for(self._async_stop.wait(), timeout=backoff)
                break
            except asyncio.TimeoutError:
                pass
            backoff = min(self.max_backoff_s, backoff * 2.0)

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._run_async())
        finally:
            try:
                loop.close()
            except Exception:
                pass
            self._loop = None
            self._async_stop = None
            self._viewers_active_event = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._thread_main,
            name="bg-supabase-realtime-pub",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        loop = self._loop
        async_stop = self._async_stop
        if loop is not None and async_stop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(async_stop.set)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        with self._lock:
            self._connected = False
            self._presence_keys.clear()
        self.hub.set_supabase_demand(0, fps=0.0)


def create_relay_server(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    hub: FrameRelayHub,
) -> LiveViewRelayServer:
    """Create a configured `LiveViewRelayServer` bound to `(host, port)`."""
    return LiveViewRelayServer((host, int(port)), hub)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--vm-url", default=DEFAULT_VM_URL)
    parser.add_argument("--vm-token", default=None)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--quality", type=int, default=DEFAULT_QUALITY)
    parser.add_argument("--active-fps", type=float, default=DEFAULT_ACTIVE_FPS)
    parser.add_argument("--idle-fps", type=float, default=DEFAULT_IDLE_FPS)
    parser.add_argument(
        "--stale-after-seconds",
        type=float,
        default=DEFAULT_STALE_AFTER_SECONDS,
    )
    parser.add_argument(
        "--frame-active-window-seconds",
        type=float,
        default=DEFAULT_FRAME_ACTIVE_WINDOW_SECONDS,
    )
    parser.add_argument("--max-viewers", type=int, default=DEFAULT_MAX_VIEWERS)
    parser.add_argument(
        "--cloudflared",
        action="store_true",
        default=False,
        help="Run integrated cloudflared quick-tunnel supervisor",
    )
    parser.add_argument(
        "--cloudflared-bin",
        default=None,
        help="Path to cloudflared binary (default: auto-detect PATH or Homebrew)",
    )
    parser.add_argument(
        "--url-file",
        type=Path,
        default=DEFAULT_URL_FILE,
        help="File path where `<trycloudflare_url>/stream.mjpg` is atomically written",
    )
    parser.add_argument(
        "--supabase-broadcast",
        action="store_true",
        default=False,
        help=(
            "Enable Presence-gated Supabase Realtime Broadcast publisher "
            "(reads SUPABASE_URL & SUPABASE_SERVICE_ROLE_KEY or CLI flags)"
        ),
    )
    parser.add_argument(
        "--supabase-url",
        default=None,
        help="Supabase project URL (default: SUPABASE_URL env var)",
    )
    parser.add_argument(
        "--supabase-key",
        default=None,
        help="Supabase API key (default: SUPABASE_SERVICE_ROLE_KEY env var)",
    )
    parser.add_argument(
        "--supabase-channel",
        default=DEFAULT_SUPABASE_CHANNEL,
        help="Supabase Realtime Broadcast/Presence channel name",
    )
    parser.add_argument(
        "--broadcast-fps",
        type=float,
        default=DEFAULT_BROADCAST_FPS,
        help="On-demand Supabase Broadcast FPS when viewers > 0 (max safe 4.0)",
    )
    parser.add_argument(
        "--broadcast-width",
        type=int,
        default=DEFAULT_BROADCAST_WIDTH,
        help="Max JPEG width for Supabase Realtime broadcast frames",
    )
    parser.add_argument(
        "--broadcast-height",
        type=int,
        default=DEFAULT_BROADCAST_HEIGHT,
        help="Max JPEG height for Supabase Realtime broadcast frames",
    )
    parser.add_argument(
        "--broadcast-quality",
        type=int,
        default=DEFAULT_BROADCAST_QUALITY,
        help="JPEG quality for Supabase Realtime broadcast frames",
    )
    parser.add_argument(
        "--viewer-ttl-seconds",
        type=float,
        default=DEFAULT_VIEWER_TTL_SECONDS,
        help="Seconds a `viewer_ping` keeps Supabase broadcast active",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning(
            "Binding live view relay to non-loopback host %r; "
            "127.0.0.1 is strongly recommended when using Cloudflare Tunnel",
            args.host,
        )

    hub = FrameRelayHub(
        vm_url=args.vm_url,
        vm_token=args.vm_token,
        width=args.width,
        height=args.height,
        quality=args.quality,
        active_fps=args.active_fps,
        idle_fps=args.idle_fps,
        stale_after_seconds=args.stale_after_seconds,
        frame_active_window_seconds=args.frame_active_window_seconds,
        max_viewers=args.max_viewers,
    )
    server = create_relay_server(host=args.host, port=args.port, hub=hub)
    bound_host, bound_port = server.server_address[:2]

    supervisor: CloudflaredSupervisor | None = None
    if args.cloudflared:
        connect_host = (
            "127.0.0.1" if str(bound_host) in ("0.0.0.0", "") else str(bound_host)
        )
        supervisor = CloudflaredSupervisor(
            target_url=f"http://{connect_host}:{bound_port}",
            url_file=args.url_file,
            cloudflared_bin=args.cloudflared_bin,
            on_url=hub.set_tunnel_url,
        )

    sb_publisher: SupabaseRealtimeVideoPublisher | None = None
    if args.supabase_broadcast:
        sb_url = (args.supabase_url or os.environ.get("SUPABASE_URL", "")).strip()
        sb_key = (
            args.supabase_key or os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
        ).strip()
        if not sb_url or not sb_key:
            server.server_close()
            parser.error(
                "--supabase-broadcast requires SUPABASE_URL/--supabase-url "
                "and SUPABASE_SERVICE_ROLE_KEY/--supabase-key"
            )
        sb_publisher = SupabaseRealtimeVideoPublisher(
            hub=hub,
            supabase_url=sb_url,
            supabase_key=sb_key,
            channel=args.supabase_channel,
            broadcast_fps=args.broadcast_fps,
            broadcast_width=args.broadcast_width,
            broadcast_height=args.broadcast_height,
            broadcast_quality=args.broadcast_quality,
            viewer_ttl_seconds=args.viewer_ttl_seconds,
        )

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; shutting down live view relay", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    hub.start()
    server_thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.25},
        name="bg-live-view-http",
        daemon=True,
    )
    server_thread.start()
    logger.info(
        "Read-only Live View Relay listening on http://%s:%d "
        "(vm=%s, active_fps=%.2f, idle_fps=%.2f, max_viewers=%d, supabase=%s)",
        bound_host,
        bound_port,
        args.vm_url,
        args.active_fps,
        args.idle_fps,
        args.max_viewers,
        bool(sb_publisher),
    )
    if supervisor is not None:
        supervisor.start()
    if sb_publisher is not None:
        sb_publisher.start()

    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=0.5)
    finally:
        if sb_publisher is not None:
            sb_publisher.stop()
        if supervisor is not None:
            supervisor.stop()
        hub.stop()
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
