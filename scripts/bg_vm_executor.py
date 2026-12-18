#!/usr/bin/env python3
"""Lightweight zero-heavy-dependency VM-side HTTP executor for macOS UTM VM.

Run inside `macOS.utm` so host macOS mouse & keyboard stay 100% untouched:
    BG_VM_EXECUTOR_TOKEN=<secret> python3 scripts/bg_vm_executor.py --port 8765

Uses macOS Quartz CGEvent when available (and not in `--mock` mode); falls back
cleanly to a mock backend when `--mock` is passed for unit tests.
"""

from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import random
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# Minimal valid 1x1 transparent PNG for --mock screenshot responses
MOCK_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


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


class PointerBackend:
    """Executes click, drag, and screenshot either via Quartz or in-memory mock."""

    def __init__(self, *, mock: bool = False):
        self.mock = mock
        self._quartz: Any = None
        self.recorded_events: list[dict[str, Any]] = []
        self._last_xy = (640.0, 360.0)
        if not mock:
            try:
                import Quartz  # type: ignore

                self._quartz = Quartz
            except ImportError:
                self.mock = True

    @property
    def backend_name(self) -> str:
        return "mock" if self.mock or self._quartz is None else "quartz"

    def _post(self, event_type: Any, x: float, y: float) -> None:
        ev = self._quartz.CGEventCreateMouseEvent(
            None, event_type, (float(x), float(y)), self._quartz.kCGMouseButtonLeft
        )
        self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, ev)

    def click(self, x: float, y: float) -> dict[str, Any]:
        event = {"action": "click", "x": float(x), "y": float(y), "ts": time.time()}
        self.recorded_events.append(event)
        if self.backend_name == "quartz":
            for px, py in _bezier_points(
                self._last_xy[0], self._last_xy[1], x, y, steps=10
            ):
                self._post(self._quartz.kCGEventMouseMoved, px, py)
                time.sleep(0.006)
            self._post(self._quartz.kCGEventLeftMouseDown, x, y)
            time.sleep(random.uniform(0.03, 0.06))
            self._post(self._quartz.kCGEventLeftMouseUp, x, y)
            time.sleep(random.uniform(0.08, 0.18))
        self._last_xy = (float(x), float(y))
        return {"ok": True, "backend": self.backend_name, "x": float(x), "y": float(y)}

    def drag(
        self, x1: float, y1: float, x2: float, y2: float, duration_ms: int = 240
    ) -> dict[str, Any]:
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
        if self.backend_name == "quartz":
            for px, py in _bezier_points(
                self._last_xy[0], self._last_xy[1], x1, y1, steps=8
            ):
                self._post(self._quartz.kCGEventMouseMoved, px, py)
                time.sleep(0.005)
            self._post(self._quartz.kCGEventLeftMouseDown, x1, y1)
            time.sleep(0.03)
            steps = 16
            step_sleep = max(0.004, (duration_ms / 1000.0) / steps)
            for px, py in _bezier_points(x1, y1, x2, y2, steps=steps):
                self._post(self._quartz.kCGEventLeftMouseDragged, px, py)
                time.sleep(step_sleep)
            self._post(self._quartz.kCGEventLeftMouseUp, x2, y2)
            time.sleep(random.uniform(0.08, 0.18))
        self._last_xy = (float(x2), float(y2))
        return {
            "ok": True,
            "backend": self.backend_name,
            "from": [float(x1), float(y1)],
            "to": [float(x2), float(y2)],
        }

    def screenshot(self) -> bytes:
        if self.backend_name == "mock":
            return MOCK_PNG_BYTES
        proc = subprocess.run(
            ["screencapture", "-x", "-t", "png", "-"],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(
                f"screencapture failed: {proc.stderr.decode(errors='replace')}"
            )
        return proc.stdout


class VMExecutorHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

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

    def _read_json(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length", "0"))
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
        if self.path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "backend": self.server.backend.backend_name,
                    "events_count": len(self.server.backend.recorded_events),
                },
            )
            return
        if self.path == "/screenshot":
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
        body = self._read_json()
        if body is None:
            return
        if self.path == "/click":
            if "x" not in body or "y" not in body:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "x and y required"})
                return
            result = self.server.backend.click(float(body["x"]), float(body["y"]))
            self._send_json(HTTPStatus.OK, result)
            return
        if self.path == "/drag":
            required = ("x1", "y1", "x2", "y2")
            if not all(k in body for k in required):
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "x1, y1, x2, y2 required"}
                )
                return
            result = self.server.backend.drag(
                float(body["x1"]),
                float(body["y1"]),
                float(body["x2"]),
                float(body["y2"]),
                duration_ms=int(body.get("duration_ms", 240)),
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
) -> VMExecutorHTTPServer:
    """Create a configured VMExecutorHTTPServer (use port=0 for ephemeral port)."""
    backend = PointerBackend(mock=mock)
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
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
