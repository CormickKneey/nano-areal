from __future__ import annotations

import asyncio
import base64
import contextlib
import http.client
import io
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import pytest
from conftest import FakeAppKit, MockQuartz, hs_window, image_bytes
from PIL import Image

from scripts.bg_vm_executor import (
    MOCK_PNG_BYTES,
    VM_HEARTHSTONE_APP_PATHS,
    NativePointerBridgeClient,
    PointerBackend,
    VMExecutorHTTPServer,
    activate_hearthstone_sync,
    create_server,
    is_hearthstone_running,
)
from skydive.executor import VMHttpExecutor

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bg_vm_executor.py"
TOKEN = "secret-bg-vm-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
WINDOW_JPEG_RGB = (220, 80, 30)
SCREEN_PNG_RGB = (20, 120, 220)
DEFAULT_BOUNDS = {"width": 1280.0, "height": 720.0, "offset_x": 0.0, "offset_y": 0.0}
LAUNCH_ARG = "--exec=launch WTCG"

FAKE_TOOL = """#!{python}
import json
import os
import sys
import time
from pathlib import Path

name = Path(sys.argv[0]).name
args = sys.argv[1:]
entry = {{"tool": name, "args": args, "ts": time.time()}}
if name == "screencapture":
    out = Path(args[-1])
    entry["output_existed"] = out.exists()
with open(os.environ["FAKE_TOOL_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(entry) + "\\n")
if name == "screencapture":
    if "-l" in args:
        if os.environ.get("FAKE_WINDOW_CAPTURE_FAILS"):
            sys.exit(1)
        out.write_bytes(Path(os.environ["FAKE_JPEG"]).read_bytes())
    else:
        out.write_bytes(Path(os.environ["FAKE_PNG"]).read_bytes())
sys.exit(int(os.environ.get("FAKE_RC_" + name.upper().replace(".", "_"), "0")))
"""


@pytest.fixture(autouse=True)
def isolated_host(monkeypatch):
    monkeypatch.delenv("BG_NATIVE_POINTER_SOCK", raising=False)
    monkeypatch.delenv("BG_VM_EXECUTOR_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "Quartz", None)
    monkeypatch.setitem(sys.modules, "AppKit", None)


class FakeTools:
    def __init__(self, root, monkeypatch):
        self.monkeypatch = monkeypatch
        self.bin = root / "bin"
        self.bin.mkdir()
        self.log = root / "tools.jsonl"
        self.log.touch()
        jpeg = root / "window.jpg"
        jpeg.write_bytes(image_bytes(WINDOW_JPEG_RGB, (64, 48), "JPEG"))
        png = root / "screen.png"
        png.write_bytes(image_bytes(SCREEN_PNG_RGB, (64, 48), "PNG"))
        self.png_bytes = png.read_bytes()
        for name in ("pgrep", "pkill", "open", "screencapture"):
            self.install(self.bin / name)
        monkeypatch.setenv("PATH", str(self.bin))
        monkeypatch.setenv("FAKE_TOOL_LOG", str(self.log))
        monkeypatch.setenv("FAKE_JPEG", str(jpeg))
        monkeypatch.setenv("FAKE_PNG", str(png))
        scratch = root / "scratch"
        scratch.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(scratch))
        self.scratch = scratch

    def install(self, path):
        path.write_text(FAKE_TOOL.format(python=sys.executable), encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def remove(self, name):
        (self.bin / name).unlink()

    def exit_code(self, name, code):
        key = "FAKE_RC_" + name.upper().replace(".", "_")
        self.monkeypatch.setenv(key, str(code))

    def calls(self, tool=None):
        lines = self.log.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines if line.strip()]
        return [e for e in entries if tool is None or e["tool"] == tool]

    def args(self, tool):
        return [c["args"] for c in self.calls(tool)]

    def wait_for(self, tool, count=1, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(self.calls(tool)) >= count:
                return self.calls(tool)
            time.sleep(0.02)
        raise AssertionError(f"{tool} was not called {count} time(s)")


@pytest.fixture
def tools(tmp_path, monkeypatch):
    return FakeTools(tmp_path, monkeypatch)


@pytest.fixture
def quartz(monkeypatch):
    fake = MockQuartz(windows=[hs_window(288.0, 147.0, 1428.0, 991.0, number=777)])
    monkeypatch.setitem(sys.modules, "Quartz", fake)
    return fake


class BridgeFake:
    def __init__(self, path):
        self.path = Path(path)
        self.requests = []
        self.connections = 0
        self.health_reply = {
            "ok": True,
            "accessibility_trusted": True,
            "screen_recording_ready": True,
        }
        self.post_reply = {"ok": True}
        self.raw_reply = None
        self.close_after_reply = False
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(str(self.path))
        self.sock.listen(8)
        self.sock.settimeout(0.05)
        self.thread = threading.Thread(target=self.accept_loop, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.shutdown()

    def shutdown(self):
        self.stop.set()
        self.thread.join(timeout=2.0)
        self.sock.close()

    def accept_loop(self):
        while not self.stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            self.connections += 1
            threading.Thread(target=self.serve, args=(conn,), daemon=True).start()

    def reply_for(self, request):
        if self.raw_reply is not None:
            return self.raw_reply
        if request.get("op") == "health":
            return json.dumps(self.health_reply).encode() + b"\n"
        return json.dumps(self.post_reply).encode() + b"\n"

    def serve(self, conn):
        with conn, conn.makefile("rb") as rfile:
            while not self.stop.is_set():
                line = rfile.readline()
                if not line:
                    return
                request = json.loads(line)
                with self.lock:
                    self.requests.append((time.time(), request))
                reply = self.reply_for(request)
                if not reply:
                    return
                conn.sendall(reply)
                if self.close_after_reply:
                    self.close_after_reply = False
                    return

    def ops(self):
        with self.lock:
            return [r for _, r in self.requests]

    def posts(self):
        return [r for r in self.ops() if r["op"] == "post"]

    def clear(self):
        with self.lock:
            self.requests.clear()


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with BridgeFake("bridge.sock") as fake:
        yield fake


def collapse(events):
    out = []
    for event in events:
        if not out or out[-1] != event:
            out.append(event)
    return out


def mean_rgb(jpeg_bytes):
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        return img.convert("RGB").resize((1, 1)).getpixel((0, 0))


def assert_rgb_close(actual, expected, tol=12):
    assert all(abs(a - e) <= tol for a, e in zip(actual, expected)), actual


@contextlib.contextmanager
def serving(server):
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        server.backend.close()
        thread.join(timeout=5.0)


@pytest.fixture
def mock_server():
    server = create_server("127.0.0.1", 0, token=TOKEN, mock=True)
    with serving(server) as url:
        with httpx.Client(base_url=url, trust_env=False, timeout=10.0) as client:
            yield server, client


def test_backend_falls_back_to_mock_without_quartz_or_bridge():
    fallback = PointerBackend(mock=False)
    assert fallback.mock is True
    assert fallback.backend_name == "mock"
    assert PointerBackend(mock=True).backend_name == "mock"


def test_backend_prefers_native_bridge_over_quartz(quartz, bridge, monkeypatch):
    assert PointerBackend(mock=False).backend_name == "quartz"
    explicit = PointerBackend(
        mock=False, native_bridge=NativePointerBridgeClient(bridge.path)
    )
    assert explicit.backend_name == "native-cocoa-bridge"
    monkeypatch.setenv("BG_NATIVE_POINTER_SOCK", str(bridge.path))
    from_env = PointerBackend(mock=False)
    assert from_env.backend_name == "native-cocoa-bridge"
    assert PointerBackend(mock=True).backend_name == "mock"
    explicit.close()
    from_env.close()


@pytest.mark.parametrize(
    ("mock", "under_pytest", "explicit", "expected"),
    [
        (True, False, None, False),
        (False, True, None, False),
        (False, False, None, True),
        (False, False, False, False),
        (True, True, True, True),
    ],
)
def test_auto_focus_defaults_on_only_for_live_backends_outside_pytest(
    quartz, monkeypatch, mock, under_pytest, explicit, expected
):
    if not under_pytest:
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    backend = PointerBackend(mock=mock, auto_focus_hearthstone=explicit)
    assert backend.auto_focus_hearthstone is expected


def test_bridge_client_from_env_requires_an_existing_socket(bridge, monkeypatch):
    assert NativePointerBridgeClient.from_env() is None
    monkeypatch.setenv("BG_NATIVE_POINTER_SOCK", "   ")
    assert NativePointerBridgeClient.from_env() is None
    monkeypatch.setenv("BG_NATIVE_POINTER_SOCK", "missing.sock")
    assert NativePointerBridgeClient.from_env() is None
    monkeypatch.setenv("BG_NATIVE_POINTER_SOCK", str(bridge.path))
    client = NativePointerBridgeClient.from_env(timeout_s=0.0)
    assert client is not None
    assert client.socket_path == str(bridge.path)
    assert client.timeout_s == 0.1


def test_bridge_client_speaks_newline_json_and_reconnects_after_close(bridge):
    client = NativePointerBridgeClient(bridge.path)
    bridge.close_after_reply = True
    assert client.health() == bridge.health_reply
    assert client.health() == bridge.health_reply
    assert client.post("down", 1.5, 2) == {"ok": True}
    client.close()
    assert bridge.connections == 2
    assert bridge.ops() == [
        {"op": "health"},
        {"op": "health"},
        {"op": "post", "event": "down", "x": 1.5, "y": 2.0},
    ]


@pytest.mark.parametrize("raw_reply", [b"[1, 2]\n", b"not json\n", b""])
def test_bridge_client_raises_after_one_retry_on_bad_replies(bridge, raw_reply):
    bridge.raw_reply = raw_reply
    client = NativePointerBridgeClient(bridge.path, timeout_s=0.5)
    with pytest.raises(RuntimeError, match="Native pointer bridge request failed"):
        client.health()
    client.close()
    assert bridge.ops() == [{"op": "health"}, {"op": "health"}]


def test_bridge_client_raises_when_socket_is_unreachable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = NativePointerBridgeClient("nobody.sock", timeout_s=0.2)
    with pytest.raises(RuntimeError, match="Native pointer bridge request failed"):
        client.post("move", 1.0, 1.0)


def test_bridge_backend_health_reports_bridge_permissions(bridge):
    bridge.health_reply = {"accessibility_trusted": False, "screen_recording_ready": 1}
    backend = PointerBackend(
        mock=False, native_bridge=NativePointerBridgeClient(bridge.path)
    )
    assert backend.health_info() == {
        "ok": True,
        "backend": "native-cocoa-bridge",
        "events_count": 0,
        "accessibility_trusted": False,
        "screen_recording_ready": True,
        "hearthstone_window": None,
        "active_action_id": None,
    }
    backend.close()


def test_bridge_backend_health_falls_back_to_local_probes_when_bridge_is_down(
    bridge,
):
    backend = PointerBackend(
        mock=False, native_bridge=NativePointerBridgeClient(bridge.path, timeout_s=0.2)
    )
    bridge.shutdown()
    health = backend.health_info()
    assert health["ok"] is True
    assert health["backend"] == "native-cocoa-bridge"
    assert health["accessibility_trusted"] in (True, False, None)
    assert isinstance(health["screen_recording_ready"], bool)


def test_bridge_click_moves_then_presses_and_releases_at_target(bridge):
    backend = PointerBackend(
        mock=False, native_bridge=NativePointerBridgeClient(bridge.path)
    )
    result = backend.click(412.5, 518.0, label="Play", step_delay_ms=0.0)
    posts = bridge.posts()
    assert collapse([p["event"] for p in posts]) == ["move", "down", "up"]
    assert [(p["x"], p["y"]) for p in posts[-2:]] == [(412.5, 518.0)] * 2
    assert result["ok"] is True
    assert result["interrupted"] is False
    assert result["backend"] == "native-cocoa-bridge"
    assert (result["x"], result["y"]) == (412.5, 518.0)
    assert result["action_id"].startswith("act-")
    assert result["normalized_overlay"]["kind"] == "click"
    assert result["normalized_overlay"]["label"] == "Play"
    assert backend.recorded_events[-1]["action"] == "click"
    assert backend.recorded_events[-1]["interrupted"] is False
    assert backend.active_action_id is None
    backend.close()


def test_bridge_drag_moves_presses_drags_and_releases_at_destination(bridge):
    backend = PointerBackend(
        mock=False, native_bridge=NativePointerBridgeClient(bridge.path)
    )
    result = backend.drag(300.0, 260.0, 640.0, 620.0, duration_ms=10, step_delay_ms=0)
    posts = bridge.posts()
    assert collapse([p["event"] for p in posts]) == ["move", "down", "drag", "up"]
    down = next(p for p in posts if p["event"] == "down")
    assert (down["x"], down["y"]) == (300.0, 260.0)
    assert (posts[-1]["x"], posts[-1]["y"]) == (640.0, 620.0)
    assert result["ok"] is True
    assert result["interrupted"] is False
    assert result["from"] == [300.0, 260.0]
    assert result["to"] == [640.0, 620.0]
    assert result["normalized_overlay"]["kind"] == "drag"
    backend.close()


def test_interrupt_mid_drag_releases_the_button_and_reports_interruption(bridge):
    backend = PointerBackend(
        mock=False, native_bridge=NativePointerBridgeClient(bridge.path)
    )
    assert backend.interrupt() == {
        "ok": True,
        "interrupted_action_id": None,
        "was_active": False,
    }
    box = {}
    worker = threading.Thread(
        target=lambda: box.update(
            result=backend.drag(
                310.0, 270.0, 700.0, 650.0, duration_ms=500, step_delay_ms=25.0
            )
        )
    )
    worker.start()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if any(p["event"] == "down" for p in bridge.posts()):
            break
        time.sleep(0.01)
    interrupted = backend.interrupt()
    worker.join(timeout=5.0)
    assert interrupted["ok"] is True
    assert interrupted["was_active"] is True
    assert interrupted["interrupted_action_id"] == box["result"]["action_id"]
    assert box["result"]["interrupted"] is True
    assert box["result"]["normalized_overlay"]["interrupted"] is True
    posts = bridge.posts()
    assert posts[-1]["event"] == "up"
    assert (posts[-1]["x"], posts[-1]["y"]) != (700.0, 650.0)
    assert backend.active_action_id is None
    backend.close()


def test_bridge_rejection_raises_and_ends_the_action(bridge):
    bridge.post_reply = {"ok": False, "error": "denied"}
    backend = PointerBackend(
        mock=False, native_bridge=NativePointerBridgeClient(bridge.path)
    )
    with pytest.raises(RuntimeError, match="rejected move: denied"):
        backend.click(10.0, 10.0, step_delay_ms=0.0)
    assert backend.active_action_id is None
    backend.close()


def test_quartz_click_posts_mouse_events_at_target(quartz):
    backend = PointerBackend(mock=False)
    result = backend.click(200.0, 300.0, step_delay_ms=0.0)
    assert result["backend"] == "quartz"
    assert result["interrupted"] is False
    assert quartz.events_of(quartz.kCGEventLeftMouseDown) == [(200.0, 300.0)]
    assert quartz.events_of(quartz.kCGEventLeftMouseUp) == [(200.0, 300.0)]
    assert quartz.events_of(quartz.kCGEventMouseMoved)


@pytest.mark.parametrize("on_screen", [True, False])
def test_quartz_health_reports_detected_hearthstone_window(monkeypatch, on_screen):
    window = hs_window(288.0, 147.0, 1428.0, 991.0, number=777)
    fake = (
        MockQuartz(windows=[window])
        if on_screen
        else MockQuartz(windows=[], all_windows=[window])
    )
    monkeypatch.setitem(sys.modules, "Quartz", fake)
    health = PointerBackend(mock=False).health_info()
    assert health["backend"] == "quartz"
    window_info = health["hearthstone_window"]
    assert window_info["window_id"] == 777
    assert window_info["on_screen"] is on_screen
    assert window_info["width"] > 0 and window_info["height"] > 0
    assert health["accessibility_trusted"] in (True, False, None)


def test_quartz_health_without_hearthstone_window_reports_none(monkeypatch):
    monkeypatch.setitem(sys.modules, "Quartz", MockQuartz(windows=[]))
    assert PointerBackend(mock=False).health_info()["hearthstone_window"] is None


def test_quartz_frame_captures_hearthstone_window_through_a_temp_file(quartz, tools):
    frame = PointerBackend(mock=False).capture_frame(width=160, height=90, quality=75)
    calls = tools.calls("screencapture")
    assert [c["args"][:6] for c in calls] == [["-x", "-o", "-l", "777", "-t", "jpg"]]
    assert calls[0]["output_existed"] is True
    assert calls[0]["args"][-1].endswith(".jpg")
    assert not Path(calls[0]["args"][-1]).exists()
    assert list(tools.scratch.iterdir()) == []
    jpeg = base64.b64decode(frame["image_b64"])
    with Image.open(io.BytesIO(jpeg)) as img:
        assert img.size == (160, 90)
    assert_rgb_close(mean_rgb(jpeg), WINDOW_JPEG_RGB)
    assert (frame["width"], frame["height"], frame["quality"]) == (160, 90, 75)


def test_quartz_frame_falls_back_to_full_screenshot_when_window_capture_fails(
    quartz, tools, monkeypatch
):
    monkeypatch.setenv("FAKE_WINDOW_CAPTURE_FAILS", "1")
    frame = PointerBackend(mock=False).capture_frame(width=160, height=90)
    args = tools.args("screencapture")
    assert len(args) == 2
    assert "-l" in args[0]
    assert args[1][:3] == ["-x", "-t", "png"]
    assert all(a[-1] != "-" for a in args)
    assert list(tools.scratch.iterdir()) == []
    assert_rgb_close(mean_rgb(base64.b64decode(frame["image_b64"])), SCREEN_PNG_RGB)


def test_quartz_screenshot_reads_png_from_a_temp_file(quartz, tools):
    assert PointerBackend(mock=False).screenshot() == tools.png_bytes
    calls = tools.calls("screencapture")
    assert len(calls) == 1
    assert calls[0]["args"][:3] == ["-x", "-t", "png"]
    assert calls[0]["args"][-1].endswith(".png")
    assert calls[0]["output_existed"] is True
    assert list(tools.scratch.iterdir()) == []


def test_quartz_capture_failures_raise_and_surface_as_server_errors(quartz, tools):
    tools.exit_code("screencapture", 1)
    backend = PointerBackend(mock=False)
    with pytest.raises(RuntimeError, match=r"screencapture failed \(rc=1\)"):
        backend.screenshot()
    assert list(tools.scratch.iterdir()) == []
    server = VMExecutorHTTPServer(("127.0.0.1", 0), token=TOKEN, backend=backend)
    with serving(server) as url:
        with httpx.Client(base_url=url, trust_env=False, timeout=10.0) as client:
            shot = client.get("/screenshot", headers=AUTH)
            frame = client.get("/frame", headers=AUTH)
    assert shot.status_code == 500
    assert shot.json()["error"].startswith("screencapture failed (rc=1)")
    assert frame.status_code == 500
    assert frame.json()["error"].startswith("screencapture failed (rc=1)")


def test_activate_hearthstone_is_a_noop_off_macos(tools, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "AppKit", FakeAppKit("Google Chrome"))
    assert activate_hearthstone_sync(app_paths=(), settle_s=0.0) is False
    assert tools.calls() == []


@pytest.mark.parametrize("frontmost", ["Hearthstone", "炉石传说"])
def test_activate_hearthstone_skips_open_when_already_frontmost(
    tools, monkeypatch, frontmost
):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", FakeAppKit(frontmost))
    assert activate_hearthstone_sync(app_paths=(), settle_s=0.0) is True
    assert tools.calls() == []


@pytest.mark.parametrize(
    ("existing", "expected"),
    [
        ((True, True), "vm"),
        ((False, True), "host"),
        ((False, False), "Hearthstone"),
    ],
)
def test_activate_hearthstone_opens_first_existing_app_then_app_name(
    tools, tmp_path, monkeypatch, existing, expected
):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", FakeAppKit("Battle.net"))
    apps = {"vm": tmp_path / "vm" / "Hearthstone.app"}
    apps["host"] = tmp_path / "host" / "Hearthstone.app"
    for app, exists in zip(apps.values(), existing):
        if exists:
            app.mkdir(parents=True)
    ok = activate_hearthstone_sync(
        app_paths=tuple(str(p) for p in apps.values()), settle_s=0.0
    )
    assert ok is True
    assert tools.args("open") == [["-a", str(apps.get(expected, expected))]]


def test_activate_hearthstone_reports_failure_after_trying_path_and_name(
    tools, tmp_path, monkeypatch
):
    monkeypatch.setattr(sys, "platform", "darwin")
    app = tmp_path / "Hearthstone.app"
    app.mkdir()
    tools.exit_code("open", 1)
    assert activate_hearthstone_sync(app_paths=(str(app),), settle_s=0.0) is False
    assert tools.args("open") == [["-a", str(app)], ["-a", "Hearthstone"]]
    tools.remove("open")
    assert activate_hearthstone_sync(app_paths=(str(app),), settle_s=0.0) is False


def expected_focus_target():
    existing = [p for p in VM_HEARTHSTONE_APP_PATHS if Path(p).exists()]
    return existing[0] if existing else "Hearthstone"


def test_server_side_focus_precedes_pointer_events_and_is_throttled(
    tools, bridge, monkeypatch
):
    monkeypatch.setattr(sys, "platform", "darwin")
    appkit = FakeAppKit("Battle.net")
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    throttle_s = 1.0
    backend = PointerBackend(
        mock=False,
        native_bridge=NativePointerBridgeClient(bridge.path),
        auto_focus_hearthstone=True,
        focus_throttle_s=throttle_s,
        focus_settle_s=0.0,
    )
    started = time.monotonic()
    assert backend.click(960.0, 450.0, step_delay_ms=0.0)["ok"] is True
    clicked = time.monotonic()
    opens = tools.calls("open")
    assert [c["args"] for c in opens] == [["-a", expected_focus_target()]]
    assert opens[0]["ts"] < bridge.requests[0][0]

    appkit.frontmost = "Google Chrome"
    assert time.monotonic() - started < throttle_s
    assert backend.drag(400.0, 300.0, 600.0, 500.0, step_delay_ms=0.0)["ok"] is True
    assert len(tools.calls("open")) == 1

    time.sleep(max(0.0, clicked + throttle_s + 0.05 - time.monotonic()))
    assert backend.drag(400.0, 300.0, 600.0, 500.0, step_delay_ms=0.0)["ok"] is True
    assert len(tools.calls("open")) == 2

    appkit.frontmost = "Hearthstone"
    time.sleep(throttle_s + 0.05)
    assert backend.click(960.0, 450.0, step_delay_ms=0.0)["ok"] is True
    assert len(tools.calls("open")) == 2

    appkit.frontmost = "Battle.net"
    tools.remove("open")
    assert backend.click(960.0, 450.0, step_delay_ms=0.0)["ok"] is True
    backend.close()


@pytest.mark.parametrize("live", [True, False])
def test_focus_is_skipped_for_mock_backend_or_when_disabled(
    tools, bridge, monkeypatch, live
):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", FakeAppKit("Battle.net"))
    backend = PointerBackend(
        mock=not live,
        native_bridge=NativePointerBridgeClient(bridge.path) if live else None,
        auto_focus_hearthstone=not live,
    )
    backend.click(10.0, 10.0, step_delay_ms=0.0)
    backend.drag(10.0, 10.0, 20.0, 20.0, step_delay_ms=0.0)
    assert tools.calls("open") == []
    backend.close()


@pytest.mark.parametrize(("pgrep_rc", "expected"), [(0, True), (1, False)])
def test_is_hearthstone_running_follows_pgrep_exit_status(tools, pgrep_rc, expected):
    tools.exit_code("pgrep", pgrep_rc)
    assert is_hearthstone_running() is expected
    assert tools.args("pgrep") == [["-x", "Hearthstone"]]


def test_is_hearthstone_running_is_false_without_pgrep(tools):
    tools.remove("pgrep")
    assert is_hearthstone_running() is False


def test_mock_launch_reports_success_without_spawning(tools):
    backend = PointerBackend(mock=True)
    assert backend.launch_hearthstone(force_restart=True) == {
        "ok": True,
        "launched": True,
        "restarted": True,
        "backend": "mock",
    }
    assert backend.recorded_events[-1]["action"] == "launch_hearthstone"
    assert backend.recorded_events[-1]["force_restart"] is True
    assert tools.calls() == []


@pytest.fixture
def live_backend(bridge):
    backend = PointerBackend(
        mock=False,
        native_bridge=NativePointerBridgeClient(bridge.path),
        restart_wait_s=0.0,
        focus_settle_s=0.0,
    )
    yield backend
    backend.close()


@pytest.fixture
def battle_net(tools, tmp_path):
    launcher_dir = tmp_path / "Battle.net.app"
    launcher_dir.mkdir()
    return tools.install(launcher_dir / "Battle.net")


def test_launch_starts_battle_net_when_hearthstone_is_not_running(
    live_backend, tools, battle_net
):
    tools.exit_code("pgrep", 1)
    result = live_backend.launch_hearthstone(bnet_paths=(str(battle_net),))
    assert result == {
        "ok": True,
        "launched": True,
        "restarted": False,
        "launcher": str(battle_net),
        "backend": "native-cocoa-bridge",
    }
    assert [c["args"] for c in tools.wait_for("Battle.net")] == [[LAUNCH_ARG]]
    assert tools.calls("pkill") == []


def test_launch_focuses_running_hearthstone_instead_of_relaunching(
    live_backend, tools, battle_net, monkeypatch
):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", FakeAppKit("Battle.net"))
    tools.exit_code("pgrep", 0)
    result = live_backend.launch_hearthstone(bnet_paths=(str(battle_net),))
    assert result == {
        "ok": True,
        "launched": False,
        "already_running": True,
        "restarted": False,
        "backend": "native-cocoa-bridge",
    }
    assert tools.args("open") == [["-a", expected_focus_target()]]
    assert tools.calls("Battle.net") == []


def test_force_restart_kills_hearthstone_before_relaunching(
    live_backend, tools, battle_net
):
    result = live_backend.launch_hearthstone(
        force_restart=True, bnet_paths=(str(battle_net),)
    )
    assert result["ok"] is True
    assert result["restarted"] is True
    assert result["launcher"] == str(battle_net)
    assert tools.args("pkill") == [["-x", "Hearthstone"]]
    assert tools.calls("pgrep") == []
    launched = tools.wait_for("Battle.net")
    assert launched[0]["ts"] > tools.calls("pkill")[0]["ts"]


def test_launch_without_battle_net_binary_opens_the_app_by_name(
    live_backend, tools, tmp_path
):
    tools.exit_code("pgrep", 1)
    result = live_backend.launch_hearthstone(bnet_paths=(str(tmp_path / "nope"),))
    assert result["ok"] is True
    assert result["launcher"] == "open"
    calls = tools.wait_for("open")
    assert [c["args"] for c in calls] == [["-a", "Battle.net", "--args", LAUNCH_ARG]]


def test_launch_spawn_failure_is_reported_not_raised(live_backend, tools, tmp_path):
    tools.exit_code("pgrep", 1)
    not_executable = tmp_path / "Battle.net"
    not_executable.write_text("", encoding="utf-8")
    result = live_backend.launch_hearthstone(bnet_paths=(str(not_executable),))
    assert result["ok"] is False
    assert result["launched"] is False
    assert result["restarted"] is False
    assert result["error"].startswith("PermissionError")
    assert result["backend"] == "native-cocoa-bridge"


def test_executor_client_round_trip_against_mock_server(mock_server):
    server, client = mock_server
    url = str(client.base_url).rstrip("/")

    async def run():
        good = VMHttpExecutor(base_url=url, token=TOKEN)
        bad = VMHttpExecutor(base_url=url, token="wrong-token")
        try:
            health = await good.health()
            rejected = await bad.click(100, 200)
            clicked = await good.click(465, 165)
            dragged = await good.drag(500, 265, 640, 620, duration_ms=150)
            png = await good.screenshot()
            frame = await good.capture_frame(width=96, height=64)
            interrupted = await good.interrupt()
            launched = await good.launch_hearthstone(force_restart=True)
        finally:
            await good.aclose()
            await bad.aclose()
        return health, rejected, clicked, dragged, png, frame, interrupted, launched

    health, rejected, clicked, dragged, png, frame, interrupted, launched = asyncio.run(
        run()
    )
    assert health["ok"] is True and health["backend"] == "mock"
    assert rejected.ok is False and "401" in (rejected.error or "")
    assert clicked.ok is True and dragged.ok is True
    assert png == MOCK_PNG_BYTES
    assert (frame.width, frame.height) == (96, 64)
    assert frame.window_bounds == DEFAULT_BOUNDS
    assert interrupted["ok"] is True and interrupted["was_active"] is False
    assert launched is True
    assert [e["action"] for e in server.backend.recorded_events] == [
        "click",
        "drag",
        "launch_hearthstone",
    ]


def test_health_is_public_and_describes_the_mock_backend(mock_server):
    _, client = mock_server
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "backend": "mock",
        "events_count": 0,
        "accessibility_trusted": True,
        "screen_recording_ready": True,
        "hearthstone_window": {**DEFAULT_BOUNDS, "on_screen": True},
        "active_action_id": None,
    }


PROTECTED = [
    ("GET", "/frame", None),
    ("GET", "/screenshot", None),
    ("POST", "/click", {"x": 1, "y": 2}),
    ("POST", "/drag", {"x1": 1, "y1": 2, "x2": 3, "y2": 4}),
    ("POST", "/interrupt", {}),
    ("POST", "/launch-hearthstone", {}),
    ("POST", "/nope", {}),
]


@pytest.mark.parametrize(("method", "path", "body"), PROTECTED)
@pytest.mark.parametrize(
    ("headers", "error"),
    [
        ({}, "Missing Bearer token"),
        ({"Authorization": f"Token {TOKEN}"}, "Missing Bearer token"),
        ({"Authorization": "Bearer wrong"}, "Invalid Bearer token"),
    ],
)
def test_protected_endpoints_require_the_bearer_token(
    mock_server, method, path, body, headers, error
):
    server, client = mock_server
    response = client.request(method, path, json=body, headers=headers)
    assert response.status_code == 401
    assert response.json() == {"error": error}
    assert server.backend.recorded_events == []


def test_server_rebinds_a_just_released_port():
    first = create_server("127.0.0.1", 0, mock=True)
    port = first.server_address[1]
    first.server_close()
    second = create_server("127.0.0.1", port, mock=True)
    try:
        assert second.server_address[1] == port
    finally:
        second.server_close()


def test_empty_token_disables_auth():
    server = create_server("127.0.0.1", 0, token="", mock=True)
    with serving(server) as url:
        with httpx.Client(base_url=url, trust_env=False, timeout=10.0) as client:
            assert client.post("/click", json={"x": 1, "y": 2}).status_code == 200
            assert client.get("/screenshot").content == MOCK_PNG_BYTES


@pytest.mark.parametrize(
    ("path", "content", "error"),
    [
        ("/click", b"", "Invalid Content-Length"),
        ("/drag", b"", "Invalid Content-Length"),
        ("/click", b"{not json", "Invalid JSON"),
        ("/launch-hearthstone", b"{not json", "Invalid JSON"),
        ("/click", b"[1, 2]", "JSON body must be an object"),
        ("/launch-hearthstone", b'"x"', "JSON body must be an object"),
        ("/click", b"\xff\xfe", "Invalid JSON"),
        ("/click", b'{"x": 1}', "x and y required"),
        ("/drag", b'{"x1": 1, "y1": 2, "x2": 3}', "x1, y1, x2, y2 required"),
    ],
)
def test_invalid_request_bodies_are_rejected(mock_server, path, content, error):
    server, client = mock_server
    response = client.post(path, content=content, headers=AUTH)
    assert response.status_code == 400
    assert response.json()["error"].startswith(error)
    assert server.backend.recorded_events == []


def test_oversized_body_is_rejected_before_reading(mock_server):
    _, client = mock_server
    conn = http.client.HTTPConnection(client.base_url.host, client.base_url.port)
    conn.putrequest("POST", "/click")
    conn.putheader("Authorization", AUTH["Authorization"])
    conn.putheader("Content-Length", "1000001")
    conn.endheaders()
    response = conn.getresponse()
    assert response.status == 400
    assert json.loads(response.read()) == {"error": "Invalid Content-Length"}
    conn.close()


@pytest.mark.parametrize(
    ("method", "path", "body"), [("GET", "/nope", None), ("POST", "/nope", {})]
)
def test_unknown_paths_are_not_found(mock_server, method, path, body):
    _, client = mock_server
    response = client.request(method, path, json=body, headers=AUTH)
    assert response.status_code == 404
    assert response.json() == {"error": "Not found"}


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ({}, (640, 360, 70)),
        ({"width": 10, "height": 5, "quality": 1}, (64, 64, 10)),
        ({"width": 64, "height": 64, "quality": 10}, (64, 64, 10)),
        ({"width": 1920, "height": 1080, "quality": 95}, (1920, 1080, 95)),
        ({"width": 5000, "height": 5000, "quality": 200}, (1920, 1080, 95)),
    ],
)
def test_frame_clamps_dimensions_and_returns_a_jpeg(mock_server, query, expected):
    _, client = mock_server
    response = client.get("/frame", params=query, headers=AUTH)
    assert response.status_code == 200
    frame = response.json()
    assert (frame["width"], frame["height"], frame["quality"]) == expected
    assert frame["ok"] is True
    assert frame["mime_type"] == "image/jpeg"
    assert frame["data_url"] == "data:image/jpeg;base64," + frame["image_b64"]
    assert frame["window_bounds"] == DEFAULT_BOUNDS
    with Image.open(io.BytesIO(base64.b64decode(frame["image_b64"]))) as img:
        assert img.format == "JPEG"
        assert img.size == expected[:2]


def test_successive_mock_frames_differ(mock_server):
    _, client = mock_server
    first = client.get("/frame", params={"width": 64, "height": 64}, headers=AUTH)
    second = client.get("/frame", params={"width": 64, "height": 64}, headers=AUTH)
    assert first.json()["image_b64"] != second.json()["image_b64"]


@pytest.mark.parametrize("field", ["width", "height", "quality"])
def test_frame_rejects_non_integer_query(mock_server, field):
    _, client = mock_server
    response = client.get("/frame", params={field: "abc"}, headers=AUTH)
    assert response.status_code == 400
    assert response.json() == {"error": "width, height, and quality must be integers"}


def test_screenshot_returns_png_bytes(mock_server):
    _, client = mock_server
    response = client.get("/screenshot", headers=AUTH)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content == MOCK_PNG_BYTES


@pytest.mark.parametrize(
    ("body", "overlay"),
    [
        ({"x": 640, "y": 360}, (0.5, 0.5)),
        ({"x": 0, "y": 720}, (0.0, 1.0)),
        ({"x": -100, "y": 5000}, (0.0, 1.0)),
        ({"x": 1280, "y": 0}, (1.0, 0.0)),
    ],
)
def test_click_reports_the_target_normalized_to_the_board(mock_server, body, overlay):
    server, client = mock_server
    response = client.post("/click", json={**body, "label": "Buy"}, headers=AUTH)
    assert response.status_code == 200
    result = response.json()
    assert result["ok"] is True
    assert result["backend"] == "mock"
    assert (result["x"], result["y"]) == (float(body["x"]), float(body["y"]))
    norm = result["normalized_overlay"]
    assert (norm["x1"], norm["y1"]) == overlay
    assert (norm["x2"], norm["y2"]) == overlay
    assert norm["kind"] == "click"
    assert norm["label"] == "Buy"
    assert norm["interrupted"] is False
    assert server.backend.recorded_events == [
        {
            "action": "click",
            "x": float(body["x"]),
            "y": float(body["y"]),
            "ts": server.backend.recorded_events[0]["ts"],
            "interrupted": False,
        }
    ]


def test_drag_reports_both_endpoints_normalized_to_the_board(mock_server):
    server, client = mock_server
    response = client.post(
        "/drag",
        json={"x1": 320, "y1": 180, "x2": 1280, "y2": 720, "duration_ms": 50},
        headers=AUTH,
    )
    result = response.json()
    assert result["from"] == [320.0, 180.0]
    assert result["to"] == [1280.0, 720.0]
    norm = result["normalized_overlay"]
    assert (norm["kind"], norm["x1"], norm["y1"], norm["x2"], norm["y2"]) == (
        "drag",
        0.25,
        0.25,
        1.0,
        1.0,
    )
    assert server.backend.recorded_events[-1]["duration_ms"] == 50
    assert client.get("/health").json()["events_count"] == 1


def test_interrupt_endpoint_cancels_the_running_action():
    server = create_server(
        "127.0.0.1", 0, token=TOKEN, mock=True, mock_step_delay_s=0.1
    )
    with serving(server) as url:
        with httpx.Client(base_url=url, trust_env=False, timeout=10.0) as client:
            box = {}

            def drag():
                with httpx.Client(base_url=url, trust_env=False) as own:
                    box["drag"] = own.post(
                        "/drag",
                        json={"x1": 0, "y1": 0, "x2": 100, "y2": 100},
                        headers=AUTH,
                    ).json()

            worker = threading.Thread(target=drag)
            worker.start()
            active = None
            deadline = time.monotonic() + 3.0
            while active is None and time.monotonic() < deadline:
                active = client.get("/health").json()["active_action_id"]
                time.sleep(0.01)
            interrupted = client.post("/interrupt", headers=AUTH).json()
            worker.join(timeout=5.0)
            after = client.get("/health").json()
    assert interrupted == {
        "ok": True,
        "interrupted_action_id": active,
        "was_active": True,
    }
    assert box["drag"]["action_id"] == active
    assert box["drag"]["interrupted"] is True
    overlay = box["drag"]["normalized_overlay"]
    assert overlay["kind"] == "drag"
    assert overlay["interrupted"] is True
    assert all(0.0 <= v <= 1.0 for v in overlay["box"])
    assert after["active_action_id"] is None


def test_launch_endpoint_maps_launch_result_to_status(tools, live_backend):
    tools.exit_code("pgrep", 0)
    server = VMExecutorHTTPServer(("127.0.0.1", 0), token=TOKEN, backend=live_backend)
    with serving(server) as url:

        async def run():
            executor = VMHttpExecutor(url, token=TOKEN)
            try:
                return [
                    await executor.launch_hearthstone(force_restart=False),
                    await executor.launch_hearthstone(force_restart=True),
                ]
            finally:
                await executor.aclose()

        tools.remove("pkill")
        outcomes = asyncio.run(run())
        with httpx.Client(base_url=url, trust_env=False, timeout=10.0) as client:
            failed = client.post(
                "/launch-hearthstone", json={"force_restart": True}, headers=AUTH
            )
            empty = client.post("/launch-hearthstone", headers=AUTH)
    assert outcomes == [True, False]
    assert failed.status_code == 500
    assert failed.json()["ok"] is False
    assert failed.json()["error"].startswith("FileNotFoundError")
    assert empty.status_code == 200
    assert empty.json()["already_running"] is True


@pytest.mark.parametrize(
    ("argv", "env", "token"),
    [
        (["--token", "cli-token"], {}, "cli-token"),
        ([], {"BG_VM_EXECUTOR_TOKEN": "env-token"}, "env-token"),
        ([], {}, ""),
    ],
)
def test_main_process_listens_serves_and_exits_on_sigterm(argv, env, token):
    child_env = {k: v for k, v in os.environ.items() if k != "BG_VM_EXECUTOR_TOKEN"}
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--mock", "--port", "0", *argv],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**child_env, **env},
        cwd=SCRIPT.parents[1],
    )
    try:
        banner = json.loads(proc.stdout.readline())
        assert banner["status"] == "listening"
        assert banner["host"] == "127.0.0.1"
        assert banner["backend"] == "mock"
        assert banner["auth_enabled"] is bool(token)
        url = f"http://127.0.0.1:{banner['port']}"
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with httpx.Client(base_url=url, trust_env=False, timeout=10.0) as client:
            assert client.get("/health").json()["backend"] == "mock"
            clicked = client.post("/click", json={"x": 1, "y": 2}, headers=headers)
            assert clicked.status_code == 200
            if token:
                assert client.post("/click", json={"x": 1, "y": 2}).status_code == 401
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stderr.close()
