from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from conftest import JsonHTTPServer, solid_jpeg
from PIL import Image

from scripts.bg_live_view_relay import (
    MAX_BROADCAST_B64_BYTES,
    CloudflaredSupervisor,
    FrameRelayHub,
    SupabaseRealtimeVideoPublisher,
    build_supabase_realtime_ws_url,
    clear_stream_url_file,
    create_relay_server,
    detect_cloudflared_bin,
    extract_jpeg_from_response,
    extract_trycloudflare_url,
    main,
    prepare_broadcast_jpeg,
    write_stream_url_file,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bg_live_view_relay.py"
JPEG = solid_jpeg((20, 40, 80), 64, 48)
SECRET_KEY = "sb_service_role_SUPER_SECRET_987654321"


@pytest.fixture(autouse=True)
def no_supabase_env(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)


def b64(data):
    return base64.b64encode(data).decode("ascii")


def response(content=b"", content_type=None, json_body=None):
    if json_body is not None:
        return httpx.Response(200, json=json_body)
    headers = {"content-type": content_type} if content_type else {}
    return httpx.Response(200, content=content, headers=headers)


@pytest.mark.parametrize(
    "resp",
    [
        response(JPEG, "image/jpeg"),
        response(JPEG, "application/octet-stream"),
        response(json_body={"image_b64": b64(JPEG)}),
        response(json_body={"data_url": "data:image/jpeg;base64," + b64(JPEG)}),
    ],
)
def test_extract_jpeg_accepts_raw_or_json_wrapped_jpeg(resp):
    assert extract_jpeg_from_response(resp) == JPEG


@pytest.mark.parametrize(
    "resp",
    [
        response(b""),
        response(b"\x89PNG not a jpeg", "image/jpeg"),
        response(b"not json", "text/plain"),
        response(json_body=["image_b64"]),
        response(json_body={"image_b64": ""}),
        response(json_body={"image_b64": b64(b"\x89PNG")}),
        response(json_body={"image_b64": "!!!not-base64"}),
        response(json_body={"data_url": 7}),
    ],
)
def test_extract_jpeg_rejects_missing_or_non_jpeg_payloads(resp):
    assert extract_jpeg_from_response(resp) is None


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "INF |  https://hearth-rl-live-42.trycloudflare.com  |\n",
            "https://hearth-rl-live-42.trycloudflare.com",
        ),
        (
            "a https://first.trycloudflare.com b https://second.trycloudflare.com",
            "https://first.trycloudflare.com",
        ),
        ("no tunnel url here", None),
        ("http://insecure.trycloudflare.com", None),
        ("https://example.com", None),
        ("", None),
    ],
)
def test_extract_trycloudflare_url_returns_first_https_tunnel(text, expected):
    assert extract_trycloudflare_url(text) == expected


def executable(path, body="#!/bin/sh\nexit 0\n"):
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_detect_cloudflared_prefers_explicit_binary(tmp_path):
    binary = executable(tmp_path / "my-cloudflared")
    assert detect_cloudflared_bin(str(binary)) == str(binary)


def test_detect_cloudflared_finds_binary_on_path(tmp_path, monkeypatch):
    binary = executable(tmp_path / "cloudflared")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert detect_cloudflared_bin() == str(binary)
    assert detect_cloudflared_bin("cloudflared") == str(binary)


def test_detect_cloudflared_rejects_missing_explicit_binary(tmp_path):
    with pytest.raises(FileNotFoundError, match="cloudflared binary not found"):
        detect_cloudflared_bin(str(tmp_path / "missing"))


@pytest.mark.parametrize(
    "base_url, expected",
    [
        (
            "https://hearth-rl-live-42.trycloudflare.com",
            "https://hearth-rl-live-42.trycloudflare.com/stream.mjpg",
        ),
        (
            " https://a.trycloudflare.com/ ",
            "https://a.trycloudflare.com/stream.mjpg",
        ),
        (
            "https://a.trycloudflare.com/stream.mjpg",
            "https://a.trycloudflare.com/stream.mjpg",
        ),
    ],
)
def test_stream_url_file_is_written_atomically_with_stream_path(
    tmp_path, base_url, expected
):
    url_file = tmp_path / "nested" / "live-stream-url.txt"
    assert write_stream_url_file(url_file, base_url) == expected
    assert url_file.read_text(encoding="utf-8") == f"{expected}\n"
    assert [p.name for p in url_file.parent.iterdir()] == ["live-stream-url.txt"]


def test_clear_stream_url_file_empties_the_file(tmp_path):
    url_file = tmp_path / "live-stream-url.txt"
    write_stream_url_file(url_file, "https://a.trycloudflare.com")
    clear_stream_url_file(url_file)
    assert url_file.read_text(encoding="utf-8") == ""
    clear_stream_url_file(tmp_path / "fresh" / "url.txt")
    assert (tmp_path / "fresh" / "url.txt").read_text(encoding="utf-8") == ""


@pytest.mark.parametrize(
    "supabase_url, key, full",
    [
        (
            "https://demo-proj.supabase.co",
            "sb_secret_xyz",
            "wss://demo-proj.supabase.co/realtime/v1/websocket"
            "?apikey=sb_secret_xyz&vsn=1.0.0",
        ),
        (
            "http://127.0.0.1:5432/ignored/path",
            "k",
            "ws://127.0.0.1:5432/realtime/v1/websocket?apikey=k&vsn=1.0.0",
        ),
        (
            " wss://demo.supabase.co ",
            "a/b+c",
            "wss://demo.supabase.co/realtime/v1/websocket?apikey=a%2Fb%2Bc&vsn=1.0.0",
        ),
    ],
)
def test_realtime_ws_url_maps_scheme_and_redacts_key(supabase_url, key, full):
    full_ws, redacted = build_supabase_realtime_ws_url(supabase_url, key)
    assert full_ws == full
    assert redacted == full.split("?")[0] + "?apikey=***&vsn=1.0.0"


@pytest.mark.parametrize(
    "supabase_url, key, message",
    [
        ("", "k", "Missing SUPABASE_URL"),
        ("https://demo.supabase.co", " ", "Missing SUPABASE_SERVICE_ROLE_KEY"),
        ("ftp://demo.supabase.co", "k", "Unsupported Supabase URL scheme"),
        ("https://", "k", "missing host"),
    ],
)
def test_realtime_ws_url_rejects_invalid_inputs(supabase_url, key, message):
    with pytest.raises(ValueError, match=message):
        build_supabase_realtime_ws_url(supabase_url, key)


def noisy_jpeg(width=1280, height=720):
    rng = np.random.default_rng(7)
    noisy = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(noisy, mode="RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def decoded_jpeg(b64_str):
    raw = base64.b64decode(b64_str)
    assert raw[:2] == b"\xff\xd8" and raw[-2:] == b"\xff\xd9"
    return raw


@pytest.mark.parametrize("limit", [MAX_BROADCAST_B64_BYTES, 16000])
def test_prepare_broadcast_jpeg_fits_size_and_byte_bounds(limit):
    out, w, h = prepare_broadcast_jpeg(
        noisy_jpeg(), max_width=800, max_height=450, quality=80, max_b64_bytes=limit
    )
    assert len(out) <= limit
    assert w <= 800 and h <= 450
    with Image.open(io.BytesIO(decoded_jpeg(out))) as img:
        assert img.size == (w, h)


def test_prepare_broadcast_jpeg_keeps_small_frames_at_native_size():
    out, w, h = prepare_broadcast_jpeg(JPEG)
    assert (w, h) == (64, 48)
    decoded_jpeg(out)


class FrameSource:
    def __init__(self):
        self.jpegs = [
            solid_jpeg((20, 40, 80), 64, 48),
            solid_jpeg((80, 40, 20), 64, 48),
            solid_jpeg((30, 90, 50), 64, 48),
        ]
        self.fail = False
        self.calls = 0
        self.queries = []
        self.lock = threading.Lock()

    def __call__(self, request):
        if request["path"] != "/frame":
            return 404, {"error": "not found"}
        with self.lock:
            self.queries.append(request["query"])
            idx = self.calls
            self.calls += 1
            fail = self.fail
        if fail:
            return 500, {"error": "vm busy"}
        return 200, {"image_b64": b64(self.jpegs[idx % len(self.jpegs)])}


class Relay:
    def __init__(self, hub):
        self.hub = hub
        self.server = create_relay_server(host="127.0.0.1", port=0, hub=hub)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )

    def __enter__(self):
        self.hub.start()
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.hub.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3.0)


def relay_hub(vm_url, **overrides):
    params = {
        "vm_url": vm_url,
        "active_fps": 12.0,
        "idle_fps": 0.5,
        "stale_after_seconds": 0.35,
        "frame_active_window_seconds": 0.25,
        "max_viewers": 2,
        "upstream_timeout_s": 1.0,
    }
    params.update(overrides)
    return FrameRelayHub(**params)


def assert_security_headers(resp):
    assert resp.headers["cache-control"] == "no-store, no-cache, must-revalidate"
    assert resp.headers["access-control-allow-origin"] == "*"
    assert resp.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize(
    "method, path",
    [
        ("POST", "/click"),
        ("POST", "/drag"),
        ("POST", "/launch-hearthstone"),
        ("POST", "/health"),
        ("PUT", "/frame.jpg"),
        ("DELETE", "/stream.mjpg"),
        ("PATCH", "/health"),
        ("HEAD", "/health"),
        ("TRACE", "/health"),
    ],
)
def test_relay_rejects_every_mutating_method(method, path):
    with JsonHTTPServer(FrameSource()) as vm, Relay(relay_hub(vm.url)) as relay:
        resp = httpx.request(
            method, f"{relay.url}{path}", json={"x": 1, "y": 2}, trust_env=False
        )
    assert resp.status_code == 405
    assert resp.headers["allow"] == "GET, OPTIONS"
    assert_security_headers(resp)
    if method != "HEAD":
        assert resp.json() == {"error": "Method not allowed", "read_only": True}


def test_relay_serves_only_read_only_paths():
    with JsonHTTPServer(FrameSource()) as vm, Relay(relay_hub(vm.url)) as relay:
        with httpx.Client(timeout=3.0, trust_env=False) as client:
            for bad_path in ("/click", "/drag", "/launch-hearthstone", "/", "/x"):
                resp = client.get(f"{relay.url}{bad_path}")
                assert resp.status_code == 404
                assert resp.headers["x-content-type-options"] == "nosniff"
            preflight = client.options(f"{relay.url}/stream.mjpg")
            assert preflight.status_code == 204
            assert_security_headers(preflight)
            assert preflight.headers["access-control-allow-methods"] == "GET, OPTIONS"
            assert client.options(f"{relay.url}/click").status_code == 404


def test_relay_frame_and_health_reflect_upstream_frames():
    source = FrameSource()
    with JsonHTTPServer(source) as vm, Relay(relay_hub(vm.url)) as relay:
        with httpx.Client(timeout=3.0, trust_env=False) as client:
            frame = client.get(f"{relay.url}/frame.jpg")
            assert frame.status_code == 200
            assert frame.headers["content-type"] == "image/jpeg"
            assert_security_headers(frame)
            assert frame.content in source.jpegs
            assert int(frame.headers["x-frame-seq"]) >= 1
            assert source.queries[-1] == "width=960&height=540&quality=72"

            health = client.get(f"{relay.url}/health").json()
            assert health["ok"] is True and health["read_only"] is True
            assert health["upstream_ok"] is True
            assert health["frame_stale"] is False
            assert isinstance(health["frame_age_ms"], int)
            assert health["frame_age_ms"] >= 0
            assert health["active_viewers"] == 0
            assert health["max_viewers"] == 2
            assert health["current_poll_fps"] == pytest.approx(12.0)
            assert health["supabase_enabled"] is False
            assert health["tunnel_url"] is None

            time.sleep(0.30)
            idle = client.get(f"{relay.url}/health").json()
            assert idle["current_poll_fps"] == pytest.approx(0.5)


def test_relay_without_any_frame_reports_unavailable():
    source = FrameSource()
    source.fail = True
    with JsonHTTPServer(source) as vm, Relay(relay_hub(vm.url)) as relay:
        resp = httpx.get(f"{relay.url}/frame.jpg", trust_env=False, timeout=5.0)
        health = httpx.get(f"{relay.url}/health", trust_env=False).json()
    assert resp.status_code == 503
    assert resp.json() == {
        "error": "No fresh frame available",
        "upstream_ok": False,
        "frame_age_ms": None,
    }
    assert health["frame_stale"] is True
    assert health["frame_seq"] == 0 and health["frame_bytes"] == 0


def read_mjpeg(url, frames, ready, release, errors):
    try:
        with httpx.Client(timeout=4.0, trust_env=False) as client:
            with client.stream("GET", url) as resp:
                assert resp.status_code == 200
                ctype = resp.headers["content-type"]
                assert ctype == "multipart/x-mixed-replace; boundary=frame"
                assert_security_headers(resp)
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf.extend(chunk)
                    while True:
                        marker = buf.find(b"--frame\r\n")
                        hdr_end = buf.find(b"\r\n\r\n", max(marker, 0))
                        if marker < 0 or hdr_end < 0:
                            break
                        header = buf[marker:hdr_end].decode("ascii")
                        length = int(
                            re.search(r"Content-Length: (\d+)", header).group(1)
                        )
                        start = hdr_end + 4
                        if len(buf) < start + length + 2:
                            break
                        frames.append(bytes(buf[start : start + length]))
                        del buf[: start + length + 2]
                    if len(frames) >= 2:
                        ready.set()
                        if release.wait(timeout=3.0):
                            return
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        ready.set()


def test_relay_mjpeg_fans_out_fresh_frames_up_to_viewer_cap():
    source = FrameSource()
    with JsonHTTPServer(source) as vm, Relay(relay_hub(vm.url)) as relay:
        with httpx.Client(timeout=3.0, trust_env=False) as client:
            frames = [[], []]
            ready = [threading.Event(), threading.Event()]
            release = threading.Event()
            errors = []
            readers = [
                threading.Thread(
                    target=read_mjpeg,
                    args=(f"{relay.url}/stream.mjpg", frames[i], ready[i], release),
                    kwargs={"errors": errors},
                    daemon=True,
                )
                for i in range(2)
            ]
            for reader in readers:
                reader.start()
            assert all(event.wait(timeout=3.0) for event in ready)
            assert errors == []

            capped = client.get(f"{relay.url}/stream.mjpg")
            assert capped.status_code == 503
            assert capped.json() == {
                "error": "Max concurrent viewers reached",
                "max_viewers": 2,
            }
            live = client.get(f"{relay.url}/health").json()
            assert live["active_viewers"] == 2
            assert live["current_poll_fps"] == pytest.approx(12.0)

            release.set()
            for reader in readers:
                reader.join(timeout=3.0)
            for viewer_frames in frames:
                assert len(viewer_frames) >= 2
                assert all(f in source.jpegs for f in viewer_frames)

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if client.get(f"{relay.url}/health").json()["active_viewers"] == 0:
                    break
                time.sleep(0.05)
            assert client.get(f"{relay.url}/health").json()["active_viewers"] == 0


def test_relay_serves_cached_frame_on_upstream_error_until_stale():
    source = FrameSource()
    with JsonHTTPServer(source) as vm, Relay(relay_hub(vm.url)) as relay:
        with httpx.Client(timeout=3.0, trust_env=False) as client:
            assert client.get(f"{relay.url}/frame.jpg").status_code == 200
            source.fail = True
            assert relay.hub.fetch_once() is None
            failing = client.get(f"{relay.url}/health").json()
            assert failing["ok"] is True
            assert failing["upstream_ok"] is False
            assert failing["consecutive_errors"] >= 1
            assert "HTTPStatusError" in failing["last_error"]
            cached = client.get(f"{relay.url}/frame.jpg")
            assert cached.status_code == 200
            assert cached.content in source.jpegs

            time.sleep(0.45)
            stale = client.get(f"{relay.url}/frame.jpg")
            assert stale.status_code == 503
            assert stale.json()["upstream_ok"] is False
            health = client.get(f"{relay.url}/health").json()
            assert health["frame_stale"] is True
            assert health["upstream_ok"] is False

            source.fail = False
            assert relay.hub.fetch_once() in source.jpegs
            recovered = client.get(f"{relay.url}/health").json()
            assert recovered["consecutive_errors"] == 0
            assert recovered["last_error"] is None


def test_hub_sends_bearer_token_and_clamps_settings():
    source = FrameSource()
    with JsonHTTPServer(source) as vm:
        hub = FrameRelayHub(
            vm_url=vm.url + "/",
            vm_token=" tok ",
            width=10,
            height=10,
            quality=500,
            active_fps=2.0,
            idle_fps=9.0,
            max_viewers=0,
        )
        try:
            assert hub.fetch_once() == source.jpegs[0]
        finally:
            hub.stop()
        request = vm.requests[-1]
    assert request["headers"]["authorization"] == "Bearer tok"
    assert request["query"] == "width=64&height=64&quality=95"
    assert hub.idle_fps == pytest.approx(2.0)
    assert hub.max_viewers == 1


FAKE_CLOUDFLARED = """#!{python}
import pathlib, signal, sys, time
counter = pathlib.Path({counter!r})
run_idx = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(run_idx))
pathlib.Path({argv_file!r}).write_text(" ".join(sys.argv[1:]))
if run_idx == 1:
    print("INF | https://alpha-run-1.trycloudflare.com |", file=sys.stderr, flush=True)
    time.sleep(0.05)
    sys.exit(1)
print("INF | https://beta-run-2.trycloudflare.com |", file=sys.stderr, flush=True)
stop = False
def _term(_s, _f):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _term)
while not stop:
    time.sleep(0.05)
"""


def fake_cloudflared(tmp_path):
    return executable(
        tmp_path / "fake_cloudflared.py",
        FAKE_CLOUDFLARED.format(
            python=sys.executable,
            counter=str(tmp_path / "cf_runs.txt"),
            argv_file=str(tmp_path / "cf_argv.txt"),
        ),
    )


def wait_for_text(path, expected, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file() and path.read_text(encoding="utf-8") == expected:
            return True
        time.sleep(0.05)
    return False


BETA_STREAM = "https://beta-run-2.trycloudflare.com/stream.mjpg"
ALPHA_STREAM = "https://alpha-run-1.trycloudflare.com/stream.mjpg"


def test_cloudflared_supervisor_restarts_and_republishes_tunnel_url(tmp_path):
    url_file = tmp_path / "nested" / "live-stream-url.txt"
    seen = []
    supervisor = CloudflaredSupervisor(
        target_url="http://127.0.0.1:8788",
        url_file=url_file,
        cloudflared_bin=str(fake_cloudflared(tmp_path)),
        on_url=seen.append,
        initial_backoff_s=0.05,
        max_backoff_s=0.2,
    )
    assert supervisor.build_command()[1:] == [
        "tunnel",
        "--no-autoupdate",
        "--url",
        "http://127.0.0.1:8788",
    ]
    supervisor.start()
    try:
        assert wait_for_text(url_file, f"{BETA_STREAM}\n")
        assert supervisor.current_stream_url == BETA_STREAM
        assert supervisor.restart_count >= 1
        assert seen[:3] == [ALPHA_STREAM, None, BETA_STREAM]
        assert (tmp_path / "cf_argv.txt").read_text() == (
            "tunnel --no-autoupdate --url http://127.0.0.1:8788"
        )
    finally:
        supervisor.stop()
    assert url_file.read_text(encoding="utf-8") == ""
    assert supervisor.current_stream_url is None
    assert seen[-1] is None


def test_cloudflared_supervisor_retries_when_binary_is_missing(tmp_path):
    url_file = tmp_path / "url.txt"
    supervisor = CloudflaredSupervisor(
        target_url="http://127.0.0.1:8788",
        url_file=url_file,
        cloudflared_bin=str(tmp_path / "missing"),
        initial_backoff_s=0.05,
    )
    with pytest.raises(FileNotFoundError):
        supervisor.build_command()
    supervisor.start()
    time.sleep(0.2)
    supervisor.stop()
    assert supervisor.restart_count == 0
    assert url_file.read_text(encoding="utf-8") == ""


def presence_state(*keys):
    return {
        "event": "presence_state",
        "payload": {k: {"metas": [{"phx_ref": k}]} for k in keys},
    }


def presence_diff(joins=(), leaves=()):
    return {
        "event": "presence_diff",
        "payload": {
            "joins": {k: {"metas": [{"phx_ref": k}]} for k in joins},
            "leaves": {k: {"metas": [{"phx_ref": k}]} for k in leaves},
        },
    }


def viewer_ping(inner):
    return {
        "event": "broadcast",
        "payload": {"type": "broadcast", "event": "viewer_ping", "payload": inner},
    }


def publisher(hub, **overrides):
    params = {
        "hub": hub,
        "supabase_url": "https://demo-proj.supabase.co",
        "supabase_key": "sb_secret_xyz",
        "channel": "bg-live-video",
        "broadcast_fps": 9.0,
        "viewer_ttl_seconds": 20.0,
    }
    params.update(overrides)
    return SupabaseRealtimeVideoPublisher(**params)


def test_publisher_counts_presence_and_ping_viewers_with_ttl():
    hub = FrameRelayHub(vm_url="http://127.0.0.1:1", active_fps=3.0, idle_fps=0.25)
    pub = publisher(hub)
    t = 100.0
    try:
        steps = [
            (presence_state("relay-host"), t, 0),
            (presence_state("relay-host", "viewer-a"), t, 1),
            (presence_diff(joins=["viewer-b", "relay-host"]), t + 1.0, 2),
            (viewer_ping({"viewer_id": "viewer-a"}), t + 2.0, 2),
            (viewer_ping({"viewer_id": "viewer-c"}), t + 2.0, 3),
            (viewer_ping({"id": "relay-host"}), t + 2.0, 3),
            (presence_diff(leaves=["viewer-b"]), t + 3.0, 2),
            ({"event": "presence_state", "payload": "bad"}, t + 3.0, 2),
            ({"event": "phx_reply", "payload": {}}, t + 3.0, 2),
        ]
        for msg, now, expected in steps:
            assert pub.handle_message(msg, now=now) == expected
        assert pub.active_viewer_count(now=t + 22.5) == 1
        assert pub.sync_demand(now=t + 22.5) == 1
        assert pub.handle_message(presence_diff(leaves=["viewer-a"]), now=t + 23) == 0
        assert pub.handle_message(viewer_ping({}), now=t + 24.0) == 1
        assert pub.active_viewer_count(now=t + 44.0) == 0
        assert pub.handle_message(presence_state("x", "y"), now=t + 45.0) == 2
        empty = {"event": "presence_state", "payload": {"x": {"metas": []}}}
        assert pub.handle_message(empty, now=t + 45.0) == 0
    finally:
        hub.stop()


def test_disconnected_publisher_never_raises_hub_demand():
    hub = FrameRelayHub(vm_url="http://127.0.0.1:1", active_fps=3.0, idle_fps=0.25)
    pub = publisher(hub)
    try:
        assert pub.handle_message(presence_state("viewer-a"), now=1.0) == 1
        assert pub.sync_demand(now=1.0) == 1
        assert hub.current_poll_fps(now=1.0) == pytest.approx(0.25)
        assert hub.is_active(now=1.0) is False
        assert pub.status_snapshot(now=1.0) == {
            "supabase_enabled": True,
            "supabase_connected": False,
            "supabase_viewers": 1,
            "supabase_frames_sent": 0,
        }
        assert hub.health_snapshot()["supabase_viewers"] == 1
    finally:
        hub.stop()


def test_publisher_messages_follow_phoenix_protocol():
    hub = FrameRelayHub(vm_url="http://127.0.0.1:1")
    pub = publisher(hub, broadcast_width=800, broadcast_height=450)
    try:
        assert pub.broadcast_fps == pytest.approx(4.0)
        join = pub.build_join_message()
        heartbeat = pub.build_heartbeat_message()
        assert join == {
            "topic": "realtime:bg-live-video",
            "event": "phx_join",
            "payload": {
                "config": {
                    "broadcast": {"self": False, "ack": False},
                    "presence": {"key": "relay-host"},
                }
            },
            "ref": "1",
        }
        assert heartbeat == {
            "topic": "phoenix",
            "event": "heartbeat",
            "payload": {},
            "ref": "2",
        }
        msg = pub.build_frame_broadcast_message(
            noisy_jpeg(), seq=42, viewers=2, ts=1700000000.5
        )
        assert msg["topic"] == "realtime:bg-live-video"
        assert msg["event"] == "broadcast"
        assert msg["ref"] is None
        assert msg["payload"]["type"] == "broadcast"
        assert msg["payload"]["event"] == "frame"
        inner = msg["payload"]["payload"]
        assert inner["mime"] == "image/jpeg"
        assert inner["w"] <= 800 and inner["h"] <= 450
        assert inner["seq"] == 42
        assert inner["ts"] == pytest.approx(1700000000.5)
        assert inner["fps"] == pytest.approx(4.0)
        assert inner["viewers"] == 2
        assert len(inner["b64"]) <= MAX_BROADCAST_B64_BYTES
        decoded_jpeg(inner["b64"])
    finally:
        hub.stop()


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"channel": "  "}, "channel name cannot be empty"),
        ({"supabase_key": ""}, "Missing SUPABASE_SERVICE_ROLE_KEY"),
        ({"supabase_url": "ftp://x"}, "Unsupported Supabase URL scheme"),
    ],
)
def test_publisher_rejects_invalid_configuration(overrides, error):
    hub = FrameRelayHub(vm_url="http://127.0.0.1:1")
    try:
        with pytest.raises(ValueError, match=error):
            publisher(hub, **overrides)
    finally:
        hub.stop()


class PhoenixFake:
    def __init__(self):
        self.joins = []
        self.heartbeats = []
        self.broadcasts = []
        self.path = ""
        self.ws = None
        self.loop = None
        self.stop_event = None
        self.port = 0
        self.ready = threading.Event()
        self.joined = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    async def handle(self, websocket):
        self.ws = websocket
        self.path = websocket.request.path
        async for raw in websocket:
            msg = json.loads(raw)
            event = msg.get("event")
            if event == "phx_join":
                self.joins.append(msg)
                await websocket.send(
                    json.dumps(
                        {
                            "topic": msg["topic"],
                            "event": "phx_reply",
                            "payload": {"status": "ok", "response": {}},
                            "ref": msg.get("ref"),
                        }
                    )
                )
                await websocket.send(
                    json.dumps(
                        {
                            "topic": msg["topic"],
                            **presence_state("relay-host"),
                            "ref": None,
                        }
                    )
                )
                self.joined.set()
            elif event == "heartbeat":
                self.heartbeats.append(msg)
            elif event == "broadcast":
                self.broadcasts.append(msg)

    def run(self):
        import websockets

        self.loop = asyncio.new_event_loop()
        self.stop_event = asyncio.Event()

        async def serve():
            async with websockets.serve(self.handle, "127.0.0.1", 0) as srv:
                self.port = srv.sockets[0].getsockname()[1]
                self.ready.set()
                await self.stop_event.wait()

        try:
            self.loop.run_until_complete(serve())
        finally:
            self.loop.close()

    def push(self, payload, topic="realtime:bg-live-video"):
        future = asyncio.run_coroutine_threadsafe(
            self.ws.send(json.dumps({"topic": topic, **payload})),
            self.loop,
        )
        future.result(timeout=2.0)

    def __enter__(self):
        self.thread.start()
        assert self.ready.wait(timeout=3.0)
        return self

    def __exit__(self, *_exc):
        self.loop.call_soon_threadsafe(self.stop_event.set)
        self.thread.join(timeout=3.0)


def wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def test_realtime_publisher_broadcasts_only_while_viewers_watch():
    source = FrameSource()
    with JsonHTTPServer(source) as vm, PhoenixFake() as phoenix:
        hub = relay_hub(vm.url, active_fps=3.0, idle_fps=0.25, stale_after_seconds=10.0)
        pub = publisher(
            hub,
            supabase_url=f"http://127.0.0.1:{phoenix.port}",
            supabase_key=SECRET_KEY,
            broadcast_fps=4.0,
            broadcast_width=800,
            broadcast_height=450,
            broadcast_quality=62,
            viewer_ttl_seconds=0.35,
            heartbeat_interval_s=0.5,
            initial_backoff_s=0.1,
            max_backoff_s=0.5,
        )
        pub.start()
        try:
            with Relay(hub) as relay, httpx.Client(trust_env=False) as client:
                assert phoenix.joined.wait(timeout=4.0)
                assert f"apikey={SECRET_KEY}" in phoenix.path
                assert "vsn=1.0.0" in phoenix.path
                assert phoenix.path.startswith("/realtime/v1/websocket?")
                [join] = phoenix.joins
                assert join["topic"] == "realtime:bg-live-video"
                assert join["payload"]["config"] == {
                    "broadcast": {"self": False, "ack": False},
                    "presence": {"key": "relay-host"},
                }

                time.sleep(0.6)
                assert phoenix.broadcasts == []
                assert len(phoenix.heartbeats) >= 1
                idle_resp = client.get(f"{relay.url}/health")
                idle = idle_resp.json()
                assert idle["supabase_enabled"] is True
                assert idle["supabase_connected"] is True
                assert idle["supabase_viewers"] == 0
                assert idle["supabase_frames_sent"] == 0
                assert idle["current_poll_fps"] == pytest.approx(0.25)
                assert SECRET_KEY not in idle_resp.text
                assert "apikey" not in idle_resp.text

                phoenix.push(presence_diff(joins=["viewer-1"]) | {"ref": None})
                phoenix.push(viewer_ping({"viewer_id": "viewer-2"}) | {"ref": None})
                assert wait_until(lambda: len(phoenix.broadcasts) >= 2)
                frame = phoenix.broadcasts[0]
                assert frame["topic"] == "realtime:bg-live-video"
                assert frame["event"] == "broadcast" and frame["ref"] is None
                assert frame["payload"]["event"] == "frame"
                inner = frame["payload"]["payload"]
                assert inner["mime"] == "image/jpeg"
                assert len(inner["b64"]) <= MAX_BROADCAST_B64_BYTES
                decoded_jpeg(inner["b64"])
                assert inner["w"] <= 800 and inner["h"] <= 450
                assert inner["fps"] == pytest.approx(4.0)
                assert inner["viewers"] >= 1

                live_resp = client.get(f"{relay.url}/health")
                live = live_resp.json()
                assert live["supabase_connected"] is True
                assert live["supabase_viewers"] >= 1
                assert live["supabase_frames_sent"] >= 2
                assert live["current_poll_fps"] == pytest.approx(4.0)
                assert SECRET_KEY not in live_resp.text

                phoenix.push(presence_diff(leaves=["viewer-1"]) | {"ref": None})
                time.sleep(0.55)
                back = client.get(f"{relay.url}/health").json()
                assert back["supabase_viewers"] == 0
                assert back["current_poll_fps"] == pytest.approx(0.25)
                sent_after_idle = len(phoenix.broadcasts)
                time.sleep(0.4)
                assert len(phoenix.broadcasts) == sent_after_idle
        finally:
            pub.stop()
    assert pub.status_snapshot()["supabase_connected"] is False


def test_main_requires_supabase_credentials_for_broadcast(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--port", "0", "--supabase-broadcast"])
    assert exc.value.code == 2
    assert "--supabase-broadcast requires SUPABASE_URL" in capsys.readouterr().err


def start_relay_process(*argv):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUPABASE_")}
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--port", "0", *argv],
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    for line in proc.stderr:
        match = re.search(r"listening on http://127\.0\.0\.1:(\d+)", line)
        if match:
            return proc, f"http://127.0.0.1:{match.group(1)}"
    proc.wait(timeout=5)
    raise AssertionError(f"relay exited early with {proc.returncode}")


def test_relay_process_serves_frames_publishes_tunnel_and_cleans_up(tmp_path):
    source = FrameSource()
    url_file = tmp_path / "live-stream-url.txt"
    with JsonHTTPServer(source) as vm:
        proc, relay_url = start_relay_process(
            "--vm-url",
            vm.url,
            "--vm-token",
            "vm-secret",
            "--cloudflared",
            "--cloudflared-bin",
            str(fake_cloudflared(tmp_path)),
            "--url-file",
            str(url_file),
        )
        try:
            with httpx.Client(timeout=3.0, trust_env=False) as client:
                frame = client.get(f"{relay_url}/frame.jpg")
                assert frame.status_code == 200
                assert frame.content in source.jpegs
                assert wait_for_text(url_file, f"{BETA_STREAM}\n", timeout=10.0)
                assert wait_until(
                    lambda: (
                        client.get(f"{relay_url}/health").json()["tunnel_url"]
                        == BETA_STREAM
                    ),
                    timeout=10.0,
                )
            assert vm.requests[0]["headers"]["authorization"] == "Bearer vm-secret"
            assert vm.requests[0]["query"] == "width=960&height=540&quality=72"
            target = (tmp_path / "cf_argv.txt").read_text()
            assert target == f"tunnel --no-autoupdate --url {relay_url}"
        finally:
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=10) == 0
            proc.stderr.close()
    assert url_file.read_text(encoding="utf-8") == ""


def test_relay_process_broadcasts_on_the_configured_supabase_channel():
    source = FrameSource()
    with JsonHTTPServer(source) as vm, PhoenixFake() as phoenix:
        proc, relay_url = start_relay_process(
            "--vm-url",
            vm.url,
            "--supabase-broadcast",
            "--supabase-url",
            f"http://127.0.0.1:{phoenix.port}",
            "--supabase-key",
            SECRET_KEY,
            "--supabase-channel",
            "custom",
            "--broadcast-fps",
            "4.0",
            "--broadcast-width",
            "320",
            "--broadcast-height",
            "180",
            "--broadcast-quality",
            "50",
            "--viewer-ttl-seconds",
            "15",
        )
        try:
            assert phoenix.joined.wait(timeout=10.0)
            [join] = phoenix.joins
            assert join["topic"] == "realtime:custom"
            assert f"apikey={SECRET_KEY}" in phoenix.path
            phoenix.push(
                presence_diff(joins=["viewer-1"]) | {"ref": None},
                topic="realtime:custom",
            )
            assert wait_until(lambda: phoenix.broadcasts, timeout=10.0)
            frame = phoenix.broadcasts[0]
            assert frame["topic"] == "realtime:custom"
            inner = frame["payload"]["payload"]
            assert inner["w"] <= 320 and inner["h"] <= 180
            assert inner["fps"] == pytest.approx(4.0)
            decoded_jpeg(inner["b64"])
            with httpx.Client(timeout=3.0, trust_env=False) as client:
                health = client.get(f"{relay_url}/health")
            assert health.json()["supabase_enabled"] is True
            assert SECRET_KEY not in health.text
        finally:
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=10) == 0
            proc.stderr.close()
