from __future__ import annotations

import base64
import io
import json
import logging
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from conftest import JsonHTTPServer, image_bytes, solid_jpeg
from PIL import Image, ImageStat

from scripts.bg_stream_live import (
    DEFAULT_YOUTUBE_RTMP_URL,
    REDACTED,
    FrameGrabber,
    StreamTargets,
    build_ffmpeg_command,
    build_rtmp_url,
    compute_backoff,
    extract_jpeg_from_response,
    extract_local_rtmp_endpoints,
    load_env_file,
    main,
    make_standby_jpeg,
    merge_secret_env,
    redact_command,
    redact_secrets,
    resolve_stream_targets,
    run_stream_supervisor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BILI_BASE = "rtmp://live-push.bilivideo.com/live-bvc/"
BILI_KEY = (
    "?streamname=live_99887766_1234567&key=deadbeefcafebabe1234567890&schedule=rtmp"
)
BILI_URL = f"{BILI_BASE}{BILI_KEY}"
YT_KEY = "abcd-efgh-ijkl-mnop-qrst"
YT_URL = f"rtmp://a.rtmp.youtube.com/live2/{YT_KEY}"
LIVE_JPEG = solid_jpeg((40, 160, 90), 160, 90)
BOTH_ENV = {
    "BILIBILI_RTMP_URL": BILI_BASE,
    "BILIBILI_STREAM_KEY": BILI_KEY,
    "YOUTUBE_STREAM_KEY": YT_KEY,
}


def write_env(path: Path, text: str, mode: int = 0o600) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


def wait_for(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def frame_server(state=None):
    state = state if state is not None else {"status": 200, "body": "json"}

    def handle(request):
        if request["path"] != "/frame":
            return 404, {"error": "not found"}
        if state["status"] != 200:
            return state["status"], {"error": "restarting"}
        if state["body"] == "raw":
            return 200, LIVE_JPEG
        return 200, {"ok": True, "image_b64": base64.b64encode(LIVE_JPEG).decode()}

    server = JsonHTTPServer(handle)
    server.state = state
    return server


def closed_port_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


@pytest.fixture
def fake_ffmpeg(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    work = tmp_path / "ffmpeg-work"
    work.mkdir()
    path = bin_dir / "ffmpeg"
    path.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"work = {str(work)!r}\n"
        "with open(os.path.join(work, 'launches.jsonl'), 'a') as fh:\n"
        "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "sys.stderr.write('connecting to ' + sys.argv[-1] + '\\n')\n"
        "sys.stderr.flush()\n"
        "mode = os.environ.get('FAKE_FFMPEG_MODE', 'run')\n"
        "out = open(os.path.join(work, f'stream-{os.getpid()}.bin'), 'ab')\n"
        "while True:\n"
        "    chunk = os.read(0, 65536)\n"
        "    if not chunk:\n"
        "        break\n"
        "    out.write(chunk)\n"
        "    out.flush()\n"
        "    if mode == 'exit':\n"
        "        sys.exit(3)\n",
        encoding="utf-8",
    )
    path.chmod(0o755)

    def launches():
        log = work / "launches.jsonl"
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]

    def streams():
        return [p.read_bytes() for p in sorted(work.glob("stream-*.bin"))]

    return SimpleNamespace(
        bin=bin_dir, path=path, work=work, launches=launches, streams=streams
    )


def test_env_file_parses_exports_quotes_and_skips_noise(tmp_path):
    env_file = write_env(
        tmp_path / "stream.env",
        "# comment\n"
        "\n"
        f'export BILIBILI_RTMP_URL="{BILI_BASE}"\n'
        f"BILIBILI_STREAM_KEY='{BILI_KEY}'\n"
        f"YOUTUBE_STREAM_KEY={YT_KEY}\n"
        "  SPACED = value with spaces  \n"
        "EMPTY=\n"
        'HALF_QUOTED="open\n'
        "not a pair\n"
        "1BAD=x\n"
        "BAD-KEY=x\n"
        "=novalue\n",
    )
    assert load_env_file(env_file) == {
        "BILIBILI_RTMP_URL": BILI_BASE,
        "BILIBILI_STREAM_KEY": BILI_KEY,
        "YOUTUBE_STREAM_KEY": YT_KEY,
        "SPACED": "value with spaces",
        "EMPTY": "",
        "HALF_QUOTED": '"open',
    }


def test_env_file_must_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match="Env file not found"):
        load_env_file(tmp_path / "missing.env")
    with pytest.raises(FileNotFoundError):
        load_env_file(tmp_path)


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o660, 0o601, 0o610])
def test_env_file_readable_by_others_is_refused(tmp_path, mode):
    env_file = write_env(tmp_path / "stream.env", "A=1\n", mode)
    with pytest.raises(PermissionError, match=f"chmod 600 {env_file}"):
        load_env_file(env_file)
    assert load_env_file(env_file, check_permissions=False) == {"A": "1"}


@pytest.mark.parametrize("mode", [0o600, 0o400, 0o700])
def test_env_file_private_to_owner_is_accepted(tmp_path, mode):
    assert load_env_file(write_env(tmp_path / "s.env", "A=1\n", mode)) == {"A": "1"}


def test_merged_env_prefers_non_empty_process_values_over_file(tmp_path):
    env_file = write_env(tmp_path / "s.env", "A=file\nB=file\nC=file\n")
    merged = merge_secret_env({"A": "proc", "B": "", "D": ""}, env_file=env_file)
    assert merged == {"A": "proc", "B": "file", "C": "file", "D": ""}


def test_merged_env_defaults_to_the_process_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_STREAM_KEY", "from-process")
    env_file = write_env(tmp_path / "s.env", "YOUTUBE_STREAM_KEY=from-file\nX=1\n")
    merged = merge_secret_env(env_file=env_file)
    assert merged["YOUTUBE_STREAM_KEY"] == "from-process"
    assert merged["X"] == "1"
    assert merged["PATH"] == os.environ["PATH"]
    assert merge_secret_env({"A": "1"}) == {"A": "1"}


def test_merged_env_propagates_env_file_errors(tmp_path):
    insecure = write_env(tmp_path / "s.env", "A=1\n", 0o644)
    with pytest.raises(PermissionError):
        merge_secret_env({}, env_file=insecure)
    assert merge_secret_env({}, env_file=insecure, check_permissions=False) == {
        "A": "1"
    }


@pytest.mark.parametrize(
    ("base", "key", "provider", "url"),
    [
        (BILI_BASE, BILI_KEY, "bilibili", BILI_URL),
        (BILI_BASE.rstrip("/"), BILI_KEY, "bilibili", BILI_URL),
        (
            "rtmp://h/app?vhost=x",
            "?key=abc",
            "bilibili",
            "rtmp://h/app?vhost=x&key=abc",
        ),
        (DEFAULT_YOUTUBE_RTMP_URL, YT_KEY, "youtube", YT_URL),
        (DEFAULT_YOUTUBE_RTMP_URL + "/", "/" + YT_KEY, "youtube", YT_URL),
        ("  rtmps://h:443/app  ", "  k  ", "youtube", "rtmps://h:443/app/k"),
        ("RTMP://h/app", "k", "youtube", "RTMP://h/app/k"),
    ],
)
def test_rtmp_url_joins_base_and_stream_key(base, key, provider, url):
    assert build_rtmp_url(base, key, provider=provider) == url


@pytest.mark.parametrize(
    ("base", "key", "message"),
    [
        ("", "k", "Missing RTMP URL"),
        ("   ", "k", "Missing RTMP URL"),
        ("rtmp://h/app", "", "Missing stream key"),
        ("rtmp://h/app", " ", "Missing stream key"),
        ("https://example.com/live", "secret", "rtmp://"),
        ("rtmp:///app", "k", "rtmp://"),
        ("h/app", "k", "rtmp://"),
        ("rtmp://h/app|x", "k", "Invalid control"),
        ("rtmp://h/app", "k|[f=flv]rtmp://evil/x", "Invalid control"),
        ("rtmp://h/app", "k\nX", "Invalid control"),
        ("rtmp://h/app\r/x", "k", "Invalid control"),
    ],
)
def test_rtmp_url_rejects_missing_or_unsafe_config(base, key, message):
    with pytest.raises(ValueError, match=message):
        build_rtmp_url(base, key, provider="bilibili")


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        (BILI_URL, f"rtmp://live-push.bilivideo.com/live-bvc/{REDACTED}"),
        (YT_URL, f"rtmp://a.rtmp.youtube.com/live2/{REDACTED}"),
        ("rtmps://h/app/sub/key", f"rtmps://h/app/{REDACTED}"),
        ("rtmp://h/key", f"rtmp://h/{REDACTED}"),
        ("rtmp://h", f"rtmp://h/{REDACTED}"),
        ("rtmp://h:1935/app/x?k=1", f"rtmp://h:1935/app/x/{REDACTED}"),
        ("RTMP://H/app/key", f"rtmp://H/app/{REDACTED}"),
        ("rtmp://[bad/x", REDACTED),
        (
            f"[f=flv]{BILI_URL}|[f=flv]{YT_URL}",
            f"[f=flv]rtmp://live-push.bilivideo.com/live-bvc/{REDACTED}"
            f"|[f=flv]rtmp://a.rtmp.youtube.com/live2/{REDACTED}",
        ),
        (
            f"push '{YT_URL}' failed",
            f"push 'rtmp://a.rtmp.youtube.com/live2/{REDACTED}' failed",
        ),
        ("no urls here", "no urls here"),
        ("", ""),
    ],
)
def test_redaction_hides_the_key_part_of_every_rtmp_url(text, redacted):
    assert redact_secrets(text) == redacted


@pytest.mark.parametrize(
    ("text", "secrets", "redacted"),
    [
        (f"key {YT_KEY} rejected", [YT_KEY], f"key {REDACTED} rejected"),
        ("abc and abcdef", ["abc", "abcdef"], f"{REDACTED} and {REDACTED}"),
        ("token  x", ["  ", ""], "token  x"),
        (
            "stream live_99887766_1234567 key deadbeefcafebabe1234567890 schedule rtmp",
            [BILI_KEY],
            f"stream {REDACTED} key {REDACTED} schedule rtmp",
        ),
        ("auth abc", ["?key=abc"], "auth abc"),
        ("auth abcd", ["?key=abcd"], f"auth {REDACTED}"),
        ("app live-bvc", ["?app=live-bvc"], "app live-bvc"),
    ],
)
def test_redaction_hides_known_secrets_and_sensitive_query_values(
    text, secrets, redacted
):
    assert redact_secrets(text, secrets=secrets) == redacted


def test_redacted_command_preserves_arguments_except_secrets():
    cmd = ["ffmpeg", "-f", "flv", BILI_URL, f"note={YT_KEY}"]
    assert redact_command(cmd, secrets=[BILI_KEY, YT_KEY]) == [
        "ffmpeg",
        "-f",
        "flv",
        f"rtmp://live-push.bilivideo.com/live-bvc/{REDACTED}",
        f"note={REDACTED}",
    ]
    assert redact_command([]) == []


@pytest.mark.parametrize(
    ("provider", "env", "targets", "secrets"),
    [
        ("bilibili", BOTH_ENV, (("bilibili", BILI_URL),), (BILI_KEY,)),
        ("youtube", BOTH_ENV, (("youtube", YT_URL),), (YT_KEY,)),
        (
            "youtube",
            {"YOUTUBE_STREAM_KEY": "k", "YOUTUBE_RTMP_URL": "rtmps://yt.example/live"},
            (("youtube", "rtmps://yt.example/live/k"),),
            ("k",),
        ),
        (
            "both",
            BOTH_ENV,
            (("bilibili", BILI_URL), ("youtube", YT_URL)),
            (BILI_KEY, YT_KEY),
        ),
    ],
)
def test_stream_targets_resolve_from_provider_env(provider, env, targets, secrets):
    resolved = resolve_stream_targets(provider, env)
    assert resolved == StreamTargets(
        provider=provider, targets=targets, secrets=secrets
    )
    assert resolved.is_dual is (len(targets) > 1)
    assert resolved.tee_spec() == "|".join(f"[f=flv]{url}" for _, url in targets)


@pytest.mark.parametrize(
    ("provider", "env", "message"),
    [
        ("bilibili", {"BILIBILI_STREAM_KEY": "k"}, "BILIBILI_RTMP_URL is required"),
        (
            "bilibili",
            {"BILIBILI_RTMP_URL": BILI_BASE},
            "BILIBILI_STREAM_KEY is required",
        ),
        (
            "bilibili",
            {"BILIBILI_RTMP_URL": "  ", "BILIBILI_STREAM_KEY": "k"},
            "BILIBILI_RTMP_URL is required",
        ),
        ("youtube", {}, "YOUTUBE_STREAM_KEY is required"),
        ("youtube", {"YOUTUBE_STREAM_KEY": " "}, "YOUTUBE_STREAM_KEY is required"),
        (
            "both",
            {"BILIBILI_RTMP_URL": BILI_BASE, "BILIBILI_STREAM_KEY": "k"},
            "YOUTUBE_STREAM_KEY is required",
        ),
        ("both", {"YOUTUBE_STREAM_KEY": "k"}, "BILIBILI_RTMP_URL is required"),
        ("twitch", BOTH_ENV, "Unsupported provider"),
        (
            "bilibili",
            {"BILIBILI_RTMP_URL": "https://x/live", "BILIBILI_STREAM_KEY": "k"},
            "rtmp://",
        ),
    ],
)
def test_stream_targets_reject_incomplete_provider_env(provider, env, message):
    with pytest.raises(ValueError, match=message):
        resolve_stream_targets(provider, env)


def test_ffmpeg_command_encodes_mjpeg_pipe_to_flv_with_videotoolbox():
    targets = resolve_stream_targets("bilibili", BOTH_ENV)
    assert build_ffmpeg_command(targets) == [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-framerate",
        "15",
        "-i",
        "pipe:0",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=channel_layout=stereo:sample_rate=44100",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        "scale=1280:720:force_original_aspect_ratio=decrease,"
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2",
        "-r",
        "24",
        "-g",
        "48",
        "-c:v",
        "h264_videotoolbox",
        "-profile:v",
        "high",
        "-realtime",
        "1",
        "-b:v",
        "2500k",
        "-maxrate",
        "3000k",
        "-bufsize",
        "5000k",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-rw_timeout",
        "15000000",
        "-f",
        "flv",
        BILI_URL,
    ]


def test_ffmpeg_command_tees_dual_targets_with_global_headers():
    targets = resolve_stream_targets("both", BOTH_ENV)
    cmd = build_ffmpeg_command(targets)
    assert cmd[-5:] == [
        "-flags",
        "+global_header",
        "-f",
        "tee",
        f"[f=flv]{BILI_URL}|[f=flv]{YT_URL}",
    ]
    assert (
        cmd[:-5]
        == build_ffmpeg_command(resolve_stream_targets("youtube", BOTH_ENV))[:-5]
    )


def test_ffmpeg_command_reflects_encoder_settings():
    targets = resolve_stream_targets("youtube", BOTH_ENV)
    cmd = build_ffmpeg_command(
        targets,
        fps=7.5,
        output_fps=30,
        gop=60,
        width=854,
        height=480,
        video_bitrate="1200k",
        maxrate="1500k",
        bufsize="2400k",
        audio_bitrate="96k",
        ffmpeg_bin="/opt/ffmpeg",
        loglevel="error",
    )
    pairs = dict(zip(cmd, cmd[1:], strict=False))
    assert cmd[0] == "/opt/ffmpeg"
    assert pairs["-loglevel"] == "error"
    assert pairs["-framerate"] == "7.5"
    assert pairs["-r"] == "30"
    assert pairs["-g"] == "60"
    assert pairs["-vf"] == (
        "scale=854:480:force_original_aspect_ratio=decrease,"
        "pad=854:480:(ow-iw)/2:(oh-ih)/2"
    )
    assert (pairs["-b:v"], pairs["-maxrate"], pairs["-bufsize"]) == (
        "1200k",
        "1500k",
        "2400k",
    )
    assert pairs["-b:a"] == "96k"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"fps": 0}, "fps must be > 0"),
        ({"fps": -1.0}, "fps must be > 0"),
        ({"output_fps": 0}, "output_fps must be > 0"),
        ({"gop": 0}, "gop must be > 0"),
    ],
)
def test_ffmpeg_command_rejects_non_positive_rates(kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_ffmpeg_command(resolve_stream_targets("youtube", BOTH_ENV), **kwargs)


@pytest.mark.parametrize(
    ("width", "height", "size"),
    [
        (1280, 720, (1280, 720)),
        (160, 90, (160, 90)),
        (10, 500, (64, 500)),
        (0, 0, (64, 64)),
    ],
)
def test_standby_frame_is_a_dark_jpeg_of_at_least_64px(width, height, size):
    data = make_standby_jpeg(width, height)
    assert data[:2] == b"\xff\xd8"
    image = Image.open(io.BytesIO(data))
    assert image.format == "JPEG"
    assert image.size == size
    assert ImageStat.Stat(image.convert("L")).mean[0] < 40


@pytest.mark.parametrize("quality", [-5, 1, 50, 100, 1000])
def test_standby_frame_accepts_any_quality(quality):
    assert Image.open(io.BytesIO(make_standby_jpeg(64, 64, quality))).size == (64, 64)


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


@pytest.mark.parametrize(
    ("headers", "content", "expected"),
    [
        ({"content-type": "image/jpeg"}, b"opaque-jpeg", b"opaque-jpeg"),
        ({"content-type": "Image/JPEG; q=1"}, b"x", b"x"),
        ({"content-type": "application/octet-stream"}, LIVE_JPEG, LIVE_JPEG),
        ({}, json.dumps({"image_b64": b64(LIVE_JPEG)}).encode(), LIVE_JPEG),
        (
            {},
            json.dumps(
                {"data_url": f"data:image/jpeg;base64,{b64(LIVE_JPEG)}"}
            ).encode(),
            LIVE_JPEG,
        ),
        (
            {},
            json.dumps({"image_b64": "", "data_url": f"x,{b64(LIVE_JPEG)}"}).encode(),
            LIVE_JPEG,
        ),
        ({}, json.dumps({"image_b64": b64(image_bytes())}).encode(), None),
        ({}, json.dumps({"image_b64": 7}).encode(), None),
        ({}, json.dumps({"data_url": 7}).encode(), None),
        ({}, json.dumps({"ok": True}).encode(), None),
        ({}, json.dumps([b64(LIVE_JPEG)]).encode(), None),
        ({"content-type": "image/jpeg"}, b"", None),
    ],
)
def test_jpeg_is_extracted_from_raw_or_json_frame_responses(headers, content, expected):
    response = httpx.Response(200, headers=headers, content=content)
    assert extract_jpeg_from_response(response) == expected


def test_non_json_non_jpeg_frame_response_is_an_error():
    response = httpx.Response(200, content=b"<html>")
    with pytest.raises(ValueError):
        extract_jpeg_from_response(response)


@pytest.mark.parametrize("body", ["json", "raw"])
def test_grabber_serves_standby_until_first_good_frame_then_the_frame(body):
    with frame_server({"status": 200, "body": body}) as server:
        grabber = FrameGrabber(
            executor_url=server.url + "/", width=160, height=90, quality=82
        )
        try:
            standby = grabber.current_frame()
            assert standby == make_standby_jpeg(160, 90, quality=82)
            assert grabber.fetch_once() == LIVE_JPEG
            assert grabber.current_frame() == LIVE_JPEG
        finally:
            grabber.stop()
        request = server.requests[0]
        assert request["path"] == "/frame"
        assert sorted(request["query"].split("&")) == [
            "height=90",
            "quality=82",
            "width=160",
        ]
        assert "authorization" not in request["headers"]


@pytest.mark.parametrize(
    ("token", "header"), [("tok", "Bearer tok"), (" tok ", "Bearer tok"), ("  ", None)]
)
def test_grabber_sends_bearer_token_when_configured(token, header):
    with frame_server() as server:
        grabber = FrameGrabber(executor_url=server.url, token=token)
        try:
            grabber.fetch_once()
        finally:
            grabber.stop()
        assert server.requests[0]["headers"].get("authorization") == header


def test_grabber_holds_last_good_frame_through_outages_then_falls_back_to_standby():
    with frame_server() as server:
        grabber = FrameGrabber(
            executor_url=server.url, width=160, height=90, standby_after_s=10.0
        )
        try:
            standby = grabber.current_frame()
            assert grabber.fetch_once() == LIVE_JPEG
            fetched_at = time.monotonic()
            server.state["status"] = 503
            assert grabber.fetch_once() is None
            assert grabber.current_frame() == LIVE_JPEG
            assert grabber.current_frame(now=fetched_at + 5.0) == LIVE_JPEG
            assert grabber.current_frame(now=fetched_at + 20.0) == standby
            server.state["status"] = 200
            assert grabber.fetch_once() == LIVE_JPEG
            assert grabber.current_frame() == LIVE_JPEG
        finally:
            grabber.stop()


@pytest.mark.parametrize("standby_after_s", [0.0, -5.0])
def test_grabber_without_standby_timeout_holds_the_last_frame_forever(standby_after_s):
    with frame_server() as server:
        grabber = FrameGrabber(executor_url=server.url, standby_after_s=standby_after_s)
        try:
            grabber.fetch_once()
            assert grabber.current_frame(now=time.monotonic() + 1e6) == LIVE_JPEG
        finally:
            grabber.stop()


def test_grabber_survives_unreachable_executor_and_bad_payloads():
    grabber = FrameGrabber(executor_url=closed_port_url(), width=64, height=64)
    try:
        assert grabber.fetch_once() is None
        assert grabber.current_frame() == make_standby_jpeg(64, 64, quality=82)
    finally:
        grabber.stop()
    with JsonHTTPServer(lambda request: (200, b"<html>")) as server:
        grabber = FrameGrabber(executor_url=server.url)
        try:
            assert grabber.fetch_once() is None
        finally:
            grabber.stop()


def test_grabber_background_loop_polls_at_fps_until_stopped():
    with frame_server() as server:
        grabber = FrameGrabber(executor_url=server.url, fps=50.0)
        grabber.start()
        grabber.start()
        assert wait_for(lambda: len(server.requests) >= 5)
        assert wait_for(lambda: grabber.current_frame() == LIVE_JPEG)
        grabber.stop()
        polled = len(server.requests)
        time.sleep(0.2)
        assert len(server.requests) == polled


def test_grabber_uses_the_injected_client_without_closing_it():
    seen = []

    def transport(request):
        seen.append(str(request.url))
        return httpx.Response(200, content=LIVE_JPEG)

    client = httpx.Client(transport=httpx.MockTransport(transport))
    grabber = FrameGrabber(
        executor_url="http://192.168.64.2:8765", width=160, height=90, client=client
    )
    assert grabber.fetch_once() == LIVE_JPEG
    grabber.stop()
    assert not client.is_closed
    assert seen == ["http://192.168.64.2:8765/frame?width=160&height=90&quality=82"]
    client.close()


@pytest.mark.parametrize(
    ("attempt", "base_s", "max_s", "expected"),
    [
        (1, 2.0, 60.0, 2.0),
        (2, 2.0, 60.0, 4.0),
        (3, 2.0, 60.0, 8.0),
        (5, 2.0, 60.0, 32.0),
        (6, 2.0, 60.0, 60.0),
        (10, 2.0, 60.0, 60.0),
        (0, 2.0, 60.0, 2.0),
        (-3, 2.0, 60.0, 2.0),
        (3, 0.5, 1.0, 1.0),
        (2, 0.5, 10.0, 1.0),
    ],
)
def test_backoff_doubles_per_attempt_up_to_the_cap(attempt, base_s, max_s, expected):
    assert compute_backoff(attempt, base_s=base_s, max_s=max_s) == pytest.approx(
        expected
    )


def supervise(fake_ffmpeg, grabber, stop, **kwargs):
    secret_url = "rtmp://live.example/app/SUPERSECRETKEY"
    result = {}

    def run():
        result["rc"] = run_stream_supervisor(
            cmd=[str(fake_ffmpeg.path), "-f", "flv", secret_url],
            secrets=["SUPERSECRETKEY"],
            grabber=grabber,
            stop_event=stop,
            **kwargs,
        )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, result


def test_supervisor_pipes_grabbed_frames_into_ffmpeg_until_stopped(fake_ffmpeg):
    with frame_server() as server:
        grabber = FrameGrabber(executor_url=server.url, fps=30.0)
        stop = threading.Event()
        thread, result = supervise(fake_ffmpeg, grabber, stop, fps=30.0)
        assert wait_for(
            lambda: (
                fake_ffmpeg.streams()
                and len(fake_ffmpeg.streams()[0]) >= 3 * len(LIVE_JPEG)
            )
        )
        stop.set()
        thread.join(timeout=15)
    assert not thread.is_alive()
    assert result["rc"] == 0
    assert len(fake_ffmpeg.launches()) == 1
    stream = fake_ffmpeg.streams()[0]
    assert (LIVE_JPEG * (len(stream) // len(LIVE_JPEG) + 1)).startswith(stream)


def test_supervisor_streams_standby_frames_while_executor_is_down(fake_ffmpeg):
    grabber = FrameGrabber(executor_url=closed_port_url(), width=64, height=64)
    standby = make_standby_jpeg(64, 64, quality=82)
    stop = threading.Event()
    thread, result = supervise(fake_ffmpeg, grabber, stop, fps=30.0)
    assert wait_for(
        lambda: (
            fake_ffmpeg.streams() and len(fake_ffmpeg.streams()[0]) >= 2 * len(standby)
        )
    )
    stop.set()
    thread.join(timeout=15)
    assert result["rc"] == 0
    stream = fake_ffmpeg.streams()[0]
    assert (standby * (len(stream) // len(standby) + 1)).startswith(stream)


def test_supervisor_relaunches_exited_ffmpeg_with_redacted_logs(
    fake_ffmpeg, monkeypatch, caplog
):
    monkeypatch.setenv("FAKE_FFMPEG_MODE", "exit")
    caplog.set_level(logging.INFO, logger="bg_stream_live")
    with frame_server() as server:
        grabber = FrameGrabber(executor_url=server.url, fps=30.0)
        stop = threading.Event()
        thread, result = supervise(
            fake_ffmpeg,
            grabber,
            stop,
            fps=30.0,
            backoff_base_s=0.05,
            backoff_max_s=0.2,
        )
        assert wait_for(lambda: len(fake_ffmpeg.launches()) >= 3)
        stop.set()
        thread.join(timeout=15)
    assert result["rc"] == 0
    assert all(argv[-1].endswith("SUPERSECRETKEY") for argv in fake_ffmpeg.launches())
    messages = [r.getMessage() for r in caplog.records]
    assert not any("SUPERSECRETKEY" in m for m in messages)
    assert any(
        m.startswith("Launching ffmpeg RTMP push: ")
        and f"rtmp://live.example/app/{REDACTED}" in m
        for m in messages
    )
    assert f"ffmpeg: connecting to rtmp://live.example/app/{REDACTED}" in messages
    assert any("ffmpeg exited (code=3" in m and "attempt 1)" in m for m in messages)
    assert any("attempt 2)" in m for m in messages)


def test_supervisor_with_stop_already_set_launches_nothing(fake_ffmpeg):
    with frame_server() as server:
        grabber = FrameGrabber(executor_url=server.url)
        stop = threading.Event()
        stop.set()
        thread, result = supervise(fake_ffmpeg, grabber, stop)
        thread.join(timeout=10)
        assert result["rc"] == 0
        assert fake_ffmpeg.launches() == []
        assert set(server.paths()) == {"/frame"}


@pytest.fixture
def clean_stream_env(monkeypatch):
    for key in (*BOTH_ENV, "YOUTUBE_RTMP_URL"):
        monkeypatch.delenv(key, raising=False)


def test_main_dry_run_prints_the_redacted_command(tmp_path, clean_stream_env, capsys):
    env_file = write_env(
        tmp_path / "stream.env",
        f'export BILIBILI_RTMP_URL="{BILI_BASE}"\n'
        f"BILIBILI_STREAM_KEY='{BILI_KEY}'\n"
        f"YOUTUBE_STREAM_KEY={YT_KEY}\n",
    )
    argv = ["--provider", "both", "--env-file", str(env_file), "--dry-run"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    targets = resolve_stream_targets("both", BOTH_ENV)
    expected = redact_command(build_ffmpeg_command(targets), secrets=targets.secrets)
    assert out == shlex.join(expected) + "\n"
    assert YT_KEY not in out
    assert "deadbeefcafebabe1234567890" not in out
    assert "live_99887766_1234567" not in out
    assert f"[f=flv]rtmp://live-push.bilivideo.com/live-bvc/{REDACTED}|" in out


def test_main_dry_run_applies_encoder_flags(clean_stream_env, monkeypatch, capsys):
    monkeypatch.setenv("YOUTUBE_STREAM_KEY", YT_KEY)
    argv = [
        "--provider",
        "youtube",
        "--width",
        "854",
        "--height",
        "480",
        "--fps",
        "10",
        "--output-fps",
        "30",
        "--gop",
        "60",
        "--video-bitrate",
        "1M",
        "--ffmpeg-bin",
        "/opt/ffmpeg",
        "--dry-run",
    ]
    assert main(argv) == 0
    targets = resolve_stream_targets("youtube", {"YOUTUBE_STREAM_KEY": YT_KEY})
    cmd = build_ffmpeg_command(
        targets,
        fps=10,
        output_fps=30,
        gop=60,
        width=854,
        height=480,
        video_bitrate="1M",
        ffmpeg_bin="/opt/ffmpeg",
    )
    assert capsys.readouterr().out == shlex.join(redact_command(cmd, [YT_KEY])) + "\n"


@pytest.mark.parametrize(
    ("argv", "env_text", "env_mode"),
    [
        (["--provider", "youtube"], None, None),
        (["--provider", "bilibili"], "BILIBILI_RTMP_URL=rtmp://h/app\n", 0o600),
        (["--provider", "youtube"], f"YOUTUBE_STREAM_KEY={YT_KEY}\n", 0o644),
        (
            ["--provider", "bilibili"],
            "BILIBILI_RTMP_URL=https://h\nBILIBILI_STREAM_KEY=k\n",
            0o600,
        ),
        (["--provider", "youtube", "--env-file", "missing.env"], None, None),
    ],
    ids=[
        "missing_key",
        "missing_bili_key",
        "insecure_env",
        "bad_scheme",
        "no_env_file",
    ],
)
def test_main_reports_configuration_errors_with_exit_code_2(
    tmp_path, clean_stream_env, monkeypatch, capsys, caplog, argv, env_text, env_mode
):
    monkeypatch.chdir(tmp_path)
    if env_text is not None:
        write_env(tmp_path / "s.env", env_text, env_mode)
        argv = [*argv, "--env-file", "s.env"]
    assert main([*argv, "--dry-run"]) == 2
    assert capsys.readouterr().out == ""
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].startswith("Configuration error: ")
    assert YT_KEY not in errors[0]


@pytest.mark.parametrize(
    "argv",
    [
        ["--width", "63"],
        ["--height", "10"],
        ["--quality", "9"],
        ["--quality", "96"],
        ["--fps", "0"],
        ["--output-fps", "0"],
        ["--gop", "-1"],
        ["--provider", "twitch"],
        ["--width", "wide"],
    ],
)
def test_main_rejects_invalid_arguments(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main([*argv, "--dry-run"])
    assert exc.value.code == 2


def test_main_requires_ffmpeg_on_path(tmp_path, clean_stream_env, monkeypatch, caplog):
    monkeypatch.setenv("YOUTUBE_STREAM_KEY", YT_KEY)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert main(["--provider", "youtube"]) == 1
    assert any("not found in PATH" in r.getMessage() for r in caplog.records)


def test_process_streams_executor_frames_until_sigterm(fake_ffmpeg, tmp_path):
    with frame_server() as server:
        env = {
            "PATH": str(fake_ffmpeg.bin),
            "HOME": str(tmp_path),
            "YOUTUBE_STREAM_KEY": YT_KEY,
            "BG_VM_EXECUTOR_URL": server.url,
            "BG_VM_EXECUTOR_TOKEN": "vm-token",
        }
        proc = subprocess.Popen(
            [
                sys.executable,
                "scripts/bg_stream_live.py",
                "--provider",
                "youtube",
                "--width",
                "160",
                "--height",
                "90",
                "--fps",
                "30",
            ],
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert wait_for(
                lambda: (
                    fake_ffmpeg.streams()
                    and len(fake_ffmpeg.streams()[0]) >= 2 * len(LIVE_JPEG)
                ),
                timeout=20,
            )
            proc.send_signal(signal.SIGTERM)
            _, stderr = proc.communicate(timeout=20)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        assert proc.returncode == 0
        frame_requests = [r for r in server.requests if r["path"] == "/frame"]
        assert frame_requests
        assert {r["headers"].get("authorization") for r in frame_requests} == {
            "Bearer vm-token"
        }
        assert "width=160" in frame_requests[0]["query"]
    assert fake_ffmpeg.launches()[0][-1] == YT_URL
    assert YT_KEY not in stderr
    assert f"rtmp://a.rtmp.youtube.com/live2/{REDACTED}" in stderr
    assert "stopping live stream" in stderr


def test_outage_recovery_restart_stderr_fatal_and_tunnel_probe(monkeypatch):
    good_jpg = LIVE_JPEG
    should_fail = {"flag": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if should_fail["flag"]:
            return httpx.Response(500, text="window missing")
        return httpx.Response(
            200, content=good_jpg, headers={"Content-Type": "image/jpeg"}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    grabber = FrameGrabber(
        executor_url="http://127.0.0.1:8765",
        width=160,
        height=90,
        fps=10.0,
        standby_after_s=15.0,
        recovery_restart_after_s=30.0,
        client=client,
    )
    try:
        assert grabber.fetch_once(now=100.0) == good_jpg
        should_fail["flag"] = True
        assert grabber.fetch_once(now=105.0) is None
        should_fail["flag"] = False
        assert grabber.fetch_once(now=110.0) == good_jpg
        assert grabber.consume_recovery_restart() is None

        should_fail["flag"] = True
        assert grabber.fetch_once(now=200.0) is None
        should_fail["flag"] = False
        assert grabber.fetch_once(now=245.0) == good_jpg
        outage_s = grabber.consume_recovery_restart()
        assert outage_s is not None and outage_s >= 45.0
        assert grabber.consume_recovery_restart() is None
    finally:
        client.close()

    tunnel_cmd = [
        "ffmpeg",
        "-f",
        "flv",
        "rtmp://127.0.0.1:19350/live/hearthstone",
    ]
    assert extract_local_rtmp_endpoints(tunnel_cmd) == [("127.0.0.1", 19350)]

    down_client = httpx.Client(transport=httpx.MockTransport(handler))
    down_grabber = FrameGrabber(
        executor_url="http://127.0.0.1:8765",
        width=160,
        height=90,
        client=down_client,
    )
    try:
        rc = run_stream_supervisor(
            cmd=tunnel_cmd,
            secrets=[],
            grabber=down_grabber,
            fps=20.0,
            backoff_base_s=0.01,
            backoff_max_s=0.02,
            max_tunnel_down_attempts=2,
            tunnel_check_fn=lambda _h, _p: False,
        )
        assert rc == 2
    finally:
        down_client.close()

    launches = 0
    stop_ev = threading.Event()

    class _FakeProc:
        def __init__(self, emit_fatal: bool) -> None:
            self.stdin = io.BytesIO()
            self.stderr = io.BytesIO(
                b"av_interleaved_write_frame(): Broken pipe\n" if emit_fatal else b""
            )
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.returncode = 0

        def kill(self) -> None:
            self.returncode = -9

        def wait(self, timeout: float | None = None) -> int:
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

    sup_client = httpx.Client(transport=httpx.MockTransport(handler))
    sup_grabber = FrameGrabber(
        executor_url="http://127.0.0.1:8765",
        width=160,
        height=90,
        fps=10.0,
        recovery_restart_after_s=30.0,
        client=sup_client,
    )

    def fake_popen(*_a, **_kw) -> _FakeProc:
        nonlocal launches
        launches += 1
        if launches == 1:
            should_fail["flag"] = True
            sup_grabber.fetch_once(now=10.0)
            should_fail["flag"] = False
            sup_grabber.fetch_once(now=75.0)
            return _FakeProc(emit_fatal=False)
        if launches == 2:
            return _FakeProc(emit_fatal=True)
        stop_ev.set()
        return _FakeProc(emit_fatal=False)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    try:
        rc_ok = run_stream_supervisor(
            cmd=["ffmpeg", "-f", "flv", "rtmp://example.com/live/k"],
            secrets=["k"],
            grabber=sup_grabber,
            fps=50.0,
            backoff_base_s=0.01,
            backoff_max_s=0.02,
            stop_event=stop_ev,
        )
        assert rc_ok == 0
        assert launches >= 3
    finally:
        sup_client.close()
