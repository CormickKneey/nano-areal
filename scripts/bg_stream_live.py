#!/usr/bin/env python3
"""Privacy-safe Hearthstone window-only RTMP live streamer (Bilibili / YouTube / Both).

Captures ONLY the Hearthstone game window via `BGExecutor.app`
(`GET <executor-url>/frame?width=1280&height=720&quality=82`) — zero desktop
capture, zero macOS privacy leakage, and zero extra TCC prompts. Works equally
well with a UTM macOS VM (`http://192.168.64.2:8765`) or local host executor
(`http://127.0.0.1:8765`).

Pipes steady-paced MJPEG frames + silent stereo AAC (`anullsrc`) into
hardware-accelerated macOS VideoToolbox (`h264_videotoolbox`) -> FLV RTMP
(or dual-push via ffmpeg `-f tee` muxer when `--provider both`).

Secrets are loaded ONLY from environment variables or a `chmod 600` `.env` file
(`--env-file`) and are ALWAYS redacted from logs and `--dry-run` output.

Examples:
  # Dry-run Bilibili with chmod 600 .env file:
  ./scripts/bg_stream_live.py --provider bilibili --env-file ~/.bg-stream.env --dry-run

  # Live stream UTM VM Hearthstone window to Bilibili:
  ./scripts/bg_stream_live.py \
      --provider bilibili \
      --executor-url http://192.168.64.2:8765 \
      --env-file ~/.bg-stream.env

  # Dual-push to Bilibili + YouTube via ffmpeg tee muxer:
  ./scripts/bg_stream_live.py \
      --provider both \
      --executor-url http://192.168.64.2:8765 \
      --env-file ~/.bg-stream.env
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger("bg_stream_live")

Provider = Literal["bilibili", "youtube", "both"]
DEFAULT_YOUTUBE_RTMP_URL = "rtmp://a.rtmp.youtube.com/live2"
DEFAULT_EXECUTOR_URL = "http://127.0.0.1:8765"
REDACTED = "***REDACTED***"

_RTMP_URL_RE = re.compile(r"(rtmps?://[^\s|\"']+)", re.IGNORECASE)


def _strip_optional_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def load_env_file(
    path: Path | str, *, check_permissions: bool = True
) -> dict[str, str]:
    """Read KEY=VALUE pairs from a private (`chmod 600`) `.env` file.

    Refuses group- or world-accessible files on POSIX (`mode & 0o077 != 0`) so
    RTMP stream keys are never accidentally read from world-readable files.
    """
    env_path = Path(path).expanduser()
    if not env_path.is_file():
        raise FileNotFoundError(f"Env file not found: {env_path}")
    if check_permissions and os.name == "posix":
        mode = stat.S_IMODE(env_path.stat().st_mode)
        if mode & 0o077:
            raise PermissionError(
                f"Env file {env_path} has insecure permissions ({oct(mode)}); "
                f"run `chmod 600 {env_path}` first."
            )

    parsed: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        parsed[key] = _strip_optional_quotes(raw_val)
    return parsed


def merge_secret_env(
    base_env: Mapping[str, str] | None = None,
    *,
    env_file: Path | str | None = None,
    check_permissions: bool = True,
) -> dict[str, str]:
    """Combine environment variables with an optional `chmod 600` `.env` file.

    Explicit non-empty process environment variables take precedence over the
    `.env` file; missing or empty keys fall back to `.env`.
    """
    merged: dict[str, str] = {}
    if env_file is not None:
        merged.update(load_env_file(env_file, check_permissions=check_permissions))
    source = os.environ if base_env is None else base_env
    for key, val in source.items():
        if val != "" or key not in merged:
            merged[key] = val
    return merged


def build_rtmp_url(
    base_url: str,
    stream_key: str,
    *,
    provider: Literal["bilibili", "youtube"],
) -> str:
    """Safely join an RTMP server URL with its stream key.

    Supports both Bilibili query-string keys (`?streamname=live_...&key=...`)
    and path-segment keys (YouTube `xxxx-xxxx-xxxx` or Bilibili `live_...`).
    """
    clean_base = str(base_url or "").strip()
    clean_key = str(stream_key or "").strip()
    if not clean_base:
        raise ValueError(f"Missing RTMP URL for provider={provider!r}")
    if not clean_key:
        raise ValueError(f"Missing stream key for provider={provider!r}")
    if any(ch in clean_base or ch in clean_key for ch in ("\r", "\n", "|")):
        raise ValueError(
            f"Invalid control/delimiter character in RTMP config for {provider!r}"
        )

    parsed = urlsplit(clean_base)
    if parsed.scheme.lower() not in ("rtmp", "rtmps") or not parsed.netloc:
        raise ValueError(
            f"RTMP URL for {provider!r} must start with rtmp:// or rtmps:// "
            f"(got scheme={parsed.scheme!r})"
        )

    if clean_key.startswith("?"):
        if parsed.query:
            return f"{clean_base}&{clean_key[1:]}"
        return f"{clean_base.rstrip('/')}/{clean_key}"

    return f"{clean_base.rstrip('/')}/{clean_key.lstrip('/')}"


def _redact_single_rtmp_url(url: str) -> str:
    """Redact stream key / query secrets from a single `rtmp(s)://` URL."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return REDACTED
    if parts.scheme.lower() not in ("rtmp", "rtmps") or not parts.netloc:
        return REDACTED

    # Split path segments: keep the app prefix (first segment such as `live-bvc`
    # or `live2`) and redact everything after it + any query/fragment.
    segments = [seg for seg in parts.path.split("/") if seg]
    if parts.query:
        app_path = "/" + "/".join(segments) + "/" if segments else "/"
        return f"{parts.scheme}://{parts.netloc}{app_path}{REDACTED}"
    if len(segments) >= 2:
        app_path = "/" + segments[0] + "/"
        return f"{parts.scheme}://{parts.netloc}{app_path}{REDACTED}"
    if len(segments) == 1:
        return f"{parts.scheme}://{parts.netloc}/{REDACTED}"
    return f"{parts.scheme}://{parts.netloc}/{REDACTED}"


_SENSITIVE_QUERY_KEYS = frozenset(
    {"key", "auth_key", "token", "secret", "streamname", "sig", "sign", "pass", "pwd"}
)


def redact_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    """Redact RTMP stream keys and query secrets from URLs, tee specs, or logs."""
    # 1. Structural RTMP URL redaction first (handles both FLV and tee specs).
    result = _RTMP_URL_RE.sub(lambda m: _redact_single_rtmp_url(m.group(1)), str(text))

    # 2. Replace any remaining literal secret strings / sensitive query values.
    for secret in sorted(
        {s.strip() for s in secrets if s and s.strip()}, key=len, reverse=True
    ):
        result = result.replace(secret, REDACTED)
        if "=" in secret:
            for part in secret.lstrip("?").split("&"):
                if "=" in part:
                    k, val = part.split("=", 1)
                    if k.strip().lower() in _SENSITIVE_QUERY_KEYS and len(val) >= 4:
                        result = result.replace(val, REDACTED)
    return result


def redact_command(cmd: Sequence[str], secrets: Sequence[str] = ()) -> list[str]:
    """Return a copy of an argv list with all RTMP stream keys redacted."""
    return [redact_secrets(arg, secrets=secrets) for arg in cmd]


@dataclass(frozen=True)
class StreamTargets:
    """Resolved RTMP destinations and raw secrets (for redaction only)."""

    provider: Provider
    targets: tuple[tuple[Literal["bilibili", "youtube"], str], ...]
    secrets: tuple[str, ...]

    @property
    def is_dual(self) -> bool:
        return len(self.targets) > 1

    def tee_spec(self) -> str:
        return "|".join(f"[f=flv]{url}" for _, url in self.targets)


def resolve_stream_targets(
    provider: Provider,
    env: Mapping[str, str],
) -> StreamTargets:
    """Resolve RTMP push URL(s) from env vars for `bilibili`, `youtube`, or `both`."""
    targets: list[tuple[Literal["bilibili", "youtube"], str]] = []
    secret_values: list[str] = []

    if provider in ("bilibili", "both"):
        bili_url = (env.get("BILIBILI_RTMP_URL") or "").strip()
        bili_key = (env.get("BILIBILI_STREAM_KEY") or "").strip()
        if not bili_url:
            raise ValueError(
                "BILIBILI_RTMP_URL is required for --provider bilibili/both "
                "(e.g. rtmp://live-push.bilivideo.com/live-bvc/)"
            )
        if not bili_key:
            raise ValueError(
                "BILIBILI_STREAM_KEY is required for --provider bilibili/both"
            )
        targets.append(
            ("bilibili", build_rtmp_url(bili_url, bili_key, provider="bilibili"))
        )
        secret_values.append(bili_key)

    if provider in ("youtube", "both"):
        yt_url = (env.get("YOUTUBE_RTMP_URL") or DEFAULT_YOUTUBE_RTMP_URL).strip()
        yt_key = (env.get("YOUTUBE_STREAM_KEY") or "").strip()
        if not yt_key:
            raise ValueError(
                "YOUTUBE_STREAM_KEY is required for --provider youtube/both"
            )
        targets.append(("youtube", build_rtmp_url(yt_url, yt_key, provider="youtube")))
        secret_values.append(yt_key)

    if not targets:
        raise ValueError(f"Unsupported provider: {provider!r}")

    return StreamTargets(
        provider=provider,
        targets=tuple(targets),
        secrets=tuple(secret_values),
    )


def build_ffmpeg_command(
    stream_targets: StreamTargets,
    *,
    fps: float = 15.0,
    output_fps: int = 24,
    gop: int = 48,
    width: int = 1280,
    height: int = 720,
    video_bitrate: str = "2500k",
    maxrate: str = "3000k",
    bufsize: str = "5000k",
    audio_bitrate: str = "128k",
    ffmpeg_bin: str = "ffmpeg",
    loglevel: str = "warning",
) -> list[str]:
    """Build hardware-accelerated VideoToolbox ffmpeg command (FLV or dual tee)."""
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if output_fps <= 0:
        raise ValueError(f"output_fps must be > 0, got {output_fps}")
    if gop <= 0:
        raise ValueError(f"gop must be > 0, got {gop}")

    fps_str = f"{fps:g}"
    scale_filter = (
        f"scale={int(width)}:{int(height)}:force_original_aspect_ratio=decrease,"
        f"pad={int(width)}:{int(height)}:(ow-iw)/2:(oh-ih)/2"
    )

    cmd: list[str] = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        loglevel,
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-framerate",
        fps_str,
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
        scale_filter,
        "-r",
        str(int(output_fps)),
        "-g",
        str(int(gop)),
        "-c:v",
        "h264_videotoolbox",
        "-profile:v",
        "high",
        "-realtime",
        "1",
        "-b:v",
        video_bitrate,
        "-maxrate",
        maxrate,
        "-bufsize",
        bufsize,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        audio_bitrate,
        "-ar",
        "44100",
        "-ac",
        "2",
    ]

    if stream_targets.is_dual:
        cmd.extend(
            [
                "-flags",
                "+global_header",
                "-f",
                "tee",
                stream_targets.tee_spec(),
            ]
        )
    else:
        cmd.extend(["-f", "flv", stream_targets.targets[0][1]])
    return cmd


def make_standby_jpeg(width: int = 1280, height: int = 720, quality: int = 80) -> bytes:
    """Create a dark standby JPEG frame used during startup or Hearthstone restarts."""
    from PIL import Image, ImageDraw

    w = max(64, int(width))
    h = max(64, int(height))
    img = Image.new("RGB", (w, h), color=(14, 16, 22))
    draw = ImageDraw.Draw(img)
    # Subtle minimal geometric standby indicator (no external font dependencies)
    cx, cy = w // 2, h // 2
    box_w, box_h = max(120, w // 6), max(40, h // 12)
    draw.rectangle(
        (cx - box_w, cy - box_h, cx + box_w, cy + box_h),
        outline=(58, 72, 96),
        width=2,
    )
    draw.text(
        (cx - box_w + 18, cy - 6),
        "HEARTHSTONE RL  |  STANDBY",
        fill=(148, 163, 184),
    )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=max(30, min(95, int(quality))))
    return buf.getvalue()


def extract_jpeg_from_response(resp: httpx.Response) -> bytes | None:
    """Decode JPEG bytes from BGExecutor `/frame` (JSON `image_b64` or raw JPEG)."""
    content_type = (resp.headers.get("content-type") or "").lower()
    raw = resp.content
    if not raw:
        return None
    if content_type.startswith("image/jpeg") or raw[:2] == b"\xff\xd8":
        return raw

    data: Any = resp.json()
    if not isinstance(data, dict):
        return None
    b64 = data.get("image_b64")
    if not b64 and isinstance(data.get("data_url"), str):
        _, _, b64 = data["data_url"].partition(",")
    if not isinstance(b64, str) or not b64:
        return None
    decoded = base64.b64decode(b64)
    if decoded[:2] != b"\xff\xd8":
        return None
    return decoded


class FrameGrabber:
    """Background HTTP poller fetching Hearthstone window JPEGs from BGExecutor.

    Holds the last good frame across brief `/frame` hiccups (e.g. Hearthstone
    restarting) and falls back to a dark standby frame if no frame has arrived
    yet or after `standby_after_s` of uninterrupted failures.
    """

    def __init__(
        self,
        *,
        executor_url: str,
        width: int = 1280,
        height: int = 720,
        quality: int = 82,
        fps: float = 15.0,
        token: str | None = None,
        timeout_s: float = 2.0,
        standby_after_s: float = 30.0,
        client: httpx.Client | None = None,
    ):
        self.executor_url = executor_url.rstrip("/")
        self.width = int(width)
        self.height = int(height)
        self.quality = int(quality)
        self.fps = max(1.0, float(fps))
        self.token = (token or "").strip()
        self.timeout_s = max(0.2, float(timeout_s))
        self.standby_after_s = max(0.0, float(standby_after_s))
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=self.timeout_s, trust_env=False)
        self._standby = make_standby_jpeg(self.width, self.height, quality=self.quality)
        self._lock = threading.Lock()
        self._last_good: bytes | None = None
        self._last_good_ts: float = 0.0
        self._consecutive_errors: int = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _headers(self) -> dict[str, str]:
        if not self.token:
            return {}
        return {"Authorization": f"Bearer {self.token}"}

    def fetch_once(self) -> bytes | None:
        """Fetch a single window frame from BGExecutor `/frame`."""
        try:
            resp = self._client.get(
                f"{self.executor_url}/frame",
                params={
                    "width": self.width,
                    "height": self.height,
                    "quality": self.quality,
                },
                headers=self._headers(),
            )
            resp.raise_for_status()
            jpeg = extract_jpeg_from_response(resp)
            if jpeg:
                now = time.monotonic()
                with self._lock:
                    self._last_good = jpeg
                    self._last_good_ts = now
                    if self._consecutive_errors > 0:
                        logger.info(
                            "Recovered /frame capture after %d error(s)",
                            self._consecutive_errors,
                        )
                    self._consecutive_errors = 0
                return jpeg
        except Exception as exc:
            with self._lock:
                self._consecutive_errors += 1
                err_count = self._consecutive_errors
            if err_count in (1, 5, 20) or err_count % 50 == 0:
                logger.warning(
                    "/frame capture hiccup (#%d) from %s: %s: %s (holding frame)",
                    err_count,
                    self.executor_url,
                    type(exc).__name__,
                    exc,
                )
        return None

    def current_frame(self, *, now: float | None = None) -> bytes:
        """Return latest good JPEG frame, or dark standby frame if unavailable/stale."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            if self._last_good is None:
                return self._standby
            if (
                self.standby_after_s > 0.0
                and self._last_good_ts > 0.0
                and (ts - self._last_good_ts) > self.standby_after_s
            ):
                return self._standby
            return self._last_good

    def _run_loop(self) -> None:
        interval = 1.0 / self.fps
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            self.fetch_once()
            # Back off slightly on repeated failures to avoid hammering a dead host
            with self._lock:
                errs = self._consecutive_errors
            wait_s = min(2.0, 0.25 * errs) if errs >= 3 else interval
            elapsed = time.monotonic() - t0
            remaining = wait_s - elapsed
            if remaining > 0:
                self._stop_event.wait(remaining)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="bg-frame-grabber", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._owns_client:
            self._client.close()


def _drain_redacted_stderr(pipe: Any, secrets: Sequence[str]) -> None:
    """Forward ffmpeg stderr lines to logger with stream keys strictly redacted."""
    try:
        for raw_line in iter(pipe.readline, b""):
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            if line:
                logger.warning("ffmpeg: %s", redact_secrets(line, secrets=secrets))
    except Exception:
        pass
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def compute_backoff(
    attempt: int,
    *,
    base_s: float = 2.0,
    max_s: float = 60.0,
) -> float:
    """Compute bounded exponential reconnect backoff in seconds."""
    exp = max(0, int(attempt) - 1)
    return min(float(max_s), float(base_s) * (2.0**exp))


def run_stream_supervisor(
    *,
    cmd: Sequence[str],
    secrets: Sequence[str],
    grabber: FrameGrabber,
    fps: float = 15.0,
    backoff_base_s: float = 2.0,
    backoff_max_s: float = 60.0,
    healthy_reset_s: float = 30.0,
    stop_event: threading.Event | None = None,
) -> int:
    """Run ffmpeg and continuously pipe paced MJPEG frames with auto-reconnect."""
    stop = stop_event or threading.Event()
    interval = 1.0 / max(1.0, float(fps))
    attempt = 0

    grabber.start()
    try:
        # Try one initial fetch before launching ffmpeg so stream starts on live frame
        grabber.fetch_once()
        while not stop.is_set():
            started_at = time.monotonic()
            logger.info(
                "Launching ffmpeg RTMP push: %s",
                shlex.join(redact_command(cmd, secrets=secrets)),
            )
            proc = subprocess.Popen(
                list(cmd),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            stderr_thread = threading.Thread(
                target=_drain_redacted_stderr,
                args=(proc.stderr, secrets),
                name="bg-ffmpeg-stderr",
                daemon=True,
            )
            stderr_thread.start()

            next_tick = time.monotonic()
            try:
                assert proc.stdin is not None
                while not stop.is_set():
                    if proc.poll() is not None:
                        break
                    frame = grabber.current_frame()
                    try:
                        proc.stdin.write(frame)
                        proc.stdin.flush()
                    except (BrokenPipeError, OSError):
                        break
                    next_tick += interval
                    now = time.monotonic()
                    delay = next_tick - now
                    if delay > 0:
                        stop.wait(delay)
                    elif delay < -interval * 3:
                        # Re-anchor clock after any scheduler stall
                        next_tick = now
            finally:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5.0)
                stderr_thread.join(timeout=2.0)

            if stop.is_set():
                break

            lived_s = time.monotonic() - started_at
            if lived_s >= healthy_reset_s:
                attempt = 1
            else:
                attempt += 1
            wait_s = compute_backoff(
                attempt, base_s=backoff_base_s, max_s=backoff_max_s
            )
            logger.warning(
                "ffmpeg exited (code=%s after %.1fs); reconnecting in %.1fs "
                "(attempt %d)",
                proc.returncode,
                lived_s,
                wait_s,
                attempt,
            )
            stop.wait(wait_s)
    finally:
        grabber.stop()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Privacy-safe Hearthstone window-only RTMP live streamer via "
            "BGExecutor /frame + macOS VideoToolbox."
        )
    )
    parser.add_argument(
        "--provider",
        choices=("bilibili", "youtube", "both"),
        default="bilibili",
        help="Streaming destination: bilibili, youtube, or both (ffmpeg tee muxer)",
    )
    parser.add_argument(
        "--executor-url",
        default=os.environ.get("BG_VM_EXECUTOR_URL", DEFAULT_EXECUTOR_URL),
        help=(
            "BGExecutor.app HTTP URL (e.g. http://192.168.64.2:8765 for UTM VM "
            "or http://127.0.0.1:8765 for host)"
        ),
    )
    parser.add_argument(
        "--executor-token",
        default=None,
        help="Optional Bearer token for BGExecutor (defaults to BG_VM_EXECUTOR_TOKEN)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional chmod 600 .env file containing RTMP URL & stream keys",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--quality", type=int, default=82)
    parser.add_argument(
        "--fps",
        type=float,
        default=15.0,
        help="Input MJPEG capture/pipe frame rate (default: 15)",
    )
    parser.add_argument(
        "--output-fps",
        type=int,
        default=24,
        help="Encoded H.264 output frame rate `-r` (default: 24)",
    )
    parser.add_argument(
        "--gop",
        type=int,
        default=48,
        help="Keyframe interval `-g` (default: 48, 2s at 24fps)",
    )
    parser.add_argument("--video-bitrate", default="2500k")
    parser.add_argument("--maxrate", default="3000k")
    parser.add_argument("--bufsize", default="5000k")
    parser.add_argument("--audio-bitrate", default="128k")
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    parser.add_argument("--loglevel", default="warning")
    parser.add_argument(
        "--frame-timeout",
        type=float,
        default=2.0,
        help="HTTP timeout per /frame request in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--standby-after",
        type=float,
        default=30.0,
        help=(
            "Switch from last good frame to dark standby frame after N seconds "
            "of /frame outage (0 = hold last good frame indefinitely)"
        ),
    )
    parser.add_argument("--backoff-base", type=float, default=2.0)
    parser.add_argument("--backoff-max", type=float, default=60.0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate config and print redacted ffmpeg command without streaming",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.width < 64 or args.height < 64:
        parser.error("--width and --height must be >= 64")
    if not (10 <= args.quality <= 95):
        parser.error("--quality must be between 10 and 95")
    if args.fps <= 0 or args.output_fps <= 0 or args.gop <= 0:
        parser.error("--fps, --output-fps, and --gop must be > 0")

    try:
        env = merge_secret_env(env_file=args.env_file)
        targets = resolve_stream_targets(args.provider, env)
        cmd = build_ffmpeg_command(
            targets,
            fps=args.fps,
            output_fps=args.output_fps,
            gop=args.gop,
            width=args.width,
            height=args.height,
            video_bitrate=args.video_bitrate,
            maxrate=args.maxrate,
            bufsize=args.bufsize,
            audio_bitrate=args.audio_bitrate,
            ffmpeg_bin=args.ffmpeg_bin,
            loglevel=args.loglevel,
        )
    except (FileNotFoundError, PermissionError, ValueError) as exc:
        logger.error("Configuration error: %s", exc)
        return 2

    redacted = redact_command(cmd, secrets=targets.secrets)
    if args.dry_run:
        print(shlex.join(redacted))
        return 0

    if shutil.which(args.ffmpeg_bin) is None:
        logger.error(
            "ffmpeg binary %r not found in PATH. Install with: brew install ffmpeg",
            args.ffmpeg_bin,
        )
        return 1

    token = (
        args.executor_token
        if args.executor_token is not None
        else env.get("BG_VM_EXECUTOR_TOKEN", "")
    )
    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; stopping live stream...", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    grabber = FrameGrabber(
        executor_url=args.executor_url,
        width=args.width,
        height=args.height,
        quality=args.quality,
        fps=args.fps,
        token=token,
        timeout_s=args.frame_timeout,
        standby_after_s=args.standby_after,
    )
    return run_stream_supervisor(
        cmd=cmd,
        secrets=targets.secrets,
        grabber=grabber,
        fps=args.fps,
        backoff_base_s=args.backoff_base,
        backoff_max_s=args.backoff_max,
        stop_event=stop_event,
    )


if __name__ == "__main__":
    raise SystemExit(main())
