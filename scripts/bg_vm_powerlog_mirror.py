#!/usr/bin/env python3
"""Host-side SSH daemon mirroring UTM VM Hearthstone Power.log in real time.

Continuously watches the newest `Hearthstone_<timestamp>/Power.log` inside a
macOS UTM VM (e.g. `x@192.168.64.2:/Applications/Hearthstone/Logs`) and streams
it into `<local-logs-dir>/<Hearthstone_timestamp>/Power.log`, preserving the
exact subdirectory layout expected by `discover_default_power_log()` and
`PowerLogTailer`.

Features:
  - Automatic detection of newer `Hearthstone_<timestamp>/Power.log` directories
    when Hearthstone restarts inside the VM, switching seamlessly.
  - Byte-exact resume (`tail -c +<local_size+1> -f`) after transient SSH drops
    so no Power.log lines are duplicated or lost.
  - Immediate flush on every received chunk for low-latency Battlegrounds RL.
  - Exponential-backoff SSH reconnect and clean SIGINT/SIGTERM shutdown.

Example:
  ./scripts/bg_vm_powerlog_mirror.py \
      --ssh-target x@192.168.64.2 \
      --remote-logs-dir /Applications/Hearthstone/Logs \
      --local-logs-dir /Volumes/workspace/bg-rl-live/vm-logs
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import posixpath
import re
import select
import shlex
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("bg_vm_powerlog_mirror")

DEFAULT_SSH_TARGET = "x@192.168.64.2"
DEFAULT_REMOTE_LOGS_DIR = "/Applications/Hearthstone/Logs"
DEFAULT_LOCAL_LOGS_DIR = Path("/Volumes/workspace/bg-rl-live/vm-logs")

_HS_DIR_RE = re.compile(r"^Hearthstone_(?P<ts>[0-9_.-]+)$")
_SAFE_SUBDIR_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class RemotePowerLogEntry:
    """Metadata for a discovered `Power.log` inside the remote VM."""

    remote_path: str
    subdir_name: str | None
    mtime: float
    size_bytes: int


def parse_hearthstone_dir_timestamp(name: str) -> tuple[int, ...]:
    """Parse numeric timestamp components from `Hearthstone_YYYY_MM_DD_HH_MM_SS`."""
    match = _HS_DIR_RE.match(name.strip())
    if not match:
        return ()
    parts = [int(tok) for tok in re.findall(r"\d+", match.group("ts"))]
    return tuple(parts)


def select_newest_hearthstone_dir(dir_names: Sequence[str]) -> str | None:
    """Return the newest valid `Hearthstone_*` directory name from a list."""
    valid: list[str] = []
    for raw in dir_names:
        name = raw.strip().rstrip("/")
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            continue
        if not name.startswith("Hearthstone_"):
            continue
        if not _SAFE_SUBDIR_RE.fullmatch(name):
            continue
        valid.append(name)
    if not valid:
        return None
    valid.sort(
        key=lambda n: (parse_hearthstone_dir_timestamp(n), n),
        reverse=True,
    )
    return valid[0]


def build_remote_probe_command(remote_logs_dir: str) -> str:
    """Build a zsh/sh-safe remote command listing candidate Power.log files.

    Uses `find` (no shell glob expansion) so missing directories or zero matches
    always return empty stdout with exit code 0 on zsh, bash, and POSIX sh.
    Outputs one line per discovered file: `<mtime_epoch> <size_bytes> <full_path>`.
    """
    quoted_dir = shlex.quote(remote_logs_dir.rstrip("/") or "/")
    return (
        f"REMOTE_DIR={quoted_dir}; "
        '[ -d "$REMOTE_DIR" ] || exit 0; '
        'find "$REMOTE_DIR" -maxdepth 2 -name Power.log -type f 2>/dev/null '
        "| while IFS= read -r f; do "
        "stat -f '%m %z %N' \"$f\" 2>/dev/null "
        "|| stat -c '%Y %s %n' \"$f\" 2>/dev/null; "
        "done; "
        "exit 0"
    )


def build_remote_tail_command(remote_path: str, start_byte: int = 1) -> str:
    """Build a remote `tail -c +<start_byte> -f` command for streaming bytes."""
    offset = max(1, int(start_byte))
    return f"tail -c +{offset} -f {shlex.quote(remote_path)}"


def parse_remote_probe_output(
    stdout: str,
    remote_logs_dir: str,
) -> list[RemotePowerLogEntry]:
    """Parse `<mtime> <size> <path>` probe output into validated entries."""
    norm_base = posixpath.normpath(remote_logs_dir.strip() or "/")
    entries: list[RemotePowerLogEntry] = []
    seen: set[str] = set()

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(" ", 2)
        if len(parts) != 3:
            continue
        mtime_raw, size_raw, raw_path = parts
        try:
            mtime = float(mtime_raw)
            size_bytes = max(0, int(size_raw))
        except ValueError:
            continue

        norm_path = posixpath.normpath(raw_path.strip())
        if posixpath.basename(norm_path) != "Power.log":
            continue
        if norm_path in seen:
            continue

        try:
            rel = posixpath.relpath(norm_path, norm_base)
        except ValueError:
            continue
        if rel.startswith("..") or posixpath.isabs(rel):
            continue

        rel_parts = rel.split("/")
        if len(rel_parts) == 1 and rel_parts[0] == "Power.log":
            subdir_name: str | None = None
        elif len(rel_parts) == 2 and rel_parts[1] == "Power.log":
            cand_dir = rel_parts[0]
            if not _SAFE_SUBDIR_RE.fullmatch(cand_dir) or cand_dir in (".", ".."):
                continue
            subdir_name = cand_dir
        else:
            continue

        seen.add(norm_path)
        entries.append(
            RemotePowerLogEntry(
                remote_path=norm_path,
                subdir_name=subdir_name,
                mtime=mtime,
                size_bytes=size_bytes,
            )
        )
    return entries


def select_newest_remote_power_log(
    entries: Sequence[RemotePowerLogEntry],
) -> RemotePowerLogEntry | None:
    """Select the newest remote Power.log entry by mtime, timestamp dir, then name."""
    if not entries:
        return None
    ranked = sorted(
        entries,
        key=lambda e: (
            e.mtime,
            parse_hearthstone_dir_timestamp(e.subdir_name or ""),
            e.subdir_name or "",
            e.remote_path,
        ),
        reverse=True,
    )
    return ranked[0]


def local_mirror_path_for(
    local_logs_dir: Path | str,
    entry: RemotePowerLogEntry,
) -> Path:
    """Resolve the local mirror path preserving `<Hearthstone_timestamp>/Power.log`."""
    base = Path(local_logs_dir).expanduser().resolve()
    if entry.subdir_name is None:
        target = (base / "Power.log").resolve()
    else:
        if (
            "/" in entry.subdir_name
            or "\\" in entry.subdir_name
            or entry.subdir_name in (".", "..")
            or not _SAFE_SUBDIR_RE.fullmatch(entry.subdir_name)
        ):
            raise ValueError(
                f"Unsafe Hearthstone log subdirectory: {entry.subdir_name!r}"
            )
        target = (base / entry.subdir_name / "Power.log").resolve()

    if base not in target.parents:
        raise ValueError(f"Resolved mirror path escapes local_logs_dir: {target}")
    return target


def compute_resume_offset(local_path: Path, remote_size: int) -> tuple[int, bool]:
    """Compute 1-indexed byte offset for `tail -c +N` and whether to truncate local.

    Returns `(start_byte, should_truncate)`:
      - New local file -> `(1, False)`
      - Existing local file <= remote_size -> `(local_size + 1, False)` (resume)
      - Existing local file > remote_size -> `(1, True)` (remote file recreated)
    """
    if not local_path.is_file():
        return 1, False
    local_size = local_path.stat().st_size
    if local_size <= max(0, int(remote_size)):
        return local_size + 1, False
    return 1, True


def compute_backoff(attempt: int, *, base_s: float = 1.0, max_s: float = 30.0) -> float:
    exp = max(0, int(attempt) - 1)
    return min(float(max_s), float(base_s) * (2.0**exp))


def _default_control_path(ssh_target: str) -> str:
    digest = hashlib.sha256(ssh_target.encode("utf-8")).hexdigest()[:12]
    return str(Path(tempfile.gettempdir()) / f"bg-powerlog-ssh-{digest}.sock")


def build_ssh_base_cmd(
    *,
    ssh_target: str,
    ssh_bin: str = "ssh",
    port: int | None = None,
    identity_file: Path | str | None = None,
    connect_timeout_s: int = 5,
    control_path: str | None = None,
    extra_ssh_opts: Sequence[str] = (),
) -> list[str]:
    """Build resilient non-interactive SSH base command."""
    cmd: list[str] = [
        ssh_bin,
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={max(1, int(connect_timeout_s))}",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
    ]
    if control_path:
        cmd.extend(
            [
                "-o",
                "ControlMaster=auto",
                "-o",
                "ControlPersist=60",
                "-o",
                f"ControlPath={control_path}",
            ]
        )
    if port is not None:
        cmd.extend(["-p", str(int(port))])
    if identity_file is not None:
        cmd.extend(["-i", str(Path(identity_file).expanduser())])
    for opt in extra_ssh_opts:
        cmd.extend(["-o", opt])
    cmd.append(ssh_target)
    return cmd


class PowerLogMirrorDaemon:
    """Real-time SSH Power.log mirror daemon with automatic rotation & reconnect."""

    def __init__(
        self,
        *,
        ssh_target: str = DEFAULT_SSH_TARGET,
        remote_logs_dir: str = DEFAULT_REMOTE_LOGS_DIR,
        local_logs_dir: Path | str = DEFAULT_LOCAL_LOGS_DIR,
        scan_interval_s: float = 5.0,
        connect_timeout_s: int = 5,
        backoff_base_s: float = 1.0,
        backoff_max_s: float = 30.0,
        healthy_reset_s: float = 30.0,
        ssh_bin: str = "ssh",
        port: int | None = None,
        identity_file: Path | str | None = None,
        use_control_master: bool = True,
        extra_ssh_opts: Sequence[str] = (),
    ):
        self.ssh_target = ssh_target
        self.remote_logs_dir = remote_logs_dir.rstrip("/") or "/"
        self.local_logs_dir = Path(local_logs_dir).expanduser().resolve()
        self.scan_interval_s = max(0.5, float(scan_interval_s))
        self.connect_timeout_s = max(1, int(connect_timeout_s))
        self.backoff_base_s = max(0.2, float(backoff_base_s))
        self.backoff_max_s = max(self.backoff_base_s, float(backoff_max_s))
        self.healthy_reset_s = max(1.0, float(healthy_reset_s))
        self.ssh_bin = ssh_bin
        self.port = port
        self.identity_file = identity_file
        self.control_path = (
            _default_control_path(ssh_target) if use_control_master else None
        )
        self.extra_ssh_opts = tuple(extra_ssh_opts)

    def _ssh_cmd(self, remote_command: str) -> list[str]:
        return [
            *build_ssh_base_cmd(
                ssh_target=self.ssh_target,
                ssh_bin=self.ssh_bin,
                port=self.port,
                identity_file=self.identity_file,
                connect_timeout_s=self.connect_timeout_s,
                control_path=self.control_path,
                extra_ssh_opts=self.extra_ssh_opts,
            ),
            remote_command,
        ]

    def probe_newest(self) -> RemotePowerLogEntry | None:
        """Query the VM over SSH and return the newest remote Power.log entry."""
        cmd = self._ssh_cmd(build_remote_probe_command(self.remote_logs_dir))
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.connect_timeout_s + 5,
            check=False,
        )
        if res.returncode != 0:
            err = (res.stderr or "").strip()
            raise RuntimeError(
                f"SSH probe failed (exit={res.returncode}): {err or 'unknown error'}"
            )
        entries = parse_remote_probe_output(res.stdout, self.remote_logs_dir)
        return select_newest_remote_power_log(entries)

    def _mirror_single_entry(
        self,
        entry: RemotePowerLogEntry,
        *,
        stop_event: threading.Event,
    ) -> tuple[str, float]:
        """Stream one remote Power.log until rotation, SSH drop, or stop_event.

        Returns `(reason, lived_seconds)` where reason is one of:
        `"stopped"`, `"rotated"`, `"eof"`.
        """
        local_path = local_mirror_path_for(self.local_logs_dir, entry)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        start_byte, should_truncate = compute_resume_offset(
            local_path, entry.size_bytes
        )
        open_mode = "wb" if should_truncate else "ab"
        if should_truncate:
            logger.info(
                "Remote Power.log shrank (%d < local); resetting %s",
                entry.size_bytes,
                local_path,
            )

        tail_cmd = self._ssh_cmd(
            build_remote_tail_command(entry.remote_path, start_byte=start_byte)
        )
        logger.info(
            "Mirroring %s:%s (from byte %d) -> %s",
            self.ssh_target,
            entry.remote_path,
            start_byte,
            local_path,
        )

        started_at = time.monotonic()
        next_scan_at = started_at + self.scan_interval_s
        proc = subprocess.Popen(
            tail_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        reason = "eof"
        try:
            assert proc.stdout is not None
            stdout_fd = proc.stdout.fileno()
            with local_path.open(open_mode) as fh:
                while not stop_event.is_set():
                    ready, _, _ = select.select([stdout_fd], [], [], 0.25)
                    if ready:
                        chunk = os.read(stdout_fd, 65536)
                        if not chunk:
                            reason = "eof"
                            break
                        fh.write(chunk)
                        fh.flush()
                    elif proc.poll() is not None:
                        reason = "eof"
                        break

                    now = time.monotonic()
                    if now >= next_scan_at:
                        next_scan_at = now + self.scan_interval_s
                        try:
                            latest = self.probe_newest()
                        except Exception as exc:
                            logger.warning(
                                "Periodic remote log scan failed: %s: %s",
                                type(exc).__name__,
                                exc,
                            )
                            latest = None
                        if (
                            latest is not None
                            and latest.remote_path != entry.remote_path
                        ):
                            logger.info(
                                "Detected newer VM Power.log: %s -> %s; switching",
                                entry.remote_path,
                                latest.remote_path,
                            )
                            reason = "rotated"
                            break
                if stop_event.is_set():
                    reason = "stopped"
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
            if proc.stderr is not None and reason == "eof":
                try:
                    err_text = (
                        proc.stderr.read().decode("utf-8", errors="replace").strip()
                    )
                    if err_text:
                        logger.warning("SSH tail stderr: %s", err_text)
                except Exception:
                    pass
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

        return reason, time.monotonic() - started_at

    def run_forever(self, stop_event: threading.Event | None = None) -> int:
        """Main supervisor loop with rotation detection and exponential backoff."""
        stop = stop_event or threading.Event()
        self.local_logs_dir.mkdir(parents=True, exist_ok=True)
        attempt = 0
        logged_waiting = False

        while not stop.is_set():
            try:
                newest = self.probe_newest()
            except Exception as exc:
                attempt += 1
                wait_s = compute_backoff(
                    attempt, base_s=self.backoff_base_s, max_s=self.backoff_max_s
                )
                logger.warning(
                    "SSH probe error (attempt %d): %s; retrying in %.1fs",
                    attempt,
                    exc,
                    wait_s,
                )
                stop.wait(wait_s)
                continue

            if newest is None:
                if not logged_waiting:
                    logger.info(
                        "No Power.log found yet under %s:%s; polling cleanly every "
                        "%.1fs until Match 1 creates Power.log",
                        self.ssh_target,
                        self.remote_logs_dir,
                        self.scan_interval_s,
                    )
                    logged_waiting = True
                attempt = 0
                stop.wait(self.scan_interval_s)
                continue

            logged_waiting = False

            reason, lived_s = self._mirror_single_entry(newest, stop_event=stop)
            if reason == "stopped" or stop.is_set():
                break
            if reason == "rotated":
                attempt = 0
                continue

            # Transient SSH drop or remote tail exit
            attempt = 1 if lived_s >= self.healthy_reset_s else attempt + 1
            wait_s = compute_backoff(
                attempt, base_s=self.backoff_base_s, max_s=self.backoff_max_s
            )
            logger.warning(
                "SSH tail stream ended after %.1fs; reconnecting in %.1fs (attempt %d)",
                lived_s,
                wait_s,
                attempt,
            )
            stop.wait(wait_s)
        return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Mirror the newest Hearthstone Power.log from a macOS UTM VM over SSH "
            "into a local directory compatible with PowerLogTailer."
        )
    )
    parser.add_argument(
        "--ssh-target",
        default=DEFAULT_SSH_TARGET,
        help=f"SSH user@host target (default: {DEFAULT_SSH_TARGET})",
    )
    parser.add_argument(
        "--remote-logs-dir",
        default=DEFAULT_REMOTE_LOGS_DIR,
        help=f"Remote Hearthstone Logs dir (default: {DEFAULT_REMOTE_LOGS_DIR})",
    )
    parser.add_argument(
        "--local-logs-dir",
        type=Path,
        default=DEFAULT_LOCAL_LOGS_DIR,
        help=f"Local mirror directory (default: {DEFAULT_LOCAL_LOGS_DIR})",
    )
    parser.add_argument(
        "--scan-interval",
        type=float,
        default=5.0,
        help="Seconds between remote checks for a newer Hearthstone_* directory",
    )
    parser.add_argument("--connect-timeout", type=int, default=5)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--identity-file", type=Path, default=None)
    parser.add_argument("--ssh-bin", default="ssh")
    parser.add_argument(
        "--no-control-master",
        action="store_true",
        default=False,
        help="Disable SSH ControlMaster multiplexing",
    )
    parser.add_argument(
        "--ssh-opt",
        action="append",
        default=[],
        help="Additional `-o` option(s) forwarded to ssh",
    )
    parser.add_argument("--backoff-base", type=float, default=1.0)
    parser.add_argument("--backoff-max", type=float, default=30.0)
    parser.add_argument(
        "--once",
        action="store_true",
        default=False,
        help="Probe newest remote Power.log once, print resolved mapping, and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print SSH probe command without connecting",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    daemon = PowerLogMirrorDaemon(
        ssh_target=args.ssh_target,
        remote_logs_dir=args.remote_logs_dir,
        local_logs_dir=args.local_logs_dir,
        scan_interval_s=args.scan_interval,
        connect_timeout_s=args.connect_timeout,
        backoff_base_s=args.backoff_base,
        backoff_max_s=args.backoff_max,
        ssh_bin=args.ssh_bin,
        port=args.port,
        identity_file=args.identity_file,
        use_control_master=not args.no_control_master,
        extra_ssh_opts=args.ssh_opt,
    )

    if args.dry_run:
        probe_cmd = daemon._ssh_cmd(build_remote_probe_command(daemon.remote_logs_dir))
        print(shlex.join(probe_cmd))
        return 0

    if args.once:
        try:
            newest = daemon.probe_newest()
        except Exception as exc:
            logger.error("Probe failed: %s", exc)
            return 1
        if newest is None:
            logger.info(
                "No Power.log found under %s:%s",
                daemon.ssh_target,
                daemon.remote_logs_dir,
            )
            return 0
        local_path = local_mirror_path_for(daemon.local_logs_dir, newest)
        print(f"{daemon.ssh_target}:{newest.remote_path} -> {local_path}")
        return 0

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; stopping Power.log mirror...", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    return daemon.run_forever(stop_event=stop_event)


if __name__ == "__main__":
    raise SystemExit(main())
