from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.bg_vm_powerlog_mirror import (
    PowerLogMirrorDaemon,
    RemotePowerLogEntry,
    build_remote_probe_command,
    build_remote_tail_command,
    build_ssh_base_cmd,
    compute_backoff,
    compute_resume_offset,
    local_mirror_path_for,
    main,
    parse_hearthstone_dir_timestamp,
    parse_remote_probe_output,
    select_newest_hearthstone_dir,
    select_newest_remote_power_log,
)
from skydive.power_log import PowerLogTailer, discover_latest_power_log

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REMOTE_SHELL = shutil.which("zsh") or "/bin/sh"
REMOTE_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"
SHELLS = [s for s in ("zsh", "bash", "sh", "dash") if shutil.which(s)]
OLD_DIR = "Hearthstone_2026_12_19_14_00_00"
NEW_DIR = "Hearthstone_2026_12_19_17_05_00"
REFUSED = "ssh: connect to host 192.168.64.2 port 22: Connection refused"
LOGGER = "bg_vm_powerlog_mirror"

FAKE_SSH = """\
import json, os, sys
work = {work!r}
with open(os.path.join(work, 'calls.jsonl'), 'a') as fh:
    fh.write(json.dumps(sys.argv[1:]) + '\\n')
mode_file = os.path.join(work, 'mode')
mode = open(mode_file).read().strip() if os.path.exists(mode_file) else 'run'
command = sys.argv[-1]
if mode == 'refuse' or (mode == 'refuse-tail' and command.startswith('tail ')):
    sys.stderr.write({refused!r} + '\\n')
    sys.exit(255)
if mode == 'silent-fail':
    sys.exit(1)
if mode == 'no-follow' and command.startswith('tail '):
    command = command.replace(' -f ', ' ', 1)
env = dict(os.environ, PATH={remote_path!r})
os.execve({shell!r}, [{shell!r}, '-c', command], env)
"""


def entry(path, subdir, mtime=1.0, size=2):
    return RemotePowerLogEntry(
        remote_path=path, subdir_name=subdir, mtime=mtime, size_bytes=size
    )


def wait_for(predicate, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def write_remote_log(logs_dir: Path, subdir: str | None, text: str, mtime: float):
    folder = logs_dir / subdir if subdir else logs_dir
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "Power.log"
    path.write_text(text, encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


def read_or_none(path: Path):
    return path.read_text(encoding="utf-8") if path.is_file() else None


def messages(caplog, needle):
    return [r.getMessage() for r in caplog.records if needle in r.getMessage()]


@pytest.fixture
def fake_ssh(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    work = tmp_path / "ssh-work"
    work.mkdir()
    path = bin_dir / "ssh"
    path.write_text(
        f"#!{sys.executable}\n"
        + FAKE_SSH.format(
            work=str(work),
            refused=REFUSED,
            remote_path=REMOTE_PATH,
            shell=REMOTE_SHELL,
        ),
        encoding="utf-8",
    )
    path.chmod(0o755)

    def calls():
        log = work / "calls.jsonl"
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]

    def set_mode(mode):
        (work / "mode").write_text(mode, encoding="utf-8")

    return SimpleNamespace(bin=bin_dir, path=path, calls=calls, set_mode=set_mode)


@pytest.fixture
def vm(tmp_path, fake_ssh):
    remote = tmp_path / "remote logs"
    remote.mkdir()
    mirror = tmp_path / "mirror"

    def daemon(**overrides):
        settings = {
            "ssh_target": "x@vm",
            "remote_logs_dir": str(remote),
            "local_logs_dir": mirror,
            "ssh_bin": str(fake_ssh.path),
            "use_control_master": False,
            "scan_interval_s": 0.5,
            "backoff_base_s": 0.2,
            **overrides,
        }
        return PowerLogMirrorDaemon(**settings)

    return SimpleNamespace(remote=remote, mirror=mirror, ssh=fake_ssh, daemon=daemon)


@contextmanager
def running(daemon):
    stop = threading.Event()
    result = {}
    thread = threading.Thread(
        target=lambda: result.update(rc=daemon.run_forever(stop_event=stop)),
        daemon=True,
    )
    thread.start()
    try:
        yield stop
    finally:
        stop.set()
        thread.join(timeout=20)
    assert not thread.is_alive()
    assert result == {"rc": 0}


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            "1700000100 4096 /L/Hearthstone_A/Power.log",
            [entry("/L/Hearthstone_A/Power.log", "Hearthstone_A", 1700000100.0, 4096)],
        ),
        ("12.5 7 /L/Power.log", [entry("/L/Power.log", None, 12.5, 7)]),
        ("1 -5 /L/H/Power.log", [entry("/L/H/Power.log", "H", 1.0, 0)]),
        ("1 2 /L/./H/../H/Power.log", [entry("/L/H/Power.log", "H")]),
        ("  1 2 /L/H/Power.log  ", [entry("/L/H/Power.log", "H")]),
        ("1 2 /L/../etc/Power.log", []),
        ("1 2 /other/H/Power.log", []),
        ("1 2 /L/H/Zone.log", []),
        ("1 2 /L/a/b/Power.log", []),
        ("1 2 /L/bad dir/Power.log", []),
        ("1 2 /L/a$b/Power.log", []),
        ("x 2 /L/H/Power.log", []),
        ("1 y /L/H/Power.log", []),
        ("1 2", []),
        ("", []),
    ],
)
def test_probe_output_keeps_only_power_logs_inside_the_logs_dir(line, expected):
    assert parse_remote_probe_output(line, "/L") == expected


@pytest.mark.parametrize(
    ("base", "line", "expected"),
    [
        ("/L/", "1 2 /L/H/Power.log", [entry("/L/H/Power.log", "H")]),
        ("", "1 2 /Power.log", [entry("/Power.log", None)]),
        ("  ", "1 2 /H/Power.log", [entry("/H/Power.log", "H")]),
    ],
)
def test_probe_output_normalizes_the_logs_dir(base, line, expected):
    assert parse_remote_probe_output(line, base) == expected


def test_probe_output_skips_duplicates_and_keeps_listing_order():
    stdout = "\n".join(
        [
            "3 30 /L/B/Power.log",
            "",
            "1 10 /L/A/Power.log",
            "9 90 /L/B/../B/Power.log",
            "2 20 /L/Power.log",
        ]
    )
    assert parse_remote_probe_output(stdout, "/L") == [
        entry("/L/B/Power.log", "B", 3.0, 30),
        entry("/L/A/Power.log", "A", 1.0, 10),
        entry("/L/Power.log", None, 2.0, 20),
    ]


@pytest.mark.parametrize("shell", SHELLS)
def test_probe_command_lists_power_logs_in_a_real_shell(tmp_path, shell):
    logs = tmp_path / "Hearthstone Logs it's"
    top = write_remote_log(logs, None, "top\n", 1700000000)
    old = write_remote_log(logs, OLD_DIR, "old game\n", 1700000100)
    new = write_remote_log(logs, NEW_DIR, "CREATE_GAME\nmore\n", 1700000500)
    (logs / NEW_DIR / "Zone.log").write_text("zone\n", encoding="utf-8")
    write_remote_log(logs / "a", "b", "too deep\n", 1700000900)
    result = subprocess.run(
        [shell, "-c", build_remote_probe_command(f"{logs}/")],
        capture_output=True,
        text=True,
        env={"PATH": REMOTE_PATH},
        check=False,
    )
    assert (result.returncode, result.stderr) == (0, "")
    entries = parse_remote_probe_output(result.stdout, str(logs))
    assert sorted(entries, key=lambda e: e.mtime) == [
        entry(str(top), None, 1700000000.0, 4),
        entry(str(old), OLD_DIR, 1700000100.0, 9),
        entry(str(new), NEW_DIR, 1700000500.0, 17),
    ]
    assert select_newest_remote_power_log(entries) == entry(
        str(new), NEW_DIR, 1700000500.0, 17
    )


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("layout", ["missing", "empty", "only_dirs", "is_a_file"])
def test_probe_command_is_silent_without_power_logs(tmp_path, shell, layout):
    logs = tmp_path / "Logs"
    if layout == "empty":
        logs.mkdir()
    elif layout == "only_dirs":
        (logs / "Hearthstone_2026_12_19_22_00_00").mkdir(parents=True)
    elif layout == "is_a_file":
        logs.write_text("not a dir", encoding="utf-8")
    result = subprocess.run(
        [shell, "-c", build_remote_probe_command(str(logs))],
        capture_output=True,
        text=True,
        env={"PATH": REMOTE_PATH},
        check=False,
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert parse_remote_probe_output(result.stdout, str(logs)) == []


@pytest.mark.parametrize(
    ("entries", "newest"),
    [
        ([], None),
        (
            [entry("/L/A/Power.log", "A", 5.0), entry("/L/B/Power.log", "B", 9.0)],
            entry("/L/B/Power.log", "B", 9.0),
        ),
        (
            [
                entry(f"/L/{OLD_DIR}/Power.log", OLD_DIR, 500.0),
                entry(f"/L/{NEW_DIR}/Power.log", NEW_DIR, 500.0),
                entry("/L/Hearthstone_2026_12_19_16_30_00/Power.log", None, 500.0),
            ],
            entry(f"/L/{NEW_DIR}/Power.log", NEW_DIR, 500.0),
        ),
        (
            [
                entry("/L/Power.log", None, 7.0),
                entry("/L/Hearthstone_2026_1_2/Power.log", "Hearthstone_2026_1_2", 7.0),
            ],
            entry("/L/Hearthstone_2026_1_2/Power.log", "Hearthstone_2026_1_2", 7.0),
        ),
    ],
    ids=["empty", "latest_mtime", "mtime_tie_by_dir_timestamp", "named_beats_top"],
)
def test_newest_remote_power_log_ranks_by_mtime_then_dir_timestamp(entries, newest):
    assert select_newest_remote_power_log(entries) == newest


@pytest.mark.parametrize(
    ("names", "newest"),
    [
        (
            [
                "Hearthstone_2026_12_19_09_00_00",
                "../Hearthstone_2099_01_01_00_00_00",
                "Hearthstone_2026_12_19_18_15_22",
                "OtherDir",
            ],
            "Hearthstone_2026_12_19_18_15_22",
        ),
        (["Hearthstone_2026_12_9", "Hearthstone_2026_12_10"], "Hearthstone_2026_12_10"),
        ([" Hearthstone_2026_01_01/ ", "Hearthstone_2025"], "Hearthstone_2026_01_01"),
        (["Hearthstone_", "Hearthstone_2026_01_01"], "Hearthstone_2026_01_01"),
        (
            ["Hearthstone_2099 x", "Hearthstone_2099\\x", "Hearthstone_1"],
            "Hearthstone_1",
        ),
        (["OtherDir", ".", "..", "", "/"], None),
        ([], None),
    ],
)
def test_newest_hearthstone_dir_picks_the_latest_safe_timestamp(names, newest):
    assert select_newest_hearthstone_dir(names) == newest


@pytest.mark.parametrize(
    ("name", "timestamp"),
    [
        ("Hearthstone_2026_12_19_18_15_22", (2026, 12, 19, 18, 15, 22)),
        (" Hearthstone_2026-01-02 ", (2026, 1, 2)),
        ("Hearthstone_2026.01", (2026, 1)),
        ("Hearthstone_", ()),
        ("Hearthstone_abc", ()),
        ("Other_2026_01_01", ()),
        ("", ()),
    ],
)
def test_hearthstone_dir_timestamp_parses_numeric_parts(name, timestamp):
    assert parse_hearthstone_dir_timestamp(name) == timestamp


def test_mirror_path_maps_entries_under_the_local_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    base = tmp_path.resolve() / "vm-logs"
    assert local_mirror_path_for("~/vm-logs", entry("/r/Power.log", NEW_DIR)) == (
        base / NEW_DIR / "Power.log"
    )
    assert local_mirror_path_for(tmp_path / "vm-logs", entry("/r/Power.log", None)) == (
        base / "Power.log"
    )
    assert not base.exists()


@pytest.mark.parametrize("subdir", ["../escape", "a/b", "a\\b", ".", "..", "a b", ""])
def test_mirror_path_rejects_unsafe_subdirs(tmp_path, subdir):
    with pytest.raises(ValueError, match="Unsafe Hearthstone log subdirectory"):
        local_mirror_path_for(tmp_path, entry("/tmp/Power.log", subdir))


def test_mirror_path_rejects_symlinks_that_escape_the_local_dir(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    base = tmp_path / "vm-logs"
    base.mkdir()
    (base / NEW_DIR).symlink_to(outside)
    with pytest.raises(ValueError, match="escapes local_logs_dir"):
        local_mirror_path_for(base, entry("/r/Power.log", NEW_DIR))


@pytest.mark.parametrize(
    ("local", "remote_size", "offset"),
    [
        (None, 2048, (1, False)),
        ("", 0, (1, False)),
        ("CREATE_GAME\n", 2048, (13, False)),
        ("CREATE_GAME\n", 12, (13, False)),
        ("CREATE_GAME\n", 2, (1, True)),
        ("CREATE_GAME\n", -1, (1, True)),
        ("", -1, (1, False)),
    ],
)
def test_resume_offset_appends_after_local_bytes_or_resets(
    tmp_path, local, remote_size, offset
):
    path = tmp_path / "Power.log"
    if local is not None:
        path.write_text(local, encoding="utf-8")
    assert compute_resume_offset(path, remote_size=remote_size) == offset


def test_resume_offset_restarts_when_the_local_path_is_not_a_file(tmp_path):
    assert compute_resume_offset(tmp_path, remote_size=10) == (1, False)


@pytest.mark.parametrize(
    ("attempt", "kwargs", "delay"),
    [
        (-3, {}, 1.0),
        (0, {}, 1.0),
        (1, {}, 1.0),
        (2, {}, 2.0),
        (3, {}, 4.0),
        (5, {}, 16.0),
        (6, {}, 30.0),
        (50, {}, 30.0),
        (3, {"base_s": 0.5}, 2.0),
        (4, {"base_s": 0.5, "max_s": 1.5}, 1.5),
    ],
)
def test_backoff_doubles_from_the_base_up_to_the_cap(attempt, kwargs, delay):
    assert compute_backoff(attempt, **kwargs) == delay


@pytest.mark.parametrize(
    ("path", "start", "command"),
    [
        ("/L/H/Power.log", 1, "tail -c +1 -f /L/H/Power.log"),
        ("/L/H/Power.log", 13, "tail -c +13 -f /L/H/Power.log"),
        ("/L/H/Power.log", 0, "tail -c +1 -f /L/H/Power.log"),
        ("/L/H/Power.log", -7, "tail -c +1 -f /L/H/Power.log"),
        ("/L/my logs/Power.log", 5, "tail -c +5 -f '/L/my logs/Power.log'"),
    ],
)
def test_tail_command_follows_from_a_clamped_byte_offset(path, start, command):
    assert build_remote_tail_command(path, start_byte=start) == command


def test_tail_command_defaults_to_the_first_byte():
    assert build_remote_tail_command("/L/Power.log") == "tail -c +1 -f /L/Power.log"


KEEPALIVE = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=5",
    "-o",
    "ServerAliveInterval=10",
    "-o",
    "ServerAliveCountMax=3",
]


def test_ssh_command_runs_in_batch_mode_with_keepalives():
    assert build_ssh_base_cmd(ssh_target="x@vm") == ["ssh", *KEEPALIVE, "x@vm"]


def test_ssh_command_appends_every_option_before_the_target(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    cmd = build_ssh_base_cmd(
        ssh_target="me@10.0.0.2",
        ssh_bin="/opt/ssh",
        port=2222,
        identity_file="~/.ssh/id_vm",
        connect_timeout_s=0,
        control_path="/run/ctl.sock",
        extra_ssh_opts=["StrictHostKeyChecking=no", "LogLevel=ERROR"],
    )
    assert cmd == [
        "/opt/ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=1",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ControlMaster=auto",
        "-o",
        "ControlPersist=60",
        "-o",
        "ControlPath=/run/ctl.sock",
        "-p",
        "2222",
        "-i",
        f"{tmp_path}/.ssh/id_vm",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "LogLevel=ERROR",
        "me@10.0.0.2",
    ]


@pytest.mark.parametrize(
    ("kwargs", "attribute", "value"),
    [
        ({"scan_interval_s": 0.01}, "scan_interval_s", 0.5),
        ({"scan_interval_s": 2}, "scan_interval_s", 2.0),
        ({"connect_timeout_s": -4}, "connect_timeout_s", 1),
        ({"backoff_base_s": 0.0}, "backoff_base_s", 0.2),
        ({"backoff_base_s": 3.0, "backoff_max_s": 1.0}, "backoff_max_s", 3.0),
        ({"healthy_reset_s": 0.1}, "healthy_reset_s", 1.0),
        ({"remote_logs_dir": "/L/"}, "remote_logs_dir", "/L"),
        ({"remote_logs_dir": "/"}, "remote_logs_dir", "/"),
        ({"use_control_master": False}, "control_path", None),
    ],
)
def test_daemon_clamps_its_settings(tmp_path, kwargs, attribute, value):
    daemon = PowerLogMirrorDaemon(local_logs_dir=tmp_path, **kwargs)
    assert getattr(daemon, attribute) == value


def test_daemon_control_path_is_a_per_target_socket_in_the_temp_dir(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    paths = [
        PowerLogMirrorDaemon(ssh_target=t, local_logs_dir=tmp_path).control_path
        for t in ("x@vm", "x@vm", "y@vm")
    ]
    assert paths[0] == paths[1] != paths[2]
    for path in paths:
        assert re.fullmatch(
            rf"{re.escape(str(tmp_path))}/bg-powerlog-ssh-[0-9a-f]{{12}}\.sock", path
        )


def test_daemon_probe_returns_the_newest_entry_over_ssh(vm):
    write_remote_log(vm.remote, OLD_DIR, "old\n", 1700000100)
    new = write_remote_log(vm.remote, NEW_DIR, "CREATE_GAME\n", 1700000500)
    daemon = vm.daemon(port=2222, extra_ssh_opts=["LogLevel=ERROR"])
    assert daemon.probe_newest() == entry(str(new), NEW_DIR, 1700000500.0, 12)
    assert vm.ssh.calls() == [
        build_ssh_base_cmd(
            ssh_target="x@vm",
            port=2222,
            extra_ssh_opts=["LogLevel=ERROR"],
            ssh_bin="ignored",
        )[1:]
        + [build_remote_probe_command(str(vm.remote))]
    ]
    assert not vm.mirror.exists()


def test_daemon_probe_finds_nothing_in_an_empty_logs_dir(vm):
    (vm.remote / OLD_DIR).mkdir()
    assert vm.daemon().probe_newest() is None


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("refuse", f"SSH probe failed (exit=255): {REFUSED}"),
        ("silent-fail", "SSH probe failed (exit=1): unknown error"),
    ],
)
def test_daemon_probe_raises_with_the_ssh_error(vm, mode, error):
    vm.ssh.set_mode(mode)
    with pytest.raises(RuntimeError) as raised:
        vm.daemon().probe_newest()
    assert str(raised.value) == error


def test_daemon_mirrors_the_newest_power_log_and_follows_appends(vm):
    write_remote_log(vm.remote, OLD_DIR, "old game\n", time.time() - 600)
    new = write_remote_log(vm.remote, NEW_DIR, "CREATE_GAME\n", time.time() - 60)
    local = vm.mirror / NEW_DIR / "Power.log"
    with running(vm.daemon()):
        assert wait_for(lambda: read_or_none(local) == "CREATE_GAME\n")
        with new.open("a", encoding="utf-8") as fh:
            fh.write("TAG_CHANGE Entity=1 tag=TURN value=2\n")
        assert wait_for(
            lambda: (
                read_or_none(local)
                == "CREATE_GAME\nTAG_CHANGE Entity=1 tag=TURN value=2\n"
            )
        )
    assert not (vm.mirror / OLD_DIR).exists()
    assert vm.ssh.calls()[1][-1] == build_remote_tail_command(str(new), 1)


def test_daemon_resumes_a_partial_mirror_without_duplicating_bytes(vm):
    new = write_remote_log(vm.remote, NEW_DIR, "CREATE_GAME\nTURN 1\n", time.time())
    local = vm.mirror / NEW_DIR / "Power.log"
    local.parent.mkdir(parents=True)
    local.write_text("CREATE_GAME\n", encoding="utf-8")
    with running(vm.daemon()):
        assert wait_for(lambda: read_or_none(local) == "CREATE_GAME\nTURN 1\n")
        assert wait_for(lambda: len(vm.ssh.calls()) >= 2)
    assert vm.ssh.calls()[1][-1] == build_remote_tail_command(str(new), 13)


def test_daemon_resets_a_mirror_longer_than_the_remote_log(vm, caplog):
    write_remote_log(vm.remote, NEW_DIR, "CREATE_GAME\n", time.time())
    local = vm.mirror / NEW_DIR / "Power.log"
    local.parent.mkdir(parents=True)
    local.write_text("stale bytes from a previous session\n" * 4, encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=LOGGER):
        with running(vm.daemon()):
            assert wait_for(lambda: read_or_none(local) == "CREATE_GAME\n")
    assert messages(caplog, "Remote Power.log shrank (12 < local); resetting")


def test_daemon_switches_to_a_newer_power_log_and_the_tailer_follows(vm, caplog):
    old = write_remote_log(vm.remote, OLD_DIR, "CREATE_GAME\n", time.time() - 600)
    local_old = vm.mirror / OLD_DIR / "Power.log"
    local_new = vm.mirror / NEW_DIR / "Power.log"
    with caplog.at_level(logging.INFO, logger=LOGGER):
        with running(vm.daemon()):
            assert wait_for(lambda: read_or_none(local_old) == "CREATE_GAME\n")
            tailer = PowerLogTailer(vm.mirror, from_end=False)
            tailer.poll_once()
            assert tailer.current_log_path() == local_old
            new = write_remote_log(vm.remote, NEW_DIR, "GAME 2\n", time.time() + 5)
            assert wait_for(lambda: read_or_none(local_new) == "GAME 2\n")
            assert discover_latest_power_log(vm.mirror) == local_new
            tailer.poll_once()
            assert tailer.current_log_path() == local_new
    assert messages(caplog, f"Detected newer VM Power.log: {old} -> {new}; switching")
    assert read_or_none(local_old) == "CREATE_GAME\n"


def test_daemon_waits_cleanly_until_a_power_log_appears(vm, caplog):
    (vm.remote / OLD_DIR).mkdir()
    local = vm.mirror / NEW_DIR / "Power.log"
    with caplog.at_level(logging.INFO, logger=LOGGER):
        with running(vm.daemon()):
            assert wait_for(lambda: len(vm.ssh.calls()) >= 3)
            assert vm.mirror.is_dir()
            write_remote_log(vm.remote, NEW_DIR, "CREATE_GAME\n", time.time())
            assert wait_for(lambda: read_or_none(local) == "CREATE_GAME\n")
    waiting = messages(caplog, "No Power.log found yet")
    assert waiting == [
        f"No Power.log found yet under x@vm:{vm.remote}; polling cleanly every "
        "0.5s until Match 1 creates Power.log"
    ]
    assert not messages(caplog, "SSH probe error")


def test_daemon_backs_off_on_probe_errors_and_recovers(vm, caplog):
    write_remote_log(vm.remote, NEW_DIR, "CREATE_GAME\n", time.time())
    local = vm.mirror / NEW_DIR / "Power.log"
    vm.ssh.set_mode("refuse")
    with caplog.at_level(logging.INFO, logger=LOGGER):
        with running(vm.daemon()):
            assert wait_for(lambda: len(messages(caplog, "SSH probe error")) >= 2)
            vm.ssh.set_mode("run")
            assert wait_for(lambda: read_or_none(local) == "CREATE_GAME\n")
    errors = messages(caplog, "SSH probe error")
    assert errors[:2] == [
        f"SSH probe error (attempt 1): SSH probe failed (exit=255): {REFUSED}; "
        "retrying in 0.2s",
        f"SSH probe error (attempt 2): SSH probe failed (exit=255): {REFUSED}; "
        "retrying in 0.4s",
    ]


def test_daemon_reconnects_ended_tail_streams_with_backoff(vm, caplog):
    new = write_remote_log(vm.remote, NEW_DIR, "CREATE_GAME\nTURN 1\n", time.time())
    local = vm.mirror / NEW_DIR / "Power.log"
    vm.ssh.set_mode("no-follow")
    with caplog.at_level(logging.INFO, logger=LOGGER):
        with running(vm.daemon()):
            assert wait_for(lambda: len(messages(caplog, "SSH tail stream ended")) >= 2)
    assert read_or_none(local) == "CREATE_GAME\nTURN 1\n"
    ended = messages(caplog, "SSH tail stream ended")
    assert re.fullmatch(
        r"SSH tail stream ended after \d+\.\ds; reconnecting in 0\.2s \(attempt 1\)",
        ended[0],
    )
    assert re.fullmatch(
        r"SSH tail stream ended after \d+\.\ds; reconnecting in 0\.4s \(attempt 2\)",
        ended[1],
    )
    tails = [c[-1] for c in vm.ssh.calls() if c[-1].startswith("tail ")]
    assert tails[:2] == [
        build_remote_tail_command(str(new), 1),
        build_remote_tail_command(str(new), 20),
    ]


def test_daemon_logs_ssh_stderr_when_the_tail_stream_fails(vm, caplog):
    write_remote_log(vm.remote, NEW_DIR, "CREATE_GAME\n", time.time())
    vm.ssh.set_mode("refuse-tail")
    with caplog.at_level(logging.INFO, logger=LOGGER):
        with running(vm.daemon()):
            assert wait_for(lambda: messages(caplog, "SSH tail stream ended"))
    assert messages(caplog, "SSH tail stderr:")[0] == f"SSH tail stderr: {REFUSED}"
    assert read_or_none(vm.mirror / NEW_DIR / "Power.log") == ""


def test_daemon_stops_immediately_when_the_stop_event_is_set(vm):
    write_remote_log(vm.remote, NEW_DIR, "CREATE_GAME\n", time.time())
    stop = threading.Event()
    stop.set()
    assert vm.daemon().run_forever(stop_event=stop) == 0
    assert vm.ssh.calls() == []
    assert vm.mirror.is_dir()


def test_main_dry_run_prints_the_probe_command_without_connecting(
    tmp_path, fake_ssh, capsys
):
    rc = main(
        [
            "--dry-run",
            "--ssh-target",
            "me@10.0.0.2",
            "--remote-logs-dir",
            "/Users/me/Logs dir/",
            "--local-logs-dir",
            str(tmp_path / "mirror"),
            "--ssh-bin",
            str(fake_ssh.path),
            "--port",
            "2222",
            "--identity-file",
            "/keys/id_vm",
            "--connect-timeout",
            "9",
            "--ssh-opt",
            "LogLevel=ERROR",
            "--ssh-opt",
            "StrictHostKeyChecking=no",
            "--no-control-master",
        ]
    )
    assert rc == 0
    expected = build_ssh_base_cmd(
        ssh_target="me@10.0.0.2",
        ssh_bin=str(fake_ssh.path),
        port=2222,
        identity_file="/keys/id_vm",
        connect_timeout_s=9,
        extra_ssh_opts=["LogLevel=ERROR", "StrictHostKeyChecking=no"],
    ) + [build_remote_probe_command("/Users/me/Logs dir")]
    assert capsys.readouterr().out == shlex.join(expected) + "\n"
    assert fake_ssh.calls() == []
    assert not (tmp_path / "mirror").exists()


def test_main_dry_run_defaults_to_the_utm_vm_hearthstone_logs(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    assert main(["--dry-run"]) == 0
    tokens = shlex.split(capsys.readouterr().out)
    control = next(t for t in tokens if t.startswith("ControlPath="))
    assert re.fullmatch(
        rf"ControlPath={re.escape(str(tmp_path))}/bg-powerlog-ssh-[0-9a-f]{{12}}\.sock",
        control,
    )
    assert tokens == build_ssh_base_cmd(
        ssh_target="x@192.168.64.2", control_path=control.split("=", 1)[1]
    ) + [build_remote_probe_command("/Applications/Hearthstone/Logs")]


def test_main_once_prints_the_resolved_mapping(vm, capsys):
    write_remote_log(vm.remote, OLD_DIR, "old\n", 1700000100)
    new = write_remote_log(vm.remote, NEW_DIR, "CREATE_GAME\n", 1700000500)
    rc = main(
        [
            "--once",
            "--ssh-target",
            "x@vm",
            "--remote-logs-dir",
            str(vm.remote),
            "--local-logs-dir",
            str(vm.mirror),
            "--ssh-bin",
            str(vm.ssh.path),
        ]
    )
    assert rc == 0
    local = vm.mirror.resolve() / NEW_DIR / "Power.log"
    assert capsys.readouterr().out == f"x@vm:{new} -> {local}\n"
    assert len(vm.ssh.calls()) == 1
    assert not vm.mirror.exists()


@pytest.mark.parametrize(
    ("mode", "rc", "log"),
    [
        ("run", 0, "No Power.log found under x@vm:"),
        ("refuse", 1, f"Probe failed: SSH probe failed (exit=255): {REFUSED}"),
    ],
)
def test_main_once_without_a_power_log_prints_nothing(
    vm, capsys, caplog, mode, rc, log
):
    vm.ssh.set_mode(mode)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = main(
            [
                "--once",
                "--ssh-target",
                "x@vm",
                "--remote-logs-dir",
                str(vm.remote),
                "--local-logs-dir",
                str(vm.mirror),
                "--ssh-bin",
                str(vm.ssh.path),
            ]
        )
    assert result == rc
    assert capsys.readouterr().out == ""
    assert messages(caplog, log)


@pytest.mark.parametrize(
    "argv",
    [
        ["--scan-interval", "fast"],
        ["--port", "ssh"],
        ["--connect-timeout", "1.5"],
        ["--backoff-base"],
        ["--unknown"],
    ],
)
def test_main_rejects_invalid_arguments(argv, capsys):
    with pytest.raises(SystemExit) as raised:
        main(["--dry-run", *argv])
    assert raised.value.code == 2
    assert capsys.readouterr().out == ""


def test_process_mirrors_until_sigterm(vm):
    new = write_remote_log(vm.remote, NEW_DIR, "CREATE_GAME\n", time.time())
    local = vm.mirror / NEW_DIR / "Power.log"
    proc = subprocess.Popen(
        [
            sys.executable,
            "scripts/bg_vm_powerlog_mirror.py",
            "--ssh-target",
            "x@vm",
            "--remote-logs-dir",
            str(vm.remote),
            "--local-logs-dir",
            str(vm.mirror),
            "--no-control-master",
        ],
        cwd=PROJECT_ROOT,
        env={"PATH": f"{vm.ssh.bin}{os.pathsep}{REMOTE_PATH}", "HOME": str(vm.mirror)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert wait_for(lambda: read_or_none(local) == "CREATE_GAME\n", timeout=20)
        with new.open("a", encoding="utf-8") as fh:
            fh.write("TURN 1\n")
        assert wait_for(lambda: read_or_none(local) == "CREATE_GAME\nTURN 1\n")
        proc.send_signal(signal.SIGTERM)
        _, stderr = proc.communicate(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    assert proc.returncode == 0
    assert f"Mirroring x@vm:{new} (from byte 1) -> {local.resolve()}" in stderr
    assert "Received signal 15; stopping Power.log mirror" in stderr
