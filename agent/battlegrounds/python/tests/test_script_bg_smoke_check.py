from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import (
    REALISTIC_POWER_LOG,
    FakeArchon,
    JsonHTTPServer,
    MockQuartz,
    hs_window,
)

from scripts.bg_smoke_check import (
    DEFAULT_HS_PATH,
    DEFAULT_UTM_DIR,
    main,
    run_smoke_check,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
READY_CONFIG = "[Power]\nFilePrinting=True\n"
REPORT_SECTIONS = {
    "hearthstone_install",
    "log_config",
    "latest_power_log",
    "accessibility_trusted",
    "hearthstone_window",
    "utm_vm",
    "ffmpeg",
    "archon",
    "python_stack",
}
SKIPPED_ARCHON = {"url": None, "healthy": False, "models": [], "error": "skipped"}


class FakeApplicationServices:
    def __init__(self, trusted):
        self.trusted = trusted
        self.loaded = []

    def __call__(self, path, *args, **kwargs):
        self.loaded.append(path)
        if self.trusted is None:
            raise OSError(f"cannot load {path}")
        trusted = self.trusted

        def ax_is_process_trusted():
            return trusted

        return SimpleNamespace(AXIsProcessTrusted=ax_is_process_trusted)


@pytest.fixture(autouse=True)
def host(monkeypatch, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.delenv("ARCHON_API_KEY", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "Quartz", None)
    monkeypatch.setitem(sys.modules, "AppKit", None)
    application_services = FakeApplicationServices(trusted=False)
    monkeypatch.setattr(ctypes, "CDLL", application_services)
    return SimpleNamespace(bin=bin_dir, ax=application_services)


def install_quartz(monkeypatch, windows):
    quartz = MockQuartz(windows)
    quartz.__spec__ = ModuleSpec("Quartz", None)
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    return quartz


def install_ffmpeg(bin_dir, *, stdout="", stderr="", interpreter=sys.executable):
    path = bin_dir / "ffmpeg"
    args_log = bin_dir / "ffmpeg.args"
    path.write_text(
        f"#!{interpreter}\n"
        "import json, sys\n"
        f"open({str(args_log)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
        f"sys.stdout.write({stdout!r})\n"
        f"sys.stderr.write({stderr!r})\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return SimpleNamespace(path=path, args_log=args_log)


def write_power_log(path: Path, text: str, mtime: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


def closed_port_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def smoke(tmp_path: Path, **overrides):
    kwargs = {
        "hs_path": tmp_path / "Hearthstone",
        "utm_dir": tmp_path / "UTM",
        "log_config_path": tmp_path / "log.config",
        "power_log_dir": tmp_path / "logs",
        "archon_url": None,
    }
    kwargs.update(overrides)
    return run_smoke_check(**kwargs)


def test_report_covers_every_section(tmp_path):
    assert set(smoke(tmp_path)) == REPORT_SECTIONS


@pytest.mark.parametrize("hs_exists", [True, False])
@pytest.mark.parametrize(
    ("utm_dir_exists", "bundle_exists"), [(True, True), (True, False), (False, False)]
)
def test_install_and_utm_vm_are_reported_present_or_missing(
    tmp_path, hs_exists, utm_dir_exists, bundle_exists
):
    hs = tmp_path / "Hearthstone"
    utm = tmp_path / "UTM"
    if hs_exists:
        hs.mkdir()
    if utm_dir_exists:
        utm.mkdir()
    if bundle_exists:
        (utm / "macOS.utm").mkdir()
    report = smoke(tmp_path, hs_path=hs, utm_dir=utm)
    assert report["hearthstone_install"] == {"path": str(hs), "exists": hs_exists}
    assert report["utm_vm"] == {
        "utm_dir": str(utm),
        "utm_dir_exists": utm_dir_exists,
        "macos_utm_exists": bundle_exists,
        "macos_utm_path": str(utm / "macOS.utm"),
    }


@pytest.mark.parametrize(
    ("text", "power_section", "file_printing"),
    [
        (READY_CONFIG, True, True),
        ("[Power]\nFilePrinting=False\n", True, False),
        ("[Zone]\nFilePrinting=True\n", False, False),
    ],
)
def test_log_config_readiness_is_reported_without_modifying_the_file(
    tmp_path, text, power_section, file_printing
):
    config = tmp_path / "log.config"
    config.write_text(text, encoding="utf-8")
    os.utime(config, (1000, 1000))
    report = smoke(tmp_path, log_config_path=config)
    assert report["log_config"] == {
        "path": str(config),
        "exists": True,
        "power_section": power_section,
        "file_printing": file_printing,
        "ready": power_section and file_printing,
        "size_bytes": len(text.encode()),
    }
    assert config.read_text(encoding="utf-8") == text
    assert config.stat().st_mtime == 1000


def test_missing_log_config_is_not_ready_and_not_created(tmp_path):
    config = tmp_path / "log.config"
    assert smoke(tmp_path, log_config_path=config)["log_config"] == {
        "path": str(config),
        "exists": False,
        "power_section": False,
        "file_printing": False,
        "ready": False,
    }
    assert not config.exists()


def test_latest_power_log_is_not_found_in_an_empty_or_missing_dir(tmp_path):
    (tmp_path / "empty").mkdir()
    for log_dir in (tmp_path / "empty", tmp_path / "missing"):
        report = smoke(tmp_path, power_log_dir=log_dir)
        assert report["latest_power_log"] == {"found": False, "path": None}


def test_latest_power_log_is_the_newest_log_in_the_explicit_dir(tmp_path):
    logs = tmp_path / "logs"
    write_power_log(logs / "Hearthstone_2026_01" / "Power.log", "old\n", 1000)
    newest = write_power_log(
        logs / "Hearthstone_2026_02" / "Power.log", REALISTIC_POWER_LOG, 3000
    )
    write_power_log(logs / "Hearthstone_2026_03" / "Power.log", "middle\n", 2000)
    assert smoke(tmp_path, power_log_dir=logs)["latest_power_log"] == {
        "found": True,
        "path": str(newest),
    }


def test_process_defaults_to_home_library_logs_and_preferences(tmp_path):
    home = tmp_path / "home"
    newest = write_power_log(
        home / "Library" / "Logs" / "Hearthstone" / "Hearthstone_2099" / "Power.log",
        REALISTIC_POWER_LOG,
        4_000_000_000,
    )
    config = home / "Library" / "Preferences" / "Blizzard" / "Hearthstone"
    config.mkdir(parents=True)
    (config / "log.config").write_text(READY_CONFIG, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "scripts/bg_smoke_check.py", "--json", "--archon-url", ""],
        cwd=PROJECT_ROOT,
        env={**os.environ, "HOME": str(home), "PATH": str(tmp_path / "bin")},
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert set(report) == REPORT_SECTIONS
    assert report["latest_power_log"] == {"found": True, "path": str(newest)}
    assert report["log_config"]["path"] == str(config / "log.config")
    assert report["log_config"]["ready"] is True
    assert report["hearthstone_install"]["path"] == str(DEFAULT_HS_PATH)
    assert report["utm_vm"]["utm_dir"] == str(DEFAULT_UTM_DIR)
    assert report["archon"] == SKIPPED_ARCHON
    assert report["ffmpeg"]["available"] is False


@pytest.mark.parametrize("trusted", [True, False])
def test_accessibility_trust_is_probed_from_application_services(
    tmp_path, host, trusted
):
    host.ax.trusted = trusted
    assert smoke(tmp_path)["accessibility_trusted"] is trusted
    assert [Path(p).name for p in host.ax.loaded] == ["ApplicationServices"]


def test_accessibility_trust_is_unknown_when_the_probe_fails(tmp_path, host):
    host.ax.trusted = None
    assert smoke(tmp_path)["accessibility_trusted"] is None


def test_accessibility_trust_is_unknown_off_macos(tmp_path, host, monkeypatch):
    host.ax.trusted = True
    monkeypatch.setattr(sys, "platform", "linux")
    assert smoke(tmp_path)["accessibility_trusted"] is None
    assert host.ax.loaded == []


def test_hearthstone_window_reports_board_geometry_below_the_titlebar(
    tmp_path, monkeypatch
):
    install_quartz(
        monkeypatch,
        [hs_window(0, 0, 3000, 2000, owner="Finder"), hs_window(288, 147, 1428, 991)],
    )
    assert smoke(tmp_path)["hearthstone_window"] == {
        "found": True,
        "width": 1428.0,
        "height": 963.0,
        "offset_x": 288.0,
        "offset_y": 175.0,
    }


@pytest.mark.parametrize(
    "windows",
    [
        None,
        [],
        [hs_window(0, 0, 1600, 900, owner="Finder")],
        [hs_window(0, 0, 300, 200)],
        [hs_window(0, 0, 1600, 900, layer=3)],
    ],
    ids=["no_quartz", "no_windows", "other_app", "too_small", "not_layer0"],
)
def test_hearthstone_window_is_not_found_without_a_usable_window(
    tmp_path, monkeypatch, windows
):
    if windows is not None:
        install_quartz(monkeypatch, windows)
    assert smoke(tmp_path)["hearthstone_window"] == {"found": False}


def test_ffmpeg_is_unavailable_when_not_on_path(tmp_path):
    assert smoke(tmp_path)["ffmpeg"] == {
        "available": False,
        "ffmpeg_path": None,
        "h264_videotoolbox": False,
    }


@pytest.mark.parametrize(
    ("stdout", "stderr", "videotoolbox"),
    [
        (" V....D h264_videotoolbox    VideoToolbox H.264 Encoder\n", "", True),
        ("", " V....D h264_videotoolbox\n", True),
        (" V....D libx264              H.264\n", "", False),
        ("", "", False),
    ],
    ids=["stdout", "stderr", "other_encoders", "silent"],
)
def test_ffmpeg_videotoolbox_is_detected_from_the_encoder_list(
    tmp_path, host, stdout, stderr, videotoolbox
):
    ffmpeg = install_ffmpeg(host.bin, stdout=stdout, stderr=stderr)
    assert smoke(tmp_path)["ffmpeg"] == {
        "available": True,
        "ffmpeg_path": str(ffmpeg.path),
        "h264_videotoolbox": videotoolbox,
    }
    assert json.loads(ffmpeg.args_log.read_text()) == ["-hide_banner", "-encoders"]


def test_ffmpeg_that_cannot_run_is_reported_with_its_error(tmp_path, host):
    ffmpeg = install_ffmpeg(host.bin, interpreter=str(tmp_path / "no-such-python"))
    report = smoke(tmp_path)["ffmpeg"]
    assert set(report) == {"available", "ffmpeg_path", "h264_videotoolbox", "error"}
    assert report["available"] is True
    assert report["ffmpeg_path"] == str(ffmpeg.path)
    assert report["h264_videotoolbox"] is False
    assert report["error"]


@pytest.mark.parametrize("archon_url", [None, ""])
def test_archon_probe_is_skipped_without_a_url(tmp_path, archon_url):
    assert smoke(tmp_path, archon_url=archon_url)["archon"] == SKIPPED_ARCHON


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/"])
def test_archon_probe_lists_models_with_the_bearer_key_at_the_server_root(
    tmp_path, suffix
):
    with FakeArchon(api_key="k") as fake:
        report = smoke(tmp_path, archon_url=f" {fake.url}{suffix} ", archon_api_key="k")
        assert report["archon"] == {
            "url": fake.url,
            "healthy": True,
            "models": ["fake-bg-model"],
            "error": None,
        }
        assert fake.auth_headers[-2:] == [("/health", None), ("/v1/models", "Bearer k")]


def test_archon_probe_sends_no_authorization_without_a_key(tmp_path):
    with FakeArchon() as fake:
        report = smoke(tmp_path, archon_url=fake.url)
        assert report["archon"]["models"] == ["fake-bg-model"]
        assert fake.auth_headers == [("/health", None), ("/v1/models", None)]


def test_archon_probe_reports_rejected_model_listing(tmp_path):
    with FakeArchon(api_key="right") as fake:
        report = smoke(tmp_path, archon_url=fake.url, archon_api_key="wrong")
    assert report["archon"] == {
        "url": fake.url,
        "healthy": True,
        "models": [],
        "error": '/v1/models -> HTTP 401: {"error": {"message": "unauthorized"}}',
    }


def test_archon_probe_truncates_model_listing_error_body_to_200_chars(tmp_path):
    payload = {"error": "x" * 500}
    server = JsonHTTPServer(
        lambda request: (200, None) if request["path"] == "/health" else (500, payload)
    )
    try:
        report = smoke(tmp_path, archon_url=server.url)
    finally:
        server.close()
    assert report["archon"]["error"] == (
        f"/v1/models -> HTTP 500: {json.dumps(payload)[:200]}"
    )


def test_archon_probe_stops_at_an_unhealthy_server(tmp_path):
    server = JsonHTTPServer(lambda request: (503, None))
    try:
        report = smoke(tmp_path, archon_url=server.url)
    finally:
        server.close()
    assert report["archon"] == {
        "url": server.url,
        "healthy": False,
        "models": [],
        "error": "/health -> HTTP 503",
    }
    assert server.paths() == ["/health"]


@pytest.mark.parametrize(
    ("listing", "models"),
    [
        (
            {"data": [{"id": "a"}, "x", {"name": "b"}, {"id": 7}, {"id": ""}]},
            ["a", "7"],
        ),
        ({"data": None}, []),
        ({}, []),
    ],
)
def test_archon_probe_keeps_only_model_entries_with_ids(tmp_path, listing, models):
    server = JsonHTTPServer(
        lambda request: (200, None) if request["path"] == "/health" else (200, listing)
    )
    try:
        report = smoke(tmp_path, archon_url=server.url)
    finally:
        server.close()
    assert report["archon"]["models"] == models
    assert report["archon"]["error"] is None


def test_archon_probe_reports_non_json_model_listing(tmp_path):
    server = JsonHTTPServer(
        lambda request: (
            (200, None) if request["path"] == "/health" else (200, b"<html>")
        )
    )
    try:
        report = smoke(tmp_path, archon_url=server.url)
    finally:
        server.close()
    assert report["archon"]["healthy"] is True
    assert report["archon"]["models"] == []
    assert report["archon"]["error"].startswith("JSONDecodeError: ")


def test_archon_probe_reports_an_unreachable_server(tmp_path):
    url = closed_port_url()
    report = smoke(tmp_path, archon_url=url)
    assert report["archon"]["url"] == url
    assert report["archon"]["healthy"] is False
    assert report["archon"]["models"] == []
    assert report["archon"]["error"].startswith("ConnectError: ")


def test_python_stack_reports_required_and_optional_modules(tmp_path, monkeypatch):
    assert smoke(tmp_path)["python_stack"] == {
        "modules": {
            "httpx": True,
            "openai": True,
            "numpy": True,
            "PIL": True,
            "Quartz": False,
            "AppKit": False,
        },
        "required_ok": True,
    }
    install_quartz(monkeypatch, [])
    stack = smoke(tmp_path)["python_stack"]
    assert stack["modules"]["Quartz"] is True
    assert stack["required_ok"] is True


@pytest.mark.parametrize("missing", ["httpx", "openai", "numpy", "PIL"])
def test_python_stack_requires_every_core_module(tmp_path, monkeypatch, missing):
    monkeypatch.setitem(sys.modules, missing, None)
    stack = smoke(tmp_path)["python_stack"]
    assert stack["modules"][missing] is False
    assert stack["required_ok"] is False


def test_main_json_prints_the_report_and_exits_zero(tmp_path, capsys):
    argv = [
        "--json",
        "--hs-path",
        str(tmp_path / "Hearthstone"),
        "--utm-dir",
        str(tmp_path / "UTM"),
        "--log-config",
        str(tmp_path / "log.config"),
        "--power-log-dir",
        str(tmp_path / "logs"),
        "--archon-url",
        "",
    ]
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out) == smoke(tmp_path)


@pytest.mark.parametrize(
    ("env_key", "cli_key", "sent"),
    [("env-key", None, "Bearer env-key"), ("env-key", "cli-key", "Bearer cli-key")],
)
def test_main_takes_the_archon_key_from_cli_or_environment(
    tmp_path, monkeypatch, capsys, env_key, cli_key, sent
):
    monkeypatch.setenv("ARCHON_API_KEY", env_key)
    with FakeArchon() as fake:
        argv = ["--json", "--power-log-dir", str(tmp_path), "--archon-url", fake.url]
        if cli_key:
            argv += ["--archon-api-key", cli_key]
        assert main(argv) == 0
        assert ("/v1/models", sent) in fake.auth_headers
    assert json.loads(capsys.readouterr().out)["archon"]["error"] is None


def test_main_prints_a_checklist_of_passing_checks(tmp_path, host, monkeypatch, capsys):
    hs = tmp_path / "Hearthstone"
    hs.mkdir()
    utm = tmp_path / "UTM"
    utm.mkdir()
    config = tmp_path / "log.config"
    config.write_text(READY_CONFIG, encoding="utf-8")
    log = write_power_log(tmp_path / "logs" / "Hearthstone_1" / "Power.log", "x\n", 1)
    host.ax.trusted = True
    install_quartz(monkeypatch, [hs_window(288, 147, 1428, 991)])
    ffmpeg = install_ffmpeg(host.bin, stdout="h264_videotoolbox\n")
    with FakeArchon() as fake:
        argv = [
            "--hs-path",
            str(hs),
            "--utm-dir",
            str(utm),
            "--log-config",
            str(config),
            "--power-log-dir",
            str(tmp_path / "logs"),
            "--archon-url",
            fake.url,
        ]
        assert main(argv) == 0
    assert capsys.readouterr().out.splitlines() == [
        "=== Hearthstone Battlegrounds Online RL — Step 0 Smoke Check ===",
        f"[OK  ] Hearthstone install : {hs}",
        f"[OK  ] log.config [Power]  : {config} "
        "(exists=True, power=True, file_printing=True)",
        f"[OK  ] Latest Power.log    : {log}",
        "[OK  ] Accessibility trust : yes",
        "[OK  ] Hearthstone window  : 1428x963 at (288, 175)",
        f"[MISS] UTM macOS.utm       : {utm / 'macOS.utm'} (dir_exists=True)",
        f"[OK  ] ffmpeg VideoToolbox : {ffmpeg.path} (h264_videotoolbox=True)",
        f"[OK  ] archon server       : {fake.url} (models=fake-bg-model)",
        "[OK  ] Python stack        : httpx=yes, openai=yes, numpy=yes, PIL=yes, "
        "Quartz=yes, AppKit=no",
    ]


def test_main_prints_a_checklist_of_missing_checks(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "numpy", None)
    config = tmp_path / "log.config"
    argv = [
        "--hs-path",
        str(tmp_path / "Hearthstone"),
        "--utm-dir",
        str(tmp_path / "UTM"),
        "--log-config",
        str(config),
        "--power-log-dir",
        str(tmp_path / "logs"),
        "--archon-url",
        "",
    ]
    assert main(argv) == 0
    assert capsys.readouterr().out.splitlines() == [
        "=== Hearthstone Battlegrounds Online RL — Step 0 Smoke Check ===",
        f"[MISS] Hearthstone install : {tmp_path / 'Hearthstone'}",
        f"[MISS] log.config [Power]  : {config} "
        "(exists=False, power=False, file_printing=False)",
        "[MISS] Latest Power.log    : not found",
        "[MISS] Accessibility trust : no",
        "[MISS] Hearthstone window  : not detected",
        f"[MISS] UTM macOS.utm       : {tmp_path / 'UTM' / 'macOS.utm'} "
        "(dir_exists=False)",
        "[MISS] ffmpeg VideoToolbox : not found (h264_videotoolbox=False)",
        "[MISS] archon server       : not checked (error=skipped)",
        "[MISS] Python stack        : httpx=yes, openai=yes, numpy=no, PIL=yes, "
        "Quartz=no, AppKit=no",
    ]


@pytest.mark.parametrize(
    ("platform", "trusted", "label", "mark"),
    [
        ("darwin", True, "yes", "OK  "),
        ("darwin", False, "no", "MISS"),
        ("darwin", None, "n/a", "MISS"),
        ("linux", True, "n/a", "MISS"),
    ],
)
def test_main_labels_accessibility_trust(
    tmp_path, host, monkeypatch, capsys, platform, trusted, label, mark
):
    host.ax.trusted = trusted
    monkeypatch.setattr(sys, "platform", platform)
    assert main(["--power-log-dir", str(tmp_path), "--archon-url", ""]) == 0
    assert f"[{mark}] Accessibility trust : {label}" in capsys.readouterr().out


def test_main_shows_the_archon_error_when_unhealthy(tmp_path, capsys):
    server = JsonHTTPServer(lambda request: (503, None))
    try:
        argv = ["--power-log-dir", str(tmp_path), "--archon-url", server.url]
        assert main(argv) == 0
    finally:
        server.close()
    assert (
        f"[MISS] archon server       : {server.url} (error=/health -> HTTP 503)"
        in capsys.readouterr().out.splitlines()
    )
