from __future__ import annotations

import json
import os
import plistlib
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx
import pytest

from scripts.build_bg_executor_app import (
    DEFAULT_APP_NAME,
    DEFAULT_BUNDLE_ID,
    DEFAULT_LOG_PATH,
    DEFAULT_VENV_PYTHON,
    build_arg_parser,
    build_bg_executor_app,
    build_info_plist,
    main,
)

PROJECT = Path(__file__).resolve().parents[1]
EXECUTOR_SCRIPT = PROJECT / "scripts" / "bg_vm_executor.py"
REAL_CLANG = shutil.which("clang")
MACHO_MAGICS = {
    b"\xcf\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
}
needs_macos_clang = pytest.mark.skipif(
    REAL_CLANG is None or sys.platform != "darwin",
    reason="requires clang on macOS",
)

STRICT_CLANG = """#!{python}
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

args = sys.argv[1:]
source = next(a for a in args if a.endswith((".m", ".c")))
capture = Path(os.environ["FAKE_CLANG_CAPTURE"])
shutil.copy(source, capture / Path(source).name)
with open(capture / "invocations.jsonl", "a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
if source.endswith(tuple(os.environ.get("FAKE_CLANG_REJECT", "").split())):
    sys.exit(1)
sys.exit(subprocess.call([{real_clang!r}, "-Werror", *args]))
"""


class StrictClang:
    def __init__(self, root, monkeypatch):
        self.bin = root / "toolbin"
        self.bin.mkdir()
        self.capture = root / "clang-capture"
        self.capture.mkdir()
        clang = self.bin / "clang"
        clang.write_text(
            STRICT_CLANG.format(python=sys.executable, real_clang=REAL_CLANG),
            encoding="utf-8",
        )
        clang.chmod(clang.stat().st_mode | stat.S_IXUSR)
        for tool in ("codesign",):
            real = shutil.which(tool)
            if real:
                (self.bin / tool).symlink_to(real)
        monkeypatch.setenv("PATH", str(self.bin))
        monkeypatch.setenv("FAKE_CLANG_CAPTURE", str(self.capture))
        scratch = root / "scratch"
        scratch.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(scratch))
        self.monkeypatch = monkeypatch

    def reject(self, *suffixes):
        self.monkeypatch.setenv("FAKE_CLANG_REJECT", " ".join(suffixes))

    def compiled_sources(self):
        log = self.capture / "invocations.jsonl"
        if not log.exists():
            return []
        suffixes = []
        for line in log.read_text(encoding="utf-8").splitlines():
            args = json.loads(line)
            suffixes += [Path(a).suffix for a in args if a.endswith((".m", ".c"))]
        return suffixes

    def source(self, suffix):
        return next(self.capture.glob(f"*{suffix}")).read_text(encoding="utf-8")


@pytest.fixture
def strict_clang(tmp_path, monkeypatch):
    return StrictClang(tmp_path, monkeypatch)


def run_launcher(executable, *extra):
    proc = subprocess.Popen(
        [str(executable), "--mock", "--port", "0", *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "BG_VM_EXECUTOR_TOKEN"},
    )
    try:
        banner = json.loads(proc.stdout.readline())
        url = f"http://127.0.0.1:{banner['port']}"
        with httpx.Client(base_url=url, trust_env=False, timeout=10.0) as client:
            health = client.get("/health").json()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
        return banner, health
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stderr.close()


def assert_bundle_layout(result, app, *, app_name=DEFAULT_APP_NAME):
    contents = app.resolve() / "Contents"
    executable = contents / "MacOS" / app_name
    assert result["ok"] is True
    assert result["app_path"] == str(app.resolve())
    assert result["info_plist"] == str(contents / "Info.plist")
    assert result["executable"] == str(executable)
    assert (contents / "Resources").is_dir()
    assert (contents / "PkgInfo").read_text(encoding="utf-8") == "APPL????"
    assert executable.is_file()
    mode = executable.stat().st_mode
    assert mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH) == (
        stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )
    return executable


def test_info_plist_describes_a_background_agent_app():
    plist = build_info_plist(
        app_name="Exec", bundle_id="org.example.exec", version="2.1"
    )
    assert plist["CFBundleExecutable"] == "Exec"
    assert plist["CFBundleName"] == "Exec"
    assert plist["CFBundleDisplayName"] == "Exec"
    assert plist["CFBundleIdentifier"] == "org.example.exec"
    assert plist["CFBundleShortVersionString"] == "2.1"
    assert plist["CFBundleVersion"] == "2.1"
    assert plist["CFBundlePackageType"] == "APPL"
    assert plist["LSUIElement"] is True
    assert plist["NSScreenCaptureUsageDescription"]
    assert plist["NSAppleEventsUsageDescription"]
    defaults = build_info_plist()
    assert defaults["CFBundleIdentifier"] == DEFAULT_BUNDLE_ID
    assert defaults["CFBundleExecutable"] == DEFAULT_APP_NAME
    assert defaults["CFBundleVersion"] == "1.0.0"


def test_shell_stub_bundle_launches_the_executor_with_default_host_and_port(tmp_path):
    app = tmp_path / "Shell.app"
    result = build_bg_executor_app(
        app,
        python_path=Path(sys.executable),
        app_name="ShellExec",
        bundle_id="org.example.shell",
        port=8799,
        log_path=str(tmp_path / "exec.log"),
        use_shell_stub=True,
        codesign=False,
    )
    executable = assert_bundle_layout(result, app, app_name="ShellExec")
    assert (result["is_macho"], result["cocoa_host"], result["signed"]) == (
        False,
        False,
        False,
    )
    assert result["bundle_id"] == "org.example.shell"
    assert result["python_path"] == sys.executable
    assert result["script_path"] == str(EXECUTOR_SCRIPT)
    assert (result["host"], result["port"]) == ("127.0.0.1", 8799)
    assert result["log_path"] == str(tmp_path / "exec.log")
    plist = plistlib.loads(Path(result["info_plist"]).read_bytes())
    assert plist == build_info_plist(
        app_name="ShellExec", bundle_id="org.example.shell"
    )
    stub = executable.read_text(encoding="utf-8")
    assert stub.startswith("#!/bin/sh\n")
    assert '--host "127.0.0.1" --port "8799"' in stub
    assert subprocess.run(["/bin/sh", "-n", str(executable)]).returncode == 0
    banner, health = run_launcher(executable)
    assert banner["status"] == "listening"
    assert banner["backend"] == "mock"
    assert health["ok"] is True


def test_rebuilding_over_an_existing_bundle_replaces_it(tmp_path):
    app = tmp_path / "Again.app"
    first = build_bg_executor_app(app, use_shell_stub=True, codesign=False, port=1)
    second = build_bg_executor_app(app, use_shell_stub=True, codesign=False, port=2)
    assert first["executable"] == second["executable"]
    assert '--port "2"' in Path(second["executable"]).read_text(encoding="utf-8")


def test_default_paths_follow_the_repo_layout(tmp_path):
    repo = tmp_path / "repo"
    result = build_bg_executor_app(
        tmp_path / "Default.app", repo_root=repo, use_shell_stub=True, codesign=False
    )
    expected_python = (
        DEFAULT_VENV_PYTHON if DEFAULT_VENV_PYTHON.exists() else Path(sys.executable)
    )
    assert result["python_path"] == str(expected_python)
    assert result["script_path"] == str(
        repo.resolve() / "scripts" / "bg_vm_executor.py"
    )
    assert result["log_path"] == DEFAULT_LOG_PATH
    assert result["bundle_id"] == DEFAULT_BUNDLE_ID
    custom = build_bg_executor_app(
        tmp_path / "Custom.app",
        script_path=tmp_path / "custom.py",
        use_shell_stub=True,
        codesign=False,
    )
    assert custom["script_path"] == str((tmp_path / "custom.py").resolve())


def test_without_clang_the_launcher_is_a_shell_stub(tmp_path, monkeypatch):
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    result = build_bg_executor_app(tmp_path / "NoClang.app", codesign=True)
    executable = assert_bundle_layout(result, tmp_path / "NoClang.app")
    assert (result["is_macho"], result["cocoa_host"], result["signed"]) == (
        False,
        False,
        False,
    )
    assert executable.read_text(encoding="utf-8").startswith("#!/bin/sh")


@needs_macos_clang
def test_macos_build_compiles_a_warning_free_signed_cocoa_host(tmp_path, strict_clang):
    app = tmp_path / "BGExecutor.app"
    log_path = str(tmp_path / 'logs "quoted" \\ dir' / "bg.log")
    result = build_bg_executor_app(
        app,
        python_path=Path("/opt/py/bin/python3"),
        port=8765,
        log_path=log_path,
        codesign=True,
    )
    executable = assert_bundle_layout(result, app)
    assert strict_clang.compiled_sources() == [".m"]
    assert (result["is_macho"], result["cocoa_host"]) == (True, True)
    binary = executable.read_bytes()
    assert binary[:4] in MACHO_MAGICS
    for literal in (
        b"/opt/py/bin/python3",
        str(EXECUTOR_SCRIPT).encode(),
        log_path.encode(),
        b"8765",
        b"Restart Executor",
        b"Quit BGExecutor",
        b"BG_NATIVE_POINTER_SOCK",
        b"/tmp/bg-executor-native-%d.sock",
    ):
        assert literal in binary, literal
    source = strict_clang.source(".m")
    for token in (
        "NSStatusBar",
        "NSTask",
        "AXIsProcessTrustedWithOptions",
        "kAXTrustedCheckOptionPrompt",
        "CGRequestScreenCaptureAccess",
        "CGPreflightScreenCaptureAccess",
        "applicationShouldHandleReopen:",
        "applicationWillTerminate:",
        "AF_UNIX",
        "0600",
        "unlink(",
        "CGEventCreateMouseEvent",
        "CGEventPost",
        "CFRelease",
        "stopNativeBridgeServer",
    ):
        assert token in source, token
    assert "execv(" not in source
    if shutil.which("otool", path="/usr/bin"):
        linked = subprocess.run(
            ["/usr/bin/otool", "-L", str(executable)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for framework in ("Cocoa", "ApplicationServices", "CoreGraphics"):
            assert f"{framework}.framework" in linked
    if (strict_clang.bin / "codesign").exists():
        assert result["signed"] is True
        verify = subprocess.run(
            ["/usr/bin/codesign", "--verify", "--deep", "--strict", str(app)],
            capture_output=True,
            text=True,
        )
        assert verify.returncode == 0, verify.stderr
    assert list(Path(tempfile.tempdir).iterdir()) == []


@needs_macos_clang
def test_failed_cocoa_compile_falls_back_to_an_exec_stub(tmp_path, strict_clang):
    strict_clang.reject(".m")
    result = build_bg_executor_app(
        tmp_path / "Fallback.app",
        python_path=Path(sys.executable),
        port=1,
        codesign=False,
    )
    executable = assert_bundle_layout(result, tmp_path / "Fallback.app")
    assert strict_clang.compiled_sources() == [".m", ".c"]
    assert (result["is_macho"], result["cocoa_host"], result["signed"]) == (
        True,
        False,
        False,
    )
    assert executable.read_bytes()[:4] in MACHO_MAGICS
    banner, health = run_launcher(executable)
    assert banner["host"] == "127.0.0.1"
    assert banner["backend"] == "mock"
    assert health["ok"] is True


@needs_macos_clang
def test_failed_compiles_fall_back_to_a_shell_stub(tmp_path, strict_clang):
    strict_clang.reject(".m", ".c")
    result = build_bg_executor_app(tmp_path / "Shell.app", codesign=False)
    executable = assert_bundle_layout(result, tmp_path / "Shell.app")
    assert strict_clang.compiled_sources() == [".m", ".c"]
    assert result["is_macho"] is False
    assert executable.read_text(encoding="utf-8").startswith("#!/bin/sh")


@needs_macos_clang
def test_non_macos_builds_compile_only_the_exec_stub(
    tmp_path, strict_clang, monkeypatch
):
    monkeypatch.setattr(sys, "platform", "linux")
    result = build_bg_executor_app(tmp_path / "Linux.app", codesign=True)
    assert_bundle_layout(result, tmp_path / "Linux.app")
    assert strict_clang.compiled_sources() == [".c"]
    assert (result["is_macho"], result["cocoa_host"], result["signed"]) == (
        True,
        False,
        False,
    )


def test_main_defaults_to_the_standard_bundle_on_local_port_8765(tmp_path, capsys):
    app = tmp_path / "Defaults.app"
    argv = ["--out", str(app), "--python", sys.executable, "--use-shell-stub"]
    assert main([*argv, "--no-codesign"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert_bundle_layout(printed, app)
    assert printed["bundle_id"] == DEFAULT_BUNDLE_ID
    assert (printed["host"], printed["port"]) == ("127.0.0.1", 8765)
    assert printed["log_path"] == DEFAULT_LOG_PATH
    assert printed["script_path"] == str(EXECUTOR_SCRIPT)
    assert printed["cocoa_host"] is False
    assert printed["signed"] is False


def test_arg_parser_rejects_non_integer_port():
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(["--port", "http"])


def test_main_builds_the_bundle_and_prints_the_result(tmp_path, capsys):
    app = tmp_path / "Cli.app"
    code = main(
        [
            "--out",
            str(app),
            "--python",
            sys.executable,
            "--script",
            str(EXECUTOR_SCRIPT),
            "--bundle-id",
            "org.example.cli",
            "--host",
            "0.0.0.0",
            "--port",
            "9001",
            "--log-path",
            str(tmp_path / "cli.log"),
            "--use-shell-stub",
            "--no-codesign",
        ]
    )
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert_bundle_layout(printed, app)
    assert printed["bundle_id"] == "org.example.cli"
    assert (printed["host"], printed["port"]) == ("0.0.0.0", 9001)
    assert printed["python_path"] == sys.executable
    assert printed["script_path"] == str(EXECUTOR_SCRIPT)
    assert printed["log_path"] == str(tmp_path / "cli.log")
    assert printed["signed"] is False
    plist = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    assert plist["CFBundleIdentifier"] == "org.example.cli"
