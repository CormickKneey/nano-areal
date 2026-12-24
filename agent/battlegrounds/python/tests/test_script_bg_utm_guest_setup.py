from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.run_bg_online_rl import build_arg_parser
from skydive.power_log import check_log_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "bg_utm_guest_setup.sh"
EXECUTOR = PROJECT_ROOT / "scripts" / "bg_vm_executor.py"
SYSTEM_TOOLS = ("dirname", "cat", "mkdir", "cp", "date", "awk")
SINGBOX_ARTIFACTS = (
    (Path("/Library/LaunchDaemons/io.sagernet.sing-box.plist"), Path.is_file),
    (Path("/usr/local/bin/sing-box"), Path.is_file),
    (Path("/usr/local/etc/sing-box"), Path.is_dir),
)
LOG_CONFIG_TEXT = (
    "[Power]\n"
    "LogLevel=1\n"
    "FilePrinting=true\n"
    "ConsolePrinting=false\n"
    "ScreenPrinting=false\n"
    "Verbose=true\n"
    "\n"
    "[Zone]\n"
    "LogLevel=1\n"
    "FilePrinting=true\n"
    "ConsolePrinting=false\n"
    "ScreenPrinting=false\n"
    "Verbose=true\n"
)
UNINSTALL_COMMANDS = [
    [
        "launchctl",
        "bootout",
        "system",
        "/Library/LaunchDaemons/io.sagernet.sing-box.plist",
    ],
    [
        "rm",
        "-f",
        "/Library/LaunchDaemons/io.sagernet.sing-box.plist",
        "/usr/local/bin/sing-box",
    ],
    ["rm", "-rf", "/usr/local/etc/sing-box"],
    ["networksetup", "-setdnsservers", "Ethernet", "Empty"],
    ["networksetup", "-setv6automatic", "Ethernet"],
    ["dscacheutil", "-flushcache"],
    ["killall", "-HUP", "mDNSResponder"],
]
OPTIONS = (
    "--remove-proxy",
    "--skip-log-config",
    "--log-config <path>",
    "--start-executor",
    "--host <addr>",
    "--port <port>",
    "--token <secret>",
    "--shared-logs-dir <path>",
    "--python <path>",
    "--dry-run",
    "-h, --help",
)


def write_tool(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture
def guest(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    calls = tmp_path / "calls.jsonl"
    for tool in SYSTEM_TOOLS:
        (bin_dir / tool).symlink_to(shutil.which(tool))

    def link(tool, target=None):
        (bin_dir / tool).symlink_to(target or shutil.which(tool))

    def fake(tool, body=""):
        return write_tool(
            bin_dir / tool,
            "import json, sys\n"
            f"with open({str(calls)!r}, 'a') as fh:\n"
            f"    fh.write(json.dumps([{tool!r}, *sys.argv[1:]]) + '\\n')\n" + body,
        )

    def recorded():
        if not calls.exists():
            return []
        return [json.loads(line) for line in calls.read_text().splitlines()]

    def run(*args, env=None, script=SCRIPT):
        return subprocess.run(
            ["/bin/bash", str(script), *args],
            env={"PATH": str(bin_dir), "HOME": str(home), **(env or {})},
            capture_output=True,
            text=True,
            check=False,
        )

    return SimpleNamespace(
        bin=bin_dir,
        home=home,
        root=tmp_path,
        link=link,
        fake=fake,
        recorded=recorded,
        run=run,
    )


def read_text_or_none(path: Path):
    return path.read_text(encoding="utf-8") if path.is_file() else None


def section(stdout: str, title: str) -> list[str]:
    lines = stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if title in line)
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("=== ")),
        len(lines),
    )
    return [line for line in lines[start + 1 : end] if line]


def host_command(stdout: str) -> list[str]:
    lines = stdout.splitlines()
    start = lines.index("Run this command on the HOST Mac:") + 1
    block = []
    for line in lines[start:]:
        block.append(line)
        if not line.endswith("\\"):
            break
    return shlex.split(" ".join(line.rstrip("\\") for line in block))


def field(stdout: str, label: str) -> str:
    prefix = f"{label}: "
    return next(
        line[len(prefix) :] for line in stdout.splitlines() if line.startswith(prefix)
    )


def copy_tree(root: Path, *, executor=True, venv=False) -> Path:
    scripts = root / "checkout" / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(SCRIPT, scripts / SCRIPT.name)
    if executor:
        (scripts / "bg_vm_executor.py").write_text("", encoding="utf-8")
    if venv:
        venv_bin = root / "checkout" / ".venv" / "bin"
        venv_bin.mkdir(parents=True)
        write_tool(venv_bin / "python", "")
    return scripts / SCRIPT.name


def test_script_is_an_executable_valid_bash_program():
    syntax = subprocess.run(
        ["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False
    )
    assert (syntax.returncode, syntax.stderr) == (0, "")
    direct = subprocess.run(
        [str(SCRIPT), "--help"], capture_output=True, text=True, check=False
    )
    assert direct.returncode == 0
    assert direct.stdout.startswith("Usage: bg_utm_guest_setup.sh [options]\n")


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_lists_every_option_and_changes_nothing(guest, flag):
    result = guest.run(flag)
    assert (result.returncode, result.stderr) == (0, "")
    assert result.stdout.startswith("Usage: bg_utm_guest_setup.sh [options]\n")
    for option in OPTIONS:
        assert f"  {option}" in result.stdout
    assert "===" not in result.stdout
    assert list(guest.home.iterdir()) == []


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--bogus"], "Error: unknown argument: --bogus"),
        (["--dry-run", "extra"], "Error: unknown argument: extra"),
        (["--log-config"], "Error: --log-config requires a path"),
        (["--host"], "Error: --host requires an address"),
        (["--port"], "Error: --port requires a port"),
        (["--token"], "Error: --token requires a value"),
        (["--shared-logs-dir"], "Error: --shared-logs-dir requires a path"),
        (["--python"], "Error: --python requires a path"),
    ],
)
def test_invalid_arguments_exit_2_before_any_change(guest, args, error):
    result = guest.run(*args)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.splitlines()[0] == error
    assert list(guest.home.iterdir()) == []


@pytest.mark.parametrize("unknown", [True, False])
def test_only_unknown_arguments_print_the_usage(guest, unknown):
    result = guest.run("--bogus" if unknown else "--token")
    assert ("Usage: bg_utm_guest_setup.sh" in result.stderr) is unknown


def test_log_config_is_written_with_power_and_zone_file_printing(guest):
    target = guest.root / "Blizzard" / "Hearthstone" / "log.config"
    result = guest.run("--log-config", str(target), "--token", "tok")
    assert (result.returncode, result.stderr) == (0, "")
    assert target.read_text(encoding="utf-8") == LOG_CONFIG_TEXT
    assert section(result.stdout, "[2/3]") == [
        f"Wrote Hearthstone log.config -> {target}"
    ]
    diagnosis = check_log_config(target)
    assert diagnosis["ready"] is True
    assert diagnosis["power_section"] is True
    assert diagnosis["file_printing"] is True
    assert list(target.parent.iterdir()) == [target]


def test_log_config_defaults_to_the_home_preferences_path(guest):
    result = guest.run("--token", "tok")
    target = guest.home / "Library/Preferences/Blizzard/Hearthstone/log.config"
    assert result.returncode == 0
    assert target.read_text(encoding="utf-8") == LOG_CONFIG_TEXT
    assert check_log_config(target)["ready"] is True


def test_existing_log_config_is_backed_up_before_overwrite(guest):
    target = guest.root / "log.config"
    target.write_text("[Zone]\nLogLevel=1\n", encoding="utf-8")
    result = guest.run("--log-config", str(target), "--token", "tok")
    assert result.returncode == 0
    backups = sorted(guest.root.glob("log.config.bak.*"))
    assert len(backups) == 1
    assert re.fullmatch(r"log\.config\.bak\.\d{8}_\d{6}", backups[0].name)
    assert backups[0].read_text(encoding="utf-8") == "[Zone]\nLogLevel=1\n"
    assert target.read_text(encoding="utf-8") == LOG_CONFIG_TEXT
    assert section(result.stdout, "[2/3]") == [
        f"Backed up existing log.config -> {backups[0]}",
        f"Wrote Hearthstone log.config -> {target}",
    ]


@pytest.mark.parametrize(
    ("flag", "message"),
    [
        ("--skip-log-config", "Skipped writing log.config (--skip-log-config)."),
        (
            "--dry-run",
            "[dry-run] Would write {target} with [Power] and [Zone] "
            "(Verbose=true, FilePrinting=true)",
        ),
    ],
)
@pytest.mark.parametrize("existing", [None, "[Zone]\n"])
def test_log_config_is_untouched_when_skipped_or_dry_run(
    guest, flag, message, existing
):
    target = guest.root / "prefs" / "log.config"
    if existing is not None:
        target.parent.mkdir()
        target.write_text(existing, encoding="utf-8")
    result = guest.run(flag, "--log-config", str(target), "--token", "tok")
    assert result.returncode == 0
    assert section(result.stdout, "[2/3]") == [message.format(target=target)]
    assert read_text_or_none(target) == existing
    assert not list(guest.root.glob("prefs/log.config.bak.*"))


def test_proxy_removal_runs_the_uninstall_commands_as_root(guest):
    guest.fake("sudo")
    result = guest.run("--remove-proxy", "--skip-log-config", "--token", "tok")
    assert (result.returncode, result.stderr) == (0, "")
    assert guest.recorded() == [["sudo", *command] for command in UNINSTALL_COMMANDS]
    assert section(result.stdout, "[1/3]") == [
        "Removing sing-box proxy (matching proxy-setup/uninstall.sh)...",
        "sing-box removed and Ethernet DNS/IPv6 reset.",
    ]


def test_proxy_removal_survives_failing_bootout_and_killall(guest):
    guest.fake(
        "sudo",
        "sys.exit(1 if sys.argv[1] in ('launchctl', 'killall') else 0)\n",
    )
    result = guest.run("--remove-proxy", "--skip-log-config", "--token", "tok")
    assert result.returncode == 0
    assert len(guest.recorded()) == len(UNINSTALL_COMMANDS)


def test_proxy_removal_aborts_when_a_required_step_fails(guest):
    guest.fake("sudo", "sys.exit(1 if sys.argv[1] == 'networksetup' else 0)\n")
    result = guest.run("--remove-proxy", "--skip-log-config", "--token", "tok")
    assert result.returncode == 1
    assert guest.recorded() == [["sudo", *c] for c in UNINSTALL_COMMANDS[:4]]
    assert "[2/3]" not in result.stdout


def test_proxy_removal_dry_run_only_prints_the_commands(guest):
    guest.fake("sudo")
    result = guest.run("--remove-proxy", "--dry-run", "--token", "tok")
    assert result.returncode == 0
    assert guest.recorded() == []
    assert section(result.stdout, "[1/3]") == [
        "Removing sing-box proxy (matching proxy-setup/uninstall.sh)...",
        *[f"[dry-run] sudo {shlex.join(command)} " for command in UNINSTALL_COMMANDS],
        "sing-box removed and Ethernet DNS/IPv6 reset.",
    ]


def test_proxy_check_without_removal_reports_the_host_state(guest):
    guest.fake("sudo")
    result = guest.run("--skip-log-config", "--token", "tok")
    assert result.returncode == 0
    assert guest.recorded() == []
    found = [f"  - {path}" for path, present in SINGBOX_ARTIFACTS if present(path)]
    expected = (
        [
            "WARNING: Detected sing-box proxy artifacts:",
            *found,
            "Re-run with --remove-proxy to uninstall sing-box and restore direct "
            "Ethernet networking.",
        ]
        if found
        else ["No sing-box proxy installation detected."]
    )
    assert section(result.stdout, "[1/3]") == expected


@pytest.mark.parametrize(
    ("args", "env", "tools", "token"),
    [
        (
            ["--token", "tok-test-999"],
            {"BG_VM_EXECUTOR_TOKEN": "env-tok"},
            (),
            "tok-test-999",
        ),
        ([], {"BG_VM_EXECUTOR_TOKEN": "env-tok"}, ("openssl",), "env-tok"),
        ([], {"BG_VM_EXECUTOR_TOKEN": ""}, ("openssl",), r"[0-9a-f]{48}"),
        ([], {}, ("python3",), r"[0-9a-f]{48}"),
        ([], {}, (), r"bg-vm-token-\d+"),
    ],
    ids=["flag", "env", "openssl", "python3", "timestamp"],
)
def test_auth_token_comes_from_flag_env_or_a_generator(guest, args, env, tools, token):
    for tool in tools:
        guest.link(tool, sys.executable if tool == "python3" else None)
    result = guest.run("--skip-log-config", *args, env=env)
    assert (result.returncode, result.stderr) == (0, "")
    printed = field(result.stdout, "Auth Token     ")
    assert re.fullmatch(token, printed)
    command = host_command(result.stdout)
    assert command[command.index("--vm-token") + 1] == printed


def test_generated_tokens_differ_between_runs(guest):
    guest.link("openssl")
    tokens = {
        field(guest.run("--skip-log-config").stdout, "Auth Token     ")
        for _ in range(2)
    }
    assert len(tokens) == 2


IFCONFIG_EN0 = (
    "en0: flags=8863<UP,BROADCAST,SMART,RUNNING> mtu 1500\n"
    "\tinet 127.0.0.1 netmask 0xff000000\n"
    "\tinet 192.168.64.9 netmask 0xffffff00 broadcast 192.168.64.255\n"
)


@pytest.mark.parametrize(
    ("ipconfig", "ifconfig", "ip"),
    [
        ({"en0": "192.168.64.2", "en1": "10.0.0.5"}, None, "192.168.64.2"),
        ({"en1": "10.0.0.5"}, IFCONFIG_EN0, "10.0.0.5"),
        ({}, IFCONFIG_EN0, "192.168.64.9"),
        (None, IFCONFIG_EN0, "192.168.64.9"),
        ({}, "en0: flags=0\n\tinet 127.0.0.1 netmask 0xff000000\n", "<vm-ip>"),
        (None, None, "<vm-ip>"),
    ],
    ids=["en0", "en1", "ifconfig_after_ipconfig", "ifconfig_only", "loopback", "none"],
)
def test_vm_ip_falls_back_from_en0_to_en1_to_ifconfig(guest, ipconfig, ifconfig, ip):
    if ipconfig is not None:
        guest.fake(
            "ipconfig",
            f"addr = {ipconfig!r}.get(sys.argv[2])\n"
            "print(addr) if addr else sys.exit(1)\n",
        )
    if ifconfig is not None:
        guest.fake("ifconfig", f"sys.stdout.write({ifconfig!r})\n")
    result = guest.run("--skip-log-config", "--token", "tok", "--port", "9000")
    assert (result.returncode, result.stderr) == (0, "")
    assert field(result.stdout, "VM LAN IP (en0)") == ip
    command = host_command(result.stdout)
    assert command[command.index("--vm-url") + 1] == f"http://{ip}:9000"


def test_host_launch_command_is_accepted_by_run_bg_online_rl(guest):
    guest.fake("ipconfig", "print('192.168.64.2')\n")
    result = guest.run(
        "--skip-log-config",
        "--token",
        "tok-test-999",
        "--shared-logs-dir",
        "/Volumes/UTMShare/Logs",
    )
    command = host_command(result.stdout)
    assert command[:3] == [
        "PYTHONPATH=.",
        ".venv/bin/python",
        "scripts/run_bg_online_rl.py",
    ]
    args = build_arg_parser().parse_args(command[3:])
    assert args.mode == "vm"
    assert args.archon_url == "http://127.0.0.1:8000"
    assert args.vm_url == "http://192.168.64.2:8765"
    assert args.vm_token == "tok-test-999"
    assert args.power_log == Path("/Volumes/UTMShare/Logs")
    assert args.duplex is True
    assert args.multimodal_train is True


def test_network_section_reports_bind_address_token_and_host_command(guest):
    result = guest.run(
        "--skip-log-config", "--host", "127.0.0.1", "--port", "9100", "--token", "t"
    )
    assert section(result.stdout, "[3/3]") == [
        "VM LAN IP (en0): <vm-ip>",
        "Executor Listen: http://127.0.0.1:9100",
        "Auth Token     : t",
        "Ensure inside macOS.utm:",
        "  1. System Settings -> Privacy & Security -> Accessibility & Screen "
        "Recording",
        "     are enabled for Terminal / Python (or BGExecutor.app).",
        "  2. Hearthstone Logs are shared with the host Mac (UTM Shared Directory / "
        "SMB).",
        "  3. Restart Hearthstone once after writing log.config so Power.log starts "
        "writing.",
        "Run this command on the HOST Mac:",
        "  PYTHONPATH=. .venv/bin/python scripts/run_bg_online_rl.py \\",
        "    --mode vm \\",
        "    --archon-url http://127.0.0.1:8000 \\",
        "    --vm-url http://<vm-ip>:9100 \\",
        "    --vm-token t \\",
        "    --power-log <shared-logs-dir> \\",
        "    --duplex \\",
        "    --multimodal-train",
    ]


def test_start_executor_dry_run_prints_a_reparseable_exec_line(guest):
    result = guest.run(
        "--dry-run",
        "--start-executor",
        "--python",
        "/opt/my py/python3",
        "--port",
        "9100",
        "--token",
        "tok with 'quotes'",
    )
    assert (result.returncode, result.stderr) == (0, "")
    lines = result.stdout.splitlines()
    assert lines[-2] == (
        "Starting bg_vm_executor.py on 0.0.0.0:9100 with bearer token auth..."
    )
    prefix = "[dry-run] exec "
    assert lines[-1].startswith(prefix)
    assert shlex.split(lines[-1][len(prefix) :]) == [
        "/opt/my py/python3",
        str(EXECUTOR),
        "--host",
        "0.0.0.0",
        "--port",
        "9100",
        "--token",
        "tok with 'quotes'",
    ]


def test_start_executor_execs_the_executor_with_bind_and_token(guest):
    python = guest.fake("python-for-vm")
    result = guest.run(
        "--skip-log-config",
        "--start-executor",
        "--python",
        str(python),
        "--host",
        "127.0.0.1",
        "--token",
        "tok-test-999",
    )
    assert (result.returncode, result.stderr) == (0, "")
    assert guest.recorded() == [
        [
            "python-for-vm",
            str(EXECUTOR),
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--token",
            "tok-test-999",
        ]
    ]


@pytest.mark.parametrize(
    ("venv", "path_python", "interpreter"),
    [
        (True, True, "{checkout}/.venv/bin/python"),
        (False, True, "{bin}/python3"),
    ],
    ids=["checkout_venv", "path_python3"],
)
def test_start_executor_resolves_python_from_venv_then_path(
    guest, venv, path_python, interpreter
):
    script = copy_tree(guest.root, venv=venv)
    if path_python:
        guest.link("python3", sys.executable)
    result = guest.run("--dry-run", "--start-executor", "--token", "t", script=script)
    assert result.returncode == 0
    executable = shlex.split(result.stdout.splitlines()[-1])[2]
    assert executable == interpreter.format(
        checkout=guest.root / "checkout", bin=guest.bin
    )


@pytest.mark.parametrize(
    ("executor", "error"),
    [
        (False, "Error: cannot find {scripts}/bg_vm_executor.py"),
        (True, "Error: python3 not found; specify --python <path>."),
    ],
)
def test_start_executor_fails_without_its_script_or_an_interpreter(
    guest, executor, error
):
    script = copy_tree(guest.root, executor=executor)
    result = guest.run("--dry-run", "--start-executor", "--token", "t", script=script)
    assert result.returncode == 1
    assert result.stderr.strip() == error.format(scripts=script.parent)
    assert "Starting bg_vm_executor.py" not in result.stdout
