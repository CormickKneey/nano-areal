#!/usr/bin/env python3
"""Build a standalone permission-isolated macOS `BGExecutor.app` bundle.

macOS TCC (Accessibility & Screen Recording) attributes permissions to the
launching app bundle's Mach-O executable and `CFBundleIdentifier`. Packaging
`scripts/bg_vm_executor.py` inside `BGExecutor.app` isolates Accessibility and
Screen Recording grants to `tech.cormick.bg-executor` instead of Orca or shells.

Usage:
    python3 scripts/build_bg_executor_app.py \\
        --out /Volumes/workspace/bg-rl-live/BGExecutor.app
"""

from __future__ import annotations

import argparse
import json
import plistlib
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_BUNDLE_ID = "tech.cormick.bg-executor"
DEFAULT_APP_NAME = "BGExecutor"
DEFAULT_VENV_PYTHON = Path("/Volumes/workspace/github/nano-areal/.venv/bin/python")
DEFAULT_OUT_PATH = Path("/Volumes/workspace/bg-rl-live/BGExecutor.app")


def _c_escape(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def _render_c_stub(
    *,
    python_path: str,
    script_path: str,
    repo_root: str,
    default_host: str,
    default_port: int,
) -> str:
    return f'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {{
    const char *python_path = "{_c_escape(python_path)}";
    const char *script_path = "{_c_escape(script_path)}";
    const char *repo_root = "{_c_escape(repo_root)}";
    const char *default_host = "{_c_escape(default_host)}";
    const char *default_port = "{int(default_port)}";

    const char *existing_pypath = getenv("PYTHONPATH");
    if (existing_pypath && existing_pypath[0] != '\\0') {{
        size_t len = strlen(repo_root) + 1 + strlen(existing_pypath) + 1;
        char *combined = (char *)malloc(len);
        if (combined) {{
            snprintf(combined, len, "%s:%s", repo_root, existing_pypath);
            setenv("PYTHONPATH", combined, 1);
            free(combined);
        }}
    }} else {{
        setenv("PYTHONPATH", repo_root, 1);
    }}

    /* Forward extra CLI args while supplying default host/port */
    int extra = (argc > 1) ? (argc - 1) : 0;
    char **exec_argv = (char **)calloc((size_t)(7 + extra), sizeof(char *));
    if (!exec_argv) {{
        perror("calloc");
        return 1;
    }}
    int idx = 0;
    exec_argv[idx++] = (char *)python_path;
    exec_argv[idx++] = (char *)script_path;
    exec_argv[idx++] = "--host";
    exec_argv[idx++] = (char *)default_host;
    exec_argv[idx++] = "--port";
    exec_argv[idx++] = (char *)default_port;
    for (int i = 1; i < argc; ++i) {{
        exec_argv[idx++] = argv[i];
    }}
    exec_argv[idx] = NULL;

    execv(python_path, exec_argv);
    perror("execv BGExecutor python failed");
    free(exec_argv);
    return 127;
}}
'''


def _render_shell_stub(
    *,
    python_path: str,
    script_path: str,
    repo_root: str,
    default_host: str,
    default_port: int,
) -> str:
    return (
        "#!/bin/sh\n"
        "set -eu\n"
        f'export PYTHONPATH="{repo_root}:${{PYTHONPATH:-}}"\n'
        f'exec "{python_path}" "{script_path}" '
        f'--host "{default_host}" --port "{int(default_port)}" "$@"\n'
    )


def build_info_plist(
    *,
    app_name: str = DEFAULT_APP_NAME,
    bundle_id: str = DEFAULT_BUNDLE_ID,
    version: str = "1.0.0",
) -> dict[str, Any]:
    """Build the Info.plist dictionary for `BGExecutor.app`."""
    return {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleExecutable": app_name,
        "CFBundleIdentifier": bundle_id,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": app_name,
        "CFBundleDisplayName": app_name,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": version,
        "LSMinimumSystemVersion": "13.0",
        "LSUIElement": True,
        "NSHighResolutionCapable": True,
        "NSScreenCaptureUsageDescription": (
            "BGExecutor captures Hearthstone window frames for Battlegrounds RL "
            "full-duplex perception."
        ),
        "NSAppleEventsUsageDescription": (
            "BGExecutor dispatches pointer clicks and drags to Hearthstone during "
            "Battlegrounds RL rollouts."
        ),
    }


def _is_macho_binary(path: Path) -> bool:
    try:
        magic = path.read_bytes()[:4]
    except OSError:
        return False
    return magic in {
        b"\xcf\xfa\xed\xfe",  # MH_MAGIC_64 (little-endian)
        b"\xfe\xed\xfa\xcf",  # MH_CIGAM_64
        b"\xce\xfa\xed\xfe",  # MH_MAGIC
        b"\xca\xfe\xba\xbe",  # FAT_MAGIC
    }


def build_bg_executor_app(
    out_path: Path,
    *,
    python_path: Path | None = None,
    script_path: Path | None = None,
    repo_root: Path | None = None,
    bundle_id: str = DEFAULT_BUNDLE_ID,
    app_name: str = DEFAULT_APP_NAME,
    host: str = "127.0.0.1",
    port: int = 8765,
    use_shell_stub: bool = False,
    codesign: bool = True,
) -> dict[str, Any]:
    """Generate a standalone macOS `.app` bundle for `bg_vm_executor.py`."""
    resolved_root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[1]
    )
    resolved_script = (
        Path(script_path).resolve()
        if script_path is not None
        else (resolved_root / "scripts" / "bg_vm_executor.py").resolve()
    )
    if python_path is not None:
        resolved_python = Path(python_path)
    elif DEFAULT_VENV_PYTHON.exists():
        resolved_python = DEFAULT_VENV_PYTHON
    else:
        resolved_python = Path(sys.executable)

    app_dir = Path(out_path).resolve()
    contents_dir = app_dir / "Contents"
    macos_dir = contents_dir / "MacOS"
    resources_dir = contents_dir / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    plist_path = contents_dir / "Info.plist"
    plist_data = build_info_plist(app_name=app_name, bundle_id=bundle_id)
    plist_path.write_bytes(plistlib.dumps(plist_data, fmt=plistlib.FMT_XML))

    pkginfo_path = contents_dir / "PkgInfo"
    pkginfo_path.write_text("APPL????", encoding="utf-8")

    executable_path = macos_dir / app_name
    clang = None if use_shell_stub else shutil.which("clang")
    compiled_macho = False

    if clang:
        c_source = _render_c_stub(
            python_path=str(resolved_python),
            script_path=str(resolved_script),
            repo_root=str(resolved_root),
            default_host=host,
            default_port=port,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            src_file = Path(tmpdir) / "bg_executor_stub.c"
            src_file.write_text(c_source, encoding="utf-8")
            proc = subprocess.run(
                [
                    clang,
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    str(src_file),
                    "-o",
                    str(executable_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and executable_path.is_file():
                compiled_macho = _is_macho_binary(executable_path)

    if not compiled_macho:
        shell_stub = _render_shell_stub(
            python_path=str(resolved_python),
            script_path=str(resolved_script),
            repo_root=str(resolved_root),
            default_host=host,
            default_port=port,
        )
        executable_path.write_text(shell_stub, encoding="utf-8")

    # Ensure executable bit is set
    mode = executable_path.stat().st_mode
    executable_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    signed = False
    if codesign and sys.platform == "darwin" and shutil.which("codesign"):
        sign_proc = subprocess.run(
            ["codesign", "--force", "--deep", "--sign", "-", str(app_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        signed = sign_proc.returncode == 0

    return {
        "ok": True,
        "app_path": str(app_dir),
        "info_plist": str(plist_path),
        "executable": str(executable_path),
        "bundle_id": bundle_id,
        "is_macho": compiled_macho,
        "signed": signed,
        "python_path": str(resolved_python),
        "script_path": str(resolved_script),
        "host": host,
        "port": int(port),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Destination path for BGExecutor.app",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=None,
        help="Python interpreter path (defaults to repo .venv or sys.executable)",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=None,
        help="Path to scripts/bg_vm_executor.py",
    )
    parser.add_argument("--bundle-id", default=DEFAULT_BUNDLE_ID)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--use-shell-stub",
        action="store_true",
        help="Emit a shell launcher instead of compiling a Mach-O stub with clang",
    )
    parser.add_argument(
        "--no-codesign",
        action="store_true",
        help="Skip ad-hoc codesign on macOS",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = build_bg_executor_app(
        args.out,
        python_path=args.python,
        script_path=args.script,
        bundle_id=args.bundle_id,
        host=args.host,
        port=args.port,
        use_shell_stub=args.use_shell_stub,
        codesign=not args.no_codesign,
    )
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
