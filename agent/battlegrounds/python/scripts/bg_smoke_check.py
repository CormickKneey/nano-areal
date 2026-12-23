#!/usr/bin/env python3
"""Step 0 read-only smoke check for Hearthstone Battlegrounds Online RL on macOS.

Strictly read-only: NEVER launches Hearthstone, NEVER modifies `log.config`,
NEVER modifies UTM VM configs. Also probes the archon server the online-RL
driver talks to (`GET /health` and `GET /v1/models`, `--archon-url`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx

from skydive.archon import DEFAULT_ARCHON_URL
from skydive.executor import (
    check_accessibility_trusted,
    detect_hearthstone_window_bounds,
)
from skydive.power_log import (
    check_log_config,
    discover_default_power_log,
    discover_latest_power_log,
)

DEFAULT_HS_PATH = Path("/Volumes/workspace/Game/Hearthstone")
DEFAULT_UTM_DIR = Path("/Volumes/workspace/VirtualMachines/UTM")


def _check_archon(
    archon_url: str, api_key: str | None = None, timeout_s: float = 3.0
) -> dict[str, Any]:
    """Read-only archon probe: `GET /health` and `GET /v1/models`."""
    root = archon_url.strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    report: dict[str, Any] = {
        "url": root,
        "healthy": False,
        "models": [],
        "error": None,
    }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as http:
            health = http.get(f"{root}/health")
            report["healthy"] = health.status_code == 200
            if not report["healthy"]:
                report["error"] = f"/health -> HTTP {health.status_code}"
                return report
            models = http.get(f"{root}/v1/models", headers=headers)
            if models.status_code != 200:
                report["error"] = (
                    f"/v1/models -> HTTP {models.status_code}: {models.text[:200]}"
                )
                return report
            data = models.json().get("data") or []
            report["models"] = [
                str(m.get("id")) for m in data if isinstance(m, dict) and m.get("id")
            ]
    except (httpx.HTTPError, ValueError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


def _check_ffmpeg_videotoolbox() -> dict[str, Any]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return {"available": False, "ffmpeg_path": None, "h264_videotoolbox": False}
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        has_vt = "h264_videotoolbox" in (proc.stdout + proc.stderr)
    except Exception as exc:
        return {
            "available": True,
            "ffmpeg_path": ffmpeg_bin,
            "h264_videotoolbox": False,
            "error": str(exc),
        }
    return {
        "available": True,
        "ffmpeg_path": ffmpeg_bin,
        "h264_videotoolbox": has_vt,
    }


def _check_python_stack() -> dict[str, Any]:
    modules = {}
    for mod in ("httpx", "openai", "numpy", "PIL", "Quartz", "AppKit"):
        modules[mod] = importlib.util.find_spec(mod) is not None
    required_ok = all(modules[m] for m in ("httpx", "openai", "numpy", "PIL"))
    return {"modules": modules, "required_ok": required_ok}


def run_smoke_check(
    *,
    hs_path: Path = DEFAULT_HS_PATH,
    utm_dir: Path = DEFAULT_UTM_DIR,
    log_config_path: Path | None = None,
    power_log_dir: Path | None = None,
    archon_url: str | None = DEFAULT_ARCHON_URL,
    archon_api_key: str | None = None,
) -> dict[str, Any]:
    utm_bundle = utm_dir / "macOS.utm"
    latest_log = (
        discover_latest_power_log(power_log_dir)
        if power_log_dir is not None
        else discover_default_power_log()
    )
    accessibility_trusted = check_accessibility_trusted()
    hs_window = detect_hearthstone_window_bounds()

    report: dict[str, Any] = {
        "hearthstone_install": {
            "path": str(hs_path),
            "exists": hs_path.exists(),
        },
        "log_config": check_log_config(log_config_path),
        "latest_power_log": {
            "found": latest_log is not None,
            "path": str(latest_log) if latest_log else None,
        },
        "accessibility_trusted": accessibility_trusted,
        "hearthstone_window": (
            {"found": True, **hs_window.to_dict()}
            if hs_window is not None
            else {"found": False}
        ),
        "utm_vm": {
            "utm_dir": str(utm_dir),
            "utm_dir_exists": utm_dir.is_dir(),
            "macos_utm_exists": utm_bundle.exists(),
            "macos_utm_path": str(utm_bundle),
        },
        "ffmpeg": _check_ffmpeg_videotoolbox(),
        "archon": (
            _check_archon(archon_url, archon_api_key)
            if archon_url
            else {"url": None, "healthy": False, "models": [], "error": "skipped"}
        ),
        "python_stack": _check_python_stack(),
    }
    return report


def _print_human(report: dict[str, Any]) -> None:
    def mark(ok: bool) -> str:
        return "OK  " if ok else "MISS"

    print("=== Hearthstone Battlegrounds Online RL — Step 0 Smoke Check ===")
    hs = report["hearthstone_install"]
    print(f"[{mark(hs['exists'])}] Hearthstone install : {hs['path']}")
    lc = report["log_config"]
    print(
        f"[{mark(lc['ready'])}] log.config [Power]  : {lc['path']} "
        f"(exists={lc['exists']}, power={lc['power_section']}, "
        f"file_printing={lc['file_printing']})"
    )
    pl = report["latest_power_log"]
    print(f"[{mark(pl['found'])}] Latest Power.log    : {pl['path'] or 'not found'}")
    ax = report.get("accessibility_trusted")
    ax_label = "yes" if ax is True else ("no" if ax is False else "n/a")
    print(f"[{mark(ax is True)}] Accessibility trust : {ax_label}")
    win = report.get("hearthstone_window", {})
    if win.get("found"):
        print(
            f"[{mark(True)}] Hearthstone window  : "
            f"{win['width']:.0f}x{win['height']:.0f} "
            f"at ({win['offset_x']:.0f}, {win['offset_y']:.0f})"
        )
    else:
        print(f"[{mark(False)}] Hearthstone window  : not detected")
    utm = report["utm_vm"]
    print(
        f"[{mark(utm['macos_utm_exists'])}] UTM macOS.utm       : "
        f"{utm['macos_utm_path']} (dir_exists={utm['utm_dir_exists']})"
    )
    ff = report["ffmpeg"]
    print(
        f"[{mark(ff['h264_videotoolbox'])}] ffmpeg VideoToolbox : "
        f"{ff['ffmpeg_path'] or 'not found'} "
        f"(h264_videotoolbox={ff['h264_videotoolbox']})"
    )
    ar = report["archon"]
    ar_detail = (
        f"models={','.join(ar['models']) or '-'}"
        if ar["healthy"] and not ar["error"]
        else f"error={ar['error']}"
    )
    print(
        f"[{mark(bool(ar['healthy'] and not ar['error']))}] archon server       : "
        f"{ar['url'] or 'not checked'} ({ar_detail})"
    )
    ps = report["python_stack"]
    mods = ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in ps["modules"].items())
    print(f"[{mark(ps['required_ok'])}] Python stack        : {mods}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hs-path", type=Path, default=DEFAULT_HS_PATH)
    parser.add_argument("--utm-dir", type=Path, default=DEFAULT_UTM_DIR)
    parser.add_argument("--log-config", type=Path, default=None)
    parser.add_argument("--power-log-dir", type=Path, default=None)
    parser.add_argument(
        "--archon-url",
        default=DEFAULT_ARCHON_URL,
        help="archon server root probed via GET /health and /v1/models",
    )
    parser.add_argument(
        "--archon-api-key",
        default=os.environ.get("ARCHON_API_KEY"),
        help="archon API key (default: $ARCHON_API_KEY)",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args(argv)

    report = run_smoke_check(
        hs_path=args.hs_path,
        utm_dir=args.utm_dir,
        log_config_path=args.log_config,
        power_log_dir=args.power_log_dir,
        archon_url=args.archon_url,
        archon_api_key=args.archon_api_key,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_human(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
