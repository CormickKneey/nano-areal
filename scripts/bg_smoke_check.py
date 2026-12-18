#!/usr/bin/env python3
"""Step 0 read-only smoke check for Hearthstone Battlegrounds Online RL on macOS.

Strictly read-only: NEVER launches Hearthstone, NEVER modifies `log.config`,
NEVER modifies UTM VM configs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from nano_areal.battlegrounds.executor import (
    check_accessibility_trusted,
    detect_hearthstone_window_bounds,
)
from nano_areal.battlegrounds.power_log import (
    check_log_config,
    discover_default_power_log,
    discover_latest_power_log,
)

DEFAULT_HS_PATH = Path("/Volumes/workspace/Game/Hearthstone")
DEFAULT_UTM_DIR = Path("/Volumes/workspace/VirtualMachines/UTM")


def _find_model_dir(name: str, repo_root: Path) -> Path | None:
    candidates = [
        repo_root / ".s1-cache" / "models" / name,
        Path("/Volumes/workspace/github/nano-areal/.s1-cache/models") / name,
    ]
    for path in candidates:
        if path.is_dir() and (path / "config.json").is_file():
            return path
    return None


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
    for mod in ("torch", "mlx", "mlx_vlm", "transformers", "httpx", "openai", "Quartz"):
        modules[mod] = importlib.util.find_spec(mod) is not None
    mps_available = False
    if modules["torch"]:
        try:
            import torch

            mps_available = bool(torch.backends.mps.is_available())
        except Exception:
            mps_available = False
    return {"modules": modules, "mps_available": mps_available}


def _quick_dry_run_inference_timing(model_dir: Path) -> dict[str, Any]:
    """Optional read-only dry-run MLX timing on a synthetic Battlegrounds prompt."""
    t0 = time.monotonic()
    try:
        import mlx.core as mx
        from mlx_vlm import load, stream_generate
    except ImportError as exc:
        return {"ran": False, "error": f"MLX not installed: {exc}"}

    model, processor = load(str(model_dir))
    load_s = time.monotonic() - t0
    tokenizer = processor.tokenizer
    messages = [
        {
            "role": "system",
            "content": "Output <think>brief</think>\n<action>0</action>",
        },
        {
            "role": "user",
            "content": (
                "T1 Gold=3/3 Shop: 1:Alleycat 1/1 3g\n"
                "Actions:\n[0] BUY Alleycat\n[1] END_TURN"
            ),
        },
    ]
    prompt_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    t1 = time.monotonic()
    tokens = []
    text = []
    for chunk in stream_generate(
        model,
        processor,
        "",
        input_ids=mx.array([prompt_ids]),
        max_tokens=32,
        temperature=1.0,
    ):
        text.append(chunk.text)
        if chunk.token is not None:
            tokens.append(int(chunk.token))
    gen_s = time.monotonic() - t1
    return {
        "ran": True,
        "load_seconds": round(load_s, 3),
        "gen_seconds": round(gen_s, 3),
        "tokens_generated": len(tokens),
        "tokens_per_sec": round(len(tokens) / max(gen_s, 1e-6), 2),
        "sample_output": "".join(text)[:120],
    }


def run_smoke_check(
    *,
    hs_path: Path = DEFAULT_HS_PATH,
    utm_dir: Path = DEFAULT_UTM_DIR,
    log_config_path: Path | None = None,
    power_log_dir: Path | None = None,
    quick_inference: bool = False,
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    infer_model = _find_model_dir("Qwen3-VL-4B-Instruct-4bit", repo_root)
    train_model = _find_model_dir("Qwen3-VL-4B-Instruct", repo_root)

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
        "models": {
            "infer_4bit_found": infer_model is not None,
            "infer_4bit_path": str(infer_model) if infer_model else None,
            "train_bf16_found": train_model is not None,
            "train_bf16_path": str(train_model) if train_model else None,
        },
        "python_stack": _check_python_stack(),
    }

    if quick_inference:
        if infer_model is not None:
            report["quick_inference"] = _quick_dry_run_inference_timing(infer_model)
        else:
            report["quick_inference"] = {
                "ran": False,
                "error": "Qwen3-VL-4B-Instruct-4bit not found locally",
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
    md = report["models"]
    print(
        f"[{mark(md['infer_4bit_found'])}] Infer model (4bit)  : "
        f"{md['infer_4bit_path'] or 'not found'}"
    )
    print(
        f"[{mark(md['train_bf16_found'])}] Train model (bf16)  : "
        f"{md['train_bf16_path'] or 'not found'}"
    )
    ps = report["python_stack"]
    mods = ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in ps["modules"].items())
    print(
        f"[{mark(ps['mps_available'])}] PyTorch MPS / Stack : "
        f"mps={ps['mps_available']} | {mods}"
    )
    if "quick_inference" in report:
        qi = report["quick_inference"]
        print(f"[INFO] Quick inference     : {json.dumps(qi)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hs-path", type=Path, default=DEFAULT_HS_PATH)
    parser.add_argument("--utm-dir", type=Path, default=DEFAULT_UTM_DIR)
    parser.add_argument("--log-config", type=Path, default=None)
    parser.add_argument("--power-log-dir", type=Path, default=None)
    parser.add_argument(
        "--quick-inference",
        action="store_true",
        help="Run a quick local MLX 4-bit timing probe on a synthetic BG prompt",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args(argv)

    report = run_smoke_check(
        hs_path=args.hs_path,
        utm_dir=args.utm_dir,
        log_config_path=args.log_config,
        power_log_dir=args.power_log_dir,
        quick_inference=args.quick_inference,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_human(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
