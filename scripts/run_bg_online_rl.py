#!/usr/bin/env python3
"""24/7 Hearthstone Battlegrounds Online RL Runner on nano-areal.

Memory-safe sequential cycle for Apple Silicon M4 32GB:
  1. Start MLX inference server (Qwen3-VL-4B-Instruct-4bit + active LoRA) + Proxy
  2. Play N matches (default N=4) via OpenAIProxyWorkflow(BattlegroundsAgent)
  3. Pause matchmaking -> stop Proxy + MLX server to reclaim unified memory
  4. Run bounded --text-only-load LoRA update (GRPO / Dr.GRPO / CISPO / GSPO)
     with turn-bucket group_ids (early/mid/late)
  5. Atomically export new LoRA adapter -> log bg_training_steps
  6. Restart MLX server with new LoRA -> resume matchmaking
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import logging
import os
import re
import resource
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import torch

from nano_areal.archon.losses import compute_policy_loss, group_advantages
from nano_areal.archon.trainer import Trajectory
from nano_areal.battlegrounds.agent import BattlegroundsAgent
from nano_areal.battlegrounds.dataset import BattlegroundsSFTDatasetRecorder
from nano_areal.battlegrounds.duplex import (
    build_duplex_telemetry,
    build_stream_telemetry,
    validate_bilibili_room_id,
)
from nano_areal.battlegrounds.executor import create_executor
from nano_areal.battlegrounds.playbook import PlaybookStore
from nano_areal.battlegrounds.power_log import PowerLogTailer
from nano_areal.battlegrounds.reward import build_turn_group_ids
from nano_areal.battlegrounds.telemetry import (
    SupabaseTelemetryClient,
    normalize_telemetry_algorithm,
    read_live_stream_url,
    validate_live_stream_url,
)
from nano_areal.engine.proxy import OpenAIProxyServer, OpenAIProxyWorkflow
from nano_areal.engine.types import cleanup_tensor_file, load_tensor_file

logger = logging.getLogger(__name__)

ALGORITHM_MAP: dict[str, str] = {
    "grpo": "grpo",
    "dr_grpo": "drgrpo",
    "drgrpo": "drgrpo",
    "cispo": "cispo",
    "gspo": "gspo",
}


def normalize_algorithm(name: str) -> str:
    key = name.strip().lower()
    if key not in ALGORITHM_MAP:
        raise ValueError(
            f"Unsupported algorithm {name!r}; choose from {sorted(ALGORITHM_MAP)}"
        )
    return ALGORITHM_MAP[key]


def subsample_trajectories(
    trajectories: list[Trajectory],
    max_trajs: int,
) -> list[Trajectory]:
    """Subsample trajectories evenly while preserving start/end & reward contrast."""
    if max_trajs <= 0 or len(trajectories) <= max_trajs:
        return list(trajectories)
    if max_trajs == 1:
        return [trajectories[-1]]

    n = len(trajectories)
    indices = [round(i * (n - 1) / (max_trajs - 1)) for i in range(max_trajs)]

    # Ensure nonzero reward contrast is preserved if the full batch had contrast
    full_rewards = {round(float(t.reward), 6) for t in trajectories}
    sel_rewards = {round(float(trajectories[i].reward), 6) for i in indices}
    if len(full_rewards) > 1 and len(sel_rewards) <= 1 and max_trajs >= 3:
        base_r = float(trajectories[indices[0]].reward)
        chosen_set = set(indices)
        best_idx = max(
            (i for i in range(n) if i not in chosen_set),
            key=lambda i: abs(float(trajectories[i].reward) - base_r),
        )
        # Replace the interior index closest to best_idx (keeping first & last intact)
        replace_slot = min(
            range(1, len(indices) - 1),
            key=lambda slot: abs(indices[slot] - best_idx),
        )
        indices[replace_slot] = best_idx
        indices.sort()

    return [trajectories[i] for i in indices]


def _wait_port_closed(host: str, port: int, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.25):
                pass
        except OSError:
            return
        time.sleep(0.2)


def _peak_memory_gb() -> float:
    if torch.backends.mps.is_available():
        try:
            return float(torch.mps.driver_allocated_memory()) / (1024.0**3)
        except Exception:
            pass
    # macOS ru_maxrss is in bytes
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss) / (1024.0**3)


RUNNER_STATE_FILENAME = "runner_state.json"
_ADAPTER_VERSION_RE = re.compile(r"^adapter-v(\d+)\.safetensors$")
_PEFT_VERSION_RE = re.compile(r"^peft-v(\d+)$")
_PEFT_KEY_RE = re.compile(
    r"^base_model\.model\.model\.language_model\.layers\.(\d+)\."
    r"self_attn\.(q_proj|v_proj)\.lora_([AB])\.weight$"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_policy_version(value: Any) -> int:
    """Parse an int or `'vN'` policy version string into a non-negative int."""
    if value is None:
        return 0
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    text = str(value).strip()
    if text.lower().startswith("v"):
        text = text[1:].strip()
    try:
        return max(0, int(text))
    except ValueError:
        return 0


def load_runner_state(output_dir: Path) -> dict[str, Any] | None:
    """Load `<output>/runner_state.json` if present and valid JSON."""
    state_path = Path(output_dir) / RUNNER_STATE_FILENAME
    if not state_path.is_file():
        return None
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "Failed reading %s (will fall back to checkpoint scan): %s",
            state_path,
            exc,
        )
        return None
    if not isinstance(raw, dict):
        logger.warning("Ignoring non-object runner_state.json at %s", state_path)
        return None
    return raw


def save_runner_state(
    output_dir: Path,
    *,
    policy_version: int,
    completed_cycles: int,
    total_matches: int,
    latest_adapter_path: Path | str | None,
    training_step: int | None = None,
    latest_peft_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Atomically persist `<output>/runner_state.json` after each RL update."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "policy_version": int(policy_version),
        "training_step": int(
            completed_cycles if training_step is None else training_step
        ),
        "completed_cycles": int(completed_cycles),
        "total_matches": int(total_matches),
        "latest_adapter_path": str(latest_adapter_path) if latest_adapter_path else "",
        "latest_peft_dir": str(latest_peft_dir) if latest_peft_dir else "",
        "updated_at": _utc_now(),
    }
    state_path = out / RUNNER_STATE_FILENAME
    tmp_path = out / f".{RUNNER_STATE_FILENAME}.tmp"
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
    tmp_path.replace(state_path)
    return payload


def _infer_latest_checkpoint_version(output_dir: Path) -> int:
    """Infer the highest existing `vN` checkpoint version in `output_dir`."""
    best = 0
    if not output_dir.is_dir():
        return 0
    try:
        entries = list(output_dir.iterdir())
    except OSError:
        return 0
    for entry in entries:
        m = _ADAPTER_VERSION_RE.match(entry.name)
        if m and entry.is_file():
            best = max(best, int(m.group(1)))
            continue
        m_peft = _PEFT_VERSION_RE.match(entry.name)
        if (
            m_peft
            and entry.is_dir()
            and (entry / "adapter_model.safetensors").is_file()
        ):
            best = max(best, int(m_peft.group(1)))
    return best


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def _convert_peft_file_to_mlx(peft_file: Path, dst_mlx_path: Path) -> None:
    """Convert a PEFT `adapter_model.safetensors` file to MLX `adapter.safetensors`."""
    from safetensors.torch import load_file, save_file

    weights = load_file(str(peft_file))
    mlx_weights: dict[str, torch.Tensor] = {}
    for key, tensor in weights.items():
        match = _PEFT_KEY_RE.match(key)
        if match is None:
            raise ValueError(f"Unsupported PEFT adapter key: {key}")
        index, projection, side = match.groups()
        mlx_key = (
            f"language_model.model.layers.{index}.self_attn."
            f"{projection}.lora_{side.lower()}"
        )
        mlx_weights[mlx_key] = tensor.detach().cpu().to(torch.bfloat16).T.contiguous()
    dst_mlx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_mlx_path.with_name(f".{dst_mlx_path.name}.tmp")
    save_file(mlx_weights, str(tmp))
    tmp.replace(dst_mlx_path)


def _seed_adapter_from_init(init_adapter: Path, dst_adapter_path: Path) -> Path | None:
    """Seed `<output>/adapter.safetensors` from `--init-adapter` (MLX or PEFT)."""
    src = Path(init_adapter).expanduser().resolve()
    if src.is_dir():
        peft_file = src / "adapter_model.safetensors"
        if not peft_file.is_file():
            raise FileNotFoundError(
                f"--init-adapter directory missing adapter_model.safetensors: {src}"
            )
        _convert_peft_file_to_mlx(peft_file, dst_adapter_path)
        return src

    if not src.is_file():
        raise FileNotFoundError(f"--init-adapter not found: {src}")

    from safetensors.torch import load_file

    keys = set(load_file(str(src)).keys())
    if keys and all(_PEFT_KEY_RE.match(k) for k in keys):
        _convert_peft_file_to_mlx(src, dst_adapter_path)
        return src.parent if (src.parent / "adapter_model.safetensors") == src else None

    _copy_file_atomic(src, dst_adapter_path)
    return None


def resolve_resume_state(
    output_dir: Path,
    *,
    init_adapter: Path | None = None,
) -> dict[str, Any]:
    """Resolve startup resume state from runner_state, adapter, or --init-adapter."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    adapter_path = out / "adapter.safetensors"
    saved = load_runner_state(out)

    policy_version = 0
    training_step = 0
    completed_cycles = 0
    total_matches = 0
    parent_peft_dir: Path | None = None
    parent_adapter_path: Path | None = None
    resumed = False
    seeded_from_init = False

    if saved is not None:
        policy_version = parse_policy_version(saved.get("policy_version", 0))
        completed_cycles = max(0, int(saved.get("completed_cycles", 0)))
        training_step = max(
            0, int(saved.get("training_step", completed_cycles or policy_version))
        )
        total_matches = max(0, int(saved.get("total_matches", 0)))

        saved_adapter_raw = str(saved.get("latest_adapter_path") or "").strip()
        if not adapter_path.is_file() and saved_adapter_raw:
            saved_adapter = Path(saved_adapter_raw)
            if saved_adapter.is_file():
                _copy_file_atomic(saved_adapter, adapter_path)

        peft_candidates: list[Path] = []
        saved_peft_raw = str(saved.get("latest_peft_dir") or "").strip()
        if saved_peft_raw:
            peft_candidates.append(Path(saved_peft_raw))
        if policy_version > 0:
            peft_candidates.append(out / f"peft-v{policy_version}")
        for cand in peft_candidates:
            if (cand / "adapter_model.safetensors").is_file():
                parent_peft_dir = cand
                break

        if adapter_path.is_file():
            parent_adapter_path = adapter_path
        resumed = bool(
            policy_version > 0
            or completed_cycles > 0
            or adapter_path.is_file()
            or parent_peft_dir is not None
        )
    elif adapter_path.is_file():
        inferred = _infer_latest_checkpoint_version(out)
        policy_version = inferred if inferred > 0 else 1
        completed_cycles = policy_version
        training_step = policy_version
        cand_peft = out / f"peft-v{policy_version}"
        if (cand_peft / "adapter_model.safetensors").is_file():
            parent_peft_dir = cand_peft
        parent_adapter_path = adapter_path
        resumed = True

    if not adapter_path.is_file() and init_adapter is not None:
        seeded_peft = _seed_adapter_from_init(init_adapter, adapter_path)
        parent_adapter_path = adapter_path
        if parent_peft_dir is None and seeded_peft is not None:
            parent_peft_dir = seeded_peft
        seeded_from_init = True

    return {
        "policy_version": policy_version,
        "training_step": training_step,
        "completed_cycles": completed_cycles,
        "total_matches": total_matches,
        "parent_peft_dir": parent_peft_dir,
        "parent_adapter_path": parent_adapter_path,
        "adapter_path": adapter_path,
        "resumed": resumed,
        "seeded_from_init_adapter": seeded_from_init,
    }


def _restore_peft_weights(trainer: Any, peft_dir: Path) -> None:
    """Load previous PEFT adapter weights into NativeQwen3VLLoRATrainer."""
    from safetensors.torch import load_file

    peft_file = (
        peft_dir if peft_dir.is_file() else (peft_dir / "adapter_model.safetensors")
    )
    weights = load_file(str(peft_file))
    for index, layer in enumerate(trainer.model.language_model.layers):
        for projection in ("q_proj", "v_proj"):
            module = getattr(layer.attn, projection)
            for side in ("a", "b"):
                key = (
                    f"base_model.model.model.language_model.layers.{index}."
                    f"self_attn.{projection}.lora_{side.upper()}.weight"
                )
                if key not in weights:
                    raise ValueError(f"Missing PEFT adapter key: {key}")
                param = getattr(module, f"lora_{side}")
                tensor = weights.pop(key)
                if tuple(tensor.shape) != tuple(param.shape):
                    raise ValueError(
                        f"PEFT adapter shape mismatch for {key}: "
                        f"got {tuple(tensor.shape)}, expected {tuple(param.shape)}"
                    )
                with torch.no_grad():
                    param.copy_(tensor.to(device=param.device, dtype=param.dtype))
    if weights:
        raise ValueError(f"Unexpected PEFT adapter keys: {sorted(weights)}")


def _restore_mlx_adapter_weights(trainer: Any, adapter_path: Path) -> None:
    """Load MLX-format LoRA weights into NativeQwen3VLLoRATrainer."""
    from safetensors.torch import load_file

    weights = load_file(str(adapter_path))
    for index, layer in enumerate(trainer.model.language_model.layers):
        for projection in ("q_proj", "v_proj"):
            module = getattr(layer.attn, projection)
            for side in ("a", "b"):
                key = (
                    f"language_model.model.layers.{index}."
                    f"self_attn.{projection}.lora_{side}"
                )
                if key not in weights:
                    raise ValueError(f"Missing MLX adapter key: {key}")
                param = getattr(module, f"lora_{side}")
                tensor = weights.pop(key).T.contiguous()
                if tuple(tensor.shape) != tuple(param.shape):
                    raise ValueError(
                        f"MLX adapter shape mismatch for {key}: "
                        f"got {tuple(tensor.shape)} after transpose, "
                        f"expected {tuple(param.shape)}"
                    )
                with torch.no_grad():
                    param.copy_(tensor.to(device=param.device, dtype=param.dtype))
    if weights:
        raise ValueError(f"Unexpected MLX adapter keys: {sorted(weights)}")


def _restore_lora_weights(
    trainer: Any,
    *,
    parent_peft_dir: Path | None = None,
    parent_adapter_path: Path | None = None,
) -> str | None:
    """Restore LoRA weights from PEFT dir (preferred fp32) or MLX safetensors."""
    if (
        parent_peft_dir is not None
        and (Path(parent_peft_dir) / "adapter_model.safetensors").is_file()
    ):
        _restore_peft_weights(trainer, Path(parent_peft_dir))
        return f"peft:{parent_peft_dir}"
    if parent_adapter_path is not None and Path(parent_adapter_path).is_file():
        adapter_file = Path(parent_adapter_path)
        from safetensors.torch import load_file

        keys = set(load_file(str(adapter_file)).keys())
        if keys and all(_PEFT_KEY_RE.match(k) for k in keys):
            _restore_peft_weights(trainer, adapter_file)
            return f"peft:{adapter_file}"
        _restore_mlx_adapter_weights(trainer, adapter_file)
        return f"mlx:{adapter_file}"
    return None


def run_bounded_lora_update(
    *,
    train_model: Path,
    trajectories: list[Trajectory],
    algorithm: str,
    lr: float,
    kl_coef: float,
    clip_eps: float,
    text_only_load: bool,
    output_dir: Path,
    next_version: int,
    parent_peft_dir: Path | None = None,
    parent_adapter_path: Path | None = None,
) -> dict[str, Any]:
    """Execute one bounded sequential LoRA RL update and atomically export adapter."""
    from nano_areal.archon.qwen3vl_lora import NativeQwen3VLLoRATrainer

    loss_name = normalize_algorithm(algorithm)
    multimodal_count = sum(1 for item in trajectories if item.pixel_values is not None)
    effective_text_only = False if multimodal_count > 0 else bool(text_only_load)
    t0 = time.monotonic()
    trainer = NativeQwen3VLLoRATrainer(
        train_model, lr=lr, text_only=effective_text_only
    )
    try:
        if any(
            parameter.requires_grad
            for name, parameter in trainer.model.named_parameters()
            if "visual" in name
        ):
            raise ValueError("ViT must remain frozen during multimodal LoRA training")
        effective_parent_adapter = parent_adapter_path
        if effective_parent_adapter is None:
            candidate_active = Path(output_dir) / "adapter.safetensors"
            if candidate_active.is_file():
                effective_parent_adapter = candidate_active
        restored_from = _restore_lora_weights(
            trainer,
            parent_peft_dir=parent_peft_dir,
            parent_adapter_path=effective_parent_adapter,
        )
        if restored_from is not None:
            logger.info(
                "Restored prior LoRA weights before RL update: %s", restored_from
            )

        device = next(iter(trainer.parameters.values())).device
        rewards = torch.tensor(
            [0.0 if item.truncated else float(item.reward) for item in trajectories],
            dtype=torch.float32,
            device=device,
        )
        group_ids = [item.group_id or "bg:all" for item in trajectories]
        advantages, adv_stats = group_advantages(
            rewards, None, scale=(loss_name != "drgrpo"), group_ids=group_ids
        )

        total_tokens = sum(int(item.response_mask.sum()) for item in trajectories)
        if total_tokens <= 0:
            raise ValueError("No response tokens in Battlegrounds batch")

        trainer.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_kl = 0.0
        for idx, item in enumerate(trajectories):
            trainer.model.eval()
            with torch.no_grad(), trainer.model.disable_adapter():
                reference = trainer.response_logprobs(item)
            trainer.model.train()
            current = trainer.response_logprobs(item)
            mask = item.response_mask.bool()
            old = item.old_log_probs[mask].to(device).unsqueeze(0)
            loss, stats = compute_policy_loss(
                loss_name,
                current,
                reference,
                rewards[idx : idx + 1],
                torch.ones_like(current),
                clip_eps=clip_eps,
                kl_coef=kl_coef,
                old_log_probs=old,
                advantages=advantages[idx : idx + 1],
            )
            weight = current.numel() / total_tokens
            (loss * weight).backward()
            total_loss += float(loss.detach()) * weight
            total_kl += float(stats["kl"]) * weight

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(list(trainer.parameters.values()), 1.0)
        )
        trainer.optimizer.step()
        if torch.backends.mps.is_available():
            torch.mps.synchronize()

        # Atomic adapter export (versioned + active symlink/copy)
        versioned_mlx = output_dir / f"adapter-v{next_version}.safetensors"
        active_mlx = output_dir / "adapter.safetensors"
        trainer.export_mlx_adapter(versioned_mlx)
        tmp_active = output_dir / "adapter.active.tmp.safetensors"
        shutil.copy2(versioned_mlx, tmp_active)
        tmp_active.replace(active_mlx)

        peft_dir = output_dir / f"peft-v{next_version}"
        if peft_dir.exists():
            shutil.rmtree(peft_dir)
        trainer.export_peft_adapter(peft_dir)

        peak_gb = _peak_memory_gb()
        return {
            "policy_loss": total_loss,
            "kl_divergence": total_kl,
            "avg_reward": float(rewards.mean().item()),
            "avg_advantage": float(advantages.mean().item()),
            "grad_norm": grad_norm,
            "response_tokens": total_tokens,
            "duration_seconds": time.monotonic() - t0,
            "peak_memory_gb": peak_gb,
            "adapter_path": str(active_mlx),
            "peft_dir": str(peft_dir),
            "adv_stats": adv_stats,
            "multimodal_trajectories": multimodal_count,
            "text_only_load": effective_text_only,
        }
    finally:
        del trainer
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def run_dry_run_training_update(
    *,
    trajectories: list[Trajectory],
    algorithm: str,
    kl_coef: float,
    clip_eps: float,
) -> dict[str, Any]:
    """Lightweight CPU policy-loss computation for `--mode dry-run` verification."""
    loss_name = normalize_algorithm(algorithm)
    t0 = time.monotonic()
    rewards = torch.tensor(
        [0.0 if t.truncated else float(t.reward) for t in trajectories],
        dtype=torch.float32,
    )
    group_ids = [t.group_id or "bg:all" for t in trajectories]
    advantages, adv_stats = group_advantages(
        rewards, None, scale=(loss_name != "drgrpo"), group_ids=group_ids
    )

    # Compute surrogate loss over captured behavior logprobs with tiny shift
    max_len = max((int(t.response_mask.sum()) for t in trajectories), default=1)
    bsz = len(trajectories)
    old_lp = torch.zeros((bsz, max_len), dtype=torch.float32)
    mask = torch.zeros((bsz, max_len), dtype=torch.float32)
    for i, traj in enumerate(trajectories):
        resp_lp = (
            traj.old_log_probs[traj.response_mask.bool()]
            if traj.old_log_probs is not None
            else torch.full((int(traj.response_mask.sum()),), -0.5)
        )
        n = min(max_len, int(resp_lp.numel()))
        if n > 0:
            old_lp[i, :n] = resp_lp[:n]
            mask[i, :n] = 1.0
    cur_lp = (old_lp.clone() - 0.01).requires_grad_(True)
    ref_lp = old_lp.clone()

    loss_t, stats = compute_policy_loss(
        loss_name,
        cur_lp,
        ref_lp,
        rewards,
        mask,
        clip_eps=clip_eps,
        kl_coef=kl_coef,
        old_log_probs=old_lp,
        advantages=advantages,
    )
    loss_t.backward()
    return {
        "policy_loss": float(stats["loss"]),
        "kl_divergence": float(stats["kl"]),
        "avg_reward": float(rewards.mean().item()),
        "avg_advantage": float(advantages.mean().item()),
        "grad_norm": float(cur_lp.grad.norm().item())
        if cur_lp.grad is not None
        else 0.0,
        "response_tokens": int(mask.sum().item()),
        "duration_seconds": time.monotonic() - t0,
        "peak_memory_gb": _peak_memory_gb(),
        "adv_stats": adv_stats,
    }


async def _start_mlx_server(
    *,
    root: Path,
    infer_model: Path,
    adapter_path: Path,
    port: int,
    max_context: int,
    admin_key: str,
    log_path: Path,
) -> tuple[subprocess.Popen[Any], Any]:
    env = {
        **os.environ,
        "NANO_MLX_ADMIN_KEY": admin_key,
        "HF_HUB_OFFLINE": "1",
    }
    log_fh = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "nano_areal.engine.mlx_server",
            "--model-path",
            str(infer_model),
            "--adapter-path",
            str(adapter_path),
            "--port",
            str(port),
            "--max-context",
            str(max_context),
        ],
        cwd=root,
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    origin = f"http://127.0.0.1:{port}"
    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as http:
        for _ in range(240):
            if proc.poll() is not None:
                log_fh.close()
                raise RuntimeError(f"MLX server exited early; inspect {log_path}")
            try:
                r = await http.get(f"{origin}/health")
                if r.status_code == 200:
                    return proc, log_fh
            except httpx.TransportError:
                await asyncio.sleep(1.0)
    proc.terminate()
    log_fh.close()
    raise TimeoutError("MLX server did not become ready within 240s")


def _stop_mlx_server(
    proc: subprocess.Popen[Any] | None, log_fh: Any | None, port: int
) -> None:
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if log_fh is not None:
        try:
            log_fh.close()
        except Exception:
            pass
    _wait_port_closed("127.0.0.1", port, timeout_s=15.0)


def should_tail_from_end(mode: str, *, from_beginning: bool = False) -> bool:
    """Return True for live modes (`vm`/`local`) unless `--from-beginning` is set."""
    if mode in ("vm", "local"):
        return not bool(from_beginning)
    return False


def build_power_log_tailer(
    mode: str,
    power_log: Path | str | None = None,
    *,
    from_beginning: bool = False,
) -> PowerLogTailer | None:
    """Instantiate a PowerLogTailer with live-safe `from_end` semantics.

    Live modes (`vm`, `local`) default to `from_end=True` so historical matches
    in an existing Power.log are skipped unless `--from-beginning` is requested.
    `dry-run` replay fixtures always use `from_end=False`.
    """
    from_end = should_tail_from_end(mode, from_beginning=from_beginning)
    if mode in ("vm", "local"):
        return PowerLogTailer(power_log, from_end=from_end)
    if power_log is not None:
        return PowerLogTailer(power_log, from_end=False)
    return None


async def run_online_rl(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the sequential online RL loop until max_cycles or SIGINT/SIGTERM."""
    root = Path(__file__).resolve().parents[1]
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / "battlegrounds.sqlite3"

    resume_info = resolve_resume_state(
        output_dir,
        init_adapter=getattr(args, "init_adapter", None),
    )
    adapter_path: Path = resume_info["adapter_path"]
    dataset_dir_arg = getattr(args, "dataset_dir", None)
    dataset_dir = (
        Path(dataset_dir_arg).resolve()
        if dataset_dir_arg is not None
        else (output_dir / "sft_dataset")
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_stop(signum: int) -> None:
        stop_event.set()
        print(
            json.dumps({"event": "signal_received", "signal": signum}),
            flush=True,
        )

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop, sig)
        except (NotImplementedError, RuntimeError):
            pass

    start_mono = time.monotonic()
    telemetry = SupabaseTelemetryClient(db_path)
    playbook = PlaybookStore(db_path)
    executor = create_executor(
        args.mode,
        vm_url=args.vm_url,
        vm_token=args.vm_token,
        idle_guard_seconds=args.idle_guard_seconds,
    )
    tailer = build_power_log_tailer(
        args.mode,
        args.power_log,
        from_beginning=bool(getattr(args, "from_beginning", False)),
    )

    duplex_enabled = bool(getattr(args, "duplex", False))
    multimodal_train = bool(getattr(args, "multimodal_train", False))
    effective_text_only_load = (
        False if multimodal_train else bool(getattr(args, "text_only_load", True))
    )
    attach_frames = bool(
        multimodal_train or (duplex_enabled and not effective_text_only_load)
    )
    capture_hz = float(getattr(args, "capture_hz", 2.5))
    frame_diff_threshold = float(getattr(args, "frame_diff_threshold", 0.025))
    scene_cut_threshold = float(getattr(args, "scene_cut_threshold", 0.12))
    max_idle_interval_s = float(getattr(args, "max_idle_interval_s", 4.0))
    visual_ui_grounding = bool(getattr(args, "visual_ui_grounding", True))
    stream_bilibili_room = validate_bilibili_room_id(
        getattr(args, "stream_bilibili_room", None)
    )
    stream_url_file = getattr(args, "stream_url_file", None)
    stream_live_url = getattr(args, "stream_live_url", None)
    if stream_live_url and validate_live_stream_url(stream_live_url) is None:
        logger.warning(
            "Ignoring invalid --stream-live-url %r (must be HTTPS trycloudflare.com, "
            "cormick.tech, or /stream.mjpg|/frame.jpg)",
            stream_live_url,
        )

    def _current_stream_telemetry() -> dict[str, Any] | None:
        return build_stream_telemetry(
            bilibili_room_id=stream_bilibili_room,
            youtube_video_id=getattr(args, "stream_youtube_id", None),
            live_mjpeg_url=read_live_stream_url(stream_url_file, stream_live_url),
        )

    def _base_status_board() -> dict[str, Any]:
        stream_telemetry = _current_stream_telemetry()
        if not duplex_enabled and stream_telemetry is None:
            return {}
        return {
            "duplex": build_duplex_telemetry(
                enabled=duplex_enabled,
                capture_hz=capture_hz if duplex_enabled else 0.0,
                multimodal_train=multimodal_train,
                visual_mode=(
                    ("hybrid" if attach_frames else "text")
                    if duplex_enabled
                    else "text"
                ),
                stream=stream_telemetry,
            )
        }

    policy_version: int = resume_info["policy_version"]
    training_step: int = resume_info["training_step"]
    parent_peft_dir: Path | None = resume_info["parent_peft_dir"]
    parent_adapter_path: Path | None = resume_info["parent_adapter_path"]
    completed_cycles: int = resume_info["completed_cycles"]
    total_matches: int = resume_info["total_matches"]
    session_cycles = 0
    attempt_cycle = 0
    max_trajs_per_step = int(getattr(args, "max_trajs_per_step", 16))
    is_live_mode = args.mode in ("vm", "local")
    dataset_recorder = BattlegroundsSFTDatasetRecorder(
        dataset_dir=dataset_dir,
        model_name=args.model_name,
        mode=args.mode,
        duplex=duplex_enabled,
        adapter_path=str(adapter_path) if adapter_path.is_file() else "",
    )
    if resume_info["resumed"] or resume_info["seeded_from_init_adapter"]:
        logger.info(
            "Online RL startup state: resumed=%s seeded_from_init=%s "
            "policy_version=v%d training_step=%d completed_cycles=%d "
            "total_matches=%d adapter_exists=%s parent_peft_dir=%s",
            resume_info["resumed"],
            resume_info["seeded_from_init_adapter"],
            policy_version,
            training_step,
            completed_cycles,
            total_matches,
            adapter_path.is_file(),
            parent_peft_dir,
        )
    summary: dict[str, Any] = {
        "mode": args.mode,
        "algorithm": normalize_algorithm(args.algorithm),
        "duplex": duplex_enabled,
        "multimodal_train": multimodal_train,
        "text_only_load": effective_text_only_load,
        "resumed": bool(resume_info["resumed"]),
        "seeded_from_init_adapter": bool(resume_info["seeded_from_init_adapter"]),
        "policy_version": policy_version,
        "cycles_completed": 0,
        "total_completed_cycles": completed_cycles,
        "matches_completed": 0,
        "total_matches": total_matches,
        "dataset_dir": str(dataset_dir),
        "training_steps": [],
    }

    try:
        while not stop_event.is_set():
            if args.max_cycles > 0 and session_cycles >= args.max_cycles:
                break
            attempt_cycle += 1
            version_label = f"v{policy_version}"
            active_adapter_str = str(adapter_path) if adapter_path.is_file() else ""
            dataset_recorder.adapter_path = active_adapter_str
            await telemetry.upsert_agent_status(
                phase="matching",
                is_live=True,
                stream_youtube_id=args.stream_youtube_id,
                policy_version=version_label,
                training_step=training_step,
                uptime_seconds=time.monotonic() - start_mono,
                executor_mode=args.mode,
                current_board=_base_status_board(),
            )

            collected_trajectories: list[Trajectory] = []
            collected_pixel_refs: dict[int, dict[str, Any]] = {}
            cycle_placements: list[int] = []
            cycle_turns = 0
            cycle_matches = 0

            # Phase 1: Play N matches (inference active)
            if args.mode == "dry-run" and args.dry_run_mock_url:
                # Dry-run test path using an explicit mock OpenAI server URL
                agent = BattlegroundsAgent(
                    executor=executor,
                    telemetry=telemetry,
                    playbook=playbook,
                    dataset_recorder=dataset_recorder,
                    model_name=args.model_name,
                    policy_version=version_label,
                    adapter_path=active_adapter_str,
                    training_step=training_step,
                    stream_youtube_id=args.stream_youtube_id,
                    stream_bilibili_room=stream_bilibili_room,
                    stream_url_file=stream_url_file,
                    stream_live_url=stream_live_url,
                    max_prompt_tokens=args.max_prompt_tokens,
                    max_output_tokens=args.max_output_tokens,
                    start_monotonic=start_mono,
                    duplex_enabled=duplex_enabled,
                    multimodal_train=multimodal_train,
                    attach_frames=attach_frames,
                    capture_hz=capture_hz,
                    frame_diff_threshold=frame_diff_threshold,
                    scene_cut_threshold=scene_cut_threshold,
                    max_idle_interval_s=max_idle_interval_s,
                    visual_ui_grounding=visual_ui_grounding,
                )
                for m_idx in range(args.update_every_matches):
                    if stop_event.is_set():
                        break
                    step_rewards = await agent.run(
                        {
                            "mode": "dry-run",
                            "seed": (completed_cycles + attempt_cycle) * 100 + m_idx,
                            "max_turns": args.dry_run_turns,
                        },
                        base_url=args.dry_run_mock_url,
                        api_key="dry-run-key",
                    )
                    ms = agent.last_match_summary
                    if ms is not None:
                        cycle_matches += 1
                        summary["matches_completed"] += 1
                        if ms.placement is not None:
                            cycle_placements.append(ms.placement)
                        cycle_turns += len(ms.response_ids)
                        group_ids = build_turn_group_ids(ms.step_turns)
                        for rid, gid in zip(ms.response_ids, group_ids):
                            # Synthetic minimal token tensor for dry-run training
                            ids = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
                            mask = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.float32)
                            lp = torch.tensor(
                                [0.0, 0.0, 0.0, -0.4, -0.3, -0.2], dtype=torch.float32
                            )
                            collected_trajectories.append(
                                Trajectory(
                                    input_ids=ids,
                                    response_mask=mask,
                                    reward=step_rewards.get(rid, 0.0),
                                    policy_version=policy_version,
                                    group_id=gid,
                                    old_log_probs=lp,
                                )
                            )
            else:
                from transformers import AutoProcessor, AutoTokenizer

                admin_key = secrets.token_hex(24)
                mlx_proc = None
                mlx_log = None
                proxy = None
                try:
                    mlx_proc, mlx_log = await _start_mlx_server(
                        root=root,
                        infer_model=Path(args.infer_model),
                        adapter_path=adapter_path,
                        port=args.infer_port,
                        max_context=args.max_context,
                        admin_key=admin_key,
                        log_path=output_dir / "mlx-server.log",
                    )
                    origin = f"http://127.0.0.1:{args.infer_port}"
                    mlx_expected_version = 0
                    if adapter_path.is_file():
                        async with httpx.AsyncClient(
                            timeout=60.0, trust_env=False
                        ) as http:
                            resp = await http.post(
                                f"{origin}/admin/adapters",
                                headers={"x-admin-key": admin_key},
                                json={"version": 1},
                            )
                            resp.raise_for_status()
                        mlx_expected_version = 1

                    processor = None
                    if duplex_enabled or multimodal_train or attach_frames:
                        processor = AutoProcessor.from_pretrained(
                            str(args.infer_model), local_files_only=True
                        )
                        tokenizer = processor.tokenizer
                    else:
                        tokenizer = AutoTokenizer.from_pretrained(
                            str(args.infer_model), local_files_only=True
                        )
                    proxy = OpenAIProxyServer(
                        f"{origin}/v1",
                        tokenizer,
                        port=args.proxy_port,
                        model_name=args.model_name,
                        processor=processor,
                    )
                    proxy.expected_policy_version = mlx_expected_version
                    await proxy.start()

                    agent = BattlegroundsAgent(
                        executor=executor,
                        tailer=tailer,
                        telemetry=telemetry,
                        playbook=playbook,
                        dataset_recorder=dataset_recorder,
                        model_name=args.model_name,
                        policy_version=version_label,
                        adapter_path=active_adapter_str,
                        training_step=training_step,
                        stream_youtube_id=args.stream_youtube_id,
                        stream_bilibili_room=stream_bilibili_room,
                        stream_url_file=stream_url_file,
                        stream_live_url=stream_live_url,
                        max_prompt_tokens=args.max_prompt_tokens,
                        max_output_tokens=args.max_output_tokens,
                        tokenizer=tokenizer,
                        start_monotonic=start_mono,
                        duplex_enabled=duplex_enabled,
                        multimodal_train=multimodal_train,
                        attach_frames=attach_frames,
                        capture_hz=capture_hz,
                        frame_diff_threshold=frame_diff_threshold,
                        scene_cut_threshold=scene_cut_threshold,
                        max_idle_interval_s=max_idle_interval_s,
                        visual_ui_grounding=visual_ui_grounding,
                    )
                    workflow = OpenAIProxyWorkflow(
                        agent, proxy, turn_discount=0.0, lazy_pixels=True
                    )

                    matches_in_cycle = 0
                    episode_attempt = 0
                    while (
                        matches_in_cycle < args.update_every_matches
                        and not stop_event.is_set()
                    ):
                        episode_attempt += 1
                        episode_data: dict[str, Any] = {
                            "mode": args.mode,
                            "seed": (completed_cycles + attempt_cycle) * 100
                            + episode_attempt,
                            "max_turns": args.dry_run_turns,
                            "stop_event": stop_event,
                            "drain_stale_log": bool(
                                is_live_mode
                                and not bool(getattr(args, "from_beginning", False))
                            ),
                        }
                        try:
                            trajs = await workflow.arun_episode(episode_data)
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            if not is_live_mode:
                                raise
                            retry_delay_s = float(
                                getattr(args, "live_error_retry_s", 10.0)
                            )
                            logger.exception(
                                "Live episode #%d in cycle %d raised an unexpected "
                                "error; sleeping %.1fs before retrying next cycle",
                                episode_attempt,
                                completed_cycles + 1,
                                retry_delay_s,
                            )
                            if retry_delay_s > 0.0:
                                try:
                                    await asyncio.wait_for(
                                        stop_event.wait(), timeout=retry_delay_s
                                    )
                                except asyncio.TimeoutError:
                                    pass
                            break
                        if not trajs:
                            logger.warning(
                                "Episode #%d in cycle %d yielded 0 trajectories "
                                "(stale/empty match); continuing to next match",
                                episode_attempt,
                                completed_cycles + 1,
                            )
                            if not is_live_mode:
                                break
                            await asyncio.sleep(1.0)
                            continue
                        ms = agent.last_match_summary
                        matches_in_cycle += 1
                        cycle_matches += 1
                        summary["matches_completed"] += 1
                        if ms is not None and ms.placement is not None:
                            cycle_placements.append(ms.placement)
                        cycle_turns += len(trajs)
                        turns_for_trajs = (
                            ms.step_turns
                            if (ms is not None and len(ms.step_turns) == len(trajs))
                            else [1] * len(trajs)
                        )
                        group_ids = build_turn_group_ids(turns_for_trajs)
                        for item, gid in zip(trajs, group_ids):
                            traj = Trajectory(
                                input_ids=item.input_ids,
                                response_mask=item.response_mask,
                                reward=item.reward,
                                old_log_probs=item.logprobs,
                                policy_version=policy_version,
                                group_id=gid,
                                truncated=item.truncated,
                                pixel_values=item.pixel_values,
                                image_grid_thw=item.image_grid_thw,
                            )
                            pv_ref = getattr(item, "pixel_values_ref", None)
                            if pv_ref is not None and traj.pixel_values is None:
                                collected_pixel_refs[id(traj)] = pv_ref
                            collected_trajectories.append(traj)
                finally:
                    # Always stop proxy & MLX BEFORE training to reclaim unified memory!
                    if proxy is not None:
                        await proxy.stop()
                    _stop_mlx_server(mlx_proc, mlx_log, args.infer_port)

            if stop_event.is_set():
                for ref in collected_pixel_refs.values():
                    cleanup_tensor_file(ref)
                collected_pixel_refs.clear()
                break
            if not collected_trajectories:
                for ref in collected_pixel_refs.values():
                    cleanup_tensor_file(ref)
                collected_pixel_refs.clear()
                if is_live_mode:
                    logger.warning(
                        "Cycle attempt %d collected 0 trajectories; retrying in live "
                        "mode without incrementing completed cycles",
                        attempt_cycle,
                    )
                    await asyncio.sleep(1.0)
                    continue
                break

            train_trajectories = subsample_trajectories(
                collected_trajectories, max_trajs_per_step
            )
            if len(train_trajectories) < len(collected_trajectories):
                logger.info(
                    "Subsampled %d -> %d trajectories (--max-trajs-per-step=%d)",
                    len(collected_trajectories),
                    len(train_trajectories),
                    max_trajs_per_step,
                )

            # Materialize pixel_values ONLY for the selected subsampled batch
            selected_ids = {id(t) for t in train_trajectories}
            try:
                for traj in collected_trajectories:
                    ref = collected_pixel_refs.pop(id(traj), None)
                    if ref is None:
                        continue
                    if id(traj) in selected_ids and traj.pixel_values is None:
                        traj.pixel_values = load_tensor_file(ref, unlink=True)
                    else:
                        cleanup_tensor_file(ref)
            finally:
                for ref in collected_pixel_refs.values():
                    cleanup_tensor_file(ref)
                collected_pixel_refs.clear()

            # Phase 2: Sequential bounded LoRA training update (inference is OFF)
            logger.info(
                "Starting %s training step %d (%d trajectories, placements=%s)",
                args.algorithm,
                training_step + 1,
                len(train_trajectories),
                cycle_placements,
            )
            await telemetry.upsert_agent_status(
                phase="training",
                is_live=True,
                stream_youtube_id=args.stream_youtube_id,
                policy_version=version_label,
                training_step=training_step,
                uptime_seconds=time.monotonic() - start_mono,
                executor_mode=args.mode,
                current_board=_base_status_board(),
            )

            next_version = policy_version + 1
            if args.mode == "dry-run" and args.dry_run_mock_url:
                train_stats = run_dry_run_training_update(
                    trajectories=train_trajectories,
                    algorithm=args.algorithm,
                    kl_coef=args.kl_coef,
                    clip_eps=args.clip_eps,
                )
            else:
                train_stats = run_bounded_lora_update(
                    train_model=Path(args.train_model),
                    trajectories=train_trajectories,
                    algorithm=args.algorithm,
                    lr=args.lr,
                    kl_coef=args.kl_coef,
                    clip_eps=args.clip_eps,
                    text_only_load=effective_text_only_load,
                    output_dir=output_dir,
                    next_version=next_version,
                    parent_peft_dir=parent_peft_dir,
                    parent_adapter_path=parent_adapter_path,
                )
                parent_peft_dir = Path(train_stats["peft_dir"])
                exported_adapter = train_stats.get("adapter_path")
                if exported_adapter:
                    parent_adapter_path = Path(exported_adapter)
                elif adapter_path.is_file():
                    parent_adapter_path = adapter_path

            training_step += 1
            completed_cycles += 1
            session_cycles += 1
            total_matches += cycle_matches
            parent_label = f"v{policy_version}"
            policy_version = next_version
            new_label = f"v{policy_version}"
            latest_adapter_str = (
                str(parent_adapter_path)
                if (parent_adapter_path is not None and parent_adapter_path.is_file())
                else (str(adapter_path) if adapter_path.is_file() else "")
            )
            save_runner_state(
                output_dir,
                policy_version=policy_version,
                training_step=training_step,
                completed_cycles=completed_cycles,
                total_matches=total_matches,
                latest_adapter_path=latest_adapter_str,
                latest_peft_dir=parent_peft_dir,
            )
            avg_place = (
                sum(cycle_placements) / len(cycle_placements)
                if cycle_placements
                else None
            )

            step_row = await telemetry.insert_training_step(
                step=training_step,
                policy_version=new_label,
                parent_version=parent_label,
                algorithm=normalize_telemetry_algorithm(
                    normalize_algorithm(args.algorithm)
                ),
                matches_included=len(cycle_placements) or args.update_every_matches,
                turns_included=cycle_turns,
                policy_loss=train_stats["policy_loss"],
                kl_divergence=train_stats["kl_divergence"],
                avg_reward=train_stats["avg_reward"],
                avg_advantage=train_stats["avg_advantage"],
                avg_placement=avg_place,
                duration_seconds=train_stats["duration_seconds"],
                peak_memory_gb=train_stats["peak_memory_gb"],
            )
            summary["cycles_completed"] = session_cycles
            summary["total_completed_cycles"] = completed_cycles
            summary["policy_version"] = policy_version
            summary["total_matches"] = total_matches
            summary["training_steps"].append(step_row)
            logger.info(
                "Training step %d complete: policy=%s loss=%.4f avg_reward=%.4f "
                "avg_placement=%s duration=%.1fs peak_mem=%.2fGB",
                training_step,
                new_label,
                train_stats["policy_loss"],
                train_stats["avg_reward"],
                avg_place,
                train_stats["duration_seconds"],
                train_stats["peak_memory_gb"],
            )
            print(
                json.dumps({"event": "training_step_complete", **step_row}), flush=True
            )

        await telemetry.upsert_agent_status(
            phase="offline",
            is_live=False,
            stream_youtube_id=args.stream_youtube_id,
            policy_version=f"v{policy_version}",
            training_step=training_step,
            uptime_seconds=time.monotonic() - start_mono,
            executor_mode=args.mode,
            current_board=_base_status_board(),
        )
    finally:
        await executor.aclose()
        await telemetry.aclose()

    return summary


def parse_bilibili_room_id(value: str) -> str:
    """Argparse validator for `--stream-bilibili-room` (strictly numeric digits)."""
    try:
        validated = validate_bilibili_room_id(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if validated is None:
        raise argparse.ArgumentTypeError("Bilibili room ID cannot be empty")
    return validated


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("vm", "local", "dry-run"), default="dry-run")
    parser.add_argument("--vm-url", default="http://127.0.0.1:8765")
    parser.add_argument("--vm-token", default=None)
    parser.add_argument("--idle-guard-seconds", type=float, default=0.0)
    parser.add_argument("--power-log", type=Path, default=None)
    parser.add_argument(
        "--from-beginning",
        action="store_true",
        default=False,
        help="Replay an existing Power.log from the start even in live vm/local modes",
    )
    parser.add_argument(
        "--infer-model",
        type=Path,
        default=Path(".s1-cache/models/Qwen3-VL-4B-Instruct-4bit"),
    )
    parser.add_argument(
        "--train-model",
        type=Path,
        default=Path(".s1-cache/models/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument(
        "--model-name", default="mlx-community/Qwen3-VL-4B-Instruct-4bit"
    )
    parser.add_argument("--update-every-matches", type=int, default=4)
    parser.add_argument(
        "--max-trajs-per-step",
        type=int,
        default=16,
        help=(
            "Cap trajectories per RL training step via even subsampling "
            "(0 = unlimited, default 16 for fast multimodal M4 turnaround)"
        ),
    )
    parser.add_argument(
        "--max-cycles", type=int, default=0, help="0 = infinite 24/7 loop"
    )
    parser.add_argument(
        "--algorithm",
        choices=("grpo", "dr_grpo", "drgrpo", "cispo", "gspo"),
        default="grpo",
    )
    parser.add_argument(
        "--text-only-load",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Leave frozen visual weights on meta to save ~830MB on M4 32GB",
    )
    parser.add_argument(
        "--duplex",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Open-Skydive full-duplex video-stream perception & barge-in",
    )
    parser.add_argument(
        "--multimodal-train",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable multimodal keyframe Dr.GRPO training (sets text_only_load=False "
            "and attaches 640x360 keyframes per step)"
        ),
    )
    parser.add_argument(
        "--capture-hz",
        type=float,
        default=2.5,
        help="Full-duplex frame capture frequency in Hz",
    )
    parser.add_argument(
        "--frame-diff-threshold",
        type=float,
        default=0.025,
        help="L1 MAD threshold to accept a changed frame",
    )
    parser.add_argument(
        "--scene-cut-threshold",
        type=float,
        default=0.12,
        help="L1 MAD threshold triggering a Barge-In interrupt",
    )
    parser.add_argument(
        "--max-idle-interval-s",
        type=float,
        default=4.0,
        help="Force-accept a keyframe after this many seconds of static video",
    )
    parser.add_argument(
        "--visual-ui-grounding",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable visual UI grounding in lobby/hero_select/tutorial when --duplex",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--max-prompt-tokens", type=int, default=1200)
    parser.add_argument("--max-output-tokens", type=int, default=150)
    parser.add_argument("--max-context", type=int, default=2048)
    parser.add_argument("--infer-port", type=int, default=8020)
    parser.add_argument("--proxy-port", type=int, default=8021)
    parser.add_argument("--output", type=Path, default=Path("artifacts/battlegrounds"))
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help=(
            "Directory for multimodal SFT dataset recording "
            "(default: <output>/sft_dataset)"
        ),
    )
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help=(
            "Optional LoRA adapter path (MLX .safetensors or PEFT dir) to seed "
            "<output>/adapter.safetensors when it does not yet exist"
        ),
    )
    parser.add_argument("--stream-youtube-id", default=None)
    parser.add_argument(
        "--stream-bilibili-room",
        type=parse_bilibili_room_id,
        default=None,
        help="Bilibili live room ID (strictly numeric digits) for dashboard telemetry",
    )
    parser.add_argument(
        "--stream-url-file",
        type=Path,
        default=None,
        help=(
            "Optional file path containing a dynamic live HTTPS stream URL "
            "(e.g. /Volumes/workspace/bg-rl-live/live-stream-url.txt); "
            "cached by mtime and published on every heartbeat"
        ),
    )
    parser.add_argument(
        "--stream-live-url",
        default=None,
        help=(
            "Optional static HTTPS live stream URL "
            "(trycloudflare.com, cormick.tech, or HTTPS /stream.mjpg|/frame.jpg)"
        ),
    )
    parser.add_argument(
        "--dry-run-mock-url",
        default=None,
        help="Optional OpenAI-compatible mock endpoint for offline dry-run tests",
    )
    parser.add_argument("--dry-run-turns", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.update_every_matches < 1:
        parser.error("--update-every-matches must be >= 1")
    logger.info(
        "Starting Battlegrounds online RL runner: mode=%s algorithm=%s "
        "duplex=%s multimodal_train=%s update_every_matches=%d max_cycles=%d",
        args.mode,
        args.algorithm,
        args.duplex,
        args.multimodal_train,
        args.update_every_matches,
        args.max_cycles,
    )
    result = asyncio.run(run_online_rl(args))
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
