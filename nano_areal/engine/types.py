"""
Token-level interaction data structures used by the proxy server and trainer.
Mirrors AReaL's InteractionWithTokenLogpReward.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


def save_tensor_file(
    tensor: torch.Tensor, directory: Path, stem: str | None = None
) -> dict[str, Any]:
    """Persist a tensor as raw contiguous bytes and return compact metadata."""
    directory.mkdir(parents=True, exist_ok=True)
    cpu_t = tensor.detach().cpu().contiguous()
    dtype_name = str(cpu_t.dtype).removeprefix("torch.")
    file_name = f"{stem or uuid.uuid4().hex}.bin"
    path = directory / file_name
    raw = (
        cpu_t.view(torch.uint8).reshape(-1).numpy().tobytes()
        if cpu_t.numel() > 0
        else b""
    )
    path.write_bytes(raw)
    return {
        "path": str(path),
        "shape": list(cpu_t.shape),
        "dtype": dtype_name,
    }


def cleanup_tensor_file(ref: dict[str, Any] | None) -> None:
    """Remove a spilled tensor file and its parent directory if empty."""
    if not ref or not isinstance(ref, dict):
        return
    raw_path = ref.get("path")
    if not raw_path:
        return
    path = Path(str(raw_path))
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return
    try:
        parent = path.parent
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    except OSError:
        pass


def load_tensor_file(ref: dict[str, Any], *, unlink: bool = False) -> torch.Tensor:
    """Load a tensor previously persisted by `save_tensor_file`."""
    path = Path(str(ref["path"]))
    shape = [int(dim) for dim in ref["shape"]]
    dtype_name = str(ref["dtype"]).removeprefix("torch.")
    dtype = getattr(torch, dtype_name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported spilled tensor dtype: {ref['dtype']!r}")
    try:
        raw = path.read_bytes()
    finally:
        if unlink:
            cleanup_tensor_file(ref)
    if not raw:
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)


@dataclass
class InteractionRecord:
    """
    One LLM call captured by the proxy.
    Stores token-level data needed for GRPO gradient computation.
    """
    response_id: str

    # Full tokenized sequence: [prompt tokens] + [response tokens]
    input_ids: list[int] = field(default_factory=list)

    # 1 for response tokens, 0 for prompt tokens
    response_mask: list[int] = field(default_factory=list)

    # Per-token log probabilities for response tokens (length == sum(response_mask))
    token_logprobs: list[float] = field(default_factory=list)

    # Reward assigned via /rl/set_reward (None until set)
    reward: float | None = None

    # Original messages sent to the model (for visualization)
    messages: list[dict] = field(default_factory=list)

    # Raw response content (for reward computation and replay)
    response_content: str = ""

    # Tool calls in the response (parsed)
    tool_calls: list[dict] = field(default_factory=list)

    # Parent interaction_id for multi-turn reward discount
    parent_id: str | None = None

    # vLLM finish_reason. "length" is a truncated generation.
    finish_reason: str | None = None
    pixel_values: torch.Tensor | None = None
    pixel_values_ref: dict[str, Any] | None = None
    image_grid_thw: torch.Tensor | None = None
    policy_model: str | None = None
    policy_version: int | None = None

    def to_trajectory(self, *, load_pixels: bool = True) -> "TrajectoryTensors":
        """Convert to tensor format for the trainer."""
        T = len(self.input_ids)
        input_ids = torch.tensor(self.input_ids, dtype=torch.long)
        response_mask = torch.tensor(self.response_mask, dtype=torch.float)

        # Align logprobs: proxy stores logprob[i] = log P(token[i+1] | token[:i+1])
        # trainer expects [T] tensor aligned with input_ids shift
        logprobs_tensor = torch.zeros(T, dtype=torch.float)
        resp_positions = [i for i, m in enumerate(self.response_mask) if m == 1]
        if len(resp_positions) != len(self.token_logprobs):
            raise ValueError(
                "Response tokens and captured logprobs must have equal lengths"
            )
        for pos, lp in zip(resp_positions, self.token_logprobs):
            if pos < T:
                logprobs_tensor[pos] = lp

        truncated = self.finish_reason in {"length", "max_tokens"}
        has_pixels = (
            self.pixel_values is not None or self.pixel_values_ref is not None
        )
        if has_pixels != (self.image_grid_thw is not None):
            raise ValueError("Pixels and image grid must be supplied together")
        pixels = self.pixel_values
        pixel_ref = self.pixel_values_ref
        if load_pixels and pixels is None and pixel_ref is not None:
            pixels = load_tensor_file(pixel_ref, unlink=False)
        return TrajectoryTensors(
            input_ids=input_ids,
            response_mask=response_mask,
            logprobs=logprobs_tensor,
            reward=0.0 if truncated else (self.reward or 0.0),
            truncated=truncated,
            pixel_values=pixels,
            pixel_values_ref=(None if pixels is not None else pixel_ref),
            image_grid_thw=self.image_grid_thw,
            policy_model=self.policy_model,
            policy_version=self.policy_version,
        )


@dataclass
class TrajectoryTensors:
    """Ready-for-training tensors from one interaction."""
    input_ids: torch.Tensor      # [T]
    response_mask: torch.Tensor  # [T]  float, 0/1
    logprobs: torch.Tensor       # [T]  log probs (0 at prompt positions)
    reward: float
    truncated: bool = False
    pixel_values: torch.Tensor | None = None
    pixel_values_ref: dict[str, Any] | None = None
    image_grid_thw: torch.Tensor | None = None
    policy_model: str | None = None
    policy_version: int | None = None
