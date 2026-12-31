from __future__ import annotations

import base64
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from skydive.executor import (
    BaseExecutor,
    BoardGeometry,
    ExecutionResult,
    ExecutorCommand,
    normalized_to_pixel,
)

PolicyMode = Literal["hybrid", "vision-only", "dual-vision"]
VALID_POLICY_MODES: tuple[str, ...] = ("hybrid", "vision-only", "dual-vision")
PRIMITIVE_VISUAL_OPS: frozenset[str] = frozenset({"CLICK", "DRAG", "KEY", "WAIT"})

_UNIT_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_OP_CALL_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?\s*$")
_SPACE_SPLIT_RE = re.compile(r"[\s,]+")


def normalize_policy_mode(mode: str | None) -> PolicyMode:
    if mode is None:
        return "hybrid"
    cleaned = str(mode).strip().lower().replace("_", "-")
    if cleaned == "hybrid":
        return "hybrid"
    if cleaned == "vision-only":
        return "vision-only"
    if cleaned == "dual-vision":
        return "dual-vision"
    raise ValueError(
        f"Unsupported policy_mode {mode!r}; expected one of {VALID_POLICY_MODES}"
    )


@dataclass(frozen=True)
class VisualObservation:
    frame_jpeg: bytes
    width: int
    height: int
    timestamp: float
    episode_id: str
    step_idx: int
    action_history: tuple[str, ...] = ()
    frame_changed: bool = True
    frame_diff: float = 1.0
    privileged_context: Any | None = None

    @property
    def data_url(self) -> str:
        encoded = base64.b64encode(self.frame_jpeg).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"


@dataclass(frozen=True)
class VisualAction:
    op: str
    args: tuple[Any, ...] = ()
    label: str = ""
    raw: str = ""

    @property
    def is_primitive(self) -> bool:
        return self.op.upper() in PRIMITIVE_VISUAL_OPS

    def canonical_str(self) -> str:
        op_u = self.op.upper()
        if not self.args:
            return op_u
        if op_u in ("CLICK", "DRAG"):
            parts = [f"{float(v):.4f}" for v in self.args]
            return f"{op_u}({', '.join(parts)})"
        parts = [str(v) for v in self.args]
        return f"{op_u}({', '.join(parts)})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op.upper(),
            "args": list(self.args),
            "canonical": self.canonical_str(),
            "label": self.label or self.canonical_str(),
            "raw": self.raw,
        }


@dataclass(frozen=True)
class ParsedAction:
    action: VisualAction | None
    think_text: str
    valid: bool
    raw_text: str = ""
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepFeedback:
    reward: float = 0.0
    done: bool = False
    state_changed: bool = True
    action_valid: bool = True
    turn: int = 1
    info: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class EpisodeOutcome:
    episode_id: str
    total_reward: float
    step_rewards: dict[str, float] = field(default_factory=dict)
    step_info: dict[str, dict[str, float]] = field(default_factory=dict)
    outcome_tag: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrajectoryStep:
    response_id: str
    step_idx: int
    turn: int
    observation: VisualObservation
    parsed: ParsedAction
    action: VisualAction
    execution_ok: bool
    latency_ms: float
    feedback: StepFeedback


def _parse_unit_coord(token: str) -> float | None:
    s = token.strip()
    if not _UNIT_FLOAT_RE.match(s):
        return None
    val = float(s)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        return None
    return round(val, 4)


def parse_primitive_visual_action(
    raw_action: str,
    *,
    think_text: str = "",
    raw_text: str = "",
) -> ParsedAction:
    cleaned = (raw_action or "").strip()
    if not cleaned:
        return ParsedAction(
            action=None,
            think_text=think_text,
            valid=False,
            raw_text=raw_text,
            error="Empty visual action",
        )

    m = _OP_CALL_RE.match(cleaned)
    if m:
        op = m.group(1).upper()
        arg_str = (m.group(2) or "").strip()
        args = [tok for tok in _SPACE_SPLIT_RE.split(arg_str) if tok] if arg_str else []
    else:
        tokens = [tok for tok in _SPACE_SPLIT_RE.split(cleaned) if tok]
        op = tokens[0].upper()
        args = tokens[1:]

    if op == "WAIT":
        if args:
            return ParsedAction(
                action=None,
                think_text=think_text,
                valid=False,
                raw_text=raw_text,
                error="WAIT takes no arguments",
            )
        act = VisualAction(op="WAIT", args=(), label="WAIT", raw=cleaned)
        return ParsedAction(
            action=act, think_text=think_text, valid=True, raw_text=raw_text
        )

    if op == "CLICK":
        if len(args) != 2:
            return ParsedAction(
                action=None,
                think_text=think_text,
                valid=False,
                raw_text=raw_text,
                error="CLICK requires 2 normalized coordinates (x, y)",
            )
        x = _parse_unit_coord(args[0])
        y = _parse_unit_coord(args[1])
        if x is None or y is None:
            return ParsedAction(
                action=None,
                think_text=think_text,
                valid=False,
                raw_text=raw_text,
                error="CLICK coordinates must be finite floats in [0.0, 1.0]",
            )
        act = VisualAction(
            op="CLICK",
            args=(x, y),
            label=f"CLICK({x:.4f}, {y:.4f})",
            raw=cleaned,
        )
        return ParsedAction(
            action=act, think_text=think_text, valid=True, raw_text=raw_text
        )

    if op == "DRAG":
        if len(args) != 4:
            return ParsedAction(
                action=None,
                think_text=think_text,
                valid=False,
                raw_text=raw_text,
                error="DRAG requires 4 normalized coordinates (x1, y1, x2, y2)",
            )
        coords = [_parse_unit_coord(tok) for tok in args]
        if any(c is None for c in coords):
            return ParsedAction(
                action=None,
                think_text=think_text,
                valid=False,
                raw_text=raw_text,
                error="DRAG coordinates must be finite floats in [0.0, 1.0]",
            )
        x1, y1, x2, y2 = (float(c) for c in coords if c is not None)
        act = VisualAction(
            op="DRAG",
            args=(x1, y1, x2, y2),
            label=f"DRAG({x1:.4f}, {y1:.4f}, {x2:.4f}, {y2:.4f})",
            raw=cleaned,
        )
        return ParsedAction(
            action=act, think_text=think_text, valid=True, raw_text=raw_text
        )

    if op == "KEY":
        if len(args) != 1 or not args[0].strip():
            return ParsedAction(
                action=None,
                think_text=think_text,
                valid=False,
                raw_text=raw_text,
                error="KEY requires exactly 1 key name",
            )
        key_name = args[0].strip().strip("'\"")
        if not key_name:
            return ParsedAction(
                action=None,
                think_text=think_text,
                valid=False,
                raw_text=raw_text,
                error="KEY name cannot be empty",
            )
        act = VisualAction(
            op="KEY",
            args=(key_name,),
            label=f"KEY({key_name})",
            raw=cleaned,
        )
        return ParsedAction(
            action=act, think_text=think_text, valid=True, raw_text=raw_text
        )

    return ParsedAction(
        action=None,
        think_text=think_text,
        valid=False,
        raw_text=raw_text,
        error=f"Unsupported primitive visual op: {op!r}",
    )


def ground_primitive_action(
    action: VisualAction,
    geometry: BoardGeometry,
) -> list[ExecutorCommand]:
    op = action.op.upper()
    if op == "WAIT":
        return []
    if op == "CLICK":
        if len(action.args) != 2:
            raise ValueError(f"CLICK expects 2 args, got {action.args!r}")
        pt = normalized_to_pixel(float(action.args[0]), float(action.args[1]), geometry)
        return [
            ExecutorCommand(
                kind="click",
                x1=pt.x,
                y1=pt.y,
                description=action.label or action.canonical_str(),
            )
        ]
    if op == "DRAG":
        if len(action.args) != 4:
            raise ValueError(f"DRAG expects 4 args, got {action.args!r}")
        p1 = normalized_to_pixel(float(action.args[0]), float(action.args[1]), geometry)
        p2 = normalized_to_pixel(float(action.args[2]), float(action.args[3]), geometry)
        return [
            ExecutorCommand(
                kind="drag",
                x1=p1.x,
                y1=p1.y,
                x2=p2.x,
                y2=p2.y,
                duration_ms=280,
                description=action.label or action.canonical_str(),
            )
        ]
    if op == "KEY":
        if len(action.args) != 1:
            raise ValueError(f"KEY expects 1 arg, got {action.args!r}")
        key_name = str(action.args[0])
        return [
            ExecutorCommand(
                kind="key",
                x1=0.0,
                y1=0.0,
                description=action.label or f"KEY({key_name})",
                key=key_name,
            )
        ]
    raise ValueError(f"Not a primitive visual action: {action.op!r}")


@runtime_checkable
class RewardOracle(Protocol):
    def on_step(
        self,
        obs: VisualObservation,
        action: VisualAction,
        exec_result: ExecutionResult,
    ) -> StepFeedback: ...

    def on_episode_end(
        self,
        episode_id: str,
        trajectory: Sequence[TrajectoryStep],
    ) -> EpisodeOutcome: ...


@runtime_checkable
class TelemetrySink(Protocol):
    async def on_step(self, episode_id: str, step: TrajectoryStep) -> None: ...

    async def on_episode_end(self, outcome: EpisodeOutcome) -> None: ...

    async def on_status(self, phase: str, detail: dict[str, Any]) -> None: ...


@runtime_checkable
class GamePlugin(Protocol):
    name: str

    def system_prompt(self, policy_mode: PolicyMode) -> str: ...

    def build_prompt(
        self, obs: VisualObservation, policy_mode: PolicyMode
    ) -> list[dict[str, Any]]: ...

    def parse_action(
        self, raw_text: str, obs: VisualObservation, policy_mode: PolicyMode
    ) -> ParsedAction: ...

    def ground_action(
        self,
        parsed: ParsedAction,
        obs: VisualObservation,
        geometry: BoardGeometry,
    ) -> list[ExecutorCommand]: ...

    def reward_oracle(self) -> RewardOracle: ...

    def is_episode_active(self, obs: VisualObservation) -> bool: ...

    async def recover_if_needed(
        self,
        obs: VisualObservation | None,
        *,
        executor: BaseExecutor,
        error: BaseException | None = None,
    ) -> bool: ...
