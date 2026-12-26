from __future__ import annotations

import ast
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import MockOpenAI, image_urls_of, user_text_of

from scripts import run_bg_online_rl
from skydive import (
    VISION_ONLY_SYSTEM_PROMPT,
    ArchonClient,
    BaseExecutor,
    BattlegroundsAgent,
    BattlegroundsSFTDatasetRecorder,
    BoardGeometry,
    DryRunExecutor,
    DryRunMatchSimulator,
    EpisodeOutcome,
    ExecutionResult,
    ExecutorCommand,
    FullDuplexHarness,
    GamePlugin,
    HearthstoneBGPlugin,
    ParsedAction,
    PolicyMode,
    RewardOracle,
    StepFeedback,
    TrajectoryStep,
    VisualAction,
    VisualObservation,
    find_power_log_leakage,
    ground_primitive_action,
    ground_vision_action,
    legal_action_to_vision_action,
    normalize_policy_mode,
    parse_primitive_visual_action,
    parse_vision_action,
    read_jsonl_records,
)


class ToyOracle:
    def __init__(self, target_steps: int = 4):
        self.target_steps = target_steps
        self.seen_ops: list[str] = []

    def on_step(
        self,
        obs: VisualObservation,
        action: VisualAction,
        exec_result: ExecutionResult,
    ) -> StepFeedback:
        self.seen_ops.append(action.op)
        done = len(self.seen_ops) >= self.target_steps
        return StepFeedback(
            reward=1.0 if exec_result.ok else -0.5,
            done=done,
            state_changed=obs.frame_changed,
            action_valid=exec_result.ok,
            turn=len(self.seen_ops),
            info={"step_ok": 1.0 if exec_result.ok else 0.0},
        )

    def on_episode_end(
        self, episode_id: str, trajectory: Sequence[TrajectoryStep]
    ) -> EpisodeOutcome:
        rewards = {s.response_id: s.feedback.reward for s in trajectory}
        total = sum(rewards.values()) / max(1, len(rewards))
        return EpisodeOutcome(
            episode_id=episode_id,
            total_reward=round(total, 4),
            step_rewards=rewards,
            outcome_tag="toy:win",
            metrics={"steps": len(trajectory), "ops": list(self.seen_ops)},
        )


class ToyLogFreeGamePlugin:
    name: str = "toy_canvas"

    def __init__(self, target_steps: int = 4):
        self._oracle = ToyOracle(target_steps=target_steps)
        self.recoveries = 0

    def system_prompt(self, policy_mode: PolicyMode) -> str:
        _ = policy_mode
        return (
            "Control the toy canvas using CLICK(x, y), DRAG(x1, y1, x2, y2), "
            "KEY(name), or WAIT inside <action>...</action>."
        )

    def build_prompt(
        self, obs: VisualObservation, policy_mode: PolicyMode
    ) -> list[dict[str, Any]]:
        recent = " -> ".join(obs.action_history) if obs.action_history else "none"
        return [
            {"role": "system", "content": self.system_prompt(policy_mode)},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": obs.data_url}},
                    {
                        "type": "text",
                        "text": f"Step {obs.step_idx} | Recent: {recent}",
                    },
                ],
            },
        ]

    def parse_action(
        self, raw_text: str, obs: VisualObservation, policy_mode: PolicyMode
    ) -> ParsedAction:
        _ = obs, policy_mode
        start = raw_text.find("<action>")
        end = raw_text.find("</action>")
        if start < 0 or end < 0 or end <= start:
            return ParsedAction(
                action=None,
                think_text="missing tag",
                valid=False,
                raw_text=raw_text,
                error="missing <action>",
            )
        body = raw_text[start + len("<action>") : end].strip()
        return parse_primitive_visual_action(
            body, think_text="toy step", raw_text=raw_text
        )

    def ground_action(
        self,
        parsed: ParsedAction,
        obs: VisualObservation,
        geometry: BoardGeometry,
    ) -> list[ExecutorCommand]:
        _ = obs
        if not parsed.valid or parsed.action is None:
            return []
        return ground_primitive_action(parsed.action, geometry)

    def reward_oracle(self) -> RewardOracle:
        return self._oracle

    def is_episode_active(self, obs: VisualObservation) -> bool:
        _ = obs
        return True

    async def recover_if_needed(
        self,
        obs: VisualObservation | None,
        *,
        executor: BaseExecutor,
        error: BaseException | None = None,
    ) -> bool:
        _ = obs, executor, error
        self.recoveries += 1
        return True


class RecordingTelemetrySink:
    def __init__(self) -> None:
        self.statuses: list[tuple[str, dict[str, Any]]] = []
        self.steps: list[TrajectoryStep] = []
        self.outcomes: list[EpisodeOutcome] = []

    async def on_step(self, episode_id: str, step: TrajectoryStep) -> None:
        _ = episode_id
        self.steps.append(step)

    async def on_episode_end(self, outcome: EpisodeOutcome) -> None:
        self.outcomes.append(outcome)

    async def on_status(self, phase: str, detail: dict[str, Any]) -> None:
        self.statuses.append((phase, dict(detail)))


def _chat_response(resp_id: str, content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": resp_id,
            "object": "chat.completion",
            "created": 1700000000,
            "model": "qwen3-vl-8b",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        },
    )


def test_generic_plugin_and_harness_have_zero_battlegrounds_imports() -> None:
    skydive_dir = Path(__file__).resolve().parent.parent / "skydive"
    forbidden = {
        "power_log",
        "state_prompt",
        "cards",
        "playbook",
        "reward",
        "agent",
        "duplex",
        "games",
    }
    for fname in ("plugin.py", "harness.py"):
        tree = ast.parse((skydive_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                if parts[0] == "skydive" and len(parts) > 1:
                    assert parts[1] not in forbidden, (
                        f"{fname} must not import skydive.{parts[1]}"
                    )


def test_toy_log_free_plugin_e2e_with_full_duplex_harness() -> None:
    plugin = ToyLogFreeGamePlugin(target_steps=4)
    assert isinstance(plugin, GamePlugin)
    executor = DryRunExecutor(geometry=BoardGeometry(width=1000.0, height=500.0))
    sink = RecordingTelemetrySink()

    scripted_replies = [
        "<think>Click target</think>\n<action>CLICK(0.25, 0.50)</action>",
        "<think>Drag block</think>\n<action>DRAG(0.10, 0.20, 0.80, 0.90)</action>",
        "<think>Jump</think>\n<action>KEY(space)</action>",
        "<think>Hold</think>\n<action>WAIT</action>",
    ]
    seen_prompts: list[str] = []
    submitted_groups: list[dict[str, Any]] = []
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_prompts.append(user_text_of(body))
            assert len(image_urls_of(body["messages"])) == 1
            reply = scripted_replies[min(call_idx, len(scripted_replies) - 1)]
            call_idx += 1
            return _chat_response(f"toy-resp-{call_idx}", reply)
        if request.url.path == "/v1/rl/groups":
            payload = json.loads(request.content.decode("utf-8"))
            submitted_groups.append(payload)
            return httpx.Response(
                200,
                json={
                    "trajectories": len(payload["episodes"]),
                    "missing": [],
                    "version": 1,
                },
            )
        return httpx.Response(404)

    async def _run() -> EpisodeOutcome:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http:
            archon = ArchonClient("http://127.0.0.1:8000", http_client=http)
            harness = FullDuplexHarness(
                plugin,
                executor,
                archon_client=archon,
                telemetry_sink=sink,
                policy_mode="vision-only",
                action_history_window=2,
                max_steps=10,
            )
            return await harness.run_episode(episode_id="toy-ep-1")

    outcome = asyncio.run(_run())
    assert outcome.episode_id == "toy-ep-1"
    assert outcome.total_reward == 1.0
    assert outcome.outcome_tag == "toy:win"
    assert len(sink.steps) == 4
    assert len(sink.outcomes) == 1

    assert [cmd.kind for cmd in executor.history] == ["click", "drag", "key"]
    assert executor.history[0].x1 == pytest.approx(250.0)
    assert executor.history[0].y1 == pytest.approx(250.0)
    assert executor.history[1].x2 == pytest.approx(800.0)
    assert executor.history[1].y2 == pytest.approx(450.0)
    assert executor.history[2].key == "space"

    assert "Recent: none" in seen_prompts[0]
    assert "CLICK(0.2500, 0.5000)" in seen_prompts[1]
    assert "DRAG(0.1000, 0.2000, 0.8000, 0.9000)" in seen_prompts[2]
    assert "CLICK(0.2500, 0.5000)" not in seen_prompts[3]
    assert "KEY(space)" in seen_prompts[3]

    assert len(submitted_groups) == 1
    assert submitted_groups[0]["task"] == "toy_canvas"
    assert len(submitted_groups[0]["episodes"]) == 4


def test_full_duplex_harness_training_pause_and_recovery() -> None:
    plugin = ToyLogFreeGamePlugin(target_steps=1)
    executor = DryRunExecutor()
    sink = RecordingTelemetrySink()
    chat_attempts = 0
    status_polls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_attempts, status_polls
        if request.url.path == "/v1/chat/completions":
            chat_attempts += 1
            if chat_attempts == 1:
                raise httpx.ReadTimeout("GPU training step in progress")
            return _chat_response("resp-after-pause", "<action>WAIT</action>")
        if request.url.path == "/v1/rl/status":
            status_polls += 1
            if status_polls == 1:
                return httpx.Response(
                    200,
                    json={
                        "version": 3,
                        "steps": 3,
                        "submitted": {"groups": 2},
                        "queued": 1,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "version": 4,
                    "steps": 4,
                    "submitted": {"groups": 0},
                    "queued": 0,
                },
            )
        if request.url.path == "/v1/rl/groups":
            return httpx.Response(
                200, json={"trajectories": 1, "missing": [], "version": 4}
            )
        return httpx.Response(404)

    async def _run() -> tuple[FullDuplexHarness, EpisodeOutcome]:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http:
            archon = ArchonClient("http://127.0.0.1:8000", http_client=http)
            harness = FullDuplexHarness(
                plugin,
                executor,
                archon_client=archon,
                telemetry_sink=sink,
                training_poll_interval_s=0.01,
                max_steps=4,
            )
            outcome = await harness.run_episode(episode_id="pause-ep")
            return harness, outcome

    harness, outcome = asyncio.run(_run())
    assert harness.training_pause_events == 1
    assert chat_attempts == 2
    assert status_polls >= 2
    assert outcome.total_reward == 1.0
    assert any(phase == "training" for phase, _ in sink.statuses)


def test_hearthstone_bg_plugin_vision_only_zero_leakage_and_hybrid() -> None:
    sim = DryRunMatchSimulator(seed=7, max_turns=2)
    plugin = HearthstoneBGPlugin(process_reward_weight=0.35)
    assert isinstance(plugin, GamePlugin)
    assert plugin.system_prompt("vision-only") == VISION_ONLY_SYSTEM_PROMPT

    executor = DryRunExecutor()
    vision_requests: list[dict[str, Any]] = []
    step_replies = [
        "<think>Buy first shop minion.</think>\n<action>BUY(0)</action>",
        "<think>Play minion from hand.</think>\n<action>PLAY(0)</action>",
        "<think>End turn now.</think>\n<action>END_TURN</action>",
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            vision_requests.append(body)
            reply = step_replies[min(idx, len(step_replies) - 1)]
            idx += 1
            if idx == 1:
                sim.apply(
                    legal_action_to_vision_action("BUY", "BUY [1]", {"shop_index": 0})
                    and sim.state.shop
                    and __import__(
                        "skydive.state_prompt", fromlist=["generate_legal_actions"]
                    ).generate_legal_actions(sim.state)[0]
                )
            elif idx >= 3:
                sim.state.phase = "game_over"
                sim.state.placement = 2
            return _chat_response(f"bg-vis-{idx}", reply)
        return httpx.Response(404)

    async def _run_vision() -> EpisodeOutcome:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http:
            archon = ArchonClient("http://127.0.0.1:8000", http_client=http)
            harness = FullDuplexHarness(
                plugin,
                executor,
                archon_client=archon,
                policy_mode="vision-only",
                submit_rl_group=False,
                max_steps=5,
                privileged_context_fn=lambda: sim.state,
            )
            return await harness.run_episode(episode_id="bg-vis-ep")

    outcome = asyncio.run(_run_vision())
    assert outcome.metrics["placement"] == 2
    assert len(vision_requests) >= 2
    for req in vision_requests:
        leaks = find_power_log_leakage(req["messages"])
        assert leaks == [], f"Unexpected Power.log leakage: {leaks}"
        assert len(image_urls_of(req["messages"])) == 1
        assert "Recent actions:" in user_text_of(req)

    sim_hybrid = DryRunMatchSimulator(seed=7, max_turns=2)
    frame = asyncio.run(executor.capture_frame(width=640, height=360))
    assert frame is not None
    obs_hybrid = VisualObservation(
        frame_jpeg=frame.jpeg_bytes,
        width=frame.width,
        height=frame.height,
        timestamp=frame.timestamp,
        episode_id="bg-hyb-ep",
        step_idx=0,
        privileged_context=sim_hybrid.state,
    )
    hyb_msgs = plugin.build_prompt(obs_hybrid, "hybrid")
    assert len(hyb_msgs) == 2
    parsed_hyb = plugin.parse_action(
        "<think>Pick action 0.</think>\n<action>0</action>",
        obs_hybrid,
        "hybrid",
    )
    assert parsed_hyb.valid is True
    assert parsed_hyb.action is not None
    cmds = plugin.ground_action(parsed_hyb, obs_hybrid, executor.geometry)
    assert len(cmds) >= 1


def test_battlegrounds_agent_vision_only_zero_leakage_e2e(tmp_path: Path) -> None:
    replies = [
        "<think>Buy first shop unit visually.</think>\n<action>BUY(0)</action>",
        "<think>Play card from hand onto board.</think>\n<action>PLAY(0)</action>",
        "<think>Finish recruiting turn.</think>\n<action>END_TURN</action>",
        "<think>Upgrade tavern visually.</think>\n<action>UPGRADE</action>",
        "<think>Done with turn.</think>\n<action>END_TURN</action>",
    ]
    recorder = BattlegroundsSFTDatasetRecorder(
        dataset_dir=tmp_path / "vision_ds",
        model_name="qwen3-vl-8b",
        mode="dry-run",
    )
    executor = DryRunExecutor()
    agent = BattlegroundsAgent(
        executor=executor,
        dataset_recorder=recorder,
        model_name="qwen3-vl-8b",
        policy_mode="vision-only",
        action_history_window=5,
        process_reward_weight=0.35,
    )
    assert agent.policy_mode == "vision-only"
    assert agent.attach_frames is True

    call_num = 0

    def _responder(body: dict[str, Any]) -> str:
        nonlocal call_num
        _ = body
        out = replies[min(call_num, len(replies) - 1)]
        call_num += 1
        return out

    with MockOpenAI(_responder) as mock:
        rewards = asyncio.run(
            agent.run(
                {"mode": "dry-run", "seed": 11, "max_turns": 2},
                base_url=mock.url,
                api_key="test-key",
            )
        )
        assert len(mock.bodies) >= 3
        forbidden_substrings = (
            "Entity",
            "Gold:",
            "Gold=",
            "Tavern Tier",
            "Tier=",
            "Shop (",
            "Shop:",
            "Board (",
            "Board:",
            "Hand:",
            "Legal Actions",
            "Actions:\n",
            "The Lich King",
            "Reborn Rites",
        )
        for req in mock.bodies:
            leaks = find_power_log_leakage(req["messages"])
            assert leaks == [], f"Zero-leakage violated: {leaks}"
            full_prompt = json.dumps(req["messages"], ensure_ascii=False)
            for bad in forbidden_substrings:
                assert bad not in full_prompt, f"Found {bad!r} in vision-only prompt"
            assert len(image_urls_of(req["messages"])) == 1
            assert "Recent actions:" in user_text_of(req)

        assert "Recent actions: none" in user_text_of(mock.bodies[0])
        assert "BUY(0)" in user_text_of(mock.bodies[1])
        assert "BUY(0) -> PLAY(0)" in user_text_of(mock.bodies[2])

    assert agent.last_match_summary is not None
    assert len(rewards) == len(agent.last_match_summary.response_ids)
    assert len(executor.history) >= 3
    recorded = read_jsonl_records(tmp_path / "vision_ds" / "sft_turns.jsonl")
    assert len(recorded) == len(rewards)
    assert recorded[0]["action"]["policy_mode"] == "vision-only"
    assert find_power_log_leakage(recorded[0]["messages"][:2]) == []


def test_vision_action_parser_and_grounding_coverage() -> None:
    geom = BoardGeometry(width=1280.0, height=720.0)
    cases = [
        ("PICK_HERO(2)", "PICK_HERO", (2,), 2),
        ("BUY(1)", "BUY", (1,), 1),
        ("PLAY(0)", "PLAY", (0,), 1),
        ("PLAY(1, 3)", "PLAY", (1, 3), 1),
        ("SELL(2)", "SELL", (2,), 1),
        ("REORDER(0, 1)", "REORDER", (0, 1), 1),
        ("UPGRADE", "UPGRADE", (), 1),
        ("REFRESH", "REFRESH", (), 1),
        ("FREEZE", "FREEZE", (), 1),
        ("HERO_POWER", "HERO_POWER", (), 1),
        ("DISCOVER(1)", "DISCOVER", (1,), 1),
        ("BUY_TIMEWARPED(4)", "BUY_TIMEWARPED", (4,), 1),
        ("END_TURN", "END_TURN", (), 1),
        ("CLICK(0.5, 0.5)", "CLICK", (0.5, 0.5), 1),
        ("DRAG(0.1, 0.2, 0.8, 0.9)", "DRAG", (0.1, 0.2, 0.8, 0.9), 1),
        ("WAIT", "WAIT", (), 0),
    ]
    for raw, op, args, expected_cmds in cases:
        parsed = parse_vision_action(f"<think>ok</think>\n<action>{raw}</action>")
        assert parsed.valid is True, f"Failed to parse {raw}: {parsed.error}"
        assert parsed.action is not None
        assert parsed.action.op == op
        assert parsed.action.args == args
        cmds = ground_vision_action(parsed.action, geom)
        assert len(cmds) == expected_cmds

    for bad in ("BUY(9)", "PICK_HERO(5)", "PLAY(12)", "REORDER(2, 2)", "UNKNOWN(0)"):
        parsed = parse_vision_action(f"<action>{bad}</action>")
        assert parsed.valid is False

    assert normalize_policy_mode("vision_only") == "vision-only"
    with pytest.raises(ValueError):
        normalize_policy_mode("invalid-mode")


def test_run_bg_online_rl_cli_accepts_policy_mode_vision_only(tmp_path: Path) -> None:
    parser = run_bg_online_rl.build_arg_parser()
    args = parser.parse_args(
        [
            "--mode",
            "dry-run",
            "--policy-mode",
            "vision-only",
            "--eval-only",
            "--max-matches",
            "1",
            "--dry-run-turns",
            "1",
            "--output",
            str(tmp_path / "out"),
        ]
    )
    assert args.policy_mode == "vision-only"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3-vl-8b"}]})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            assert find_power_log_leakage(body["messages"]) == []
            return _chat_response(
                "rl-vis-1",
                "<think>End turn.</think>\n<action>END_TURN</action>",
            )
        return httpx.Response(404)

    async def _run() -> dict[str, Any]:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http:
            return await run_bg_online_rl.run_online_rl(args, http_client=http)

    summary = asyncio.run(_run())
    assert summary["policy_mode"] == "vision-only"
    assert summary["matches_completed"] == 1
