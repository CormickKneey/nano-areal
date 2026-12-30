from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from skydive.duplex import build_hybrid_multimodal_prompt
from skydive.executor import (
    BaseExecutor,
    BoardGeometry,
    ExecutionResult,
    ExecutorCommand,
    action_to_commands,
)
from skydive.plugin import (
    EpisodeOutcome,
    ParsedAction,
    PolicyMode,
    StepFeedback,
    TrajectoryStep,
    VisualAction,
    VisualObservation,
    normalize_policy_mode,
)
from skydive.power_log import BattlegroundsState
from skydive.reward import (
    StepOutcome,
    compute_step_rewards_with_breakdown,
    extract_board_metrics,
    placement_reward,
)
from skydive.state_prompt import (
    SYSTEM_PROMPT,
    LegalAction,
    build_prompt,
    generate_legal_actions,
    parse_decision,
)
from skydive.vision_policy import (
    VISION_ONLY_SYSTEM_PROMPT,
    build_vision_only_prompt,
    ground_vision_action,
    legal_action_to_vision_action,
    match_vision_action_to_legal,
    parse_vision_action,
)
from skydive.visual_frontend import (
    DUAL_VISION_SYSTEM_PROMPT,
    SomDetectionResult,
    VisualFrontend,
    VisualHudState,
    VisualRewardOracle,
    build_dual_vision_prompt,
    detect_som_slots,
    resolve_som_action,
)


def _extract_state(privileged_context: Any) -> BattlegroundsState | None:
    if isinstance(privileged_context, BattlegroundsState):
        return privileged_context
    if isinstance(privileged_context, dict):
        st = privileged_context.get("state")
        if isinstance(st, BattlegroundsState):
            return st
    return None


class HearthstoneBGRewardOracle:
    def __init__(
        self,
        *,
        gamma: float = 0.95,
        process_reward_weight: float = 0.35,
    ):
        self.gamma = float(gamma)
        self.process_reward_weight = float(process_reward_weight)
        self._turn_combat_deltas: dict[int, int] = {}
        self._last_state: BattlegroundsState | None = None
        self._legal_hits = 0
        self._total_steps = 0

    def reset(self) -> None:
        self._turn_combat_deltas.clear()
        self._last_state = None
        self._legal_hits = 0
        self._total_steps = 0

    def on_step(
        self,
        obs: VisualObservation,
        action: VisualAction,
        exec_result: ExecutionResult,
    ) -> StepFeedback:
        self._total_steps += 1
        state = _extract_state(obs.privileged_context)
        if state is None:
            return StepFeedback(
                reward=0.0,
                done=False,
                state_changed=obs.frame_changed,
                action_valid=exec_result.ok,
                turn=1,
            )

        self._last_state = state
        if state.last_combat_hp_delta != 0:
            self._turn_combat_deltas[state.turn] = state.last_combat_hp_delta
        legal_actions = generate_legal_actions(state)
        matched = match_vision_action_to_legal(
            action, legal_actions, phase=state.phase
        )
        is_legal = matched is not None
        if is_legal:
            self._legal_hits += 1

        metrics = extract_board_metrics(state)
        return StepFeedback(
            reward=0.0,
            done=(state.phase == "game_over"),
            state_changed=obs.frame_changed,
            action_valid=is_legal and exec_result.ok,
            turn=max(1, int(state.turn)),
            info={
                "legal_match": 1.0 if is_legal else 0.0,
                "gold": float(metrics["gold"]),
                "tavern_tier": float(metrics["tavern_tier"]),
            },
        )

    def on_episode_end(
        self,
        episode_id: str,
        trajectory: Sequence[TrajectoryStep],
    ) -> EpisodeOutcome:
        if not trajectory:
            return EpisodeOutcome(
                episode_id=episode_id,
                total_reward=0.0,
                metrics={"steps": 0, "legal_action_rate": 0.0},
            )

        step_outcomes: list[StepOutcome] = []
        final_state = self._last_state
        for step in trajectory:
            st = _extract_state(step.observation.privileged_context)
            if st is not None:
                final_state = st
            metrics = extract_board_metrics(st) if st is not None else {}
            unspent = (
                int(metrics.get("gold", 0))
                if step.action.op.upper() == "END_TURN"
                else 0
            )
            step_outcomes.append(
                StepOutcome(
                    response_id=step.response_id,
                    turn=step.turn,
                    step_idx=step.step_idx,
                    action_type=step.action.op.upper(),
                    unspent_gold_at_end_turn=unspent,
                    combat_hp_delta=0,
                    invalid_action=not step.parsed.valid,
                    truncated=False,
                    state_changed=step.feedback.state_changed,
                    effective_hp=metrics.get("effective_hp"),
                    tavern_tier=int(metrics.get("tavern_tier", 1)),
                    upgrade_cost=int(metrics.get("upgrade_cost", 0)),
                    gold=int(metrics.get("gold", 0)),
                    board_count=int(metrics.get("board_count", 0)),
                    board_stats=int(metrics.get("board_stats", 0)),
                    playable_hand_minions=int(metrics.get("playable_hand_minions", 0)),
                    has_affordable_shop_buy=bool(
                        metrics.get("has_affordable_shop_buy", False)
                    ),
                    min_shop_cost=metrics.get("min_shop_cost"),
                    can_upgrade_tavern=bool(metrics.get("can_upgrade_tavern", False)),
                )
            )

        placement = final_state.placement if final_state is not None else None
        final_metrics = extract_board_metrics(final_state) if final_state else {}
        step_rewards, breakdowns = compute_step_rewards_with_breakdown(
            step_outcomes,
            placement,
            gamma=self.gamma,
            process_reward_weight=self.process_reward_weight,
            turn_combat_deltas=self._turn_combat_deltas,
            final_effective_hp=final_metrics.get("effective_hp"),
            final_board_stats=final_metrics.get("board_stats"),
            final_tavern_tier=final_metrics.get("tavern_tier"),
        )
        step_info = {rid: bd.to_info() for rid, bd in breakdowns.items()}
        total_reward = (
            placement_reward(placement)
            if placement is not None
            else (sum(step_rewards.values()) / max(1, len(step_rewards)))
        )
        outcome_tag = (
            f"top4:p{placement}"
            if placement is not None and placement <= 4
            else (f"bottom4:p{placement}" if placement is not None else None)
        )
        legal_rate = (
            round(self._legal_hits / max(1, self._total_steps), 4)
            if self._total_steps > 0
            else 0.0
        )
        return EpisodeOutcome(
            episode_id=episode_id,
            total_reward=round(float(total_reward), 6),
            step_rewards=step_rewards,
            step_info=step_info,
            outcome_tag=outcome_tag,
            metrics={
                "placement": placement,
                "steps": len(trajectory),
                "turns_played": final_state.turn if final_state is not None else 0,
                "legal_action_rate": legal_rate,
            },
        )


class HearthstoneBGPlugin:
    name: str = "hearthstone_bg"

    def __init__(
        self,
        *,
        playbook_rules: list[str] | None = None,
        max_prompt_tokens: int = 1800,
        action_history_window: int = 6,
        gamma: float = 0.95,
        process_reward_weight: float = 0.35,
    ):
        self.playbook_rules = list(playbook_rules or [])
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.action_history_window = int(action_history_window)
        self._oracle = HearthstoneBGRewardOracle(
            gamma=gamma,
            process_reward_weight=process_reward_weight,
        )
        self._visual_oracle = VisualRewardOracle(
            gamma=gamma,
            process_reward_weight=process_reward_weight,
        )
        self._visual_frontend = VisualFrontend()
        self._last_som: SomDetectionResult | None = None
        self._last_hud: VisualHudState | None = None

    def system_prompt(self, policy_mode: PolicyMode) -> str:
        mode = normalize_policy_mode(policy_mode)
        if mode == "dual-vision":
            return DUAL_VISION_SYSTEM_PROMPT
        if mode == "vision-only":
            return VISION_ONLY_SYSTEM_PROMPT
        return SYSTEM_PROMPT

    def build_prompt(
        self, obs: VisualObservation, policy_mode: PolicyMode
    ) -> list[dict[str, Any]]:
        mode = normalize_policy_mode(policy_mode)
        if mode == "dual-vision":
            out = self._visual_frontend.process_frame(obs.frame_jpeg)
            self._last_som = out.som
            self._last_hud = out.hud
            return build_dual_vision_prompt(
                out.data_url,
                som=out.som,
                hud=out.hud,
                action_history=obs.action_history,
                frame_changed=obs.frame_changed,
                history_window=self.action_history_window,
            )
        if mode == "vision-only":
            return build_vision_only_prompt(
                obs.data_url,
                action_history=obs.action_history,
                frame_changed=obs.frame_changed,
                history_window=self.action_history_window,
            )

        state = _extract_state(obs.privileged_context)
        if state is None:
            raise ValueError(
                "HearthstoneBGPlugin hybrid mode requires BattlegroundsState "
                "in obs.privileged_context"
            )
        legal_actions = generate_legal_actions(state)
        text_msgs = build_prompt(
            state,
            legal_actions,
            self.playbook_rules,
            max_prompt_tokens=self.max_prompt_tokens,
        )
        return build_hybrid_multimodal_prompt(text_msgs, obs.data_url)

    def parse_action(
        self, raw_text: str, obs: VisualObservation, policy_mode: PolicyMode
    ) -> ParsedAction:
        mode = normalize_policy_mode(policy_mode)
        if mode in ("vision-only", "dual-vision"):
            return parse_vision_action(raw_text)

        state = _extract_state(obs.privileged_context)
        legal_actions: list[LegalAction] = (
            generate_legal_actions(state) if state is not None else []
        )
        parsed_dec = parse_decision(raw_text, legal_actions)
        if not parsed_dec.valid or parsed_dec.action is None:
            return ParsedAction(
                action=None,
                think_text=parsed_dec.think_text,
                valid=False,
                raw_text=raw_text,
                error=parsed_dec.error,
            )
        phase = state.phase if state is not None else "recruiting"
        vis_act = legal_action_to_vision_action(
            parsed_dec.action.action_type,
            parsed_dec.action.label,
            parsed_dec.action.params,
            phase=phase,
        ) or VisualAction(
            op=parsed_dec.action.action_type,
            label=parsed_dec.action.label,
            raw=str(parsed_dec.action.action_id),
        )
        return ParsedAction(
            action=vis_act,
            think_text=parsed_dec.think_text,
            valid=True,
            raw_text=raw_text,
            metadata={
                "action_id": parsed_dec.action.action_id,
                "legal_action": parsed_dec.action,
            },
        )

    def ground_action(
        self,
        parsed: ParsedAction,
        obs: VisualObservation,
        geometry: BoardGeometry,
    ) -> list[ExecutorCommand]:
        legal_act = parsed.metadata.get("legal_action")
        state = _extract_state(obs.privileged_context)
        if isinstance(legal_act, LegalAction) and state is not None:
            return action_to_commands(legal_act, state, geometry)
        if not parsed.valid or parsed.action is None:
            return []
        som = self._last_som
        if som is None and obs.frame_jpeg:
            som = detect_som_slots(obs.frame_jpeg)
        if som is not None:
            return resolve_som_action(parsed.action, som, geometry)
        return ground_vision_action(parsed.action, geometry)

    def reward_oracle(self) -> HearthstoneBGRewardOracle:
        return self._oracle

    def visual_reward_oracle(self) -> VisualRewardOracle:
        return self._visual_oracle

    def is_episode_active(self, obs: VisualObservation) -> bool:
        state = _extract_state(obs.privileged_context)
        if state is None:
            if self._last_hud is not None:
                return self._last_hud.phase not in ("GAME_OVER", "BG_LOBBY")
            return True
        return state.phase != "game_over"

    async def recover_if_needed(
        self,
        obs: VisualObservation | None,
        *,
        executor: BaseExecutor,
        error: BaseException | None = None,
    ) -> bool:
        _ = obs, error
        return await executor.launch_hearthstone(force_restart=False)
