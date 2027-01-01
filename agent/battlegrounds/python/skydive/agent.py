from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import random
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from skydive.archon import ArchonClient, sampling_extra_body
from skydive.base import AgentBase
from skydive.dataset import BattlegroundsSFTDatasetRecorder
from skydive.dual_system import (
    HIERARCHICAL_PLAN_SYSTEM_PROMPT,
    DualSystemState,
    DualSystemTelemetry,
    System1Decision,
    build_dual_system_prompt,
    build_feasible_candidates,
    encode_turn_plan_goal,
    parse_turn_plan,
    select_system1_action,
    should_invoke_system2,
    som_shop_signature,
)
from skydive.duplex import (
    GAME_OVER_CONTINUE_COORDS,
    DuplexStreamController,
    FrameDiffGate,
    ParsedUIAction,
    RollingFrameBuffer,
    build_duplex_telemetry,
    build_hybrid_multimodal_prompt,
    build_stream_telemetry,
    detect_bg_lobby_play_button,
    detect_main_menu_button,
    extract_placement_from_text,
    validate_bilibili_room_id,
)
from skydive.executor import (
    BaseExecutor,
    BoardGeometry,
    DryRunExecutor,
    action_to_commands,
    normalize_overlay,
    normalized_to_pixel,
    project_reference_coords,
)
from skydive.playbook import PlaybookStore
from skydive.plugin import PolicyMode, VisualAction, normalize_policy_mode
from skydive.power_log import (
    DEFAULT_UPGRADE_COSTS,
    BattlegroundsState,
    HandCardState,
    HeroState,
    MinionState,
    PowerLogParser,
    PowerLogTailer,
)
from skydive.reward import (
    StepOutcome,
    blend_jepa_gae_rewards,
    compute_step_rewards_with_breakdown,
    extract_board_metrics,
    placement_reward,
)
from skydive.state_prompt import (
    LegalAction,
    build_prompt,
    generate_legal_actions,
    parse_decision,
)
from skydive.telemetry import (
    SupabaseTelemetryClient,
    read_live_stream_url,
)
from skydive.vision_policy import (
    VISION_ONLY_SYSTEM_PROMPT,
    build_vision_only_prompt,
    build_vision_only_user_text,
    ground_vision_action,
    match_vision_action_to_legal,
    parse_vision_action,
)
from skydive.visual_frontend import (
    DUAL_VISION_SYSTEM_PROMPT,
    VISUAL_FRONTEND_HEIGHT,
    VISUAL_FRONTEND_WIDTH,
    SomDetectionResult,
    VisualFrontend,
    VisualFrontendOutput,
    VisualHudState,
    VisualRewardOracle,
    build_dual_vision_prompt,
    decode_rgb_frame,
    resolve_som_action,
)

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_placeholder_hero(card_id: str | None, name: str | None) -> bool:
    cid = (card_id or "").strip()
    nm = (name or "").strip()
    if not cid and not nm:
        return True
    if "HERO_PH" in cid.upper():
        return True
    low = nm.lower()
    return (
        "bartender bob" in low
        or "unknown" in low
        or "placeholder" in low
        or "鲍勃" in nm
    )


def _recruiting_state_key(state: BattlegroundsState) -> tuple[Any, ...]:
    return (
        state.game_id,
        state.turn,
        state.phase,
        state.gold,
        state.tavern_tier,
        state.shop_frozen,
        bool(state.hero.hero_power_exhausted) if state.hero else False,
        state.is_timewarped_shop,
        state.chronum_left,
        tuple(c.entity_id for c in state.timewarped_cards),
        tuple(m.entity_id for m in state.board),
        tuple(c.entity_id for c in state.hand),
        tuple(s.entity_id for s in state.shop),
        tuple(d.entity_id for d in state.discover_options),
    )


def _action_signature(action: LegalAction) -> tuple[Any, ...]:
    p = action.params
    atype = action.action_type
    if atype in ("BUY", "BUY_TIMEWARPED"):
        return (atype, p.get("entity_id"), p.get("shop_index"))
    if atype == "PLAY":
        return (
            atype,
            p.get("entity_id"),
            p.get("board_pos"),
            p.get("target_entity_id"),
        )
    if atype == "SELL":
        return (atype, p.get("entity_id"), p.get("board_index"))
    if atype == "REORDER":
        return (atype, p.get("from_index"), p.get("to_index"))
    if atype == "DISCOVER":
        return (atype, p.get("entity_id"), p.get("choice_index"))
    if atype == "UPGRADE":
        return (atype, p.get("target_tier"))
    if atype == "FREEZE":
        return (atype, p.get("currently_frozen"))
    if atype == "HERO_POWER":
        return (atype, p.get("entity_id"))
    return (atype,)


def _is_match_ready_to_register(state: BattlegroundsState) -> bool:
    if state.phase == "game_over":
        return False
    if state.turn >= 1:
        return True
    if state.phase == "hero_select" and bool(state.discover_options):
        return True
    if state.hero is not None and not _is_placeholder_hero(
        state.hero.card_id, state.hero.name
    ):
        return True
    return False


def _filter_suppressed_actions(
    legal_actions: list[LegalAction],
    suppressed_sigs: set[tuple[Any, ...]],
) -> list[LegalAction]:
    if not suppressed_sigs or len(legal_actions) <= 1:
        return legal_actions
    kept = [
        a
        for a in legal_actions
        if a.action_type in ("END_TURN", "DISCOVER")
        or _action_signature(a) not in suppressed_sigs
    ]
    if not kept:
        return legal_actions
    return [
        LegalAction(
            action_id=idx,
            action_type=a.action_type,
            label=a.label,
            params=dict(a.params),
        )
        for idx, a in enumerate(kept)
    ]


def infer_archetype_tag(state: BattlegroundsState) -> str:
    tribes = [
        m.minion_type for m in state.board if m.minion_type and m.minion_type != "All"
    ]
    if not tribes:
        return "Menagerie" if len(state.board) >= 3 else "Tempo"
    counts = Counter(tribes)
    top_tribe, top_count = counts.most_common(1)[0]
    if top_count >= 3 or (len(tribes) >= 2 and top_count / len(tribes) >= 0.5):
        return top_tribe
    if len(counts) >= 3:
        return "Menagerie"
    return top_tribe


@dataclass
class MatchSummary:
    match_id: str
    started_at: str
    ended_at: str
    hero_name: str
    hero_card_id: str
    placement: int | None
    turns_played: int
    total_reward: float
    policy_version: str
    archetype_tag: str
    response_ids: list[str] = field(default_factory=list)
    step_turns: list[int] = field(default_factory=list)
    step_rewards: dict[str, float] = field(default_factory=dict)
    step_info: dict[str, dict[str, float]] = field(default_factory=dict)
    step_state_changed: list[bool] = field(default_factory=list)
    step_action_valid: list[bool] = field(default_factory=list)


class DryRunMatchSimulator:
    _SHOP_POOL: tuple[tuple[str, str, int, int, str, int], ...] = (
        ("CFM_315", "Alleycat", 1, 1, "Beast", 1),
        ("BGS_115", "Sellemental", 2, 2, "Elemental", 1),
        ("BGS_028", "Deck Swabbie", 2, 2, "Pirate", 1),
        ("BG20_100", "Sun-Bacon Relaxer", 1, 2, "Quilboar", 1),
        ("BG21_000", "Swampstriker", 1, 4, "Murloc", 1),
        ("BGS_019", "Red Whelp", 1, 2, "Dragon", 1),
        ("BGS_071", "Deflect-o-Bot", 3, 2, "Mech", 3),
        ("BG24_001", "Risen Rider", 2, 1, "Undead", 1),
    )

    def __init__(self, seed: int = 42, max_turns: int = 3):
        self.rng = random.Random(seed)
        self.max_turns = max(1, max_turns)
        self._next_eid = 100
        self.state = BattlegroundsState(
            game_id=f"bg-dry-{uuid.uuid4().hex[:10]}",
            turn=1,
            phase="recruiting",
            hero=HeroState(
                entity_id=64,
                card_id="TB_BaconShop_HERO_22",
                name="The Lich King",
                health=30,
                max_health=30,
                armor=8,
                hero_power_id=65,
                hero_power_card_id="TB_BaconShop_HP_022",
                hero_power_name="Reborn Rites",
                hero_power_cost=0,
                hero_power_exhausted=False,
                hero_power_passive=False,
            ),
            gold=3,
            max_gold=3,
            tavern_tier=1,
            upgrade_cost=5,
            refresh_cost=1,
        )
        self._roll_shop()

    def _alloc_id(self) -> int:
        self._next_eid += 1
        return self._next_eid

    def _roll_shop(self) -> None:
        count = min(6, 2 + self.state.tavern_tier)
        offers: list[MinionState] = []
        for pos in range(1, count + 1):
            cid, name, atk, hp, tribe, tier = self.rng.choice(self._SHOP_POOL)
            scale = max(1, self.state.tavern_tier)
            offers.append(
                MinionState(
                    entity_id=self._alloc_id(),
                    card_id=cid,
                    name=name,
                    position=pos,
                    atk=atk + scale - 1,
                    health=hp + scale - 1,
                    max_health=hp + scale - 1,
                    cost=3,
                    tech_level=tier,
                    minion_type=tribe,
                )
            )
        self.state.shop = offers
        self.state.shop_frozen = False

    def apply(self, action: LegalAction) -> int:
        s = self.state
        p = action.params

        if action.action_type == "BUY":
            idx = int(p["shop_index"])
            if (
                0 <= idx < len(s.shop)
                and s.gold >= s.shop[idx].cost
                and len(s.hand) < 10
            ):
                bought = s.shop.pop(idx)
                s.gold -= bought.cost
                s.hand.append(
                    HandCardState(
                        entity_id=bought.entity_id,
                        card_id=bought.card_id,
                        name=bought.name,
                        position=len(s.hand) + 1,
                        card_type=bought.card_type,
                        cost=0,
                        atk=bought.atk,
                        health=bought.health,
                        minion_type=bought.minion_type,
                        keywords=list(bought.keywords),
                    )
                )
            return 0

        if action.action_type == "PLAY":
            idx = int(p["hand_index"])
            if 0 <= idx < len(s.hand) and len(s.board) < 7:
                card = s.hand.pop(idx)
                pos = int(p.get("board_pos", len(s.board) + 1))
                insert_at = max(0, min(len(s.board), pos - 1))
                s.board.insert(
                    insert_at,
                    MinionState(
                        entity_id=card.entity_id,
                        card_id=card.card_id,
                        name=card.name,
                        position=insert_at + 1,
                        atk=card.atk,
                        health=card.health,
                        max_health=card.health,
                        minion_type=card.minion_type,
                        keywords=list(card.keywords),
                    ),
                )
                for i, m in enumerate(s.board, start=1):
                    m.position = i
            return 0

        if action.action_type == "SELL":
            idx = int(p["board_index"])
            if 0 <= idx < len(s.board):
                s.board.pop(idx)
                s.gold = min(10, s.gold + 1)
                for i, m in enumerate(s.board, start=1):
                    m.position = i
            return 0

        if action.action_type == "REORDER":
            i, j = int(p["from_index"]), int(p["to_index"])
            if 0 <= i < len(s.board) and 0 <= j < len(s.board):
                s.board[i], s.board[j] = s.board[j], s.board[i]
                for idx_m, m in enumerate(s.board, start=1):
                    m.position = idx_m
            return 0

        if action.action_type == "UPGRADE":
            if s.tavern_tier < 6 and s.gold >= s.upgrade_cost:
                s.gold -= s.upgrade_cost
                s.tavern_tier += 1
                s.upgrade_cost = DEFAULT_UPGRADE_COSTS.get(s.tavern_tier, 0)
            return 0

        if action.action_type == "REFRESH":
            if s.gold >= s.refresh_cost:
                s.gold -= s.refresh_cost
                self._roll_shop()
            return 0

        if action.action_type == "FREEZE":
            s.shop_frozen = not s.shop_frozen
            for offer in s.shop:
                offer.frozen = s.shop_frozen
            return 0

        if action.action_type == "HERO_POWER":
            if (
                s.hero
                and not s.hero.hero_power_exhausted
                and s.gold >= s.hero.hero_power_cost
            ):
                s.gold -= s.hero.hero_power_cost
                s.hero.hero_power_exhausted = True
                if s.board:
                    if "Reborn" not in s.board[0].keywords:
                        s.board[0].keywords.append("Reborn")
            return 0

        if action.action_type == "END_TURN":
            return self._resolve_combat_and_advance()

        return 0

    def _resolve_combat_and_advance(self) -> int:
        s = self.state
        board_power = sum(m.atk + m.health for m in s.board) + s.tavern_tier * 2
        opp_power = self.rng.randint(2, 5 + s.turn * 3)
        delta = max(-15, min(15, board_power - opp_power))
        s.last_combat_hp_delta = delta
        if delta < 0 and s.hero is not None:
            dmg = -delta
            absorb = min(s.hero.armor, dmg)
            s.hero.armor -= absorb
            rem = dmg - absorb
            s.hero.damage += rem
            s.hero.health = max(0, s.hero.max_health - s.hero.damage)

        hero_dead = s.hero is not None and s.hero.health <= 0
        if hero_dead or s.turn >= self.max_turns:
            s.phase = "game_over"
            hp_score = s.hero.effective_hp if s.hero else 0
            strength = board_power + hp_score // 4
            if hero_dead:
                s.placement = 8
            elif strength >= 22:
                s.placement = 1
            elif strength >= 18:
                s.placement = 2
            elif strength >= 15:
                s.placement = 3
            elif strength >= 12:
                s.placement = 4
            elif strength >= 9:
                s.placement = 5
            elif strength >= 6:
                s.placement = 6
            else:
                s.placement = 7
            return delta

        s.turn += 1
        s.max_gold = min(10, 2 + s.turn)
        s.gold = s.max_gold
        s.upgrade_cost = max(0, s.upgrade_cost - 1)
        if s.hero is not None:
            s.hero.hero_power_exhausted = False
        if not s.shop_frozen:
            self._roll_shop()
        return delta


class BattlegroundsAgent(AgentBase):
    def __init__(
        self,
        *,
        executor: BaseExecutor | None = None,
        tailer: PowerLogTailer | None = None,
        telemetry: SupabaseTelemetryClient | None = None,
        playbook: PlaybookStore | None = None,
        dataset_recorder: BattlegroundsSFTDatasetRecorder | None = None,
        model_name: str = "default",
        policy_version: str = "v0",
        adapter_path: str | Path | None = None,
        training_step: int = 0,
        stream_youtube_id: str | None = None,
        stream_bilibili_room: str | None = None,
        stream_url_file: Path | str | None = None,
        stream_live_url: str | None = None,
        max_prompt_tokens: int = 1800,
        max_output_tokens: int = 150,
        max_steps_per_turn: int = 12,
        max_total_steps: int = 120,
        action_settle_s: float = 0.6,
        gamma: float = 0.95,
        process_reward_weight: float = 0.0,
        tokenizer: Any | None = None,
        start_monotonic: float | None = None,
        duplex_enabled: bool = False,
        multimodal_train: bool = False,
        attach_frames: bool | None = None,
        policy_mode: PolicyMode = "hybrid",
        action_history_window: int = 6,
        capture_hz: float = 2.5,
        frame_diff_threshold: float = 0.025,
        scene_cut_threshold: float = 0.12,
        max_idle_interval_s: float = 4.0,
        visual_ui_grounding: bool = True,
        duplex_controller: DuplexStreamController | None = None,
        temperature: float = 0.7,
        top_p: float = 0.85,
        repetition_penalty: float = 1.0,
        power_idle_check_s: float = 45.0,
        visual_gameover_confirm_delay_s: float | None = None,
        visual_gameover_confirmations: int = 2,
        relaunch_throttle_s: float = 90.0,
        stuck_force_restart_throttle_s: float = 180.0,
        relaunch_wait_s: float = 20.0,
        missing_window_relaunch_s: float = 30.0,
        frame_failure_relaunch_threshold: int = 5,
        combat_to_recruiting_grace_s: float | None = None,
        post_anim_settle_s: float | None = None,
        max_combat_anim_wait_s: float = 28.0,
        noop_repeat_suppress_threshold: int = 2,
        send_archon_headers: bool = True,
        vm_ssh_target: str | None = None,
        recycle_bnet_fn: Callable[[], Awaitable[bool]] | None = None,
        relaunch_escalate_after_s: float = 35.0,
        archon_status_fn: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        training_poll_interval_s: float = 15.0,
        jepa_client: ArchonClient | None = None,
        jepa_causal_filter: bool = True,
        jepa_online_train: bool = True,
        jepa_fast_exec: bool = True,
        jepa_gae_weight: float = 0.5,
        gae_lambda: float = 0.95,
        jepa_causal_floor: float = 0.35,
        jepa_entropy_threshold: float | None = None,
        hierarchical_plan_prompt: bool = False,
    ):
        self.executor = executor or DryRunExecutor()
        self.tailer = tailer
        self.telemetry = telemetry
        self.playbook = playbook
        self.dataset_recorder = dataset_recorder
        self.model_name = model_name
        self.policy_version = policy_version
        self.adapter_path = str(adapter_path) if adapter_path else ""
        self.training_step = training_step
        self.stream_youtube_id = stream_youtube_id
        self.stream_bilibili_room = validate_bilibili_room_id(stream_bilibili_room)
        self.stream_url_file: Path | None = (
            Path(stream_url_file) if stream_url_file is not None else None
        )
        self.stream_live_url = stream_live_url
        self.max_prompt_tokens = max_prompt_tokens
        self.max_output_tokens = max_output_tokens
        self.max_steps_per_turn = max_steps_per_turn
        self.max_total_steps = max_total_steps
        self.action_settle_s = action_settle_s
        self.gamma = gamma
        self.process_reward_weight = float(process_reward_weight)
        self.tokenizer = tokenizer
        self._start_monotonic = start_monotonic or time.monotonic()
        self.duplex_enabled = bool(duplex_enabled or duplex_controller is not None)
        self.multimodal_train = bool(multimodal_train)
        self.policy_mode: PolicyMode = normalize_policy_mode(policy_mode)
        self.action_history_window = max(0, int(action_history_window))
        self.attach_frames = (
            True
            if self.policy_mode in ("vision-only", "dual-vision")
            else (
                bool(self.duplex_enabled and self.multimodal_train)
                if attach_frames is None
                else bool(attach_frames)
            )
        )
        self._visual_frontend = (
            VisualFrontend(width=VISUAL_FRONTEND_WIDTH, height=VISUAL_FRONTEND_HEIGHT)
            if self.policy_mode == "dual-vision"
            else None
        )
        self._last_frontend_out: VisualFrontendOutput | None = None
        self._last_visual_action: VisualAction | None = None
        self._last_jepa_meta: dict[str, Any] = {}
        self.jepa_client = jepa_client
        self.jepa_causal_filter = bool(jepa_causal_filter)
        self.jepa_online_train = bool(jepa_online_train)
        self.jepa_fast_exec = bool(jepa_fast_exec)
        self.jepa_gae_weight = max(0.0, min(1.0, float(jepa_gae_weight)))
        self.gae_lambda = max(0.0, min(1.0, float(gae_lambda)))
        self.jepa_causal_floor = max(0.0, min(1.0, float(jepa_causal_floor)))
        self.jepa_entropy_threshold = (
            None if jepa_entropy_threshold is None else float(jepa_entropy_threshold)
        )
        self.hierarchical_plan_prompt = bool(hierarchical_plan_prompt)
        self._dual_state = DualSystemState()
        self._dual_telemetry = DualSystemTelemetry()
        self.last_dual_telemetry: dict[str, float] = {}
        self._jepa_prev_step: dict[str, Any] | None = None
        self._jepa_turn_vision: tuple[str, int, list[float]] | None = None
        self._jepa_online_buffer: list[dict[str, Any]] = []
        self._jepa_online_pos: list[dict[str, Any]] = []
        self._jepa_online_neg: list[dict[str, Any]] = []
        self._jepa_transitions_since_train: int = 0
        self.jepa_score_calls: int = 0
        self.jepa_causal_reranks: int = 0
        self.jepa_train_steps: int = 0
        self._vision_action_history: list[str] = []
        self._vision_diff_gate = FrameDiffGate(
            threshold=float(frame_diff_threshold),
            scene_cut_threshold=float(scene_cut_threshold),
            max_idle_interval_s=float(max_idle_interval_s),
        )
        self.capture_hz = float(capture_hz)
        self.frame_diff_threshold = float(frame_diff_threshold)
        self.scene_cut_threshold = float(scene_cut_threshold)
        self.max_idle_interval_s = float(max_idle_interval_s)
        self.visual_ui_grounding = bool(visual_ui_grounding)
        self.duplex_controller = duplex_controller
        self._active_controller: DuplexStreamController | None = duplex_controller
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.repetition_penalty = float(repetition_penalty)
        self.power_idle_check_s = max(0.0, float(power_idle_check_s))
        self.visual_gameover_confirm_delay_s = (
            None
            if visual_gameover_confirm_delay_s is None
            else max(0.0, float(visual_gameover_confirm_delay_s))
        )
        self.visual_gameover_confirmations = max(1, int(visual_gameover_confirmations))
        self.relaunch_throttle_s = max(0.0, float(relaunch_throttle_s))
        self.stuck_force_restart_throttle_s = max(
            0.0, float(stuck_force_restart_throttle_s)
        )
        self.relaunch_wait_s = max(0.0, float(relaunch_wait_s))
        self.missing_window_relaunch_s = max(0.0, float(missing_window_relaunch_s))
        self.frame_failure_relaunch_threshold = max(
            1, int(frame_failure_relaunch_threshold)
        )
        self.combat_to_recruiting_grace_s = (
            None
            if combat_to_recruiting_grace_s is None
            else max(0.0, float(combat_to_recruiting_grace_s))
        )
        self.post_anim_settle_s = (
            None if post_anim_settle_s is None else max(0.0, float(post_anim_settle_s))
        )
        self.max_combat_anim_wait_s = max(0.0, float(max_combat_anim_wait_s))
        self.noop_repeat_suppress_threshold = max(
            1, int(noop_repeat_suppress_threshold)
        )
        self.send_archon_headers = bool(send_archon_headers)
        self.vm_ssh_target = (vm_ssh_target or "").strip() or None
        self.recycle_bnet_fn = recycle_bnet_fn
        self.relaunch_escalate_after_s = max(0.0, float(relaunch_escalate_after_s))
        self.archon_status_fn = archon_status_fn
        self.training_poll_interval_s = max(0.05, float(training_poll_interval_s))
        self._last_relaunch_ts: float = 0.0
        self._consecutive_relaunch_failures: int = 0
        self._last_think: str = ""
        self.current_mmr: int | None = (
            self.telemetry.latest_mmr() if self.telemetry is not None else None
        )
        self._pending_mmr_match_id: str | None = None
        self._pending_mmr_before: int | None = None
        self._finalized_match_ids: set[str] = set()
        self.last_match_summary: MatchSummary | None = None
        self.policy_response_ids: list[str] = []

    @staticmethod
    def _is_timeout_error(exc: BaseException | str | None) -> bool:
        if exc is None:
            return False
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
            return True
        if isinstance(exc, BaseException):
            name = type(exc).__name__.lower()
            msg = str(exc).lower()
            return "timeout" in name or "timed out" in msg
        text = str(exc).lower()
        return "timeout" in text or "timed out" in text

    async def _sleep_wait(
        self, seconds: float, stop_event: asyncio.Event | None = None
    ) -> None:
        if seconds <= 0.0:
            return
        if stop_event is not None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=seconds)
            except asyncio.TimeoutError:
                pass
        else:
            await asyncio.sleep(seconds)

    async def _health_has_hearthstone_window(self) -> bool | None:
        if not hasattr(self.executor, "health"):
            return None
        try:
            info = await self.executor.health()
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
        if isinstance(info, dict) and info.get("ok") and "hearthstone_window" in info:
            return info.get("hearthstone_window") is not None
        return None

    async def _recycle_battlenet_and_relaunch(
        self,
        *,
        reason: str,
        stop_event: asyncio.Event | None = None,
    ) -> bool:
        logger.warning(
            "Stage 2 self-healing escalation: recycling wedged Battle.net "
            "(reason=%s, target=%s)",
            reason,
            self.vm_ssh_target or "custom-hook",
        )
        if self.recycle_bnet_fn is not None:
            try:
                return bool(await self.recycle_bnet_fn())
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Stage 2 custom Battle.net recycle hook failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                return False

        if not self.vm_ssh_target:
            return False

        remote_cmd = (
            "pkill -9 -x Hearthstone 2>/dev/null || true; "
            'pkill -9 -f "Battle.net" 2>/dev/null || true; '
            "sleep 2; "
            "open -a /Applications/Battle.net.app; "
            "sleep 10; "
            "/Applications/Battle.net.app/Contents/MacOS/Battle.net "
            '--exec="launch WTCG" >/dev/null 2>&1 &'
        )
        try:
            proc = await asyncio.create_subprocess_exec(
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                self.vm_ssh_target,
                remote_cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=35.0)
            if proc.returncode != 0:
                logger.warning(
                    "Stage 2 SSH Battle.net recycle exited %d: %s",
                    proc.returncode,
                    (stderr or b"").decode("utf-8", errors="replace").strip()[:200],
                )
                return False
            return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Stage 2 SSH Battle.net recycle error: %s: %s",
                type(exc).__name__,
                exc,
            )
            return False

    async def _maybe_relaunch_hearthstone(
        self,
        *,
        force_restart: bool,
        reason: str,
        stop_event: asyncio.Event | None = None,
        throttle_s: float | None = None,
        escalate: bool = False,
    ) -> bool:
        now = time.monotonic()
        effective_throttle = (
            self.relaunch_throttle_s
            if throttle_s is None
            else max(0.0, float(throttle_s))
        )
        if (
            self._last_relaunch_ts > 0.0
            and (now - self._last_relaunch_ts) < effective_throttle
        ):
            logger.info(
                "Skipping Hearthstone relaunch (reason=%s, force_restart=%s); "
                "throttled (%.1fs < %.1fs)",
                reason,
                force_restart,
                now - self._last_relaunch_ts,
                effective_throttle,
            )
            return False

        logger.warning(
            "Triggering self-healing Hearthstone relaunch "
            "(reason=%s, force_restart=%s, stage1_failures=%d)",
            reason,
            force_restart,
            self._consecutive_relaunch_failures,
        )
        try:
            ok = await self.executor.launch_hearthstone(force_restart=force_restart)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Hearthstone relaunch failed (reason=%s): %s: %s",
                reason,
                type(exc).__name__,
                exc,
            )
            ok = False

        self._last_relaunch_ts = time.monotonic()
        if self.relaunch_wait_s > 0.0:
            logger.info(
                "Waiting %.1fs for Hearthstone to initialize after relaunch (ok=%s)",
                self.relaunch_wait_s,
                ok,
            )
            await self._sleep_wait(self.relaunch_wait_s, stop_event)

        if stop_event is not None and stop_event.is_set():
            return ok

        win_present = await self._health_has_hearthstone_window()
        if win_present is True:
            self._consecutive_relaunch_failures = 0
            return True

        stage1_failed = (not ok) or (win_present is False)
        if stage1_failed:
            self._consecutive_relaunch_failures += 1

        can_stage2 = self.recycle_bnet_fn is not None or self.vm_ssh_target is not None
        should_stage2 = (
            can_stage2
            and stage1_failed
            and (escalate or self._consecutive_relaunch_failures >= 2)
        )
        if should_stage2:
            ok2 = await self._recycle_battlenet_and_relaunch(
                reason=reason,
                stop_event=stop_event,
            )
            self._last_relaunch_ts = time.monotonic()
            if self.relaunch_wait_s > 0.0:
                await self._sleep_wait(self.relaunch_wait_s, stop_event)
            win_after = await self._health_has_hearthstone_window()
            if ok2 and win_after is not False:
                self._consecutive_relaunch_failures = 0
                return True
            return bool(ok2)

        return ok

    async def _maybe_handle_training_pause(
        self,
        *,
        is_timeout: bool,
        controller: DuplexStreamController | None,
        state: BattlegroundsState,
        match_id: str | None,
        stop_event: asyncio.Event | None,
    ) -> bool:
        if not is_timeout or self.archon_status_fn is None:
            return False
        try:
            status = await self.archon_status_fn()
        except asyncio.CancelledError:
            raise
        except Exception:
            return False
        if not isinstance(status, dict):
            return False

        init_steps = int(status.get("steps") or 0)
        init_version = int(status.get("version") or 0)
        submitted = status.get("submitted") or {}
        sub_groups = (
            int(submitted.get("groups") or 0) if isinstance(submitted, dict) else 0
        )
        queued = int(status.get("queued") or 0)

        pause_note = (
            f"[Training Pause] Archon /v1/rl/status healthy (v{init_version}, "
            f"steps={init_steps}, groups={sub_groups}, queued={queued}) while "
            "inference timed out; waiting for GPU RL update step to finish."
        )
        logger.info("%s", pause_note)
        self._last_think = pause_note[:240]
        if controller is not None:
            controller.reset_stuck_state()
            controller.last_think = self._last_think

        async def _publish_training(ver: int, step_num: int) -> None:
            if self.telemetry is None:
                return
            current_board = (
                self._attach_duplex_snapshot(
                    state.snapshot(),
                    controller=controller,
                    visual_mode="training",
                    last_think=self._last_think,
                )
                if controller is not None
                else state.snapshot()
            )
            await self.telemetry.upsert_agent_status(
                phase="training",
                is_live=True,
                stream_youtube_id=self.stream_youtube_id,
                mmr=self.current_mmr,
                policy_version=f"v{ver}",
                training_step=step_num,
                uptime_seconds=time.monotonic() - self._start_monotonic,
                executor_mode=self.executor.mode,
                current_match_id=match_id,
                current_board=current_board,
            )

        await _publish_training(init_version, init_steps)

        if sub_groups <= 0 and queued <= 0:
            await self._sleep_wait(self.training_poll_interval_s, stop_event)
            return True

        while stop_event is None or not stop_event.is_set():
            await self._sleep_wait(self.training_poll_interval_s, stop_event)
            if stop_event is not None and stop_event.is_set():
                break
            try:
                cur = await self.archon_status_fn()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Archon /v1/rl/status poll failed during TRAINING_PAUSE: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                break
            if not isinstance(cur, dict):
                break
            cur_steps = int(cur.get("steps") or 0)
            cur_version = int(cur.get("version") or 0)
            if cur_steps > init_steps or cur_version > init_version:
                self.policy_version = f"v{cur_version}"
                self.training_step = cur_steps
                done_note = (
                    f"[Training Pause] Archon RL step complete: "
                    f"v{init_version}->v{cur_version}, "
                    f"steps {init_steps}->{cur_steps}; resuming live gameplay."
                )
                logger.info("%s", done_note)
                self._last_think = done_note[:240]
                if controller is not None:
                    controller.last_think = self._last_think
                break
            await _publish_training(cur_version, cur_steps)
        return True

    def _get_or_create_controller(self) -> DuplexStreamController | None:
        if not self.duplex_enabled:
            return None
        if self._active_controller is None:
            self._active_controller = DuplexStreamController(
                self.executor,
                tailer=self.tailer,
                capture_hz=self.capture_hz,
                diff_gate=FrameDiffGate(
                    threshold=self.frame_diff_threshold,
                    scene_cut_threshold=self.scene_cut_threshold,
                    max_idle_interval_s=self.max_idle_interval_s,
                ),
                frame_buffer=RollingFrameBuffer(max_frames=2),
            )
        return self._active_controller

    @property
    def _stream_telemetry(self) -> dict[str, Any] | None:
        return self._current_stream_telemetry()

    def _current_stream_telemetry(self) -> dict[str, Any] | None:
        live_url = read_live_stream_url(self.stream_url_file, self.stream_live_url)
        return build_stream_telemetry(
            bilibili_room_id=self.stream_bilibili_room,
            youtube_video_id=self.stream_youtube_id,
            live_mjpeg_url=live_url,
        )

    def _attach_duplex_snapshot(
        self,
        snapshot: dict[str, Any],
        *,
        controller: DuplexStreamController | None,
        visual_mode: str = "hybrid",
        overlay: dict[str, Any] | None = None,
        last_think: str | None = None,
    ) -> dict[str, Any]:
        stream_telemetry = self._current_stream_telemetry()
        if controller is None:
            if stream_telemetry is None:
                return snapshot
            enriched = dict(snapshot)
            enriched["duplex"] = build_duplex_telemetry(
                enabled=False,
                capture_hz=0.0,
                multimodal_train=self.multimodal_train,
                visual_mode="text",
                last_think=last_think if last_think is not None else self._last_think,
                stream=stream_telemetry,
            )
            return enriched
        enriched = dict(snapshot)
        mode: Any = (
            visual_mode if visual_mode in ("hybrid", "visual", "text") else "hybrid"
        )
        effective_think = (
            last_think
            if last_think is not None
            else (controller.last_think or self._last_think)
        )
        enriched["duplex"] = controller.telemetry_dict(
            multimodal_train=self.multimodal_train,
            visual_mode=mode,
            overlay=overlay,
            last_think=effective_think,
            stream=stream_telemetry,
        )
        return enriched

    async def run(self, data: Any, **extra_kwargs) -> dict[str, float]:
        base_url = extra_kwargs["base_url"]
        api_key = extra_kwargs["api_key"]
        http_client = extra_kwargs.get("http_client")

        client_kwargs: dict[str, Any] = {
            "base_url": base_url,
            "api_key": api_key,
            "max_retries": 0,
        }
        if http_client is not None:
            client_kwargs["http_client"] = http_client

        client = AsyncOpenAI(**client_kwargs)
        self.policy_response_ids = []
        self.last_match_summary = None
        self._vision_action_history = []
        self._vision_diff_gate.reset()
        config = data if isinstance(data, dict) else {}
        mode = config.get("mode", self.executor.mode)

        try:
            if (
                mode == "dry-run"
                or "power_log_lines" in config
                or "power_log_path" in config
            ):
                return await self._run_dry_run(client, config)
            return await self._run_live(client, config)
        finally:
            if http_client is None:
                await client.close()

    async def _decide_and_act(
        self,
        client: AsyncOpenAI,
        state: BattlegroundsState,
        match_id: str,
        step_idx: int,
        active_rule_texts: list[str],
        *,
        legal_actions_override: list[LegalAction] | None = None,
    ) -> tuple[StepOutcome, LegalAction, dict[str, Any]]:
        legal_actions = (
            legal_actions_override
            if legal_actions_override is not None
            else generate_legal_actions(state)
        )
        if not legal_actions:
            raise RuntimeError(f"No legal actions in phase={state.phase!r}")

        controller = self._active_controller if self.duplex_enabled else None
        if self.policy_mode in ("vision-only", "dual-vision"):
            return await self._decide_and_act_vision_only(
                client=client,
                state=state,
                match_id=match_id,
                step_idx=step_idx,
                legal_actions=legal_actions,
                controller=controller,
            )

        base_messages: list[dict[str, Any]] = build_prompt(
            state,
            legal_actions,
            active_rule_texts,
            max_prompt_tokens=self.max_prompt_tokens,
            tokenizer=self.tokenizer,
        )
        system_prompt = str(base_messages[0]["content"]) if base_messages else ""
        state_prompt = (
            str(base_messages[1]["content"]) if len(base_messages) > 1 else ""
        )
        messages: list[dict[str, Any]] = base_messages
        visual_mode = (
            "hybrid" if (controller is not None or self.attach_frames) else "text"
        )
        frame = None
        if self.attach_frames:
            try:
                if controller is not None:
                    buffered = await controller.ensure_latest_frame()
                    if buffered is not None:
                        frame = buffered.frame
                else:
                    frame = await self.executor.capture_frame(width=640, height=360)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "In-match frame capture failed (continuing text-only): %s: %s",
                    type(exc).__name__,
                    exc,
                )
                frame = None
            if frame is not None:
                messages = build_hybrid_multimodal_prompt(messages, frame.data_url)

        t0 = time.monotonic()
        create_kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        extra_body = sampling_extra_body(self.repetition_penalty)
        if extra_body is not None:
            create_kwargs["extra_body"] = extra_body
        response = await client.chat.completions.create(**create_kwargs)
        self.policy_response_ids.append(response.id)
        latency_ms = (time.monotonic() - t0) * 1000.0

        choice = response.choices[0]
        content = choice.message.content or ""
        finish_reason = getattr(choice, "finish_reason", None)
        truncated = finish_reason in ("length", "max_tokens")
        parsed = parse_decision(content, legal_actions)
        self._last_think = parsed.think_text
        if controller is not None:
            controller.last_think = parsed.think_text

        action_probs: dict[str, float] = {}
        if choice.logprobs and choice.logprobs.content:
            for tok in choice.logprobs.content[-4:]:
                if tok.token.strip().lstrip("-").isdigit():
                    action_probs[tok.token.strip()] = round(math.exp(tok.logprob), 6)

        if parsed.valid and parsed.action is not None:
            chosen = parsed.action
            invalid = False
        else:
            end_turn = next(
                (a for a in legal_actions if a.action_type == "END_TURN"),
                legal_actions[0],
            )
            chosen = end_turn
            invalid = True

        if controller is not None:
            async with controller.action_guard():
                exec_res = await self.executor.execute_action(chosen, state)
        else:
            exec_res = await self.executor.execute_action(chosen, state)

        overlay: dict[str, Any] | None = None
        if controller is not None:
            raw_overlay = exec_res.detail.get("normalized_overlay")
            if isinstance(raw_overlay, dict):
                overlay = dict(raw_overlay)
                overlay["label"] = chosen.label
                overlay["interrupted"] = bool(
                    exec_res.interrupted or overlay.get("interrupted", False)
                )
            else:
                cmds = action_to_commands(chosen, state, self.executor.geometry)
                if cmds:
                    overlay = normalize_overlay(
                        cmds[-1],
                        self.executor.geometry,
                        label=chosen.label,
                        interrupted=bool(exec_res.interrupted),
                    )
            controller.last_overlay = overlay

        board_snapshot = self._attach_duplex_snapshot(
            state.snapshot(),
            controller=controller,
            visual_mode=visual_mode,
            overlay=overlay,
            last_think=parsed.think_text,
        )

        unspent_gold = state.gold if chosen.action_type == "END_TURN" else 0
        if self.dataset_recorder is not None:
            self.dataset_recorder.record_turn(
                match_id=match_id,
                turn=state.turn,
                step_in_match=step_idx,
                system_prompt=system_prompt,
                user_prompt=state_prompt,
                raw_response=content,
                think_text=parsed.think_text,
                action=chosen.to_dict(),
                valid_action=not invalid,
                phase=state.phase,
                hero=state.hero,
                board_state=state.snapshot(),
                policy_version=self.policy_version,
                adapter_path=self.adapter_path or None,
                image_bytes=frame.jpeg_bytes if frame is not None else None,
                response_id=response.id,
            )

        board_metrics = extract_board_metrics(state)
        outcome = StepOutcome(
            response_id=response.id,
            turn=state.turn,
            step_idx=step_idx,
            action_type=chosen.action_type,
            unspent_gold_at_end_turn=unspent_gold,
            combat_hp_delta=0,
            invalid_action=invalid,
            truncated=truncated,
            effective_hp=board_metrics["effective_hp"],
            tavern_tier=board_metrics["tavern_tier"],
            upgrade_cost=board_metrics["upgrade_cost"],
            gold=board_metrics["gold"],
            board_count=board_metrics["board_count"],
            board_stats=board_metrics["board_stats"],
            playable_hand_minions=board_metrics["playable_hand_minions"],
            has_affordable_shop_buy=board_metrics["has_affordable_shop_buy"],
            min_shop_cost=board_metrics["min_shop_cost"],
            can_upgrade_tavern=board_metrics["can_upgrade_tavern"],
        )
        turn_record = {
            "match_id": match_id,
            "turn": state.turn,
            "step_idx": step_idx,
            "phase": state.phase,
            "board_snapshot": board_snapshot,
            "legal_actions": [a.to_dict() for a in legal_actions],
            "think_text": parsed.think_text,
            "chosen_action_id": chosen.action_id,
            "chosen_action_label": chosen.label,
            "action_probs": action_probs,
            "combat_hp_delta": 0,
            "latency_ms": latency_ms,
            "policy_version": self.policy_version,
        }
        return outcome, chosen, turn_record

    @staticmethod
    def _visual_action_to_jepa_candidate(
        action: VisualAction, som: SomDetectionResult
    ) -> dict[str, Any]:
        unit_geom = BoardGeometry(width=1.0, height=1.0)
        cmds = resolve_som_action(action, som, unit_geom)
        x1, y1, x2, y2 = 0.5, 0.5, 0.5, 0.5
        is_drag = False
        if cmds:
            cmd = cmds[0]
            x1 = max(0.0, min(1.0, float(cmd.x1)))
            y1 = max(0.0, min(1.0, float(cmd.y1)))
            if cmd.kind == "drag" and cmd.x2 is not None and cmd.y2 is not None:
                x2 = max(0.0, min(1.0, float(cmd.x2)))
                y2 = max(0.0, min(1.0, float(cmd.y2)))
                is_drag = True
            else:
                x2, y2 = x1, y1
        slot_idx = (
            int(action.args[0])
            if action.args and isinstance(action.args[0], int)
            else -1
        )
        target_idx = (
            int(action.args[1])
            if len(action.args) >= 2 and isinstance(action.args[1], int)
            else -1
        )
        return {
            "op": action.op.upper(),
            "slot_index": slot_idx,
            "target_slot_index": target_idx,
            "x1": round(x1, 4),
            "y1": round(y1, 4),
            "x2": round(x2, 4),
            "y2": round(y2, 4),
            "is_drag": is_drag,
            "label": action.canonical_str(),
        }

    @staticmethod
    def _is_visual_action_feasible(
        action: VisualAction,
        som: SomDetectionResult,
        hud: VisualHudState,
    ) -> tuple[bool, str]:
        op = action.op.upper()
        if op == "BUY":
            if not som.shop or (action.args and int(action.args[0]) >= len(som.shop)):
                return False, "empty_shop_slot"
            if hud.gold_cur is not None and hud.gold_cur < 3:
                return False, f"coins={hud.gold_cur}<3"
        elif op == "BUY_TIMEWARPED":
            if not som.shop or (action.args and int(action.args[0]) >= len(som.shop)):
                return False, "empty_shop_slot"
        elif op == "REFRESH":
            if hud.gold_cur is not None and hud.gold_cur < 1:
                return False, "coins=0<1"
        elif op == "UPGRADE":
            if (
                hud.gold_cur is not None
                and hud.upgrade_cost is not None
                and hud.gold_cur < hud.upgrade_cost
            ):
                return False, f"coins={hud.gold_cur}<upg={hud.upgrade_cost}"
            if hud.gold_cur == 0:
                return False, "coins=0"
        elif op == "PLAY":
            if not som.hand or (action.args and int(action.args[0]) >= len(som.hand)):
                return False, "empty_hand_slot"
        elif op == "SELL":
            if not som.board or (action.args and int(action.args[0]) >= len(som.board)):
                return False, "empty_board_slot"
        elif op in ("REORDER", "SWAP"):
            if len(som.board) < 2:
                return False, "board_lt_2"
        elif op == "DISCOVER":
            if not som.discover or (
                action.args and int(action.args[0]) >= len(som.discover)
            ):
                return False, "empty_discover_slot"
        elif op == "PICK_HERO":
            if not som.hero_choices or (
                action.args and int(action.args[0]) >= len(som.hero_choices)
            ):
                return False, "empty_hero_slot"
        return True, ""

    @staticmethod
    def _synthetic_noop_candidate(som: SomDetectionResult) -> dict[str, Any]:
        if len(som.shop) < 7:
            k = len(som.shop)
            return {
                "op": "BUY",
                "slot_index": k,
                "target_slot_index": 0,
                "x1": round(0.18 + 0.10 * k, 4),
                "y1": 0.36,
                "x2": 0.50,
                "y2": 0.94,
                "is_drag": True,
                "label": f"BUY({k})",
            }
        return {
            "op": "WAIT",
            "slot_index": 0,
            "target_slot_index": 0,
            "x1": 0.50,
            "y1": 0.50,
            "x2": 0.50,
            "y2": 0.50,
            "is_drag": False,
            "label": "WAIT",
        }

    async def _apply_jepa_dual_vision_step(
        self,
        *,
        match_id: str,
        vis_action: VisualAction,
        som: SomDetectionResult,
        hud: VisualHudState,
        hud_features: list[float],
        frame_jpeg: bytes,
        frame_changed: bool,
        goal_embed: list[float] | None = None,
        turn: int = 0,
    ) -> tuple[VisualAction, dict[str, Any]]:
        if self.jepa_client is None:
            return vis_action, {}
        meta: dict[str, Any] = {}
        try:
            b64 = base64.b64encode(frame_jpeg).decode("ascii")
            enc = await self.jepa_client.jepa_encode(
                image_base64=b64,
                hud_features=hud_features,
                return_vision_features=self.jepa_online_train or self.jepa_fast_exec,
            )
            latent = enc.get("latent")
            vision_feats = enc.get("vision_features")
            if isinstance(vision_feats, list) and vision_feats:
                self._jepa_turn_vision = (match_id, int(turn), vision_feats)
            meta["encode_ms"] = round(float(enc.get("latency_ms", 0.0)), 2)

            if isinstance(latent, list) and latent:
                try:
                    val_res = await self.jepa_client.jepa_value(latent=latent)
                    scalar_v = float(val_res.get("scalar_value", 0.0))
                    meta["jepa_value"] = round(scalar_v, 6)
                    meta["jepa_expected_placement"] = round(
                        float(val_res.get("expected_placement", 4.5)), 4
                    )
                    meta["jepa_combat_win_prob"] = round(
                        float(val_res.get("combat_win_prob", 0.5)), 4
                    )
                    meta["value_ms"] = round(float(val_res.get("latency_ms", 0.0)), 2)
                    self._dual_telemetry.record_value(scalar_v)
                except Exception:
                    pass

            if (
                self.jepa_online_train
                and isinstance(vision_feats, list)
                and self._jepa_prev_step is not None
                and self._jepa_prev_step.get("match_id") == match_id
            ):
                prev = self._jepa_prev_step
                prev_hud: VisualHudState = prev["hud"]
                hud_delta = (
                    hud.phase != prev_hud.phase
                    or hud.shop_count != prev_hud.shop_count
                    or hud.board_count != prev_hud.board_count
                    or hud.hand_count != prev_hud.hand_count
                    or (
                        hud.gold_cur is not None
                        and prev_hud.gold_cur is not None
                        and hud.gold_cur != prev_hud.gold_cur
                    )
                )
                if prev.get("actual_changed") is not None:
                    causal_changed = bool(prev["actual_changed"])
                else:
                    causal_changed = bool(frame_changed or hud_delta)
                board_gain = float(hud.board_count - prev_hud.board_count)
                tier_gain = (
                    float(hud.tavern_tier - prev_hud.tavern_tier)
                    if (
                        hud.tavern_tier is not None and prev_hud.tavern_tier is not None
                    )
                    else 0.0
                )
                strong_state = bool(
                    hud.board_count >= 3
                    or (hud.tavern_tier is not None and hud.tavern_tier >= 3)
                )
                item = {
                    "match_id": match_id,
                    "vision_t": prev["vision"],
                    "hud_t": prev["hud_features"],
                    "action": prev["action_dict"],
                    "vision_next": vision_feats,
                    "hud_next": hud_features,
                    "state_changed": causal_changed,
                    "combat_win": 1.0 if strong_state else 0.0,
                    "hp_delta": max(
                        -1.0, min(1.0, 0.15 * board_gain + 0.25 * tier_gain)
                    ),
                }
                if prev.get("goal_embed") is not None:
                    item["goal_embed"] = prev["goal_embed"]
                if causal_changed:
                    self._jepa_online_pos.append(item)
                    if len(self._jepa_online_pos) > 256:
                        self._jepa_online_pos = self._jepa_online_pos[-256:]
                    if len(self._jepa_online_neg) < 8 and prev.get("som") is not None:
                        cf = dict(item)
                        cf["action"] = self._synthetic_noop_candidate(prev["som"])
                        cf["vision_next"] = prev["vision"]
                        cf["hud_next"] = prev["hud_features"]
                        cf["state_changed"] = False
                        self._jepa_online_neg.append(cf)
                else:
                    self._jepa_online_neg.append(item)
                    if len(self._jepa_online_neg) > 256:
                        self._jepa_online_neg = self._jepa_online_neg[-256:]
                self._jepa_transitions_since_train += 1

                total_buf = len(self._jepa_online_pos) + len(self._jepa_online_neg)
                if (
                    total_buf >= 16
                    and len(self._jepa_online_pos) >= 4
                    and len(self._jepa_online_neg) >= 4
                    and self._jepa_transitions_since_train >= 8
                ):
                    n_neg = min(len(self._jepa_online_neg), 8)
                    n_pos = min(len(self._jepa_online_pos), 16 - n_neg)
                    if n_pos + n_neg < 16:
                        n_neg = min(len(self._jepa_online_neg), 16 - n_pos)
                    pos_slice = random.sample(self._jepa_online_pos, n_pos)
                    neg_slice = random.sample(self._jepa_online_neg, n_neg)
                    batch = pos_slice + neg_slice
                    random.shuffle(batch)
                    try:
                        t_res = await self.jepa_client.jepa_train_step(batch)
                        self.jepa_train_steps += 1
                        self._jepa_transitions_since_train = 0
                        step_num = int(t_res.get("step", self.jepa_train_steps))
                        total_loss = float(t_res.get("total_loss", 0.0))
                        causal_bce = float(t_res.get("causal_bce", 0.0))
                        std_min = float(t_res.get("latent_std_min", 0.0))
                        meta["train_step"] = step_num
                        meta["train_loss"] = round(total_loss, 4)
                        logger.info(
                            "[dual-vision] JEPA online train_step=%d loss=%.4f "
                            "causal_bce=%.4f std_min=%.3f (pos=%d neg=%d)",
                            step_num,
                            total_loss,
                            causal_bce,
                            std_min,
                            n_pos,
                            n_neg,
                        )
                    except Exception as train_exc:
                        logger.warning(
                            "JEPA online train_step failed: %s: %s",
                            type(train_exc).__name__,
                            train_exc,
                        )

            vlm_feasible, infeasible_reason = self._is_visual_action_feasible(
                vis_action, som, hud
            )
            cand_actions: list[VisualAction] = [vis_action]
            seen_labels = {vis_action.canonical_str()}
            extra_cands: list[VisualAction] = []
            if hud.phase == "HERO_SELECT":
                for s in som.hero_choices[:4]:
                    extra_cands.append(VisualAction(op="PICK_HERO", args=(s.index,)))
            elif hud.phase == "DISCOVER":
                for s in som.discover[:3]:
                    extra_cands.append(VisualAction(op="DISCOVER", args=(s.index,)))
            else:
                for s in som.hand[:6]:
                    extra_cands.append(VisualAction(op="PLAY", args=(s.index,)))
                for s in som.shop[:6]:
                    extra_cands.append(VisualAction(op="BUY", args=(s.index,)))
                extra_cands.extend(
                    [
                        VisualAction(op="UPGRADE"),
                        VisualAction(op="REFRESH"),
                        VisualAction(op="HERO_POWER"),
                        VisualAction(op="FREEZE"),
                        VisualAction(op="END_TURN"),
                    ]
                )
            feasible_indices: set[int] = {0} if vlm_feasible else set()
            for ca in extra_cands:
                if len(cand_actions) >= 16:
                    break
                ok_ca, _ = self._is_visual_action_feasible(ca, som, hud)
                if not ok_ca:
                    continue
                lbl = ca.canonical_str()
                if lbl not in seen_labels:
                    seen_labels.add(lbl)
                    feasible_indices.add(len(cand_actions))
                    cand_actions.append(ca)

            cand_dicts = [
                self._visual_action_to_jepa_candidate(a, som) for a in cand_actions
            ]
            score_res = await self.jepa_client.jepa_score(
                latent=latent,
                candidates=cand_dicts,
                goal_embed=goal_embed,
                causal_prob_floor=self.jepa_causal_floor,
                entropy_threshold=self.jepa_entropy_threshold,
            )
            self.jepa_score_calls += 1
            ranked = score_res.get("ranked") or []
            meta["score_ms"] = round(float(score_res.get("latency_ms", 0.0)), 2)
            meta["candidates"] = len(cand_dicts)
            meta["vlm_feasible"] = bool(vlm_feasible)
            meta["fast_policy_entropy"] = round(
                float(score_res.get("fast_policy_entropy", 0.0)), 4
            )
            meta["should_escalate_system2"] = bool(
                score_res.get("should_escalate_system2", False)
            )
            if not vlm_feasible:
                meta["infeasible_reason"] = infeasible_reason

            chosen_action = vis_action
            chosen_dict = cand_dicts[0]
            vlm_entry = next(
                (r for r in ranked if int(r.get("candidate_index", -1)) == 0), None
            )
            vlm_p = (
                float(
                    vlm_entry.get(
                        "causal_prob", vlm_entry.get("state_changed_prob", 0.5)
                    )
                )
                if vlm_entry is not None
                else 0.5
            )
            meta["vlm_causal_prob"] = round(vlm_p, 4)

            if self.jepa_causal_filter and ranked:
                feasible_ranked = [
                    r
                    for r in ranked
                    if int(r.get("candidate_index", -1)) in feasible_indices
                    and int(r.get("candidate_index", -1)) > 0
                    and cand_actions[int(r["candidate_index"])].op.upper() != "WAIT"
                ]
                if not vlm_feasible and feasible_ranked:
                    non_end = [
                        r
                        for r in feasible_ranked
                        if cand_actions[int(r["candidate_index"])].op.upper()
                        != "END_TURN"
                    ]
                    best = non_end[0] if non_end else feasible_ranked[0]
                    best_idx = int(best["candidate_index"])
                    best_p = float(
                        best.get("causal_prob", best.get("state_changed_prob", 0.0))
                    )
                    chosen_action = cand_actions[best_idx]
                    chosen_dict = cand_dicts[best_idx]
                    self.jepa_causal_reranks += 1
                    meta["reranked"] = True
                    meta["rerank_reason"] = infeasible_reason
                    meta["rerank_from"] = vis_action.canonical_str()
                    meta["rerank_to"] = chosen_action.canonical_str()
                    meta["rerank_causal_prob"] = round(best_p, 4)
                    logger.info(
                        "JEPA affordability guard reranked %s (%s) -> "
                        "%s (p=%.3f) in %.2fms",
                        vis_action.canonical_str(),
                        infeasible_reason,
                        chosen_action.canonical_str(),
                        best_p,
                        meta["score_ms"],
                    )
                elif (
                    vlm_entry is not None
                    and vis_action.op.upper() not in ("END_TURN", "WAIT")
                    and vlm_p < 0.25
                    and feasible_ranked
                ):
                    best = feasible_ranked[0]
                    best_idx = int(best["candidate_index"])
                    best_p = float(
                        best.get("causal_prob", best.get("state_changed_prob", 0.0))
                    )
                    if best_p >= 0.65:
                        chosen_action = cand_actions[best_idx]
                        chosen_dict = cand_dicts[best_idx]
                        self.jepa_causal_reranks += 1
                        meta["reranked"] = True
                        meta["rerank_reason"] = "low_causal_prob"
                        meta["rerank_from"] = vis_action.canonical_str()
                        meta["rerank_to"] = chosen_action.canonical_str()
                        meta["rerank_causal_prob"] = round(best_p, 4)
                        logger.info(
                            "JEPA causal filter reranked %s (p=%.3f) -> "
                            "%s (p=%.3f) in %.2fms",
                            vis_action.canonical_str(),
                            vlm_p,
                            chosen_action.canonical_str(),
                            best_p,
                            meta["score_ms"],
                        )

            if self.jepa_online_train and isinstance(vision_feats, list):
                self._jepa_prev_step = {
                    "match_id": match_id,
                    "vision": vision_feats,
                    "hud": hud,
                    "hud_features": hud_features,
                    "som": som,
                    "action_dict": chosen_dict,
                    "goal_embed": goal_embed,
                    "actual_changed": None,
                }
            return chosen_action, meta
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "JEPA dual-vision step skipped: %s: %s",
                type(exc).__name__,
                exc,
            )
            return vis_action, {"error": type(exc).__name__}

    @staticmethod
    def _downscale_jpeg_fast(
        frame_jpeg: bytes,
        size: tuple[int, int] = (224, 140),
    ) -> bytes:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(frame_jpeg)) as img:
                resized = img.convert("RGB").resize(size, Image.Resampling.BILINEAR)
                buf = io.BytesIO()
                resized.save(buf, format="JPEG", quality=80)
                return buf.getvalue()
        except Exception:
            return frame_jpeg

    async def _decide_and_act_system1_fast(
        self,
        *,
        match_id: str,
        turn: int,
        frontend_out: VisualFrontendOutput,
        frame_jpeg: bytes,
        controller: DuplexStreamController | None,
    ) -> tuple[VisualAction | None, System1Decision, dict[str, Any]]:
        t0 = time.monotonic()
        som = frontend_out.som
        hud = frontend_out.hud
        plan = self._dual_state.active_plan
        keep_slots = plan.keep_slots if plan is not None else ()
        sell_priority = plan.sell_priority if plan is not None else ()
        candidates = build_feasible_candidates(
            som,
            hud,
            plan_queue=self._dual_state.plan_queue,
            max_candidates=16,
        )
        if not candidates or self.jepa_client is None:
            empty_dec = System1Decision(
                action=VisualAction(op="END_TURN"),
                should_escalate=True,
                escalation_reason="no_candidates",
                total_score=0.0,
                causal_prob=0.0,
                fast_policy_prob=0.0,
                fast_policy_entropy=0.0,
                matched_queue=False,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )
            return None, empty_dec, {}

        goal_embed = (
            self._dual_state.goal_embed
            if self._dual_state.goal_embed
            else encode_turn_plan_goal(plan, hud, som)
        )
        cached_vis: list[float] | None = None
        if (
            self._jepa_turn_vision is not None
            and self._jepa_turn_vision[0] == match_id
            and self._jepa_turn_vision[1] == int(turn)
            and not self._dual_state.post_roll_pending
        ):
            cached_vis = self._jepa_turn_vision[2]
        if cached_vis is not None:
            enc = await self.jepa_client.jepa_encode(
                vision_features=cached_vis,
                hud_features=list(frontend_out.feature_vector),
                return_vision_features=False,
            )
            vision_feats = None
        else:
            fast_jpeg = self._downscale_jpeg_fast(frame_jpeg)
            b64 = base64.b64encode(fast_jpeg).decode("ascii")
            enc = await self.jepa_client.jepa_encode(
                image_base64=b64,
                hud_features=list(frontend_out.feature_vector),
                return_vision_features=self.jepa_online_train,
            )
            vision_feats = enc.get("vision_features")
            if isinstance(vision_feats, list) and vision_feats:
                self._jepa_turn_vision = (match_id, int(turn), vision_feats)
        latent = enc.get("latent")
        cand_dicts = [self._visual_action_to_jepa_candidate(a, som) for a in candidates]
        score_res = await self.jepa_client.jepa_score(
            latent=latent,
            candidates=cand_dicts,
            goal_embed=goal_embed,
            causal_prob_floor=self.jepa_causal_floor,
            entropy_threshold=self.jepa_entropy_threshold,
        )
        self.jepa_score_calls += 1
        decision = select_system1_action(
            score_res,
            candidates,
            plan_queue=self._dual_state.plan_queue,
            keep_slots=keep_slots,
            sell_priority=sell_priority,
            causal_floor=self.jepa_causal_floor,
            entropy_threshold=self.jepa_entropy_threshold,
        )
        total_ms = (time.monotonic() - t0) * 1000.0
        meta: dict[str, Any] = {
            "system": "system1",
            "encode_ms": round(float(enc.get("latency_ms", 0.0)), 2),
            "score_ms": round(float(score_res.get("latency_ms", 0.0)), 2),
            "sys1_total_ms": round(total_ms, 2),
            "causal_prob": decision.causal_prob,
            "fast_policy_prob": decision.fast_policy_prob,
            "fast_policy_entropy": decision.fast_policy_entropy,
            "matched_queue": decision.matched_queue,
            "should_escalate_system2": decision.should_escalate,
            "escalation_reason": decision.escalation_reason,
        }
        if decision.should_escalate:
            return None, decision, meta

        vis_action = decision.action
        cmds = resolve_som_action(vis_action, som, self.executor.geometry)
        if controller is not None:
            async with controller.action_guard():
                await self.executor.execute_commands(
                    cmds,
                    label=vis_action.canonical_str(),
                    pickup_drop=not vis_action.is_primitive,
                )
        else:
            await self.executor.execute_commands(
                cmds,
                label=vis_action.canonical_str(),
                pickup_drop=not vis_action.is_primitive,
            )

        if self._dual_state.plan_queue:
            if (
                self._dual_state.plan_queue[0].canonical_str()
                == vis_action.canonical_str()
            ):
                self._dual_state.plan_queue.pop(0)
            else:
                for q_i, q_act in enumerate(self._dual_state.plan_queue):
                    if q_act.canonical_str() == vis_action.canonical_str():
                        self._dual_state.plan_queue.pop(q_i)
                        break

        op_u = vis_action.op.upper()
        self._dual_state.last_action_op = op_u
        self._dual_state.last_phase = hud.phase
        self._dual_state.last_gold = hud.gold_cur
        self._dual_state.last_board_count = len(som.board)
        self._dual_state.last_hand_count = len(som.hand)
        self._dual_state.last_shop_count = len(som.shop)
        self._dual_state.last_shop_signature = som_shop_signature(som)
        if op_u == "REFRESH":
            self._dual_state.rolls_used_in_turn += 1
            self._dual_state.post_roll_pending = True
        else:
            self._dual_state.post_roll_pending = False

        if self.action_history_window > 0:
            self._vision_action_history.append(vis_action.canonical_str())
            if len(self._vision_action_history) > self.action_history_window:
                self._vision_action_history = self._vision_action_history[
                    -self.action_history_window :
                ]

        if self.jepa_online_train and isinstance(vision_feats, list):
            chosen_dict = self._visual_action_to_jepa_candidate(vis_action, som)
            self._jepa_prev_step = {
                "match_id": match_id,
                "vision": vision_feats,
                "hud": hud,
                "hud_features": list(frontend_out.feature_vector),
                "som": som,
                "action_dict": chosen_dict,
                "goal_embed": goal_embed,
                "actual_changed": None,
            }

        self._dual_telemetry.record_sys1(turn, total_ms)
        self._last_frontend_out = frontend_out
        self._last_visual_action = vis_action
        self._last_jepa_meta = dict(meta)
        return vis_action, decision, meta

    async def _decide_and_act_vision_only(
        self,
        *,
        client: AsyncOpenAI,
        state: BattlegroundsState,
        match_id: str,
        step_idx: int,
        legal_actions: list[LegalAction],
        controller: DuplexStreamController | None,
    ) -> tuple[StepOutcome, LegalAction, dict[str, Any]]:
        is_dual = self.policy_mode == "dual-vision"
        cap_w = VISUAL_FRONTEND_WIDTH if is_dual else 640
        cap_h = VISUAL_FRONTEND_HEIGHT if is_dual else 360
        frame = None
        if controller is not None and not is_dual:
            buffered = await controller.ensure_latest_frame()
            if buffered is not None:
                frame = buffered.frame
        if frame is None:
            cap_q = 85 if is_dual else 70
            frame = await self.executor.capture_frame(
                width=cap_w, height=cap_h, quality=cap_q
            )
        if frame is None:
            raise RuntimeError(
                f"{self.policy_mode} mode requires a captured screenshot frame"
            )

        diff_res = self._vision_diff_gate.evaluate(frame.jpeg_bytes)
        frame_changed = diff_res.reason != "static"
        frontend_out = (
            self._visual_frontend.process_frame(frame.jpeg_bytes)
            if is_dual and self._visual_frontend is not None
            else None
        )
        if frontend_out is not None:
            if self.hierarchical_plan_prompt:
                messages = build_dual_system_prompt(
                    frontend_out.data_url,
                    som=frontend_out.som,
                    hud=frontend_out.hud,
                    action_history=self._vision_action_history,
                    frame_changed=frame_changed,
                    history_window=self.action_history_window,
                )
                active_sys_prompt = HIERARCHICAL_PLAN_SYSTEM_PROMPT
            else:
                messages = build_dual_vision_prompt(
                    frontend_out.data_url,
                    som=frontend_out.som,
                    hud=frontend_out.hud,
                    action_history=self._vision_action_history,
                    frame_changed=frame_changed,
                    history_window=self.action_history_window,
                )
                active_sys_prompt = DUAL_VISION_SYSTEM_PROMPT
            user_text = str(messages[1]["content"][1]["text"])
            recorded_image_bytes = frontend_out.annotated_jpeg
        else:
            user_text = build_vision_only_user_text(
                self._vision_action_history,
                frame_changed=frame_changed,
                history_window=self.action_history_window,
            )
            messages = build_vision_only_prompt(
                frame.data_url,
                action_history=self._vision_action_history,
                frame_changed=frame_changed,
                history_window=self.action_history_window,
            )
            active_sys_prompt = VISION_ONLY_SYSTEM_PROMPT
            recorded_image_bytes = frame.jpeg_bytes

        t0 = time.monotonic()
        create_kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        extra_body = sampling_extra_body(self.repetition_penalty)
        if extra_body is not None:
            create_kwargs["extra_body"] = extra_body
        response = await client.chat.completions.create(**create_kwargs)
        self.policy_response_ids.append(response.id)
        latency_ms = (time.monotonic() - t0) * 1000.0

        choice = response.choices[0]
        content = choice.message.content or ""
        finish_reason = getattr(choice, "finish_reason", None)
        truncated = finish_reason in ("length", "max_tokens")
        parsed_plan = parse_turn_plan(content) if is_dual else None
        if (
            parsed_plan is not None
            and parsed_plan.valid
            and parsed_plan.first_action is not None
        ):
            parsed = parse_vision_action(
                f"<think>{parsed_plan.think_text}</think>\n"
                f"<action>{parsed_plan.first_action.canonical_str()}</action>"
            )
        else:
            parsed = parse_vision_action(content)
        self._last_think = parsed.think_text
        if controller is not None:
            controller.last_think = parsed.think_text

        end_turn_fallback = next(
            (a for a in legal_actions if a.action_type == "END_TURN"),
            legal_actions[0],
        )
        if parsed.valid and parsed.action is not None:
            vis_action = parsed.action
            invalid = False
            matched_legal = match_vision_action_to_legal(
                vis_action, legal_actions, phase=state.phase
            )
            if matched_legal is not None:
                chosen = matched_legal
            else:
                mapped_type = (
                    "DISCOVER"
                    if vis_action.op == "PICK_HERO"
                    else (
                        vis_action.op
                        if vis_action.op
                        in (
                            "BUY",
                            "BUY_TIMEWARPED",
                            "SELL",
                            "PLAY",
                            "REORDER",
                            "UPGRADE",
                            "REFRESH",
                            "FREEZE",
                            "HERO_POWER",
                            "DISCOVER",
                            "END_TURN",
                        )
                        else "END_TURN"
                    )
                )
                chosen = LegalAction(
                    action_id=-1,
                    action_type=mapped_type,  # type: ignore[arg-type]
                    label=vis_action.canonical_str(),
                    params={"visual_action": vis_action.canonical_str()},
                )
            hist_token = vis_action.canonical_str()
        else:
            vis_action = VisualAction(op="END_TURN", label="END_TURN", raw="END_TURN")
            chosen = end_turn_fallback
            invalid = True
            hist_token = "INVALID"

        step_goal_embed: list[float] | None = None
        if (
            frontend_out is not None
            and parsed_plan is not None
            and parsed_plan.valid
            and parsed_plan.plan is not None
        ):
            self._dual_state.active_plan = parsed_plan.plan
            self._dual_state.plan_turn = state.turn
            self._dual_state.plan_queue = list(parsed_plan.queue_actions[1:])
            step_goal_embed = encode_turn_plan_goal(
                parsed_plan.plan, frontend_out.hud, frontend_out.som
            )
            self._dual_state.goal_embed = step_goal_embed
            self._dual_state.sys2_calls_in_turn += 1
            self._dual_state.last_phase = frontend_out.hud.phase
            self._dual_state.last_gold = frontend_out.hud.gold_cur
            self._dual_state.last_board_count = len(frontend_out.som.board)
            self._dual_state.last_hand_count = len(frontend_out.som.hand)
            self._dual_state.last_shop_count = len(frontend_out.som.shop)
            self._dual_state.last_shop_signature = som_shop_signature(frontend_out.som)

        if frontend_out is not None and self.jepa_client is not None:
            vis_action, jepa_meta = await self._apply_jepa_dual_vision_step(
                match_id=match_id,
                vis_action=vis_action,
                som=frontend_out.som,
                hud=frontend_out.hud,
                hud_features=list(frontend_out.feature_vector),
                frame_jpeg=recorded_image_bytes,
                frame_changed=frame_changed,
                goal_embed=step_goal_embed,
                turn=state.turn,
            )
            if jepa_meta.get("reranked"):
                hist_token = vis_action.canonical_str()
        else:
            jepa_meta = {}

        if is_dual:
            op_u = vis_action.op.upper()
            self._dual_state.last_action_op = op_u
            if op_u == "REFRESH":
                self._dual_state.rolls_used_in_turn += 1
                self._dual_state.post_roll_pending = True
            else:
                self._dual_state.post_roll_pending = False
            if parsed_plan is not None and parsed_plan.plan is not None:
                jepa_meta["turn_plan"] = parsed_plan.plan.to_dict()
            self._dual_telemetry.record_sys2(state.turn, latency_ms)

        self._last_frontend_out = frontend_out
        self._last_visual_action = vis_action
        self._last_jepa_meta = dict(jepa_meta)

        if frontend_out is not None:
            cmds = resolve_som_action(
                vis_action, frontend_out.som, self.executor.geometry
            )
        else:
            cmds = ground_vision_action(vis_action, self.executor.geometry)
        if controller is not None:
            async with controller.action_guard():
                exec_res = await self.executor.execute_commands(
                    cmds,
                    label=vis_action.canonical_str(),
                    pickup_drop=not vis_action.is_primitive,
                )
        else:
            exec_res = await self.executor.execute_commands(
                cmds,
                label=vis_action.canonical_str(),
                pickup_drop=not vis_action.is_primitive,
            )

        if self.action_history_window > 0:
            self._vision_action_history.append(hist_token)
            if len(self._vision_action_history) > self.action_history_window:
                self._vision_action_history = self._vision_action_history[
                    -self.action_history_window :
                ]

        overlay: dict[str, Any] | None = None
        if controller is not None:
            raw_overlay = exec_res.detail.get("normalized_overlay")
            if isinstance(raw_overlay, dict):
                overlay = dict(raw_overlay)
                overlay["label"] = vis_action.canonical_str()
                overlay["interrupted"] = bool(
                    exec_res.interrupted or overlay.get("interrupted", False)
                )
            elif cmds:
                overlay = normalize_overlay(
                    cmds[-1],
                    self.executor.geometry,
                    label=vis_action.canonical_str(),
                    interrupted=bool(exec_res.interrupted),
                )
            controller.last_overlay = overlay

        board_snapshot = self._attach_duplex_snapshot(
            state.snapshot(),
            controller=controller,
            visual_mode="visual",
            overlay=overlay,
            last_think=parsed.think_text,
        )

        unspent_gold = state.gold if vis_action.op == "END_TURN" else 0
        if self.dataset_recorder is not None:
            extra_action: dict[str, Any] = {
                **chosen.to_dict(),
                "visual_action": vis_action.canonical_str(),
                "policy_mode": self.policy_mode,
            }
            if frontend_out is not None:
                extra_action["visual_hud"] = frontend_out.hud.to_dict()
                extra_action["som_slots"] = frontend_out.som.to_dict()
            if jepa_meta:
                extra_action["jepa"] = jepa_meta
            self.dataset_recorder.record_turn(
                match_id=match_id,
                turn=state.turn,
                step_in_match=step_idx,
                system_prompt=active_sys_prompt,
                user_prompt=user_text,
                raw_response=content,
                think_text=parsed.think_text,
                action=extra_action,
                valid_action=not invalid,
                phase=state.phase,
                hero=state.hero,
                board_state=state.snapshot(),
                policy_version=self.policy_version,
                adapter_path=self.adapter_path or None,
                image_bytes=recorded_image_bytes,
                response_id=response.id,
            )

        board_metrics = extract_board_metrics(state)
        outcome = StepOutcome(
            response_id=response.id,
            turn=state.turn,
            step_idx=step_idx,
            action_type=chosen.action_type,
            unspent_gold_at_end_turn=unspent_gold,
            combat_hp_delta=0,
            invalid_action=invalid,
            truncated=truncated,
            effective_hp=board_metrics["effective_hp"],
            tavern_tier=board_metrics["tavern_tier"],
            upgrade_cost=board_metrics["upgrade_cost"],
            gold=board_metrics["gold"],
            board_count=board_metrics["board_count"],
            board_stats=board_metrics["board_stats"],
            playable_hand_minions=board_metrics["playable_hand_minions"],
            has_affordable_shop_buy=board_metrics["has_affordable_shop_buy"],
            min_shop_cost=board_metrics["min_shop_cost"],
            can_upgrade_tavern=board_metrics["can_upgrade_tavern"],
        )
        turn_record = {
            "match_id": match_id,
            "turn": state.turn,
            "step_idx": step_idx,
            "phase": state.phase,
            "board_snapshot": board_snapshot,
            "legal_actions": [a.to_dict() for a in legal_actions],
            "think_text": parsed.think_text,
            "chosen_action_id": chosen.action_id,
            "chosen_action_label": vis_action.canonical_str(),
            "action_probs": {},
            "combat_hp_delta": 0,
            "latency_ms": latency_ms,
            "policy_version": self.policy_version,
        }
        return outcome, chosen, turn_record

    async def _record_observed_mmr(self, rating: int | None) -> None:
        if rating is None or isinstance(rating, bool):
            return
        value = int(rating)
        if value < 0:
            return
        prev_mmr = self.current_mmr
        self.current_mmr = value
        if prev_mmr != value:
            logger.info("Observed Battlegrounds rating: %d (prev=%s)", value, prev_mmr)
        if self._pending_mmr_match_id is not None:
            pending_mid = self._pending_mmr_match_id
            pending_before = self._pending_mmr_before
            self._pending_mmr_match_id = None
            self._pending_mmr_before = None
            if self.telemetry is not None:
                updated = await self.telemetry.update_match_mmr(
                    match_id=pending_mid,
                    mmr_before=pending_before,
                    mmr_after=value,
                )
                logger.info(
                    "Backfilled bg_matches MMR: match_id=%s before=%s after=%s "
                    "delta=%s",
                    pending_mid,
                    updated.get("mmr_before"),
                    updated.get("mmr_after"),
                    updated.get("mmr_delta"),
                )

    async def _upsert_match_start(
        self,
        *,
        match_id: str,
        started_at: str,
        state: BattlegroundsState,
        mmr_before: int | None = None,
    ) -> None:
        if self.telemetry is None:
            return
        if state.phase == "game_over" or match_id in self._finalized_match_ids:
            logger.debug(
                "Skipping _upsert_match_start for finished match: match_id=%s "
                "phase=%s already_finalized=%s",
                match_id,
                state.phase,
                match_id in self._finalized_match_ids,
            )
            return
        hero_name = (state.hero.name if state.hero else None) or "Unknown Hero"
        hero_card_id = state.hero.card_id if state.hero else None
        resolved_before = (
            mmr_before
            if mmr_before is not None
            else (
                state.mmr_before if state.mmr_before is not None else self.current_mmr
            )
        )
        await self.telemetry.upsert_match(
            match_id=match_id,
            started_at=started_at,
            hero_name=hero_name,
            hero_card_id=hero_card_id,
            mmr_before=resolved_before,
            policy_version=self.policy_version,
        )

    async def _run_dry_run(
        self, client: AsyncOpenAI, config: dict[str, Any]
    ) -> dict[str, float]:
        started_at = _utc_now()
        active_rules = self.playbook.get_active_rules() if self.playbook else []
        active_rule_texts = [r.rule_text for r in active_rules]
        active_rule_ids = [r.id for r in active_rules]
        controller = self._get_or_create_controller()
        started_controller = False
        if controller is not None and not controller.running:
            await controller.start()
            started_controller = True

        try:
            if "power_log_lines" in config or "power_log_path" in config:
                lines = config.get("power_log_lines")
                if lines is None:
                    lines = (
                        Path(config["power_log_path"])
                        .read_text(encoding="utf-8")
                        .splitlines()
                    )
                parser = PowerLogParser()
                steps: list[StepOutcome] = []
                turn_records: list[dict[str, Any]] = []
                turn_combat_deltas: dict[int, int] = {}
                match_id = str(
                    config.get("match_id") or f"bg-replay-{uuid.uuid4().hex[:10]}"
                )
                replay_match_registered = False
                decided_turns: set[int] = set()
                step_idx = 0

                for line in lines:
                    events = parser.feed_line(line)
                    snap = parser.state
                    for ev in events:
                        if ev.kind == "combat_ended":
                            turn_combat_deltas[ev.turn] = int(
                                ev.detail.get("combat_hp_delta", 0)
                            )
                    if (
                        snap.phase == "recruiting"
                        and snap.turn > 0
                        and snap.turn not in decided_turns
                        and (snap.shop or snap.hand or snap.board)
                    ):
                        if not replay_match_registered:
                            await self._upsert_match_start(
                                match_id=match_id,
                                started_at=started_at,
                                state=snap,
                            )
                            replay_match_registered = True
                        decided_turns.add(snap.turn)
                        outcome, _, record = await self._decide_and_act(
                            client, snap, match_id, step_idx, active_rule_texts
                        )
                        steps.append(outcome)
                        turn_records.append(record)
                        step_idx += 1

                final_state = parser.state
                return await self._finalize_match(
                    match_id=match_id,
                    started_at=started_at,
                    final_state=final_state,
                    steps=steps,
                    turn_records=turn_records,
                    turn_combat_deltas=turn_combat_deltas,
                    active_rule_ids=active_rule_ids,
                    skip_match_upsert_if_empty=not replay_match_registered,
                )

            seed = int(config.get("seed", 42))
            max_turns = int(config.get("max_turns", 3))
            sim = DryRunMatchSimulator(seed=seed, max_turns=max_turns)
            match_id = str(config.get("match_id") or sim.state.game_id)
            await self._upsert_match_start(
                match_id=match_id,
                started_at=started_at,
                state=sim.state,
            )

            steps = []
            turn_records = []
            turn_combat_deltas = {}
            step_idx = 0
            steps_in_turn = 0
            current_turn = sim.state.turn

            while sim.state.phase != "game_over" and step_idx < self.max_total_steps:
                if sim.state.turn != current_turn:
                    current_turn = sim.state.turn
                    steps_in_turn = 0

                before_key = _recruiting_state_key(sim.state)
                outcome, chosen, record = await self._decide_and_act(
                    client, sim.state, match_id, step_idx, active_rule_texts
                )
                steps.append(outcome)
                turn_records.append(record)
                step_idx += 1
                steps_in_turn += 1

                if (
                    steps_in_turn >= self.max_steps_per_turn
                    and chosen.action_type != "END_TURN"
                ):
                    end_action = LegalAction(
                        0, "END_TURN", "END_TURN (forced step cap)", {}
                    )
                    delta = sim.apply(end_action)
                    turn_combat_deltas[outcome.turn] = delta
                else:
                    delta = sim.apply(chosen)
                    if chosen.action_type == "END_TURN":
                        turn_combat_deltas[outcome.turn] = delta
                if chosen.action_type != "END_TURN":
                    outcome.state_changed = (
                        _recruiting_state_key(sim.state) != before_key
                    )

                if self.telemetry is not None:
                    status_phase = (
                        "matching"
                        if sim.state.phase == "game_over"
                        else sim.state.phase
                    )
                    current_board = self._attach_duplex_snapshot(
                        sim.state.snapshot(),
                        controller=controller,
                        visual_mode="hybrid",
                        last_think=record["think_text"],
                    )
                    await self.telemetry.upsert_agent_status(
                        phase=status_phase,
                        is_live=True,
                        stream_youtube_id=self.stream_youtube_id,
                        mmr=self.current_mmr,
                        policy_version=self.policy_version,
                        training_step=self.training_step,
                        uptime_seconds=time.monotonic() - self._start_monotonic,
                        executor_mode=self.executor.mode,
                        current_match_id=match_id,
                        current_board=current_board,
                    )

            return await self._finalize_match(
                match_id=match_id,
                started_at=started_at,
                final_state=sim.state,
                steps=steps,
                turn_records=turn_records,
                turn_combat_deltas=turn_combat_deltas,
                active_rule_ids=active_rule_ids,
            )
        finally:
            if started_controller and controller is not None:
                await controller.stop()

    async def _run_live(
        self, client: AsyncOpenAI, config: dict[str, Any]
    ) -> dict[str, float]:
        if self.policy_mode == "dual-vision" and self.tailer is None:
            return await self._run_live_dual_vision(client, config)
        if self.tailer is None:
            raise RuntimeError("Live mode requires a PowerLogTailer")

        started_at = _utc_now()
        active_rules = self.playbook.get_active_rules() if self.playbook else []
        active_rule_texts = [r.rule_text for r in active_rules]
        active_rule_ids = [r.id for r in active_rules]

        stop_event: asyncio.Event | None = config.get("stop_event")
        steps: list[StepOutcome] = []
        turn_records: list[dict[str, Any]] = []
        turn_combat_deltas: dict[int, int] = {}
        step_idx = 0
        steps_in_turn = 0
        last_turn = -1

        if self.current_mmr is None and self.telemetry is not None:
            self.current_mmr = await self.telemetry.fetch_latest_mmr()

        if config.get("drain_stale_log") or (
            self.tailer.from_end and self.tailer._active_file is not None
        ):
            if self.tailer.drain_stale_if_ended():
                logger.info(
                    "Drained stale ended match from Power.log before starting "
                    "fresh live episode (phase=%s)",
                    self.tailer.state.phase,
                )

        initial_game_id = self.tailer.state.game_id
        explicit_match_id = bool(config.get("match_id"))
        match_id = str(config.get("match_id") or initial_game_id)
        match_active = bool(
            explicit_match_id
            or self.tailer.state.phase in ("hero_select", "recruiting", "combat")
        )
        registered_match_ids: set[str] = set()
        match_hero_keys: dict[str, str] = {}
        match_mmr_before: int | None = self.current_mmr if match_active else None
        match_mmr_after: int | None = None

        async def _sync_match_row(
            mid: str, st: BattlegroundsState, *, force: bool = False
        ) -> None:
            nonlocal match_mmr_before
            if st.phase == "game_over" or mid in self._finalized_match_ids:
                return
            if match_mmr_before is None and self.current_mmr is not None:
                match_mmr_before = self.current_mmr
            hero = st.hero
            if mid not in registered_match_ids:
                if not force and not _is_match_ready_to_register(st):
                    return
                await self._upsert_match_start(
                    match_id=mid,
                    started_at=started_at,
                    state=st,
                    mmr_before=match_mmr_before,
                )
                registered_match_ids.add(mid)
                if hero is not None and not _is_placeholder_hero(
                    hero.card_id, hero.name
                ):
                    match_hero_keys[mid] = f"{hero.card_id}:{hero.name}"
                logger.info(
                    "Match registered: match_id=%s hero=%s (%s) phase=%s turn=%d",
                    mid,
                    hero.name if hero else "Unknown Hero",
                    hero.card_id if hero else "",
                    st.phase,
                    st.turn,
                )
                return
            if hero is not None and not _is_placeholder_hero(hero.card_id, hero.name):
                hkey = f"{hero.card_id}:{hero.name}"
                if match_hero_keys.get(mid) != hkey:
                    await self._upsert_match_start(
                        match_id=mid,
                        started_at=started_at,
                        state=st,
                        mmr_before=match_mmr_before,
                    )
                    match_hero_keys[mid] = hkey
                    logger.info(
                        "Updated bg_matches hero: match_id=%s hero=%s (%s)",
                        mid,
                        hero.name,
                        hero.card_id,
                    )

        if _is_match_ready_to_register(self.tailer.state):
            await _sync_match_row(match_id, self.tailer.state)

        controller = self._get_or_create_controller()
        started_controller = False
        if controller is not None and not controller.running:
            await controller.start()
            started_controller = True
        last_ui_frame_seq = 0
        consecutive_errors = 0
        consecutive_frame_failures = 0
        missing_window_since: float | None = None
        last_health_check_ts = 0.0
        post_crash_relaunch_ts: float | None = None
        last_recruit_state_key: tuple[Any, ...] | None = None
        stalled_recruit_steps = 0
        last_power_event_ts = time.monotonic()
        last_idle_visual_check_ts = 0.0
        visual_gameover_confirm_count = 0
        last_discover_sig: tuple[int, ...] | None = None
        discover_stuck_attempts = 0
        suppressed_discover_sigs: set[tuple[int, ...]] = set()
        combat_ended_ts: float | None = None
        anim_wait_started_ts: float | None = None
        was_ui_transitioning = False
        last_executed_state_key: tuple[Any, ...] | None = None
        last_executed_action_sig: tuple[Any, ...] | None = None
        noop_counts_by_sig: dict[tuple[Any, ...], int] = {}
        suppressed_action_sigs: set[tuple[Any, ...]] = set()

        def _combat_grace_s() -> float:
            if self.combat_to_recruiting_grace_s is not None:
                return self.combat_to_recruiting_grace_s
            return 0.0 if self.action_settle_s < 0.25 else 2.5

        def _post_anim_settle_s() -> float:
            if self.post_anim_settle_s is not None:
                return self.post_anim_settle_s
            return 0.0 if self.action_settle_s < 0.25 else 1.2

        def _error_backoff_s(err_count: int) -> float:
            if self.action_settle_s < 0.25:
                return min(0.2, max(self.action_settle_s * 2.0, 0.03) * err_count)
            base = max(self.action_settle_s, 1.0)
            return min(5.0, base * (2 ** min(err_count - 1, 3)))

        def _gameover_confirm_delay_s() -> float:
            if self.visual_gameover_confirm_delay_s is not None:
                return self.visual_gameover_confirm_delay_s
            return 0.02 if self.action_settle_s < 0.25 else 4.0

        try:
            while step_idx < self.max_total_steps:
                if stop_event is not None and stop_event.is_set():
                    break
                prev_offset = self.tailer._offset
                events = self.tailer.poll_once()
                if events or self.tailer._offset != prev_offset:
                    last_power_event_ts = time.monotonic()
                    visual_gameover_confirm_count = 0
                elif self.tailer.last_data_ts > last_power_event_ts:
                    last_power_event_ts = self.tailer.last_data_ts
                    visual_gameover_confirm_count = 0
                if (
                    post_crash_relaunch_ts is not None
                    and last_power_event_ts > post_crash_relaunch_ts
                ):
                    post_crash_relaunch_ts = None
                state = self.tailer.state

                if self.missing_window_relaunch_s > 0.0 and hasattr(
                    self.executor, "health"
                ):
                    now_h = time.monotonic()
                    health_poll_interval = min(
                        5.0, max(self.missing_window_relaunch_s / 3.0, 0.02)
                    )
                    if (now_h - last_health_check_ts) >= health_poll_interval:
                        last_health_check_ts = now_h
                        try:
                            health_info = await self.executor.health()
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            logger.warning(
                                "Executor /health check failed (phase=%s): %s: %s",
                                state.phase,
                                type(exc).__name__,
                                exc,
                            )
                            health_info = None
                        if isinstance(health_info, dict) and health_info.get("ok"):
                            if "hearthstone_window" in health_info:
                                if health_info.get("hearthstone_window") is None:
                                    if missing_window_since is None:
                                        missing_window_since = now_h
                                    missing_dur = now_h - missing_window_since
                                    frame_streak = (
                                        controller.consecutive_frame_failures
                                        if controller is not None
                                        else 0
                                    )
                                    should_relaunch = (
                                        missing_dur >= self.missing_window_relaunch_s
                                        or (
                                            frame_streak
                                            >= self.frame_failure_relaunch_threshold
                                            and missing_dur
                                            >= min(self.missing_window_relaunch_s, 15.0)
                                        )
                                    )
                                    if should_relaunch:
                                        escalate_stage2 = (
                                            self._consecutive_relaunch_failures >= 1
                                            and (
                                                self.relaunch_escalate_after_s <= 0.0
                                                or missing_dur
                                                >= self.relaunch_escalate_after_s
                                            )
                                        )
                                        missing_window_since = None
                                        if controller is not None:
                                            controller.reset_stuck_state()
                                            controller.consecutive_frame_failures = 0
                                        was_in_match = match_active and state.phase in (
                                            "hero_select",
                                            "recruiting",
                                            "combat",
                                        )
                                        await self._maybe_relaunch_hearthstone(
                                            force_restart=False,
                                            reason=(
                                                "hearthstone_window missing for "
                                                f"{missing_dur:.1f}s "
                                                f"(phase={state.phase})"
                                            ),
                                            stop_event=stop_event,
                                            escalate=escalate_stage2,
                                        )
                                        if was_in_match:
                                            post_crash_relaunch_ts = time.monotonic()
                                        continue
                                else:
                                    missing_window_since = None
                                    self._consecutive_relaunch_failures = 0

                if (
                    post_crash_relaunch_ts is not None
                    and match_active
                    and state.phase in ("hero_select", "recruiting", "combat")
                    and controller is not None
                ):
                    post_frame = await controller.ensure_latest_frame(force=True)
                    if post_frame is not None:
                        geom = self.executor.geometry
                        det_screen: str | None = None
                        if detect_main_menu_button(post_frame.frame.jpeg_bytes, geom):
                            det_screen = "MAIN_MENU"
                        elif detect_bg_lobby_play_button(
                            post_frame.frame.jpeg_bytes, geom
                        ):
                            det_screen = "BG_LOBBY"
                        elif self.visual_ui_grounding:
                            probe = await controller.step_visual_ui_grounding(
                                client,
                                self.model_name,
                                max_tokens=min(self.max_output_tokens, 120),
                                phase="game_over",
                                context_hint=(
                                    "Hearthstone just relaunched after a mid-match "
                                    "crash. Output MAIN_MENU, BG_LOBBY, or GAME_OVER "
                                    "if no longer in match; output IN_MATCH if "
                                    "reconnected to the board."
                                ),
                                force=False,
                                execute=False,
                                skip_rl_record=self.send_archon_headers,
                                use_base_model=self.send_archon_headers,
                            )
                            if probe.get("ok"):
                                sc = probe.get("screen")
                                if sc in ("MAIN_MENU", "BG_LOBBY", "GAME_OVER"):
                                    det_screen = str(sc)
                        if det_screen is not None:
                            placement = state.placement or 8
                            logger.warning(
                                "Orphaned mid-match crash confirmed after relaunch "
                                "(match=%s screen=%s); finalizing cleanly "
                                "(placement=%d)",
                                match_id,
                                det_screen,
                                placement,
                            )
                            self.tailer.parser._placement = placement
                            self.tailer.parser._phase = "game_over"
                            post_crash_relaunch_ts = None
                            break
                saw_game_over_event = False
                for ev in events:
                    if ev.kind == "game_started":
                        match_active = True
                        if controller is not None:
                            controller.reset_stuck_state()
                        if not explicit_match_id:
                            match_id = state.game_id
                        if _is_match_ready_to_register(state):
                            await _sync_match_row(match_id, state)
                    elif ev.kind == "combat_ended":
                        turn_combat_deltas[ev.turn] = int(
                            ev.detail.get("combat_hp_delta", 0)
                        )
                        combat_ended_ts = time.monotonic()
                        anim_wait_started_ts = None
                    elif ev.kind == "game_over":
                        saw_game_over_event = True

                if not explicit_match_id and state.game_id != initial_game_id:
                    match_active = True
                    match_id = state.game_id
                    if _is_match_ready_to_register(state):
                        await _sync_match_row(match_id, state)
                if state.phase in ("hero_select", "recruiting", "combat"):
                    match_active = True
                    if controller is not None and state.phase in (
                        "recruiting",
                        "combat",
                    ):
                        controller.reset_stuck_state()
                    if not explicit_match_id:
                        match_id = state.game_id
                    if match_id in registered_match_ids or _is_match_ready_to_register(
                        state
                    ):
                        await _sync_match_row(match_id, state)

                if state.phase == "game_over":
                    if (
                        match_active
                        or saw_game_over_event
                        or controller is None
                        or not self.visual_ui_grounding
                    ):
                        break

                if (
                    state.phase in ("recruiting", "hero_select")
                    or state.discover_options
                    or state.is_timewarped_shop
                ):
                    if state.turn != last_turn:
                        last_turn = state.turn
                        steps_in_turn = 0
                        last_recruit_state_key = None
                        stalled_recruit_steps = 0
                        last_discover_sig = None
                        discover_stuck_attempts = 0
                        suppressed_discover_sigs.clear()
                        last_executed_state_key = None
                        last_executed_action_sig = None
                        noop_counts_by_sig.clear()
                        suppressed_action_sigs.clear()

                    if self.tailer.parser.is_ui_transitioning:
                        now_anim = time.monotonic()
                        if anim_wait_started_ts is None:
                            anim_wait_started_ts = now_anim
                            logger.info(
                                "Waiting for client combat/choice animation to finish "
                                "(turn=%d timewarped=%s combat_anim=%s choice_wait=%s)",
                                state.turn,
                                state.is_timewarped_shop,
                                self.tailer.parser.client_combat_animating,
                                self.tailer.parser.choice_waiting_for_ui,
                            )
                        if (
                            now_anim - anim_wait_started_ts
                        ) < self.max_combat_anim_wait_s:
                            was_ui_transitioning = True
                            await asyncio.sleep(self.tailer.poll_interval_s)
                            continue
                        logger.warning(
                            "Client animation sync timed out after %.1fs; proceeding",
                            now_anim - anim_wait_started_ts,
                        )
                        self.tailer.parser.clear_ui_transition_wait()
                        anim_wait_started_ts = None
                        was_ui_transitioning = False
                        combat_ended_ts = None
                    elif was_ui_transitioning:
                        was_ui_transitioning = False
                        anim_wait_started_ts = None
                        combat_ended_ts = None
                        settle_s = _post_anim_settle_s()
                        if settle_s > 0.0:
                            logger.info(
                                "Client animation finished; settling %.1fs",
                                settle_s,
                            )
                            await asyncio.sleep(settle_s)
                            continue
                    elif combat_ended_ts is not None:
                        grace_s = _combat_grace_s()
                        if (time.monotonic() - combat_ended_ts) < grace_s:
                            await asyncio.sleep(self.tailer.poll_interval_s)
                            continue
                        combat_ended_ts = None

                    if state.discover_options and not state.is_timewarped_shop:
                        curr_disc_sig = tuple(
                            d.entity_id for d in state.discover_options
                        )
                        if curr_disc_sig in suppressed_discover_sigs or (
                            curr_disc_sig == last_discover_sig
                            and discover_stuck_attempts >= 3
                        ):
                            logger.warning(
                                "DISCOVER choice sig=%s unchanged after %d attempts; "
                                "clearing stale discover_options for turn %d",
                                curr_disc_sig,
                                discover_stuck_attempts,
                                state.turn,
                            )
                            suppressed_discover_sigs.add(curr_disc_sig)
                            self.tailer.parser._pending_choice_ids = []
                            self.tailer.parser._in_choice_block = False
                            last_discover_sig = None
                            discover_stuck_attempts = 0
                            state = self.tailer.state
                    else:
                        last_discover_sig = None
                        discover_stuck_attempts = 0

                    state_key = _recruiting_state_key(state)
                    if last_executed_state_key is not None:
                        if state_key != last_executed_state_key:
                            noop_counts_by_sig.clear()
                            suppressed_action_sigs.clear()
                            last_executed_action_sig = None
                            last_executed_state_key = None
                        elif last_executed_action_sig is not None:
                            if steps and steps[-1].action_type != "END_TURN":
                                steps[-1].state_changed = False
                            new_cnt = (
                                noop_counts_by_sig.get(last_executed_action_sig, 0) + 1
                            )
                            noop_counts_by_sig[last_executed_action_sig] = new_cnt
                            if (
                                new_cnt >= self.noop_repeat_suppress_threshold
                                and last_executed_action_sig[0]
                                not in ("END_TURN", "DISCOVER")
                                and last_executed_action_sig
                                not in suppressed_action_sigs
                            ):
                                logger.warning(
                                    "Per-turn no-op guard suppressing %s on turn %d "
                                    "after %d unchanged attempts",
                                    last_executed_action_sig,
                                    state.turn,
                                    new_cnt,
                                )
                                suppressed_action_sigs.add(last_executed_action_sig)
                            last_executed_action_sig = None

                    if (
                        controller is not None
                        and self.visual_ui_grounding
                        and state.phase == "recruiting"
                        and not state.discover_options
                        and not state.is_timewarped_shop
                        and last_recruit_state_key is not None
                        and state_key == last_recruit_state_key
                        and stalled_recruit_steps >= 2
                    ):
                        stalled_recruit_steps = 0
                        tutorial_hint = (
                            "An active Battlegrounds match/tutorial appears blocked "
                            "by a modal dialog. If a tutorial dialog with 好！/OK/继续 "
                            "or popup is visible, classify TUTORIAL_POPUP or POPUP to "
                            "dismiss it; otherwise output IN_MATCH and WAIT."
                        )
                        try:
                            ui_res = await controller.step_visual_ui_grounding(
                                client,
                                self.model_name,
                                max_tokens=min(self.max_output_tokens, 120),
                                phase=state.phase,
                                context_hint=tutorial_hint,
                                allow_screens=("TUTORIAL_POPUP", "POPUP"),
                                skip_rl_record=self.send_archon_headers,
                                use_base_model=self.send_archon_headers,
                            )
                        except Exception as exc:
                            if await self._maybe_handle_training_pause(
                                is_timeout=self._is_timeout_error(exc),
                                controller=controller,
                                state=state,
                                match_id=match_id,
                                stop_event=stop_event,
                            ):
                                continue
                            consecutive_errors += 1
                            err_note = f"[Visual UI error] {type(exc).__name__}: {exc}"
                            logger.warning(
                                "In-match tutorial popup check failed: %s", err_note
                            )
                            self._last_think = err_note[:240]
                            controller.last_think = self._last_think
                            await asyncio.sleep(_error_backoff_s(consecutive_errors))
                            continue

                        if ui_res.get("ok"):
                            consecutive_errors = 0
                            ui_think = str(
                                ui_res.get("think_text") or controller.last_think or ""
                            )
                            if ui_think:
                                self._last_think = ui_think
                            if self.telemetry is not None:
                                current_board = self._attach_duplex_snapshot(
                                    state.snapshot(),
                                    controller=controller,
                                    visual_mode="visual",
                                    overlay=ui_res.get("overlay"),
                                    last_think=ui_think,
                                )
                                await self.telemetry.upsert_agent_status(
                                    phase=state.phase,
                                    is_live=True,
                                    stream_youtube_id=self.stream_youtube_id,
                                    mmr=self.current_mmr,
                                    policy_version=self.policy_version,
                                    training_step=self.training_step,
                                    uptime_seconds=time.monotonic()
                                    - self._start_monotonic,
                                    executor_mode=self.executor.mode,
                                    current_match_id=match_id,
                                    current_board=current_board,
                                )
                            if ui_res.get("screen") == "DISCONNECT_POPUP":
                                controller.reset_stuck_state()
                                await self._maybe_relaunch_hearthstone(
                                    force_restart=True,
                                    reason="DISCONNECT_POPUP (in-match stall)",
                                    stop_event=stop_event,
                                )
                                break
                            parsed_ui = ui_res.get("parsed")
                            if (
                                parsed_ui is not None
                                and parsed_ui.valid
                                and parsed_ui.kind in ("click", "drag")
                            ):
                                await asyncio.sleep(self.action_settle_s)
                                continue
                        else:
                            if await self._maybe_handle_training_pause(
                                is_timeout=bool(ui_res.get("timeout_error"))
                                or self._is_timeout_error(ui_res.get("error")),
                                controller=controller,
                                state=state,
                                match_id=match_id,
                                stop_event=stop_event,
                            ):
                                continue
                            consecutive_errors += 1
                            await asyncio.sleep(_error_backoff_s(consecutive_errors))
                            continue

                    if steps_in_turn < self.max_steps_per_turn:
                        raw_legal = generate_legal_actions(state)
                        legal = _filter_suppressed_actions(
                            raw_legal, suppressed_action_sigs
                        )
                        if legal:
                            await _sync_match_row(match_id, state, force=True)
                            try:
                                outcome, chosen, record = await self._decide_and_act(
                                    client,
                                    state,
                                    match_id,
                                    step_idx,
                                    active_rule_texts,
                                    legal_actions_override=legal,
                                )
                            except Exception as exc:
                                if await self._maybe_handle_training_pause(
                                    is_timeout=self._is_timeout_error(exc),
                                    controller=controller,
                                    state=state,
                                    match_id=match_id,
                                    stop_event=stop_event,
                                ):
                                    continue
                                consecutive_errors += 1
                                err_note = (
                                    f"[Inference error] {type(exc).__name__}: {exc}"
                                )
                                logger.warning(
                                    "Live in-match inference/action step failed "
                                    "(turn=%d, step=%d, errs=%d): %s",
                                    state.turn,
                                    step_idx,
                                    consecutive_errors,
                                    err_note,
                                )
                                self._last_think = err_note[:240]
                                if controller is not None:
                                    controller.last_think = self._last_think
                                await asyncio.sleep(
                                    _error_backoff_s(consecutive_errors)
                                )
                                continue

                            consecutive_errors = 0
                            last_executed_state_key = state_key
                            last_executed_action_sig = _action_signature(chosen)
                            if state_key == last_recruit_state_key:
                                stalled_recruit_steps += 1
                            else:
                                last_recruit_state_key = state_key
                                stalled_recruit_steps = 1

                            if (
                                chosen.action_type == "DISCOVER"
                                and state.discover_options
                            ):
                                disc_sig = tuple(
                                    d.entity_id for d in state.discover_options
                                )
                                if disc_sig == last_discover_sig:
                                    discover_stuck_attempts += 1
                                else:
                                    last_discover_sig = disc_sig
                                    discover_stuck_attempts = 1
                                if discover_stuck_attempts == 2:
                                    confirm_pt = normalized_to_pixel(
                                        0.50, 0.78, self.executor.geometry
                                    )
                                    logger.info(
                                        "Repeated DISCOVER attempt #2 (sig=%s); "
                                        "clicking Confirm at (0.50, 0.78)",
                                        disc_sig,
                                    )
                                    await self.executor.click(
                                        confirm_pt.x, confirm_pt.y
                                    )
                            else:
                                last_discover_sig = None
                                discover_stuck_attempts = 0

                            logger.info(
                                "Live turn action: match=%s turn=%d step=%d "
                                "phase=%s action=%s (%.0fms)",
                                match_id,
                                state.turn,
                                step_idx,
                                state.phase,
                                chosen.label,
                                record["latency_ms"],
                            )
                            steps.append(outcome)
                            turn_records.append(record)
                            step_idx += 1
                            steps_in_turn += 1
                            if self.telemetry is not None:
                                await self.telemetry.insert_turn(
                                    match_id=record["match_id"],
                                    turn=record["turn"],
                                    step_idx=record["step_idx"],
                                    phase=record["phase"],
                                    board_snapshot=record["board_snapshot"],
                                    legal_actions=record["legal_actions"],
                                    think_text=record["think_text"],
                                    chosen_action_id=record["chosen_action_id"],
                                    chosen_action_label=record["chosen_action_label"],
                                    action_probs=record["action_probs"],
                                    combat_hp_delta=0,
                                    step_reward=0.0,
                                    latency_ms=record["latency_ms"],
                                    policy_version=record["policy_version"],
                                )
                                record["_persisted"] = True
                                current_board = self._attach_duplex_snapshot(
                                    state.snapshot(),
                                    controller=controller,
                                    visual_mode="hybrid",
                                    last_think=record["think_text"],
                                )
                                await self.telemetry.upsert_agent_status(
                                    phase=state.phase,
                                    is_live=True,
                                    stream_youtube_id=self.stream_youtube_id,
                                    mmr=self.current_mmr,
                                    policy_version=self.policy_version,
                                    training_step=self.training_step,
                                    uptime_seconds=time.monotonic()
                                    - self._start_monotonic,
                                    executor_mode=self.executor.mode,
                                    current_match_id=match_id,
                                    current_board=current_board,
                                )
                            await asyncio.sleep(self.action_settle_s)
                            continue

                now_mono = time.monotonic()
                idle_s = now_mono - last_power_event_ts
                idle_recheck_s = min(15.0, max(self.power_idle_check_s * 0.25, 0.02))
                if (
                    match_active
                    and controller is not None
                    and self.visual_ui_grounding
                    and self.power_idle_check_s > 0.0
                    and idle_s >= self.power_idle_check_s
                    and (now_mono - last_idle_visual_check_ts) >= idle_recheck_s
                ):
                    last_idle_visual_check_ts = now_mono
                    idle_hint = (
                        "Power.log has been idle during an active match. Inspect if "
                        "the match ended: classify GAME_OVER if a desaturated "
                        "placement crest (第一名..第八名 / 1st..8th / +0 / +XP) is "
                        "shown and state the placement in <think>, BG_LOBBY if back "
                        "in the Battlegrounds lobby, MAIN_MENU if on the main menu, "
                        "TUTORIAL_POPUP if blocked by 好！, or IN_MATCH otherwise."
                    )
                    try:
                        idle_res = await controller.step_visual_ui_grounding(
                            client,
                            self.model_name,
                            max_tokens=min(self.max_output_tokens, 120),
                            phase="game_over",
                            context_hint=idle_hint,
                            force=True,
                            execute=False,
                            skip_rl_record=self.send_archon_headers,
                            use_base_model=self.send_archon_headers,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Idle visual game-over check failed: %s: %s",
                            type(exc).__name__,
                            exc,
                        )
                        idle_res = {"ok": False}

                    if idle_res.get("ok"):
                        idle_screen = idle_res.get("screen")
                        idle_think = str(
                            idle_res.get("think_text") or controller.last_think or ""
                        )
                        if idle_think:
                            self._last_think = idle_think
                        if idle_screen == "DISCONNECT_POPUP":
                            controller.reset_stuck_state()
                            await self._maybe_relaunch_hearthstone(
                                force_restart=True,
                                reason="DISCONNECT_POPUP (in-match idle)",
                                stop_event=stop_event,
                            )
                            break
                        if idle_screen in ("GAME_OVER", "BG_LOBBY", "MAIN_MENU"):
                            visual_gameover_confirm_count += 1
                            if (
                                visual_gameover_confirm_count
                                < self.visual_gameover_confirmations
                            ):
                                confirm_delay = _gameover_confirm_delay_s()
                                logger.info(
                                    "Visual game-over candidate #%d/%d "
                                    "(match=%s screen=%s); waiting %.2fs for "
                                    "confirmation with 0 new Power.log events",
                                    visual_gameover_confirm_count,
                                    self.visual_gameover_confirmations,
                                    match_id,
                                    idle_screen,
                                    confirm_delay,
                                )
                                last_idle_visual_check_ts = 0.0
                                await asyncio.sleep(confirm_delay)
                                continue

                            placement = (
                                extract_placement_from_text(idle_think)
                                or state.placement
                                or 8
                            )
                            logger.info(
                                "Visual game-over confirmed (%d/%d) after %.1fs "
                                "Power.log idle: match=%s screen=%s placement=%d",
                                visual_gameover_confirm_count,
                                self.visual_gameover_confirmations,
                                idle_s,
                                match_id,
                                idle_screen,
                                placement,
                            )
                            self.tailer.parser._placement = placement
                            self.tailer.parser._phase = "game_over"
                            if (
                                idle_screen == "BG_LOBBY"
                                and idle_res.get("rating") is not None
                            ):
                                match_mmr_after = int(idle_res["rating"])
                                self.current_mmr = match_mmr_after
                            if idle_screen == "GAME_OVER":
                                dismiss_delay = (
                                    0.02 if self.action_settle_s < 0.25 else 1.5
                                )
                                gx, gy = project_reference_coords(
                                    *GAME_OVER_CONTINUE_COORDS,
                                    self.executor.geometry,
                                )
                                dismiss_action = ParsedUIAction(
                                    kind="click",
                                    x1=gx,
                                    y1=gy,
                                    x2=gx,
                                    y2=gy,
                                    think_text=idle_think,
                                    valid=True,
                                    raw_action=f"CLICK {gx:.2f} {gy:.2f}",
                                    screen="GAME_OVER",
                                    guardrail_applied=True,
                                    label_override=(
                                        "DISMISS GAME_OVER -> Click to Continue"
                                    ),
                                )
                                await controller.execute_ui_action(dismiss_action)
                                await asyncio.sleep(dismiss_delay)
                                await controller.execute_ui_action(dismiss_action)
                            break
                        visual_gameover_confirm_count = 0
                        if (
                            idle_screen == "TUTORIAL_POPUP"
                            and idle_res.get("parsed") is not None
                        ):
                            await controller.execute_ui_action(idle_res["parsed"])
                            await asyncio.sleep(self.action_settle_s)
                            continue
                    else:
                        visual_gameover_confirm_count = 0

                if (
                    controller is not None
                    and self.visual_ui_grounding
                    and state.phase in ("lobby", "game_over", "hero_select")
                ):
                    frame_retry_backoff = (
                        1.5
                        if self.action_settle_s >= 0.25
                        else max(self.action_settle_s, 0.02)
                    )

                    latest = controller.frame_buffer.latest()
                    if latest is None:
                        try:
                            latest = await controller.ensure_latest_frame()
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            consecutive_frame_failures += 1
                            err_note = f"[Frame error] {type(exc).__name__}: {exc}"
                            logger.warning(
                                "Lobby ensure_latest_frame failed "
                                "(phase=%s, frame_errs=%d): %s",
                                state.phase,
                                consecutive_frame_failures,
                                err_note,
                            )
                            self._last_think = err_note[:240]
                            controller.last_think = self._last_think
                            if (
                                consecutive_frame_failures
                                >= self.frame_failure_relaunch_threshold
                            ):
                                streak = consecutive_frame_failures
                                consecutive_frame_failures = 0
                                await self._maybe_relaunch_hearthstone(
                                    force_restart=False,
                                    reason=f"{streak} consecutive /frame failures",
                                    stop_event=stop_event,
                                )
                            else:
                                await asyncio.sleep(frame_retry_backoff)
                            continue

                    if latest is None:
                        consecutive_frame_failures += 1
                        logger.warning(
                            "No frame available from /frame "
                            "(phase=%s, frame_errs=%d); backing off %.2fs",
                            state.phase,
                            consecutive_frame_failures,
                            frame_retry_backoff,
                        )
                        if (
                            consecutive_frame_failures
                            >= self.frame_failure_relaunch_threshold
                        ):
                            streak = consecutive_frame_failures
                            consecutive_frame_failures = 0
                            await self._maybe_relaunch_hearthstone(
                                force_restart=False,
                                reason=f"{streak} consecutive /frame failures",
                                stop_event=stop_event,
                            )
                        else:
                            await asyncio.sleep(frame_retry_backoff)
                        continue

                    consecutive_frame_failures = 0
                    if latest.seq > last_ui_frame_seq:
                        if state.phase == "game_over":
                            ui_hint = (
                                "A Battlegrounds match just ended. Dismiss any "
                                "post-game victory/defeat/rating banner (GAME_OVER / "
                                "点击继续), then click Play (开始) in BG_LOBBY to "
                                "queue the next match. If a disconnect or reconnect-"
                                "failed modal (重新连接失败/无法重新连接/请重新启动/"
                                "退出游戏/关闭/Disconnected/broken Wi-Fi X icon) is "
                                "shown, output DISCONNECT_POPUP."
                            )
                        elif state.phase == "lobby":
                            ui_hint = (
                                "Navigate Hearthstone menus (MAIN_MENU 酒馆战棋, "
                                "BG_INTRO 出发！, BG_LOBBY 开始/Play, or dismiss "
                                "TUTORIAL_POPUP 好！/GAME_OVER banners) to enter "
                                "and start a Battlegrounds match. If a disconnect, "
                                "reconnect-failed, or closed dialog (重新连接失败/"
                                "无法重新连接/请重新启动/退出游戏/关闭/游戏连接中断/"
                                "Disconnected/broken Wi-Fi X icon) is shown, output "
                                "DISCONNECT_POPUP."
                            )
                        else:
                            ui_hint = (
                                "Select a Battlegrounds hero portrait and click "
                                "Confirm (确认), or dismiss tutorial (好！)/popup "
                                "dialogs."
                            )
                        try:
                            ui_res = await controller.step_visual_ui_grounding(
                                client,
                                self.model_name,
                                max_tokens=min(self.max_output_tokens, 120),
                                phase=state.phase,
                                context_hint=ui_hint,
                                skip_rl_record=self.send_archon_headers,
                                use_base_model=self.send_archon_headers,
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            if await self._maybe_handle_training_pause(
                                is_timeout=self._is_timeout_error(exc),
                                controller=controller,
                                state=state,
                                match_id=match_id
                                if match_id in registered_match_ids
                                else None,
                                stop_event=stop_event,
                            ):
                                continue
                            consecutive_errors += 1
                            err_note = f"[Visual UI error] {type(exc).__name__}: {exc}"
                            logger.warning(
                                "Visual UI grounding step crashed "
                                "(phase=%s, errs=%d): %s",
                                state.phase,
                                consecutive_errors,
                                err_note,
                            )
                            self._last_think = err_note[:240]
                            controller.last_think = self._last_think
                            await asyncio.sleep(_error_backoff_s(consecutive_errors))
                            continue

                        ui_think = str(
                            ui_res.get("think_text") or controller.last_think or ""
                        )
                        if ui_think:
                            self._last_think = ui_think
                        if (
                            ui_res.get("ok")
                            and ui_res.get("screen") == "BG_LOBBY"
                            and ui_res.get("rating") is not None
                        ):
                            await self._record_observed_mmr(ui_res.get("rating"))
                        if self.telemetry is not None:
                            current_board = self._attach_duplex_snapshot(
                                state.snapshot(),
                                controller=controller,
                                visual_mode="visual",
                                overlay=ui_res.get("overlay"),
                                last_think=ui_think,
                            )
                            active_mid = (
                                match_id if match_id in registered_match_ids else None
                            )
                            await self.telemetry.upsert_agent_status(
                                phase="matching",
                                is_live=True,
                                stream_youtube_id=self.stream_youtube_id,
                                mmr=self.current_mmr,
                                policy_version=self.policy_version,
                                training_step=self.training_step,
                                uptime_seconds=time.monotonic() - self._start_monotonic,
                                executor_mode=self.executor.mode,
                                current_match_id=active_mid,
                                current_board=current_board,
                            )
                        if not ui_res.get("ok"):
                            if await self._maybe_handle_training_pause(
                                is_timeout=bool(ui_res.get("timeout_error"))
                                or self._is_timeout_error(ui_res.get("error")),
                                controller=controller,
                                state=state,
                                match_id=match_id
                                if match_id in registered_match_ids
                                else None,
                                stop_event=stop_event,
                            ):
                                continue
                            consecutive_errors += 1
                            logger.warning(
                                "Visual UI grounding returned error "
                                "(phase=%s, errs=%d): %s",
                                state.phase,
                                consecutive_errors,
                                ui_res.get("error"),
                            )
                            if ui_res.get("frame_error"):
                                consecutive_frame_failures += 1
                                if (
                                    consecutive_frame_failures
                                    >= self.frame_failure_relaunch_threshold
                                ):
                                    streak = consecutive_frame_failures
                                    consecutive_frame_failures = 0
                                    await self._maybe_relaunch_hearthstone(
                                        force_restart=False,
                                        reason=f"{streak} consecutive /frame failures",
                                        stop_event=stop_event,
                                    )
                                    continue
                            await asyncio.sleep(_error_backoff_s(consecutive_errors))
                            continue

                        consecutive_errors = 0
                        last_ui_frame_seq = latest.seq
                        if ui_res.get("screen") == "DISCONNECT_POPUP":
                            controller.reset_stuck_state()
                            await self._maybe_relaunch_hearthstone(
                                force_restart=True,
                                reason="DISCONNECT_POPUP",
                                stop_event=stop_event,
                            )
                            continue
                        if ui_res.get("needs_force_restart"):
                            recoveries = int(
                                ui_res.get("consecutive_stuck_recoveries") or 5
                            )
                            controller.reset_stuck_state()
                            await self._maybe_relaunch_hearthstone(
                                force_restart=True,
                                reason=(
                                    f"stuck UI deadman ({recoveries} failed recoveries)"
                                ),
                                stop_event=stop_event,
                                throttle_s=self.stuck_force_restart_throttle_s,
                            )
                            continue
                        await asyncio.sleep(self.action_settle_s)
                        continue

                await asyncio.sleep(self.tailer.poll_interval_s)

            return await self._finalize_match(
                match_id=match_id,
                started_at=started_at,
                final_state=self.tailer.state,
                steps=steps,
                turn_records=turn_records,
                turn_combat_deltas=turn_combat_deltas,
                active_rule_ids=active_rule_ids,
                skip_match_upsert_if_empty=(match_id not in registered_match_ids),
                mmr_before_override=match_mmr_before,
                mmr_after_override=match_mmr_after,
            )
        finally:
            if started_controller and controller is not None:
                await controller.stop()

    @staticmethod
    def _hud_to_visual_state(
        match_id: str,
        hud: VisualHudState,
        turn: int,
        placement: int | None = None,
    ) -> BattlegroundsState:
        phase_map = {
            "HERO_SELECT": "hero_select",
            "RECRUIT": "recruiting",
            "DISCOVER": "recruiting",
            "COMBAT": "combat",
            "GAME_OVER": "game_over",
            "BG_LOBBY": "lobby",
            "UNKNOWN": "lobby",
        }
        hp = int(hud.hp_cur) if hud.hp_cur is not None else 30
        armor = int(hud.armor_cur) if hud.armor_cur is not None else 0
        tier = int(hud.tavern_tier) if hud.tavern_tier is not None else 1
        gold_max = int(hud.gold_max) if hud.gold_max is not None else min(10, turn + 2)
        gold_cur = int(hud.gold_cur) if hud.gold_cur is not None else gold_max
        upg = (
            int(hud.upgrade_cost)
            if hud.upgrade_cost is not None
            else DEFAULT_UPGRADE_COSTS.get(tier, 5)
        )
        return BattlegroundsState(
            game_id=match_id,
            turn=max(1, int(turn)),
            phase=phase_map.get(hud.phase, "lobby"),
            hero=HeroState(
                entity_id=1,
                card_id="VISUAL_HERO",
                name="Visual Hero",
                health=hp,
                max_health=max(30, hp),
                armor=armor,
            ),
            gold=gold_cur,
            max_gold=gold_max,
            tavern_tier=tier,
            upgrade_cost=upg,
            refresh_cost=1,
            placement=placement if placement is not None else hud.placement,
        )

    @staticmethod
    def _visual_transition_changed(
        before_jpeg: bytes,
        after_jpeg: bytes,
        before_hud: VisualHudState,
        after_hud: VisualHudState,
    ) -> bool:
        if (
            before_hud.phase != after_hud.phase
            or before_hud.shop_count != after_hud.shop_count
            or before_hud.board_count != after_hud.board_count
            or before_hud.hand_count != after_hud.hand_count
            or (
                before_hud.gold_cur is not None
                and after_hud.gold_cur is not None
                and before_hud.gold_cur != after_hud.gold_cur
            )
            or (
                before_hud.tavern_tier is not None
                and after_hud.tavern_tier is not None
                and before_hud.tavern_tier != after_hud.tavern_tier
            )
        ):
            return True
        try:
            a = decode_rgb_frame(before_jpeg, target_size=(160, 90)).astype(float)
            b = decode_rgb_frame(after_jpeg, target_size=(160, 90)).astype(float)
            diff = float(abs(a[22:88, 28:138] - b[22:88, 28:138]).mean()) / 255.0
            return diff >= 0.028
        except Exception:
            return False

    async def _run_live_dual_vision(
        self, client: AsyncOpenAI, config: dict[str, Any]
    ) -> dict[str, float]:
        started_at = _utc_now()
        stop_event: asyncio.Event | None = config.get("stop_event")
        match_id = str(config.get("match_id") or f"bg-vis-{uuid.uuid4().hex[:10]}")
        active_rules = self.playbook.get_active_rules() if self.playbook else []
        active_rule_ids = [r.id for r in active_rules]

        if self.current_mmr is None and self.telemetry is not None:
            self.current_mmr = await self.telemetry.fetch_latest_mmr()

        frontend = self._visual_frontend or VisualFrontend(
            width=VISUAL_FRONTEND_WIDTH, height=VISUAL_FRONTEND_HEIGHT
        )
        self._visual_frontend = frontend
        reward_oracle = VisualRewardOracle(
            gamma=self.gamma,
            process_reward_weight=self.process_reward_weight,
            enable_ocr=False,
        )

        controller = self._get_or_create_controller()
        started_controller = False
        if controller is not None and not controller.running:
            await controller.start()
            started_controller = True

        steps: list[StepOutcome] = []
        turn_records: list[dict[str, Any]] = []
        vis_huds: list[VisualHudState] = []
        vis_actions: list[VisualAction] = []
        vis_rids: list[str] = []
        vis_turns: list[int] = []
        vis_changed: list[bool] = []
        vis_valid: list[bool] = []
        sys2_values: list[float | None] = []
        turn_combat_deltas: dict[int, int] = {}
        self._dual_state = DualSystemState()
        self._dual_telemetry = DualSystemTelemetry()
        last_sys1_escalate = False

        match_active = False
        registered = False
        visual_turn = 1
        steps_in_turn = 0
        step_idx = 0
        prev_phase = "UNKNOWN"
        prev_gold_max: int | None = None
        last_recruit_hp: int | None = None
        last_leaderboard_rank: int | None = None
        observed_placement: int | None = None
        match_mmr_before: int | None = self.current_mmr
        match_mmr_after: int | None = None
        post_match_confirms = 0
        consecutive_errors = 0
        consecutive_frame_failures = 0
        last_heartbeat_ts = 0.0
        last_hud = VisualHudState(phase="BG_LOBBY")

        try:
            while step_idx < self.max_total_steps:
                if stop_event is not None and stop_event.is_set():
                    break

                try:
                    frame = await self.executor.capture_frame(
                        width=VISUAL_FRONTEND_WIDTH,
                        height=VISUAL_FRONTEND_HEIGHT,
                        quality=85,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    consecutive_frame_failures += 1
                    logger.warning(
                        "[dual-vision] frame capture failed (%d): %s: %s",
                        consecutive_frame_failures,
                        type(exc).__name__,
                        exc,
                    )
                    if (
                        consecutive_frame_failures
                        >= self.frame_failure_relaunch_threshold
                    ):
                        consecutive_frame_failures = 0
                        await self._maybe_relaunch_hearthstone(
                            force_restart=False,
                            reason="consecutive /frame failures (dual-vision)",
                            stop_event=stop_event,
                        )
                    else:
                        await asyncio.sleep(1.5)
                    continue

                if frame is None:
                    consecutive_frame_failures += 1
                    await asyncio.sleep(1.5)
                    continue
                consecutive_frame_failures = 0

                fe_out = frontend.process_frame(frame.jpeg_bytes)
                hud = fe_out.hud
                last_hud = hud
                if hud.leaderboard_rank is not None:
                    last_leaderboard_rank = hud.leaderboard_rank

                if hud.phase == "BG_LOBBY" and hud.mmr is not None:
                    await self._record_observed_mmr(hud.mmr)
                    if not match_active:
                        match_mmr_before = hud.mmr

                if hud.phase in ("GAME_OVER", "BG_LOBBY", "UNKNOWN"):
                    if match_active and hud.phase in ("GAME_OVER", "BG_LOBBY"):
                        post_match_confirms += 1
                        if hud.placement is not None:
                            observed_placement = hud.placement
                        elif hud.leaderboard_rank is not None:
                            observed_placement = hud.leaderboard_rank
                        elif (
                            observed_placement is None
                            and last_leaderboard_rank is not None
                        ):
                            observed_placement = last_leaderboard_rank
                        if hud.phase == "BG_LOBBY" and hud.mmr is not None:
                            match_mmr_after = hud.mmr
                        if post_match_confirms >= 2 or (
                            hud.phase == "GAME_OVER" and hud.placement is not None
                        ):
                            if (
                                observed_placement is None
                                and last_leaderboard_rank is not None
                            ):
                                observed_placement = last_leaderboard_rank
                            logger.info(
                                "[dual-vision] match ended: match=%s phase=%s "
                                "placement=%s (ocr=%s lb_rank=%s) mmr_after=%s "
                                "turns=%d steps=%d",
                                match_id,
                                hud.phase,
                                observed_placement,
                                hud.placement,
                                last_leaderboard_rank,
                                match_mmr_after,
                                visual_turn,
                                len(steps),
                            )
                            if hud.phase == "GAME_OVER":
                                gx, gy = project_reference_coords(
                                    *GAME_OVER_CONTINUE_COORDS,
                                    self.executor.geometry,
                                )
                                dismiss = ParsedUIAction(
                                    kind="click",
                                    x1=gx,
                                    y1=gy,
                                    x2=gx,
                                    y2=gy,
                                    think_text="",
                                    valid=True,
                                    raw_action=f"CLICK {gx:.2f} {gy:.2f}",
                                    screen="GAME_OVER",
                                    guardrail_applied=True,
                                )
                                if controller is not None:
                                    await controller.execute_ui_action(dismiss)
                            break
                        await asyncio.sleep(1.2)
                        continue

                    post_match_confirms = 0
                    if controller is not None and self.visual_ui_grounding:
                        ui_phase = "game_over" if hud.phase == "GAME_OVER" else "lobby"
                        ui_hint = (
                            "Navigate Hearthstone menus (MAIN_MENU 酒馆战棋, "
                            "BG_INTRO 出发！, BG_LOBBY 开始/Play, or dismiss "
                            "TUTORIAL_POPUP 好！/GAME_OVER banners) to enter "
                            "and start a Battlegrounds match. If disconnected, "
                            "output DISCONNECT_POPUP."
                        )
                        try:
                            ui_res = await controller.step_visual_ui_grounding(
                                client,
                                self.model_name,
                                max_tokens=min(self.max_output_tokens, 120),
                                phase=ui_phase,
                                context_hint=ui_hint,
                                skip_rl_record=self.send_archon_headers,
                                use_base_model=self.send_archon_headers,
                            )
                            if (
                                ui_res.get("ok")
                                and ui_res.get("screen") == "BG_LOBBY"
                                and ui_res.get("rating") is not None
                            ):
                                await self._record_observed_mmr(ui_res.get("rating"))
                                if match_mmr_before is None:
                                    match_mmr_before = int(ui_res["rating"])
                            if ui_res.get("screen") == "DISCONNECT_POPUP":
                                await self._maybe_relaunch_hearthstone(
                                    force_restart=True,
                                    reason="DISCONNECT_POPUP (dual-vision)",
                                    stop_event=stop_event,
                                )
                            if not ui_res.get("ok"):
                                await self._maybe_handle_training_pause(
                                    is_timeout=bool(ui_res.get("timeout_error"))
                                    or self._is_timeout_error(ui_res.get("error")),
                                    controller=controller,
                                    state=self._hud_to_visual_state(
                                        match_id, hud, visual_turn
                                    ),
                                    match_id=match_id if registered else None,
                                    stop_event=stop_event,
                                )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            await self._maybe_handle_training_pause(
                                is_timeout=self._is_timeout_error(exc),
                                controller=controller,
                                state=self._hud_to_visual_state(
                                    match_id, hud, visual_turn
                                ),
                                match_id=match_id if registered else None,
                                stop_event=stop_event,
                            )
                    await asyncio.sleep(1.2)
                    continue

                if (
                    hud.phase == "COMBAT"
                    and not match_active
                    and (hud.leaderboard_rank is None)
                ):
                    await asyncio.sleep(1.0)
                    continue

                post_match_confirms = 0
                match_active = True

                if (prev_phase == "COMBAT" and hud.phase == "RECRUIT") or (
                    prev_gold_max is not None
                    and hud.gold_max is not None
                    and hud.gold_max > prev_gold_max
                    and prev_phase != "HERO_SELECT"
                ):
                    eff_now = hud.effective_hp()
                    if last_recruit_hp is not None and eff_now is not None:
                        turn_combat_deltas[visual_turn] = int(eff_now - last_recruit_hp)
                    visual_turn += 1
                    steps_in_turn = 0
                    self._vision_action_history.clear()
                    self._dual_state.reset_for_turn(visual_turn)
                    last_sys1_escalate = False

                if hud.gold_max is not None:
                    prev_gold_max = hud.gold_max
                if hud.phase == "RECRUIT" and hud.effective_hp() is not None:
                    last_recruit_hp = hud.effective_hp()
                prev_phase = hud.phase

                vis_state = self._hud_to_visual_state(
                    match_id, hud, visual_turn, placement=observed_placement
                )
                if not registered:
                    await self._upsert_match_start(
                        match_id=match_id,
                        started_at=started_at,
                        state=vis_state,
                        mmr_before=match_mmr_before,
                    )
                    registered = True
                    logger.info(
                        "[dual-vision] Match registered: match_id=%s phase=%s turn=%d",
                        match_id,
                        hud.phase,
                        visual_turn,
                    )

                if hud.phase == "COMBAT":
                    now_ts = time.monotonic()
                    if (
                        self.telemetry is not None
                        and (now_ts - last_heartbeat_ts) >= 5.0
                    ):
                        last_heartbeat_ts = now_ts
                        await self.telemetry.upsert_agent_status(
                            phase="combat",
                            is_live=True,
                            stream_youtube_id=self.stream_youtube_id,
                            mmr=self.current_mmr,
                            policy_version=self.policy_version,
                            training_step=self.training_step,
                            uptime_seconds=now_ts - self._start_monotonic,
                            executor_mode=self.executor.mode,
                            current_match_id=match_id,
                            current_board=self._attach_duplex_snapshot(
                                vis_state.snapshot(),
                                controller=controller,
                                visual_mode="visual",
                                last_think=self._last_think,
                            ),
                        )
                    await asyncio.sleep(1.0)
                    continue

                if steps_in_turn >= self.max_steps_per_turn:
                    await asyncio.sleep(1.0)
                    continue

                if self.jepa_fast_exec and self.jepa_client is not None:
                    invoke_s2, _trigger = should_invoke_system2(
                        self._dual_state,
                        hud,
                        fe_out.som,
                        current_turn=visual_turn,
                        last_escalate=last_sys1_escalate,
                    )
                    if not invoke_s2:
                        try:
                            (
                                sys1_act,
                                sys1_dec,
                                sys1_meta,
                            ) = await self._decide_and_act_system1_fast(
                                match_id=match_id,
                                turn=visual_turn,
                                frontend_out=fe_out,
                                frame_jpeg=fe_out.annotated_jpeg,
                                controller=controller,
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            logger.warning(
                                "[dual-vision] System 1 fast exec failed; "
                                "escalating: %s",
                                exc,
                            )
                            sys1_act = None
                            sys1_dec = None
                            sys1_meta = {}
                        if sys1_act is not None:
                            last_sys1_escalate = False
                            await asyncio.sleep(min(self.action_settle_s, 0.25))
                            after_frame = await self.executor.capture_frame(
                                width=VISUAL_FRONTEND_WIDTH,
                                height=VISUAL_FRONTEND_HEIGHT,
                                quality=85,
                            )
                            if after_frame is not None:
                                after_out = frontend.process_frame(
                                    after_frame.jpeg_bytes
                                )
                                if after_out.hud.leaderboard_rank is not None:
                                    last_leaderboard_rank = (
                                        after_out.hud.leaderboard_rank
                                    )
                                changed = self._visual_transition_changed(
                                    frame.jpeg_bytes,
                                    after_frame.jpeg_bytes,
                                    fe_out.hud,
                                    after_out.hud,
                                )
                            else:
                                changed = False
                            if (
                                self._jepa_prev_step is not None
                                and self._jepa_prev_step.get("match_id") == match_id
                            ):
                                self._jepa_prev_step["actual_changed"] = bool(changed)
                            step_idx += 1
                            steps_in_turn += 1
                            logger.info(
                                "[dual-vision] SYS1 match=%s turn=%d step=%d "
                                "act=%s total=%.1fms p=%.3f ent=%.3f q=%s changed=%s",
                                match_id,
                                visual_turn,
                                step_idx,
                                sys1_act.canonical_str(),
                                float(sys1_meta.get("sys1_total_ms", 0.0)),
                                float(sys1_dec.causal_prob) if sys1_dec else 0.0,
                                float(sys1_dec.fast_policy_entropy)
                                if sys1_dec
                                else 0.0,
                                bool(sys1_dec.matched_queue) if sys1_dec else False,
                                changed,
                            )
                            continue
                        last_sys1_escalate = True

                legal_actions = [
                    LegalAction(
                        action_id=0,
                        action_type="END_TURN",
                        label="END_TURN",
                        params={},
                    )
                ]
                try:
                    (
                        outcome,
                        _chosen,
                        turn_record,
                    ) = await self._decide_and_act_vision_only(
                        client=client,
                        state=vis_state,
                        match_id=match_id,
                        step_idx=step_idx,
                        legal_actions=legal_actions,
                        controller=controller,
                    )
                    consecutive_errors = 0
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if await self._maybe_handle_training_pause(
                        is_timeout=self._is_timeout_error(exc),
                        controller=controller,
                        state=vis_state,
                        match_id=match_id,
                        stop_event=stop_event,
                    ):
                        continue
                    consecutive_errors += 1
                    logger.warning(
                        "[dual-vision] step failed (errs=%d): %s: %s",
                        consecutive_errors,
                        type(exc).__name__,
                        exc,
                    )
                    await asyncio.sleep(min(10.0, 1.5 * consecutive_errors))
                    continue

                step_fe = self._last_frontend_out or fe_out
                step_act = self._last_visual_action or VisualAction(op="END_TURN")
                step_jepa = self._last_jepa_meta

                await asyncio.sleep(self.action_settle_s)
                after_frame = await self.executor.capture_frame(
                    width=VISUAL_FRONTEND_WIDTH,
                    height=VISUAL_FRONTEND_HEIGHT,
                    quality=85,
                )
                if after_frame is not None:
                    after_out = frontend.process_frame(after_frame.jpeg_bytes)
                    if after_out.hud.leaderboard_rank is not None:
                        last_leaderboard_rank = after_out.hud.leaderboard_rank
                    changed = self._visual_transition_changed(
                        frame.jpeg_bytes,
                        after_frame.jpeg_bytes,
                        step_fe.hud,
                        after_out.hud,
                    )
                else:
                    changed = False

                if (
                    self._jepa_prev_step is not None
                    and self._jepa_prev_step.get("match_id") == match_id
                ):
                    self._jepa_prev_step["actual_changed"] = bool(changed)

                outcome.state_changed = bool(changed)
                steps.append(outcome)
                turn_records.append(turn_record)
                vis_huds.append(step_fe.hud)
                vis_actions.append(step_act)
                vis_rids.append(outcome.response_id)
                vis_turns.append(visual_turn)
                vis_changed.append(bool(changed))
                vis_valid.append(not bool(outcome.invalid_action))
                raw_v = step_jepa.get("jepa_value")
                sys2_values.append(float(raw_v) if raw_v is not None else None)
                last_sys1_escalate = False
                step_idx += 1
                steps_in_turn += 1

                logger.info(
                    "[dual-vision] match=%s turn=%d step=%d phase=%s "
                    "gold=%s/%s hp=%s+%s tier=%s rank=%s som=(S%d/B%d/H%d) "
                    "act=%s jepa_score=%.1fms jepa_p=%s rerank=%s changed=%s",
                    match_id,
                    visual_turn,
                    step_idx,
                    step_fe.hud.phase,
                    step_fe.hud.gold_cur,
                    step_fe.hud.gold_max,
                    step_fe.hud.hp_cur,
                    step_fe.hud.armor_cur,
                    step_fe.hud.tavern_tier,
                    last_leaderboard_rank,
                    len(step_fe.som.shop),
                    len(step_fe.som.board),
                    len(step_fe.som.hand),
                    step_act.canonical_str(),
                    float(step_jepa.get("score_ms", 0.0)),
                    step_jepa.get("vlm_causal_prob"),
                    bool(step_jepa.get("reranked", False)),
                    changed,
                )

                if self.telemetry is not None:
                    await self.telemetry.insert_turn(
                        match_id=turn_record["match_id"],
                        turn=turn_record["turn"],
                        step_idx=turn_record["step_idx"],
                        phase=turn_record["phase"],
                        board_snapshot=turn_record["board_snapshot"],
                        legal_actions=turn_record["legal_actions"],
                        think_text=turn_record["think_text"],
                        chosen_action_id=turn_record["chosen_action_id"],
                        chosen_action_label=turn_record["chosen_action_label"],
                        action_probs=turn_record["action_probs"],
                        combat_hp_delta=0,
                        step_reward=0.0,
                        latency_ms=turn_record["latency_ms"],
                        policy_version=turn_record["policy_version"],
                    )
                    turn_record["_persisted"] = True

            final_state = self._hud_to_visual_state(
                match_id, last_hud, visual_turn, placement=observed_placement
            )
            step_rewards, step_info = reward_oracle.compute_visual_rewards(
                vis_huds,
                vis_actions,
                vis_rids,
                turns=vis_turns,
                state_changed=vis_changed,
                action_valid=vis_valid,
                placement=observed_placement,
            )
            term_val = (
                placement_reward(observed_placement)
                if observed_placement is not None
                else (sum(step_rewards.values()) / max(1, len(step_rewards)))
            )
            step_proc = [
                float(step_info.get(rid, {}).get("process_reward", 0.0))
                for rid in vis_rids
            ]
            step_rewards, step_info = blend_jepa_gae_rewards(
                step_rewards,
                vis_rids,
                sys2_values,
                terminal_reward=term_val,
                step_process_rewards=step_proc,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                jepa_gae_weight=self.jepa_gae_weight,
                base_info=step_info,
                extra_telemetry=self._dual_telemetry.summary(),
            )
            td_errs = [
                float(step_info[rid]["jepa_td_err"])
                for rid in vis_rids
                if rid in step_info and "jepa_td_err" in step_info[rid]
            ]
            if td_errs:
                self._dual_telemetry.record_td_errors(td_errs)
                final_telem = self._dual_telemetry.summary()
                for rid in vis_rids:
                    if rid in step_info:
                        step_info[rid]["jepa_td_err"] = final_telem["jepa_td_err"]
                        step_info[rid]["jepa_v_mean"] = final_telem["jepa_v_mean"]
            self.last_dual_telemetry = self._dual_telemetry.summary()
            logger.info(
                "[dual-vision] telemetry match=%s sys1=%d sys2=%d "
                "sys1_ratio=%.3f sys1_p50=%.1fms sys1_p95=%.1fms "
                "max_apm=%d jepa_v=%.4f td_err=%.4f",
                match_id,
                int(self.last_dual_telemetry.get("sys1_actions", 0)),
                int(self.last_dual_telemetry.get("sys2_calls", 0)),
                float(self.last_dual_telemetry.get("sys1_ratio", 0.0)),
                float(self.last_dual_telemetry.get("sys1_latency_ms_p50", 0.0)),
                float(self.last_dual_telemetry.get("sys1_latency_ms_p95", 0.0)),
                int(self.last_dual_telemetry.get("max_turn_apm", 0)),
                float(self.last_dual_telemetry.get("jepa_v_mean", 0.0)),
                float(self.last_dual_telemetry.get("jepa_td_err", 0.0)),
            )
            return await self._finalize_dual_vision_match(
                match_id=match_id,
                started_at=started_at,
                final_state=final_state,
                steps=steps,
                turn_records=turn_records,
                step_rewards=step_rewards,
                step_info=step_info,
                turn_combat_deltas=turn_combat_deltas,
                active_rule_ids=active_rule_ids,
                skip_match_upsert_if_empty=(not registered),
                mmr_before_override=match_mmr_before,
                mmr_after_override=match_mmr_after,
            )
        finally:
            if started_controller and controller is not None:
                await controller.stop()

    async def _finalize_dual_vision_match(
        self,
        *,
        match_id: str,
        started_at: str,
        final_state: BattlegroundsState,
        steps: list[StepOutcome],
        turn_records: list[dict[str, Any]],
        step_rewards: dict[str, float],
        step_info: dict[str, dict[str, float]],
        turn_combat_deltas: dict[int, int],
        active_rule_ids: list[str],
        skip_match_upsert_if_empty: bool = False,
        mmr_before_override: int | None = None,
        mmr_after_override: int | None = None,
    ) -> dict[str, float]:
        ended_at = _utc_now()
        total_reward = (
            placement_reward(final_state.placement)
            if final_state.placement is not None
            else (sum(step_rewards.values()) / max(1, len(step_rewards)))
        )
        hero_name = final_state.hero.name if final_state.hero else "Visual Hero"
        hero_card_id = final_state.hero.card_id if final_state.hero else "VISUAL_HERO"
        archetype = "PureVision"

        if self.dataset_recorder is not None and (
            steps or self.dataset_recorder.has_live_match(match_id)
        ):
            turn_rewards = {
                outcome.step_idx: float(step_rewards.get(outcome.response_id, 0.0))
                for outcome in steps
            }
            self.dataset_recorder.finalize_match(
                match_id=match_id,
                started_at=started_at,
                ended_at=ended_at,
                hero=hero_name,
                placement=final_state.placement,
                final_turn=final_state.turn,
                final_reward=total_reward,
                turn_rewards=turn_rewards,
                policy_version=self.policy_version,
                adapter_path=self.adapter_path or None,
            )

        resolved_mmr_before = (
            mmr_before_override if mmr_before_override is not None else self.current_mmr
        )
        resolved_mmr_after = mmr_after_override
        if resolved_mmr_after is not None:
            self.current_mmr = int(resolved_mmr_after)

        match_persisted = bool(steps) and not (skip_match_upsert_if_empty and not steps)
        if self.telemetry is not None:
            for outcome, rec in zip(steps, turn_records):
                delta = turn_combat_deltas.get(outcome.turn, 0)
                reward_val = step_rewards.get(outcome.response_id, 0.0)
                if rec.get("_persisted"):
                    await self.telemetry.update_turn_reward(
                        match_id=rec["match_id"],
                        turn=rec["turn"],
                        step_idx=rec["step_idx"],
                        combat_hp_delta=delta,
                        step_reward=reward_val,
                    )
            if match_persisted and match_id not in self._finalized_match_ids:
                await self.telemetry.upsert_match(
                    match_id=match_id,
                    started_at=started_at,
                    ended_at=ended_at,
                    hero_name=hero_name,
                    hero_card_id=hero_card_id,
                    placement=final_state.placement,
                    mmr_before=resolved_mmr_before,
                    mmr_after=resolved_mmr_after,
                    turns_played=final_state.turn,
                    total_reward=total_reward,
                    policy_version=self.policy_version,
                    archetype_tag=archetype,
                    is_milestone=(final_state.placement == 1),
                    milestone_note=(
                        "1st place victory" if final_state.placement == 1 else None
                    ),
                )
        if match_persisted:
            self._finalized_match_ids.add(match_id)
        if match_persisted and resolved_mmr_after is None:
            self._pending_mmr_match_id = match_id
            self._pending_mmr_before = resolved_mmr_before
        elif resolved_mmr_after is not None:
            self._pending_mmr_match_id = None
            self._pending_mmr_before = None
        if (
            self.playbook is not None
            and final_state.placement is not None
            and active_rule_ids
        ):
            updated_rules = self.playbook.record_match_outcome(
                active_rule_ids, placement=final_state.placement
            )
            if self.telemetry is not None:
                for rule in updated_rules:
                    await self.telemetry.upsert_playbook_rule(rule.to_supabase_row())

        if self.telemetry is not None:
            controller = self._active_controller if self.duplex_enabled else None
            final_board = self._attach_duplex_snapshot(
                final_state.snapshot(),
                controller=controller,
                visual_mode="visual",
                last_think=(
                    self._last_think
                    or (controller.last_think if controller is not None else "")
                ),
            )
            await self.telemetry.upsert_agent_status(
                phase="matching",
                is_live=True,
                stream_youtube_id=self.stream_youtube_id,
                mmr=self.current_mmr,
                policy_version=self.policy_version,
                training_step=self.training_step,
                uptime_seconds=time.monotonic() - self._start_monotonic,
                executor_mode=self.executor.mode,
                current_match_id=None,
                current_board=final_board,
            )

        self.last_match_summary = MatchSummary(
            match_id=match_id,
            started_at=started_at,
            ended_at=ended_at,
            hero_name=hero_name,
            hero_card_id=hero_card_id,
            placement=final_state.placement,
            turns_played=final_state.turn,
            total_reward=total_reward,
            policy_version=self.policy_version,
            archetype_tag=archetype,
            response_ids=[s.response_id for s in steps],
            step_turns=[s.turn for s in steps],
            step_rewards=step_rewards,
            step_info=step_info,
            step_state_changed=[bool(s.state_changed) for s in steps],
            step_action_valid=[not bool(s.invalid_action) for s in steps],
        )
        return step_rewards

    async def _finalize_match(
        self,
        *,
        match_id: str,
        started_at: str,
        final_state: BattlegroundsState,
        steps: list[StepOutcome],
        turn_records: list[dict[str, Any]],
        turn_combat_deltas: dict[int, int],
        active_rule_ids: list[str],
        skip_match_upsert_if_empty: bool = False,
        mmr_before_override: int | None = None,
        mmr_after_override: int | None = None,
    ) -> dict[str, float]:
        ended_at = _utc_now()
        final_metrics = extract_board_metrics(final_state)
        step_rewards, step_breakdowns = compute_step_rewards_with_breakdown(
            steps,
            final_state.placement,
            gamma=self.gamma,
            process_reward_weight=self.process_reward_weight,
            turn_combat_deltas=turn_combat_deltas,
            final_effective_hp=final_metrics["effective_hp"],
            final_board_stats=final_metrics["board_stats"],
            final_tavern_tier=final_metrics["tavern_tier"],
        )
        step_info = {rid: bd.to_info() for rid, bd in step_breakdowns.items()}
        total_reward = (
            placement_reward(final_state.placement)
            if final_state.placement is not None
            else (sum(step_rewards.values()) / max(1, len(step_rewards)))
        )

        hero_name = final_state.hero.name if final_state.hero else "Unknown"
        hero_card_id = final_state.hero.card_id if final_state.hero else ""
        archetype = infer_archetype_tag(final_state)

        if self.dataset_recorder is not None and (
            steps or self.dataset_recorder.has_live_match(match_id)
        ):
            turn_rewards = {
                outcome.step_idx: float(step_rewards.get(outcome.response_id, 0.0))
                for outcome in steps
            }
            self.dataset_recorder.finalize_match(
                match_id=match_id,
                started_at=started_at,
                ended_at=ended_at,
                hero=hero_name,
                placement=final_state.placement,
                final_turn=final_state.turn,
                final_reward=total_reward,
                turn_rewards=turn_rewards,
                policy_version=self.policy_version,
                adapter_path=self.adapter_path or None,
            )

        resolved_mmr_before = (
            mmr_before_override
            if mmr_before_override is not None
            else (
                final_state.mmr_before
                if final_state.mmr_before is not None
                else self.current_mmr
            )
        )
        resolved_mmr_after = (
            mmr_after_override
            if mmr_after_override is not None
            else final_state.mmr_after
        )
        if resolved_mmr_after is not None:
            self.current_mmr = int(resolved_mmr_after)

        match_persisted = not (
            skip_match_upsert_if_empty and not steps and final_state.turn == 0
        )
        if self.telemetry is not None:
            for outcome, rec in zip(steps, turn_records):
                delta = turn_combat_deltas.get(outcome.turn, 0)
                reward_val = step_rewards.get(outcome.response_id, 0.0)
                if rec.get("_persisted"):
                    await self.telemetry.update_turn_reward(
                        match_id=rec["match_id"],
                        turn=rec["turn"],
                        step_idx=rec["step_idx"],
                        combat_hp_delta=delta,
                        step_reward=reward_val,
                    )
                else:
                    await self.telemetry.insert_turn(
                        match_id=rec["match_id"],
                        turn=rec["turn"],
                        step_idx=rec["step_idx"],
                        phase=rec["phase"],
                        board_snapshot=rec["board_snapshot"],
                        legal_actions=rec["legal_actions"],
                        think_text=rec["think_text"],
                        chosen_action_id=rec["chosen_action_id"],
                        chosen_action_label=rec["chosen_action_label"],
                        action_probs=rec["action_probs"],
                        combat_hp_delta=delta,
                        step_reward=reward_val,
                        latency_ms=rec["latency_ms"],
                        policy_version=rec["policy_version"],
                    )
            if match_persisted:
                await self.telemetry.upsert_match(
                    match_id=match_id,
                    started_at=started_at,
                    ended_at=ended_at,
                    hero_name=hero_name,
                    hero_card_id=hero_card_id,
                    placement=final_state.placement,
                    mmr_before=resolved_mmr_before,
                    mmr_after=resolved_mmr_after,
                    turns_played=final_state.turn,
                    total_reward=total_reward,
                    policy_version=self.policy_version,
                    archetype_tag=archetype,
                    is_milestone=(final_state.placement == 1),
                    milestone_note=(
                        "1st place victory" if final_state.placement == 1 else None
                    ),
                )
        if match_persisted:
            self._finalized_match_ids.add(match_id)
        if match_persisted and resolved_mmr_after is None:
            self._pending_mmr_match_id = match_id
            self._pending_mmr_before = resolved_mmr_before
        elif resolved_mmr_after is not None:
            self._pending_mmr_match_id = None
            self._pending_mmr_before = None
        logger.info(
            "Match finalized: match_id=%s hero=%s placement=%s turns=%d "
            "steps=%d total_reward=%.3f",
            match_id,
            hero_name,
            final_state.placement,
            final_state.turn,
            len(steps),
            total_reward,
        )

        if (
            self.playbook is not None
            and final_state.placement is not None
            and active_rule_ids
        ):
            updated_rules = self.playbook.record_match_outcome(
                active_rule_ids, placement=final_state.placement
            )
            if self.telemetry is not None:
                for rule in updated_rules:
                    await self.telemetry.upsert_playbook_rule(rule.to_supabase_row())

        if self.telemetry is not None:
            controller = self._active_controller if self.duplex_enabled else None
            final_board = self._attach_duplex_snapshot(
                final_state.snapshot(),
                controller=controller,
                visual_mode="hybrid",
                last_think=(
                    self._last_think
                    or (controller.last_think if controller is not None else "")
                ),
            )
            await self.telemetry.upsert_agent_status(
                phase="matching",
                is_live=True,
                stream_youtube_id=self.stream_youtube_id,
                mmr=self.current_mmr,
                policy_version=self.policy_version,
                training_step=self.training_step,
                uptime_seconds=time.monotonic() - self._start_monotonic,
                executor_mode=self.executor.mode,
                current_match_id=None,
                current_board=final_board,
            )

        self.last_match_summary = MatchSummary(
            match_id=match_id,
            started_at=started_at,
            ended_at=ended_at,
            hero_name=hero_name,
            hero_card_id=hero_card_id,
            placement=final_state.placement,
            turns_played=final_state.turn,
            total_reward=total_reward,
            policy_version=self.policy_version,
            archetype_tag=archetype,
            response_ids=[s.response_id for s in steps],
            step_turns=[s.turn for s in steps],
            step_rewards=step_rewards,
            step_info=step_info,
            step_state_changed=[bool(s.state_changed) for s in steps],
            step_action_valid=[not bool(s.invalid_action) for s in steps],
        )
        return step_rewards
