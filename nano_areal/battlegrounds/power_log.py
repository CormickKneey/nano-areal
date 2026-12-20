"""Hearthstone Battlegrounds Power.log real-time tailer and state machine."""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from nano_areal.battlegrounds.cards import CardDatabase

Phase = Literal["lobby", "hero_select", "recruiting", "combat", "game_over"]

DEFAULT_MACOS_LOG_DIR = Path.home() / "Library" / "Logs" / "Hearthstone"
DEFAULT_POWER_LOG_DIRS: tuple[Path, ...] = (
    DEFAULT_MACOS_LOG_DIR,
    Path("/Volumes/workspace/Hearthstone/Logs"),
    Path("/Volumes/workspace/Game/Hearthstone/Logs"),
)

# Standard Hearthstone Battlegrounds initial upgrade costs per target tavern tier
DEFAULT_UPGRADE_COSTS: dict[int, int] = {
    1: 5,  # T1 -> T2
    2: 7,  # T2 -> T3
    3: 8,  # T3 -> T4
    4: 10,  # T4 -> T5
    5: 10,  # T5 -> T6
    6: 0,
}

# Keyword tags recognized on Battlegrounds minions
KEYWORD_TAGS: tuple[tuple[str, str], ...] = (
    ("TAUNT", "Taunt"),
    ("DIVINE_SHIELD", "Divine Shield"),
    ("VENOMOUS", "Venomous"),
    ("POISONOUS", "Poisonous"),
    ("REBORN", "Reborn"),
    ("WINDFURY", "Windfury"),
    ("MEGA_WINDFURY", "Mega-Windfury"),
    ("STEALTH", "Stealth"),
    ("CLEAVE", "Cleave"),
    ("AVENGE", "Avenge"),
    ("DEATHRATTLE", "Deathrattle"),
    ("BATTLECRY", "Battlecry"),
    ("MAGNETIC", "Magnetic"),
)

# Hearthstone race enum values (numeric or string)
RACE_MAP: dict[str, str] = {
    "14": "Murloc",
    "15": "Demon",
    "17": "Mech",
    "18": "Elemental",
    "20": "Beast",
    "21": "Totem",
    "23": "Pirate",
    "24": "Dragon",
    "26": "All",
    "43": "Quilboar",
    "92": "Naga",
    "11": "Undead",
    "MURLOC": "Murloc",
    "DEMON": "Demon",
    "MECHANICAL": "Mech",
    "MECH": "Mech",
    "ELEMENTAL": "Elemental",
    "PET": "Beast",
    "BEAST": "Beast",
    "PIRATE": "Pirate",
    "DRAGON": "Dragon",
    "ALL": "All",
    "QUILBOAR": "Quilboar",
    "NAGA": "Naga",
    "UNDEAD": "Undead",
}

_CARDTYPE_MAP: dict[str, str] = {
    "1": "GAME",
    "2": "PLAYER",
    "3": "HERO",
    "4": "MINION",
    "5": "SPELL",
    "6": "ENCHANTMENT",
    "7": "WEAPON",
    "10": "HERO_POWER",
    "12": "GAME_MODE_BUTTON",
}

_ZONE_MAP: dict[str, str] = {
    "1": "PLAY",
    "2": "DECK",
    "3": "HAND",
    "4": "GRAVEYARD",
    "5": "REMOVEDFROMGAME",
    "6": "SETASIDE",
    "7": "SECRET",
}

# Regex patterns for Power.log lines
_POWER_PREFIX_RE = re.compile(
    r"^(?:[A-Z]\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?\s+)?(?P<source>[A-Za-z0-9_.]+)\(\)\s*-\s*(?P<body>.*)$"
)
_TAG_LINE_RE = re.compile(r"^tag=(?P<tag>\S+)\s+value=(?P<value>.*)$")
_GAME_ENTITY_RE = re.compile(r"^GameEntity\s+EntityID=(?P<id>\d+)")
_PLAYER_ENTITY_RE = re.compile(
    r"^Player\s+EntityID=(?P<id>\d+)\s+PlayerID=(?P<player_id>\d+)"
)
_PLAYER_NAME_RE = re.compile(
    r"^PlayerID=(?P<player_id>\d+),\s*PlayerName=(?P<name>.+)$"
)
_FULL_ENTITY_CREATE_RE = re.compile(
    r"^FULL_ENTITY\s*-\s*Creating\s+ID=(?P<id>\d+)\s+CardID=(?P<card_id>\S*)"
)
_FULL_ENTITY_UPDATE_RE = re.compile(
    r"^FULL_ENTITY\s*-\s*Updating\s+(?P<entity>\[.+\]|\S+)\s+CardID=(?P<card_id>\S*)"
)
_SHOW_ENTITY_RE = re.compile(
    r"^SHOW_ENTITY\s*-\s*Updating\s+Entity=(?P<entity>\[.+\]|\S+)\s+CardID=(?P<card_id>\S*)"
)
_CHANGE_ENTITY_RE = re.compile(
    r"^CHANGE_ENTITY\s*-\s*Updating\s+Entity=(?P<entity>\[.+\]|\S+)\s+CardID=(?P<card_id>\S*)"
)
_HIDE_ENTITY_RE = re.compile(
    r"^HIDE_ENTITY\s*-\s*Entity=(?P<entity>\[.+\]|\S+)\s+tag=(?P<tag>\S+)\s+value=(?P<value>\S+)"
)
_TAG_CHANGE_RE = re.compile(
    r"^TAG_CHANGE\s+Entity=(?P<entity>\[.+\]|.+?)\s+tag=(?P<tag>\S+)\s+value=(?P<value>\S+)"
)
_BLOCK_START_RE = re.compile(
    r"^BLOCK_START\s+BlockType=(?P<block_type>\S+)\s+Entity=(?P<entity>\[.+\]|\S+)"
)
_CHOICE_HEADER_RE = re.compile(
    r"^id=(?P<choice_id>\d+)\s+Player=(?P<player>.+?)\s+.*ChoiceType=(?P<choice_type>\S+)"
)
_CHOICE_SOURCE_RE = re.compile(r"^Source=(?P<entity>\[.+\]|\S+)")
_CHOICE_ENTITY_RE = re.compile(r"^Entities\[(?P<idx>\d+)\]=(?P<entity>\[.+\]|\S+)")
_ENTITIES_CHOSEN_HEADER_RE = re.compile(
    r"^id=(?P<choice_id>\d+)\s+Player=(?P<player>.+?)\s+EntitiesCount=(?P<count>\d+)"
)
_SEND_CHOICES_RE = re.compile(r"^id=(?P<choice_id>\d+)\s+ChoiceType=")


def _as_int(value: str | None, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _as_bool(value: str | None) -> bool:
    if value is None:
        return False
    return value in ("1", "true", "True", "TRUE")


def _parse_entity_spec(spec: str) -> dict[str, str]:
    """Parse a bracketed entity spec like `[entityName=Alleycat id=71 ...]`."""
    spec = spec.strip()
    if spec.isdigit():
        return {"id": spec}
    if not (spec.startswith("[") and spec.endswith("]")):
        return {"raw": spec}
    inner = spec[1:-1]
    result: dict[str, str] = {}
    id_match = re.search(r"\bid=(\d+)", inner)
    if id_match:
        result["id"] = id_match.group(1)
    card_match = re.search(r"\bcardId=([^\s\]]*)", inner)
    if card_match:
        result["cardId"] = card_match.group(1)
    zone_match = re.search(r"\bzone=([^\s\]]+)", inner)
    if zone_match:
        result["zone"] = zone_match.group(1)
    pos_match = re.search(r"\bzonePos=(\d+)", inner)
    if pos_match:
        result["zonePos"] = pos_match.group(1)
    player_match = re.search(r"\bplayer=(\d+)", inner)
    if player_match:
        result["player"] = player_match.group(1)
    name_match = re.search(r"entityName=(.+?)\s+id=\d+", inner)
    if name_match:
        result["entityName"] = name_match.group(1).strip()
    return result


@dataclass
class EntityState:
    """Mutable state of a single Hearthstone Power.log entity."""

    entity_id: int
    card_id: str = ""
    name: str = ""
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def controller(self) -> int:
        return _as_int(self.tags.get("CONTROLLER"), 0)

    @property
    def zone(self) -> str:
        raw = self.tags.get("ZONE", "")
        return _ZONE_MAP.get(raw, raw)

    @property
    def zone_position(self) -> int:
        return _as_int(self.tags.get("ZONE_POSITION"), 0)

    @property
    def card_type(self) -> str:
        raw = self.tags.get("CARDTYPE", "")
        return _CARDTYPE_MAP.get(raw, raw)

    @property
    def atk(self) -> int:
        return _as_int(self.tags.get("ATK"), 0)

    @property
    def max_health(self) -> int:
        return _as_int(self.tags.get("HEALTH"), 0)

    @property
    def damage(self) -> int:
        return _as_int(self.tags.get("DAMAGE"), 0)

    @property
    def health(self) -> int:
        return self.max_health - self.damage

    @property
    def armor(self) -> int:
        return _as_int(self.tags.get("ARMOR"), 0)

    @property
    def cost(self) -> int:
        return _as_int(self.tags.get("COST"), 0)

    @property
    def tech_level(self) -> int:
        return _as_int(self.tags.get("TECH_LEVEL"), 0)

    @property
    def frozen(self) -> bool:
        return _as_bool(self.tags.get("FROZEN"))

    @property
    def golden(self) -> bool:
        return _as_bool(self.tags.get("PREMIUM"))

    @property
    def exhausted(self) -> bool:
        return _as_bool(self.tags.get("EXHAUSTED"))

    @property
    def minion_type(self) -> str:
        raw = self.tags.get("CARDRACE", "")
        if not raw:
            return ""
        return RACE_MAP.get(raw.upper(), raw.title())

    def keywords(self) -> list[str]:
        return [label for tag, label in KEYWORD_TAGS if _as_bool(self.tags.get(tag))]


@dataclass
class HeroState:
    entity_id: int
    card_id: str
    name: str
    health: int
    max_health: int
    armor: int = 0
    damage: int = 0
    hero_power_id: int | None = None
    hero_power_card_id: str = ""
    hero_power_name: str = ""
    hero_power_cost: int = 0
    hero_power_exhausted: bool = False
    hero_power_passive: bool = False

    @property
    def effective_hp(self) -> int:
        return max(0, self.health) + max(0, self.armor)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "card_id": self.card_id,
            "name": self.name,
            "health": self.health,
            "max_health": self.max_health,
            "armor": self.armor,
            "damage": self.damage,
            "effective_hp": self.effective_hp,
            "hero_power_name": self.hero_power_name,
            "hero_power_cost": self.hero_power_cost,
            "hero_power_exhausted": self.hero_power_exhausted,
        }


@dataclass
class MinionState:
    entity_id: int
    card_id: str
    name: str
    position: int
    atk: int
    health: int
    max_health: int
    cost: int = 3
    tech_level: int = 1
    minion_type: str = ""
    keywords: list[str] = field(default_factory=list)
    frozen: bool = False
    golden: bool = False
    card_type: str = "MINION"

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "card_id": self.card_id,
            "name": self.name,
            "position": self.position,
            "atk": self.atk,
            "health": self.health,
            "cost": self.cost,
            "tech_level": self.tech_level,
            "minion_type": self.minion_type,
            "keywords": list(self.keywords),
            "frozen": self.frozen,
            "golden": self.golden,
            "card_type": self.card_type,
        }


@dataclass
class HandCardState:
    entity_id: int
    card_id: str
    name: str
    position: int
    card_type: str = "MINION"
    cost: int = 0
    atk: int = 0
    health: int = 0
    minion_type: str = ""
    keywords: list[str] = field(default_factory=list)
    needs_target: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "card_id": self.card_id,
            "name": self.name,
            "position": self.position,
            "card_type": self.card_type,
            "cost": self.cost,
            "atk": self.atk,
            "health": self.health,
            "minion_type": self.minion_type,
            "keywords": list(self.keywords),
            "needs_target": self.needs_target,
        }


@dataclass
class DiscoverOption:
    entity_id: int
    card_id: str
    name: str
    index: int
    card_type: str = "MINION"
    atk: int = 0
    health: int = 0
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "card_id": self.card_id,
            "name": self.name,
            "index": self.index,
            "card_type": self.card_type,
            "atk": self.atk,
            "health": self.health,
            "text": self.text,
        }


@dataclass
class TimewarpedOffer:
    """One card offered inside the Special/Timewarped Tavern (BG34 BlackMarket)."""

    entity_id: int
    card_id: str
    name: str
    index: int
    card_type: str = "MINION"
    cost: int = 1
    atk: int = 0
    health: int = 0
    tech_level: int = 1
    minion_type: str = ""
    keywords: list[str] = field(default_factory=list)
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "card_id": self.card_id,
            "name": self.name,
            "index": self.index,
            "card_type": self.card_type,
            "cost": self.cost,
            "atk": self.atk,
            "health": self.health,
            "tech_level": self.tech_level,
            "minion_type": self.minion_type,
            "keywords": list(self.keywords),
            "text": self.text,
        }


@dataclass
class BattlegroundsState:
    """Structured snapshot of a Hearthstone Battlegrounds match."""

    game_id: str = field(default_factory=lambda: f"bg-{uuid.uuid4().hex[:12]}")
    turn: int = 0
    phase: Phase = "lobby"
    local_player_id: int = 1
    bob_player_id: int = 2
    hero: HeroState | None = None
    gold: int = 0
    max_gold: int = 0
    tavern_tier: int = 1
    upgrade_cost: int = 5
    refresh_cost: int = 1
    board: list[MinionState] = field(default_factory=list)
    hand: list[HandCardState] = field(default_factory=list)
    shop: list[MinionState] = field(default_factory=list)
    discover_options: list[DiscoverOption] = field(default_factory=list)
    is_timewarped_shop: bool = False
    timewarped_cards: list[TimewarpedOffer] = field(default_factory=list)
    chronum_left: int = 0
    chronum_max: int = 0
    shop_frozen: bool = False
    last_combat_hp_delta: int = 0
    last_player_damage_taken: int = 0
    last_opponent_damage_dealt: int = 0
    placement: int | None = None
    mmr_before: int | None = None
    mmr_after: int | None = None

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable board snapshot matching Supabase schema."""
        return {
            "game_id": self.game_id,
            "turn": self.turn,
            "phase": self.phase,
            "hero": self.hero.to_dict() if self.hero else None,
            "gold": self.gold,
            "max_gold": self.max_gold,
            "tavern_tier": self.tavern_tier,
            "upgrade_cost": self.upgrade_cost,
            "refresh_cost": self.refresh_cost,
            "shop_frozen": self.shop_frozen,
            "board": [m.to_dict() for m in self.board],
            "hand": [c.to_dict() for c in self.hand],
            "shop": [s.to_dict() for s in self.shop],
            "discover_options": [d.to_dict() for d in self.discover_options],
            "is_timewarped_shop": self.is_timewarped_shop,
            "timewarped_cards": [c.to_dict() for c in self.timewarped_cards],
            "chronum_left": self.chronum_left,
            "chronum_max": self.chronum_max,
            "last_combat_hp_delta": self.last_combat_hp_delta,
            "placement": self.placement,
        }


@dataclass(frozen=True)
class LogEvent:
    """High-level event emitted by PowerLogParser on meaningful transitions."""

    kind: Literal[
        "game_started",
        "phase_changed",
        "turn_started",
        "combat_ended",
        "discover_opened",
        "discover_closed",
        "game_over",
    ]
    turn: int
    phase: Phase
    detail: dict[str, Any] = field(default_factory=dict)


def _mtime_sort_key(path: Path) -> tuple[float, str]:
    try:
        return (path.stat().st_mtime, str(path))
    except OSError:
        return (-1.0, str(path))


def _collect_power_logs(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if not target.exists():
        return []
    candidates: list[Path] = []
    direct = target / "Power.log"
    if direct.is_file():
        candidates.append(direct)
    try:
        for child in target.iterdir():
            if child.is_dir():
                log_file = child / "Power.log"
                if log_file.is_file():
                    candidates.append(log_file)
    except OSError:
        return candidates
    return candidates


def discover_default_power_log(
    search_dirs: Sequence[Path | str] | None = None,
) -> Path | None:
    """Locate the newest Hearthstone Power.log across default macOS log directories.

    Searches `~/Library/Logs/Hearthstone`, `/Volumes/workspace/Hearthstone/Logs`,
    and `/Volumes/workspace/Game/Hearthstone/Logs` (or custom `search_dirs`),
    picking the most recently modified `Power.log` across all existing directories.
    """
    dirs = (
        [Path(d).expanduser() for d in search_dirs]
        if search_dirs is not None
        else [Path(d).expanduser() for d in DEFAULT_POWER_LOG_DIRS]
    )
    candidates: list[Path] = []
    seen: set[Path] = set()
    for base in dirs:
        for log_file in _collect_power_logs(base):
            if log_file not in seen:
                seen.add(log_file)
                candidates.append(log_file)
    if not candidates:
        return None
    # Prefer the most recently modified Power.log (path tie-breaker).
    candidates.sort(key=_mtime_sort_key, reverse=True)
    return candidates[0]


def discover_latest_power_log(path: Path | str | None = None) -> Path | None:
    """Locate the latest Hearthstone Power.log file.

    Supports:
    - `None`: searches all default macOS log directories via
      `discover_default_power_log()`.
    - An explicit path to a `Power.log` file.
    - A directory containing `Power.log` directly.
    - A Hearthstone Logs directory (local `~/Library/Logs/Hearthstone/` or a
      VirtioFS VM shared folder) containing timestamped `Hearthstone_*` subdirs.
    """
    if path is None:
        return discover_default_power_log()
    target = Path(path).expanduser()
    candidates = _collect_power_logs(target)
    if not candidates:
        return None
    # Prefer the most recently modified Power.log (path tie-breaker).
    candidates.sort(key=_mtime_sort_key, reverse=True)
    return candidates[0]


class PowerLogParser:
    """Incremental parser turning Power.log lines into BattlegroundsState."""

    def __init__(
        self,
        card_db: CardDatabase | None = None,
        local_player_name: str | None = None,
    ):
        self.card_db = card_db or CardDatabase()
        self.local_player_name = local_player_name
        self._remembered_local_battletag: str | None = local_player_name
        self._reset_game()

    def _reset_game(self) -> None:
        self.entities: dict[int, EntityState] = {}
        self.game_entity_id: int | None = None
        self.player_entities: dict[int, int] = {}  # player_id -> entity_id
        self.player_names: dict[int, str] = {}  # player_id -> player_name
        self.name_to_entity_id: dict[str, int] = {}
        self.local_player_id: int = 1
        self.bob_player_id: int = 2
        self._current_entity_id: int | None = None
        self._in_choice_block: bool = False
        self._in_choice_source_is_timewarped: bool = False
        self._in_chosen_block: bool = False
        self._pending_choice_ids: list[int] = []
        self._alt_tavern_active: bool = False
        self._timewarped_choice_ids: list[int] = []
        self._client_combat_animating: bool = False
        self._choice_waiting_for_ui: bool = False
        self._block_stack: list[tuple[str, int | None]] = []

        self._game_id = f"bg-{uuid.uuid4().hex[:12]}"
        self._phase: Phase = "lobby"
        self._turn: int = 0
        self._raw_turn: int = 0
        self._in_combat: bool = False
        self._pre_combat_player_hp: int | None = None
        self._pre_combat_opp_hp: int | None = None
        self._combat_player_damage: int = 0
        self._combat_opp_damage: int = 0
        self._last_combat_hp_delta: int = 0
        self._last_player_damage_taken: int = 0
        self._last_opponent_damage_dealt: int = 0
        self._placement: int | None = None

    @property
    def client_combat_animating(self) -> bool:
        return self._client_combat_animating

    @property
    def choice_waiting_for_ui(self) -> bool:
        return self._choice_waiting_for_ui

    @property
    def is_ui_transitioning(self) -> bool:
        return self._client_combat_animating or self._choice_waiting_for_ui

    def clear_ui_transition_wait(self) -> None:
        self._client_combat_animating = False
        self._choice_waiting_for_ui = False

    def _clear_timewarped_shop(self) -> None:
        self._alt_tavern_active = False
        self._timewarped_choice_ids = []
        self._in_choice_source_is_timewarped = False

    def feed_lines(self, lines: list[str] | tuple[str, ...]) -> list[LogEvent]:
        events: list[LogEvent] = []
        for line in lines:
            events.extend(self.feed_line(line))
        return events

    def feed_line(self, raw_line: str) -> list[LogEvent]:
        """Parse one line of Power.log and return any triggered LogEvents."""
        line = raw_line.rstrip("\r\n")
        if not line.strip():
            return []

        source = "GameState.DebugPrintPower"
        body = line
        m = _POWER_PREFIX_RE.match(line)
        if m:
            source = m.group("source")
            body = m.group("body")
            # PowerTaskList reflects client-side animation playback. We ignore
            # state mutations here (GameState is authoritative), but track the
            # client combat-animation boundaries so live play does not click
            # blindly while combat animations or the Recruiting banner play.
            if source.startswith("PowerTaskList"):
                self._handle_tasklist_sync(body.strip())
                return []
            if source.startswith("ChoiceCardMgr."):
                self._handle_choice_card_mgr(source, body.strip())
                return []
            if source.startswith("PowerProcessor."):
                return []

        stripped = body.strip()
        if not stripped:
            return []

        if not source.endswith("DebugPrintEntitiesChosen"):
            self._in_chosen_block = False

        if source.endswith("DebugPrintGame"):
            self._handle_debug_print_game(stripped)
            return []

        if source.endswith("DebugPrintEntityChoices"):
            return self._handle_entity_choices(stripped)

        if source.endswith("DebugPrintEntitiesChosen"):
            return self._handle_entities_chosen(stripped)

        if source.endswith(("SendChoices", "DebugPrintChoices")):
            return self._handle_choices_resolved(stripped)

        # Default: GameState.DebugPrintPower (or raw fixture lines)
        return self._handle_power_line(stripped)

    def _handle_tasklist_sync(self, stripped: str) -> None:
        m = _TAG_CHANGE_RE.match(stripped)
        if not m:
            return
        if m.group("entity").strip() != "GameEntity":
            return
        tag = m.group("tag")
        val = m.group("value").strip()
        if (tag == "BOARD_VISUAL_STATE" and val == "2") or (
            tag == "BACON_IN_COMBAT_PHASE" and val == "1"
        ):
            self._client_combat_animating = True
        elif (tag == "BACON_IN_COMBAT_PHASE" and val == "0") or (
            tag == "BOARD_VISUAL_STATE" and val == "1"
        ):
            self._client_combat_animating = False
        elif tag == "STATE" and val == "COMPLETE":
            self._client_combat_animating = False
            self._choice_waiting_for_ui = False

    def _handle_choice_card_mgr(self, source: str, stripped: str) -> None:
        if source.endswith("WaitThenShowChoices"):
            if "WAIT" in stripped:
                self._choice_waiting_for_ui = True
            elif "BEGIN" in stripped:
                self._choice_waiting_for_ui = False
                self._client_combat_animating = False
        elif source.endswith(("WaitThenHideChoicesFromPacket", "WaitThenHideChoices")):
            self._choice_waiting_for_ui = False

    def _register_player_alias(self, name: str) -> None:
        clean = name.strip()
        if not clean:
            return
        local_eid = self.player_entities.get(self.local_player_id)
        if local_eid is not None and "#" in clean:
            self.name_to_entity_id[clean] = local_eid
            self._remembered_local_battletag = clean

    @staticmethod
    def _is_timewarped_entity(ent: EntityState) -> bool:
        return (
            _as_bool(ent.tags.get("IS_A_SHOP_CHOICE_CARD"))
            or _as_bool(ent.tags.get("BACON_TIMEWARPED"))
            or _as_int(ent.tags.get("CARD_ALTERNATE_COST"), 0) > 0
            or "BG34_BlackMarket" in ent.card_id
        )

    def _handle_debug_print_game(self, stripped: str) -> None:
        m = _PLAYER_NAME_RE.match(stripped)
        if not m:
            return
        pid = int(m.group("player_id"))
        name = m.group("name").strip()
        self.player_names[pid] = name
        eid = self.player_entities.get(pid)
        if eid is not None:
            self.name_to_entity_id[name] = eid
        self._reconcile_player_roles()
        if pid == self.local_player_id and "#" in name:
            self._remembered_local_battletag = name

    def _handle_entity_choices(self, stripped: str) -> list[LogEvent]:
        m_hdr = _CHOICE_HEADER_RE.match(stripped)
        if m_hdr:
            self._register_player_alias(m_hdr.group("player"))
            self._in_choice_block = True
            self._in_choice_source_is_timewarped = self._alt_tavern_active
            if self._alt_tavern_active:
                self._timewarped_choice_ids = []
                self._pending_choice_ids = []
            else:
                self._pending_choice_ids = []
            return []

        m_src = _CHOICE_SOURCE_RE.match(stripped)
        if m_src and self._in_choice_block:
            spec = _parse_entity_spec(m_src.group("entity"))
            src_card_id = spec.get("cardId", "")
            src_name = spec.get("entityName", "")
            if (
                "BlackMarket" in src_card_id
                or "时空扭曲酒馆" in src_name
                or "Timewarped" in src_name
            ):
                self._in_choice_source_is_timewarped = True
                self._alt_tavern_active = True
                self._timewarped_choice_ids = []
                self._pending_choice_ids = []
            return []

        m = _CHOICE_ENTITY_RE.match(stripped)
        if m and self._in_choice_block:
            spec = _parse_entity_spec(m.group("entity"))
            eid = _as_int(spec.get("id"), 0)
            if eid:
                ent = self._get_or_create_entity(
                    eid, spec.get("cardId", ""), spec.get("entityName", "")
                )
                if spec.get("cardId"):
                    ent.card_id = spec["cardId"]
                if (
                    spec.get("entityName")
                    and "UNKNOWN ENTITY" not in spec["entityName"]
                ):
                    ent.name = spec["entityName"]

                if (
                    self._in_choice_source_is_timewarped
                    or self._alt_tavern_active
                    or self._is_timewarped_entity(ent)
                ):
                    self._in_choice_source_is_timewarped = True
                    self._alt_tavern_active = True
                    if self._pending_choice_ids:
                        for prev_id in self._pending_choice_ids:
                            if prev_id not in self._timewarped_choice_ids:
                                self._timewarped_choice_ids.append(prev_id)
                        self._pending_choice_ids = []
                    if eid not in self._timewarped_choice_ids:
                        self._timewarped_choice_ids.append(eid)
                    return []

                if eid not in self._pending_choice_ids:
                    self._pending_choice_ids.append(eid)
                # Detect hero select if options are HERO cards before turn 1
                if (
                    self._turn <= 1
                    and ent.card_type == "HERO"
                    and self._phase != "hero_select"
                ):
                    self._phase = "hero_select"
                    return [
                        LogEvent(
                            "phase_changed",
                            self._turn,
                            self._phase,
                            {"reason": "hero_select"},
                        )
                    ]
                if len(self._pending_choice_ids) == 1:
                    return [
                        LogEvent(
                            "discover_opened", self._turn, self._phase, {"count": 1}
                        )
                    ]
        return []

    def _handle_entities_chosen(self, stripped: str) -> list[LogEvent]:
        m_hdr = _ENTITIES_CHOSEN_HEADER_RE.match(stripped)
        if m_hdr:
            self._register_player_alias(m_hdr.group("player"))
            self._in_chosen_block = True
            self._in_choice_block = False
            if not self._alt_tavern_active:
                had_choices = bool(self._pending_choice_ids)
                self._pending_choice_ids = []
                if had_choices:
                    return [LogEvent("discover_closed", self._turn, self._phase)]
            return []

        m_ent = _CHOICE_ENTITY_RE.match(stripped)
        if m_ent and self._in_chosen_block:
            spec = _parse_entity_spec(m_ent.group("entity"))
            eid = _as_int(spec.get("id"), 0)
            if eid and eid in self._timewarped_choice_ids:
                self._timewarped_choice_ids = [
                    cid for cid in self._timewarped_choice_ids if cid != eid
                ]
        return []

    def _handle_choices_resolved(self, stripped: str) -> list[LogEvent]:
        if _SEND_CHOICES_RE.match(stripped) or "ChosenEntities" in stripped:
            self._in_choice_block = False
            if not self._alt_tavern_active:
                had_choices = bool(self._pending_choice_ids)
                self._pending_choice_ids = []
                if had_choices:
                    return [LogEvent("discover_closed", self._turn, self._phase)]
        return []

    def _handle_power_line(self, stripped: str) -> list[LogEvent]:
        events: list[LogEvent] = []

        if stripped == "CREATE_GAME":
            self._reset_game()
            self._phase = "lobby"
            events.append(
                LogEvent("game_started", 0, self._phase, {"game_id": self._game_id})
            )
            return events

        # Indented tag=X value=Y for the current entity header
        m_tag = _TAG_LINE_RE.match(stripped)
        if m_tag:
            if self._current_entity_id is not None:
                events.extend(
                    self._apply_tag(
                        self._current_entity_id,
                        m_tag.group("tag"),
                        m_tag.group("value").strip(),
                    )
                )
            return events

        # Any non-tag directive clears entity tag-continuation target until set below
        self._current_entity_id = None

        m = _GAME_ENTITY_RE.match(stripped)
        if m:
            eid = int(m.group("id"))
            self.game_entity_id = eid
            self._get_or_create_entity(eid, name="GameEntity")
            self.name_to_entity_id["GameEntity"] = eid
            self._current_entity_id = eid
            return events

        m = _PLAYER_ENTITY_RE.match(stripped)
        if m:
            eid = int(m.group("id"))
            pid = int(m.group("player_id"))
            self.player_entities[pid] = eid
            ent = self._get_or_create_entity(eid)
            ent.tags["PLAYER_ID"] = str(pid)
            ent.tags.setdefault("CONTROLLER", str(pid))
            self._current_entity_id = eid
            self._reconcile_player_roles()
            return events

        m = _FULL_ENTITY_CREATE_RE.match(stripped)
        if m:
            eid = int(m.group("id"))
            card_id = m.group("card_id").strip()
            ent = self._get_or_create_entity(eid, card_id=card_id)
            if card_id:
                ent.card_id = card_id
            self._current_entity_id = eid
            return events

        m = _FULL_ENTITY_UPDATE_RE.match(stripped)
        if m:
            eid = self._resolve_entity_ref(m.group("entity"))
            card_id = m.group("card_id").strip()
            if eid is not None:
                ent = self._get_or_create_entity(eid, card_id=card_id)
                if card_id:
                    ent.card_id = card_id
                self._current_entity_id = eid
            return events

        m = _SHOW_ENTITY_RE.match(stripped) or _CHANGE_ENTITY_RE.match(stripped)
        if m:
            eid = self._resolve_entity_ref(m.group("entity"))
            card_id = m.group("card_id").strip()
            if eid is not None:
                ent = self._get_or_create_entity(eid, card_id=card_id)
                if card_id:
                    ent.card_id = card_id
                self._current_entity_id = eid
            return events

        m = _HIDE_ENTITY_RE.match(stripped)
        if m:
            eid = self._resolve_entity_ref(m.group("entity"))
            if eid is not None:
                events.extend(
                    self._apply_tag(eid, m.group("tag"), m.group("value").strip())
                )
            return events

        m = _TAG_CHANGE_RE.match(stripped)
        if m:
            eid = self._resolve_entity_ref(m.group("entity"))
            if eid is not None:
                events.extend(
                    self._apply_tag(eid, m.group("tag"), m.group("value").strip())
                )
            return events

        m = _BLOCK_START_RE.match(stripped)
        if m:
            block_type = m.group("block_type")
            eid = self._resolve_entity_ref(m.group("entity"))
            self._block_stack.append((block_type, eid))
            if (
                block_type == "ATTACK"
                and not self._in_combat
                and self._phase != "game_over"
            ):
                events.extend(self._enter_combat())
            return events

        if stripped == "BLOCK_END":
            if self._block_stack:
                self._block_stack.pop()
            return events

        return events

    def _get_or_create_entity(
        self, entity_id: int, card_id: str = "", name: str = ""
    ) -> EntityState:
        ent = self.entities.get(entity_id)
        if ent is None:
            ent = EntityState(entity_id=entity_id, card_id=card_id, name=name)
            self.entities[entity_id] = ent
        else:
            if card_id:
                ent.card_id = card_id
            if name and "UNKNOWN ENTITY" not in name:
                ent.name = name
        return ent

    def _resolve_entity_ref(self, ref: str) -> int | None:
        spec = _parse_entity_spec(ref)
        if "id" in spec:
            eid = int(spec["id"])
            ent = self._get_or_create_entity(
                eid,
                card_id=spec.get("cardId", ""),
                name=spec.get("entityName", ""),
            )
            if "zone" in spec and "ZONE" not in ent.tags:
                ent.tags["ZONE"] = spec["zone"]
            if "zonePos" in spec and "ZONE_POSITION" not in ent.tags:
                ent.tags["ZONE_POSITION"] = spec["zonePos"]
            if "player" in spec and "CONTROLLER" not in ent.tags:
                ent.tags["CONTROLLER"] = spec["player"]
            return eid
        raw = spec.get("raw", ref).strip()
        if raw in self.name_to_entity_id:
            return self.name_to_entity_id[raw]
        for pid, pname in self.player_names.items():
            if pname == raw and pid in self.player_entities:
                return self.player_entities[pid]
        if raw == "GameEntity" and self.game_entity_id is not None:
            return self.game_entity_id
        # Mid-match reconnects in localized clients may emit PlayerName="你"
        # while TAG_CHANGE still addresses the BattleTag ("Name#1234") or Bob.
        if "#" in raw and self.local_player_id in self.player_entities:
            local_eid = self.player_entities[self.local_player_id]
            self.name_to_entity_id[raw] = local_eid
            self._remembered_local_battletag = raw
            return local_eid
        if (
            "鲍勃" in raw or "bartender" in raw.lower()
        ) and self.bob_player_id in self.player_entities:
            bob_eid = self.player_entities[self.bob_player_id]
            self.name_to_entity_id[raw] = bob_eid
            return bob_eid
        return None

    def _reconcile_player_roles(self) -> None:
        """Identify local human player vs Bartender Bob (Tavern dummy player)."""
        if len(self.player_entities) < 2:
            return
        bob_pid: int | None = None
        local_pid: int | None = None
        for pid, eid in self.player_entities.items():
            ent = self.entities.get(eid)
            pname = self.player_names.get(pid, "")
            if self.local_player_name and pname == self.local_player_name:
                local_pid = pid
            if (
                (ent and _as_bool(ent.tags.get("BACON_DUMMY_PLAYER")))
                or "bartender" in pname.lower()
                or "bob" == pname.lower()
                or "鲍勃" in pname
                or (
                    ent
                    and ent.tags.get("HERO_ENTITY")
                    and self._is_bob_hero(_as_int(ent.tags.get("HERO_ENTITY")))
                )
            ):
                bob_pid = pid

        pids = sorted(self.player_entities)
        if bob_pid is not None:
            self.bob_player_id = bob_pid
            others = [p for p in pids if p != bob_pid]
            if local_pid is not None:
                self.local_player_id = local_pid
            elif others:
                self.local_player_id = others[0]
        elif local_pid is not None:
            self.local_player_id = local_pid
            others = [p for p in pids if p != local_pid]
            if others:
                self.bob_player_id = others[0]
        else:
            self.local_player_id = pids[0]
            self.bob_player_id = pids[1]

        if (
            self._remembered_local_battletag
            and self.local_player_id in self.player_entities
        ):
            self.name_to_entity_id[self._remembered_local_battletag] = (
                self.player_entities[self.local_player_id]
            )

    def _is_bob_hero(self, hero_entity_id: int) -> bool:
        ent = self.entities.get(hero_entity_id)
        if not ent:
            return False
        return "BaconShopBob" in ent.card_id or ent.card_id == "TB_BaconShop_HERO_PH"

    def _apply_tag(self, entity_id: int, tag: str, value: str) -> list[LogEvent]:
        events: list[LogEvent] = []
        ent = self._get_or_create_entity(entity_id)
        prev = ent.tags.get(tag)
        ent.tags[tag] = value

        if tag in ("BACON_DUMMY_PLAYER", "HERO_ENTITY"):
            self._reconcile_player_roles()

        # Track damage dealt during combat
        if self._in_combat and tag == "DAMAGE":
            delta = _as_int(value) - _as_int(prev)
            if delta > 0 and ent.card_type == "HERO":
                local_hero_id = self._local_hero_entity_id()
                if entity_id == local_hero_id or ent.controller == self.local_player_id:
                    self._combat_player_damage += delta
                else:
                    self._combat_opp_damage += delta

        # GameEntity transitions
        if entity_id == self.game_entity_id:
            if tag == "TURN":
                new_raw_turn = _as_int(value, self._raw_turn)
                if new_raw_turn != self._raw_turn:
                    self._raw_turn = new_raw_turn
                    # BG recruiting turns happen on odd raw turns or direct increments
                    # Advance BG turn on recruiting transition or increment
                    if not self._in_combat and new_raw_turn > 0:
                        self._turn = max(self._turn + 1, (new_raw_turn + 1) // 2)
                        if self._phase in ("lobby", "hero_select"):
                            self._phase = "recruiting"
                        events.append(LogEvent("turn_started", self._turn, self._phase))
            elif tag == "STEP":
                if (
                    value in ("MAIN_READY", "MAIN_ACTION")
                    and self._phase != "game_over"
                ):
                    if self._in_combat:
                        events.extend(self._leave_combat())
                    if self._phase != "recruiting":
                        self._phase = "recruiting"
                        if self._turn == 0:
                            self._turn = 1
                        events.append(
                            LogEvent("phase_changed", self._turn, self._phase)
                        )
                elif value == "MAIN_COMBAT" and self._phase != "game_over":
                    self._clear_timewarped_shop()
                    if not self._in_combat:
                        events.extend(self._enter_combat())
            elif tag == "BOARD_VISUAL_STATE":
                # Hearthstone BG: 1 = Tavern (recruiting), 2 = Combat
                if value == "2" and self._phase != "game_over":
                    self._clear_timewarped_shop()
                    if not self._in_combat:
                        events.extend(self._enter_combat())
                elif value == "1" and self._phase != "game_over":
                    if self._in_combat:
                        events.extend(self._leave_combat())
                    if self._phase != "recruiting":
                        self._phase = "recruiting"
                        events.append(
                            LogEvent("phase_changed", self._turn, self._phase)
                        )
            elif tag == "BACON_ALT_TAVERN_IN_PROGRESS":
                if _as_bool(value):
                    self._alt_tavern_active = True
                    self._pending_choice_ids = []
                else:
                    self._clear_timewarped_shop()
            elif tag == "BACON_TURNS_UNTIL_ALT_TAVERN":
                if _as_int(value, 0) > 0:
                    self._clear_timewarped_shop()
            elif tag == "STATE" and value == "COMPLETE":
                events.extend(self._mark_game_over())
            return events

        # Track Special/Timewarped Tavern shop-choice cards entering/leaving.
        # Guard against post-combat cleanup where Hearthstone moves unbought
        # offers to REMOVEDFROMGAME and resets their card-def tags (which
        # re-emits IS_A_SHOP_CHOICE_CARD=1 on REMOVEDFROMGAME entities during
        # combat after BACON_ALT_TAVERN_IN_PROGRESS=0).
        if tag == "IS_A_SHOP_CHOICE_CARD":
            if _as_bool(value):
                game_ent = (
                    self.entities.get(self.game_entity_id)
                    if self.game_entity_id is not None
                    else None
                )
                alt_closed = (
                    game_ent is not None
                    and game_ent.tags.get("BACON_ALT_TAVERN_IN_PROGRESS") == "0"
                )
                turns_until_alt = (
                    _as_int(game_ent.tags.get("BACON_TURNS_UNTIL_ALT_TAVERN"), 0)
                    if game_ent is not None
                    else 0
                )
                if (
                    not self._in_combat
                    and self._phase not in ("combat", "game_over")
                    and ent.zone not in ("HAND", "PLAY", "GRAVEYARD", "REMOVEDFROMGAME")
                    and ent.controller in (0, self.local_player_id)
                    and not alt_closed
                    and turns_until_alt <= 0
                ):
                    self._alt_tavern_active = True
                    if entity_id in self._pending_choice_ids:
                        self._pending_choice_ids = [
                            cid
                            for cid in self._pending_choice_ids
                            if cid != entity_id
                        ]
                    if entity_id not in self._timewarped_choice_ids:
                        self._timewarped_choice_ids.append(entity_id)
            else:
                if entity_id in self._timewarped_choice_ids:
                    self._timewarped_choice_ids = [
                        cid for cid in self._timewarped_choice_ids if cid != entity_id
                    ]
        elif tag == "ZONE" and value in (
            "HAND",
            "PLAY",
            "GRAVEYARD",
            "REMOVEDFROMGAME",
        ):
            if entity_id in self._timewarped_choice_ids:
                self._timewarped_choice_ids = [
                    cid for cid in self._timewarped_choice_ids if cid != entity_id
                ]

        # Local player transitions
        local_player_eid = self.player_entities.get(self.local_player_id)
        if entity_id == local_player_eid or ent.controller == self.local_player_id:
            if tag == "BACON_IN_COMBAT":
                if (
                    _as_bool(value)
                    and not self._in_combat
                    and self._phase != "game_over"
                ):
                    events.extend(self._enter_combat())
                elif (
                    not _as_bool(value)
                    and self._in_combat
                    and self._phase != "game_over"
                ):
                    events.extend(self._leave_combat())
            elif tag == "PLAYER_LEADERBOARD_PLACE":
                if (
                    entity_id == local_player_eid
                    or entity_id == self._local_hero_entity_id()
                    or ent.card_type in ("HERO", "PLAYER", "")
                ):
                    place = _as_int(value, 0)
                    if 1 <= place <= 8:
                        self._placement = place
            elif tag == "PLAYSTATE" and value in ("WON", "LOST", "TIED", "CONCEDED"):
                if value == "WON" and self._placement is None:
                    self._placement = 1
                events.extend(self._mark_game_over())

        return events

    def _enter_combat(self) -> list[LogEvent]:
        self._in_combat = True
        self._phase = "combat"
        self._pending_choice_ids = []
        self._in_choice_block = False
        self._in_choice_source_is_timewarped = False
        self._alt_tavern_active = False
        self._timewarped_choice_ids = []
        hero = self._build_hero_state()
        self._pre_combat_player_hp = hero.effective_hp if hero else None
        opp_hero = self._find_opponent_combat_hero()
        self._pre_combat_opp_hp = (
            (max(0, opp_hero.health) + max(0, opp_hero.armor)) if opp_hero else None
        )
        self._combat_player_damage = 0
        self._combat_opp_damage = 0
        return [LogEvent("phase_changed", self._turn, "combat")]

    def _leave_combat(self) -> list[LogEvent]:
        self._in_combat = False
        hero = self._build_hero_state()
        taken = self._combat_player_damage
        if self._pre_combat_player_hp is not None and hero is not None:
            hp_drop = max(0, self._pre_combat_player_hp - hero.effective_hp)
            taken = max(taken, hp_drop)
        dealt = self._combat_opp_damage
        opp_hero = self._find_opponent_combat_hero()
        if self._pre_combat_opp_hp is not None and opp_hero is not None:
            opp_drop = max(
                0,
                self._pre_combat_opp_hp
                - (max(0, opp_hero.health) + max(0, opp_hero.armor)),
            )
            dealt = max(dealt, opp_drop)

        self._last_player_damage_taken = taken
        self._last_opponent_damage_dealt = dealt
        self._last_combat_hp_delta = dealt - taken
        self._phase = "recruiting"
        self._turn += 1
        return [
            LogEvent(
                "combat_ended",
                self._turn - 1,
                "recruiting",
                {
                    "dealt": dealt,
                    "taken": taken,
                    "combat_hp_delta": self._last_combat_hp_delta,
                },
            ),
            LogEvent("turn_started", self._turn, "recruiting"),
        ]

    def _mark_game_over(self) -> list[LogEvent]:
        events: list[LogEvent] = []
        if self._in_combat:
            events.extend(self._leave_combat())
            # Revert turn increment since game ended immediately after combat
            self._turn = max(1, self._turn - 1)
        if self._phase != "game_over":
            self._phase = "game_over"
            self._alt_tavern_active = False
            self._timewarped_choice_ids = []
            self._pending_choice_ids = []
            self._client_combat_animating = False
            self._choice_waiting_for_ui = False
            events.append(
                LogEvent(
                    "game_over",
                    self._turn,
                    "game_over",
                    {"placement": self._placement},
                )
            )
        return events

    def _local_hero_entity_id(self) -> int | None:
        player_eid = self.player_entities.get(self.local_player_id)
        if player_eid is not None:
            p_ent = self.entities.get(player_eid)
            if p_ent and "HERO_ENTITY" in p_ent.tags:
                hid = _as_int(p_ent.tags["HERO_ENTITY"], 0)
                if hid in self.entities:
                    return hid
        for ent in self.entities.values():
            if (
                ent.controller == self.local_player_id
                and ent.card_type == "HERO"
                and ent.zone == "PLAY"
            ):
                return ent.entity_id
        return None

    def _find_opponent_combat_hero(self) -> EntityState | None:
        for ent in self.entities.values():
            if (
                ent.controller == self.bob_player_id
                and ent.card_type == "HERO"
                and ent.zone == "PLAY"
                and not self._is_bob_hero(ent.entity_id)
            ):
                return ent
        return None

    def _build_hero_state(self) -> HeroState | None:
        hid = self._local_hero_entity_id()
        if hid is None or hid not in self.entities:
            return None
        hero_ent = self.entities[hid]
        info = self.card_db.resolve(hero_ent.card_id, fallback_name=hero_ent.name)

        # Find local hero power in PLAY
        hp_ent: EntityState | None = None
        for ent in self.entities.values():
            if (
                ent.controller == self.local_player_id
                and ent.card_type == "HERO_POWER"
                and ent.zone == "PLAY"
            ):
                hp_ent = ent
                break

        hp_name = ""
        hp_passive = False
        if hp_ent is not None:
            hp_info = self.card_db.resolve(hp_ent.card_id, fallback_name=hp_ent.name)
            hp_name = hp_info.name
            hp_passive = (
                _as_bool(hp_ent.tags.get("HIDE_COST"))
                or "passive" in hp_info.text.lower()
            )

        return HeroState(
            entity_id=hero_ent.entity_id,
            card_id=hero_ent.card_id,
            name=info.name,
            health=hero_ent.health,
            max_health=hero_ent.max_health,
            armor=hero_ent.armor,
            damage=hero_ent.damage,
            hero_power_id=hp_ent.entity_id if hp_ent else None,
            hero_power_card_id=hp_ent.card_id if hp_ent else "",
            hero_power_name=hp_name,
            hero_power_cost=hp_ent.cost if hp_ent else 0,
            hero_power_exhausted=hp_ent.exhausted if hp_ent else False,
            hero_power_passive=hp_passive,
        )

    def _to_minion_state(self, ent: EntityState, default_cost: int = 3) -> MinionState:
        info = self.card_db.resolve(ent.card_id, fallback_name=ent.name)
        tribe = ent.minion_type or info.minion_type
        tech = ent.tech_level or info.tech_level or 1
        cost = ent.cost if "COST" in ent.tags else default_cost
        return MinionState(
            entity_id=ent.entity_id,
            card_id=ent.card_id,
            name=info.name,
            position=ent.zone_position,
            atk=ent.atk,
            health=ent.health,
            max_health=ent.max_health,
            cost=cost,
            tech_level=tech,
            minion_type=tribe,
            keywords=ent.keywords(),
            frozen=ent.frozen,
            golden=ent.golden,
            card_type=ent.card_type or info.card_type or "MINION",
        )

    def _to_hand_card(self, ent: EntityState) -> HandCardState:
        info = self.card_db.resolve(ent.card_id, fallback_name=ent.name)
        card_type = ent.card_type or info.card_type or "MINION"
        text_lower = info.text.lower()
        needs_target = card_type in ("SPELL", "BATTLEGROUND_SPELL") and (
            "give a" in text_lower
            or "choose a" in text_lower
            or ent.card_id == "BG20_GEM"
        )
        return HandCardState(
            entity_id=ent.entity_id,
            card_id=ent.card_id,
            name=info.name,
            position=ent.zone_position,
            card_type=card_type,
            cost=ent.cost,
            atk=ent.atk,
            health=ent.health,
            minion_type=ent.minion_type or info.minion_type,
            keywords=ent.keywords(),
            needs_target=needs_target,
        )

    @property
    def state(self) -> BattlegroundsState:
        """Build the current immutable-style BattlegroundsState view."""
        local_player_eid = self.player_entities.get(self.local_player_id)
        player_ent = self.entities.get(local_player_eid) if local_player_eid else None

        max_gold = _as_int(player_ent.tags.get("RESOURCES"), 0) if player_ent else 0
        used_gold = (
            _as_int(player_ent.tags.get("RESOURCES_USED"), 0) if player_ent else 0
        )
        temp_gold = (
            _as_int(player_ent.tags.get("TEMP_RESOURCES"), 0) if player_ent else 0
        )
        gold = max(0, max_gold + temp_gold - used_gold)
        local_hero_id = self._local_hero_entity_id()
        local_hero_ent = (
            self.entities.get(local_hero_id) if local_hero_id is not None else None
        )
        player_tier = (
            _as_int(player_ent.tags.get("PLAYER_TECH_LEVEL"), 1) if player_ent else 1
        )
        hero_tier = (
            _as_int(local_hero_ent.tags.get("PLAYER_TECH_LEVEL"), 1)
            if local_hero_ent is not None
            else 1
        )
        tavern_tier = max(1, player_tier, hero_tier)

        # Look up active local tavern upgrade & refresh button entities (newest ID wins)
        best_tech_btn: EntityState | None = None
        best_reroll_btn: EntityState | None = None
        for ent in self.entities.values():
            if ent.zone != "PLAY":
                continue
            if ent.controller not in (0, self.local_player_id):
                continue
            if "TechUp" in ent.card_id:
                if best_tech_btn is None or ent.entity_id > best_tech_btn.entity_id:
                    best_tech_btn = ent
            elif "Reroll_Button" in ent.card_id:
                if (
                    best_reroll_btn is None
                    or ent.entity_id > best_reroll_btn.entity_id
                ):
                    best_reroll_btn = ent

        if best_tech_btn is not None and best_tech_btn.tech_level >= 2:
            tavern_tier = max(tavern_tier, best_tech_btn.tech_level - 1)

        upgrade_cost = DEFAULT_UPGRADE_COSTS.get(tavern_tier, 0)
        if best_tech_btn is not None and "COST" in best_tech_btn.tags:
            upgrade_cost = best_tech_btn.cost
        refresh_cost = (
            best_reroll_btn.cost
            if (best_reroll_btn is not None and "COST" in best_reroll_btn.tags)
            else 1
        )

        board_ents = [
            ent
            for ent in self.entities.values()
            if ent.controller == self.local_player_id
            and ent.zone == "PLAY"
            and ent.card_type == "MINION"
        ]
        board_ents.sort(key=lambda e: (e.zone_position or 99, e.entity_id))
        board = [self._to_minion_state(e) for e in board_ents]
        for idx, m in enumerate(board, start=1):
            if m.position <= 0:
                m.position = idx

        hand_ents = [
            ent
            for ent in self.entities.values()
            if ent.controller == self.local_player_id
            and ent.zone == "HAND"
            and ent.card_type in ("MINION", "SPELL", "BATTLEGROUND_SPELL", "WEAPON", "")
        ]
        hand_ents.sort(key=lambda e: (e.zone_position or 99, e.entity_id))
        hand = [self._to_hand_card(e) for e in hand_ents]

        # Tavern shop offers: Bob's ZONE=PLAY minions & tavern spells
        shop_ents = [
            ent
            for ent in self.entities.values()
            if ent.controller == self.bob_player_id
            and ent.zone == "PLAY"
            and ent.card_type in ("MINION", "SPELL", "BATTLEGROUND_SPELL")
        ]
        shop_ents.sort(key=lambda e: (e.zone_position or 99, e.entity_id))
        shop = [
            self._to_minion_state(e, default_cost=(3 if e.card_type == "MINION" else 1))
            for e in shop_ents
        ]
        shop_frozen = any(item.frozen for item in shop)

        # Special/Timewarped Tavern (BG34 BlackMarket / IS_A_SHOP_CHOICE_CARD)
        timewarped_cards: list[TimewarpedOffer] = []
        if self._phase not in ("combat", "game_over"):
            tw_candidate_ids = list(self._timewarped_choice_ids)
            if not tw_candidate_ids and self._alt_tavern_active:
                tw_ents = [
                    ent
                    for ent in self.entities.values()
                    if ent.controller in (0, self.local_player_id)
                    and ent.zone == "SETASIDE"
                    and _as_bool(ent.tags.get("IS_A_SHOP_CHOICE_CARD"))
                ]
                tw_ents.sort(key=lambda e: e.entity_id)
                tw_candidate_ids = [e.entity_id for e in tw_ents]

            tw_idx = 0
            for cid in tw_candidate_ids:
                ent = self.entities.get(cid)
                if ent is None:
                    continue
                if ent.zone in ("HAND", "PLAY", "GRAVEYARD", "REMOVEDFROMGAME"):
                    continue
                if ent.tags.get("IS_A_SHOP_CHOICE_CARD") == "0":
                    continue
                info = self.card_db.resolve(ent.card_id, fallback_name=ent.name)
                override_cost = _as_int(ent.tags.get("BACON_OVERRIDE_BG_COST"), 0)
                if override_cost > 0:
                    tw_cost = override_cost
                elif "COST" in ent.tags:
                    tw_cost = ent.cost
                else:
                    tw_cost = 1
                timewarped_cards.append(
                    TimewarpedOffer(
                        entity_id=ent.entity_id,
                        card_id=ent.card_id,
                        name=info.name,
                        index=tw_idx,
                        card_type=ent.card_type or info.card_type or "MINION",
                        cost=tw_cost,
                        atk=ent.atk,
                        health=ent.health,
                        tech_level=ent.tech_level or info.tech_level or 1,
                        minion_type=ent.minion_type or info.minion_type,
                        keywords=ent.keywords(),
                        text=info.text,
                    )
                )
                tw_idx += 1

        is_timewarped_shop = (
            self._phase not in ("combat", "game_over")
            and bool(timewarped_cards)
        )
        if is_timewarped_shop:
            chronum_max = max_gold if max_gold > 0 else 2
            chronum_left = (
                max(0, max_gold + temp_gold - used_gold)
                if max_gold > 0
                else max(0, chronum_max - used_gold)
            )
        else:
            chronum_max = 0
            chronum_left = 0
            timewarped_cards = []

        discover_options: list[DiscoverOption] = []
        if not is_timewarped_shop:
            for idx, cid in enumerate(self._pending_choice_ids):
                ent = self.entities.get(cid)
                if ent is None:
                    continue
                info = self.card_db.resolve(ent.card_id, fallback_name=ent.name)
                discover_options.append(
                    DiscoverOption(
                        entity_id=ent.entity_id,
                        card_id=ent.card_id,
                        name=info.name,
                        index=idx,
                        card_type=ent.card_type or info.card_type,
                        atk=ent.atk,
                        health=ent.health,
                        text=info.text,
                    )
                )

        placement = self._placement
        if placement is None and player_ent is not None:
            raw_place = _as_int(player_ent.tags.get("PLAYER_LEADERBOARD_PLACE"), 0)
            if 1 <= raw_place <= 8:
                placement = raw_place
        if placement is None:
            if local_hero_ent is not None:
                raw_place = _as_int(
                    local_hero_ent.tags.get("PLAYER_LEADERBOARD_PLACE"), 0
                )
                if 1 <= raw_place <= 8:
                    placement = raw_place

        return BattlegroundsState(
            game_id=self._game_id,
            turn=self._turn,
            phase=self._phase,
            local_player_id=self.local_player_id,
            bob_player_id=self.bob_player_id,
            hero=self._build_hero_state(),
            gold=gold,
            max_gold=max_gold,
            tavern_tier=tavern_tier,
            upgrade_cost=upgrade_cost,
            refresh_cost=refresh_cost,
            board=board,
            hand=hand,
            shop=shop,
            discover_options=discover_options,
            is_timewarped_shop=is_timewarped_shop,
            timewarped_cards=timewarped_cards,
            chronum_left=chronum_left,
            chronum_max=chronum_max,
            shop_frozen=shop_frozen,
            last_combat_hp_delta=self._last_combat_hp_delta,
            last_player_damage_taken=self._last_player_damage_taken,
            last_opponent_damage_dealt=self._last_opponent_damage_dealt,
            placement=placement,
        )


class PowerLogTailer:
    """Real-time async tailer for Hearthstone Power.log supporting log rotation."""

    def __init__(
        self,
        watch_path: Path | str | None = None,
        parser: PowerLogParser | None = None,
        poll_interval_s: float = 0.2,
        from_end: bool = False,
        resume_active_game: bool = True,
        stale_game_seconds: float = 120.0,
    ):
        self.watch_path: Path | None = (
            Path(watch_path).expanduser() if watch_path is not None else None
        )
        self.parser = parser or PowerLogParser()
        self.poll_interval_s = poll_interval_s
        self.from_end = from_end
        self.resume_active_game = bool(resume_active_game)
        self.stale_game_seconds = max(0.0, float(stale_game_seconds))
        self._active_file: Path | None = None
        self._active_inode: int | None = None
        self._offset: int = 0
        self._partial: str = ""
        self.last_data_ts: float = time.monotonic()

    @property
    def state(self) -> BattlegroundsState:
        return self.parser.state

    def _discover_log(self) -> Path | None:
        if self.watch_path is None:
            return discover_default_power_log()
        return discover_latest_power_log(self.watch_path)

    @staticmethod
    def _find_active_game_offset(log_file: Path, file_size: int) -> int:
        """Return byte offset of an active in-progress `CREATE_GAME`, or EOF."""
        last_create_offset: int | None = None
        saw_complete = False
        try:
            with log_file.open("rb") as fh:
                while True:
                    line_start = fh.tell()
                    raw_bytes = fh.readline()
                    if not raw_bytes:
                        break
                    line = raw_bytes.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not line.strip():
                        continue
                    m = _POWER_PREFIX_RE.match(line)
                    if m:
                        if m.group("source").startswith("PowerTaskList"):
                            continue
                        stripped = m.group("body").strip()
                    else:
                        stripped = line.strip()
                    if stripped == "CREATE_GAME":
                        last_create_offset = line_start
                        saw_complete = False
                    elif (
                        last_create_offset is not None
                        and "tag=STATE value=COMPLETE" in stripped
                    ):
                        saw_complete = True

                if last_create_offset is None or saw_complete:
                    return file_size

                # Probe the candidate active game to verify it has not already
                # ended via PLAYSTATE=WON/LOST/TIED without a STATE=COMPLETE line.
                fh.seek(last_create_offset)
                tail_text = fh.read().decode("utf-8", errors="replace")
        except OSError:
            return file_size

        probe = PowerLogParser()
        probe.feed_lines(tail_text.splitlines())
        if probe.state.phase == "game_over":
            return file_size
        return last_create_offset

    def _switch_file_if_needed(self) -> Path | None:
        latest = self._discover_log()
        if latest is None:
            return None
        try:
            st = latest.stat()
        except OSError:
            return None
        inode = st.st_ino
        if (
            self._active_file != latest
            or self._active_inode != inode
            or st.st_size < self._offset
        ):
            first_attach = self._active_file is None
            self._active_file = latest
            self._active_inode = inode
            self._partial = ""
            if first_attach and self.from_end:
                is_stale = (
                    self.stale_game_seconds > 0.0
                    and (time.time() - st.st_mtime) > self.stale_game_seconds
                )
                if self.resume_active_game and not is_stale:
                    self._offset = self._find_active_game_offset(latest, st.st_size)
                else:
                    self._offset = st.st_size
            else:
                self._offset = 0
        return self._active_file

    def poll_once(self) -> list[LogEvent]:
        """Read all newly appended complete lines and return emitted LogEvents."""
        log_file = self._switch_file_if_needed()
        if log_file is None:
            return []
        try:
            with log_file.open("r", encoding="utf-8", errors="replace") as fh:
                fh.seek(self._offset)
                chunk = fh.read()
                self._offset = fh.tell()
        except OSError:
            return []
        if not chunk:
            return []
        self.last_data_ts = time.monotonic()

        data = self._partial + chunk
        lines = data.splitlines(keepends=True)
        complete: list[str] = []
        self._partial = ""
        for item in lines:
            if item.endswith("\n") or item.endswith("\r"):
                complete.append(item)
            else:
                self._partial = item
        return self.parser.feed_lines(complete)

    async def stream_events(
        self, stop_event: asyncio.Event | None = None
    ) -> AsyncIterator[tuple[LogEvent, BattlegroundsState]]:
        """Yield `(LogEvent, BattlegroundsState)` pairs as Power.log grows."""
        while stop_event is None or not stop_event.is_set():
            events = self.poll_once()
            if events:
                snap = self.parser.state
                for event in events:
                    yield event, snap
            else:
                await asyncio.sleep(self.poll_interval_s)

    def drain_stale_if_ended(self) -> bool:
        """Drain lines accumulated during a pause; return True if old game ended.

        When an episode starts after a multi-minute training pause, Hearthstone
        may have finished the previous match in the background. Draining those
        leftover lines beforehand keeps `_run_live()` from exiting immediately
        with 0 trajectories on stale `game_over` events.
        """
        if self._active_file is None:
            return False
        events = self.poll_once()
        ended = any(ev.kind == "game_over" for ev in events) or (
            self.state.phase == "game_over"
        )
        if not ended and self.stale_game_seconds > 0.0:
            try:
                age = time.time() - self._active_file.stat().st_mtime
            except OSError:
                age = 0.0
            if age > self.stale_game_seconds:
                self.parser._phase = "game_over"
                ended = True
        return ended

    def current_log_path(self) -> Path | None:
        return self._active_file or self._discover_log()


def check_log_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Read-only diagnostic check of Hearthstone's log.config (never modifies it)."""
    path = (
        Path(config_path).expanduser()
        if config_path is not None
        else Path.home()
        / "Library"
        / "Preferences"
        / "Blizzard"
        / "Hearthstone"
        / "log.config"
    )
    if not path.is_file():
        return {
            "path": str(path),
            "exists": False,
            "power_section": False,
            "file_printing": False,
            "ready": False,
        }
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {
            "path": str(path),
            "exists": True,
            "error": str(exc),
            "power_section": False,
            "file_printing": False,
            "ready": False,
        }
    in_power = False
    power_section = False
    file_printing = False
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith(";"):
            continue
        if s.startswith("[") and s.endswith("]"):
            in_power = s.lower() == "[power]"
            if in_power:
                power_section = True
            continue
        if in_power and "=" in s:
            k, v = [part.strip().lower() for part in s.split("=", 1)]
            if k == "fileprinting" and v in ("true", "1"):
                file_printing = True
    return {
        "path": str(path),
        "exists": True,
        "power_section": power_section,
        "file_printing": file_printing,
        "ready": power_section and file_printing,
        "size_bytes": os.path.getsize(path),
    }
