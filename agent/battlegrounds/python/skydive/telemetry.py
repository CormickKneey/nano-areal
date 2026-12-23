"""Supabase PostgREST telemetry client + local SQLite WAL persistence.

Matches the 5-table contract shared with `personal-site`:
  - bg_agent_status
  - bg_matches
  - bg_turns
  - bg_training_steps
  - bg_playbook_rules

Safely persists everything locally in SQLite WAL mode and no-ops remote HTTP
pushes whenever `SUPABASE_URL` or `SUPABASE_SERVICE_ROLE_KEY` are unset.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

# Authoritative column contracts for all 5 Supabase tables
TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "bg_agent_status": (
        "id",
        "phase",
        "is_live",
        "stream_youtube_id",
        "mmr",
        "total_matches",
        "avg_placement_20",
        "top4_rate_20",
        "policy_version",
        "training_step",
        "uptime_seconds",
        "executor_mode",
        "current_match_id",
        "current_board",
        "updated_at",
    ),
    "bg_matches": (
        "id",
        "started_at",
        "ended_at",
        "hero_name",
        "hero_card_id",
        "placement",
        "mmr_before",
        "mmr_after",
        "mmr_delta",
        "turns_played",
        "total_reward",
        "policy_version",
        "archetype_tag",
        "is_milestone",
        "milestone_note",
    ),
    "bg_turns": (
        "match_id",
        "turn",
        "step_idx",
        "phase",
        "board_snapshot",
        "legal_actions",
        "think_text",
        "chosen_action_id",
        "chosen_action_label",
        "action_probs",
        "combat_hp_delta",
        "step_reward",
        "latency_ms",
        "policy_version",
        "created_at",
    ),
    "bg_training_steps": (
        "step",
        "policy_version",
        "parent_version",
        "algorithm",
        "matches_included",
        "turns_included",
        "policy_loss",
        "kl_divergence",
        "avg_reward",
        "avg_advantage",
        "avg_placement",
        "duration_seconds",
        "peak_memory_gb",
        "created_at",
    ),
    "bg_playbook_rules": (
        "id",
        "rule_text",
        "status",
        "confidence",
        "matches_observed",
        "win_delta",
        "source_match_id",
        "created_at",
        "updated_at",
    ),
}

# Supabase CHECK constraint allow-lists (20261218093000_add_bg_rl_dashboard.sql)
VALID_AGENT_PHASES: frozenset[str] = frozenset(
    {"offline", "matching", "recruiting", "combat", "training"}
)
VALID_TRAINING_ALGORITHMS: frozenset[str] = frozenset(
    {"grpo", "dr_grpo", "cispo", "gspo"}
)

_AGENT_PHASE_ALIASES: dict[str, str] = {
    "stopped": "offline",
    "stop": "offline",
    "shutdown": "offline",
    "idle": "offline",
    "lobby": "matching",
    "starting_inference": "matching",
    "starting": "matching",
    "game_over": "matching",
    "hero_select": "matching",
}

_TRAINING_ALGORITHM_ALIASES: dict[str, str] = {
    "grpo": "grpo",
    "dr_grpo": "dr_grpo",
    "drgrpo": "dr_grpo",
    "dr-grpo": "dr_grpo",
    "cispo": "cispo",
    "gspo": "gspo",
}


def normalize_agent_phase(phase: str, *, is_live: bool = False) -> str:
    """Normalize agent status phase to Supabase bg_agent_status CHECK values."""
    key = str(phase).strip().lower()
    if key in VALID_AGENT_PHASES:
        return key
    if key in _AGENT_PHASE_ALIASES:
        return _AGENT_PHASE_ALIASES[key]
    fallback = "matching" if is_live else "offline"
    logger.warning(
        "Unknown bg_agent_status phase %r; falling back to %r", phase, fallback
    )
    return fallback


def normalize_telemetry_algorithm(algorithm: str) -> str:
    """Normalize RL algorithm to match Supabase bg_training_steps CHECK constraint."""
    key = str(algorithm).strip().lower()
    normalized = _TRAINING_ALGORITHM_ALIASES.get(key)
    if normalized is None:
        raise ValueError(
            f"Unsupported telemetry algorithm {algorithm!r}; "
            f"expected one of {sorted(VALID_TRAINING_ALGORITHMS)}"
        )
    return normalized


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dump(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)


_LIVE_STREAM_HOST_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$")
_LIVE_STREAM_ALLOWED_PATHS: tuple[str, ...] = ("/stream.mjpg", "/frame.jpg")
_LIVE_STREAM_URL_LOCK = threading.Lock()
_LIVE_STREAM_URL_CACHE: dict[str, tuple[int, int, int, str | None]] = {}


def validate_live_stream_url(url: str | None) -> str | None:
    """Validate a public HTTPS live-view URL (trycloudflare, cormick.tech, MJPEG/JPEG).

    Returns the trimmed URL if valid, or ``None`` if empty or invalid.
    """
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned:
        return None
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None
    if parsed.scheme.lower() != "https":
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname or "." not in hostname or ".." in hostname:
        return None
    if not _LIVE_STREAM_HOST_RE.fullmatch(hostname):
        return None
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None
    if ip is not None and (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_reserved
        or ip.is_multicast
    ):
        return None

    is_trycloudflare = hostname.endswith(".trycloudflare.com") and len(hostname) > len(
        ".trycloudflare.com"
    )
    is_cormick = hostname == "cormick.tech" or hostname.endswith(".cormick.tech")
    path_lower = (parsed.path or "").lower()
    is_custom_stream_path = path_lower.endswith(_LIVE_STREAM_ALLOWED_PATHS)
    if not (is_trycloudflare or is_cormick or is_custom_stream_path):
        return None
    return cleaned


def read_live_stream_url(
    url_file: Path | str | None = None,
    static_url: str | None = None,
) -> str | None:
    """Read and validate the active live stream HTTPS URL with mtime caching.

    Checks ``url_file`` first (caching by ``(st_mtime_ns, st_size, st_ino)``) and
    falls back to ``static_url`` when ``url_file`` is unset, missing, empty, or
    invalid. Returns ``None`` when neither yields a valid HTTPS URL.
    """
    if url_file is not None and str(url_file).strip():
        path = Path(url_file).expanduser()
        cache_key = str(path)
        try:
            st = os.stat(path)
        except OSError:
            with _LIVE_STREAM_URL_LOCK:
                _LIVE_STREAM_URL_CACHE.pop(cache_key, None)
        else:
            sig = (st.st_mtime_ns, st.st_size, st.st_ino)
            need_read = True
            file_url: str | None = None
            with _LIVE_STREAM_URL_LOCK:
                cached = _LIVE_STREAM_URL_CACHE.get(cache_key)
                if cached is not None and cached[:3] == sig:
                    file_url = cached[3]
                    need_read = False
            if need_read:
                try:
                    raw = path.read_text(encoding="utf-8").strip()
                except OSError:
                    raw = ""
                file_url = validate_live_stream_url(raw)
                with _LIVE_STREAM_URL_LOCK:
                    _LIVE_STREAM_URL_CACHE[cache_key] = (*sig, file_url)
            if file_url is not None:
                return file_url
    return validate_live_stream_url(static_url)


class SupabaseTelemetryClient:
    """Async telemetry client for local SQLite WAL + optional Supabase PostgREST."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        supabase_url: str | None = None,
        service_role_key: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_s: float = 10.0,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.supabase_url = (
            supabase_url
            if supabase_url is not None
            else os.environ.get("SUPABASE_URL", "")
        ).rstrip("/")
        self.service_role_key = (
            service_role_key
            if service_role_key is not None
            else os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
        )
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=timeout_s)
        self.remote_errors: list[str] = []
        self._init_sqlite()

    @property
    def remote_enabled(self) -> bool:
        return bool(self.supabase_url and self.service_role_key)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS bg_agent_status (
                    id TEXT PRIMARY KEY,
                    phase TEXT NOT NULL CHECK (
                        phase IN (
                            'offline', 'matching', 'recruiting', 'combat', 'training'
                        )
                    ),
                    is_live INTEGER NOT NULL,
                    stream_youtube_id TEXT,
                    mmr INTEGER NOT NULL DEFAULT 0,
                    total_matches INTEGER NOT NULL,
                    avg_placement_20 REAL,
                    top4_rate_20 REAL,
                    policy_version TEXT NOT NULL,
                    training_step INTEGER NOT NULL,
                    uptime_seconds INTEGER NOT NULL,
                    executor_mode TEXT NOT NULL,
                    current_match_id TEXT,
                    current_board TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bg_matches (
                    id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    hero_name TEXT NOT NULL,
                    hero_card_id TEXT,
                    placement INTEGER,
                    mmr_before INTEGER,
                    mmr_after INTEGER,
                    mmr_delta INTEGER,
                    turns_played INTEGER,
                    total_reward REAL,
                    policy_version TEXT,
                    archetype_tag TEXT,
                    is_milestone INTEGER NOT NULL DEFAULT 0,
                    milestone_note TEXT
                );

                CREATE TABLE IF NOT EXISTS bg_turns (
                    match_id TEXT NOT NULL,
                    turn INTEGER NOT NULL,
                    step_idx INTEGER NOT NULL,
                    phase TEXT NOT NULL,
                    board_snapshot TEXT NOT NULL DEFAULT '{}',
                    legal_actions TEXT NOT NULL DEFAULT '[]',
                    think_text TEXT NOT NULL DEFAULT '',
                    chosen_action_id INTEGER,
                    chosen_action_label TEXT,
                    action_probs TEXT NOT NULL DEFAULT '[]',
                    combat_hp_delta INTEGER,
                    step_reward REAL,
                    latency_ms INTEGER,
                    policy_version TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (match_id, turn, step_idx)
                );

                CREATE TABLE IF NOT EXISTS bg_training_steps (
                    step INTEGER PRIMARY KEY,
                    policy_version TEXT NOT NULL,
                    parent_version TEXT,
                    algorithm TEXT NOT NULL CHECK (
                        algorithm IN ('grpo', 'dr_grpo', 'cispo', 'gspo')
                    ),
                    matches_included INTEGER NOT NULL,
                    turns_included INTEGER NOT NULL,
                    policy_loss REAL,
                    kl_divergence REAL,
                    avg_reward REAL,
                    avg_advantage REAL,
                    avg_placement REAL,
                    duration_seconds REAL,
                    peak_memory_gb REAL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bg_playbook_rules (
                    id TEXT PRIMARY KEY,
                    rule_text TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    matches_observed INTEGER NOT NULL,
                    win_delta REAL NOT NULL,
                    source_match_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def _remote_headers(
        self,
        *,
        upsert: bool = False,
        conflict_resolution: str | None = None,
    ) -> dict[str, str]:
        if conflict_resolution is not None:
            prefer = f"resolution={conflict_resolution},return=minimal"
        elif upsert:
            prefer = "resolution=merge-duplicates,return=minimal"
        else:
            prefer = "return=minimal"
        headers = {
            "apikey": self.service_role_key,
            "Authorization": f"Bearer {self.service_role_key}",
            "Content-Type": "application/json",
            "Prefer": prefer,
        }
        return headers

    async def _push_remote(
        self,
        table: str,
        payload: dict[str, Any],
        *,
        method: str = "POST",
        upsert: bool = False,
        conflict_resolution: str | None = None,
        query: str = "",
    ) -> bool:
        if not self.remote_enabled:
            return False
        url = f"{self.supabase_url}/rest/v1/{table}{query}"
        try:
            resp = await self._http.request(
                method,
                url,
                headers=self._remote_headers(
                    upsert=upsert,
                    conflict_resolution=conflict_resolution,
                ),
                json=payload,
            )
            if resp.status_code >= 400:
                detail = resp.text[:300]
                msg = (
                    f"Supabase {method} {table} failed with HTTP {resp.status_code}: "
                    f"{detail}"
                )
                self.remote_errors.append(msg)
                logger.warning(msg)
                return False
            return True
        except Exception as exc:
            msg = f"Supabase {method} {table} failed: {type(exc).__name__}: {exc}"
            self.remote_errors.append(msg)
            logger.warning(msg)
            return False

    # ------------------------------------------------------------------
    # Rolling stats helpers (for bg_agent_status)
    # ------------------------------------------------------------------

    def recent_match_stats(self, window: int = 20) -> dict[str, Any]:
        with self._connect() as conn:
            total = int(
                conn.execute(
                    "SELECT COUNT(*) FROM bg_matches WHERE placement IS NOT NULL"
                ).fetchone()[0]
            )
            rows = conn.execute(
                """
                SELECT placement FROM bg_matches
                WHERE placement IS NOT NULL
                ORDER BY ended_at DESC
                LIMIT ?
                """,
                (window,),
            ).fetchall()
        placements = [int(r["placement"]) for r in rows]
        if not placements:
            return {
                "total_matches": total,
                "avg_placement_20": None,
                "top4_rate_20": None,
            }
        avg_p = sum(placements) / len(placements)
        top4 = sum(1 for p in placements if p <= 4) / len(placements)
        return {
            "total_matches": total,
            "avg_placement_20": round(avg_p, 2),
            "top4_rate_20": round(top4, 4),
        }

    def latest_mmr(self) -> int | None:
        """Return the latest known Battlegrounds rating from local SQLite.

        Checks `bg_agent_status.mmr` (positive) first, then the most recent
        `bg_matches` row with a non-null `mmr_after` or `mmr_before`. Returns
        `None` when no rating has been recorded yet.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT mmr FROM bg_agent_status WHERE id = 'primary' AND mmr > 0"
            ).fetchone()
            if row is not None and row["mmr"] is not None:
                return int(row["mmr"])
            match_row = conn.execute(
                """
                SELECT COALESCE(mmr_after, mmr_before) AS mmr
                FROM bg_matches
                WHERE mmr_after IS NOT NULL OR mmr_before IS NOT NULL
                ORDER BY COALESCE(ended_at, started_at) DESC
                LIMIT 1
                """
            ).fetchone()
            if match_row is not None and match_row["mmr"] is not None:
                return int(match_row["mmr"])
        return None

    async def fetch_latest_mmr(self) -> int | None:
        """Return latest known MMR from SQLite, falling back to Supabase if empty."""
        local = self.latest_mmr()
        if local is not None:
            return local
        if not self.remote_enabled:
            return None
        headers = {
            "apikey": self.service_role_key,
            "Authorization": f"Bearer {self.service_role_key}",
        }
        queries = (
            (
                f"{self.supabase_url}/rest/v1/bg_agent_status"
                "?id=eq.primary&select=mmr&limit=1",
                "mmr",
                True,
            ),
            (
                f"{self.supabase_url}/rest/v1/bg_matches"
                "?mmr_after=not.is.null&select=mmr_after"
                "&order=ended_at.desc&limit=1",
                "mmr_after",
                False,
            ),
            (
                f"{self.supabase_url}/rest/v1/bg_matches"
                "?mmr_before=not.is.null&select=mmr_before"
                "&order=started_at.desc&limit=1",
                "mmr_before",
                False,
            ),
        )
        for url, key, require_positive in queries:
            try:
                resp = await self._http.get(url, headers=headers)
                if resp.status_code >= 400:
                    continue
                rows = resp.json()
                if isinstance(rows, list) and rows and isinstance(rows[0], dict):
                    raw_val = rows[0].get(key)
                    if raw_val is not None and not isinstance(raw_val, bool):
                        val = int(raw_val)
                        if not require_positive or val > 0:
                            return val
            except Exception:
                continue
        return None

    # ------------------------------------------------------------------
    # 5-Table Write Methods
    # ------------------------------------------------------------------

    async def upsert_agent_status(
        self,
        *,
        phase: str,
        is_live: bool,
        policy_version: str,
        training_step: int,
        uptime_seconds: float,
        executor_mode: str,
        stream_youtube_id: str | None = None,
        mmr: int | None = None,
        total_matches: int | None = None,
        avg_placement_20: float | None = None,
        top4_rate_20: float | None = None,
        current_match_id: str | None = None,
        current_board: dict[str, Any] | None = None,
        updated_at: str | None = None,
    ) -> dict[str, Any]:
        stats = self.recent_match_stats(20)
        normalized_phase = normalize_agent_phase(phase, is_live=bool(is_live))
        normalized_youtube_id = (
            str(stream_youtube_id).strip() or None
            if stream_youtube_id is not None
            else None
        )
        resolved_avg_placement = (
            avg_placement_20
            if avg_placement_20 is not None
            else stats["avg_placement_20"]
        )
        resolved_top4_rate = (
            top4_rate_20 if top4_rate_20 is not None else stats["top4_rate_20"]
        )
        if mmr is not None:
            resolved_mmr = max(0, int(mmr))
        else:
            prior_mmr = self.latest_mmr()
            resolved_mmr = max(0, int(prior_mmr)) if prior_mmr is not None else 0
        payload = {
            "id": "primary",
            "phase": normalized_phase,
            "is_live": bool(is_live),
            "stream_youtube_id": normalized_youtube_id,
            "mmr": resolved_mmr,
            "total_matches": (
                int(total_matches)
                if total_matches is not None
                else int(stats["total_matches"])
            ),
            "avg_placement_20": (
                round(float(resolved_avg_placement), 2)
                if resolved_avg_placement is not None
                else None
            ),
            "top4_rate_20": (
                round(float(resolved_top4_rate), 4)
                if resolved_top4_rate is not None
                else None
            ),
            "policy_version": str(policy_version),
            "training_step": int(training_step),
            "uptime_seconds": max(0, int(round(float(uptime_seconds)))),
            "executor_mode": executor_mode,
            "current_match_id": current_match_id,
            "current_board": current_board if current_board is not None else {},
            "updated_at": updated_at or _utc_now(),
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO bg_agent_status (
                    id, phase, is_live, stream_youtube_id, mmr, total_matches,
                    avg_placement_20, top4_rate_20, policy_version, training_step,
                    uptime_seconds, executor_mode, current_match_id, current_board,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["id"],
                    payload["phase"],
                    int(payload["is_live"]),
                    payload["stream_youtube_id"],
                    payload["mmr"],
                    payload["total_matches"],
                    payload["avg_placement_20"],
                    payload["top4_rate_20"],
                    payload["policy_version"],
                    payload["training_step"],
                    payload["uptime_seconds"],
                    payload["executor_mode"],
                    payload["current_match_id"],
                    _json_dump(payload["current_board"]),
                    payload["updated_at"],
                ),
            )
            conn.commit()
        await self._push_remote("bg_agent_status", payload, method="POST", upsert=True)
        return payload

    async def upsert_match(
        self,
        *,
        match_id: str,
        started_at: str,
        ended_at: str | None = None,
        hero_name: str | None = None,
        hero_card_id: str | None = None,
        placement: int | None = None,
        mmr_before: int | None = None,
        mmr_after: int | None = None,
        mmr_delta: int | None = None,
        turns_played: int = 0,
        total_reward: float = 0.0,
        policy_version: str = "v0",
        archetype_tag: str | None = None,
        is_milestone: bool = False,
        milestone_note: str | None = None,
    ) -> dict[str, Any]:
        is_start_only = placement is None and ended_at is None
        if mmr_delta is None and mmr_before is not None and mmr_after is not None:
            mmr_delta = mmr_after - mmr_before
        normalized_hero_name = (
            str(hero_name).strip() if hero_name is not None else ""
        ) or "Unknown Hero"
        payload = {
            "id": match_id,
            "started_at": started_at,
            "ended_at": ended_at,
            "hero_name": normalized_hero_name,
            "hero_card_id": hero_card_id,
            "placement": placement,
            "mmr_before": mmr_before,
            "mmr_after": mmr_after,
            "mmr_delta": mmr_delta,
            "turns_played": int(turns_played),
            "total_reward": round(float(total_reward), 4),
            "policy_version": str(policy_version),
            "archetype_tag": archetype_tag,
            "is_milestone": bool(is_milestone),
            "milestone_note": milestone_note,
        }
        existed_before = False
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT id, started_at, ended_at, hero_name, hero_card_id,
                       placement, mmr_before, mmr_after, mmr_delta,
                       turns_played, total_reward, policy_version,
                       archetype_tag, is_milestone, milestone_note
                FROM bg_matches
                WHERE id = ?
                """,
                (match_id,),
            ).fetchone()
            if existing is not None:
                existed_before = True
                already_finalized = (
                    existing["placement"] is not None
                    or existing["ended_at"] is not None
                )
                if is_start_only and already_finalized:
                    return {
                        "id": existing["id"],
                        "started_at": existing["started_at"],
                        "ended_at": existing["ended_at"],
                        "hero_name": existing["hero_name"],
                        "hero_card_id": existing["hero_card_id"],
                        "placement": existing["placement"],
                        "mmr_before": existing["mmr_before"],
                        "mmr_after": existing["mmr_after"],
                        "mmr_delta": existing["mmr_delta"],
                        "turns_played": existing["turns_played"],
                        "total_reward": existing["total_reward"],
                        "policy_version": existing["policy_version"],
                        "archetype_tag": existing["archetype_tag"],
                        "is_milestone": bool(existing["is_milestone"]),
                        "milestone_note": existing["milestone_note"],
                    }

            if is_start_only:
                conn.execute(
                    """
                    INSERT INTO bg_matches (
                        id, started_at, ended_at, hero_name, hero_card_id, placement,
                        mmr_before, mmr_after, mmr_delta, turns_played, total_reward,
                        policy_version, archetype_tag, is_milestone, milestone_note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        hero_name = CASE
                            WHEN excluded.hero_name != 'Unknown Hero'
                                THEN excluded.hero_name
                            ELSE bg_matches.hero_name
                        END,
                        hero_card_id = COALESCE(
                            excluded.hero_card_id, bg_matches.hero_card_id
                        ),
                        mmr_before = COALESCE(
                            excluded.mmr_before, bg_matches.mmr_before
                        ),
                        policy_version = excluded.policy_version
                    WHERE bg_matches.placement IS NULL
                      AND bg_matches.ended_at IS NULL
                    """,
                    (
                        payload["id"],
                        payload["started_at"],
                        payload["ended_at"],
                        payload["hero_name"],
                        payload["hero_card_id"],
                        payload["placement"],
                        payload["mmr_before"],
                        payload["mmr_after"],
                        payload["mmr_delta"],
                        payload["turns_played"],
                        payload["total_reward"],
                        payload["policy_version"],
                        payload["archetype_tag"],
                        int(payload["is_milestone"]),
                        payload["milestone_note"],
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO bg_matches (
                        id, started_at, ended_at, hero_name, hero_card_id, placement,
                        mmr_before, mmr_after, mmr_delta, turns_played, total_reward,
                        policy_version, archetype_tag, is_milestone, milestone_note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        started_at = COALESCE(
                            bg_matches.started_at, excluded.started_at
                        ),
                        ended_at = COALESCE(
                            excluded.ended_at, bg_matches.ended_at
                        ),
                        hero_name = CASE
                            WHEN excluded.hero_name != 'Unknown Hero'
                                THEN excluded.hero_name
                            ELSE bg_matches.hero_name
                        END,
                        hero_card_id = COALESCE(
                            excluded.hero_card_id, bg_matches.hero_card_id
                        ),
                        placement = COALESCE(
                            excluded.placement, bg_matches.placement
                        ),
                        mmr_before = COALESCE(
                            excluded.mmr_before, bg_matches.mmr_before
                        ),
                        mmr_after = COALESCE(
                            excluded.mmr_after, bg_matches.mmr_after
                        ),
                        mmr_delta = COALESCE(
                            excluded.mmr_delta, bg_matches.mmr_delta
                        ),
                        turns_played = CASE
                            WHEN excluded.turns_played > 0
                                THEN excluded.turns_played
                            ELSE COALESCE(
                                bg_matches.turns_played, excluded.turns_played
                            )
                        END,
                        total_reward = CASE
                            WHEN bg_matches.placement IS NOT NULL
                             AND excluded.placement IS NULL
                                THEN bg_matches.total_reward
                            ELSE excluded.total_reward
                        END,
                        policy_version = excluded.policy_version,
                        archetype_tag = COALESCE(
                            excluded.archetype_tag, bg_matches.archetype_tag
                        ),
                        is_milestone = MAX(
                            bg_matches.is_milestone, excluded.is_milestone
                        ),
                        milestone_note = COALESCE(
                            excluded.milestone_note, bg_matches.milestone_note
                        )
                    """,
                    (
                        payload["id"],
                        payload["started_at"],
                        payload["ended_at"],
                        payload["hero_name"],
                        payload["hero_card_id"],
                        payload["placement"],
                        payload["mmr_before"],
                        payload["mmr_after"],
                        payload["mmr_delta"],
                        payload["turns_played"],
                        payload["total_reward"],
                        payload["policy_version"],
                        payload["archetype_tag"],
                        int(payload["is_milestone"]),
                        payload["milestone_note"],
                    ),
                )
            conn.commit()

        if is_start_only:
            if not existed_before:
                await self._push_remote(
                    "bg_matches",
                    payload,
                    method="POST",
                    conflict_resolution="ignore-duplicates",
                )
            else:
                patch: dict[str, Any] = {
                    "hero_name": normalized_hero_name,
                    "policy_version": str(policy_version),
                }
                if hero_card_id is not None:
                    patch["hero_card_id"] = hero_card_id
                if mmr_before is not None:
                    patch["mmr_before"] = mmr_before
                await self._push_remote(
                    "bg_matches",
                    patch,
                    method="PATCH",
                    upsert=False,
                    query=f"?id=eq.{match_id}&placement=is.null&ended_at=is.null",
                )
        else:
            await self._push_remote("bg_matches", payload, method="POST", upsert=True)
        return payload

    async def update_match_mmr(
        self,
        *,
        match_id: str,
        mmr_before: int | None = None,
        mmr_after: int | None = None,
        mmr_delta: int | None = None,
    ) -> dict[str, Any]:
        """Backfill `mmr_before`, `mmr_after`, and `mmr_delta` on `bg_matches`."""
        existing_before: int | None = None
        existing_after: int | None = None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT mmr_before, mmr_after FROM bg_matches WHERE id = ?",
                (match_id,),
            ).fetchone()
            if row is not None:
                if row["mmr_before"] is not None:
                    existing_before = int(row["mmr_before"])
                if row["mmr_after"] is not None:
                    existing_after = int(row["mmr_after"])

            resolved_before = (
                int(mmr_before) if mmr_before is not None else existing_before
            )
            resolved_after = (
                int(mmr_after) if mmr_after is not None else existing_after
            )
            resolved_delta = int(mmr_delta) if mmr_delta is not None else None
            if (
                resolved_delta is None
                and resolved_before is not None
                and resolved_after is not None
            ):
                resolved_delta = resolved_after - resolved_before

            conn.execute(
                """
                UPDATE bg_matches
                SET mmr_before = ?, mmr_after = ?, mmr_delta = ?
                WHERE id = ?
                """,
                (resolved_before, resolved_after, resolved_delta, match_id),
            )
            conn.commit()

        patch: dict[str, Any] = {}
        if resolved_before is not None:
            patch["mmr_before"] = resolved_before
        if resolved_after is not None:
            patch["mmr_after"] = resolved_after
        if resolved_delta is not None:
            patch["mmr_delta"] = resolved_delta
        if patch:
            await self._push_remote(
                "bg_matches",
                patch,
                method="PATCH",
                upsert=False,
                query=f"?id=eq.{match_id}",
            )
        return {
            "id": match_id,
            "mmr_before": resolved_before,
            "mmr_after": resolved_after,
            "mmr_delta": resolved_delta,
        }

    async def insert_turn(
        self,
        *,
        match_id: str,
        turn: int,
        step_idx: int,
        phase: str,
        board_snapshot: dict[str, Any] | None,
        legal_actions: list[dict[str, Any]] | None,
        think_text: str | None,
        chosen_action_id: int | None,
        chosen_action_label: str,
        action_probs: list[dict[str, Any]] | dict[str, float] | None = None,
        combat_hp_delta: int = 0,
        step_reward: float = 0.0,
        latency_ms: float | int | None = 0,
        policy_version: str = "v0",
        created_at: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "match_id": match_id,
            "turn": int(turn),
            "step_idx": int(step_idx),
            "phase": phase,
            "board_snapshot": board_snapshot if board_snapshot is not None else {},
            "legal_actions": legal_actions if legal_actions is not None else [],
            "think_text": str(think_text) if think_text is not None else "",
            "chosen_action_id": chosen_action_id,
            "chosen_action_label": chosen_action_label,
            "action_probs": action_probs if action_probs is not None else [],
            "combat_hp_delta": int(combat_hp_delta),
            "step_reward": round(float(step_reward), 4),
            "latency_ms": (
                max(0, int(round(float(latency_ms))))
                if latency_ms is not None
                else None
            ),
            "policy_version": str(policy_version),
            "created_at": created_at or _utc_now(),
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO bg_turns (
                    match_id, turn, step_idx, phase, board_snapshot, legal_actions,
                    think_text, chosen_action_id, chosen_action_label, action_probs,
                    combat_hp_delta, step_reward, latency_ms, policy_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["match_id"],
                    payload["turn"],
                    payload["step_idx"],
                    payload["phase"],
                    _json_dump(payload["board_snapshot"]),
                    _json_dump(payload["legal_actions"]),
                    payload["think_text"],
                    payload["chosen_action_id"],
                    payload["chosen_action_label"],
                    _json_dump(payload["action_probs"]),
                    payload["combat_hp_delta"],
                    payload["step_reward"],
                    payload["latency_ms"],
                    payload["policy_version"],
                    payload["created_at"],
                ),
            )
            conn.commit()
        await self._push_remote("bg_turns", payload, method="POST", upsert=False)
        return payload

    async def update_turn_reward(
        self,
        *,
        match_id: str,
        turn: int,
        step_idx: int,
        combat_hp_delta: int,
        step_reward: float,
    ) -> dict[str, Any]:
        """Patch combat delta and final reward onto an already-persisted live turn."""
        patch = {
            "match_id": match_id,
            "combat_hp_delta": int(combat_hp_delta),
            "step_reward": round(float(step_reward), 4),
        }
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE bg_turns
                SET combat_hp_delta = ?, step_reward = ?
                WHERE match_id = ? AND turn = ? AND step_idx = ?
                """,
                (
                    patch["combat_hp_delta"],
                    patch["step_reward"],
                    match_id,
                    int(turn),
                    int(step_idx),
                ),
            )
            conn.commit()
        query = (
            f"?match_id=eq.{match_id}&turn=eq.{int(turn)}&step_idx=eq.{int(step_idx)}"
        )
        await self._push_remote(
            "bg_turns", patch, method="PATCH", upsert=False, query=query
        )
        return patch

    async def insert_training_step(
        self,
        *,
        step: int,
        policy_version: str,
        parent_version: str | None,
        algorithm: str,
        matches_included: int,
        turns_included: int,
        policy_loss: float,
        kl_divergence: float,
        avg_reward: float,
        avg_advantage: float,
        avg_placement: float | None,
        duration_seconds: float,
        peak_memory_gb: float,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        normalized_algorithm = normalize_telemetry_algorithm(algorithm)
        payload = {
            "step": int(step),
            "policy_version": str(policy_version),
            "parent_version": parent_version,
            "algorithm": normalized_algorithm,
            "matches_included": int(matches_included),
            "turns_included": int(turns_included),
            "policy_loss": round(float(policy_loss), 6),
            "kl_divergence": round(float(kl_divergence), 6),
            "avg_reward": round(float(avg_reward), 4),
            "avg_advantage": round(float(avg_advantage), 4),
            "avg_placement": (
                round(float(avg_placement), 2) if avg_placement is not None else None
            ),
            "duration_seconds": round(float(duration_seconds), 2),
            "peak_memory_gb": round(float(peak_memory_gb), 2),
            "created_at": created_at or _utc_now(),
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO bg_training_steps (
                    step, policy_version, parent_version, algorithm, matches_included,
                    turns_included, policy_loss, kl_divergence, avg_reward,
                    avg_advantage, avg_placement, duration_seconds, peak_memory_gb,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["step"],
                    payload["policy_version"],
                    payload["parent_version"],
                    payload["algorithm"],
                    payload["matches_included"],
                    payload["turns_included"],
                    payload["policy_loss"],
                    payload["kl_divergence"],
                    payload["avg_reward"],
                    payload["avg_advantage"],
                    payload["avg_placement"],
                    payload["duration_seconds"],
                    payload["peak_memory_gb"],
                    payload["created_at"],
                ),
            )
            conn.commit()
        await self._push_remote(
            "bg_training_steps", payload, method="POST", upsert=True
        )
        return payload

    async def upsert_playbook_rule(self, rule_row: dict[str, Any]) -> dict[str, Any]:
        payload = {col: rule_row.get(col) for col in TABLE_COLUMNS["bg_playbook_rules"]}
        if not payload["created_at"]:
            payload["created_at"] = _utc_now()
        if not payload["updated_at"]:
            payload["updated_at"] = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO bg_playbook_rules (
                    id, rule_text, status, confidence, matches_observed,
                    win_delta, source_match_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["id"],
                    payload["rule_text"],
                    payload["status"],
                    float(payload["confidence"] or 0.0),
                    int(payload["matches_observed"] or 0),
                    float(payload["win_delta"] or 0.0),
                    payload["source_match_id"],
                    payload["created_at"],
                    payload["updated_at"],
                ),
            )
            conn.commit()
        await self._push_remote(
            "bg_playbook_rules", payload, method="POST", upsert=True
        )
        return payload

    def read_table(self, table: str) -> list[dict[str, Any]]:
        """Read all rows from a local SQLite telemetry table."""
        if table not in TABLE_COLUMNS:
            raise ValueError(f"Unknown table: {table!r}")
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM {table}").fetchall()  # noqa: S608
        return [dict(row) for row in rows]

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()
