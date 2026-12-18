"""SQLite-backed Dynamic Playbook store matching `bg_playbook_rules`."""

from __future__ import annotations

import math
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

RuleStatus = Literal["active", "retired", "candidate"]

MAX_ACTIVE_RULES = 15


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class PlaybookRule:
    """One strategic rule matching Supabase `bg_playbook_rules`."""

    id: str
    rule_text: str
    status: RuleStatus
    confidence: float
    matches_observed: int
    win_delta: float
    source_match_id: str | None
    created_at: str
    updated_at: str

    def ucb_score(self, total_matches: int, c: float = 0.25) -> float:
        """UCB score balancing empirical confidence and exploration."""
        n = max(1, self.matches_observed)
        t = max(2, total_matches)
        exploration = c * math.sqrt(math.log(t) / n)
        return self.confidence + 0.5 * self.win_delta + exploration

    def to_supabase_row(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "rule_text": self.rule_text,
            "status": self.status,
            "confidence": round(float(self.confidence), 6),
            "matches_observed": int(self.matches_observed),
            "win_delta": round(float(self.win_delta), 6),
            "source_match_id": self.source_match_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class PlaybookStore:
    """SQLite store for `bg_playbook_rules` with EMA/UCB & auto-retirement."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        max_active_rules: int = MAX_ACTIVE_RULES,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_active_rules = max_active_rules
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bg_playbook_rules (
                    id TEXT PRIMARY KEY,
                    rule_text TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    confidence REAL NOT NULL DEFAULT 0.5,
                    matches_observed INTEGER NOT NULL DEFAULT 0,
                    win_delta REAL NOT NULL DEFAULT 0.0,
                    source_match_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> PlaybookRule:
        return PlaybookRule(
            id=row["id"],
            rule_text=row["rule_text"],
            status=row["status"],
            confidence=float(row["confidence"]),
            matches_observed=int(row["matches_observed"]),
            win_delta=float(row["win_delta"]),
            source_match_id=row["source_match_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def add_rule(
        self,
        rule_text: str,
        *,
        source_match_id: str | None = None,
        confidence: float = 0.5,
        status: RuleStatus = "active",
        rule_id: str | None = None,
    ) -> PlaybookRule:
        """Add a playbook rule, enforcing `max_active_rules` cap via retirement."""
        cleaned = " ".join(rule_text.strip().split())
        if not cleaned:
            raise ValueError("rule_text must be non-empty")
        now = _utc_now()
        rid = rule_id or f"rule-{uuid.uuid4().hex[:12]}"
        conf = max(0.0, min(1.0, float(confidence)))

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bg_playbook_rules (
                    id, rule_text, status, confidence, matches_observed,
                    win_delta, source_match_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 0, 0.0, ?, ?, ?)
                """,
                (rid, cleaned, status, conf, source_match_id, now, now),
            )
            conn.commit()

        if status == "active":
            self._enforce_active_cap(protected_id=rid)
        rule = self.get_rule(rid)
        assert rule is not None
        return rule

    def get_rule(self, rule_id: str) -> PlaybookRule | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM bg_playbook_rules WHERE id = ?", (rule_id,)
            ).fetchone()
        return self._row_to_rule(row) if row else None

    def list_rules(self, status: RuleStatus | None = None) -> list[PlaybookRule]:
        with self._connect() as conn:
            if status is None:
                rows = conn.execute(
                    "SELECT * FROM bg_playbook_rules ORDER BY updated_at DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM bg_playbook_rules "
                    "WHERE status = ? ORDER BY confidence DESC",
                    (status,),
                ).fetchall()
        return [self._row_to_rule(r) for r in rows]

    def get_active_rules(self, limit: int | None = None) -> list[PlaybookRule]:
        """Return active rules ranked by UCB/confidence score."""
        active = self.list_rules(status="active")
        total_obs = sum(r.matches_observed for r in active) + len(active)
        active.sort(
            key=lambda r: (r.ucb_score(total_obs), r.confidence, r.created_at),
            reverse=True,
        )
        cap = (
            self.max_active_rules
            if limit is None
            else min(limit, self.max_active_rules)
        )
        return active[:cap]

    def record_match_outcome(
        self,
        rule_ids: list[str],
        *,
        placement: int,
        ema_alpha: float = 0.25,
        auto_retire: bool = True,
        min_matches_for_retirement: int = 5,
        min_confidence: float = 0.35,
        min_win_delta: float = -0.15,
    ) -> list[PlaybookRule]:
        """Update confidence & win_delta via EMA for rules active during a match."""
        if not rule_ids:
            return []
        if not 1 <= placement <= 8:
            raise ValueError(f"placement must be 1..8, got {placement}")

        # Placement mapped to [0, 1] confidence target and [-1, +1] win_delta signal
        perf_01 = (8.0 - float(placement)) / 7.0  # 1st -> 1.0, 8th -> 0.0
        top4_signal = 1.0 if placement <= 4 else -1.0  # top4 -> +1, bot4 -> -1
        now = _utc_now()
        updated: list[PlaybookRule] = []

        with self._connect() as conn:
            for rid in dict.fromkeys(rule_ids):
                row = conn.execute(
                    "SELECT * FROM bg_playbook_rules WHERE id = ?", (rid,)
                ).fetchone()
                if row is None:
                    continue
                obs = int(row["matches_observed"]) + 1
                # Adaptive alpha early on so initial matches move estimates cleanly
                alpha = max(ema_alpha, 1.0 / obs)
                old_conf = float(row["confidence"])
                old_delta = float(row["win_delta"])
                new_conf = max(
                    0.0, min(1.0, (1.0 - alpha) * old_conf + alpha * perf_01)
                )
                new_delta = max(
                    -1.0, min(1.0, (1.0 - alpha) * old_delta + alpha * top4_signal)
                )
                conn.execute(
                    """
                    UPDATE bg_playbook_rules
                    SET matches_observed = ?, confidence = ?, win_delta = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (obs, new_conf, new_delta, now, rid),
                )
            conn.commit()

        if auto_retire:
            self.retire_underperforming(
                min_matches=min_matches_for_retirement,
                min_confidence=min_confidence,
                min_win_delta=min_win_delta,
            )

        for rid in dict.fromkeys(rule_ids):
            rule = self.get_rule(rid)
            if rule is not None:
                updated.append(rule)
        return updated

    def retire_underperforming(
        self,
        *,
        min_matches: int = 5,
        min_confidence: float = 0.35,
        min_win_delta: float = -0.15,
    ) -> list[PlaybookRule]:
        """Retire active rules whose performance drops below thresholds."""
        now = _utc_now()
        retired: list[PlaybookRule] = []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM bg_playbook_rules
                WHERE status = 'active'
                  AND matches_observed >= ?
                  AND (confidence < ? OR win_delta < ?)
                """,
                (min_matches, min_confidence, min_win_delta),
            ).fetchall()
            for row in rows:
                conn.execute(
                    "UPDATE bg_playbook_rules SET status = 'retired', updated_at = ? "
                    "WHERE id = ?",
                    (now, row["id"]),
                )
                rule = self._row_to_rule(row)
                rule.status = "retired"
                rule.updated_at = now
                retired.append(rule)
            conn.commit()
        return retired

    def _enforce_active_cap(
        self, protected_id: str | None = None
    ) -> list[PlaybookRule]:
        """Retire weakest active rules when active count exceeds max_active_rules."""
        active = self.list_rules(status="active")
        if len(active) <= self.max_active_rules:
            return []
        # Sort weakest first, keeping protected_id safe
        candidates = [r for r in active if r.id != protected_id]
        candidates.sort(key=lambda r: (r.confidence, r.win_delta, -r.matches_observed))
        to_retire = candidates[: len(active) - self.max_active_rules]
        now = _utc_now()
        with self._connect() as conn:
            for rule in to_retire:
                conn.execute(
                    "UPDATE bg_playbook_rules SET status = 'retired', updated_at = ? "
                    "WHERE id = ?",
                    (now, rule.id),
                )
                rule.status = "retired"
                rule.updated_at = now
            conn.commit()
        return to_retire

    def to_supabase_rows(self) -> list[dict[str, Any]]:
        return [r.to_supabase_row() for r in self.list_rules()]
