from __future__ import annotations

import math

import pytest

from skydive.playbook import MAX_ACTIVE_RULES, PlaybookRule, PlaybookStore
from skydive.telemetry import TABLE_COLUMNS


@pytest.fixture
def store(tmp_path):
    return PlaybookStore(tmp_path / "nested" / "playbook.sqlite3")


def test_store_creates_parent_dirs_and_starts_empty(tmp_path):
    db = tmp_path / "a" / "b" / "playbook.sqlite3"
    store = PlaybookStore(db)
    assert db.parent.is_dir()
    assert store.max_active_rules == MAX_ACTIVE_RULES == 15
    assert store.list_rules() == []
    assert store.get_active_rules() == []
    assert store.to_supabase_rows() == []


def test_add_rule_normalizes_text_and_clamps_confidence(store):
    rule = store.add_rule(
        "  Buy   early\n tempo  ", confidence=1.7, source_match_id="m1", rule_id="r1"
    )
    assert rule.id == "r1"
    assert rule.rule_text == "Buy early tempo"
    assert rule.confidence == 1.0
    assert rule.status == "active"
    assert rule.matches_observed == 0
    assert rule.win_delta == 0.0
    assert rule.source_match_id == "m1"
    assert rule.created_at == rule.updated_at
    assert store.add_rule("low", confidence=-3).confidence == 0.0
    generated = store.add_rule("auto id")
    assert generated.id.startswith("rule-") and len(generated.id) == len("rule-") + 12


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_add_rule_rejects_blank_text(store, text):
    with pytest.raises(ValueError, match="non-empty"):
        store.add_rule(text)
    assert store.list_rules() == []


def test_get_rule_returns_none_for_unknown_id(store):
    assert store.get_rule("missing") is None


def test_active_cap_retires_weakest_rules(tmp_path):
    store = PlaybookStore(tmp_path / "p.sqlite3", max_active_rules=15)
    added = [store.add_rule(f"Rule #{i}", confidence=0.5 + i * 0.01) for i in range(17)]
    assert len(store.get_active_rules()) == 15
    retired = store.list_rules(status="retired")
    assert {r.id for r in retired} == {added[0].id, added[1].id}
    assert store.get_rule(added[-1].id).status == "active"


def test_active_cap_protects_newly_added_rule(tmp_path):
    store = PlaybookStore(tmp_path / "p.sqlite3", max_active_rules=2)
    store.add_rule("strong a", confidence=0.9)
    store.add_rule("strong b", confidence=0.8)
    weak = store.add_rule("weak newcomer", confidence=0.1)
    assert weak.status == "active"
    assert {r.rule_text for r in store.list_rules(status="active")} == {
        "strong a",
        "weak newcomer",
    }


def test_candidate_rules_do_not_count_toward_cap(tmp_path):
    store = PlaybookStore(tmp_path / "p.sqlite3", max_active_rules=1)
    store.add_rule("active", confidence=0.5)
    store.add_rule("candidate", status="candidate")
    assert [r.rule_text for r in store.list_rules(status="candidate")] == ["candidate"]
    assert [r.rule_text for r in store.get_active_rules()] == ["active"]


def test_get_active_rules_orders_by_ucb_and_respects_limit(tmp_path):
    store = PlaybookStore(tmp_path / "p.sqlite3", max_active_rules=3)
    low = store.add_rule("low", confidence=0.2)
    high = store.add_rule("high", confidence=0.9)
    mid = store.add_rule("mid", confidence=0.5)
    assert [r.id for r in store.get_active_rules()] == [high.id, mid.id, low.id]
    assert [r.id for r in store.get_active_rules(limit=1)] == [high.id]
    assert len(store.get_active_rules(limit=99)) == 3


def test_record_match_outcome_ema_updates_and_retires(store):
    target = store.add_rule("losing rule", confidence=0.5)
    for _ in range(5):
        store.record_match_outcome([target.id], placement=8)
    updated = store.get_rule(target.id)
    assert updated.matches_observed == 5
    assert updated.win_delta < -0.5
    assert updated.confidence < 0.35
    assert updated.status == "retired"


def test_record_match_outcome_first_observation_takes_full_signal(store):
    rule = store.add_rule("r", confidence=0.5)
    [after_win] = store.record_match_outcome([rule.id, rule.id], placement=1)
    assert after_win.matches_observed == 1
    assert after_win.confidence == pytest.approx(1.0)
    assert after_win.win_delta == pytest.approx(1.0)
    [after_loss] = store.record_match_outcome([rule.id], placement=8)
    assert after_loss.matches_observed == 2
    assert after_loss.confidence == pytest.approx(0.5)
    assert after_loss.win_delta == pytest.approx(0.0)


def test_record_match_outcome_ignores_unknown_ids_and_empty_input(store):
    assert store.record_match_outcome([], placement=1) == []
    assert store.record_match_outcome(["ghost"], placement=1) == []


@pytest.mark.parametrize("placement", [0, 9, -1])
def test_record_match_outcome_rejects_invalid_placement(store, placement):
    rule = store.add_rule("r")
    with pytest.raises(ValueError, match="1..8"):
        store.record_match_outcome([rule.id], placement=placement)


def test_record_match_outcome_without_auto_retire_keeps_rule_active(store):
    rule = store.add_rule("r", confidence=0.5)
    for _ in range(6):
        store.record_match_outcome([rule.id], placement=8, auto_retire=False)
    assert store.get_rule(rule.id).status == "active"
    retired = store.retire_underperforming()
    assert [r.id for r in retired] == [rule.id]
    assert retired[0].status == "retired"
    assert store.retire_underperforming() == []


def test_retire_underperforming_requires_min_matches(store):
    rule = store.add_rule("r", confidence=0.1)
    assert store.retire_underperforming(min_matches=1) == []
    store.record_match_outcome([rule.id], placement=8, auto_retire=False)
    assert [r.id for r in store.retire_underperforming(min_matches=1)] == [rule.id]


def test_ucb_score_formula():
    rule = PlaybookRule("r", "t", "active", 0.6, 3, -0.2, None, "c", "u")
    expected = 0.6 + 0.5 * -0.2 + 0.25 * math.sqrt(math.log(10) / 3)
    assert rule.ucb_score(10) == pytest.approx(expected)
    fresh = PlaybookRule("r", "t", "active", 0.5, 0, 0.0, None, "c", "u")
    assert fresh.ucb_score(0, c=1.0) == pytest.approx(0.5 + math.sqrt(math.log(2)))


def test_supabase_rows_match_table_columns(store):
    rule = store.add_rule("r", confidence=0.123456789, source_match_id="m")
    row = store.get_rule(rule.id).to_supabase_row()
    assert tuple(row) == TABLE_COLUMNS["bg_playbook_rules"]
    assert row["confidence"] == 0.123457
    assert row["matches_observed"] == 0
    assert [r["id"] for r in store.to_supabase_rows()] == [rule.id]


def test_store_persists_across_instances(tmp_path):
    db = tmp_path / "p.sqlite3"
    rule = PlaybookStore(db).add_rule("persisted")
    assert PlaybookStore(db).get_rule(rule.id).rule_text == "persisted"
