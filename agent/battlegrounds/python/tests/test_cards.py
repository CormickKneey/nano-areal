from __future__ import annotations

import json
from pathlib import Path

import pytest

from skydive.cards import BUILTIN_CARDS, CardDatabase, CardInfo


@pytest.fixture
def no_default_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("BG_CARDS_JSON", str(tmp_path / "absent.json"))


def _write_cache(path: Path, entries) -> Path:
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_builtin_cards_resolve_without_cache(tmp_path):
    db = CardDatabase(cache_path=tmp_path / "nonexistent.json")
    assert db.get_name("CFM_315") == "Alleycat"
    assert db.resolve("TB_BaconShop_HERO_22") == CardInfo(
        "TB_BaconShop_HERO_22", "The Lich King", "HERO"
    )
    for card_id, info in BUILTIN_CARDS.items():
        assert db.resolve(card_id) == info


@pytest.mark.parametrize(
    ("card_id", "fallback", "expected"),
    [
        ("BG99_CUSTOM_XYZ", "", CardInfo("BG99_CUSTOM_XYZ", "BG99_CUSTOM_XYZ")),
        ("BG99_CUSTOM_XYZ", "  Turbo  ", CardInfo("BG99_CUSTOM_XYZ", "Turbo")),
        (
            "BG99_CUSTOM_XYZ",
            "UNKNOWN ENTITY [cardType=INVALID]",
            CardInfo("BG99_CUSTOM_XYZ", "BG99_CUSTOM_XYZ"),
        ),
        ("", "", CardInfo("UNKNOWN", "Unknown")),
        ("", "Named", CardInfo("UNKNOWN", "Named")),
    ],
)
def test_unknown_card_resolves_to_fallback_name_or_id(
    tmp_path, card_id, fallback, expected
):
    db = CardDatabase(cache_path=tmp_path / "nonexistent.json")
    assert db.resolve(card_id, fallback_name=fallback) == expected
    assert db.get_name(card_id, fallback_name=fallback) == expected.name


def test_cache_entries_extend_and_override_builtins(tmp_path):
    cache = _write_cache(
        tmp_path / "cards.json",
        [
            {
                "id": "BG99_CUSTOM_XYZ",
                "name": "Turbo Murloc",
                "type": "MINION",
                "races": ["MURLOC", "BEAST"],
                "techLevel": 4,
                "text": "<b>Battlecry:</b> Give\n+2/+2.",
            },
            {"id": "BG99_SINGLE", "race": "DRAGON"},
            {"id": "CFM_315", "name": "Alleycat Override", "type": "MINION"},
        ],
    )
    db = CardDatabase(cache_path=cache)
    custom = db.resolve("BG99_CUSTOM_XYZ")
    assert custom == CardInfo(
        "BG99_CUSTOM_XYZ",
        "Turbo Murloc",
        "MINION",
        "Murloc/Beast",
        4,
        "Battlecry: Give +2/+2.",
    )
    assert db.resolve("BG99_SINGLE") == CardInfo(
        "BG99_SINGLE", "BG99_SINGLE", "MINION", "Dragon", 0, ""
    )
    assert db.get_name("CFM_315") == "Alleycat Override"
    assert db.get_name("TB_BaconShop_HERO_22") == "The Lich King"


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        json.dumps({"id": "BG99_X", "name": "Dict Root"}),
        json.dumps([1, "x", None, {"name": "no id"}, {"id": ""}, {"id": 5}]),
    ],
)
def test_malformed_cache_falls_back_to_builtins(tmp_path, content):
    cache = tmp_path / "cards.json"
    cache.write_text(content, encoding="utf-8")
    db = CardDatabase(cache_path=cache)
    assert db.get_name("CFM_315") == "Alleycat"
    assert db.get_name("BG99_X") == "BG99_X"


def test_env_var_selects_cache_when_no_path_given(monkeypatch, tmp_path):
    cache = _write_cache(tmp_path / "env.json", [{"id": "BG99_ENV", "name": "Env"}])
    monkeypatch.setenv("BG_CARDS_JSON", str(cache))
    assert CardDatabase().get_name("BG99_ENV") == "Env"


def test_explicit_path_wins_over_env_var(monkeypatch, tmp_path):
    env_cache = _write_cache(tmp_path / "env.json", [{"id": "BG99", "name": "Env"}])
    explicit = _write_cache(tmp_path / "x.json", [{"id": "BG99", "name": "Explicit"}])
    monkeypatch.setenv("BG_CARDS_JSON", str(env_cache))
    assert CardDatabase(cache_path=explicit).get_name("BG99") == "Explicit"
    assert CardDatabase(cache_path=str(explicit)).get_name("BG99") == "Explicit"


def test_cache_is_read_lazily_on_first_resolve(tmp_path, no_default_cache):
    cache = tmp_path / "late.json"
    db = CardDatabase(cache_path=cache)
    _write_cache(cache, [{"id": "BG99_LATE", "name": "Late"}])
    assert db.get_name("BG99_LATE") == "Late"
    cache.write_text("[]", encoding="utf-8")
    assert db.get_name("BG99_LATE") == "Late"
