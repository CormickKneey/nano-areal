"""Offline-safe card metadata resolver for Hearthstone Battlegrounds."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CACHE_PATHS = (
    Path.home() / ".cache" / "nano-areal" / "cards.json",
    Path.home() / ".cache" / "nano-areal" / "cards.collectible.json",
)


@dataclass(frozen=True)
class CardInfo:
    """Compact metadata for a Hearthstone Battlegrounds card."""

    card_id: str
    name: str
    card_type: str = "MINION"
    minion_type: str = ""
    tech_level: int = 0
    text: str = ""


# Built-in fallback metadata for common Battlegrounds heroes, buttons, spells,
# and representative minions so offline runs and tests stay readable.
BUILTIN_CARDS: dict[str, CardInfo] = {
    # Heroes
    "TB_BaconShop_HERO_16": CardInfo("TB_BaconShop_HERO_16", "A. F. Kay", "HERO"),
    "TB_BaconShop_HERO_18": CardInfo(
        "TB_BaconShop_HERO_18", "Patches the Pirate", "HERO"
    ),
    "TB_BaconShop_HERO_22": CardInfo("TB_BaconShop_HERO_22", "The Lich King", "HERO"),
    "TB_BaconShop_HERO_23": CardInfo("TB_BaconShop_HERO_23", "Shudderwock", "HERO"),
    "TB_BaconShop_HERO_27": CardInfo("TB_BaconShop_HERO_27", "Sindragosa", "HERO"),
    "TB_BaconShop_HERO_36": CardInfo("TB_BaconShop_HERO_36", "Dancin' Deryl", "HERO"),
    "TB_BaconShop_HERO_41": CardInfo("TB_BaconShop_HERO_41", "Reno Jackson", "HERO"),
    "TB_BaconShop_HERO_49": CardInfo(
        "TB_BaconShop_HERO_49", "Millhouse Manastorm", "HERO"
    ),
    "TB_BaconShop_HERO_56": CardInfo("TB_BaconShop_HERO_56", "Alexstrasza", "HERO"),
    "TB_BaconShop_HERO_59": CardInfo(
        "TB_BaconShop_HERO_59", "Aranna Starseeker", "HERO"
    ),
    "TB_BaconShop_HERO_70": CardInfo(
        "TB_BaconShop_HERO_70", "Mr. Bigglesworth", "HERO"
    ),
    "TB_BaconShop_HERO_75": CardInfo("TB_BaconShop_HERO_75", "Chenvaala", "HERO"),
    "TB_BaconShop_HERO_90": CardInfo("TB_BaconShop_HERO_90", "C'Thun", "HERO"),
    "TB_BaconShop_HERO_PH": CardInfo("TB_BaconShop_HERO_PH", "Bartender Bob", "HERO"),
    "TB_BaconShopBob": CardInfo("TB_BaconShopBob", "Bartender Bob", "HERO"),
    # Hero powers & Tavern controls
    "TB_BaconShop_HP_022": CardInfo(
        "TB_BaconShop_HP_022",
        "Reborn Rites",
        "HERO_POWER",
        text="Give a friendly minion Reborn for next combat.",
    ),
    "TB_BaconShop_HP_044": CardInfo(
        "TB_BaconShop_HP_044",
        "Procrastinate",
        "HERO_POWER",
        text="Passive: Skip your first two turns. Start with two Tier 3 minions.",
    ),
    "TB_BaconShop_HP_065": CardInfo(
        "TB_BaconShop_HP_065",
        "Queen of Dragons",
        "HERO_POWER",
        text="Passive: After you upgrade to Tier 5, Discover two Dragons.",
    ),
    "TB_BaconShop_8p_Reroll_Button": CardInfo(
        "TB_BaconShop_8p_Reroll_Button", "Refresh", "GAME_MODE_BUTTON"
    ),
    "TB_BaconShop_LockAll_Button": CardInfo(
        "TB_BaconShop_LockAll_Button", "Freeze", "GAME_MODE_BUTTON"
    ),
    "TB_BaconShopTechUp02_Button": CardInfo(
        "TB_BaconShopTechUp02_Button", "Tavern Tier 2", "GAME_MODE_BUTTON"
    ),
    "TB_BaconShopTechUp03_Button": CardInfo(
        "TB_BaconShopTechUp03_Button", "Tavern Tier 3", "GAME_MODE_BUTTON"
    ),
    "TB_BaconShopTechUp04_Button": CardInfo(
        "TB_BaconShopTechUp04_Button", "Tavern Tier 4", "GAME_MODE_BUTTON"
    ),
    "TB_BaconShopTechUp05_Button": CardInfo(
        "TB_BaconShopTechUp05_Button", "Tavern Tier 5", "GAME_MODE_BUTTON"
    ),
    "TB_BaconShopTechUp06_Button": CardInfo(
        "TB_BaconShopTechUp06_Button", "Tavern Tier 6", "GAME_MODE_BUTTON"
    ),
    # Tokens & Spells
    "GAME_005": CardInfo(
        "GAME_005", "The Coin", "SPELL", text="Gain 1 Gold this turn only."
    ),
    "BG20_GEM": CardInfo(
        "BG20_GEM", "Blood Gem", "SPELL", text="Give a friendly minion +1/+1."
    ),
    "TB_BaconShop_Triples_01": CardInfo(
        "TB_BaconShop_Triples_01",
        "Triple Reward",
        "SPELL",
        text="Discover a minion from the next Tavern Tier.",
    ),
    "BG28_800": CardInfo(
        "BG28_800", "Tavern Coin", "SPELL", tech_level=1, text="Gain 1 Gold."
    ),
    "BG28_801": CardInfo(
        "BG28_801",
        "Pointy Arrow",
        "SPELL",
        tech_level=1,
        text="Give a minion +4 Attack.",
    ),
    # Classic / Representative BG Minions
    "CFM_315": CardInfo(
        "CFM_315", "Alleycat", "MINION", "Beast", 1, "Battlecry: Summon a 1/1 Cat."
    ),
    "CFM_315t": CardInfo("CFM_315t", "Tabbycat", "MINION", "Beast", 1),
    "BGS_004": CardInfo(
        "BGS_004",
        "Wrath Weaver",
        "MINION",
        "",
        1,
        "After you play a Demon, deal 1 damage to your hero and gain +2/+1.",
    ),
    "BGS_019": CardInfo("BGS_019", "Red Whelp", "MINION", "Dragon", 1),
    "BGS_028": CardInfo(
        "BGS_028",
        "Deck Swabbie",
        "MINION",
        "Pirate",
        1,
        "Battlecry: Reduce the cost of upgrading Bob's Tavern by (1).",
    ),
    "BGS_061": CardInfo("BGS_061", "Scallywag", "MINION", "Pirate", 1),
    "BGS_115": CardInfo(
        "BGS_115",
        "Sellemental",
        "MINION",
        "Elemental",
        1,
        "When you sell this, add a 2/2 Elemental to your hand.",
    ),
    "BGS_115t": CardInfo("BGS_115t", "Water Droplet", "MINION", "Elemental", 1),
    "BGS_116": CardInfo("BGS_116", "Refreshing Anomaly", "MINION", "Elemental", 1),
    "BG20_100": CardInfo(
        "BG20_100",
        "Sun-Bacon Relaxer",
        "MINION",
        "Quilboar",
        1,
        "When you sell this, gain 2 Blood Gems.",
    ),
    "BG20_102": CardInfo(
        "BG20_102",
        "Razorfen Geomancer",
        "MINION",
        "Quilboar",
        1,
        "Battlecry: Gain a Blood Gem.",
    ),
    "BG21_000": CardInfo("BG21_000", "Swampstriker", "MINION", "Murloc", 1),
    "BG21_015": CardInfo("BG21_015", "Impatient Doomsayer", "MINION", "", 3),
    "BG22_001": CardInfo("BG22_001", "Picky Eater", "MINION", "Demon", 1),
    "BG23_000": CardInfo("BG23_000", "Mini-Myrmidon", "MINION", "Naga", 1),
    "BG24_001": CardInfo("BG24_001", "Risen Rider", "MINION", "Undead", 1),
    "GVG_027": CardInfo("GVG_027", "Iron Sensei", "MINION", "Mech", 3),
    "BGS_071": CardInfo("BGS_071", "Deflect-o-Bot", "MINION", "Mech", 3),
    "BGS_009": CardInfo("BGS_009", "Lightfang Enforcer", "MINION", "", 5),
    "EX1_103": CardInfo("EX1_103", "Coldlight Seer", "MINION", "Murloc", 3),
    "LOE_077": CardInfo("LOE_077", "Brann Bronzebeard", "MINION", "", 5),
    "FP1_031": CardInfo("FP1_031", "Titus Rivendare", "MINION", "", 5),
}


class CardDatabase:
    """Resolves card IDs using local HearthstoneJSON cache + built-in fallback.

    Never performs network calls and never raises on missing/corrupt cache files.
    """

    def __init__(self, cache_path: Path | str | None = None):
        self._cards: dict[str, CardInfo] = dict(BUILTIN_CARDS)
        self._cache_path: Path | None = None
        self._loaded_cache = False

        if cache_path is not None:
            self._cache_path = Path(cache_path)
        else:
            env_path = os.environ.get("BG_CARDS_JSON")
            if env_path:
                self._cache_path = Path(env_path)
            else:
                for candidate in DEFAULT_CACHE_PATHS:
                    if candidate.is_file():
                        self._cache_path = candidate
                        break

    def _ensure_loaded(self) -> None:
        if self._loaded_cache:
            return
        self._loaded_cache = True
        if self._cache_path is None or not self._cache_path.is_file():
            return
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, list):
            return
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            card_id = entry.get("id")
            if not isinstance(card_id, str) or not card_id:
                continue
            name = str(entry.get("name") or card_id)
            card_type = str(entry.get("type") or "MINION")
            races = entry.get("races")
            if isinstance(races, list) and races:
                minion_type = "/".join(str(r).title() for r in races if r)
            else:
                minion_type = str(entry.get("race") or "").title()
            tech_level = int(entry.get("techLevel") or 0)
            text = _strip_html(str(entry.get("text") or ""))
            self._cards[card_id] = CardInfo(
                card_id=card_id,
                name=name,
                card_type=card_type,
                minion_type=minion_type,
                tech_level=tech_level,
                text=text,
            )

    def resolve(self, card_id: str, fallback_name: str = "") -> CardInfo:
        """Resolve a card_id to CardInfo; gracefully falls back to card_id offline."""
        self._ensure_loaded()
        if card_id and card_id in self._cards:
            return self._cards[card_id]
        name = (
            fallback_name.strip()
            if fallback_name and "UNKNOWN ENTITY" not in fallback_name
            else (card_id or "Unknown")
        )
        return CardInfo(card_id=card_id or "UNKNOWN", name=name)

    def get_name(self, card_id: str, fallback_name: str = "") -> str:
        return self.resolve(card_id, fallback_name=fallback_name).name


def _strip_html(text: str) -> str:
    """Remove simple HearthstoneJSON markup tags like <b>, <i>, $/#, and newlines."""
    if not text:
        return ""
    out: list[str] = []
    in_tag = False
    for ch in text:
        if ch == "<":
            in_tag = True
        elif ch == ">":
            in_tag = False
        elif not in_tag:
            out.append(" " if ch in ("\n", "\r") else ch)
    return " ".join("".join(out).split())
