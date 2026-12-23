//! Offline card metadata (port of `cards.py`'s `CardInfo` + `BUILTIN_CARDS`).
//!
//! Dropped: the HearthstoneJSON cache loader (`BG_CARDS_JSON`, `~/.cache`) —
//! unknown cards resolve to the log's entity name or the card id.

use serde::{Deserialize, Serialize};

/// Compact metadata for one Battlegrounds card.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardInfo {
    pub card_id: String,
    pub name: String,
    /// `MINION`, `SPELL`, `HERO`, `HERO_POWER`, `GAME_MODE_BUTTON`, ...
    pub card_type: String,
    pub minion_type: String,
    pub tech_level: i32,
    pub text: String,
}

/// `(card_id, name, card_type, minion_type, tech_level, text)`.
type Row = (&'static str, &'static str, &'static str, &'static str, i32, &'static str);

const BUILTIN: &[Row] = &[
    ("TB_BaconShop_HERO_16", "A. F. Kay", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_18", "Patches the Pirate", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_22", "The Lich King", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_23", "Shudderwock", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_27", "Sindragosa", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_36", "Dancin' Deryl", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_41", "Reno Jackson", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_49", "Millhouse Manastorm", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_56", "Alexstrasza", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_59", "Aranna Starseeker", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_70", "Mr. Bigglesworth", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_75", "Chenvaala", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_90", "C'Thun", "HERO", "", 0, ""),
    ("TB_BaconShop_HERO_PH", "Bartender Bob", "HERO", "", 0, ""),
    ("TB_BaconShopBob", "Bartender Bob", "HERO", "", 0, ""),
    ("TB_BaconShop_HP_022", "Reborn Rites", "HERO_POWER", "", 0, "Give a friendly minion Reborn for next combat."),
    (
        "TB_BaconShop_HP_044",
        "Procrastinate",
        "HERO_POWER",
        "",
        0,
        "Passive: Skip your first two turns. Start with two Tier 3 minions.",
    ),
    (
        "TB_BaconShop_HP_065",
        "Queen of Dragons",
        "HERO_POWER",
        "",
        0,
        "Passive: After you upgrade to Tier 5, Discover two Dragons.",
    ),
    ("TB_BaconShop_8p_Reroll_Button", "Refresh", "GAME_MODE_BUTTON", "", 0, ""),
    ("TB_BaconShop_LockAll_Button", "Freeze", "GAME_MODE_BUTTON", "", 0, ""),
    ("TB_BaconShopTechUp02_Button", "Tavern Tier 2", "GAME_MODE_BUTTON", "", 0, ""),
    ("TB_BaconShopTechUp03_Button", "Tavern Tier 3", "GAME_MODE_BUTTON", "", 0, ""),
    ("TB_BaconShopTechUp04_Button", "Tavern Tier 4", "GAME_MODE_BUTTON", "", 0, ""),
    ("TB_BaconShopTechUp05_Button", "Tavern Tier 5", "GAME_MODE_BUTTON", "", 0, ""),
    ("TB_BaconShopTechUp06_Button", "Tavern Tier 6", "GAME_MODE_BUTTON", "", 0, ""),
    ("GAME_005", "The Coin", "SPELL", "", 0, "Gain 1 Gold this turn only."),
    ("BG20_GEM", "Blood Gem", "SPELL", "", 0, "Give a friendly minion +1/+1."),
    ("TB_BaconShop_Triples_01", "Triple Reward", "SPELL", "", 0, "Discover a minion from the next Tavern Tier."),
    ("BG28_800", "Tavern Coin", "SPELL", "", 1, "Gain 1 Gold."),
    ("BG28_801", "Pointy Arrow", "SPELL", "", 1, "Give a minion +4 Attack."),
    ("CFM_315", "Alleycat", "MINION", "Beast", 1, "Battlecry: Summon a 1/1 Cat."),
    ("CFM_315t", "Tabbycat", "MINION", "Beast", 1, ""),
    ("BGS_004", "Wrath Weaver", "MINION", "", 1, "After you play a Demon, deal 1 damage to your hero and gain +2/+1."),
    ("BGS_019", "Red Whelp", "MINION", "Dragon", 1, ""),
    ("BGS_028", "Deck Swabbie", "MINION", "Pirate", 1, "Battlecry: Reduce the cost of upgrading Bob's Tavern by (1)."),
    ("BGS_061", "Scallywag", "MINION", "Pirate", 1, ""),
    ("BGS_115", "Sellemental", "MINION", "Elemental", 1, "When you sell this, add a 2/2 Elemental to your hand."),
    ("BGS_115t", "Water Droplet", "MINION", "Elemental", 1, ""),
    ("BGS_116", "Refreshing Anomaly", "MINION", "Elemental", 1, ""),
    ("BG20_100", "Sun-Bacon Relaxer", "MINION", "Quilboar", 1, "When you sell this, gain 2 Blood Gems."),
    ("BG20_102", "Razorfen Geomancer", "MINION", "Quilboar", 1, "Battlecry: Gain a Blood Gem."),
    ("BG21_000", "Swampstriker", "MINION", "Murloc", 1, ""),
    ("BG21_015", "Impatient Doomsayer", "MINION", "", 3, ""),
    ("BG22_001", "Picky Eater", "MINION", "Demon", 1, ""),
    ("BG23_000", "Mini-Myrmidon", "MINION", "Naga", 1, ""),
    ("BG24_001", "Risen Rider", "MINION", "Undead", 1, ""),
    ("GVG_027", "Iron Sensei", "MINION", "Mech", 3, ""),
    ("BGS_071", "Deflect-o-Bot", "MINION", "Mech", 3, ""),
    ("BGS_009", "Lightfang Enforcer", "MINION", "", 5, ""),
    ("EX1_103", "Coldlight Seer", "MINION", "Murloc", 3, ""),
    ("LOE_077", "Brann Bronzebeard", "MINION", "", 5, ""),
    ("FP1_031", "Titus Rivendare", "MINION", "", 5, ""),
];

/// Resolves `card_id` from the built-in table; unknown ids fall back to
/// `fallback_name` (unless it is an `UNKNOWN ENTITY` placeholder), then the id.
pub fn resolve_card(card_id: &str, fallback_name: &str) -> CardInfo {
    if !card_id.is_empty()
        && let Some(&(id, name, card_type, minion_type, tech_level, text)) = BUILTIN.iter().find(|row| row.0 == card_id)
    {
        return CardInfo {
            card_id: id.into(),
            name: name.into(),
            card_type: card_type.into(),
            minion_type: minion_type.into(),
            tech_level,
            text: text.into(),
        };
    }
    let fallback = fallback_name.trim();
    let name = if !fallback.is_empty() && !fallback_name.contains("UNKNOWN ENTITY") {
        fallback.to_string()
    } else if card_id.is_empty() {
        "Unknown".to_string()
    } else {
        card_id.to_string()
    };
    CardInfo {
        card_id: if card_id.is_empty() { "UNKNOWN".into() } else { card_id.into() },
        name,
        card_type: "MINION".into(),
        minion_type: String::new(),
        tech_level: 0,
        text: String::new(),
    }
}
