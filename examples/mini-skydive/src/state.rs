//! Structured Battlegrounds snapshot (port of `power_log.py`'s
//! `BattlegroundsState`, `HeroState`, `MinionState`, `HandCardState`,
//! `DiscoverOption`, `TimewarpedOffer`). Dropped: `mmr_before/after`.

use serde::{Deserialize, Serialize};

/// Standard initial upgrade cost from the given tavern tier to the next one.
pub fn default_upgrade_cost(tier: i32) -> i32 {
    match tier {
        1 => 5,
        2 => 7,
        3 => 8,
        4 | 5 => 10,
        _ => 0,
    }
}

/// Match phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    #[default]
    Lobby,
    HeroSelect,
    Recruiting,
    Combat,
    GameOver,
}

impl Phase {
    /// Python string form (`"recruiting"`, ...).
    pub fn as_str(self) -> &'static str {
        match self {
            Phase::Lobby => "lobby",
            Phase::HeroSelect => "hero_select",
            Phase::Recruiting => "recruiting",
            Phase::Combat => "combat",
            Phase::GameOver => "game_over",
        }
    }
}

/// The local player's hero and hero power.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeroState {
    pub entity_id: u32,
    pub card_id: String,
    pub name: String,
    pub health: i32,
    pub max_health: i32,
    pub armor: i32,
    pub damage: i32,
    pub hero_power_id: Option<u32>,
    pub hero_power_card_id: String,
    pub hero_power_name: String,
    pub hero_power_cost: i32,
    pub hero_power_exhausted: bool,
    pub hero_power_passive: bool,
}

impl HeroState {
    /// `max(0, health) + max(0, armor)`.
    pub fn effective_hp(&self) -> i32 {
        self.health.max(0) + self.armor.max(0)
    }
}

/// A minion on the board or in Bob's shop.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinionState {
    pub entity_id: u32,
    pub card_id: String,
    pub name: String,
    /// 1-based zone position.
    pub position: i32,
    pub atk: i32,
    pub health: i32,
    pub max_health: i32,
    pub cost: i32,
    pub tech_level: i32,
    pub minion_type: String,
    pub keywords: Vec<String>,
    pub frozen: bool,
    pub golden: bool,
    pub card_type: String,
}

impl Default for MinionState {
    fn default() -> Self {
        Self {
            entity_id: 0,
            card_id: String::new(),
            name: String::new(),
            position: 0,
            atk: 0,
            health: 0,
            max_health: 0,
            cost: 3,
            tech_level: 1,
            minion_type: String::new(),
            keywords: Vec::new(),
            frozen: false,
            golden: false,
            card_type: "MINION".into(),
        }
    }
}

impl MinionState {
    /// Minion with Python's defaults (cost 3, tier 1, `max_health = health`).
    pub fn new(entity_id: u32, card_id: &str, name: &str, position: i32, atk: i32, health: i32) -> Self {
        Self {
            entity_id,
            card_id: card_id.into(),
            name: name.into(),
            position,
            atk,
            health,
            max_health: health,
            ..Self::default()
        }
    }
}

/// A card in the local player's hand.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandCard {
    pub entity_id: u32,
    pub card_id: String,
    pub name: String,
    pub position: i32,
    pub card_type: String,
    pub cost: i32,
    pub atk: i32,
    pub health: i32,
    pub minion_type: String,
    pub keywords: Vec<String>,
    pub needs_target: bool,
}

impl Default for HandCard {
    fn default() -> Self {
        Self {
            entity_id: 0,
            card_id: String::new(),
            name: String::new(),
            position: 0,
            card_type: "MINION".into(),
            cost: 0,
            atk: 0,
            health: 0,
            minion_type: String::new(),
            keywords: Vec::new(),
            needs_target: false,
        }
    }
}

impl HandCard {
    /// Minion card (cost 0, as bought minions are in BG).
    pub fn minion(entity_id: u32, card_id: &str, name: &str, position: i32, atk: i32, health: i32) -> Self {
        Self { entity_id, card_id: card_id.into(), name: name.into(), position, atk, health, ..Self::default() }
    }
}

/// One discover / hero-select option.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoverOption {
    pub entity_id: u32,
    pub card_id: String,
    pub name: String,
    /// 0-based option index.
    pub index: usize,
    pub card_type: String,
    pub atk: i32,
    pub health: i32,
    pub text: String,
}

/// One offer of the Special/Timewarped Tavern (paid with Chronum).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimewarpedOffer {
    pub entity_id: u32,
    pub card_id: String,
    pub name: String,
    pub index: usize,
    pub card_type: String,
    pub cost: i32,
    pub atk: i32,
    pub health: i32,
    pub tech_level: i32,
    pub minion_type: String,
    pub keywords: Vec<String>,
    pub text: String,
}

/// Snapshot of a Battlegrounds match from the local player's view.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameState {
    pub game_id: String,
    /// Battlegrounds turn (1-based once recruiting starts).
    pub turn: u32,
    pub phase: Phase,
    pub local_player_id: u32,
    pub bob_player_id: u32,
    pub hero: Option<HeroState>,
    pub gold: i32,
    pub max_gold: i32,
    pub tavern_tier: i32,
    pub upgrade_cost: i32,
    pub refresh_cost: i32,
    pub board: Vec<MinionState>,
    pub hand: Vec<HandCard>,
    pub shop: Vec<MinionState>,
    pub discover_options: Vec<DiscoverOption>,
    pub is_timewarped_shop: bool,
    pub timewarped_cards: Vec<TimewarpedOffer>,
    pub chronum_left: i32,
    pub chronum_max: i32,
    pub shop_frozen: bool,
    /// `dealt - taken` of the last combat.
    pub last_combat_hp_delta: i32,
    pub last_player_damage_taken: i32,
    pub last_opponent_damage_dealt: i32,
    /// Final placement 1..=8 once known.
    pub placement: Option<u8>,
}

impl Default for GameState {
    fn default() -> Self {
        Self {
            game_id: "bg-0".into(),
            turn: 0,
            phase: Phase::Lobby,
            local_player_id: 1,
            bob_player_id: 2,
            hero: None,
            gold: 0,
            max_gold: 0,
            tavern_tier: 1,
            upgrade_cost: 5,
            refresh_cost: 1,
            board: Vec::new(),
            hand: Vec::new(),
            shop: Vec::new(),
            discover_options: Vec::new(),
            is_timewarped_shop: false,
            timewarped_cards: Vec::new(),
            chronum_left: 0,
            chronum_max: 0,
            shop_frozen: false,
            last_combat_hp_delta: 0,
            last_player_damage_taken: 0,
            last_opponent_damage_dealt: 0,
            placement: None,
        }
    }
}
