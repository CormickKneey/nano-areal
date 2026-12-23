//! Deterministic offline Battlegrounds mini-game (port of `agent.py`'s
//! `DryRunMatchSimulator`, extended into an 8-player lobby so that the final
//! placement depends on the agent's actions).
//!
//! Kept from Python: the 8-card shop pool, shop size `min(6, 2 + tier)` with
//! stats `+tier-1` and cost 3, starting hero (Lich King 30 HP + 8 armor,
//! "Reborn Rites" 0g), gold curve `min(10, 2 + turn)`, upgrade costs with the
//! per-turn −1 discount, sell +1g, reorder swap, the board power formula
//! `Σ(atk + health) + 2·tier`, ±15 clamped combat delta with armor absorbing
//! damage first, and game over at `max_turns` or 0 HP.
//!
//! Extensions (documented deviations):
//! * 7 seeded bot opponents (38 effective HP, skill in `[0.35, 0.95)`). Each
//!   turn a bot upgrades with probability `skill / 2` when affordable, then
//!   keeps buying (3g) while a roll is below `skill`; a skilled roll takes the
//!   strongest card of a `min(6, 2 + tier)` shop, otherwise a random one. Bot
//!   power = `Σ(atk + health + 2·(tier − 1)) + 2·tier` (+2 hero power once it
//!   has a minion, mirroring the agent's Reborn bonus).
//! * The agent fights alive bots round-robin, the others pair up. Combat delta
//!   is `clamp(power − opp_power + noise(−3..=3), ±15)`; the loser takes `|delta|`.
//! * Placement: dying → `1 + alive bots`; last survivor → 1; at `max_turns` →
//!   `1 + alive bots stronger than the agent`, strength = `power + effective_hp / 4`
//!   (Python's threshold table is replaced by this ranking).
//! * Reborn (hero power) adds +2 combat power per minion.
//! * Freeze lasts one turn (the shop is kept once and unfrozen), as in the real game.
//! * Separate PRNG streams for the shop and the lobby, so rerolls do not
//!   change opponents. Game ids are `bg-sim-<seed>`.

use serde::{Deserialize, Serialize};

use crate::prompt::{ActionType, LegalAction, generate_legal_actions};
use crate::rng::SplitMix64;
use crate::state::{GameState, HandCard, HeroState, MinionState, Phase, default_upgrade_cost};

/// `(card_id, name, atk, health, tribe, tier)` shop pool from v0.2.
pub const SHOP_POOL: [(&str, &str, i32, i32, &str, i32); 8] = [
    ("CFM_315", "Alleycat", 1, 1, "Beast", 1),
    ("BGS_115", "Sellemental", 2, 2, "Elemental", 1),
    ("BGS_028", "Deck Swabbie", 2, 2, "Pirate", 1),
    ("BG20_100", "Sun-Bacon Relaxer", 1, 2, "Quilboar", 1),
    ("BG21_000", "Swampstriker", 1, 4, "Murloc", 1),
    ("BGS_019", "Red Whelp", 1, 2, "Dragon", 1),
    ("BGS_071", "Deflect-o-Bot", 3, 2, "Mech", 3),
    ("BG24_001", "Risen Rider", 2, 1, "Undead", 1),
];

const BOT_NAMES: [&str; 7] = [
    "A. F. Kay",
    "Patches the Pirate",
    "Shudderwock",
    "Sindragosa",
    "Reno Jackson",
    "Millhouse Manastorm",
    "Alexstrasza",
];

/// Simulator configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimConfig {
    pub seed: u64,
    /// Game ends after the combat of this turn (Python default 3).
    pub max_turns: u32,
    /// Number of bot opponents (0..=7).
    pub opponents: usize,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self { seed: 42, max_turns: 3, opponents: 7 }
    }
}

/// A scripted lobby opponent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BotOpponent {
    pub name: String,
    /// Effective HP (health + armor).
    pub health: i32,
    pub tier: i32,
    pub upgrade_cost: i32,
    /// Per-minion combat power (`atk + health`).
    pub minions: Vec<i32>,
    /// Probability-like aggressiveness in `[0.35, 0.95)`.
    pub skill: f64,
}

impl BotOpponent {
    /// `Σ minion power + 2·tier`, +2 hero power bonus once the board is non-empty.
    pub fn power(&self) -> i32 {
        let hero_power = if self.minions.is_empty() { 0 } else { 2 };
        self.minions.iter().sum::<i32>() + 2 * self.tier + hero_power
    }
    pub fn alive(&self) -> bool {
        self.health > 0
    }
}

/// Deterministic mini Battlegrounds match.
#[derive(Clone, Debug)]
pub struct Simulator {
    config: SimConfig,
    shop_rng: SplitMix64,
    lobby_rng: SplitMix64,
    next_eid: u32,
    state: GameState,
    bots: Vec<BotOpponent>,
}

impl Simulator {
    /// New match at turn 1 (recruiting) with a rolled shop.
    pub fn new(config: SimConfig) -> Self {
        let mut lobby_rng = SplitMix64::new(config.seed ^ 0x5EED_B07B_07B0_75EE);
        let bots = BOT_NAMES
            .iter()
            .take(config.opponents.min(7))
            .map(|name| BotOpponent {
                name: (*name).into(),
                health: 38,
                tier: 1,
                upgrade_cost: 5,
                minions: Vec::new(),
                skill: lobby_rng.uniform(0.35, 0.95),
            })
            .collect();
        let hero = HeroState {
            entity_id: 64,
            card_id: "TB_BaconShop_HERO_22".into(),
            name: "The Lich King".into(),
            health: 30,
            max_health: 30,
            armor: 8,
            hero_power_id: Some(65),
            hero_power_card_id: "TB_BaconShop_HP_022".into(),
            hero_power_name: "Reborn Rites".into(),
            ..HeroState::default()
        };
        let state = GameState {
            game_id: format!("bg-sim-{}", config.seed),
            turn: 1,
            phase: Phase::Recruiting,
            hero: Some(hero),
            gold: 3,
            max_gold: 3,
            ..GameState::default()
        };
        let mut sim = Self { shop_rng: SplitMix64::new(config.seed), lobby_rng, next_eid: 100, state, bots, config };
        sim.roll_shop();
        sim
    }

    /// Current observable state.
    pub fn state(&self) -> &GameState {
        &self.state
    }

    /// Lobby opponents (for inspection / logging).
    pub fn opponents(&self) -> &[BotOpponent] {
        &self.bots
    }

    /// Configuration this match was created with.
    pub fn config(&self) -> &SimConfig {
        &self.config
    }

    /// True once the match ended (placement is set).
    pub fn is_over(&self) -> bool {
        self.state.phase == Phase::GameOver
    }

    /// Legal actions for the current state.
    pub fn legal_actions(&self) -> Vec<LegalAction> {
        generate_legal_actions(&self.state)
    }

    /// Agent combat power: `Σ(atk + health) + 2·tier + 2·#Reborn`.
    pub fn board_power(&self) -> i32 {
        let s = &self.state;
        let reborn = s.board.iter().filter(|m| m.keywords.iter().any(|k| k == "Reborn")).count() as i32;
        s.board.iter().map(|m| m.atk + m.health).sum::<i32>() + 2 * s.tavern_tier + 2 * reborn
    }

    fn roll_shop(&mut self) {
        let tier = self.state.tavern_tier.max(1);
        let count = (2 + tier).min(6);
        let mut offers = Vec::new();
        for pos in 1..=count {
            let (cid, name, atk, hp, tribe, tech) = SHOP_POOL[self.shop_rng.index(SHOP_POOL.len())];
            self.next_eid += 1;
            offers.push(MinionState {
                minion_type: tribe.into(),
                tech_level: tech,
                ..MinionState::new(self.next_eid, cid, name, pos, atk + tier - 1, hp + tier - 1)
            });
        }
        self.state.shop = offers;
        self.state.shop_frozen = false;
    }

    fn renumber_board(&mut self) {
        for (i, m) in self.state.board.iter_mut().enumerate() {
            m.position = i as i32 + 1;
        }
    }

    /// Applies an action (illegal ones are ignored as in Python); returns the
    /// combat HP delta if it was END_TURN, else 0.
    pub fn apply(&mut self, action: &LegalAction) -> i32 {
        if self.is_over() {
            return 0;
        }
        let p = &action.params;
        let s = &mut self.state;
        match action.action_type {
            ActionType::Buy => {
                let idx = p.shop_index.unwrap_or(usize::MAX);
                if idx < s.shop.len() && s.gold >= s.shop[idx].cost && s.hand.len() < 10 {
                    let m = s.shop.remove(idx);
                    s.gold -= m.cost;
                    s.hand.push(HandCard {
                        minion_type: m.minion_type,
                        keywords: m.keywords,
                        ..HandCard::minion(m.entity_id, &m.card_id, &m.name, s.hand.len() as i32 + 1, m.atk, m.health)
                    });
                }
            }
            ActionType::Play => {
                let idx = p.hand_index.unwrap_or(usize::MAX);
                if idx < s.hand.len() && s.board.len() < 7 {
                    let c = s.hand.remove(idx);
                    let at = p.board_pos.unwrap_or(s.board.len() + 1).saturating_sub(1).min(s.board.len());
                    let minion = MinionState {
                        minion_type: c.minion_type,
                        keywords: c.keywords,
                        ..MinionState::new(c.entity_id, &c.card_id, &c.name, 0, c.atk, c.health)
                    };
                    s.board.insert(at, minion);
                    for (i, h) in s.hand.iter_mut().enumerate() {
                        h.position = i as i32 + 1;
                    }
                    self.renumber_board();
                }
            }
            ActionType::Sell => {
                if let Some(idx) = p.board_index.filter(|&i| i < s.board.len()) {
                    s.board.remove(idx);
                    s.gold = (s.gold + 1).min(10);
                    self.renumber_board();
                }
            }
            ActionType::Reorder => {
                let (i, j) = (p.from_index.unwrap_or(usize::MAX), p.to_index.unwrap_or(usize::MAX));
                if i < s.board.len() && j < s.board.len() {
                    s.board.swap(i, j);
                    self.renumber_board();
                }
            }
            ActionType::Upgrade => {
                if s.tavern_tier < 6 && s.gold >= s.upgrade_cost {
                    s.gold -= s.upgrade_cost;
                    s.tavern_tier += 1;
                    s.upgrade_cost = default_upgrade_cost(s.tavern_tier);
                }
            }
            ActionType::Refresh => {
                if s.gold >= s.refresh_cost {
                    s.gold -= s.refresh_cost;
                    self.roll_shop();
                }
            }
            ActionType::Freeze => {
                s.shop_frozen = !s.shop_frozen;
                let frozen = s.shop_frozen;
                s.shop.iter_mut().for_each(|m| m.frozen = frozen);
            }
            ActionType::HeroPower => {
                if let Some(hero) = s.hero.as_mut()
                    && !hero.hero_power_exhausted
                    && s.gold >= hero.hero_power_cost
                {
                    s.gold -= hero.hero_power_cost;
                    hero.hero_power_exhausted = true;
                    if let Some(first) = s.board.first_mut()
                        && !first.keywords.iter().any(|k| k == "Reborn")
                    {
                        first.keywords.push("Reborn".into());
                    }
                }
            }
            ActionType::EndTurn => return self.resolve_combat_and_advance(),
            ActionType::Discover | ActionType::BuyTimewarped => {}
        }
        0
    }

    fn bots_recruit(&mut self) {
        let gold_max = (2 + self.state.turn as i32).min(10);
        for bot in self.bots.iter_mut().filter(|b| b.alive()) {
            let mut gold = gold_max;
            if bot.tier < 6 && gold >= bot.upgrade_cost && self.lobby_rng.next_f64() < bot.skill * 0.5 {
                gold -= bot.upgrade_cost;
                bot.tier += 1;
                bot.upgrade_cost = default_upgrade_cost(bot.tier) + 1;
            }
            bot.upgrade_cost = (bot.upgrade_cost - 1).max(0);
            while gold >= 3 && self.lobby_rng.next_f64() < bot.skill {
                gold -= 3;
                // Skilled bots pick the strongest of a rolled shop, others a random card.
                let rolls = if self.lobby_rng.next_f64() < bot.skill { (2 + bot.tier).min(6) } else { 1 };
                let best = (0..rolls)
                    .map(|_| {
                        let (_, _, atk, hp, _, _) = SHOP_POOL[self.lobby_rng.index(SHOP_POOL.len())];
                        atk + hp
                    })
                    .max()
                    .unwrap_or(0);
                let power = best + 2 * (bot.tier - 1);
                if bot.minions.len() < 7 {
                    bot.minions.push(power);
                } else if let Some(weakest) = bot.minions.iter_mut().min()
                    && *weakest < power
                {
                    *weakest = power;
                }
            }
        }
    }

    fn noise(&mut self) -> i32 {
        self.lobby_rng.range_inclusive(-3, 3) as i32
    }

    fn resolve_combat_and_advance(&mut self) -> i32 {
        self.bots_recruit();
        let power = self.board_power();
        let alive: Vec<usize> = (0..self.bots.len()).filter(|&i| self.bots[i].alive()).collect();
        let opponent = (!alive.is_empty()).then(|| alive[(self.state.turn as usize - 1) % alive.len()]);
        let opp_power = match opponent {
            Some(i) => self.bots[i].power(),
            None => self.lobby_rng.range_inclusive(2, 5 + 3 * self.state.turn as i64) as i32,
        };
        let delta = (power - opp_power + self.noise()).clamp(-15, 15);

        // Bot-vs-bot pairings, rotated by turn.
        let mut others: Vec<usize> = alive.iter().copied().filter(|&i| Some(i) != opponent).collect();
        if !others.is_empty() {
            let shift = self.state.turn as usize % others.len();
            others.rotate_left(shift);
        }
        for pair in others.chunks(2) {
            if let [a, b] = *pair {
                let d = (self.bots[a].power() - self.bots[b].power() + self.noise()).clamp(-15, 15);
                if d > 0 {
                    self.bots[b].health -= d;
                } else {
                    self.bots[a].health += d;
                }
            }
        }

        let s = &mut self.state;
        s.last_combat_hp_delta = delta;
        s.last_player_damage_taken = (-delta).max(0);
        s.last_opponent_damage_dealt = delta.max(0);
        if let Some(i) = opponent
            && delta > 0
        {
            self.bots[i].health -= delta;
        }
        if delta < 0
            && let Some(hero) = s.hero.as_mut()
        {
            let absorb = hero.armor.min(-delta);
            hero.armor -= absorb;
            hero.damage += -delta - absorb;
            hero.health = (hero.max_health - hero.damage).max(0);
        }

        let hero_hp = s.hero.as_ref().map_or(0, HeroState::effective_hp);
        let hero_dead = s.hero.as_ref().is_some_and(|h| h.health <= 0);
        let alive_bots: Vec<&BotOpponent> = self.bots.iter().filter(|b| b.alive()).collect();
        let placement = if hero_dead {
            Some(1 + alive_bots.len())
        } else if alive_bots.is_empty() && !self.bots.is_empty() {
            Some(1)
        } else if s.turn >= self.config.max_turns {
            let strength = power + hero_hp / 4;
            Some(1 + alive_bots.iter().filter(|b| b.power() + b.health / 4 > strength).count())
        } else {
            None
        };
        if let Some(place) = placement {
            s.phase = Phase::GameOver;
            s.placement = Some(place.min(8) as u8);
            return delta;
        }

        s.turn += 1;
        s.max_gold = (2 + s.turn as i32).min(10);
        s.gold = s.max_gold;
        s.upgrade_cost = (s.upgrade_cost - 1).max(0);
        if let Some(hero) = s.hero.as_mut() {
            hero.hero_power_exhausted = false;
        }
        if s.shop_frozen {
            s.shop_frozen = false;
            s.shop.iter_mut().for_each(|m| m.frozen = false);
        } else {
            self.roll_shop();
        }
        delta
    }
}
