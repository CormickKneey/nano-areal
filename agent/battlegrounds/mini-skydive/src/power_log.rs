//! Incremental Hearthstone Power.log parser (port of `power_log.py`'s
//! `PowerLogParser`): entities and tags (`FULL_ENTITY`, `SHOW_ENTITY`,
//! `CHANGE_ENTITY`, `HIDE_ENTITY`, `TAG_CHANGE`, `GameEntity`, `Player`),
//! local-player vs. Bartender Bob reconciliation (BattleTag / localized
//! aliases), zones, hero HP/armor/damage, tavern tier and upgrade/refresh
//! buttons, gold (`RESOURCES + TEMP_RESOURCES - RESOURCES_USED`), turn/step,
//! board/hand/shop, discover choices, combat damage accounting, placement and
//! game over, emitting [`LogEvent`]s.
//!
//! Regexes are replaced by small hand-written matchers with the same
//! semantics. Dropped: log-file discovery, the async tailer,
//! `check_log_config`, and the client-animation (`PowerTaskList`,
//! `ChoiceCardMgr`) UI-transition heuristics (not needed for state). The
//! Timewarped Tavern is simplified: while the game entity has
//! `BACON_ALT_TAVERN_IN_PROGRESS=1`, `SETASIDE` cards tagged
//! `IS_A_SHOP_CHOICE_CARD=1` are the offers and timewarped choice entities
//! are not reported as discover options. Game ids are deterministic
//! (`bg-<n>` for the n-th `CREATE_GAME`) instead of random UUIDs.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::cards::resolve_card;
use crate::state::{
    DiscoverOption, GameState, HandCard, HeroState, MinionState, Phase, TimewarpedOffer, default_upgrade_cost,
};

const KEYWORD_TAGS: &[(&str, &str)] = &[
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
];

fn race_name(raw: &str) -> String {
    let mapped = match raw.to_ascii_uppercase().as_str() {
        "14" | "MURLOC" => "Murloc",
        "15" | "DEMON" => "Demon",
        "17" | "MECH" | "MECHANICAL" => "Mech",
        "18" | "ELEMENTAL" => "Elemental",
        "20" | "BEAST" | "PET" => "Beast",
        "21" => "Totem",
        "23" | "PIRATE" => "Pirate",
        "24" | "DRAGON" => "Dragon",
        "26" | "ALL" => "All",
        "43" | "QUILBOAR" => "Quilboar",
        "92" | "NAGA" => "Naga",
        "11" | "UNDEAD" => "Undead",
        _ => "",
    };
    if !mapped.is_empty() {
        return mapped.into();
    }
    let mut out = String::with_capacity(raw.len());
    let mut prev_alpha = false;
    for c in raw.chars() {
        if prev_alpha {
            out.extend(c.to_lowercase())
        } else {
            out.extend(c.to_uppercase())
        }
        prev_alpha = c.is_alphabetic();
    }
    out
}

fn map_card_type(raw: &str) -> &str {
    match raw {
        "1" => "GAME",
        "2" => "PLAYER",
        "3" => "HERO",
        "4" => "MINION",
        "5" => "SPELL",
        "6" => "ENCHANTMENT",
        "7" => "WEAPON",
        "10" => "HERO_POWER",
        "12" => "GAME_MODE_BUTTON",
        other => other,
    }
}

fn map_zone(raw: &str) -> &str {
    match raw {
        "1" => "PLAY",
        "2" => "DECK",
        "3" => "HAND",
        "4" => "GRAVEYARD",
        "5" => "REMOVEDFROMGAME",
        "6" => "SETASIDE",
        "7" => "SECRET",
        other => other,
    }
}

fn as_int(value: Option<&str>, default: i32) -> i32 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn as_bool(value: Option<&str>) -> bool {
    matches!(value, Some("1" | "true" | "True" | "TRUE"))
}

/// Mutable state of one Power.log entity.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Entity {
    id: u32,
    card_id: String,
    name: String,
    tags: HashMap<String, String>,
}

impl Entity {
    fn tag(&self, tag: &str) -> Option<&str> {
        self.tags.get(tag).map(String::as_str)
    }
    fn int(&self, tag: &str) -> i32 {
        as_int(self.tag(tag), 0)
    }
    fn flag(&self, tag: &str) -> bool {
        as_bool(self.tag(tag))
    }
    fn controller(&self) -> u32 {
        self.int("CONTROLLER").max(0) as u32
    }
    fn zone(&self) -> &str {
        map_zone(self.tag("ZONE").unwrap_or(""))
    }
    fn card_type(&self) -> &str {
        map_card_type(self.tag("CARDTYPE").unwrap_or(""))
    }
    fn health(&self) -> i32 {
        self.int("HEALTH") - self.int("DAMAGE")
    }
    fn minion_type(&self) -> String {
        match self.tag("CARDRACE") {
            Some(raw) if !raw.is_empty() => race_name(raw),
            _ => String::new(),
        }
    }
    fn keywords(&self) -> Vec<String> {
        KEYWORD_TAGS.iter().filter(|(t, _)| self.flag(t)).map(|(_, l)| l.to_string()).collect()
    }
    fn is_timewarped(&self) -> bool {
        self.flag("IS_A_SHOP_CHOICE_CARD")
            || self.flag("BACON_TIMEWARPED")
            || self.int("CARD_ALTERNATE_COST") > 0
            || self.card_id.contains("BG34_BlackMarket")
    }
}

/// High-level event kinds emitted on meaningful transitions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EventKind {
    /// `CREATE_GAME` seen; a fresh game id was assigned.
    GameStarted { game_id: String },
    /// Recruiting ⇄ combat transition (the new phase is in [`LogEvent::phase`]).
    PhaseChanged,
    /// The local turn counter advanced.
    TurnStarted,
    /// Combat finished: damage dealt to / taken from the opponent, `dealt − taken`.
    CombatEnded { dealt: i32, taken: i32, combat_hp_delta: i32 },
    /// A discover / choice prompt with `count` options opened.
    DiscoverOpened { count: usize },
    /// The pending choice was resolved.
    DiscoverClosed,
    /// The game ended (placement if known).
    GameOver { placement: Option<u8> },
}

/// One parser event with the turn and phase it refers to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogEvent {
    #[serde(flatten)]
    pub kind: EventKind,
    pub turn: u32,
    pub phase: Phase,
}

impl LogEvent {
    fn new(kind: EventKind, turn: u32, phase: Phase) -> Self {
        Self { kind, turn, phase }
    }
}

// ---- line matchers (replacing power_log.py's regexes) ----

fn ws1(s: &str) -> Option<&str> {
    let t = s.trim_start();
    (t.len() < s.len()).then_some(t)
}

fn token(s: &str) -> (&str, &str) {
    let end = s.find(char::is_whitespace).unwrap_or(s.len());
    (&s[..end], &s[end..])
}

fn digits(s: &str) -> Option<(u32, &str)> {
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    Some((s[..end].parse().ok()?, &s[end..]))
}

/// `\s*-\s*` after a directive keyword.
fn dash(s: &str) -> Option<&str> {
    Some(s.trim_start().strip_prefix('-')?.trim_start())
}

/// Splits `"<optional D hh:mm:ss.f> Source() - body"` into `(source, body)`.
fn split_prefix(line: &str) -> Option<(&str, &str)> {
    fn source_body(s: &str) -> Option<(&str, &str)> {
        let end = s.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.')).unwrap_or(s.len());
        let rest = s[end..].strip_prefix("()")?;
        (end > 0).then_some(())?;
        Some((&s[..end], dash(rest)?))
    }
    fn timestamped(line: &str) -> Option<&str> {
        let mut chars = line.chars();
        chars.next().filter(char::is_ascii_uppercase)?;
        let (time, rest) = token(ws1(chars.as_str())?);
        let (hms, frac) = time.split_at(time.find('.').unwrap_or(time.len()));
        let b = hms.as_bytes();
        let hms_ok =
            b.len() == 8 && b[2] == b':' && b[5] == b':' && [0, 1, 3, 4, 6, 7].iter().all(|&i| b[i].is_ascii_digit());
        let frac_ok = frac.is_empty() || (frac.len() > 1 && frac[1..].bytes().all(|c| c.is_ascii_digit()));
        (hms_ok && frac_ok).then_some(())?;
        ws1(rest)
    }
    timestamped(line).and_then(source_body).or_else(|| source_body(line))
}

/// `tag=X value=Y` continuation line → `(X, Y)`.
fn parse_tag_line(s: &str) -> Option<(&str, &str)> {
    let (tag, rest) = token(s.strip_prefix("tag=")?);
    Some((tag, ws1(rest)?.strip_prefix("value=")?.trim()))
}

/// Splits `"<entity> kw..."`: a bracketed entity extends to the last `]`
/// followed by ` kw`, otherwise the entity ends before the first ` kw`.
fn split_ref<'a>(s: &'a str, kw: &str) -> Option<(&'a str, &'a str)> {
    let cands: Vec<usize> = s
        .match_indices(kw)
        .map(|(i, _)| i)
        .filter(|&i| i > 0 && s[..i].ends_with(char::is_whitespace) && !s[..i].trim().is_empty())
        .collect();
    let pos = if s.starts_with('[') {
        cands.iter().rev().find(|&&i| s[..i].trim_end().ends_with(']')).or(cands.first())
    } else {
        cands.first()
    }?;
    Some((s[..*pos].trim(), &s[pos + kw.len()..]))
}

/// `Entity=<ref> tag=X value=Y` → `(ref, X, Y)`.
fn parse_ref_tag(s: &str) -> Option<(&str, &str, &str)> {
    let (entity, rest) = split_ref(s, "tag=")?;
    let (tag, rest) = token(rest);
    let (value, _) = token(ws1(rest)?.strip_prefix("value=")?);
    (!value.is_empty()).then_some((entity, tag, value))
}

/// `<ref> CardID=X` → `(ref, X)`.
fn parse_ref_card(s: &str) -> Option<(&str, &str)> {
    let (entity, rest) = split_ref(s, "CardID=")?;
    Some((entity, token(rest).0))
}

/// Parsed `[entityName=... id=.. zone=.. zonePos=.. cardId=.. player=..]`.
#[derive(Default)]
struct Spec<'a> {
    id: Option<u32>,
    card_id: Option<&'a str>,
    zone: Option<&'a str>,
    zone_pos: Option<&'a str>,
    player: Option<&'a str>,
    name: Option<&'a str>,
    raw: &'a str,
}

/// First `\bkey=value` (value up to whitespace or `]`), optionally digits only.
fn spec_kv<'a>(inner: &'a str, key: &str, numeric: bool) -> Option<&'a str> {
    for (i, _) in inner.match_indices(key) {
        if inner[..i].chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let rest = &inner[i + key.len()..];
        let end = rest
            .find(|c: char| if numeric { !c.is_ascii_digit() } else { c.is_whitespace() || c == ']' })
            .unwrap_or(rest.len());
        if !numeric || end > 0 {
            return Some(&rest[..end]);
        }
    }
    None
}

fn parse_spec(spec: &str) -> Spec<'_> {
    let spec = spec.trim();
    if !spec.is_empty() && spec.bytes().all(|b| b.is_ascii_digit()) {
        return Spec { id: spec.parse().ok(), raw: spec, ..Spec::default() };
    }
    let Some(inner) = spec.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return Spec { raw: spec, ..Spec::default() };
    };
    let name = inner.find("entityName=").and_then(|start| {
        let rest = &inner[start + "entityName=".len()..];
        // lazy `(.+?)\s+id=\d`
        (1..rest.len()).filter(|&i| rest.is_char_boundary(i)).find_map(|i| {
            let tail = rest[i..].trim_start();
            let ok = tail.len() < rest.len() - i
                && rest[..i].chars().last().is_some_and(|c| !c.is_whitespace())
                && tail.strip_prefix("id=").is_some_and(|t| t.starts_with(|c: char| c.is_ascii_digit()));
            ok.then(|| rest[..i].trim())
        })
    });
    Spec {
        id: spec_kv(inner, "id=", true).and_then(|v| v.parse().ok()),
        card_id: spec_kv(inner, "cardId=", false),
        zone: spec_kv(inner, "zone=", false).filter(|z| !z.is_empty()),
        zone_pos: spec_kv(inner, "zonePos=", true),
        player: spec_kv(inner, "player=", true),
        name,
        raw: spec,
    }
}

/// Whether `line` continues the previous header: an indented `tag=X value=Y`
/// line of an entity, or an `Entities[i]=` line of an `EntityChoices` block.
pub fn is_continuation_line(line: &str) -> bool {
    let line = line.trim_end_matches(['\r', '\n']);
    let body = split_prefix(line).map_or(line, |(_, body)| body).trim();
    body.starts_with("tag=") || body.starts_with("Entities[")
}

/// Incremental parser turning Power.log lines into a [`GameState`].
#[derive(Clone, Debug)]
pub struct PowerLogParser {
    local_player_name: Option<String>,
    remembered_battletag: Option<String>,
    games: u32,
    entities: BTreeMap<u32, Entity>,
    game_entity_id: Option<u32>,
    player_entities: BTreeMap<u32, u32>,
    player_names: BTreeMap<u32, String>,
    name_to_entity: HashMap<String, u32>,
    local_player_id: u32,
    bob_player_id: u32,
    current_entity: Option<u32>,
    in_choice_block: bool,
    pending_choices: Vec<u32>,
    block_depth: usize,
    game_id: String,
    phase: Phase,
    turn: u32,
    raw_turn: i32,
    in_combat: bool,
    pre_combat_player_hp: Option<i32>,
    pre_combat_opp_hp: Option<i32>,
    combat_player_damage: i32,
    combat_opp_damage: i32,
    last_combat_hp_delta: i32,
    last_player_damage_taken: i32,
    last_opponent_damage_dealt: i32,
    placement: Option<u8>,
}

impl Default for PowerLogParser {
    fn default() -> Self {
        Self::new(None)
    }
}

impl PowerLogParser {
    /// New parser; `local_player_name` pins the local player by `PlayerName`.
    pub fn new(local_player_name: Option<&str>) -> Self {
        let name = local_player_name.map(str::to_string);
        Self::fresh(name.clone(), name, 0)
    }

    /// Per-game state reset; the local identity and game counter survive.
    fn fresh(local_player_name: Option<String>, remembered_battletag: Option<String>, games: u32) -> Self {
        Self {
            local_player_name,
            remembered_battletag,
            games,
            game_id: format!("bg-{games}"),
            entities: BTreeMap::new(),
            game_entity_id: None,
            player_entities: BTreeMap::new(),
            player_names: BTreeMap::new(),
            name_to_entity: HashMap::new(),
            local_player_id: 1,
            bob_player_id: 2,
            current_entity: None,
            in_choice_block: false,
            pending_choices: Vec::new(),
            block_depth: 0,
            phase: Phase::Lobby,
            turn: 0,
            raw_turn: 0,
            in_combat: false,
            pre_combat_player_hp: None,
            pre_combat_opp_hp: None,
            combat_player_damage: 0,
            combat_opp_damage: 0,
            last_combat_hp_delta: 0,
            last_player_damage_taken: 0,
            last_opponent_damage_dealt: 0,
            placement: None,
        }
    }

    fn reset_game(&mut self) {
        *self = Self::fresh(self.local_player_name.take(), self.remembered_battletag.take(), self.games);
    }

    /// Current `BLOCK_START` nesting depth (0 = between top-level directives).
    pub fn block_depth(&self) -> usize {
        self.block_depth
    }

    /// Current phase without building a full [`GameState`].
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Feeds many lines; returns all events in order.
    pub fn feed_lines<'a>(&mut self, lines: impl IntoIterator<Item = &'a str>) -> Vec<LogEvent> {
        lines.into_iter().flat_map(|line| self.feed_line(line)).collect()
    }

    /// Parses one Power.log line and returns the events it triggered.
    pub fn feed_line(&mut self, raw_line: &str) -> Vec<LogEvent> {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        if line.trim().is_empty() {
            return Vec::new();
        }
        let (source, body) = split_prefix(line).unwrap_or(("GameState.DebugPrintPower", line));
        if source.starts_with("PowerTaskList")
            || source.starts_with("ChoiceCardMgr.")
            || source.starts_with("PowerProcessor.")
        {
            return Vec::new();
        }
        let s = body.trim();
        if s.is_empty() {
            return Vec::new();
        }
        if source.ends_with("DebugPrintGame") {
            self.handle_debug_print_game(s);
            Vec::new()
        } else if source.ends_with("DebugPrintEntityChoices") {
            self.handle_entity_choices(s)
        } else if source.ends_with("DebugPrintEntitiesChosen") {
            self.handle_entities_chosen(s)
        } else if source.ends_with("SendChoices") || source.ends_with("DebugPrintChoices") {
            self.handle_choices_resolved(s)
        } else {
            self.handle_power_line(s)
        }
    }

    fn entity_mut(&mut self, id: u32, card_id: &str, name: &str) -> &mut Entity {
        let ent = self.entities.entry(id).or_insert_with(|| Entity { id, ..Entity::default() });
        if !card_id.is_empty() {
            ent.card_id = card_id.into();
        }
        if !name.is_empty() && !name.contains("UNKNOWN ENTITY") {
            ent.name = name.into();
        }
        ent
    }

    fn register_player_alias(&mut self, name: &str) {
        let clean = name.trim();
        if let Some(&eid) = self.player_entities.get(&self.local_player_id)
            && clean.contains('#')
        {
            self.name_to_entity.insert(clean.into(), eid);
            self.remembered_battletag = Some(clean.into());
        }
    }

    fn alt_tavern_active(&self) -> bool {
        self.game_entity_id
            .and_then(|id| self.entities.get(&id))
            .is_some_and(|e| e.flag("BACON_ALT_TAVERN_IN_PROGRESS"))
    }

    fn handle_debug_print_game(&mut self, s: &str) {
        let Some((pid, rest)) = s.strip_prefix("PlayerID=").and_then(digits) else { return };
        let Some(name) = rest.strip_prefix(',').map(str::trim_start).and_then(|r| r.strip_prefix("PlayerName=")) else {
            return;
        };
        let name = name.trim();
        if name.is_empty() {
            return;
        }
        self.player_names.insert(pid, name.into());
        if let Some(&eid) = self.player_entities.get(&pid) {
            self.name_to_entity.insert(name.into(), eid);
        }
        self.reconcile_player_roles();
        if pid == self.local_player_id && name.contains('#') {
            self.remembered_battletag = Some(name.into());
        }
    }

    fn handle_entity_choices(&mut self, s: &str) -> Vec<LogEvent> {
        if let Some((_, rest)) = s.strip_prefix("id=").and_then(digits)
            && let Some(player) = ws1(rest).and_then(|r| r.strip_prefix("Player="))
            && player.contains("ChoiceType=")
        {
            self.register_player_alias(token(player).0);
            self.in_choice_block = true;
            self.pending_choices.clear();
            return Vec::new();
        }
        if s.starts_with("Source=") {
            return Vec::new();
        }
        let Some((_, rest)) = s.strip_prefix("Entities[").and_then(digits) else { return Vec::new() };
        let (Some(spec), true) = (rest.strip_prefix("]="), self.in_choice_block) else { return Vec::new() };
        let spec = parse_spec(spec);
        let Some(eid) = spec.id.filter(|&id| id > 0) else { return Vec::new() };
        let alt_active = self.alt_tavern_active();
        let ent = self.entity_mut(eid, spec.card_id.unwrap_or(""), spec.name.unwrap_or(""));
        if alt_active || ent.is_timewarped() {
            return Vec::new();
        }
        let is_hero = ent.card_type() == "HERO";
        if !self.pending_choices.contains(&eid) {
            self.pending_choices.push(eid);
        }
        if self.turn <= 1 && is_hero && self.phase != Phase::HeroSelect {
            self.phase = Phase::HeroSelect;
            return vec![LogEvent::new(EventKind::PhaseChanged, self.turn, self.phase)];
        }
        if self.pending_choices.len() == 1 {
            return vec![LogEvent::new(EventKind::DiscoverOpened { count: 1 }, self.turn, self.phase)];
        }
        Vec::new()
    }

    fn close_choices(&mut self) -> Vec<LogEvent> {
        self.in_choice_block = false;
        if std::mem::take(&mut self.pending_choices).is_empty() {
            Vec::new()
        } else {
            vec![LogEvent::new(EventKind::DiscoverClosed, self.turn, self.phase)]
        }
    }

    fn handle_entities_chosen(&mut self, s: &str) -> Vec<LogEvent> {
        if let Some((_, rest)) = s.strip_prefix("id=").and_then(digits)
            && let Some(player) = ws1(rest).and_then(|r| r.strip_prefix("Player="))
            && let Some(end) = player.find("EntitiesCount=")
        {
            self.register_player_alias(&player[..end]);
            return self.close_choices();
        }
        Vec::new()
    }

    fn handle_choices_resolved(&mut self, s: &str) -> Vec<LogEvent> {
        let send = s
            .strip_prefix("id=")
            .and_then(digits)
            .and_then(|(_, rest)| ws1(rest))
            .is_some_and(|r| r.starts_with("ChoiceType="));
        if send || s.contains("ChosenEntities") { self.close_choices() } else { Vec::new() }
    }

    fn handle_power_line(&mut self, s: &str) -> Vec<LogEvent> {
        if s == "CREATE_GAME" {
            self.games += 1;
            self.reset_game();
            return vec![LogEvent::new(EventKind::GameStarted { game_id: self.game_id.clone() }, 0, self.phase)];
        }
        if let Some((tag, value)) = parse_tag_line(s) {
            return match self.current_entity {
                Some(eid) => self.apply_tag(eid, tag, value),
                None => Vec::new(),
            };
        }
        self.current_entity = None;

        if let Some((eid, _)) =
            s.strip_prefix("GameEntity").and_then(ws1).and_then(|r| r.strip_prefix("EntityID=")).and_then(digits)
        {
            self.game_entity_id = Some(eid);
            self.entity_mut(eid, "", "GameEntity");
            self.name_to_entity.insert("GameEntity".into(), eid);
            self.current_entity = Some(eid);
        } else if let Some((eid, rest)) =
            s.strip_prefix("Player").and_then(ws1).and_then(|r| r.strip_prefix("EntityID=")).and_then(digits)
        {
            let Some((pid, _)) = ws1(rest).and_then(|r| r.strip_prefix("PlayerID=")).and_then(digits) else {
                return Vec::new();
            };
            self.player_entities.insert(pid, eid);
            let ent = self.entity_mut(eid, "", "");
            ent.tags.insert("PLAYER_ID".into(), pid.to_string());
            ent.tags.entry("CONTROLLER".into()).or_insert_with(|| pid.to_string());
            self.current_entity = Some(eid);
            self.reconcile_player_roles();
        } else if let Some(rest) = s.strip_prefix("FULL_ENTITY").and_then(dash) {
            if let Some(rest) = rest.strip_prefix("Creating").and_then(ws1) {
                let parsed = rest
                    .strip_prefix("ID=")
                    .and_then(digits)
                    .and_then(|(eid, r)| Some((eid, token(ws1(r)?.strip_prefix("CardID=")?).0)));
                if let Some((eid, card_id)) = parsed {
                    self.entity_mut(eid, card_id, "");
                    self.current_entity = Some(eid);
                }
            } else if let Some((entity, card_id)) = rest.strip_prefix("Updating").and_then(ws1).and_then(parse_ref_card)
            {
                self.update_entity(entity, card_id);
            }
        } else if let Some(rest) = s
            .strip_prefix("SHOW_ENTITY")
            .or_else(|| s.strip_prefix("CHANGE_ENTITY"))
            .and_then(dash)
            .and_then(|r| r.strip_prefix("Updating"))
            .and_then(ws1)
            .and_then(|r| r.strip_prefix("Entity="))
        {
            if let Some((entity, card_id)) = parse_ref_card(rest) {
                self.update_entity(entity, card_id);
            }
        } else if let Some((entity, tag, value)) = s
            .strip_prefix("HIDE_ENTITY")
            .and_then(dash)
            .and_then(|r| r.strip_prefix("Entity="))
            .or_else(|| s.strip_prefix("TAG_CHANGE").and_then(ws1).and_then(|r| r.strip_prefix("Entity=")))
            .and_then(parse_ref_tag)
        {
            if let Some(eid) = self.resolve_entity_ref(entity) {
                return self.apply_tag(eid, tag, value);
            }
        } else if let Some(rest) =
            s.strip_prefix("BLOCK_START").and_then(ws1).and_then(|r| r.strip_prefix("BlockType="))
        {
            let (block_type, rest) = token(rest);
            if let Some(entity) = ws1(rest).and_then(|r| r.strip_prefix("Entity=")) {
                let entity = if entity.starts_with('[') {
                    split_ref(entity, "EffectCardId=").map_or(entity, |p| p.0)
                } else {
                    token(entity).0
                };
                self.resolve_entity_ref(entity);
                self.block_depth += 1;
                if block_type == "ATTACK" && !self.in_combat && self.phase != Phase::GameOver {
                    return self.enter_combat();
                }
            }
        } else if s == "BLOCK_END" {
            self.block_depth = self.block_depth.saturating_sub(1);
        }
        Vec::new()
    }

    fn update_entity(&mut self, entity: &str, card_id: &str) {
        if let Some(eid) = self.resolve_entity_ref(entity) {
            self.entity_mut(eid, card_id, "");
            self.current_entity = Some(eid);
        }
    }

    fn resolve_entity_ref(&mut self, reference: &str) -> Option<u32> {
        let spec = parse_spec(reference);
        if let Some(eid) = spec.id {
            let ent = self.entity_mut(eid, spec.card_id.unwrap_or(""), spec.name.unwrap_or(""));
            for (tag, value) in [("ZONE", spec.zone), ("ZONE_POSITION", spec.zone_pos), ("CONTROLLER", spec.player)] {
                if let Some(v) = value {
                    ent.tags.entry(tag.into()).or_insert_with(|| v.into());
                }
            }
            return Some(eid);
        }
        let raw = spec.raw.trim();
        if let Some(&eid) = self.name_to_entity.get(raw) {
            return Some(eid);
        }
        if let Some((pid, _)) =
            self.player_names.iter().find(|(pid, name)| *name == raw && self.player_entities.contains_key(pid))
        {
            return self.player_entities.get(pid).copied();
        }
        if raw == "GameEntity" && self.game_entity_id.is_some() {
            return self.game_entity_id;
        }
        // Localized reconnects address the local player by BattleTag or Bob by alias.
        let (alias_pid, remember) = if raw.contains('#') {
            (self.local_player_id, true)
        } else if raw.contains("鲍勃") || raw.to_lowercase().contains("bartender") {
            (self.bob_player_id, false)
        } else {
            return None;
        };
        let eid = *self.player_entities.get(&alias_pid)?;
        self.name_to_entity.insert(raw.into(), eid);
        if remember {
            self.remembered_battletag = Some(raw.into());
        }
        Some(eid)
    }

    fn is_bob_hero(&self, hero_id: u32) -> bool {
        self.entities
            .get(&hero_id)
            .is_some_and(|e| e.card_id.contains("BaconShopBob") || e.card_id == "TB_BaconShop_HERO_PH")
    }

    fn reconcile_player_roles(&mut self) {
        if self.player_entities.len() < 2 {
            return;
        }
        let (mut bob_pid, mut local_pid) = (None, None);
        for (&pid, &eid) in &self.player_entities {
            let ent = self.entities.get(&eid);
            let pname = self.player_names.get(&pid).map_or("", String::as_str);
            if self.local_player_name.as_deref().is_some_and(|n| n == pname) {
                local_pid = Some(pid);
            }
            let lower = pname.to_lowercase();
            let bob_hero = ent
                .and_then(|e| e.tag("HERO_ENTITY").filter(|v| !v.is_empty()))
                .is_some_and(|h| self.is_bob_hero(as_int(Some(h), 0).max(0) as u32));
            if ent.is_some_and(|e| e.flag("BACON_DUMMY_PLAYER"))
                || lower.contains("bartender")
                || lower == "bob"
                || pname.contains("鲍勃")
                || bob_hero
            {
                bob_pid = Some(pid);
            }
        }
        let pids: Vec<u32> = self.player_entities.keys().copied().collect();
        match (bob_pid, local_pid) {
            (Some(bob), local) => {
                self.bob_player_id = bob;
                if let Some(local) = local.or_else(|| pids.iter().copied().find(|&p| p != bob)) {
                    self.local_player_id = local;
                }
            }
            (None, Some(local)) => {
                self.local_player_id = local;
                if let Some(other) = pids.iter().copied().find(|&p| p != local) {
                    self.bob_player_id = other;
                }
            }
            (None, None) => {
                self.local_player_id = pids[0];
                self.bob_player_id = pids[1];
            }
        }
        if let (Some(tag), Some(&eid)) = (&self.remembered_battletag, self.player_entities.get(&self.local_player_id)) {
            self.name_to_entity.insert(tag.clone(), eid);
        }
    }

    fn apply_tag(&mut self, eid: u32, tag: &str, value: &str) -> Vec<LogEvent> {
        let mut events = Vec::new();
        let ent = self.entity_mut(eid, "", "");
        let prev = ent.tags.insert(tag.into(), value.into());
        let (is_hero, controller, card_type) =
            (ent.card_type() == "HERO", ent.controller(), ent.card_type().to_string());
        if tag == "BACON_DUMMY_PLAYER" || tag == "HERO_ENTITY" {
            self.reconcile_player_roles();
        }
        if self.in_combat && tag == "DAMAGE" && is_hero {
            let delta = as_int(Some(value), 0) - as_int(prev.as_deref(), 0);
            if delta > 0 {
                if Some(eid) == self.local_hero_id() || controller == self.local_player_id {
                    self.combat_player_damage += delta;
                } else {
                    self.combat_opp_damage += delta;
                }
            }
        }

        if Some(eid) == self.game_entity_id {
            let live = self.phase != Phase::GameOver;
            match (tag, value) {
                ("TURN", _) => {
                    let raw = as_int(Some(value), self.raw_turn);
                    if raw != self.raw_turn {
                        self.raw_turn = raw;
                        if !self.in_combat && raw > 0 {
                            self.turn = (self.turn + 1).max((raw as u32).div_ceil(2));
                            if matches!(self.phase, Phase::Lobby | Phase::HeroSelect) {
                                self.phase = Phase::Recruiting;
                            }
                            events.push(LogEvent::new(EventKind::TurnStarted, self.turn, self.phase));
                        }
                    }
                }
                ("STEP", "MAIN_READY" | "MAIN_ACTION") | ("BOARD_VISUAL_STATE", "1") if live => {
                    if self.in_combat {
                        events.extend(self.leave_combat());
                    }
                    if self.phase != Phase::Recruiting {
                        self.phase = Phase::Recruiting;
                        if tag == "STEP" && self.turn == 0 {
                            self.turn = 1;
                        }
                        events.push(LogEvent::new(EventKind::PhaseChanged, self.turn, self.phase));
                    }
                }
                ("STEP", "MAIN_COMBAT") | ("BOARD_VISUAL_STATE", "2") if live && !self.in_combat => {
                    events.extend(self.enter_combat());
                }
                ("BACON_ALT_TAVERN_IN_PROGRESS", v) if as_bool(Some(v)) => self.pending_choices.clear(),
                ("STATE", "COMPLETE") => events.extend(self.mark_game_over()),
                _ => {}
            }
            return events;
        }

        let local_eid = self.player_entities.get(&self.local_player_id).copied();
        if Some(eid) == local_eid || controller == self.local_player_id {
            let live = self.phase != Phase::GameOver;
            match tag {
                "BACON_IN_COMBAT" if live && as_bool(Some(value)) && !self.in_combat => {
                    events.extend(self.enter_combat())
                }
                "BACON_IN_COMBAT" if live && !as_bool(Some(value)) && self.in_combat => {
                    events.extend(self.leave_combat())
                }
                "PLAYER_LEADERBOARD_PLACE"
                    if Some(eid) == local_eid
                        || Some(eid) == self.local_hero_id()
                        || matches!(card_type.as_str(), "HERO" | "PLAYER" | "") =>
                {
                    let place = as_int(Some(value), 0);
                    if (1..=8).contains(&place) {
                        self.placement = Some(place as u8);
                    }
                }
                "PLAYSTATE" if matches!(value, "WON" | "LOST" | "TIED" | "CONCEDED") => {
                    if value == "WON" && self.placement.is_none() {
                        self.placement = Some(1);
                    }
                    events.extend(self.mark_game_over());
                }
                _ => {}
            }
        }
        events
    }

    fn opponent_hp(&self) -> Option<i32> {
        self.entities
            .values()
            .find(|e| {
                e.controller() == self.bob_player_id
                    && e.card_type() == "HERO"
                    && e.zone() == "PLAY"
                    && !self.is_bob_hero(e.id)
            })
            .map(|e| e.health().max(0) + e.int("ARMOR").max(0))
    }

    fn enter_combat(&mut self) -> Vec<LogEvent> {
        self.in_combat = true;
        self.phase = Phase::Combat;
        self.pending_choices.clear();
        self.in_choice_block = false;
        self.pre_combat_player_hp = self.build_hero().map(|h| h.effective_hp());
        self.pre_combat_opp_hp = self.opponent_hp();
        self.combat_player_damage = 0;
        self.combat_opp_damage = 0;
        vec![LogEvent::new(EventKind::PhaseChanged, self.turn, Phase::Combat)]
    }

    fn leave_combat(&mut self) -> Vec<LogEvent> {
        self.in_combat = false;
        let mut taken = self.combat_player_damage;
        if let (Some(pre), Some(hero)) = (self.pre_combat_player_hp, self.build_hero()) {
            taken = taken.max((pre - hero.effective_hp()).max(0));
        }
        let mut dealt = self.combat_opp_damage;
        if let (Some(pre), Some(now)) = (self.pre_combat_opp_hp, self.opponent_hp()) {
            dealt = dealt.max((pre - now).max(0));
        }
        self.last_player_damage_taken = taken;
        self.last_opponent_damage_dealt = dealt;
        self.last_combat_hp_delta = dealt - taken;
        self.phase = Phase::Recruiting;
        self.turn += 1;
        let combat = EventKind::CombatEnded { dealt, taken, combat_hp_delta: dealt - taken };
        vec![
            LogEvent::new(combat, self.turn - 1, Phase::Recruiting),
            LogEvent::new(EventKind::TurnStarted, self.turn, Phase::Recruiting),
        ]
    }

    fn mark_game_over(&mut self) -> Vec<LogEvent> {
        let mut events = Vec::new();
        if self.in_combat {
            events.extend(self.leave_combat());
            // The game ended right after combat: undo the turn increment.
            self.turn = self.turn.saturating_sub(1).max(1);
        }
        if self.phase != Phase::GameOver {
            self.phase = Phase::GameOver;
            self.pending_choices.clear();
            events.push(LogEvent::new(EventKind::GameOver { placement: self.placement }, self.turn, Phase::GameOver));
        }
        events
    }

    fn local_hero_id(&self) -> Option<u32> {
        let player = self.player_entities.get(&self.local_player_id).and_then(|eid| self.entities.get(eid));
        if let Some(hid) = player.and_then(|p| p.tag("HERO_ENTITY")).map(|h| as_int(Some(h), 0).max(0) as u32)
            && self.entities.contains_key(&hid)
        {
            return Some(hid);
        }
        self.entities
            .values()
            .find(|e| e.controller() == self.local_player_id && e.card_type() == "HERO" && e.zone() == "PLAY")
            .map(|e| e.id)
    }

    fn build_hero(&self) -> Option<HeroState> {
        let hero = self.entities.get(&self.local_hero_id()?)?;
        let info = resolve_card(&hero.card_id, &hero.name);
        let power = self
            .entities
            .values()
            .find(|e| e.controller() == self.local_player_id && e.card_type() == "HERO_POWER" && e.zone() == "PLAY");
        let power_info = power.map(|p| resolve_card(&p.card_id, &p.name));
        Some(HeroState {
            entity_id: hero.id,
            card_id: hero.card_id.clone(),
            name: info.name,
            health: hero.health(),
            max_health: hero.int("HEALTH"),
            armor: hero.int("ARMOR"),
            damage: hero.int("DAMAGE"),
            hero_power_id: power.map(|p| p.id),
            hero_power_card_id: power.map(|p| p.card_id.clone()).unwrap_or_default(),
            hero_power_name: power_info.as_ref().map(|i| i.name.clone()).unwrap_or_default(),
            hero_power_cost: power.map_or(0, |p| p.int("COST")),
            hero_power_exhausted: power.is_some_and(|p| p.flag("EXHAUSTED")),
            hero_power_passive: power.is_some_and(|p| {
                p.flag("HIDE_COST") || power_info.is_some_and(|i| i.text.to_lowercase().contains("passive"))
            }),
        })
    }

    fn to_minion(e: &Entity, default_cost: i32) -> MinionState {
        let info = resolve_card(&e.card_id, &e.name);
        let tribe = e.minion_type();
        let tech = [e.int("TECH_LEVEL"), info.tech_level, 1].into_iter().find(|&t| t != 0).unwrap_or(1);
        MinionState {
            entity_id: e.id,
            card_id: e.card_id.clone(),
            name: info.name,
            position: e.int("ZONE_POSITION"),
            atk: e.int("ATK"),
            health: e.health(),
            max_health: e.int("HEALTH"),
            cost: if e.tags.contains_key("COST") { e.int("COST") } else { default_cost },
            tech_level: tech,
            minion_type: if tribe.is_empty() { info.minion_type } else { tribe },
            keywords: e.keywords(),
            frozen: e.flag("FROZEN"),
            golden: e.flag("PREMIUM"),
            card_type: [e.card_type(), info.card_type.as_str(), "MINION"]
                .into_iter()
                .find(|t| !t.is_empty())
                .unwrap()
                .into(),
        }
    }

    fn to_hand_card(e: &Entity) -> HandCard {
        let info = resolve_card(&e.card_id, &e.name);
        let card_type = [e.card_type(), info.card_type.as_str(), "MINION"].into_iter().find(|t| !t.is_empty()).unwrap();
        let text = info.text.to_lowercase();
        let needs_target = matches!(card_type, "SPELL" | "BATTLEGROUND_SPELL")
            && (text.contains("give a") || text.contains("choose a") || e.card_id == "BG20_GEM");
        let tribe = e.minion_type();
        HandCard {
            entity_id: e.id,
            card_id: e.card_id.clone(),
            name: info.name.clone(),
            position: e.int("ZONE_POSITION"),
            card_type: card_type.into(),
            cost: e.int("COST"),
            atk: e.int("ATK"),
            health: e.health(),
            minion_type: if tribe.is_empty() { info.minion_type } else { tribe },
            keywords: e.keywords(),
            needs_target,
        }
    }

    fn sorted(&self, filter: impl Fn(&Entity) -> bool) -> Vec<&Entity> {
        let mut ents: Vec<&Entity> = self.entities.values().filter(|e| filter(e)).collect();
        ents.sort_by_key(|e| (if e.int("ZONE_POSITION") == 0 { 99 } else { e.int("ZONE_POSITION") }, e.id));
        ents
    }

    /// Builds the current [`GameState`] view.
    pub fn state(&self) -> GameState {
        let local = self.local_player_id;
        let player = self.player_entities.get(&local).and_then(|eid| self.entities.get(eid));
        let ptag = |tag: &str, default: i32| player.map_or(default, |p| as_int(p.tag(tag), default));
        let (max_gold, used_gold, temp_gold) =
            (ptag("RESOURCES", 0), ptag("RESOURCES_USED", 0), ptag("TEMP_RESOURCES", 0));
        let hero_ent = self.local_hero_id().and_then(|id| self.entities.get(&id));
        let hero_tier = hero_ent.map_or(1, |h| as_int(h.tag("PLAYER_TECH_LEVEL"), 1));
        let mut tavern_tier = 1.max(ptag("PLAYER_TECH_LEVEL", 1)).max(hero_tier);

        // Active local upgrade / refresh buttons (newest id wins).
        let buttons = |needle: &str| {
            self.entities.values().rev().find(|e| {
                e.zone() == "PLAY" && (e.controller() == 0 || e.controller() == local) && e.card_id.contains(needle)
            })
        };
        let tech_btn = buttons("TechUp");
        let reroll_btn = buttons("Reroll_Button").filter(|e| !e.card_id.contains("TechUp"));
        if let Some(btn) = tech_btn
            && btn.int("TECH_LEVEL") >= 2
        {
            tavern_tier = tavern_tier.max(btn.int("TECH_LEVEL") - 1);
        }
        let upgrade_cost = match tech_btn {
            Some(btn) if btn.tags.contains_key("COST") => btn.int("COST"),
            _ => default_upgrade_cost(tavern_tier),
        };
        let refresh_cost = reroll_btn.filter(|b| b.tags.contains_key("COST")).map_or(1, |b| b.int("COST"));

        let mut board: Vec<MinionState> = self
            .sorted(|e| e.controller() == local && e.zone() == "PLAY" && e.card_type() == "MINION")
            .into_iter()
            .map(|e| Self::to_minion(e, 3))
            .collect();
        for (i, m) in board.iter_mut().enumerate() {
            if m.position <= 0 {
                m.position = i as i32 + 1;
            }
        }
        let hand = self
            .sorted(|e| {
                e.controller() == local
                    && e.zone() == "HAND"
                    && matches!(e.card_type(), "MINION" | "SPELL" | "BATTLEGROUND_SPELL" | "WEAPON" | "")
            })
            .into_iter()
            .map(Self::to_hand_card)
            .collect();
        let shop: Vec<MinionState> = self
            .sorted(|e| {
                e.controller() == self.bob_player_id
                    && e.zone() == "PLAY"
                    && matches!(e.card_type(), "MINION" | "SPELL" | "BATTLEGROUND_SPELL")
            })
            .into_iter()
            .map(|e| Self::to_minion(e, if e.card_type() == "MINION" { 3 } else { 1 }))
            .collect();
        let shop_frozen = shop.iter().any(|m| m.frozen);

        let mut timewarped_cards = Vec::new();
        if !matches!(self.phase, Phase::Combat | Phase::GameOver) && self.alt_tavern_active() {
            let offers = self.entities.values().filter(|e| {
                (e.controller() == 0 || e.controller() == local)
                    && e.zone() == "SETASIDE"
                    && e.flag("IS_A_SHOP_CHOICE_CARD")
            });
            for (index, e) in offers.enumerate() {
                let info = resolve_card(&e.card_id, &e.name);
                let cost = match e.int("BACON_OVERRIDE_BG_COST") {
                    c if c > 0 => c,
                    _ if e.tags.contains_key("COST") => e.int("COST"),
                    _ => 1,
                };
                let tribe = e.minion_type();
                timewarped_cards.push(TimewarpedOffer {
                    entity_id: e.id,
                    card_id: e.card_id.clone(),
                    name: info.name.clone(),
                    index,
                    card_type: [e.card_type(), info.card_type.as_str(), "MINION"]
                        .into_iter()
                        .find(|t| !t.is_empty())
                        .unwrap()
                        .into(),
                    cost,
                    atk: e.int("ATK"),
                    health: e.health(),
                    tech_level: [e.int("TECH_LEVEL"), info.tech_level, 1].into_iter().find(|&t| t != 0).unwrap_or(1),
                    minion_type: if tribe.is_empty() { info.minion_type.clone() } else { tribe },
                    keywords: e.keywords(),
                    text: info.text,
                });
            }
        }
        let is_timewarped_shop = !timewarped_cards.is_empty();
        let (chronum_max, chronum_left) = match (is_timewarped_shop, max_gold > 0) {
            (false, _) => (0, 0),
            (true, true) => (max_gold, (max_gold + temp_gold - used_gold).max(0)),
            (true, false) => (2, (2 - used_gold).max(0)),
        };

        let discover_options = if is_timewarped_shop {
            Vec::new()
        } else {
            self.pending_choices
                .iter()
                .enumerate()
                .filter_map(|(index, id)| {
                    let e = self.entities.get(id)?;
                    let info = resolve_card(&e.card_id, &e.name);
                    Some(DiscoverOption {
                        entity_id: e.id,
                        card_id: e.card_id.clone(),
                        name: info.name,
                        index,
                        card_type: if e.card_type().is_empty() { info.card_type } else { e.card_type().into() },
                        atk: e.int("ATK"),
                        health: e.health(),
                        text: info.text,
                    })
                })
                .collect()
        };

        let leaderboard = |e: Option<&Entity>| {
            e.map(|e| e.int("PLAYER_LEADERBOARD_PLACE")).filter(|p| (1..=8).contains(p)).map(|p| p as u8)
        };
        GameState {
            game_id: self.game_id.clone(),
            turn: self.turn,
            phase: self.phase,
            local_player_id: local,
            bob_player_id: self.bob_player_id,
            hero: self.build_hero(),
            gold: (max_gold + temp_gold - used_gold).max(0),
            max_gold,
            tavern_tier,
            upgrade_cost,
            refresh_cost,
            board,
            hand,
            shop,
            discover_options,
            is_timewarped_shop,
            timewarped_cards,
            chronum_left,
            chronum_max,
            shop_frozen,
            last_combat_hp_delta: self.last_combat_hp_delta,
            last_player_damage_taken: self.last_player_damage_taken,
            last_opponent_damage_dealt: self.last_opponent_damage_dealt,
            placement: self.placement.or_else(|| leaderboard(player)).or_else(|| leaderboard(hero_ent)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matchers_follow_python_regex_semantics() {
        assert_eq!(
            split_prefix("D 18:00:01.0000001 GameState.DebugPrintPower() -     tag=ZONE value=PLAY"),
            Some(("GameState.DebugPrintPower", "tag=ZONE value=PLAY"))
        );
        assert_eq!(split_prefix("GameState.SendChoices() - id=5"), Some(("GameState.SendChoices", "id=5")));
        assert_eq!(split_prefix("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"), None);
        let unk = "[entityName=UNKNOWN ENTITY [cardType=INVALID] id=71 zone=HAND zonePos=1 cardId= player=1] tag=ZONE value=HAND";
        let (entity, tag, value) = parse_ref_tag(unk).unwrap();
        assert_eq!((tag, value), ("ZONE", "HAND"));
        let spec = parse_spec(entity);
        assert_eq!(spec.id, Some(71));
        assert_eq!(spec.name, Some("UNKNOWN ENTITY [cardType=INVALID]"));
        assert_eq!(
            (spec.card_id, spec.zone, spec.zone_pos, spec.player),
            (Some(""), Some("HAND"), Some("1"), Some("1"))
        );
        assert_eq!(parse_ref_tag("Bartender Bob tag=DAMAGE value=3"), Some(("Bartender Bob", "DAMAGE", "3")));
        assert_eq!(parse_spec("[entityName=A. F. Kay id=90 zone=PLAY]").name, Some("A. F. Kay"));
        assert_eq!(race_name("PET"), "Beast");
        assert_eq!(race_name("weird RACE"), "Weird Race");
    }
}
