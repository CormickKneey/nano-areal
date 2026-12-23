//! Legal action menu, compact state text, budgeted chat prompt and strict
//! `<think>/<action>` decision parser (full port of `state_prompt.py`).
//!
//! Token counting: [`estimate_tokens`] is Python's char heuristic; pass any
//! tokenizer-backed counter to [`build_prompt_with`] instead of a HF tokenizer.

use serde::{Deserialize, Serialize};

use crate::state::{GameState, Phase};

/// System prompt sent before every decision (verbatim from v0.2).
pub const SYSTEM_PROMPT: &str = "You are an expert Hearthstone Battlegrounds AI agent. \
Pick the single best legal action ID for the current state. \
Strategy: upgrade Tavern regularly (typically T2 on Turn 2, scaling to T3-T5 in \
midgame when affordable rather than staying at T1); during Special/Timewarped \
Tavern, prioritize buying strong Timewarped cards with Chronum. \
Be concise. Always include brief reasoning inside <think>...</think> \
before <action>ID</action>. Respond strictly in this format:\n\
<think>short strategic reasoning (max 2 sentences)</think>\n\
<action>ID</action>\n\n\
Example:\n\
<think>Turn 1 with 3 gold; buying Sellemental gives economy \
and a strong 2/2 body.</think>\n\
<action>0</action>";

/// Kind of a [`LegalAction`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ActionType {
    Buy,
    BuyTimewarped,
    Sell,
    Play,
    Reorder,
    Upgrade,
    Refresh,
    Freeze,
    HeroPower,
    Discover,
    EndTurn,
}

impl ActionType {
    /// Python literal (`"BUY"`, `"END_TURN"`, ...).
    pub fn as_str(self) -> &'static str {
        match self {
            ActionType::Buy => "BUY",
            ActionType::BuyTimewarped => "BUY_TIMEWARPED",
            ActionType::Sell => "SELL",
            ActionType::Play => "PLAY",
            ActionType::Reorder => "REORDER",
            ActionType::Upgrade => "UPGRADE",
            ActionType::Refresh => "REFRESH",
            ActionType::Freeze => "FREEZE",
            ActionType::HeroPower => "HERO_POWER",
            ActionType::Discover => "DISCOVER",
            ActionType::EndTurn => "END_TURN",
        }
    }
}

/// Action parameters (Python's `params` dict; absent keys are `None`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ActionParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shop_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shop_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub card_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timewarped: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub choice_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub choice_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hand_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hand_count: Option<usize>,
    /// 1-based insert position for minion plays.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub board_pos: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub board_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub card_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_board_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_entity_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub board_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_tier: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub currently_frozen: Option<bool>,
}

/// One legal action with a deterministic integer id (`0..K`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegalAction {
    #[serde(rename = "id")]
    pub action_id: usize,
    #[serde(rename = "type")]
    pub action_type: ActionType,
    pub label: String,
    pub params: ActionParams,
}

/// Strict parse result of a model completion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedDecision {
    pub think_text: String,
    pub action_id: Option<i64>,
    pub action: Option<LegalAction>,
    pub valid: bool,
    pub error: Option<String>,
}

impl ParsedDecision {
    /// The chosen action, or the agent's fallback (END_TURN, else the first
    /// action) for invalid output. Returns `(action, invalid)`.
    pub fn resolve(&self, actions: &[LegalAction]) -> Option<(LegalAction, bool)> {
        if let Some(action) = self.action.clone().filter(|_| self.valid) {
            return Some((action, false));
        }
        let fallback = actions.iter().find(|a| a.action_type == ActionType::EndTurn).or(actions.first())?;
        Some((fallback.clone(), true))
    }
}

/// One chat message (`{"role", "content"}`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

fn stats_or_type(card_type: &str, atk: i32, health: i32) -> String {
    if card_type == "MINION" { format!("{atk}/{health}") } else { card_type.to_string() }
}

fn opt_prefixed(prefix: &str, s: &str) -> String {
    if s.is_empty() { String::new() } else { format!("{prefix}{s}") }
}

fn keywords_suffix(keywords: &[String]) -> String {
    if keywords.is_empty() { String::new() } else { format!(" [{}]", keywords.join(",")) }
}

fn meta_suffix(tribe: &str, keywords: &[String]) -> String {
    let kw = keywords.join(",");
    let meta: Vec<&str> = [tribe, kw.as_str()].into_iter().filter(|s| !s.is_empty()).collect();
    if meta.is_empty() { String::new() } else { format!("({})", meta.join(";")) }
}

/// Deterministic legal action menu: Timewarped offers, else discover choices,
/// else (recruiting only) BUY, PLAY, SELL, REORDER, UPGRADE, REFRESH, FREEZE,
/// HERO_POWER and END_TURN.
pub fn generate_legal_actions(state: &GameState) -> Vec<LegalAction> {
    let mut raw: Vec<(ActionType, String, ActionParams)> = Vec::new();

    if state.is_timewarped_shop && !state.timewarped_cards.is_empty() {
        for (idx, o) in state.timewarped_cards.iter().enumerate().filter(|(_, o)| state.chronum_left >= o.cost) {
            let label = format!(
                "BUY_TIMEWARPED [{}] {} ({}{}, {} Chronum){}",
                idx + 1,
                o.name,
                stats_or_type(&o.card_type, o.atk, o.health),
                opt_prefixed(" ", &o.minion_type),
                o.cost,
                keywords_suffix(&o.keywords)
            );
            let params = ActionParams {
                shop_index: Some(idx),
                shop_count: Some(state.timewarped_cards.len()),
                entity_id: Some(o.entity_id),
                card_id: Some(o.card_id.clone()),
                cost: Some(o.cost),
                timewarped: Some(true),
                ..ActionParams::default()
            };
            raw.push((ActionType::BuyTimewarped, label, params));
        }
        if raw.is_empty() {
            let params = ActionParams { timewarped: Some(true), ..ActionParams::default() };
            raw.push((ActionType::EndTurn, "END_TURN (finish Timewarped Tavern)".into(), params));
        }
        return number_actions(raw);
    }

    if !state.discover_options.is_empty() {
        for opt in &state.discover_options {
            let stats =
                if opt.card_type == "MINION" { format!(" ({}/{})", opt.atk, opt.health) } else { String::new() };
            let params = ActionParams {
                choice_index: Some(opt.index),
                choice_count: Some(state.discover_options.len()),
                entity_id: Some(opt.entity_id),
                card_id: Some(opt.card_id.clone()),
                ..ActionParams::default()
            };
            raw.push((ActionType::Discover, format!("DISCOVER [{}] {}{stats}", opt.index + 1, opt.name), params));
        }
        return number_actions(raw);
    }

    if state.phase != Phase::Recruiting {
        return Vec::new();
    }

    let hand_full = state.hand.len() >= 10;
    for (idx, offer) in state.shop.iter().enumerate().filter(|(_, o)| state.gold >= o.cost && !hand_full) {
        let label = format!(
            "BUY [{}] {} ({}{}, {}g){}",
            idx + 1,
            offer.name,
            stats_or_type(&offer.card_type, offer.atk, offer.health),
            opt_prefixed(" ", &offer.minion_type),
            offer.cost,
            keywords_suffix(&offer.keywords)
        );
        let params = ActionParams {
            shop_index: Some(idx),
            shop_count: Some(state.shop.len()),
            entity_id: Some(offer.entity_id),
            cost: Some(offer.cost),
            ..ActionParams::default()
        };
        raw.push((ActionType::Buy, label, params));
    }

    let board_count = state.board.len();
    for (idx, card) in state.hand.iter().enumerate().filter(|(_, c)| c.cost <= state.gold) {
        let base = ActionParams {
            hand_index: Some(idx),
            hand_count: Some(state.hand.len()),
            entity_id: Some(card.entity_id),
            board_count: Some(board_count),
            card_type: Some(card.card_type.clone()),
            ..ActionParams::default()
        };
        if card.card_type == "MINION" {
            if board_count >= 7 {
                continue;
            }
            let positions: &[(usize, &str)] =
                if board_count == 0 { &[(1, "center")] } else { &[(1, "left"), (board_count + 1, "right")] };
            for &(pos, side) in positions {
                let label =
                    format!("PLAY [{}] {} ({}/{}) -> {side} (pos {pos})", idx + 1, card.name, card.atk, card.health);
                raw.push((ActionType::Play, label, ActionParams { board_pos: Some(pos), ..base.clone() }));
            }
        } else if card.needs_target {
            for (b_idx, target) in state.board.iter().enumerate() {
                let label = format!("PLAY [{}] {} -> {} [pos {}]", idx + 1, card.name, target.name, b_idx + 1);
                let params = ActionParams {
                    target_board_index: Some(b_idx),
                    target_entity_id: Some(target.entity_id),
                    ..base.clone()
                };
                raw.push((ActionType::Play, label, params));
            }
        } else {
            raw.push((ActionType::Play, format!("PLAY [{}] {} (spell)", idx + 1, card.name), base));
        }
    }

    for (idx, m) in state.board.iter().enumerate() {
        let label = format!("SELL [{}] {} ({}/{}, +1g)", idx + 1, m.name, m.atk, m.health);
        let params = ActionParams {
            board_index: Some(idx),
            board_count: Some(board_count),
            entity_id: Some(m.entity_id),
            ..ActionParams::default()
        };
        raw.push((ActionType::Sell, label, params));
    }

    for (idx, pair) in state.board.windows(2).enumerate() {
        let label = format!("REORDER swap [{}] {} <-> [{}] {}", idx + 1, pair[0].name, idx + 2, pair[1].name);
        let params = ActionParams {
            from_index: Some(idx),
            to_index: Some(idx + 1),
            board_count: Some(board_count),
            ..ActionParams::default()
        };
        raw.push((ActionType::Reorder, label, params));
    }

    if state.tavern_tier < 6 && state.gold >= state.upgrade_cost {
        let label = format!("UPGRADE Tavern to T{} ({}g)", state.tavern_tier + 1, state.upgrade_cost);
        let params = ActionParams {
            target_tier: Some(state.tavern_tier + 1),
            cost: Some(state.upgrade_cost),
            ..Default::default()
        };
        raw.push((ActionType::Upgrade, label, params));
    }
    if state.gold >= state.refresh_cost {
        let params = ActionParams { cost: Some(state.refresh_cost), ..ActionParams::default() };
        raw.push((ActionType::Refresh, format!("REFRESH shop ({}g)", state.refresh_cost), params));
    }
    if !state.shop.is_empty() {
        let verb = if state.shop_frozen { "UNFREEZE" } else { "FREEZE" };
        let params = ActionParams { currently_frozen: Some(state.shop_frozen), ..ActionParams::default() };
        raw.push((ActionType::Freeze, format!("{verb} shop (0g)"), params));
    }
    if let Some(hero) = &state.hero
        && let Some(power_id) = hero.hero_power_id
        && !hero.hero_power_passive
        && !hero.hero_power_exhausted
        && state.gold >= hero.hero_power_cost
    {
        let name = if hero.hero_power_name.is_empty() { "Use" } else { &hero.hero_power_name };
        let params = ActionParams { entity_id: Some(power_id), cost: Some(hero.hero_power_cost), ..Default::default() };
        raw.push((ActionType::HeroPower, format!("HERO_POWER {name} ({}g)", hero.hero_power_cost), params));
    }

    raw.push((ActionType::EndTurn, "END_TURN (finish recruiting)".into(), ActionParams::default()));
    number_actions(raw)
}

/// Assigns sequential ids `0..K` (Python `_number_actions`).
pub fn number_actions(raw: Vec<(ActionType, String, ActionParams)>) -> Vec<LegalAction> {
    raw.into_iter()
        .enumerate()
        .map(|(action_id, (action_type, label, params))| LegalAction { action_id, action_type, label, params })
        .collect()
}

/// Conservative token estimate: `max(1, ceil(chars / 3))`.
pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(3).max(1)
}

/// Compact deterministic text rendering of a state.
pub fn format_state_text(state: &GameState) -> String {
    let hero_line = match &state.hero {
        Some(h) => {
            let armor = if h.armor > 0 { format!("+{}arm", h.armor) } else { String::new() };
            let mut line = format!("{} HP={}/{}{armor}", h.name, h.health, h.max_health);
            if !h.hero_power_name.is_empty() {
                let status = if h.hero_power_passive {
                    "passive".to_string()
                } else if h.hero_power_exhausted {
                    "used".to_string()
                } else {
                    format!("{}g", h.hero_power_cost)
                };
                line += &format!(" | HPwr={}({status})", h.hero_power_name);
            }
            line
        }
        None => "Hero=Unknown".into(),
    };
    let upgrade = if state.tavern_tier < 6 { format!("Up={}g", state.upgrade_cost) } else { "Up=MAX".into() };
    let tw_active = state.is_timewarped_shop && !state.timewarped_cards.is_empty();
    let currency = if tw_active {
        format!("TIMEWARPED Chronum={}/{}", state.chronum_left, state.chronum_max)
    } else {
        format!("Gold={}/{}", state.gold, state.max_gold)
    };
    let mut lines = vec![format!(
        "T{} [{}] | {hero_line} | {currency} | Tier={} ({upgrade}) | LastCombatDelta={:+}",
        state.turn,
        state.phase.as_str(),
        state.tavern_tier,
        state.last_combat_hp_delta
    )];
    let section = |name: &str, items: Vec<String>| {
        if items.is_empty() { format!("{name}: (empty)") } else { format!("{name}: {}", items.join(" | ")) }
    };
    if tw_active {
        let items = state.timewarped_cards.iter().enumerate().map(|(i, c)| {
            let stats = stats_or_type(&c.card_type, c.atk, c.health);
            format!("{}:{} {stats} {}Chronum{}", i + 1, c.name, c.cost, meta_suffix(&c.minion_type, &c.keywords))
        });
        lines.push(section("TimewarpedShop", items.collect()));
    }
    let board = state.board.iter().enumerate().map(|(i, m)| {
        let golden = if m.golden { "*" } else { "" };
        format!("{}:{golden}{} {}/{}{}", i + 1, m.name, m.atk, m.health, meta_suffix(&m.minion_type, &m.keywords))
    });
    lines.push(section("Board", board.collect()));
    let hand = state.hand.iter().enumerate().map(|(i, c)| {
        let stats =
            if c.card_type == "MINION" { format!(" {}/{}", c.atk, c.health) } else { format!(" {}", c.card_type) };
        format!("{}:{}{stats}", i + 1, c.name)
    });
    lines.push(section("Hand", hand.collect()));
    let shop = state.shop.iter().enumerate().map(|(i, s)| {
        let stats = stats_or_type(&s.card_type, s.atk, s.health);
        let frozen = if s.frozen { "[F]" } else { "" };
        format!("{}:{} {stats} {}g{}{frozen}", i + 1, s.name, s.cost, meta_suffix(&s.minion_type, &s.keywords))
    });
    lines.push(section("Shop", shop.collect()));
    if !state.discover_options.is_empty() {
        let opts = state.discover_options.iter().map(|d| {
            let stats = if d.card_type == "MINION" { format!(" {}/{}", d.atk, d.health) } else { String::new() };
            format!("{}:{}{stats}", d.index + 1, d.name)
        });
        lines.push(format!("Discover: {}", opts.collect::<Vec<_>>().join(" | ")));
    }
    lines.join("\n")
}

/// [`build_prompt_with`] using [`estimate_tokens`].
pub fn build_prompt(
    state: &GameState,
    actions: &[LegalAction],
    playbook_rules: &[String],
    max_prompt_tokens: usize,
) -> Vec<ChatMessage> {
    build_prompt_with(state, actions, playbook_rules, max_prompt_tokens, &estimate_tokens)
}

/// Builds `[system, user]` messages within `max_prompt_tokens` (as counted
/// by `count_tokens`): adds playbook rules while they fit, then compacts
/// action labels to 48 chars, then hard-truncates the user message.
pub fn build_prompt_with(
    state: &GameState,
    actions: &[LegalAction],
    playbook_rules: &[String],
    max_prompt_tokens: usize,
    count_tokens: &dyn Fn(&str) -> usize,
) -> Vec<ChatMessage> {
    let state_block = format_state_text(state);
    let actions_block = std::iter::once("Actions:".to_string())
        .chain(actions.iter().map(|a| format!("[{}] {}", a.action_id, a.label)))
        .collect::<Vec<_>>()
        .join("\n");
    let budget = max_prompt_tokens.saturating_sub(count_tokens(SYSTEM_PROMPT) + 16).max(128);

    let mut included: Vec<String> = Vec::new();
    for rule in playbook_rules.iter().map(|r| r.trim()).filter(|r| !r.is_empty()) {
        let mut candidate = included.clone();
        candidate.push(format!("- {rule}"));
        let user = format!("{state_block}\n\nPlaybook:\n{}\n\n{actions_block}", candidate.join("\n"));
        if count_tokens(&user) > budget {
            break;
        }
        included = candidate;
    }
    let mut user = if included.is_empty() {
        format!("{state_block}\n\n{actions_block}")
    } else {
        format!("{state_block}\n\nPlaybook:\n{}\n\n{actions_block}", included.join("\n"))
    };
    if count_tokens(&user) > budget {
        let compact =
            actions.iter().map(|a| format!("[{}] {}", a.action_id, a.label.chars().take(48).collect::<String>()));
        user = format!("{state_block}\n\nActions:\n{}", compact.collect::<Vec<_>>().join("\n"));
        if actions.is_empty() {
            user = format!("{state_block}\n\nActions:");
        }
        if count_tokens(&user) > budget {
            user = user.chars().take((budget * 3).max(120)).collect();
        }
    }
    vec![
        ChatMessage { role: "system".into(), content: SYSTEM_PROMPT.into() },
        ChatMessage { role: "user".into(), content: user },
    ]
}

/// All `<action> -?\d+ </action>` ids (case-insensitive), in order.
fn action_tags(text: &str) -> Vec<&str> {
    let lower = text.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(off) = lower[from..].find("<action>") {
        let start = from + off + "<action>".len();
        from = start;
        let rest = &text[start..];
        let trimmed = rest.trim_start();
        let num_start = start + rest.len() - trimmed.len();
        let sign = usize::from(trimmed.starts_with('-'));
        let n_digits = trimmed[sign..].bytes().take_while(u8::is_ascii_digit).count();
        if n_digits == 0 {
            continue;
        }
        let num_end = num_start + sign + n_digits;
        let after = text[num_end..].trim_start();
        let close_at = text.len() - after.len();
        if lower[close_at..].starts_with("</action>") {
            out.push(&text[num_start..num_end]);
            from = close_at + "</action>".len();
        }
    }
    out
}

fn extract_think(text: &str, fallback_label: &str) -> String {
    let lower = text.to_ascii_lowercase();
    if let Some(open) = lower.find("<think>")
        && let Some(close) = lower[open + 7..].find("</think>")
    {
        let body = text[open + 7..open + 7 + close].trim();
        if !body.is_empty() {
            return body.to_string();
        }
    }
    let action_start = lower
        .match_indices("<action")
        .map(|(i, _)| i)
        .find(|&i| lower[i + 7..].chars().next().is_none_or(|c| !(c.is_alphanumeric() || c == '_')));
    let mut pre = text[..action_start.unwrap_or(text.len())].to_string();
    for tag in ["</think>", "<think>"] {
        while let Some(i) = pre.to_ascii_lowercase().find(tag) {
            pre.replace_range(i..i + tag.len(), "");
        }
    }
    let pre = pre.trim();
    if !pre.is_empty() {
        return pre.chars().take(400).collect();
    }
    format!("Selected action: {fallback_label} (direct model output without <think> tag)")
}

/// Strictly parses `<think>...</think>` + the last `<action>ID</action>`
/// against the legal action list.
pub fn parse_decision(response_text: &str, actions: &[LegalAction]) -> ParsedDecision {
    let Some(raw_id) = action_tags(response_text).pop() else {
        return ParsedDecision {
            think_text: extract_think(response_text, "INVALID (missing <action> tag)"),
            action_id: None,
            action: None,
            valid: false,
            error: Some("Missing <action>ID</action> tag".into()),
        };
    };
    let Ok(action_id) = raw_id.parse::<i64>() else {
        return ParsedDecision {
            think_text: extract_think(response_text, &format!("INVALID ('{raw_id}')")),
            action_id: None,
            action: None,
            valid: false,
            error: Some(format!("Non-integer action ID: '{raw_id}'")),
        };
    };
    match actions.iter().find(|a| a.action_id as i64 == action_id) {
        Some(action) => ParsedDecision {
            think_text: extract_think(response_text, &action.label),
            action_id: Some(action_id),
            action: Some(action.clone()),
            valid: true,
            error: None,
        },
        None => {
            let max = actions.iter().map(|a| a.action_id as i64).max().unwrap_or(-1);
            ParsedDecision {
                think_text: extract_think(response_text, &format!("ILLEGAL ID {action_id}")),
                action_id: Some(action_id),
                action: None,
                valid: false,
                error: Some(format!("Illegal action ID {action_id}; valid range 0..{max}")),
            }
        }
    }
}
