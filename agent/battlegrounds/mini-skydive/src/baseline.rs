use crate::game::Observation;
use crate::prompt::{ActionType, LegalAction};
use crate::rng::SplitMix64;

pub fn greedy(obs: &Observation) -> LegalAction {
    let by_type = |t: ActionType| obs.actions.iter().filter(move |a| a.action_type == t);
    let hero_power_useful = obs.state.board.first().is_some_and(|m| !m.keywords.iter().any(|k| k == "Reborn"));
    by_type(ActionType::Play)
        .next_back()
        .or_else(|| {
            by_type(ActionType::Buy).max_by_key(|a| {
                let m = a.params.shop_index.and_then(|i| obs.state.shop.get(i));
                (m.map_or(0, |m| m.atk + m.health), std::cmp::Reverse(a.action_id))
            })
        })
        .or_else(|| by_type(ActionType::HeroPower).find(|_| hero_power_useful))
        .or_else(|| by_type(ActionType::Upgrade).next())
        .or_else(|| by_type(ActionType::EndTurn).next())
        .unwrap_or(&obs.actions[0])
        .clone()
}

pub fn random(obs: &Observation, rng: &mut SplitMix64) -> LegalAction {
    obs.actions[rng.index(obs.actions.len())].clone()
}

pub fn passive(obs: &Observation) -> LegalAction {
    obs.actions.iter().find(|a| a.action_type == ActionType::EndTurn).unwrap_or(&obs.actions[0]).clone()
}
