//! Ports of the relevant v0.2 `scripts/test_battlegrounds.py` tests plus
//! simulator / replay / render tests that are new in Rust.

use std::collections::BTreeMap;

use mini_skydive::baseline::greedy;
use mini_skydive::executor::bezier_path;
use mini_skydive::frames::GateReason;
use mini_skydive::game::{SimGameConfig, action_signature, filter_suppressed_actions, recruiting_state_key};
use mini_skydive::power_log::EventKind;
use mini_skydive::prompt::{build_prompt_with, estimate_tokens};
use mini_skydive::reward::{PLACEMENT_REWARDS, build_turn_group_ids, combat_hp_reward, turn_bucket};
use mini_skydive::*;

const SYNTHETIC_LOG: &str = include_str!("../replay/synthetic-power.log");
const DISCOVER_LOG: &str = include_str!("../replay/discover-choices.log");

fn phases() -> (Vec<&'static str>, Vec<&'static str>) {
    let lines: Vec<&str> = SYNTHETIC_LOG.lines().collect();
    let split = lines.iter().position(|l| l.contains("BLOCK_START BlockType=PLAY")).unwrap();
    (lines[..split].to_vec(), lines[split..].to_vec())
}

#[test]
fn power_log_full_lifecycle() {
    let (phase1, phase2) = phases();
    let mut parser = PowerLogParser::default();
    let events1 = parser.feed_lines(phase1);
    assert!(events1.iter().any(|e| matches!(e.kind, EventKind::GameStarted { .. })));
    let s1 = parser.state();
    assert_eq!((s1.phase, s1.turn, s1.local_player_id, s1.bob_player_id), (Phase::Recruiting, 1, 1, 2));
    assert_eq!((s1.gold, s1.max_gold, s1.tavern_tier, s1.upgrade_cost), (3, 3, 1, 5));
    let hero = s1.hero.as_ref().unwrap();
    assert_eq!((hero.name.as_str(), hero.health, hero.armor, hero.effective_hp()), ("The Lich King", 30, 10, 40));
    assert_eq!(hero.hero_power_name, "Reborn Rites");
    assert_eq!(s1.shop.len(), 2);
    assert_eq!(s1.shop[0].name, "Alleycat");
    assert!(s1.shop[0].keywords.contains(&"Taunt".into()));
    assert_eq!(s1.shop[0].minion_type, "Beast");
    assert_eq!(s1.shop[1].name, "Sellemental");
    assert!(s1.shop[1].keywords.contains(&"Divine Shield".into()));
    assert!(s1.shop_frozen);

    let events2 = parser.feed_lines(phase2);
    assert!(events2.iter().any(|e| matches!(e.kind, EventKind::CombatEnded { dealt: 6, taken: 2, .. })));
    assert!(events2.iter().any(|e| matches!(e.kind, EventKind::GameOver { placement: Some(2) })));
    let s2 = parser.state();
    assert_eq!((s2.phase, s2.placement, s2.tavern_tier, s2.gold), (Phase::GameOver, Some(2), 2, 4));
    assert_eq!(s2.board.len(), 1);
    assert_eq!(s2.board[0].name, "Alleycat");
    assert!(s2.board[0].keywords.contains(&"Reborn".into()));
    assert!(s2.shop.is_empty());
    assert_eq!((s2.last_opponent_damage_dealt, s2.last_player_damage_taken, s2.last_combat_hp_delta), (6, 2, 4));
}

#[test]
fn power_log_discover_choices() {
    let mut parser = PowerLogParser::default();
    parser.feed_lines(phases().0);
    let lines: Vec<&str> = DISCOVER_LOG.lines().collect();
    let events = parser.feed_lines(lines[..3].iter().copied());
    assert!(events.iter().any(|e| matches!(e.kind, EventKind::DiscoverOpened { .. })));
    let state = parser.state();
    assert_eq!(state.discover_options.len(), 2);
    assert_eq!(state.discover_options[0].name, "Alleycat");
    let legal = generate_legal_actions(&state);
    assert_eq!(legal.len(), 2);
    assert!(legal.iter().all(|a| a.action_type == ActionType::Discover));
    let closed = parser.feed_line(lines[3]);
    assert!(closed.iter().any(|e| e.kind == EventKind::DiscoverClosed));
    assert!(parser.state().discover_options.is_empty());
}

fn prompt_state() -> GameState {
    let hero = HeroState {
        entity_id: 64,
        card_id: "TB_BaconShop_HERO_22".into(),
        name: "The Lich King".into(),
        health: 28,
        max_health: 30,
        armor: 4,
        hero_power_id: Some(65),
        hero_power_name: "Reborn Rites".into(),
        ..HeroState::default()
    };
    let minion = |id, cid, name, pos, atk, hp, tribe: &str, kw: &[&str]| MinionState {
        minion_type: tribe.into(),
        keywords: kw.iter().map(|k| k.to_string()).collect(),
        ..MinionState::new(id, cid, name, pos, atk, hp)
    };
    GameState {
        turn: 5,
        phase: Phase::Recruiting,
        hero: Some(hero),
        gold: 7,
        max_gold: 7,
        tavern_tier: 2,
        upgrade_cost: 6,
        board: vec![
            minion(101, "CFM_315", "Alleycat", 1, 3, 3, "Beast", &["Reborn"]),
            minion(102, "BGS_071", "Deflect-o-Bot", 2, 5, 4, "Mech", &["Divine Shield"]),
        ],
        hand: vec![
            HandCard { minion_type: "Elemental".into(), ..HandCard::minion(201, "BGS_115", "Sellemental", 1, 2, 2) },
            HandCard {
                card_type: "SPELL".into(),
                needs_target: true,
                ..HandCard::minion(202, "BG20_GEM", "Blood Gem", 2, 0, 0)
            },
        ],
        shop: vec![
            minion(301, "BGS_028", "Deck Swabbie", 1, 2, 2, "Pirate", &[]),
            minion(302, "BG20_100", "Sun-Bacon Relaxer", 2, 1, 2, "Quilboar", &[]),
        ],
        ..GameState::default()
    }
}

#[test]
fn legal_actions_prompt_budget_and_strict_parser() {
    let state = prompt_state();
    let actions = generate_legal_actions(&state);
    use ActionType::*;
    for t in [Buy, Play, Sell, Reorder, Upgrade, Refresh, Freeze, HeroPower, EndTurn] {
        assert!(actions.iter().any(|a| a.action_type == t), "missing {t:?}");
    }
    assert!(actions.iter().enumerate().all(|(i, a)| a.action_id == i));
    assert_eq!(generate_legal_actions(&state), actions);
    assert_eq!(actions[0].label, "BUY [1] Deck Swabbie (2/2 Pirate, 3g)");
    assert!(actions.iter().any(|a| a.label == "PLAY [2] Blood Gem -> Deflect-o-Bot [pos 2]"));

    let rules: Vec<String> =
        (0..40).map(|i| format!("Heuristic #{i}: prioritize tempo and triple efficiency on tavern tiers.")).collect();
    let messages = build_prompt(&state, &actions, &rules, 1200);
    assert!(messages.iter().map(|m| estimate_tokens(&m.content)).sum::<usize>() <= 1200);
    assert!(messages[1].content.contains("Playbook:\n- Heuristic #0"));
    assert!(messages[1].content.starts_with(
        "T5 [recruiting] | The Lich King HP=28/30+4arm | HPwr=Reborn Rites(0g) | Gold=7/7 | Tier=2 (Up=6g) | \
         LastCombatDelta=+0\nBoard: 1:Alleycat 3/3(Beast;Reborn)"
    ));
    let tight = build_prompt(&state, &actions, &rules, 200);
    assert!(estimate_tokens(&tight[1].content) <= 128);
    let words = |s: &str| s.split_whitespace().count();
    let by_words = build_prompt_with(&state, &actions, &rules, 600, &words);
    assert!(by_words.iter().map(|m| words(&m.content)).sum::<usize>() <= 600);
    assert!(by_words[1].content.contains("Playbook:"));

    let ok = parse_decision("<think>Buy Deck Swabbie for economy.</think>\n<action>0</action>", &actions);
    assert!(ok.valid);
    assert_eq!((ok.action_id, ok.action.as_ref()), (Some(0), Some(&actions[0])));
    assert!(ok.think_text.contains("Deck Swabbie"));
    let last_wins = parse_decision("<ACTION> 1 </ACTION> changed my mind <action>2</action>", &actions);
    assert_eq!(last_wins.action_id, Some(2));
    assert_eq!(
        last_wins.think_text,
        "Selected action: ".to_string() + &actions[2].label + " (direct model output without <think> tag)"
    );
    let out_of_range = parse_decision("<think>Oops</think><action>999</action>", &actions);
    assert!(!out_of_range.valid && out_of_range.action.is_none());
    assert_eq!(out_of_range.error.unwrap(), format!("Illegal action ID 999; valid range 0..{}", actions.len() - 1));
    let missing = parse_decision("I think we should buy slot 1", &actions);
    assert!(!missing.valid && missing.action_id.is_none());
    assert_eq!(missing.think_text, "I think we should buy slot 1");
    let (fallback, invalid) = missing.resolve(&actions).unwrap();
    assert!(invalid && fallback.action_type == ActionType::EndTurn);
}

#[test]
fn board_geometry_centering_and_commands() {
    let geom = BoardGeometry::default();
    assert_eq!(geom.board_slot(0, 1), Point::new(640.0, 400.0));
    for count in 2..8 {
        let (left, right) = (geom.board_slot(0, count), geom.board_slot(count - 1, count));
        assert!(((left.x + right.x) / 2.0 - 640.0).abs() < 1e-6);
        assert!(left.x < right.x && left.y == 400.0 && right.y == 400.0);
    }
    for count in 2..11 {
        let xs: Vec<f64> = (0..count).map(|i| geom.hand_slot(i, count).x).collect();
        assert!(xs.windows(2).all(|w| w[0] < w[1]));
    }
    let (p0, p1) = (Point::new(400.0, 265.0), Point::new(640.0, 620.0));
    let mut rng = SplitMix64::new(3);
    for pts in [bezier_path(p0, p1, 16, None), bezier_path(p0, p1, 16, Some(&mut rng))] {
        assert_eq!((pts.len(), pts[0], pts[16]), (17, p0, p1));
    }

    let state = GameState {
        turn: 1,
        phase: Phase::Recruiting,
        gold: 6,
        shop: vec![MinionState::new(1, "CFM_315", "Alleycat", 1, 1, 1)],
        board: vec![MinionState::new(2, "BGS_115", "Sellemental", 1, 2, 2)],
        hand: vec![HandCard::minion(3, "BGS_028", "Deck Swabbie", 1, 2, 2)],
        ..GameState::default()
    };
    let in_bounds = |p: &Point| (0.0..=1280.0).contains(&p.x) && (0.0..=720.0).contains(&p.y);
    for action in generate_legal_actions(&state) {
        let cmds = action_to_commands(&action, &state, &geom);
        assert_eq!(cmds.len(), 1);
        match &cmds[0] {
            Command::Click { at, .. } => assert!(in_bounds(at)),
            Command::Drag { from, to, duration_ms, .. } => {
                assert!(in_bounds(from) && in_bounds(to) && *duration_ms == 380)
            }
            Command::Wait { .. } => panic!("unexpected wait"),
        }
    }
    // Anchors are calibrated at 16:10 and projected to the window's aspect
    // (#24): exact at 16:10, offsets from the center contract by 0.9 at 16:9.
    let scaled = BoardGeometry::new(640.0, 360.0, 100.0, 50.0);
    assert_eq!(scaled.end_turn_button(), Point::new(617.1, 214.5));
    assert_eq!(executor::normalized_to_pixel(0.5, 2.0, &scaled), Point::new(420.0, 410.0));
    type Anchor = fn(&BoardGeometry) -> Point;
    let anchors: [(Anchor, f64, f64); 5] = [
        (BoardGeometry::upgrade_button, 512.0, 131.0),
        (BoardGeometry::refresh_button, 764.0, 131.0),
        (BoardGeometry::freeze_button, 842.0, 118.0),
        (BoardGeometry::hero_power_button, 756.0, 578.0),
        (BoardGeometry::end_turn_button, 1078.0, 329.0),
    ];
    for (w, h) in [(1440.0, 900.0), (1920.0, 1080.0), (1920.0, 933.0)] {
        let g = BoardGeometry::new(w, h, 0.0, 0.0);
        for (anchor, x, y) in anchors {
            let p = anchor(&g);
            let expected = 0.5 + (x / 1280.0 - 0.5) * (1.6 / (w / h));
            assert!((p.x / w - expected).abs() < 1e-3 && (p.y / h - y / 720.0).abs() < 1e-3, "{w}x{h} {p:?}");
        }
        assert_eq!(g.board_slot(0, 1).x, w / 2.0);
    }
    assert!((BoardGeometry::default().end_turn_button().x / 1280.0 - 0.808).abs() < 0.003);
    assert_eq!(BoardGeometry::new(500.0, 1000.0, 0.0, 0.0).project(0.95, -1.0), (0.99, 0.01));
}

#[test]
fn rewards_and_turn_bucket_loss_compatibility() {
    assert_eq!(PLACEMENT_REWARDS, [1.0, 0.6, 0.35, 0.15, -0.15, -0.35, -0.6, -1.0]);
    assert_eq!(placement_reward(Some(1)).unwrap(), 1.0);
    assert_eq!(placement_reward(Some(8)).unwrap(), -1.0);
    assert_eq!(placement_reward(None).unwrap(), 0.0);
    assert!(placement_reward(Some(9)).is_err());
    assert!((combat_hp_reward(30, 0) - 0.3).abs() < 1e-9);
    assert!((combat_hp_reward(0, 30) + 0.3).abs() < 1e-9);
    assert!((combat_hp_reward(9, 3) - 0.3).abs() < 1e-9);
    assert!((combat_hp_reward(6, 3) - 0.2).abs() < 1e-9);

    let step = |id: &str, turn, idx, t: &str| StepOutcome {
        response_id: id.into(),
        turn,
        step_idx: idx,
        action_type: t.into(),
        ..StepOutcome::default()
    };
    let steps = vec![
        step("r1", 1, 0, "BUY"),
        StepOutcome { unspent_gold_at_end_turn: 3, ..step("r2", 2, 1, "END_TURN") },
        StepOutcome { truncated: true, ..step("r3", 6, 2, "PLAY") },
        step("r4", 10, 3, "END_TURN"),
    ];
    let config = RewardConfig { gamma: 0.9, ..RewardConfig::default() };
    let deltas = BTreeMap::from([(1, 15), (2, -15)]);
    let r = compute_step_rewards(&steps, Some(1), &deltas, &config).unwrap();
    let expected = [0.9f64.powi(3) + 0.3, 0.81 - 0.3 - 0.06, 0.9 - 0.2, 1.0];
    for (got, want) in r.iter().zip(expected) {
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }
    assert!(compute_step_rewards(&steps, Some(1), &deltas, &RewardConfig { gamma: 0.0, ..config }).is_err());
    assert!(compute_step_rewards(&[], Some(1), &deltas, &RewardConfig::default()).unwrap().is_empty());

    assert_eq!(
        build_turn_group_ids(&[1, 4, 5, 8, 9, 12], "bg"),
        ["bg:early", "bg:early", "bg:mid", "bg:mid", "bg:late", "bg:late"]
    );
    assert_eq!((turn_bucket(4), turn_bucket(5), turn_bucket(9)), ("early", "mid", "late"));
}

#[test]
fn frame_diff_gate_and_rolling_buffer() {
    let solid = |v: u8| image::RgbImage::from_pixel(640, 360, image::Rgb([v, v, v]));
    let (dark, slight, bright) = (solid(30), solid(45), solid(230));
    let mut gate = FrameDiffGate::new(0.025, 0.12, 4.0);
    let r0 = gate.evaluate(&dark, 10.0);
    assert!(r0.accepted && !r0.scene_cut && r0.reason == GateReason::Initial);
    let r1 = gate.evaluate(&dark, 10.5);
    assert!(!r1.accepted && r1.reason == GateReason::Static && r1.diff < 0.005);
    let r2 = gate.evaluate(&slight, 11.0);
    assert!(r2.accepted && !r2.scene_cut && r2.reason == GateReason::Motion);
    assert!((0.025..0.12).contains(&r2.diff));
    let r3 = gate.evaluate(&bright, 11.4);
    assert!(r3.accepted && r3.scene_cut && r3.reason == GateReason::SceneCut && r3.diff >= 0.12);
    let r4 = gate.evaluate(&bright, 16.0);
    assert!(r4.accepted && !r4.scene_cut && r4.reason == GateReason::MaxIdle);

    let mut buf = RollingFrameBuffer::new(2);
    for (i, frame) in [dark, slight, bright].into_iter().enumerate() {
        buf.push(frame, 0.05 * (i + 1) as f64, i == 2, i as f64);
    }
    assert_eq!(buf.len(), 2);
    assert_eq!(buf.frames().map(|f| f.seq).collect::<Vec<_>>(), [2, 3]);
    let latest = buf.latest().unwrap();
    assert!(latest.seq == 3 && latest.scene_cut);
}

#[test]
fn placement_text_extraction() {
    assert_eq!(extract_placement_from_text("本局获得第三名"), Some(3));
    assert_eq!(extract_placement_from_text("第 5 名"), Some(5));
    assert_eq!(extract_placement_from_text("We finished 2nd overall"), Some(2));
    assert_eq!(extract_placement_from_text("Placed #4 after combat"), Some(4));
    assert_eq!(extract_placement_from_text("rank 9 or 12th"), None);
    assert_eq!(extract_placement_from_text(""), None);
}

fn end_turn(obs: &Observation) -> LegalAction {
    obs.actions.iter().find(|a| a.action_type == ActionType::EndTurn).unwrap().clone()
}

/// Plays one match; returns (placement, outcomes).
fn play(game: &mut dyn Game, mut policy: impl FnMut(&Observation) -> LegalAction) -> (u8, Vec<StepOutcome>) {
    let mut outcomes = Vec::new();
    while let Some(obs) = game.observe().unwrap() {
        outcomes.push(game.act(&policy(&obs)).unwrap());
    }
    (game.placement().expect("placement"), outcomes)
}

fn sim(seed: u64, max_turns: u32) -> SimGame {
    let sim = SimConfig { seed, max_turns, ..SimConfig::default() };
    SimGame::new(SimGameConfig { sim, frame_size: None, ..SimGameConfig::default() })
}

#[test]
fn simulator_is_deterministic() {
    let trace = |seed: u64| {
        let mut game = SimGame::with_seed(seed);
        let mut seen = Vec::new();
        while let Some(obs) = game.observe().unwrap() {
            seen.push((serde_json::to_string(&obs.state).unwrap(), obs.actions.clone(), obs.frame.unwrap().into_raw()));
            let action = greedy(&Observation { frame: None, ..obs });
            game.act(&action).unwrap();
        }
        (seen, game.placement(), game.simulator().opponents().to_vec())
    };
    let (a, b) = (trace(11), trace(11));
    assert_eq!(a.0, b.0);
    assert_eq!((a.1, &a.2), (b.1, &b.2));
    assert!(a.1.is_some());
    assert_ne!(trace(12).0, a.0);
}

#[test]
fn simulator_actions_matter_for_placement() {
    let mean = |max_turns: u32, policy: &dyn Fn(&Observation, &mut SplitMix64) -> LegalAction| {
        let total: u32 = (0..50u64)
            .map(|seed| {
                let mut rng = SplitMix64::new(seed + 1000);
                play(&mut sim(seed, max_turns), |obs| policy(obs, &mut rng)).0 as u32
            })
            .sum();
        total as f64 / 50.0
    };
    let random = |obs: &Observation, rng: &mut SplitMix64| obs.actions[rng.index(obs.actions.len())].clone();
    for max_turns in [3, 8] {
        let g = mean(max_turns, &|obs, _| greedy(obs));
        let p = mean(max_turns, &|obs, _| end_turn(obs));
        let r = mean(max_turns, &random);
        println!("max_turns={max_turns}: greedy={g:.2} random={r:.2} passive={p:.2}");
        assert!(g + 2.0 <= p, "greedy {g} vs passive {p}");
        assert!(g + 0.5 <= r, "greedy {g} vs random {r}");
    }
}

#[test]
fn sim_dry_run_agent_loop_and_rewards() {
    // Mirrors the v0.2 dry-run agent: mock model output → strict parse →
    // executor → simulator; rewards per step (seed 7, 2 turns).
    let mut game = sim(7, 2);
    let mut executor = DryRunExecutor::default();
    let (mut steps, mut deltas) = (Vec::new(), BTreeMap::new());
    let mut suppressed = Vec::new();
    while let Some(obs) = game.observe().unwrap() {
        let actions = filter_suppressed_actions(&obs.actions, &suppressed);
        let prompt = build_prompt(&obs.state, &actions, &["Buy economy units on turn 1 when offered.".into()], 1200);
        assert!(prompt[1].content.contains("Actions:\n[0]"));
        let reply = if steps.len() == 1 {
            "no tags".to_string()
        } else {
            format!(
                "<think>go</think><action>{}</action>",
                greedy(&Observation { actions: actions.clone(), ..obs.clone() }).action_id
            )
        };
        let decision = parse_decision(&reply, &actions);
        let (action, invalid) = decision.resolve(&actions).unwrap();
        if action.action_type == ActionType::Refresh {
            suppressed.push(action_signature(&action));
        }
        executor.execute_action(&action, &obs.state).unwrap();
        let mut outcome = game.act(&action).unwrap();
        outcome.invalid_action = invalid;
        if outcome.combat_hp_delta != 0 {
            deltas.insert(outcome.turn, outcome.combat_hp_delta);
        }
        steps.push(outcome);
    }
    let placement = game.placement();
    assert!(placement.is_some_and(|p| (1..=8).contains(&p)));
    let rewards = compute_step_rewards(&steps, placement, &deltas, &RewardConfig::default()).unwrap();
    assert!(rewards.len() >= 2 && rewards.iter().all(|r| r.is_finite()));
    assert_eq!(executor.history.len(), rewards.len());
    assert!(steps[1].invalid_action && steps[1].action_type == "END_TURN");
    assert_eq!(steps.last().unwrap().action_type, "END_TURN");
    let groups = build_turn_group_ids(&steps.iter().map(|s| s.turn).collect::<Vec<_>>(), "bg");
    assert!(groups.iter().all(|g| g == "bg:early"));
}

#[test]
fn sim_game_forces_end_turn_and_truncates() {
    let mut game = SimGame::new(SimGameConfig {
        sim: SimConfig { seed: 5, max_turns: 8, ..SimConfig::default() },
        frame_size: None,
        max_steps_per_turn: 3,
        max_total_steps: 10,
    });
    let mut outcomes = Vec::new();
    while let Some(obs) = game.observe().unwrap() {
        if outcomes.len() % 4 == 3 {
            assert_eq!(obs.actions.len(), 1);
            assert_eq!(obs.actions[0].action_type, ActionType::EndTurn);
        }
        let freeze = obs.actions.iter().find(|a| a.action_type == ActionType::Freeze).cloned();
        outcomes.push(game.act(&freeze.unwrap_or_else(|| obs.actions[0].clone())).unwrap());
    }
    assert_eq!(outcomes.len(), 10);
    assert!(outcomes.last().unwrap().truncated);
    assert!(matches!(game.act(&end_turn_action()), Err(Error::GameOver)));
}

fn end_turn_action() -> LegalAction {
    generate_legal_actions(&GameState { phase: Phase::Recruiting, ..GameState::default() }).pop().unwrap()
}

#[test]
fn replay_game_walks_synthetic_log() {
    let walk = || {
        let mut game = ReplayGame::new(SYNTHETIC_LOG, None);
        let mut keys = Vec::new();
        let mut outcomes = Vec::new();
        while let Some(obs) = game.observe().unwrap() {
            assert!(obs.frame.as_ref().is_some_and(|f| f.dimensions() == (640, 360)));
            assert!(!obs.actions.is_empty());
            keys.push(recruiting_state_key(&obs.state));
            let action = obs.actions.first().unwrap().clone();
            outcomes.push(game.act(&action).unwrap());
        }
        (keys, outcomes, game.placement(), game.executor().history.clone(), game.events().to_vec())
    };
    let (keys, outcomes, placement, history, events) = walk();
    assert_eq!(walk().0, keys);
    assert_eq!(walk().3, history);
    println!("replay decision points: {}", keys.len());
    assert!(keys.len() >= 3, "{keys:?}");
    assert!(keys.windows(2).all(|w| w[0] != w[1]));
    assert_eq!(placement, Some(2));
    assert_eq!(history.len(), outcomes.len());
    assert_eq!(outcomes.iter().map(|o| o.combat_hp_delta).sum::<i32>(), 4);
    let first = &keys[0];
    assert_eq!((first.turn, first.phase), (1, Phase::Recruiting));
    assert!(keys.iter().any(|k| k.shop_ids == [71, 72] && k.shop_frozen));
    assert!(keys.iter().any(|k| k.board_ids == [71]));
    assert!(events.iter().any(|e| matches!(e.kind, EventKind::GameOver { placement: Some(2) })));
}

#[test]
fn replay_game_stops_at_discover() {
    let (phase1, _) = phases();
    let log = format!("{}\n{DISCOVER_LOG}", phase1.join("\n"));
    let mut game = ReplayGame::new(&log, None).with_frame_size(None);
    let mut discover_steps = 0;
    while let Some(obs) = game.observe().unwrap() {
        assert!(obs.frame.is_none());
        if !obs.state.discover_options.is_empty() {
            discover_steps += 1;
            assert!(obs.actions.iter().all(|a| a.action_type == ActionType::Discover));
        }
        let action = obs.actions[1.min(obs.actions.len() - 1)].clone();
        game.act(&action).unwrap();
    }
    assert_eq!(discover_steps, 1);
    assert_eq!(game.placement(), None);
    let geom = BoardGeometry::default();
    assert!(game.executor().history.iter().any(|batch| matches!(
        &batch[0],
        Command::Click { at, .. } if *at == geom.discover_slot(1, 2)
    )));
}

#[test]
fn render_frame_is_deterministic_and_state_sensitive() {
    let state = prompt_state();
    let a = render_frame(&state, 320, 180);
    assert_eq!(a.dimensions(), (320, 180));
    assert_eq!(a, render_frame(&state, 320, 180));
    let mut changed = state.clone();
    changed.board[0].atk += 5;
    assert_ne!(a, render_frame(&changed, 320, 180));
    let mut poorer = state.clone();
    poorer.gold = 1;
    assert_ne!(a, render_frame(&poorer, 320, 180));
    let mut gate = FrameDiffGate::default();
    gate.evaluate(&render_frame(&state, 640, 360), 0.0);
    assert!(gate.evaluate(&render_frame(&GameState::default(), 640, 360), 0.1).accepted);
}
