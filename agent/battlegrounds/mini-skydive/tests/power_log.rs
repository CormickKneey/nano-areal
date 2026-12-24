use mini_skydive::power_log::{EventKind, is_continuation_line};
use mini_skydive::{GameState, MinionState, PowerLogParser};

const SYNTHETIC_LOG: &str = include_str!("../replay/synthetic-power.log");

fn recruiting_parser() -> PowerLogParser {
    let lines: Vec<&str> = SYNTHETIC_LOG.lines().collect();
    let split = lines.iter().position(|l| l.contains("BLOCK_START BlockType=PLAY")).unwrap();
    let mut parser = PowerLogParser::default();
    parser.feed_lines(lines[..split].iter().copied());
    parser
}

fn after(lines: &[&str]) -> GameState {
    let mut parser = recruiting_parser();
    parser.feed_lines(lines.iter().copied());
    parser.state()
}

fn board_minion(state: &GameState, entity_id: u32) -> &MinionState {
    state.board.iter().find(|m| m.entity_id == entity_id).unwrap_or_else(|| panic!("{entity_id} not on board"))
}

#[test]
fn line_prefix_is_optional_level_timestamp_and_source() {
    let cases = [
        ("D 18:00:01.0000001 GameState.DebugPrintPower() -     tag=ZONE value=PLAY", true),
        ("D 18:00:01 GameState.DebugPrintPower() - tag=ZONE value=PLAY", true),
        ("GameState.DebugPrintPower() - tag=ZONE value=PLAY", true),
        ("    tag=ZONE value=PLAY", true),
        ("tag=ZONE value=PLAY\r\n", true),
        ("D 18:00:01.0000001 GameState.DebugPrintEntityChoices() -   Entities[0]=[id=5]", true),
        ("GameState.SendChoices() - id=5", false),
        ("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION", false),
        (
            "D 18:00:01.0000001 GameState.DebugPrintPower() - TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION",
            false,
        ),
        ("d 18:00:01.0000001 GameState.DebugPrintPower() - tag=ZONE value=PLAY", false),
        ("D 8:00:01.0000001 GameState.DebugPrintPower() - tag=ZONE value=PLAY", false),
        ("D 18:00:01. GameState.DebugPrintPower() - tag=ZONE value=PLAY", false),
        ("D 18:00:01.0000001 () - tag=ZONE value=PLAY", false),
        ("", false),
    ];
    for (line, want) in cases {
        assert_eq!(is_continuation_line(line), want, "{line:?}");
    }
}

#[test]
fn only_game_state_sources_drive_the_parser() {
    let mut parser = PowerLogParser::default();
    assert!(parser.feed_line("D 18:00:01.0000001 PowerTaskList.DebugPrintPower() - CREATE_GAME").is_empty());
    assert!(parser.feed_line("D 18:00:01.0000001 PowerProcessor.DoTaskListForCard() - CREATE_GAME").is_empty());
    assert!(parser.feed_line("").is_empty());
    let started = parser.feed_line("D 18:00:01.0000001 GameState.DebugPrintPower() - CREATE_GAME");
    assert!(matches!(started.as_slice(), [e] if matches!(e.kind, EventKind::GameStarted { .. })));
    assert!(
        matches!(parser.feed_line("CREATE_GAME").as_slice(), [e] if matches!(e.kind, EventKind::GameStarted { .. }))
    );
}

#[test]
fn bracketed_entity_with_nested_brackets_and_empty_card_id() {
    let state =
        after(&["D 18:00:01.0000001 GameState.DebugPrintPower() - TAG_CHANGE Entity=[entityName=UNKNOWN ENTITY \
         [cardType=INVALID] id=91 zone=HAND zonePos=1 cardId= player=1] tag=ATK value=4"]);
    let card = state.hand.iter().find(|c| c.entity_id == 91).expect("entity 91 in hand");
    assert_eq!((card.name.as_str(), card.card_id.as_str(), card.position, card.atk), ("Unknown", "", 1, 4));
}

#[test]
fn bracketed_entity_name_may_contain_spaces_and_dots() {
    let state = after(&[
        "TAG_CHANGE Entity=[entityName=A. F. Kay id=92 zone=PLAY zonePos=1 cardId= player=1] tag=CARDTYPE value=MINION",
        "TAG_CHANGE Entity=[entityName=A. F. Kay id=92 zone=PLAY zonePos=1 cardId= player=1] tag=CARDRACE value=PET",
    ]);
    let kay = board_minion(&state, 92);
    assert_eq!((kay.name.as_str(), kay.position, kay.minion_type.as_str()), ("A. F. Kay", 1, "Beast"));
}

#[test]
fn bare_entity_name_may_contain_spaces() {
    let state = after(&["TAG_CHANGE Entity=Ann Smith#1234 tag=RESOURCES value=7"]);
    assert_eq!(state.max_gold, 7);
    let state = after(&["TAG_CHANGE Entity=TestHero tag=RESOURCES_USED value=2"]);
    assert_eq!(state.gold, 1);
}

#[test]
fn tag_values_are_trimmed_and_unknown_races_title_cased() {
    let cases = [
        ("20", "Beast"),
        ("PET", "Beast"),
        ("mechanical", "Mech"),
        ("92", "Naga"),
        ("weird RACE", "Weird Race"),
        ("Weird_rAce", "Weird_Race"),
    ];
    for (raw, want) in cases {
        let race = format!("D 18:00:01.0000001 GameState.DebugPrintPower() -     tag=CARDRACE value={raw}  ");
        let state = after(&[
            "FULL_ENTITY - Creating ID=93 CardID=",
            "    tag=CONTROLLER value=1",
            "    tag=CARDTYPE value=MINION",
            "    tag=ZONE value=PLAY",
            &race,
        ]);
        assert_eq!(board_minion(&state, 93).minion_type, want, "{raw:?}");
    }
}
