use std::path::Path;

use archon_tokenizer::{
    Detokenizer, HermesToolParser, NoToolParser, StopMatcher, Tokenizer, ToolCall, ToolCallSplitter,
};
use serde_json::json;

fn tiny() -> Tokenizer {
    Tokenizer::from_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl")).unwrap()
}

fn stream(d: &mut Detokenizer, ids: &[u32]) -> Vec<String> {
    ids.iter().map(|&id| d.push(id).unwrap()).collect()
}

fn run(m: &mut StopMatcher, pieces: &[&str]) -> String {
    let mut out: String = pieces.iter().map(|p| m.push(p)).collect();
    if m.hit().is_none() {
        out.push_str(&m.flush());
    }
    out
}

fn split_stream(text: &str, chunk: usize) -> (String, Vec<ToolCall>) {
    let p = HermesToolParser;
    let mut s = ToolCallSplitter::new(&p);
    let mut content = String::new();
    let chars: Vec<char> = text.chars().collect();
    for piece in chars.chunks(chunk) {
        content.push_str(&s.push(&piece.iter().collect::<String>()));
    }
    let (tail, calls) = s.finish(&p);
    (content + &tail, calls)
}

#[test]
fn detokenizer_deltas_concatenate_to_the_full_decode() {
    let tok = tiny();
    let mut ids = tok.encode("héllo 世界 <|im_end|>ok 🙂").unwrap();
    ids.extend([0xF0, 0x9F]);
    for skip in [true, false] {
        let mut d = Detokenizer::new(tok.clone(), skip);
        let deltas = stream(&mut d, &ids);
        assert!(deltas.iter().all(|s| !s.contains(char::REPLACEMENT_CHARACTER)), "{deltas:?}");
        let out = deltas.concat() + &d.flush().unwrap();
        assert_eq!(out, tok.decode(&ids, skip).unwrap(), "skip={skip}");
    }
}

#[test]
fn detokenizer_holds_incomplete_utf8_until_the_character_completes() {
    let tok = tiny();
    let mut d = Detokenizer::new(tok.clone(), false);
    let ids = tok.encode("世").unwrap();
    assert_eq!(ids.len(), 3);
    assert_eq!(stream(&mut d, &ids), ["", "", "世"]);
    assert_eq!(d.flush().unwrap(), "");
}

#[test]
fn detokenizer_special_tokens_follow_the_skip_flag() {
    let tok = tiny();
    let ids = tok.encode("a<|im_end|>b").unwrap();
    assert_eq!(stream(&mut Detokenizer::new(tok.clone(), false), &ids), ["a", "<|im_end|>", "b"]);
    assert_eq!(stream(&mut Detokenizer::new(tok, true), &ids), ["a", "", "b"]);
}

#[test]
fn detokenizer_flush_releases_a_dangling_partial_character() {
    let tok = tiny();
    let mut d = Detokenizer::new(tok.clone(), false);
    assert_eq!(stream(&mut d, &[b'x' as u32, 0xE4, 0xB8]), ["x", "", ""]);
    let tail = d.flush().unwrap();
    assert_eq!(tail, tok.decode(&[0xE4, 0xB8], false).unwrap());
    assert_eq!(d.flush().unwrap(), "");
}

#[test]
fn detokenizer_continues_after_a_flush() {
    let tok = tiny();
    let mut d = Detokenizer::new(tok.clone(), false);
    assert_eq!(stream(&mut d, &tok.encode("ab").unwrap()).concat(), "ab");
    assert_eq!(d.flush().unwrap(), "");
    assert_eq!(stream(&mut d, &tok.encode("cd").unwrap()).concat(), "cd");
}

#[test]
fn empty_detokenizer_flushes_nothing() {
    assert_eq!(Detokenizer::new(tiny(), true).flush().unwrap(), "");
}

#[test]
fn stop_strings_cut_at_the_earliest_match_across_pieces() {
    let mut m = StopMatcher::new(vec!["END".into(), "\n\n".into()], false);
    assert_eq!(m.push("abc E"), "abc ");
    assert_eq!(m.push("N"), "");
    assert_eq!(m.push("Dx"), "");
    assert_eq!(m.hit(), Some("END"));
}

#[test]
fn stop_matcher_emits_nothing_after_a_hit() {
    let mut m = StopMatcher::new(vec!["END".into()], false);
    assert_eq!(m.push("xENDy"), "x");
    assert_eq!(m.push("more"), "");
    assert_eq!(m.flush(), "");
    assert_eq!(m.hit(), Some("END"));
}

#[test]
fn included_stop_string_ends_the_output() {
    let mut m = StopMatcher::new(vec!["b\n\n".into(), "\n\n".into()], true);
    assert_eq!(run(&mut m, &["ab\n", "\nc"]), "ab\n\n");
    assert_eq!(m.hit(), Some("b\n\n"));
}

#[test]
fn earliest_position_wins_and_ties_prefer_the_longer_stop() {
    let mut m = StopMatcher::new(vec!["cd".into(), "bc".into()], false);
    assert_eq!(run(&mut m, &["abcd"]), "a");
    assert_eq!(m.hit(), Some("bc"));
    let mut m = StopMatcher::new(vec!["ab".into(), "abc".into()], true);
    assert_eq!(run(&mut m, &["xabcd"]), "xabc");
    assert_eq!(m.hit(), Some("abc"));
}

#[test]
fn partial_stop_prefixes_are_released_when_the_match_fails() {
    let mut m = StopMatcher::new(vec!["世界".into()], false);
    assert_eq!(m.push("你好世"), "你好");
    assert_eq!(m.push("间"), "世间");
    assert_eq!(m.hit(), None);
    let mut m = StopMatcher::new(vec!["STOP".into()], false);
    assert_eq!(run(&mut m, &["ST", "O"]), "STO");
    assert_eq!(m.hit(), None);
}

#[test]
fn no_stop_strings_pass_text_through() {
    let mut m = StopMatcher::new(vec![], false);
    assert_eq!(m.push("x"), "x");
    let mut m = StopMatcher::new(vec![String::new()], true);
    assert_eq!(m.push("abc"), "abc");
    assert_eq!(m.hit(), None);
    let mut m = StopMatcher::default();
    assert_eq!(m.push(""), "");
    assert_eq!(m.flush(), "");
}

#[test]
fn tool_calls_split_from_streamed_content() {
    let text = "Let me look.\n<tool_call>\n{\"name\": \"get\", \"arguments\": {\"q\": 1}}\n</tool_call>";
    for chunk in [1, 3, 7, text.len()] {
        let (content, calls) = split_stream(text, chunk);
        assert_eq!(content, "Let me look.\n", "chunk {chunk}");
        assert_eq!(calls, [ToolCall { name: "get".into(), arguments: json!({"q": 1}) }], "chunk {chunk}");
    }
}

#[test]
fn splitter_emits_content_before_the_marker_immediately() {
    let p = HermesToolParser;
    let mut s = ToolCallSplitter::new(&p);
    assert_eq!(s.push("a <tool"), "a ");
    assert_eq!(s.push("_c"), "");
    assert_eq!(s.push("all>{\"name\": \"f\"}"), "");
    assert_eq!(s.finish(&p), (String::new(), vec![ToolCall { name: "f".into(), arguments: json!({}) }]));
}

#[test]
fn splitter_releases_a_marker_prefix_that_never_completes() {
    let p = HermesToolParser;
    let mut s = ToolCallSplitter::new(&p);
    assert_eq!(s.push("a <tool"), "a ");
    assert_eq!(s.finish(&p), ("<tool".into(), vec![]));
    let mut s = ToolCallSplitter::new(&p);
    assert_eq!(s.push("a <tool"), "a ");
    assert_eq!(s.push("box>"), "<toolbox>");
}

#[test]
fn malformed_streamed_tool_call_returns_the_raw_text() {
    let p = HermesToolParser;
    let mut s = ToolCallSplitter::new(&p);
    assert_eq!(s.push("<tool_call>{oops"), "");
    assert_eq!(s.finish(&p), ("<tool_call>{oops".into(), vec![]));
}

#[test]
fn several_streamed_tool_calls_are_all_returned() {
    let text = "<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>\n<tool_call>{\"name\": \"b\", \"arguments\": {\"x\": [1]}}</tool_call>";
    let (content, calls) = split_stream(text, 5);
    assert_eq!(content, "");
    assert_eq!(
        calls,
        [
            ToolCall { name: "a".into(), arguments: json!({}) },
            ToolCall { name: "b".into(), arguments: json!({"x": [1]}) }
        ]
    );
}

#[test]
fn splitter_without_a_marker_defers_everything_to_the_parser() {
    let p = NoToolParser;
    let mut s = ToolCallSplitter::new(&p);
    assert_eq!(s.push("hello <tool_call>"), "");
    assert_eq!(s.push(" world"), "");
    assert_eq!(s.finish(&p), ("hello <tool_call> world".into(), vec![]));
}

#[test]
fn splitter_with_only_plain_content_returns_it_at_finish_or_earlier() {
    let (content, calls) = split_stream("just an answer, no calls", 4);
    assert_eq!(content, "just an answer, no calls");
    assert!(calls.is_empty());
}
