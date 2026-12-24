use archon_tokenizer::{HermesToolParser, NoToolParser, ParsedOutput, ToolCall, ToolParser};
use serde_json::{Value, json};

fn call(name: &str, arguments: Value) -> ToolCall {
    ToolCall { name: name.into(), arguments }
}

fn verbatim(text: &str) -> ParsedOutput {
    ParsedOutput { content: text.into(), tool_calls: vec![] }
}

#[test]
fn parsers_are_named_and_hermes_marks_calls_with_tool_call_tags() {
    assert_eq!(HermesToolParser.name(), "hermes");
    assert_eq!(HermesToolParser.start_marker(), Some("<tool_call>"));
    assert_eq!(NoToolParser.name(), "none");
    assert_eq!(NoToolParser.start_marker(), None);
}

#[test]
fn no_tool_parser_returns_the_text_as_content() {
    for text in ["", "plain", "<tool_call>{\"name\": \"f\"}</tool_call>"] {
        assert_eq!(NoToolParser.parse(text), verbatim(text));
    }
}

#[test]
fn hermes_extracts_calls_after_trimmed_content() {
    let text = "Let me check.\n<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": 1}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": \"{\\\"x\\\": 2}\"}\n</tool_call>\n";
    assert_eq!(
        HermesToolParser.parse(text),
        ParsedOutput {
            content: "Let me check.".into(),
            tool_calls: vec![call("a", json!({"x": 1})), call("b", json!({"x": 2}))]
        }
    );
}

#[test]
fn hermes_argument_forms() {
    for (args, want) in [
        (r#", "arguments": {"q": [1, null]}"#, json!({"q": [1, null]})),
        (r#", "arguments": "{\"q\": true}""#, json!({"q": true})),
        (r#", "arguments": "not json""#, json!("not json")),
        (r#", "arguments": [1, 2]"#, json!([1, 2])),
        (r#", "arguments": null"#, json!(null)),
        ("", json!({})),
    ] {
        let text = format!("<tool_call>{{\"name\": \"f\"{args}}}</tool_call>");
        assert_eq!(HermesToolParser.parse(&text).tool_calls, [call("f", want)], "{text}");
    }
}

#[test]
fn hermes_ignores_extra_fields_in_a_call() {
    let text = r#"<tool_call>{"name": "f", "id": 3, "arguments": {}}</tool_call>"#;
    assert_eq!(HermesToolParser.parse(text).tool_calls, [call("f", json!({}))]);
}

#[test]
fn hermes_accepts_an_unclosed_final_call() {
    let text = "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call><tool_call>{\"name\": \"b\"}  \n";
    assert_eq!(
        HermesToolParser.parse(text),
        ParsedOutput { content: String::new(), tool_calls: vec![call("a", json!({})), call("b", json!({}))] }
    );
}

#[test]
fn hermes_returns_malformed_output_verbatim() {
    for text in [
        "",
        "plain answer",
        "<tool_call>\n{not json}\n</tool_call>",
        "<tool_call>{\"name\": \"f\"}</tool_call> trailing",
        "<tool_call>{\"name\": \"f\"}</tool_call> between <tool_call>{\"name\": \"g\"}</tool_call>",
        "<tool_call>[1, 2]</tool_call>",
        "<tool_call>{\"arguments\": {}}</tool_call>",
        "<tool_call>{\"name\": 3}</tool_call>",
        "<tool_call></tool_call>",
    ] {
        assert_eq!(HermesToolParser.parse(text), verbatim(text), "{text:?}");
    }
}

#[test]
fn parsers_are_usable_as_trait_objects() {
    let parsers: [Box<dyn ToolParser>; 2] = [Box::new(HermesToolParser), Box::new(NoToolParser)];
    let text = "<tool_call>{\"name\": \"f\"}</tool_call>";
    let calls: Vec<usize> = parsers.iter().map(|p| p.parse(text).tool_calls.len()).collect();
    assert_eq!(calls, [1, 0]);
}
