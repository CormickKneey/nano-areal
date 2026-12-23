//! Tool-call extraction from generated text.
//!
//! Each family declares the [`ToolParser`] matching the format its chat
//! template teaches the model; the server and agent loops only see this trait.

use serde_json::Value;

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// Parsed JSON arguments (an object for well-formed calls).
    pub arguments: Value,
}

/// Generated text split into user-visible content and tool calls.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParsedOutput {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

pub trait ToolParser: Send + Sync {
    fn name(&self) -> &'static str;

    /// Parse a complete generation. Malformed calls must not be dropped
    /// silently: implementations return the whole text as content instead.
    fn parse(&self, text: &str) -> ParsedOutput;

    /// Text that opens the first tool call. Streaming servers emit content
    /// up to it and buffer the rest for [`parse`](Self::parse); `None`
    /// buffers the whole generation when tools are enabled.
    fn start_marker(&self) -> Option<&'static str> {
        None
    }
}

/// For templates without tool support: the generation is all content.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoToolParser;

impl ToolParser for NoToolParser {
    fn name(&self) -> &'static str {
        "none"
    }

    fn parse(&self, text: &str) -> ParsedOutput {
        ParsedOutput { content: text.to_string(), tool_calls: vec![] }
    }
}

/// Hermes/Qwen format: `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`
/// blocks; content is the text before the first block (trimmed).
#[derive(Clone, Copy, Debug, Default)]
pub struct HermesToolParser;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

impl ToolParser for HermesToolParser {
    fn name(&self) -> &'static str {
        "hermes"
    }

    fn start_marker(&self) -> Option<&'static str> {
        Some(OPEN)
    }

    fn parse(&self, text: &str) -> ParsedOutput {
        let verbatim = || ParsedOutput { content: text.to_string(), tool_calls: vec![] };
        let Some(first) = text.find(OPEN) else { return verbatim() };
        let mut calls = vec![];
        let mut rest = &text[first..];
        while let Some(start) = rest.find(OPEN) {
            if !rest[..start].trim().is_empty() {
                return verbatim();
            }
            let body = &rest[start + OPEN.len()..];
            // An unterminated final block (generation stopped at EOS) is accepted.
            let (json, next) = match body.find(CLOSE) {
                Some(end) => (&body[..end], &body[end + CLOSE.len()..]),
                None => (body, ""),
            };
            let Ok(Value::Object(mut call)) = serde_json::from_str::<Value>(json.trim()) else { return verbatim() };
            let Some(Value::String(name)) = call.remove("name") else { return verbatim() };
            let arguments = match call.remove("arguments") {
                Some(Value::String(s)) => serde_json::from_str(&s).unwrap_or(Value::String(s)),
                Some(v) => v,
                None => Value::Object(Default::default()),
            };
            calls.push(ToolCall { name, arguments });
            rest = next;
        }
        if !rest.trim().is_empty() {
            return verbatim();
        }
        ParsedOutput { content: text[..first].trim().to_string(), tool_calls: calls }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn hermes() {
        let p = HermesToolParser;
        let out = p.parse("Let me check.\n<tool_call>\n{\"name\": \"get\", \"arguments\": {\"q\": 1}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": \"{\\\"x\\\": 2}\"}\n</tool_call>");
        assert_eq!(out.content, "Let me check.");
        assert_eq!(
            out.tool_calls,
            vec![
                ToolCall { name: "get".into(), arguments: json!({"q": 1}) },
                ToolCall { name: "b".into(), arguments: json!({"x": 2}) },
            ]
        );
        let open = p.parse("<tool_call>\n{\"name\": \"f\", \"arguments\": {}}");
        assert_eq!(open.tool_calls.len(), 1);
        for bad in [
            "plain answer",
            "<tool_call>\n{not json}\n</tool_call>",
            "<tool_call>{\"name\": \"f\"}</tool_call> trailing",
        ] {
            assert_eq!(p.parse(bad), ParsedOutput { content: bad.into(), tool_calls: vec![] }, "{bad}");
        }
    }
}
