//! Streaming text: incremental detokenization, stop strings, and the
//! content / tool-call split, for servers and in-process agents that emit
//! text while tokens arrive.
//!
//! Invariants (unit-tested below and end to end by `archon-server`):
//! * the concatenation of [`Detokenizer::push`] outputs and the final
//!   [`Detokenizer::flush`] equals `decode(all ids)`;
//! * [`StopMatcher`] releases exactly the text before the earliest stop
//!   string (or all of it when none matches), holding back only a suffix
//!   that could still become one;
//! * [`ToolCallSplitter`] releases exactly the text before the parser's start
//!   marker as content.

use archon_core::{Error, Result};

use crate::{Tokenizer, ToolCall, ToolParser};

/// Incremental decoding of generated ids (the prefix/read-offset scheme of
/// TGI and vLLM): each step decodes a short window and returns the new text,
/// holding it back while it ends in an incomplete character (U+FFFD).
#[derive(Clone, Debug)]
pub struct Detokenizer {
    tokenizer: Tokenizer,
    skip_special_tokens: bool,
    /// `ids[..read]` decode to text already returned; the rest is pending.
    ids: Vec<u32>,
    read: usize,
}

impl Detokenizer {
    pub fn new(tokenizer: Tokenizer, skip_special_tokens: bool) -> Self {
        Self { tokenizer, skip_special_tokens, ids: Vec::new(), read: 0 }
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, self.skip_special_tokens)
    }

    /// Add one id; returns the text it completes (possibly empty).
    pub fn push(&mut self, id: u32) -> Result<String> {
        self.ids.push(id);
        let prefix = self.decode(&self.ids[..self.read])?;
        let text = self.decode(&self.ids)?;
        if text.len() <= prefix.len() || text.ends_with(char::REPLACEMENT_CHARACTER) {
            return Ok(String::new());
        }
        let new = text
            .strip_prefix(prefix.as_str())
            .ok_or_else(|| Error::invalid(format!("detokenizer: {text:?} does not extend {prefix:?}")))?
            .to_string();
        self.ids.drain(..self.read);
        self.read = self.ids.len();
        Ok(new)
    }

    /// The held-back tail (an incomplete character decodes lossily).
    pub fn flush(&mut self) -> Result<String> {
        let prefix = self.decode(&self.ids[..self.read])?;
        let text = self.decode(&self.ids)?;
        self.ids.drain(..self.read);
        self.read = self.ids.len();
        Ok(text.strip_prefix(prefix.as_str()).unwrap_or_default().to_string())
    }
}

/// Length of the longest proper prefix of `pat` that `text` ends with.
fn held_suffix(text: &str, pat: &str) -> usize {
    (1..pat.len().min(text.len() + 1))
        .rev()
        .find(|&k| pat.is_char_boundary(k) && text.ends_with(&pat[..k]))
        .unwrap_or(0)
}

/// Stop strings over streamed text.
#[derive(Clone, Debug, Default)]
pub struct StopMatcher {
    stops: Vec<String>,
    include: bool,
    held: String,
    hit: Option<usize>,
}

impl StopMatcher {
    /// `include`: keep the matched stop string in the released text
    /// (vLLM `include_stop_str_in_output`). Empty stop strings are ignored.
    pub fn new(stops: Vec<String>, include: bool) -> Self {
        let stops = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self { stops, include, held: String::new(), hit: None }
    }

    /// The stop string that ended the text, if any.
    pub fn hit(&self) -> Option<&str> {
        self.hit.map(|i| self.stops[i].as_str())
    }

    /// Append `text`; returns what can be released. After a match, the
    /// returned text ends at (or with) the stop string and later input is
    /// discarded.
    pub fn push(&mut self, text: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        self.held.push_str(text);
        let earliest = self
            .stops
            .iter()
            .enumerate()
            .filter_map(|(i, s)| self.held.find(s.as_str()).map(|p| (p, i)))
            .min_by_key(|&(p, i)| (p, std::cmp::Reverse(self.stops[i].len())));
        if let Some((pos, i)) = earliest {
            self.hit = Some(i);
            let end = if self.include { pos + self.stops[i].len() } else { pos };
            let mut out = std::mem::take(&mut self.held);
            out.truncate(end);
            return out;
        }
        let keep = self.stops.iter().map(|s| held_suffix(&self.held, s)).max().unwrap_or(0);
        let tail = self.held.split_off(self.held.len() - keep);
        std::mem::replace(&mut self.held, tail)
    }

    /// Release held text at the end of generation (no match happened).
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// Splits streamed output into content and the tool-call tail that the
/// family's [`ToolParser`] parses once generation ends.
#[derive(Clone, Debug)]
pub struct ToolCallSplitter {
    marker: Option<&'static str>,
    in_call: bool,
    held: String,
}

impl ToolCallSplitter {
    pub fn new(parser: &dyn ToolParser) -> Self {
        Self { marker: parser.start_marker(), in_call: false, held: String::new() }
    }

    /// Append `text`; returns the content that can be released.
    pub fn push(&mut self, text: &str) -> String {
        self.held.push_str(text);
        let Some(marker) = self.marker.filter(|_| !self.in_call) else { return String::new() };
        if let Some(p) = self.held.find(marker) {
            self.in_call = true;
            let rest = self.held.split_off(p);
            return std::mem::replace(&mut self.held, rest);
        }
        let keep = held_suffix(&self.held, marker);
        let tail = self.held.split_off(self.held.len() - keep);
        std::mem::replace(&mut self.held, tail)
    }

    /// End of generation: the remaining content and the parsed calls. A
    /// tail the parser rejects is returned as content, never dropped.
    pub fn finish(&mut self, parser: &dyn ToolParser) -> (String, Vec<ToolCall>) {
        let held = std::mem::take(&mut self.held);
        if self.marker.is_some() && !self.in_call {
            return (held, Vec::new());
        }
        let parsed = parser.parse(&held);
        (parsed.content, parsed.tool_calls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HermesToolParser;
    use serde_json::json;

    fn tiny() -> Tokenizer {
        Tokenizer::from_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/tiny-qwen3-vl")).unwrap()
    }

    #[test]
    fn detokenizer_deltas_concatenate_to_the_full_decode() {
        let tok = tiny();
        // Byte-level ids: multi-byte characters split across tokens, specials
        // in between, and a dangling partial character at the end.
        let mut ids = tok.encode("héllo 世界 <|im_end|>ok 🙂").unwrap();
        ids.extend([0xF0, 0x9F]);
        for skip in [true, false] {
            let mut d = Detokenizer::new(tok.clone(), skip);
            let mut out = String::new();
            for &id in &ids {
                let s = d.push(id).unwrap();
                assert!(!s.contains(char::REPLACEMENT_CHARACTER), "{s:?}");
                out.push_str(&s);
            }
            out.push_str(&d.flush().unwrap());
            assert_eq!(out, tok.decode(&ids, skip).unwrap(), "skip={skip}");
        }
    }

    fn run(m: &mut StopMatcher, pieces: &[&str]) -> String {
        let mut out: String = pieces.iter().map(|p| m.push(p)).collect();
        if m.hit().is_none() {
            out.push_str(&m.flush());
        }
        out
    }

    #[test]
    fn stop_strings_cut_at_the_earliest_match_across_pieces() {
        let mut m = StopMatcher::new(vec!["END".into(), "\n\n".into()], false);
        assert_eq!(m.push("abc E"), "abc ");
        assert_eq!(m.push("N"), "");
        assert_eq!(m.push("Dx"), "");
        assert_eq!(m.hit(), Some("END"));
        assert_eq!(m.push("more"), "");
        let mut m = StopMatcher::new(vec!["b\n\n".into(), "\n\n".into()], true);
        assert_eq!(run(&mut m, &["ab\n", "\nc"]), "ab\n\n");
        assert_eq!(m.hit(), Some("b\n\n"));
        let mut m = StopMatcher::new(vec!["世界".into()], false);
        assert_eq!(run(&mut m, &["你好世", "间"]), "你好世间");
        assert_eq!(m.hit(), None);
        let mut m = StopMatcher::new(vec![], false);
        assert_eq!(m.push("x"), "x");
    }

    #[test]
    fn tool_calls_split_from_streamed_content() {
        let p = HermesToolParser;
        let mut s = ToolCallSplitter::new(&p);
        let text = "Let me look.\n<tool_call>\n{\"name\": \"get\", \"arguments\": {\"q\": 1}}\n</tool_call>";
        let mut content = String::new();
        for chunk in text.as_bytes().chunks(3) {
            content.push_str(&s.push(std::str::from_utf8(chunk).unwrap()));
        }
        let (tail, calls) = s.finish(&p);
        assert_eq!(content + &tail, "Let me look.\n");
        assert_eq!(calls, vec![ToolCall { name: "get".into(), arguments: json!({"q": 1}) }]);
        // A held marker prefix that never completes is content; a malformed
        // call is returned verbatim.
        let mut s = ToolCallSplitter::new(&p);
        assert_eq!(s.push("a <tool"), "a ");
        assert_eq!(s.finish(&p), ("<tool".into(), vec![]));
        let mut s = ToolCallSplitter::new(&p);
        assert_eq!(s.push("<tool_call>{oops"), "");
        assert_eq!(s.finish(&p), ("<tool_call>{oops".into(), vec![]));
    }
}
