//! `archon-tokenizer`: the text side of a request.
//!
//! * [`Tokenizer`]: HF `tokenizer.json` (ids identical to `transformers`).
//! * [`ChatTemplate`]: HF chat templates rendered with Jinja2/CPython semantics.
//! * [`PromptExpander`]: family hook that turns media placeholders in the
//!   rendered text into the exact token runs its encoder fills.
//! * [`ToolParser`]: family hook that extracts tool calls from generations.
//! * [`stream`]: incremental detokenization, stop strings and the
//!   content / tool-call split for streamed output.
//!
//! [`ChatFormat`] composes them (render -> expand -> tokenize -> parse); a new
//! family supplies its expander and tool parser, nothing else here changes.

pub mod chat;
pub mod format;
pub mod pyjson;
pub mod stream;
pub mod tokenizer;
pub mod tools;

use archon_core::{ProcessedMedia, Result};

pub use chat::{ChatTemplate, RenderOptions, environment};
pub use format::{ChatFormat, Prompt};
pub use minijinja;
pub use stream::{Detokenizer, StopMatcher, ToolCallSplitter};
pub use tokenizer::Tokenizer;
pub use tools::{HermesToolParser, NoToolParser, ParsedOutput, ToolCall, ToolParser};

/// Expands media placeholders of a rendered prompt.
///
/// `media` is in prompt order; implementations must fail (not guess) when
/// the placeholders in `text` do not correspond one-to-one, in order and by
/// modality, to `media`.
pub trait PromptExpander: Send + Sync {
    fn expand(&self, text: &str, media: &[ProcessedMedia]) -> Result<String>;
}
