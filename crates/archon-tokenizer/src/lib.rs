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

pub trait PromptExpander: Send + Sync {
    fn expand(&self, text: &str, media: &[ProcessedMedia]) -> Result<String>;
}
