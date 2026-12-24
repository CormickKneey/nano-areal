use archon_core::{ProcessedMedia, Result};
use serde_json::Value;

use crate::{ChatTemplate, ParsedOutput, PromptExpander, RenderOptions, Tokenizer, ToolParser};

#[derive(Clone, Debug, PartialEq)]
pub struct Prompt {
    pub text: String,
    pub ids: Vec<u32>,
    pub media: Vec<ProcessedMedia>,
}

pub struct ChatFormat {
    template: ChatTemplate,
    tokenizer: Tokenizer,
    expander: Box<dyn PromptExpander>,
    tool_parser: Box<dyn ToolParser>,
}

impl ChatFormat {
    pub fn new(
        template: ChatTemplate,
        tokenizer: Tokenizer,
        expander: impl PromptExpander + 'static,
        tool_parser: impl ToolParser + 'static,
    ) -> Self {
        Self { template, tokenizer, expander: Box::new(expander), tool_parser: Box::new(tool_parser) }
    }

    pub fn render(&self, messages: &Value, opts: &RenderOptions) -> Result<String> {
        self.template.render(messages, opts)
    }

    pub fn encode(&self, rendered: &str, media: Vec<ProcessedMedia>) -> Result<Prompt> {
        let text = self.expander.expand(rendered, &media)?;
        let ids = self.tokenizer.encode(&text)?;
        Ok(Prompt { text, ids, media })
    }

    pub fn parse_output(&self, text: &str) -> ParsedOutput {
        self.tool_parser.parse(text)
    }

    pub fn template(&self) -> &ChatTemplate {
        &self.template
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn expander(&self) -> &dyn PromptExpander {
        self.expander.as_ref()
    }

    pub fn tool_parser(&self) -> &dyn ToolParser {
        self.tool_parser.as_ref()
    }
}
