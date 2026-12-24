use std::path::Path;

use archon_core::{Backend, Media, MediaProcessor, Model, Result, WeightSource};
use archon_media::ImageBackend;
use archon_tokenizer::{ChatFormat, Prompt, RenderOptions};
use serde_json::Value;

use crate::LoadOptions;

pub trait Family {
    const NAME: &'static str;
    const MODEL_TYPES: &'static [&'static str];

    fn load_model<B: Backend>(
        config: &str,
        weights: &dyn WeightSource,
        opts: &LoadOptions,
    ) -> Result<Box<dyn Model<B>>>;

    fn processor(dir: &Path, opts: &ProcessorOptions) -> Result<Processor>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FamilyInfo {
    pub name: &'static str,
    pub model_types: &'static [&'static str],
}

#[derive(Clone, Debug, Default)]
pub struct ProcessorOptions {
    pub image_backend: ImageBackend,
}

pub struct Processor {
    media: Box<dyn MediaProcessor>,
    chat: ChatFormat,
}

impl Processor {
    pub fn new(media: impl MediaProcessor + 'static, chat: ChatFormat) -> Self {
        Self { media: Box::new(media), chat }
    }

    pub fn prepare(&self, messages: &Value, opts: &RenderOptions, media: &[Media]) -> Result<Prompt> {
        let rendered = self.chat.render(messages, opts)?;
        self.chat.encode(&rendered, self.media.process_all(media)?)
    }

    pub fn media(&self) -> &dyn MediaProcessor {
        self.media.as_ref()
    }

    pub fn chat(&self) -> &ChatFormat {
        &self.chat
    }
}
