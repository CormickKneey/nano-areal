//! The family adapter: everything a model family contributes, behind one trait.
//!
//! A family is a directory under `src/` with a type implementing [`Family`],
//! listed once in the `families!` registry in `lib.rs`. The engine, server
//! and trainers only see [`archon_core::Model`] and [`Processor`].

use std::path::Path;

use archon_core::{Backend, Media, MediaProcessor, Model, Result, WeightSource};
use archon_media::ImageBackend;
use archon_tokenizer::{ChatFormat, Prompt, RenderOptions};
use serde_json::Value;

use crate::LoadOptions;

pub trait Family {
    /// Registry name (e.g. `qwen3_vl`).
    const NAME: &'static str;
    /// HF `config.json` `model_type`s this family loads.
    const MODEL_TYPES: &'static [&'static str];

    /// Build the model from `config.json` text and a weight source (any
    /// checkpoint dialect the family maps with a [`archon_core::WeightNaming`]).
    fn load_model<B: Backend>(
        config: &str,
        weights: &dyn WeightSource,
        opts: &LoadOptions,
    ) -> Result<Box<dyn Model<B>>>;

    /// Build the request processor from an HF checkpoint directory
    /// (processor configs, chat template, `tokenizer.json`).
    fn processor(dir: &Path, opts: &ProcessorOptions) -> Result<Processor>;
}

/// Registry entry, for listing and lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FamilyInfo {
    pub name: &'static str,
    pub model_types: &'static [&'static str],
}

#[derive(Clone, Debug, Default)]
pub struct ProcessorOptions {
    /// Image resize/normalize implementation to match (HF fast = torchvision,
    /// the default; HF slow = Pillow).
    pub image_backend: ImageBackend,
}

/// Raw request -> [`Prompt`]: media preprocessing plus the family's
/// [`ChatFormat`].
pub struct Processor {
    media: Box<dyn MediaProcessor>,
    chat: ChatFormat,
}

impl Processor {
    pub fn new(media: impl MediaProcessor + 'static, chat: ChatFormat) -> Self {
        Self { media: Box::new(media), chat }
    }

    /// Render `messages`, process `media` (prompt order) and encode.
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
