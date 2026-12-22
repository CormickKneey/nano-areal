//! Qwen3-VL request processor (HF `Qwen3VLProcessor`): Qwen2-VL image
//! preprocessing, Qwen3-VL video sampling, placeholder expansion with
//! per-frame timestamps, Hermes tool calls.

use std::fmt::Write;
use std::path::Path;

use archon_core::{Error, Modality, ProcessedMedia, Result};
use archon_media::qwen_vl::{QwenVlProcessor, VideoKind};
use archon_tokenizer::{ChatFormat, ChatTemplate, HermesToolParser, PromptExpander, Tokenizer};

use super::Config;
use crate::{Processor, ProcessorOptions};

pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";

/// Processor of an HF checkpoint directory: `preprocessor_config.json`,
/// `video_preprocessor_config.json`, the chat template, `tokenizer.json`, and
/// `config.json` (placeholder ids are cross-checked against the tokenizer).
pub fn load(dir: &Path, opts: &ProcessorOptions) -> Result<Processor> {
    let media = QwenVlProcessor::from_dir(dir, Some(VideoKind::Qwen3Vl), opts.image_backend)?;
    let chat = chat_format(dir, &media)?;
    let config = std::fs::read_to_string(dir.join("config.json"))?;
    check_token_ids(&Config::parse(&config)?, chat.tokenizer())?;
    Ok(Processor::new(media, chat))
}

/// Template + tokenizer from `dir`, expansion matching `media`'s merge sizes.
pub fn chat_format(dir: &Path, media: &QwenVlProcessor) -> Result<ChatFormat> {
    Ok(ChatFormat::new(ChatTemplate::from_dir(dir)?, Tokenizer::from_dir(dir)?, Expander::new(media), HermesToolParser))
}

fn check_token_ids(cfg: &Config, tok: &Tokenizer) -> Result<()> {
    let expected = [
        (IMAGE_PAD, cfg.image_token_id),
        (VIDEO_PAD, cfg.video_token_id),
        (VISION_START, cfg.vision_start_token_id),
        (VISION_END, cfg.vision_end_token_id),
    ];
    for (token, id) in expected {
        let got = tok.token_to_id(token);
        if got != Some(id) {
            return Err(Error::config(format!("tokenizer maps {token} to {got:?}, config.json expects {id}")));
        }
    }
    Ok(())
}

/// HF `Qwen3VLProcessor` placeholder expansion.
///
/// * image: `<|image_pad|>` -> `t*h*w / merge²` pads;
/// * video: `<|vision_start|><|video_pad|><|vision_end|>` (or a bare
///   `<|video_pad|>`) -> per temporal step `<{time:.1f} seconds>` +
///   `<|vision_start|>` + `h*w / merge²` pads + `<|vision_end|>`.
///
/// HF matches image and video placeholders against separate lists and leaves
/// a placeholder untouched when its modality has no media; here the media
/// list is in prompt order and any mismatch (count, order, modality) is an
/// error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expander {
    pub image_merge: usize,
    pub video_merge: usize,
}

impl Expander {
    pub fn new(media: &QwenVlProcessor) -> Self {
        let image_merge = media.image.patching.merge_size;
        let video_merge = media.video.as_ref().map_or(image_merge, |v| v.pixels.patching.merge_size);
        Self { image_merge, video_merge }
    }

    fn push(&self, out: &mut String, item: &ProcessedMedia) -> Result<()> {
        let meta = &item.input.meta;
        let [t, h, w] = meta.grid;
        let merge = if meta.modality == Modality::Video { self.video_merge } else { self.image_merge };
        if !(h.is_multiple_of(merge) && w.is_multiple_of(merge)) {
            return Err(Error::invalid(format!("grid {:?} is not divisible by merge size {merge}", meta.grid)));
        }
        let per_frame = h * w / (merge * merge);
        match meta.modality {
            Modality::Image => out.push_str(&IMAGE_PAD.repeat(t * per_frame)),
            Modality::Video => {
                if item.times.len() != t {
                    return Err(Error::invalid(format!(
                        "video with {t} temporal steps has {} timestamps",
                        item.times.len()
                    )));
                }
                for time in &item.times {
                    let _ = write!(out, "<{time:.1} seconds>{VISION_START}");
                    out.push_str(&VIDEO_PAD.repeat(per_frame));
                    out.push_str(VISION_END);
                }
            }
            other => return Err(Error::unsupported(format!("qwen3_vl {other:?} input"))),
        }
        Ok(())
    }
}

impl PromptExpander for Expander {
    fn expand(&self, text: &str, media: &[ProcessedMedia]) -> Result<String> {
        let wrapper = format!("{VISION_START}{VIDEO_PAD}{VISION_END}");
        let text = if media.iter().any(|m| m.input.meta.modality == Modality::Video) {
            text.replace(&wrapper, VIDEO_PAD)
        } else {
            text.to_string()
        };
        let mut out = String::with_capacity(text.len());
        let mut items = media.iter().enumerate();
        let mut rest = text.as_str();
        let mut found = 0;
        while let Some((pos, modality, len)) = [(IMAGE_PAD, Modality::Image), (VIDEO_PAD, Modality::Video)]
            .into_iter()
            .filter_map(|(tok, m)| rest.find(tok).map(|p| (p, m, tok.len())))
            .min_by_key(|x| x.0)
        {
            out.push_str(&rest[..pos]);
            let Some((i, item)) = items.next() else {
                return Err(Error::invalid(format!(
                    "prompt has more media placeholders than the {} media items",
                    media.len()
                )));
            };
            if item.input.meta.modality != modality {
                return Err(Error::invalid(format!(
                    "media placeholder {i} is {modality:?} but media item {i} is {:?}",
                    item.input.meta.modality
                )));
            }
            self.push(&mut out, item)?;
            rest = &rest[pos + len..];
            found += 1;
        }
        if items.next().is_some() {
            return Err(Error::invalid(format!(
                "prompt has {found} media placeholders for {} media items",
                media.len()
            )));
        }
        out.push_str(rest);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use archon_core::{HostTensor, MediaInput, MediaMeta};

    use super::*;

    fn item(modality: Modality, grid: [usize; 3], times: Vec<f64>) -> ProcessedMedia {
        let data = HostTensor::new(vec![0], vec![]).unwrap();
        ProcessedMedia { input: MediaInput { meta: MediaMeta { modality, grid }, data }, times }
    }

    const E: Expander = Expander { image_merge: 2, video_merge: 2 };

    #[test]
    fn expands_in_prompt_order() {
        let text = format!("a{VISION_START}{IMAGE_PAD}{VISION_END}b{VISION_START}{VIDEO_PAD}{VISION_END}c");
        let media = [item(Modality::Image, [1, 2, 4], vec![]), item(Modality::Video, [2, 2, 2], vec![0.25, 1.45])];
        let want = format!(
            "a{VISION_START}{}{VISION_END}b<0.2 seconds>{VISION_START}{VIDEO_PAD}{VISION_END}<1.4 seconds>{VISION_START}{VIDEO_PAD}{VISION_END}c",
            IMAGE_PAD.repeat(2)
        );
        assert_eq!(E.expand(&text, &media).unwrap(), want);
        assert_eq!(E.expand("plain", &[]).unwrap(), "plain");
    }

    #[test]
    fn fails_closed() {
        let img = item(Modality::Image, [1, 2, 2], vec![]);
        let vid = item(Modality::Video, [1, 2, 2], vec![0.0]);
        for (text, media) in [
            (IMAGE_PAD.repeat(2), vec![img.clone()]),
            (IMAGE_PAD.to_string(), vec![img.clone(), img.clone()]),
            (format!("{VIDEO_PAD}{IMAGE_PAD}"), vec![img.clone(), vid.clone()]),
            (VIDEO_PAD.to_string(), vec![]),
            (VIDEO_PAD.to_string(), vec![item(Modality::Video, [2, 2, 2], vec![0.0])]),
            (IMAGE_PAD.to_string(), vec![item(Modality::Image, [1, 3, 2], vec![])]),
        ] {
            assert!(E.expand(&text, &media).is_err(), "{text:?}");
        }
    }

    /// Python `f"{x:.1f}"`: exact binary value, ties to even.
    #[test]
    fn timestamp_format_matches_python() {
        for (x, py) in [
            (0.25, "0.2"),
            (0.75, "0.8"),
            (2.25, "2.2"),
            (0.05, "0.1"),
            (0.35, "0.3"),
            (1.45, "1.4"),
            (2.5999999999999996, "2.6"),
            (1234.55, "1234.5"),
            (0.0, "0.0"),
        ] {
            assert_eq!(format!("{x:.1}"), py, "{x}");
        }
    }
}
