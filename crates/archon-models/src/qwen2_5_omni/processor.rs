use std::path::Path;

use archon_core::{Error, Media, MediaMeta, MediaProcessor, Modality, ProcessedMedia, Result, Video};
use archon_media::WhisperFeatureExtractor;
use archon_media::qwen_vl::{QwenVlProcessor, VideoKind};
use archon_tokenizer::{ChatFormat, ChatTemplate, NoToolParser, PromptExpander, Tokenizer};
use serde_json::Value;

use super::Config;
use super::config::audio_tokens;
use super::positions::interleave_chunks;
use crate::{Processor, ProcessorOptions};

pub const IMAGE: &str = "<|IMAGE|>";
pub const VIDEO: &str = "<|VIDEO|>";
pub const AUDIO: &str = "<|AUDIO|>";
pub const VISION_BOS: &str = "<|vision_bos|>";
pub const VISION_EOS: &str = "<|vision_eos|>";
pub const AUDIO_BOS: &str = "<|audio_bos|>";
pub const AUDIO_EOS: &str = "<|audio_eos|>";

pub const VIDEO_MIN_PIXELS: usize = 128 * 28 * 28;
pub const VIDEO_MAX_PIXELS: usize = 768 * 28 * 28;

pub fn load(dir: &Path, opts: &ProcessorOptions) -> Result<Processor> {
    let cfg = Config::parse(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let vision = vision_processor(dir, opts.image_backend)?;
    let merge = vision.image.patching.merge_size;
    if merge != cfg.vision.spatial_merge_size {
        return Err(Error::config(format!(
            "preprocessor merge_size {merge} != vision spatial_merge_size {}",
            cfg.vision.spatial_merge_size
        )));
    }
    let media = OmniMedia::new(Box::new(AutoSample(vision)), Box::new(audio_processor(dir)?));
    let chat = chat_format(dir, &cfg)?;
    check_token_ids(&cfg, chat.tokenizer())?;
    Ok(Processor::new(media, chat))
}

pub fn vision_processor(dir: &Path, backend: archon_media::ImageBackend) -> Result<QwenVlProcessor> {
    let mut p = QwenVlProcessor::from_dir(dir, Some(VideoKind::Qwen2Vl), backend)?;
    if let Some(v) = p.video.as_mut() {
        v.pixels.min_pixels = VIDEO_MIN_PIXELS;
        v.pixels.max_pixels = VIDEO_MAX_PIXELS;
    }
    Ok(p)
}

pub fn audio_processor(dir: &Path) -> Result<WhisperFeatureExtractor> {
    let path = dir.join("preprocessor_config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| Error::config(format!("{}: {e}", path.display())))?;
    WhisperFeatureExtractor::from_json(&serde_json::from_str::<Value>(&text)?)
}

pub fn chat_format(dir: &Path, cfg: &Config) -> Result<ChatFormat> {
    Ok(ChatFormat::new(ChatTemplate::from_dir(dir)?, Tokenizer::from_dir(dir)?, Expander::new(cfg), NoToolParser))
}

fn check_token_ids(cfg: &Config, tok: &Tokenizer) -> Result<()> {
    let expected = [
        (IMAGE, cfg.image_token_id),
        (VIDEO, cfg.video_token_id),
        (AUDIO, cfg.audio_token_id),
        (VISION_BOS, cfg.vision_start_token_id),
        (VISION_EOS, cfg.vision_end_token_id),
        (AUDIO_BOS, cfg.audio_start_token_id),
        (AUDIO_EOS, cfg.audio_end_token_id),
    ];
    for (token, id) in expected {
        let got = tok.token_to_id(token);
        if got != Some(id) {
            return Err(Error::config(format!("tokenizer maps {token} to {got:?}, config.json expects {id}")));
        }
    }
    Ok(())
}

#[derive(Clone)]
pub struct AutoSample(pub QwenVlProcessor);

impl MediaProcessor for AutoSample {
    fn modalities(&self) -> &[Modality] {
        self.0.modalities()
    }

    fn process(&self, media: &Media) -> Result<ProcessedMedia> {
        if let Media::Video(v) = media
            && let Some(cfg) = &self.0.video
            && cfg.sample_frames != (v.fps > cfg.fps)
        {
            let mut p = self.0.clone();
            if let Some(cfg) = p.video.as_mut() {
                cfg.sample_frames = !cfg.sample_frames;
            }
            return p.process(media);
        }
        self.0.process(media)
    }
}

pub struct OmniMedia {
    vision: Box<dyn MediaProcessor>,
    audio: Box<dyn MediaProcessor>,
}

impl OmniMedia {
    pub fn new(vision: Box<dyn MediaProcessor>, audio: Box<dyn MediaProcessor>) -> Self {
        Self { vision, audio }
    }
}

impl MediaProcessor for OmniMedia {
    fn modalities(&self) -> &[Modality] {
        &[Modality::Image, Modality::Video, Modality::Audio]
    }

    fn process(&self, media: &Media) -> Result<ProcessedMedia> {
        match media {
            Media::Video(v) if v.audio.is_some() => {
                Err(Error::invalid("a video with a soundtrack is two media items (use process_all)"))
            }
            Media::Audio(_) => self.audio.process(media),
            _ => self.vision.process(media),
        }
    }

    fn process_all(&self, media: &[Media]) -> Result<Vec<ProcessedMedia>> {
        let mut out = Vec::with_capacity(media.len());
        for m in media {
            if let Media::Video(v) = m
                && let Some(audio) = &v.audio
            {
                let silent = Video { frames: v.frames.clone(), fps: v.fps, audio: None };
                out.push(self.vision.process(&Media::Video(silent))?);
                let mut track = self.audio.process(&Media::Audio(audio.clone()))?;
                track.soundtrack = true;
                out.push(track);
            } else {
                out.push(self.process(m)?);
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct Expander {
    cfg: Config,
}

impl Expander {
    pub fn new(cfg: &Config) -> Self {
        Self { cfg: cfg.clone() }
    }

    fn vision_tokens(&self, meta: &MediaMeta) -> Result<usize> {
        let m = self.cfg.vision.spatial_merge_size;
        let [_, h, w] = meta.grid;
        if !(h.is_multiple_of(m) && w.is_multiple_of(m)) {
            return Err(Error::invalid(format!("grid {:?} is not divisible by merge size {m}", meta.grid)));
        }
        Ok(self.cfg.vision_tokens(meta.grid))
    }

    fn push(&self, out: &mut String, item: &ProcessedMedia, next: Option<&ProcessedMedia>) -> Result<usize> {
        let meta = &item.input.meta;
        match meta.modality {
            Modality::Image => out.push_str(&IMAGE.repeat(self.vision_tokens(meta)?)),
            Modality::Audio if item.soundtrack => {
                return Err(Error::invalid("soundtrack audio item without its video placeholder"));
            }
            Modality::Audio => out.push_str(&AUDIO.repeat(audio_tokens(meta.grid[0]))),
            Modality::Video => {
                let n = self.vision_tokens(meta)?;
                let Some(track) = next.filter(|n| n.soundtrack) else {
                    out.push_str(&VIDEO.repeat(n));
                    return Ok(1);
                };
                let [vchunks, achunks] = interleave_chunks(&self.cfg, meta, &track.input.meta);
                out.push_str(AUDIO_BOS);
                for j in 0..vchunks.len().max(achunks.len()) {
                    if let Some((s, e)) = vchunks.get(j) {
                        out.push_str(&VIDEO.repeat(e - s));
                    }
                    if let Some((s, e)) = achunks.get(j) {
                        out.push_str(&AUDIO.repeat(e - s));
                    }
                }
                out.push_str(AUDIO_EOS);
                return Ok(2);
            }
            Modality::Text => return Err(Error::invalid("text is not a media item")),
        }
        Ok(1)
    }
}

impl PromptExpander for Expander {
    fn expand(&self, text: &str, media: &[ProcessedMedia]) -> Result<String> {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        let mut next = 0;
        let mut found = 0;
        while let Some((pos, modality, len)) =
            [(IMAGE, Modality::Image), (VIDEO, Modality::Video), (AUDIO, Modality::Audio)]
                .into_iter()
                .filter_map(|(tok, m)| rest.find(tok).map(|p| (p, m, tok.len())))
                .min_by_key(|x| x.0)
        {
            out.push_str(&rest[..pos]);
            let Some(item) = media.get(next) else {
                return Err(Error::invalid(format!(
                    "prompt has more media placeholders than the {} media items",
                    media.len()
                )));
            };
            if item.input.meta.modality != modality {
                return Err(Error::invalid(format!(
                    "media placeholder {found} is {modality:?} but media item {next} is {:?}",
                    item.input.meta.modality
                )));
            }
            next += self.push(&mut out, item, media.get(next + 1))?;
            rest = &rest[pos + len..];
            found += 1;
        }
        if next != media.len() {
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
    use archon_core::{HostTensor, MediaInput};

    use super::*;

    fn cfg() -> Config {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen2.5-omni");
        Config::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()
    }

    fn item(modality: Modality, grid: [usize; 3], soundtrack: bool) -> ProcessedMedia {
        let data = HostTensor::new(vec![0], vec![]).unwrap();
        ProcessedMedia {
            soundtrack,
            ..ProcessedMedia::new(MediaInput { meta: MediaMeta { modality, grid }, data }, vec![])
        }
    }

    #[test]
    fn interleaves_soundtrack_in_chunks() {
        let e = Expander::new(&cfg());
        let media = [item(Modality::Video, [3, 2, 2], false), item(Modality::Audio, [21, 1, 1], true)];
        let text = format!("{VISION_BOS}{VIDEO}{VISION_EOS}");
        let want =
            format!("{VISION_BOS}{AUDIO_BOS}{}{}{VIDEO}{AUDIO_EOS}{VISION_EOS}", VIDEO.repeat(2), AUDIO.repeat(5));
        assert_eq!(e.expand(&text, &media).unwrap(), want);
    }

    #[test]
    fn fails_closed() {
        let e = Expander::new(&cfg());
        let img = item(Modality::Image, [1, 2, 2], false);
        let aud = item(Modality::Audio, [21, 1, 1], false);
        let track = item(Modality::Audio, [21, 1, 1], true);
        for (text, media) in [
            (IMAGE.repeat(2), vec![img.clone()]),
            (AUDIO.to_string(), vec![img.clone()]),
            (AUDIO.to_string(), vec![track.clone()]),
            (IMAGE.to_string(), vec![img.clone(), aud.clone()]),
            (format!("{IMAGE}{AUDIO}"), vec![img.clone(), track]),
            (IMAGE.to_string(), vec![item(Modality::Image, [1, 3, 2], false)]),
        ] {
            assert!(e.expand(&text, &media).is_err(), "{text:?}");
        }
        assert_eq!(e.expand(AUDIO, &[aud]).unwrap(), AUDIO.repeat(5));
    }
}
