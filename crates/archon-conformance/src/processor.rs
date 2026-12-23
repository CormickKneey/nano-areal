//! A family's request processor against the HF processor oracle
//! (`fixtures/processor/<name>`, from `tools/fixtures/gen_processor_fixtures.py`).
//!
//! Every output the engine consumes is checked exactly, one component at a
//! time so a failure names its stage:
//! * `image/<case>/<backend>`, `video/<case>`: [`MediaProcessor`] patch grid,
//!   pixel values (sha256 of the f32 bytes) and video timestamps;
//! * `audio/<case>` (Qwen2.5-Omni): WAV decode + Whisper log-mel features,
//!   frame count exact, values within [`LOG_MEL`] of HF (`audio.safetensors`);
//! * `chat/<case>/rendered`: [`ChatTemplate`] text;
//! * `chat/<case>/expanded`: [`PromptExpander`] on HF's rendered text (media
//!   refs `video:<v>+audio:<a>` are a video with its soundtrack,
//!   `use_audio_in_video`);
//! * `chat/<case>/ids`: tokenizer on HF's expanded text.
//!
//! When the fixture checkpoint is available locally (its `tokenizer.json`),
//! also archon's assembled pipeline, independent of [`Subject`]:
//! * `registry/<family>`: `archon_models::load_processor` on the checkpoint
//!   (family dispatch, placeholder ids cross-checked against `config.json`);
//! * `chat/<case>/prepared`: `Processor::prepare` (raw messages + media ->
//!   ids) with the family's `chat_format` on the checkpoint.
//!
//! The fixture's `MANIFEST.json` names the family (`qwen3_vl` or
//! `qwen2_5_omni`), which picks the components.
//!
//! Intermediate media stages (resize kernels, decode, resized frames, frame
//! indices) are covered by `archon-media`'s own tests. [`Subject`] swaps
//! components, which is how `tests/flaws.rs` proves the checks have teeth.

use std::path::{Path, PathBuf};

use archon_core::{
    Audio, Error, HostTensor, Media, MediaProcessor, Modality, ProcessedMedia, Result, RgbImage, SafetensorsStore,
    Video,
};
use archon_media::qwen_vl::{QwenVlProcessor, VideoKind};
use archon_media::{ImageBackend, WhisperFeatureExtractor};
use archon_models::qwen2_5_omni::{self as omni, processor::OmniMedia};
use archon_models::qwen3_vl::processor::{self as qwen3_vl, Expander};
use archon_models::{Processor, ProcessorOptions};
use archon_tokenizer::{ChatTemplate, PromptExpander, RenderOptions, Tokenizer};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::model::{CheckpointRef, read_f32};
use crate::{Report, Tol};

/// The components under test, built per case from the fixture's processor
/// directory. The defaults are archon's implementations.
pub trait Subject {
    fn media(&self, p: QwenVlProcessor) -> Box<dyn MediaProcessor> {
        Box::new(p)
    }

    fn template(&self, dir: &Path) -> Result<ChatTemplate> {
        ChatTemplate::from_dir(dir)
    }

    fn expander(&self, p: &QwenVlProcessor) -> Box<dyn PromptExpander> {
        Box::new(Expander::new(p))
    }

    /// Audio features (Qwen2.5-Omni).
    fn audio(&self, fe: WhisperFeatureExtractor) -> Box<dyn MediaProcessor> {
        Box::new(fe)
    }

    /// Qwen2.5-Omni placeholder expansion.
    fn omni_expander(&self, e: omni::processor::Expander) -> Box<dyn PromptExpander> {
        Box::new(e)
    }
}

/// archon's own processor.
pub struct Archon;

impl Subject for Archon {}

pub fn check_fixture(dir: impl AsRef<Path>) -> Result<Report> {
    check(dir.as_ref(), &Archon)
}

const EXACT: Tol = Tol::new(0.0, 0.0);

/// Log-mel features: HF computes the STFT in f32 torch, archon in f64.
pub const LOG_MEL: Tol = Tol::new(1e-4, 0.0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Qwen3Vl,
    Qwen25Omni,
}

pub fn check(dir: &Path, subject: &dyn Subject) -> Result<Report> {
    let manifest = read_json(&dir.join("MANIFEST.json"))?;
    let family = manifest["family"].as_str().unwrap_or_default();
    let (kind, modalities) = match family {
        "qwen3_vl" => (Family::Qwen3Vl, &[Modality::Image, Modality::Video][..]),
        "qwen2_5_omni" => (Family::Qwen25Omni, &[Modality::Image, Modality::Video, Modality::Audio][..]),
        _ => return Err(Error::unsupported(format!("processor fixture family {family:?}"))),
    };
    let checkpoint: Option<CheckpointRef> = serde_json::from_value(manifest["checkpoint"].clone()).ok();
    let ckpt = checkpoint.and_then(|c| c.locate("tokenizer.json"));
    let ckpt = ckpt.map(|dir| Tokenizer::from_dir(&dir).map(|tok| (dir, tok))).transpose()?;
    let name = dir.file_name().unwrap_or_default().to_string_lossy();
    let skipped = if ckpt.is_some() { "" } else { " (ids skipped: checkpoint tokenizer.json not found)" };
    let mut report = Report::new(format!("processor {name}{skipped}"));
    let f = Fixture::open(dir, kind)?;
    f.images(subject, &mut report)?;
    f.videos(subject, &mut report)?;
    f.audios(subject, &mut report)?;
    if let Some((ckpt, _)) = &ckpt {
        let loaded = archon_models::load_processor(ckpt, &ProcessorOptions::default());
        let why = match loaded {
            Ok(p) if p.media().modalities() == modalities => None,
            Ok(p) => Some(format!("modalities {:?}", p.media().modalities())),
            Err(e) => Some(e.to_string()),
        };
        let check = format!("registry/{family}");
        match why {
            None => report.pass(check, 0.0, EXACT),
            Some(why) => report.fail(check, f32::INFINITY, EXACT, why),
        }
    }
    f.chats(subject, ckpt.as_ref().map(|(d, t)| (d.as_path(), t)), &mut report)?;
    Ok(report)
}

struct Fixture {
    dir: PathBuf,
    cases: Value,
    family: Family,
    /// Qwen2.5-Omni: `processor/config.json` (interleave parameters).
    omni: Option<omni::Config>,
}

impl Fixture {
    fn open(dir: &Path, family: Family) -> Result<Self> {
        let omni = match family {
            Family::Qwen3Vl => None,
            Family::Qwen25Omni => {
                Some(omni::Config::parse(&std::fs::read_to_string(dir.join("processor/config.json"))?)?)
            }
        };
        Ok(Self { dir: dir.to_path_buf(), cases: read_json(&dir.join("cases.json"))?, family, omni })
    }

    fn list(&self, kind: &str) -> &[Value] {
        self.cases[kind].as_array().map_or(&[], Vec::as_slice)
    }

    fn find(&self, kind: &str, name: &str) -> Result<&Value> {
        let found = self.list(kind).iter().find(|c| c["name"] == name);
        found.ok_or_else(|| Error::config(format!("no {kind} case {name:?}")))
    }

    /// A chat's `kind:name` media ref. Chats run HF's default (torchvision)
    /// image backend.
    fn find_ref<'a>(&'a self, r: &'a str) -> Result<(&'a str, &'a Value)> {
        let (kind, id) = r.split_once(':').ok_or_else(|| Error::config(format!("media ref {r}")))?;
        let found = self
            .list(&format!("{kind}s"))
            .iter()
            .find(|c| c["name"] == id && c["backend"].as_str().is_none_or(|b| b == "torchvision"));
        Ok((kind, found.ok_or_else(|| Error::config(format!("no {kind} case {id:?}")))?))
    }

    fn processor(&self, backend: ImageBackend) -> Result<QwenVlProcessor> {
        let dir = self.dir.join("processor");
        match self.family {
            Family::Qwen3Vl => QwenVlProcessor::from_dir(dir, Some(VideoKind::Qwen3Vl), backend),
            Family::Qwen25Omni => omni::processor::vision_processor(&dir, backend),
        }
    }

    /// The case's audio features: the fixture's extractor with the case's
    /// `max_length` (HF `truncation=True` to that many samples).
    fn audio_processor(&self, case: &Value) -> Result<WhisperFeatureExtractor> {
        let mut fe = omni::processor::audio_processor(&self.dir.join("processor"))?;
        if let Some(n) = case["kwargs"].get("max_length") {
            fe.n_samples = usize(n)?;
        }
        Ok(fe)
    }

    fn audio(&self, case: &Value) -> Result<Audio> {
        archon_media::load_wav(self.dir.join("media").join(str(&case["wav"])?))
    }

    fn image(&self, file: &Value) -> Result<RgbImage> {
        archon_media::load_image(self.dir.join("media").join(str(file)?))
    }

    fn video(&self, case: &Value) -> Result<Video> {
        let strip = self.image(&case["frames"])?;
        let n = usize(&case["num_frames"])?;
        let h = strip.height / n;
        let frames = strip.data.chunks_exact(h * strip.width * 3).map(|c| RgbImage::new(strip.width, h, c.to_vec()));
        Video::new(frames.collect::<Result<_>>()?, num(&case["fps"])?)
    }

    fn images(&self, subject: &dyn Subject, report: &mut Report) -> Result<()> {
        for case in self.list("images") {
            let backend = match str(&case["backend"])? {
                "torchvision" => ImageBackend::Torchvision,
                "pil" => ImageBackend::Pil,
                b => return Err(Error::config(format!("image backend {b}"))),
            };
            let mut p = self.processor(backend)?;
            if let Some(size) = case["kwargs"].get("size") {
                p.image.min_pixels = usize(&size["shortest_edge"])?;
                p.image.max_pixels = usize(&size["longest_edge"])?;
            }
            let name = format!("image/{}/{}", str(&case["name"])?, str(&case["backend"])?);
            // `input` is the file as uploaded: decoding (EXIF, alpha) is part of the pipeline.
            let out = subject.media(p).process(&Media::Image(self.image(&case["input"])?));
            check_media(report, &name, out, case, false);
        }
        Ok(())
    }

    fn videos(&self, subject: &dyn Subject, report: &mut Report) -> Result<()> {
        for case in self.list("videos") {
            let mut p = self.processor(ImageBackend::Torchvision)?;
            let cfg = p.video.as_mut().ok_or_else(|| Error::config("processor without a video config"))?;
            cfg.sample_frames = case["sample"].as_bool().unwrap_or(true);
            if let Some(cap) = case["kwargs"].get("cap_pixels_per_frame") {
                cfg.cap_pixels_per_frame = cap.as_bool().unwrap_or(false);
            }
            if let Some(n) = case["kwargs"].get("max_video_tokens") {
                cfg.max_video_tokens = usize(n)?;
            }
            let out = subject.media(p).process(&Media::Video(self.video(case)?));
            check_media(report, &format!("video/{}", str(&case["name"])?), out, case, true);
        }
        Ok(())
    }

    fn audios(&self, subject: &dyn Subject, report: &mut Report) -> Result<()> {
        let cases = self.list("audios");
        if cases.is_empty() {
            return Ok(());
        }
        let store = SafetensorsStore::open(self.dir.join("audio.safetensors"))?;
        for case in cases {
            let name = str(&case["name"])?;
            let out = subject.audio(self.audio_processor(case)?).process(&Media::Audio(self.audio(case)?));
            let (_, want) = read_f32(&store, name)?;
            check_audio(report, &format!("audio/{name}"), out, case, &want);
        }
        Ok(())
    }

    fn chats(&self, subject: &dyn Subject, ckpt: Option<(&Path, &Tokenizer)>, report: &mut Report) -> Result<()> {
        let template = subject.template(&self.dir.join("processor"))?;
        for case in self.list("chats") {
            let name = format!("chat/{}", str(&case["name"])?);
            let opts = render_options(case);
            let rendered = template.render(&case["messages"], &opts);
            check_text(report, &format!("{name}/rendered"), rendered, str(&case["rendered"])?);

            // HF processes one sampling mode per call: the chat's videos share it.
            let mut sample = None;
            let mut items = vec![];
            for r in case["media"].as_array().map_or(&[][..], Vec::as_slice) {
                let (video, track) = match str(r)?.split_once('+') {
                    Some((v, a)) => (v, Some(a)),
                    None => (str(r)?, None),
                };
                let (kind, c) = self.find_ref(video)?;
                items.push(match kind {
                    "image" => Media::Image(self.image(&c["input"])?),
                    "audio" => Media::Audio(self.audio(c)?),
                    _ => {
                        sample = c["sample"].as_bool();
                        let v = self.video(c)?;
                        match track.map(|a| self.find_ref(a)) {
                            None => Media::Video(v),
                            Some(Ok(("audio", a))) => Media::Video(v.with_audio(self.audio(a)?)),
                            Some(_) => return Err(Error::config(format!("media ref {r}: soundtrack is not audio"))),
                        }
                    }
                });
            }
            let mut p = self.processor(ImageBackend::Torchvision)?;
            if let (Some(s), Some(v)) = (sample, p.video.as_mut()) {
                v.sample_frames = s;
            }
            let (media, expander): (Box<dyn MediaProcessor>, Box<dyn PromptExpander>) = match &self.omni {
                None => (subject.media(p.clone()), subject.expander(&p)),
                Some(cfg) => {
                    let audio = subject.audio(omni::processor::audio_processor(&self.dir.join("processor"))?);
                    let media = Box::new(OmniMedia::new(subject.media(p.clone()), audio));
                    (media, subject.omni_expander(omni::processor::Expander::new(cfg)))
                }
            };
            let expanded = media.process_all(&items).and_then(|media| expander.expand(str(&case["rendered"])?, &media));
            check_text(report, &format!("{name}/expanded"), expanded, str(&case["expanded"])?);

            if let Some((dir, tok)) = ckpt {
                let want: Vec<u32> = case["input_ids"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_u64)
                    .map(|x| x as u32)
                    .collect();
                check_ids(report, &format!("{name}/ids"), tok.encode(str(&case["expanded"])?), &want);
                let prepared = match self.family {
                    Family::Qwen3Vl => qwen3_vl::chat_format(dir, &p)
                        .and_then(|chat| Processor::new(p, chat).prepare(&case["messages"], &opts, &items)),
                    // The checkpoint's own processor: production frame sampling (`AutoSample`).
                    Family::Qwen25Omni => archon_models::load_processor(dir, &ProcessorOptions::default())
                        .and_then(|proc| proc.prepare(&case["messages"], &opts, &items)),
                };
                check_ids(report, &format!("{name}/prepared"), prepared.map(|p| p.ids), &want);
            }
        }
        Ok(())
    }
}

fn check_media(report: &mut Report, name: &str, out: Result<ProcessedMedia>, case: &Value, video: bool) {
    let out = match out {
        Ok(out) => out,
        Err(e) => return report.fail(name, f32::INFINITY, EXACT, e.to_string()),
    };
    let grid = out.input.meta.grid.to_vec();
    let want_times: Vec<f64> = case["timestamps"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
    let why = if Some(grid.clone()) != usizes(&case["grid"]) {
        format!("grid {grid:?} vs {}", case["grid"])
    } else if Some(out.input.data.shape.clone()) != usizes(&case["pixel_values_shape"]) {
        format!("pixel_values shape {:?} vs {}", out.input.data.shape, case["pixel_values_shape"])
    } else if sha256(&out.input.data) != case["pixel_values_sha256"].as_str().unwrap_or_default() {
        "pixel_values differ (sha256)".to_string()
    } else if video && out.times != want_times {
        format!("timestamps {:?} vs {want_times:?}", out.times)
    } else if !video && !out.times.is_empty() {
        format!("image with timestamps {:?}", out.times)
    } else {
        return report.pass(name, 0.0, EXACT);
    };
    report.fail(name, f32::INFINITY, EXACT, why)
}

fn check_audio(report: &mut Report, name: &str, out: Result<ProcessedMedia>, case: &Value, want: &[f32]) {
    let out = match out {
        Ok(out) => out,
        Err(e) => return report.fail(name, f32::INFINITY, LOG_MEL, e.to_string()),
    };
    let grid = out.input.meta.grid.to_vec();
    let why = if out.input.meta.modality != Modality::Audio {
        format!("modality {:?}", out.input.meta.modality)
    } else if Some(grid.clone()) != usizes(&case["grid"]) {
        format!("grid {grid:?} vs {}", case["grid"])
    } else if Some(out.input.data.shape.clone()) != usizes(&case["pixel_values_shape"]) {
        format!("features shape {:?} vs {}", out.input.data.shape, case["pixel_values_shape"])
    } else {
        return report.compare(name, &out.input.data.data, want, LOG_MEL);
    };
    report.fail(name, f32::INFINITY, LOG_MEL, why)
}

fn check_ids(report: &mut Report, name: &str, got: Result<Vec<u32>>, want: &[u32]) {
    match got {
        Ok(ids) if ids == want => report.pass(name, 0.0, EXACT),
        Ok(ids) => {
            let at = ids.iter().zip(want).position(|(a, b)| a != b).unwrap_or(ids.len().min(want.len()));
            let why = format!("{} ids vs {}; first difference at {at}", ids.len(), want.len());
            report.fail(name, f32::INFINITY, EXACT, why)
        }
        Err(e) => report.fail(name, f32::INFINITY, EXACT, e.to_string()),
    }
}

fn check_text(report: &mut Report, name: &str, got: Result<String>, want: &str) {
    match got {
        Ok(got) if got == want => report.pass(name, 0.0, EXACT),
        Ok(got) => {
            let at = got
                .char_indices()
                .zip(want.chars())
                .find(|((_, a), b)| a != b)
                .map_or(got.len().min(want.len()), |((i, _), _)| i);
            let snip = |s: &str| s.get(at.saturating_sub(20)..(at + 40).min(s.len())).unwrap_or_default().to_string();
            let why = format!("differs at byte {at}: got {:?}, want {:?}", snip(&got), snip(want));
            report.fail(name, f32::INFINITY, EXACT, why)
        }
        Err(e) => report.fail(name, f32::INFINITY, EXACT, e.to_string()),
    }
}

fn render_options(case: &Value) -> RenderOptions {
    let mut kwargs = case["kwargs"].as_object().cloned().unwrap_or_default();
    let add_generation_prompt = kwargs.remove("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(false);
    let tools = Some(case["tools"].clone()).filter(|t| !t.is_null());
    RenderOptions { tools, add_generation_prompt, kwargs, ..Default::default() }
}

/// HF's tensors for one processor-fixture chat (the model suite's request
/// cases link to these).
pub struct RequestInputs {
    pub ids: Vec<u32>,
    /// Per media item in prompt order: grid and sha256 of the f32 pixel values.
    pub media: Vec<([usize; 3], String)>,
}

/// A video with a soundtrack (`video:<v>+audio:<a>`) is two items, the
/// video then its audio.
pub fn request_inputs(dir: &Path, chat: &str) -> Result<RequestInputs> {
    let f = Fixture {
        dir: dir.to_path_buf(),
        cases: read_json(&dir.join("cases.json"))?,
        family: Family::Qwen3Vl,
        omni: None,
    };
    let case = f.find("chats", chat)?;
    let ids = case["input_ids"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|x| x as u32).collect();
    let mut media = vec![];
    for r in case["media"].as_array().map_or(&[][..], Vec::as_slice) {
        for r in str(r)?.split('+') {
            let (_, c) = f.find_ref(r)?;
            let id = &c["name"];
            let grid = usizes(&c["grid"])
                .and_then(|g| <[usize; 3]>::try_from(g).ok())
                .ok_or_else(|| Error::config(format!("{id}: grid")))?;
            media.push((grid, str(&c["pixel_values_sha256"])?.to_string()));
        }
    }
    Ok(RequestInputs { ids, media })
}

fn sha256(t: &HostTensor) -> String {
    f32_sha256(&t.data)
}

/// sha256 of f32 values as little-endian bytes (the fixtures' pixel hash).
pub fn f32_sha256(data: &[f32]) -> String {
    let mut h = Sha256::new();
    for x in data {
        h.update(x.to_le_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::config(format!("{}: {e}", path.display())))?;
    Ok(serde_json::from_str(&text)?)
}

fn str(v: &Value) -> Result<&str> {
    v.as_str().ok_or_else(|| Error::config(format!("expected a string, got {v}")))
}

fn usize(v: &Value) -> Result<usize> {
    v.as_u64().map(|x| x as usize).ok_or_else(|| Error::config(format!("expected an integer, got {v}")))
}

fn num(v: &Value) -> Result<f64> {
    v.as_f64().ok_or_else(|| Error::config(format!("expected a number, got {v}")))
}

fn usizes(v: &Value) -> Option<Vec<usize>> {
    v.as_array()?.iter().map(|x| x.as_u64().map(|x| x as usize)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_inputs_use_chat_backend() {
        let dir = crate::fixture_dir("processor/qwen3-vl");
        let req = request_inputs(&dir, "image").unwrap();
        let f = Fixture::open(&dir, Family::Qwen3Vl).unwrap();
        let sha = |backend: &str| {
            let c = f.list("images").iter().find(|c| c["name"] == "a" && c["backend"] == backend).unwrap();
            c["pixel_values_sha256"].as_str().unwrap().to_string()
        };
        assert_eq!(req.ids.len(), 84);
        assert_eq!(req.media, vec![([1, 14, 20], sha("torchvision"))]);
        assert_ne!(sha("torchvision"), sha("pil"));
    }

    #[test]
    fn request_inputs_split_soundtrack() {
        let dir = crate::fixture_dir("processor/qwen2.5-omni");
        let req = request_inputs(&dir, "video_audio").unwrap();
        let grids: Vec<[usize; 3]> = req.media.iter().map(|m| m.0).collect();
        assert_eq!(grids, [[3, 20, 28], [1200, 1, 1]]);
    }
}
