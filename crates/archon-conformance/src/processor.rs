//! A family's request processor against the HF processor oracle
//! (`fixtures/processor/<name>`, from `tools/fixtures/gen_processor_fixtures.py`).
//!
//! Every output the engine consumes is checked exactly, one component at a
//! time so a failure names its stage:
//! * `image/<case>/<backend>`, `video/<case>`: [`MediaProcessor`] patch grid,
//!   pixel values (sha256 of the f32 bytes) and video timestamps;
//! * `chat/<case>/rendered`: [`ChatTemplate`] text;
//! * `chat/<case>/expanded`: [`PromptExpander`] on HF's rendered text;
//! * `chat/<case>/ids`: tokenizer on HF's expanded text.
//!
//! When the fixture checkpoint is available locally (its `tokenizer.json`),
//! also archon's assembled pipeline, independent of [`Subject`]:
//! * `registry/<family>`: `archon_models::load_processor` on the checkpoint
//!   (family dispatch, placeholder ids cross-checked against `config.json`);
//! * `chat/<case>/prepared`: `Processor::prepare` (raw messages + media ->
//!   ids) with the family's `chat_format` on the checkpoint.
//!
//! Intermediate media stages (resize kernels, decode, resized frames, frame
//! indices) are covered by `archon-media`'s own tests. [`Subject`] swaps
//! components, which is how `tests/flaws.rs` proves the checks have teeth.

use std::path::{Path, PathBuf};

use archon_core::{Error, HostTensor, Media, MediaProcessor, Modality, ProcessedMedia, Result, RgbImage, Video};
use archon_media::ImageBackend;
use archon_media::qwen_vl::{QwenVlProcessor, VideoKind};
use archon_models::qwen3_vl::processor::{self as qwen3_vl, Expander};
use archon_models::{Processor, ProcessorOptions};
use archon_tokenizer::{ChatTemplate, PromptExpander, RenderOptions, Tokenizer};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::model::CheckpointRef;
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
}

/// archon's own processor.
pub struct Archon;

impl Subject for Archon {}

pub fn check_fixture(dir: impl AsRef<Path>) -> Result<Report> {
    check(dir.as_ref(), &Archon)
}

const EXACT: Tol = Tol::new(0.0, 0.0);

pub fn check(dir: &Path, subject: &dyn Subject) -> Result<Report> {
    let manifest = read_json(&dir.join("MANIFEST.json"))?;
    let family = manifest["family"].as_str().unwrap_or_default();
    if family != "qwen3_vl" {
        return Err(Error::unsupported(format!("processor fixture family {family:?}")));
    }
    let checkpoint: Option<CheckpointRef> = serde_json::from_value(manifest["checkpoint"].clone()).ok();
    let ckpt = checkpoint.and_then(|c| c.locate("tokenizer.json"));
    let ckpt = ckpt.map(|dir| Tokenizer::from_dir(&dir).map(|tok| (dir, tok))).transpose()?;
    let name = dir.file_name().unwrap_or_default().to_string_lossy();
    let skipped = if ckpt.is_some() { "" } else { " (ids skipped: checkpoint tokenizer.json not found)" };
    let mut report = Report::new(format!("processor {name}{skipped}"));
    let f = Fixture { dir: dir.to_path_buf(), cases: read_json(&dir.join("cases.json"))? };
    f.images(subject, &mut report)?;
    f.videos(subject, &mut report)?;
    if let Some((ckpt, _)) = &ckpt {
        let loaded = archon_models::load_processor(ckpt, &ProcessorOptions::default());
        let why = match loaded {
            Ok(p) if p.media().modalities() == [Modality::Image, Modality::Video] => None,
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
}

impl Fixture {
    fn list(&self, kind: &str) -> &[Value] {
        self.cases[kind].as_array().map_or(&[], Vec::as_slice)
    }

    fn find(&self, kind: &str, name: &str) -> Result<&Value> {
        let found = self.list(kind).iter().find(|c| c["name"] == name);
        found.ok_or_else(|| Error::config(format!("no {kind} case {name:?}")))
    }

    fn processor(&self, backend: ImageBackend) -> Result<QwenVlProcessor> {
        QwenVlProcessor::from_dir(self.dir.join("processor"), Some(VideoKind::Qwen3Vl), backend)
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
            let cfg = p.video.as_mut().expect("qwen3_vl has a video config");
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
                let (kind, id) = str(r)?.split_once(':').ok_or_else(|| Error::config(format!("media ref {r}")))?;
                let c = self.find(&format!("{kind}s"), id)?;
                items.push(if kind == "image" {
                    Media::Image(self.image(&c["input"])?)
                } else {
                    sample = c["sample"].as_bool();
                    Media::Video(self.video(c)?)
                });
            }
            let mut p = self.processor(ImageBackend::Torchvision)?;
            if let (Some(s), Some(v)) = (sample, p.video.as_mut()) {
                v.sample_frames = s;
            }
            let expander = subject.expander(&p);
            let expanded = subject
                .media(p.clone())
                .process_all(&items)
                .and_then(|media| expander.expand(str(&case["rendered"])?, &media));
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
                let prepared = qwen3_vl::chat_format(dir, &p)
                    .and_then(|chat| Processor::new(p, chat).prepare(&case["messages"], &opts, &items));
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

pub fn request_inputs(dir: &Path, chat: &str) -> Result<RequestInputs> {
    let f = Fixture { dir: dir.to_path_buf(), cases: read_json(&dir.join("cases.json"))? };
    let case = f.find("chats", chat)?;
    let ids = case["input_ids"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|x| x as u32).collect();
    let mut media = vec![];
    for r in case["media"].as_array().map_or(&[][..], Vec::as_slice) {
        let (kind, id) = str(r)?.split_once(':').ok_or_else(|| Error::config(format!("media ref {r}")))?;
        // Chats run HF's default (torchvision) image backend.
        let found = f
            .list(&format!("{kind}s"))
            .iter()
            .find(|c| c["name"] == id && c["backend"].as_str().is_none_or(|b| b == "torchvision"));
        let c = found.ok_or_else(|| Error::config(format!("no {kind} case {id:?}")))?;
        let grid = usizes(&c["grid"])
            .and_then(|g| <[usize; 3]>::try_from(g).ok())
            .ok_or_else(|| Error::config(format!("{id}: grid")))?;
        media.push((grid, str(&c["pixel_values_sha256"])?.to_string()));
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
        let f = Fixture { cases: read_json(&dir.join("cases.json")).unwrap(), dir };
        let sha = |backend: &str| {
            let c = f.list("images").iter().find(|c| c["name"] == "a" && c["backend"] == backend).unwrap();
            c["pixel_values_sha256"].as_str().unwrap().to_string()
        };
        assert_eq!(req.ids.len(), 84);
        assert_eq!(req.media, vec![([1, 14, 20], sha("torchvision"))]);
        assert_ne!(sha("torchvision"), sha("pil"));
    }
}
