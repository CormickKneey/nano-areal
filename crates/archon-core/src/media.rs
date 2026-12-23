//! Raw media and the preprocessing contract.
//!
//! Requests carry decoded [`Media`]; a family's [`MediaProcessor`] turns each
//! item into model-ready [`MediaInput`]s (resize + normalize + patchify for
//! vision). The engine only sees this trait, so a new family or a new
//! preprocessing algorithm plugs in without touching the engine.

use crate::model::{MediaInput, Modality};
use crate::{Error, Result};

/// Decoded 8-bit RGB image, row-major `(height, width, 3)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        if width == 0 || height == 0 || data.len() != width * height * 3 {
            return Err(Error::invalid(format!("rgb image {width}x{height} with {} bytes", data.len())));
        }
        Ok(Self { width, height, data })
    }

    /// `(height, width)`.
    pub fn hw(&self) -> (usize, usize) {
        (self.height, self.width)
    }
}

/// Decoded mono audio: samples in `[-1, 1]` at `sample_rate` Hz.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Audio {
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Result<Self> {
        if samples.is_empty() || sample_rate == 0 {
            return Err(Error::invalid(format!("audio with {} samples at {sample_rate} Hz", samples.len())));
        }
        if samples.iter().any(|x| !x.is_finite()) {
            return Err(Error::invalid("audio samples must be finite"));
        }
        Ok(Self { samples, sample_rate })
    }

    /// Duration in seconds.
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate as f64
    }
}

/// A clip as decoded frames at a known source frame rate.
///
/// `fps` is the rate of `frames` (not a sampling target): a processor that
/// samples (e.g. Qwen3-VL at 2 fps) selects among these frames and derives
/// timestamps from it. Pre-sampled frames are passed with their effective rate.
///
/// `audio` is the clip's soundtrack, for families that interleave it with
/// the frames (Qwen2.5-Omni `use_audio_in_video`); others reject it.
#[derive(Clone, Debug, PartialEq)]
pub struct Video {
    pub frames: Vec<RgbImage>,
    pub fps: f64,
    pub audio: Option<Audio>,
}

impl Video {
    pub fn new(frames: Vec<RgbImage>, fps: f64) -> Result<Self> {
        let Some(first) = frames.first() else { return Err(Error::invalid("video without frames")) };
        if !(fps.is_finite() && fps > 0.0) {
            return Err(Error::invalid(format!("video fps {fps}")));
        }
        if let Some(f) = frames.iter().find(|f| f.hw() != first.hw()) {
            return Err(Error::invalid(format!("video frame sizes differ: {:?} vs {:?}", f.hw(), first.hw())));
        }
        Ok(Self { frames, fps, audio: None })
    }

    /// Attach the clip's soundtrack.
    pub fn with_audio(mut self, audio: Audio) -> Self {
        self.audio = Some(audio);
        self
    }
}

/// One raw media item of a request, in prompt order.
#[derive(Clone, Debug, PartialEq)]
pub enum Media {
    Image(RgbImage),
    Video(Video),
    Audio(Audio),
}

impl Media {
    pub fn modality(&self) -> Modality {
        match self {
            Media::Image(_) => Modality::Image,
            Media::Video(_) => Modality::Video,
            Media::Audio(_) => Modality::Audio,
        }
    }
}

/// Processor output for one media item.
///
/// A [`Video`] with a soundtrack processes into two items, the video then its
/// audio with `soundtrack = true`; the family's prompt expander and layout
/// interleave their placeholder runs.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcessedMedia {
    pub input: MediaInput,
    /// Presentation time in seconds of each temporal grid step (videos; empty
    /// for images). Families that print timestamps into the prompt use these.
    pub times: Vec<f64>,
    /// Audio item that is the soundtrack of the preceding video item.
    pub soundtrack: bool,
}

impl ProcessedMedia {
    /// A standalone item (not a soundtrack).
    pub fn new(input: MediaInput, times: Vec<f64>) -> Self {
        Self { input, times, soundtrack: false }
    }
}

/// Turns raw media into model inputs. Implementations must be deterministic
/// functions of `(config, media)`; conformance checks them bit-exactly against
/// the HF processor of the family.
pub trait MediaProcessor: Send + Sync {
    /// Modalities this processor accepts.
    fn modalities(&self) -> &[Modality];

    fn process(&self, media: &Media) -> Result<ProcessedMedia>;

    fn process_all(&self, media: &[Media]) -> Result<Vec<ProcessedMedia>> {
        media.iter().map(|m| self.process(m)).collect()
    }
}
