use crate::model::{MediaInput, Modality};
use crate::{Error, Result};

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

    pub fn hw(&self) -> (usize, usize) {
        (self.height, self.width)
    }
}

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

    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate as f64
    }
}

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

    pub fn with_audio(mut self, audio: Audio) -> Self {
        self.audio = Some(audio);
        self
    }
}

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

#[derive(Clone, Debug, PartialEq)]
pub struct ProcessedMedia {
    pub input: MediaInput,
    pub times: Vec<f64>,
    pub soundtrack: bool,
}

impl ProcessedMedia {
    pub fn new(input: MediaInput, times: Vec<f64>) -> Self {
        Self { input, times, soundtrack: false }
    }
}

pub trait MediaProcessor: Send + Sync {
    fn modalities(&self) -> &[Modality];

    fn process(&self, media: &Media) -> Result<ProcessedMedia>;

    fn process_all(&self, media: &[Media]) -> Result<Vec<ProcessedMedia>> {
        media.iter().map(|m| self.process(m)).collect()
    }
}
