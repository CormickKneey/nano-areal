pub mod audio;
pub mod decode;
pub mod qwen_vl;
pub mod resize;

pub use archon_core::{Audio, Media, MediaProcessor, ProcessedMedia, RgbImage, Video};
pub use audio::{WhisperFeatureExtractor, decode_wav, load_wav, resample};
pub use decode::{decode_image, load_image};
pub use resize::{Resampler, resize_bicubic};

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImageBackend {
    #[default]
    Torchvision,
    Pil,
}

impl ImageBackend {
    pub fn resampler(self) -> Resampler {
        match self {
            ImageBackend::Torchvision => Resampler::Torchvision,
            ImageBackend::Pil => Resampler::Pillow,
        }
    }

    pub fn normalizer(self, mean: [f64; 3], std: [f64; 3], rescale: f64) -> Normalizer {
        let mut lut = [[0f32; 256]; 3];
        for c in 0..3 {
            for (v, out) in lut[c].iter_mut().enumerate() {
                *out = match self {
                    ImageBackend::Torchvision => {
                        let inv = (1.0 / rescale) as f32;
                        let (m, s) = (mean[c] as f32 * inv, std[c] as f32 * inv);
                        (v as f32 - m) / s
                    }
                    ImageBackend::Pil => {
                        let x = (v as f64 * rescale) as f32;
                        (x - mean[c] as f32) / std[c] as f32
                    }
                };
            }
        }
        Normalizer { lut }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Normalizer {
    pub lut: [[f32; 256]; 3],
}

impl Normalizer {
    #[inline]
    pub fn apply(&self, channel: usize, v: u8) -> f32 {
        self.lut[channel][v as usize]
    }
}

pub(crate) fn invalid(msg: impl std::fmt::Display) -> archon_core::Error {
    archon_core::Error::invalid(msg)
}
