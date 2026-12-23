//! `archon-media`: raw media -> model inputs, bit-exact with the HF processors.
//!
//! * [`decode`]: bytes -> [`RgbImage`] (EXIF orientation, alpha composited onto
//!   white, gray replicated), matching what HF processors feed their pipeline.
//! * [`resize`]: integer antialiased bicubic resamplers reproducing
//!   torchvision (HF default backend) and Pillow (HF PIL backend, mlx-vlm)
//!   bit for bit.
//! * [`ImageBackend`]: which HF image backend to reproduce (resampler +
//!   rescale/normalize arithmetic) as a per-channel lookup table.
//! * [`qwen_vl`]: the Qwen2-VL processor family (`Qwen2VLImageProcessor`,
//!   `Qwen2VLVideoProcessor`, `Qwen3VLVideoProcessor`) used by Qwen2/2.5/3-VL
//!   and the Omni models.
//! * [`audio`]: WAV decoding, resampling and the `WhisperFeatureExtractor`
//!   log-mel front end (Qwen2-Audio, Qwen2.5-Omni).
//!
//! A family whose HF processor follows a different algorithm adds a module
//! here implementing [`archon_core::MediaProcessor`]; shared steps (decode,
//! resize, normalize) are reused as is.

pub mod audio;
pub mod decode;
pub mod qwen_vl;
pub mod resize;

pub use archon_core::{Audio, Media, MediaProcessor, ProcessedMedia, RgbImage, Video};
pub use audio::{WhisperFeatureExtractor, decode_wav, load_wav, resample};
pub use decode::{decode_image, load_image};
pub use resize::{Resampler, resize_bicubic};

/// The HF image-processing backend whose arithmetic is reproduced.
///
/// HF picks `Torchvision` when torchvision is installed (transformers,
/// vLLM); `Pil` is the numpy/Pillow fallback (mlx-vlm environments). They
/// differ in the resize kernel and in float rounding of rescale + normalize,
/// so outputs differ by a few ULP/levels; each is matched exactly.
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

    /// `u8 -> f32` rescale + normalize per channel, as the backend computes it.
    ///
    /// * Torchvision fuses both: `mean' = f32(mean) * f32(1/rescale)` (same for
    ///   std), then `(f32(x) - mean') / std'` in f32.
    /// * PIL: `f32(f64(x) * rescale)`, then `(x - f32(mean)) / f32(std)` in f32.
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

/// Per-channel `u8 -> f32` table built by [`ImageBackend::normalizer`].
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
