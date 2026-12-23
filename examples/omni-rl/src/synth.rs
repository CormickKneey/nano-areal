//! Deterministic signal synthesis: a SplitMix64 generator, mono tracks with
//! enveloped tones and noise, solid-color frames, and a 16-bit WAV writer
//! (for inspecting generated tasks).

use std::io::Write;
use std::path::Path;

use archon_core::RgbImage;

/// Whisper's (and Qwen2.5-Omni's) input rate.
pub const SAMPLE_RATE: u32 = 16_000;

/// SplitMix64: the whole task is a function of its seed.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// Uniform in `0..n` (`n > 0`).
    pub fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize
    }

    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

/// A mono clip at [`SAMPLE_RATE`].
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub samples: Vec<f32>,
}

impl Track {
    pub fn silence(seconds: f64) -> Self {
        Self { samples: vec![0.0; (seconds * SAMPLE_RATE as f64).round() as usize] }
    }

    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / SAMPLE_RATE as f64
    }

    /// A sine tone with 10 ms raised-cosine ramps (no clicks), mixed in.
    pub fn add_tone(&mut self, start: f64, seconds: f64, freq: f64, amp: f32) {
        let rate = SAMPLE_RATE as f64;
        let (s0, n) = ((start * rate).round() as usize, (seconds * rate).round() as usize);
        let ramp = (0.010 * rate) as usize;
        for i in 0..n {
            let Some(x) = self.samples.get_mut(s0 + i) else { break };
            let edge = i.min(n - 1 - i);
            let env =
                if edge < ramp { 0.5 - 0.5 * (std::f64::consts::PI * edge as f64 / ramp as f64).cos() } else { 1.0 };
            *x += amp * (env * (2.0 * std::f64::consts::PI * freq * i as f64 / rate).sin()) as f32;
        }
    }

    /// Uniform noise in `[-amp, amp)`.
    pub fn add_noise(&mut self, amp: f32, rng: &mut Rng) {
        for x in &mut self.samples {
            *x += amp * (2.0 * rng.unit() as f32 - 1.0);
        }
    }
}

pub fn solid_frame(width: usize, height: usize, rgb: [u8; 3]) -> RgbImage {
    let data = rgb.iter().copied().cycle().take(width * height * 3).collect();
    RgbImage::new(width, height, data).expect("non-empty frame")
}

/// 16-bit PCM mono WAV.
pub fn write_wav(path: &Path, samples: &[f32], rate: u32) -> std::io::Result<()> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    std::fs::File::create(path)?.write_all(&out)
}
