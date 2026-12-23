//! Audio: WAV decoding, resampling and the Whisper log-mel front end.
//!
//! * [`decode_wav`]: a minimal RIFF/WAVE parser (PCM 8/16/24/32-bit integer,
//!   IEEE float 32/64, `WAVE_FORMAT_EXTENSIBLE` of those), channels averaged
//!   to mono like `librosa.to_mono`, integers scaled like `soundfile`
//!   (`x / 2^(bits-1)`, 8-bit unsigned centered at 128).
//! * [`resample`]: band-limited sinc interpolation with a Hann window,
//!   reproducing `torchaudio.functional.resample` defaults
//!   (`lowpass_filter_width = 6`, `rolloff = 0.99`), computed in f64. HF
//!   processors take 16 kHz input and do not resample, so parity fixtures
//!   are 16 kHz and never go through this.
//! * [`WhisperFeatureExtractor`]: HF `WhisperFeatureExtractor` (torch path,
//!   as used by Qwen2-Audio / Qwen2.5-Omni): pad to `n_samples`, centered
//!   STFT (reflect padding, periodic Hann, `n_fft`, `hop_length`), power
//!   spectrum, Slaney mel filters (`norm = "slaney"`), `log10(max(x, 1e-10))`,
//!   `max(x, global_max - 8)`, `(x + 4) / 4`, last frame dropped, and the
//!   first `ceil(len / hop)` frames kept (the processor's
//!   `feature_attention_mask`).
//!
//! HF computes the STFT and mel projection in f32; here they run in f64
//! (with the f32-cast filter bank), so features agree to ~1e-5 rather than
//! bit for bit.

use std::path::Path;
use std::sync::Arc;

use archon_core::{
    Audio, Error, HostTensor, Media, MediaInput, MediaMeta, MediaProcessor, Modality, ProcessedMedia, Result,
};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde_json::Value;

use crate::invalid;

/// Decode a RIFF/WAVE file to mono samples in `[-1, 1]` at its own rate.
pub fn decode_wav(bytes: &[u8]) -> Result<Audio> {
    let le16 = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
    let le32 = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(invalid("not a RIFF/WAVE file"));
    }
    let mut fmt = None;
    let mut data = None;
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = le32(&bytes[pos + 4..pos + 8]) as usize;
        let body = &bytes[pos + 8..(pos + 8).saturating_add(size).min(bytes.len())];
        match id {
            b"fmt " => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        pos = pos + 8 + size + (size & 1);
    }
    let (Some(fmt), Some(data)) = (fmt, data) else { return Err(invalid("WAV without fmt or data chunk")) };
    if fmt.len() < 16 {
        return Err(invalid("WAV fmt chunk too short"));
    }
    let mut format = le16(&fmt[0..2]);
    let channels = le16(&fmt[2..4]) as usize;
    let rate = le32(&fmt[4..8]);
    let bits = le16(&fmt[14..16]) as usize;
    if format == 0xFFFE {
        if fmt.len() < 26 {
            return Err(invalid("WAV extensible fmt chunk too short"));
        }
        format = le16(&fmt[24..26]);
    }
    let width = bits / 8;
    if channels == 0 || !bits.is_multiple_of(8) || width == 0 {
        return Err(invalid(format!("WAV with {channels} channels of {bits} bits")));
    }
    let sample: fn(&[u8]) -> f64 = match (format, bits) {
        (1, 8) => |b| (b[0] as f64 - 128.0) / 128.0,
        (1, 16) => |b| i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.0,
        (1, 24) => |b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f64 / 8388608.0,
        (1, 32) => |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 / 2147483648.0,
        (3, 32) => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        (3, 64) => |b| f64::from_le_bytes(b[..8].try_into().unwrap()),
        _ => return Err(Error::unsupported(format!("WAV format {format} with {bits} bits"))),
    };
    let frame = width * channels;
    let samples = data
        .chunks_exact(frame)
        .map(|f| (f.chunks_exact(width).map(sample).sum::<f64>() / channels as f64) as f32)
        .collect();
    Audio::new(samples, rate)
}

/// Read and decode a WAV file.
pub fn load_wav(path: impl AsRef<Path>) -> Result<Audio> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    decode_wav(&bytes)
}

/// Encode mono `audio` as 16-bit PCM WAV (round to nearest, clipped).
pub fn encode_wav_pcm16(audio: &Audio) -> Vec<u8> {
    let n = audio.samples.len() * 2;
    let mut out = Vec::with_capacity(44 + n);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + n as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&audio.sample_rate.to_le_bytes());
    out.extend_from_slice(&(audio.sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(n as u32).to_le_bytes());
    for &x in &audio.samples {
        let v = (x as f64 * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Resample to `rate` Hz (`torchaudio.functional.resample` with its defaults:
/// Hann-windowed sinc, 6 zero crossings, 0.99 rolloff). Identity when the
/// rates already match.
pub fn resample(audio: &Audio, rate: u32) -> Result<Audio> {
    if rate == 0 {
        return Err(invalid("resample to 0 Hz"));
    }
    if audio.sample_rate == rate {
        return Ok(audio.clone());
    }
    let g = gcd(audio.sample_rate as u64, rate as u64);
    let (orig, new) = ((audio.sample_rate as u64 / g) as usize, (rate as u64 / g) as usize);
    const WIDTH: f64 = 6.0;
    let base = orig.min(new) as f64 * 0.99;
    let width = (WIDTH * orig as f64 / base).ceil() as usize;
    let taps = 2 * width + orig;
    let kernel: Vec<Vec<f64>> = (0..new)
        .map(|k| {
            (0..taps)
                .map(|i| {
                    let idx = (i as f64 - width as f64) / orig as f64;
                    let t = ((-(k as f64) / new as f64 + idx) * base).clamp(-WIDTH, WIDTH);
                    let window = (t * std::f64::consts::PI / WIDTH / 2.0).cos().powi(2);
                    let t = t * std::f64::consts::PI;
                    let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
                    sinc * window * base / orig as f64
                })
                .collect()
        })
        .collect();
    let len = audio.samples.len();
    let x = |i: usize| -> f64 { if i < width || i - width >= len { 0.0 } else { audio.samples[i - width] as f64 } };
    let target = (new as u128 * len as u128).div_ceil(orig as u128) as usize;
    let samples = (0..target)
        .map(|n| {
            let (j, k) = (n / new, n % new);
            let start = j * orig;
            kernel[k].iter().enumerate().map(|(i, w)| w * x(start + i)).sum::<f64>() as f32
        })
        .collect();
    Audio::new(samples, rate)
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Mel filter bank row: weights for FFT bins `start..start + weights.len()`.
#[derive(Clone, Debug, PartialEq)]
struct MelFilter {
    start: usize,
    weights: Vec<f64>,
}

/// HF `WhisperFeatureExtractor` (log-mel spectrogram front end).
#[derive(Clone)]
pub struct WhisperFeatureExtractor {
    pub feature_size: usize,
    pub sampling_rate: u32,
    pub hop_length: usize,
    pub n_fft: usize,
    /// Inputs are zero-padded (or truncated) to this many samples.
    pub n_samples: usize,
    filters: Vec<MelFilter>,
    window: Vec<f64>,
    fft: Arc<dyn Fft<f64>>,
}

impl std::fmt::Debug for WhisperFeatureExtractor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperFeatureExtractor")
            .field("feature_size", &self.feature_size)
            .field("sampling_rate", &self.sampling_rate)
            .field("hop_length", &self.hop_length)
            .field("n_fft", &self.n_fft)
            .field("n_samples", &self.n_samples)
            .finish()
    }
}

/// Raw `log10` mel spectrogram before Whisper's dynamic-range normalization.
#[derive(Clone, Debug, PartialEq)]
pub struct LogMel {
    /// `(feature_size, frames)` row-major.
    pub data: Vec<f64>,
    pub frames: usize,
    /// Maximum over every frame of the padded input (HF takes the max over
    /// the whole `n_samples` window, silent padding included).
    pub max: f64,
}

impl WhisperFeatureExtractor {
    /// `chunk_length` is in seconds (`n_samples = chunk_length * sampling_rate`).
    pub fn new(
        feature_size: usize,
        sampling_rate: u32,
        hop_length: usize,
        n_fft: usize,
        chunk_length: usize,
    ) -> Result<Self> {
        if feature_size == 0 || sampling_rate == 0 || hop_length == 0 || n_fft < 2 || chunk_length == 0 {
            return Err(Error::config(format!(
                "whisper features {feature_size} rate {sampling_rate} hop {hop_length} n_fft {n_fft} chunk {chunk_length}"
            )));
        }
        let n_samples = chunk_length * sampling_rate as usize;
        let filters = mel_filters(1 + n_fft / 2, feature_size, sampling_rate);
        let window =
            (0..n_fft).map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / n_fft as f64).cos()).collect();
        let fft = FftPlanner::new().plan_fft_forward(n_fft);
        Ok(Self { feature_size, sampling_rate, hop_length, n_fft, n_samples, filters, window, fft })
    }

    /// HF `WhisperFeatureExtractor` defaults (80 mel bins, 30 s).
    pub fn whisper_defaults() -> Result<Self> {
        Self::new(80, 16000, 160, 400, 30)
    }

    /// Parse an HF `preprocessor_config.json` (Whisper keys).
    pub fn from_json(v: &Value) -> Result<Self> {
        if let Some(class) = v.get("feature_extractor_type").and_then(Value::as_str)
            && class != "WhisperFeatureExtractor"
        {
            return Err(Error::unsupported(format!("feature extractor {class}")));
        }
        if let Some(d) = v.get("dither").and_then(Value::as_f64)
            && d != 0.0
        {
            return Err(Error::unsupported(format!("whisper dither {d}")));
        }
        let key = |k: &str, default: usize| -> Result<usize> {
            match v.get(k) {
                None | Some(Value::Null) => Ok(default),
                Some(x) => x.as_u64().map(|n| n as usize).ok_or_else(|| Error::config(format!("{k}: {x}"))),
            }
        };
        let ex = Self::new(
            key("feature_size", 80)?,
            key("sampling_rate", 16000)? as u32,
            key("hop_length", 160)?,
            key("n_fft", 400)?,
            key("chunk_length", 30)?,
        )?;
        if let Some(n) = v.get("n_samples").and_then(Value::as_u64)
            && n as usize != ex.n_samples
        {
            return Err(Error::config(format!("n_samples {n} != chunk_length * sampling_rate {}", ex.n_samples)));
        }
        Ok(ex)
    }

    /// Feature frames kept for `samples` input samples: `ceil(min(len, n_samples) / hop)`.
    pub fn num_frames(&self, samples: usize) -> usize {
        samples.min(self.n_samples).div_ceil(self.hop_length)
    }

    /// STFT frames of the padded window (`n_samples / hop + 1`, minus the dropped last).
    fn total_frames(&self) -> usize {
        self.n_samples / self.hop_length
    }

    /// `log10(max(mel, 1e-10))` of the kept frames, plus the global max.
    pub fn log_mel(&self, samples: &[f32]) -> Result<LogMel> {
        if samples.is_empty() {
            return Err(invalid("empty audio"));
        }
        let len = samples.len().min(self.n_samples);
        let total = self.total_frames();
        let frames = self.num_frames(len);
        let half = self.n_fft / 2;
        // Frames past `computed` only see the zero padding (unless the input
        // reaches the end of the window, whose reflection is then computed).
        let computed =
            if len + self.n_fft >= self.n_samples { total } else { ((len + half) / self.hop_length + 1).min(total) };
        let buf = |i: usize| if i < len { samples[i] as f64 } else { 0.0 };
        let n = self.n_samples as isize;
        let padded = |j: isize| -> f64 {
            let i = if j < 0 {
                -j
            } else if j >= n {
                2 * (n - 1) - j
            } else {
                j
            };
            buf(i as usize)
        };
        let mut data = vec![0f64; self.feature_size * frames];
        let mut max = f64::NEG_INFINITY;
        let mut spec = vec![Complex::new(0f64, 0f64); self.n_fft];
        let mut scratch = vec![Complex::new(0f64, 0f64); self.fft.get_inplace_scratch_len()];
        let mut power = vec![0f64; half + 1];
        for f in 0..computed {
            let c = (f * self.hop_length) as isize - half as isize;
            for (k, s) in spec.iter_mut().enumerate() {
                *s = Complex::new(padded(c + k as isize) * self.window[k], 0.0);
            }
            self.fft.process_with_scratch(&mut spec, &mut scratch);
            for (p, s) in power.iter_mut().zip(&spec) {
                *p = s.norm_sqr();
            }
            for (m, filt) in self.filters.iter().enumerate() {
                let e: f64 = filt.weights.iter().zip(&power[filt.start..]).map(|(w, p)| w * p).sum();
                let v = e.max(1e-10).log10();
                max = max.max(v);
                if f < frames {
                    data[m * frames + f] = v;
                }
            }
        }
        if computed < total {
            max = max.max(-10.0);
        }
        Ok(LogMel { data, frames, max })
    }

    /// Whisper dynamic-range normalization: `(max(x, max - 8) + 4) / 4`.
    pub fn normalize(mel: &LogMel) -> Vec<f32> {
        mel.data.iter().map(|&x| ((x.max(mel.max - 8.0) + 4.0) / 4.0) as f32).collect()
    }

    /// `(feature_size, frames)` input features of `audio` (must be at
    /// `sampling_rate`; see [`resample`]).
    pub fn extract(&self, audio: &Audio) -> Result<HostTensor> {
        if audio.sample_rate != self.sampling_rate {
            return Err(invalid(format!(
                "audio at {} Hz, extractor expects {}",
                audio.sample_rate, self.sampling_rate
            )));
        }
        let mel = self.log_mel(&audio.samples)?;
        HostTensor::new(vec![self.feature_size, mel.frames], Self::normalize(&mel))
    }
}

/// Audio items -> `(feature_size, frames)` log-mel features with grid
/// `[frames, 1, 1]`. Clips at another rate are first [`resample`]d to
/// `sampling_rate`; clips longer than `n_samples` are truncated (HF
/// `truncation=True`).
impl MediaProcessor for WhisperFeatureExtractor {
    fn modalities(&self) -> &[Modality] {
        &[Modality::Audio]
    }

    fn process(&self, media: &Media) -> Result<ProcessedMedia> {
        let Media::Audio(audio) = media else {
            return Err(invalid(format!("audio feature extractor got {:?} input", media.modality())));
        };
        let data = if audio.sample_rate == self.sampling_rate {
            self.extract(audio)?
        } else {
            self.extract(&resample(audio, self.sampling_rate)?)?
        };
        let meta = MediaMeta { modality: Modality::Audio, grid: [data.shape[1], 1, 1] };
        Ok(ProcessedMedia::new(MediaInput { meta, data }, vec![]))
    }
}

fn hertz_to_mel(f: f64) -> f64 {
    if f >= 1000.0 { 15.0 + (f / 1000.0).ln() * (27.0 / 6.4f64.ln()) } else { 3.0 * f / 200.0 }
}

fn mel_to_hertz(m: f64) -> f64 {
    if m >= 15.0 { 1000.0 * ((6.4f64.ln() / 27.0) * (m - 15.0)).exp() } else { 200.0 * m / 3.0 }
}

/// HF `mel_filter_bank(n_bins, n_mels, 0, 8000, rate, norm="slaney",
/// mel_scale="slaney")` (f64), cast to f32 as the torch path does.
fn mel_filters(n_bins: usize, n_mels: usize, rate: u32) -> Vec<MelFilter> {
    let mel_max = hertz_to_mel(8000.0);
    let step = mel_max / (n_mels + 1) as f64;
    let mut freqs: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hertz(i as f64 * step)).collect();
    freqs[n_mels + 1] = mel_to_hertz(mel_max);
    let fft_step = (rate / 2) as f64 / (n_bins - 1) as f64;
    let fft: Vec<f64> = (0..n_bins).map(|i| i as f64 * fft_step).collect();
    (0..n_mels)
        .map(|m| {
            let (d0, d1) = (freqs[m + 1] - freqs[m], freqs[m + 2] - freqs[m + 1]);
            let enorm = 2.0 / (freqs[m + 2] - freqs[m]);
            let row: Vec<f64> = fft
                .iter()
                .map(|&f| {
                    let down = -(freqs[m] - f) / d0;
                    let up = (freqs[m + 2] - f) / d1;
                    (0f64.max(down.min(up)) * enorm) as f32 as f64
                })
                .collect();
            let start = row.iter().position(|&w| w != 0.0).unwrap_or(0);
            let end = row.iter().rposition(|&w| w != 0.0).map_or(start, |e| e + 1);
            MelFilter { start, weights: row[start..end].to_vec() }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_and_formats() {
        let audio = Audio::new(vec![0.0, 0.5, -0.5, 0.999, -1.0], 8000).unwrap();
        let back = decode_wav(&encode_wav_pcm16(&audio)).unwrap();
        assert_eq!(back.sample_rate, 8000);
        for (a, b) in audio.samples.iter().zip(&back.samples) {
            assert!((a - b).abs() <= 1.0 / 32768.0, "{a} vs {b}");
        }
        // Stereo float32 is averaged to mono.
        let mut wav = encode_wav_pcm16(&audio);
        wav.truncate(36);
        let body: Vec<u8> = [0.25f32, 0.75, -1.0, 0.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        wav[20..22].copy_from_slice(&3u16.to_le_bytes());
        wav[22..24].copy_from_slice(&2u16.to_le_bytes());
        wav[34..36].copy_from_slice(&32u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(body.len() as u32).to_le_bytes());
        wav.extend_from_slice(&body);
        assert_eq!(decode_wav(&wav).unwrap().samples, [0.5, -0.5]);
        assert!(decode_wav(b"RIFF\0\0\0\0WAVE").is_err());
    }

    #[test]
    fn resample_preserves_a_low_tone() {
        let tone = |rate: u32, n: usize| -> Vec<f32> {
            (0..n).map(|i| (2.0 * std::f64::consts::PI * 440.0 * i as f64 / rate as f64).sin() as f32).collect()
        };
        let audio = Audio::new(tone(48000, 4800), 48000).unwrap();
        let out = resample(&audio, 16000).unwrap();
        assert_eq!(out.samples.len(), 1600);
        let want = tone(16000, 1600);
        let err = out.samples[100..1500].iter().zip(&want[100..1500]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 2e-3, "{err}");
    }

    #[test]
    fn frames_and_silence_floor() {
        let ex = WhisperFeatureExtractor::new(128, 16000, 160, 400, 300).unwrap();
        assert_eq!(ex.num_frames(16000), 100);
        assert_eq!(ex.num_frames(16001), 101);
        let mel = ex.log_mel(&[0.0; 800]).unwrap();
        assert_eq!(mel.frames, 5);
        assert!(mel.data.iter().all(|&x| x == -10.0) && mel.max == -10.0);
    }
}
