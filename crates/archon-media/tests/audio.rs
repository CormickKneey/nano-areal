use std::path::{Path, PathBuf};

use archon_core::model::Modality;
use archon_core::{Audio, Error, Media, MediaProcessor, RgbImage, Video};
use archon_media::audio::{LogMel, encode_wav_pcm16};
use archon_media::{WhisperFeatureExtractor, decode_wav, load_wav, resample};
use serde_json::{Value, json};

const LOG_MEL_TOL: f32 = 1e-4;

const PCM: u16 = 1;
const FLOAT: u16 = 3;
const EXTENSIBLE: u16 = 0xFFFE;

fn omni_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/processor/qwen2.5-omni")
}

fn audio_cases() -> Vec<Value> {
    let text = std::fs::read_to_string(omni_root().join("cases.json")).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v["audios"].as_array().unwrap().clone()
}

fn omni_preprocessor_json() -> Value {
    let text = std::fs::read_to_string(omni_root().join("processor/preprocessor_config.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn fmt_body(format: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
    let align = channels * bits / 8;
    let mut b = Vec::new();
    b.extend_from_slice(&format.to_le_bytes());
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * align as u32).to_le_bytes());
    b.extend_from_slice(&align.to_le_bytes());
    b.extend_from_slice(&bits.to_le_bytes());
    b
}

fn extensible_fmt_body(sub_format: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
    let mut b = fmt_body(EXTENSIBLE, channels, rate, bits);
    b.extend_from_slice(&22u16.to_le_bytes());
    b.extend_from_slice(&bits.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&sub_format.to_le_bytes());
    b.extend_from_slice(&[0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]);
    b
}

fn riff(chunks: &[Vec<u8>]) -> Vec<u8> {
    let body: Vec<u8> = chunks.concat();
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(4 + body.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&body);
    out
}

fn wav(format: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    riff(&[chunk(b"fmt ", &fmt_body(format, channels, rate, bits)), chunk(b"data", data)])
}

fn le_bytes<const N: usize, T: Copy>(values: &[T], to: fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&v| to(v)).collect()
}

fn tone(hz: f64, rate: u32, n: usize) -> Vec<f32> {
    (0..n).map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / rate as f64).sin() as f32).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

fn omni_extractor() -> WhisperFeatureExtractor {
    WhisperFeatureExtractor::from_json(&omni_preprocessor_json()).unwrap()
}

fn assert_err(result: archon_core::Result<impl std::fmt::Debug>, want: fn(&Error) -> bool, what: &str) {
    match result {
        Err(e) if want(&e) => {}
        other => panic!("{what}: unexpected {other:?}"),
    }
}

fn invalid(e: &Error) -> bool {
    matches!(e, Error::Invalid(_))
}

fn unsupported(e: &Error) -> bool {
    matches!(e, Error::Unsupported(_))
}

fn config(e: &Error) -> bool {
    matches!(e, Error::Config(_))
}

#[test]
fn pcm16_encoding_round_trips_within_one_quantization_step() {
    let audio = Audio::new(vec![0.0, 0.5, -0.5, 0.999, -1.0, 0.123456], 8000).unwrap();
    let back = decode_wav(&encode_wav_pcm16(&audio)).unwrap();
    assert_eq!(back.sample_rate, 8000);
    assert_eq!(back.samples.len(), audio.samples.len());
    assert!(max_abs_diff(&audio.samples, &back.samples) <= 1.0 / 32768.0);
}

#[test]
fn pcm16_encoding_clamps_full_scale() {
    let back = decode_wav(&encode_wav_pcm16(&Audio::new(vec![1.0, -1.0, 2.0, -2.0], 16000).unwrap())).unwrap();
    assert_eq!(back.samples, [32767.0 / 32768.0, -1.0, 32767.0 / 32768.0, -1.0]);
}

#[test]
fn integer_and_float_sample_formats_decode_to_unit_range() {
    let cases: [(u16, u16, Vec<u8>, Vec<f32>); 6] = [
        (PCM, 8, vec![0, 128, 255, 192], vec![-1.0, 0.0, 127.0 / 128.0, 0.5]),
        (PCM, 16, le_bytes(&[i16::MIN, 0, 16384, i16::MAX], i16::to_le_bytes), vec![-1.0, 0.0, 0.5, 32767.0 / 32768.0]),
        (PCM, 24, vec![0, 0, 0x80, 0, 0, 0x40, 0xFF, 0xFF, 0xFF], vec![-1.0, 0.5, -1.0 / 8388608.0]),
        (PCM, 32, le_bytes(&[i32::MIN, 1 << 30, 0], i32::to_le_bytes), vec![-1.0, 0.5, 0.0]),
        (FLOAT, 32, le_bytes(&[0.25f32, -1.0, 3.5], f32::to_le_bytes), vec![0.25, -1.0, 3.5]),
        (FLOAT, 64, le_bytes(&[0.125f64, -0.75], f64::to_le_bytes), vec![0.125, -0.75]),
    ];
    for (format, bits, data, want) in cases {
        let audio = decode_wav(&wav(format, 1, 22050, bits, &data)).unwrap();
        assert_eq!((audio.sample_rate, audio.samples), (22050, want), "format {format} bits {bits}");
    }
}

#[test]
fn multichannel_audio_is_averaged_to_mono() {
    let data = le_bytes(&[0.25f32, 0.75, -1.0, 0.0], f32::to_le_bytes);
    assert_eq!(decode_wav(&wav(FLOAT, 2, 16000, 32, &data)).unwrap().samples, [0.5, -0.5]);
    let data = le_bytes(&[16384i16, 0, -16384, 8192, 8192, 8192], i16::to_le_bytes);
    assert_eq!(decode_wav(&wav(PCM, 3, 16000, 16, &data)).unwrap().samples, [0.0, 0.25]);
}

#[test]
fn extensible_format_uses_its_sub_format() {
    let data = le_bytes(&[16384i16, -16384], i16::to_le_bytes);
    let bytes = riff(&[chunk(b"fmt ", &extensible_fmt_body(PCM, 1, 16000, 16)), chunk(b"data", &data)]);
    assert_eq!(decode_wav(&bytes).unwrap().samples, [0.5, -0.5]);
    let data = le_bytes(&[0.5f32], f32::to_le_bytes);
    let bytes = riff(&[chunk(b"fmt ", &extensible_fmt_body(FLOAT, 1, 16000, 32)), chunk(b"data", &data)]);
    assert_eq!(decode_wav(&bytes).unwrap().samples, [0.5]);
}

#[test]
fn unknown_chunks_and_odd_padding_are_skipped() {
    let data = le_bytes(&[16384i16, -8192], i16::to_le_bytes);
    let bytes = riff(&[
        chunk(b"LIST", b"odd"),
        chunk(b"fmt ", &fmt_body(PCM, 1, 16000, 16)),
        chunk(b"fact", &[1, 2, 3, 4, 5]),
        chunk(b"data", &data),
    ]);
    assert_eq!(decode_wav(&bytes).unwrap().samples, [0.5, -0.25]);
}

#[test]
fn trailing_partial_frames_are_dropped() {
    let mut data = le_bytes(&[16384i16, 0, -16384], i16::to_le_bytes);
    data.push(7);
    assert_eq!(decode_wav(&wav(PCM, 2, 16000, 16, &data)).unwrap().samples, [0.25]);
}

#[test]
fn data_chunk_longer_than_the_file_is_read_to_the_end() {
    let mut bytes = wav(PCM, 1, 16000, 16, &le_bytes(&[16384i16, 8192], i16::to_le_bytes));
    let at = bytes.len() - 8;
    bytes[at..at + 4].copy_from_slice(&1000u32.to_le_bytes());
    assert_eq!(decode_wav(&bytes).unwrap().samples, [0.5, 0.25]);
}

#[test]
fn malformed_containers_are_invalid() {
    let fmt = chunk(b"fmt ", &fmt_body(PCM, 1, 16000, 16));
    let data = chunk(b"data", &[0, 0]);
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("short header", b"RIFF\0\0\0\0WAV".to_vec()),
        ("not riff", b"RIFX\0\0\0\0WAVE".to_vec()),
        ("not wave", b"RIFF\0\0\0\0AVI ".to_vec()),
        ("no chunks", b"RIFF\0\0\0\0WAVE".to_vec()),
        ("no data chunk", riff(std::slice::from_ref(&fmt))),
        ("no fmt chunk", riff(std::slice::from_ref(&data))),
        ("short fmt", riff(&[chunk(b"fmt ", &fmt_body(PCM, 1, 16000, 16)[..14]), data.clone()])),
        ("short extensible fmt", riff(&[chunk(b"fmt ", &fmt_body(EXTENSIBLE, 1, 16000, 16)), data.clone()])),
        ("zero channels", wav(PCM, 0, 16000, 16, &[0, 0])),
        ("zero bits", wav(PCM, 1, 16000, 0, &[0, 0])),
        ("non byte bits", wav(PCM, 1, 16000, 12, &[0, 0])),
        ("empty data", wav(PCM, 1, 16000, 16, &[])),
        ("zero rate", wav(PCM, 1, 0, 16, &[0, 0])),
        ("nan sample", wav(FLOAT, 1, 16000, 32, &f32::NAN.to_le_bytes())),
    ];
    for (what, bytes) in cases {
        assert_err(decode_wav(&bytes), invalid, what);
    }
}

#[test]
fn unknown_sample_encodings_are_unsupported() {
    for (format, bits) in [(2u16, 16u16), (6, 8), (PCM, 48), (FLOAT, 16), (FLOAT, 8)] {
        assert_err(
            decode_wav(&wav(format, 1, 16000, bits, &[0; 12])),
            unsupported,
            &format!("format {format} bits {bits}"),
        );
    }
}

#[test]
fn load_wav_reads_files_and_rejects_missing_paths() {
    let path = omni_root().join("media/short.wav");
    assert_eq!(load_wav(&path).unwrap(), decode_wav(&std::fs::read(&path).unwrap()).unwrap());
    let err = load_wav(omni_root().join("media/no-such.wav")).unwrap_err();
    assert!(invalid(&err) && err.to_string().contains("no-such.wav"), "{err:?}");
}

#[test]
fn fixture_wavs_decode_with_their_recorded_lengths_and_rates() {
    for case in audio_cases() {
        let name = case["name"].as_str().unwrap();
        let audio = load_wav(omni_root().join("media").join(case["wav"].as_str().unwrap())).unwrap();
        assert_eq!(audio.samples.len(), case["num_samples"].as_u64().unwrap() as usize, "{name}");
        assert_eq!(audio.sample_rate as u64, case["sample_rate"].as_u64().unwrap(), "{name}");
    }
}

#[test]
fn resampling_to_the_same_rate_is_the_identity() {
    let audio = Audio::new(tone(440.0, 16000, 321), 16000).unwrap();
    assert_eq!(resample(&audio, 16000).unwrap(), audio);
}

#[test]
fn resampling_to_zero_hz_is_invalid() {
    let audio = Audio::new(vec![0.0; 10], 16000).unwrap();
    assert_err(resample(&audio, 0), invalid, "0 Hz");
}

#[test]
fn resampled_length_is_the_ceiling_of_the_rate_ratio() {
    for (from, to, n, want) in
        [(48000, 16000, 4800, 1600), (48000, 16000, 1001, 334), (16000, 44100, 160, 441), (8000, 16000, 1, 2)]
    {
        let out = resample(&Audio::new(vec![0.25; n], from).unwrap(), to).unwrap();
        assert_eq!((out.sample_rate, out.samples.len()), (to, want), "{from}->{to} x{n}");
    }
}

#[test]
fn resampling_preserves_a_low_tone() {
    for (from, to) in [(48000, 16000), (16000, 48000), (44100, 16000)] {
        let n = from as usize / 10;
        let out = resample(&Audio::new(tone(440.0, from, n), from).unwrap(), to).unwrap();
        let want = tone(440.0, to, out.samples.len());
        let edge = to as usize / 160;
        let end = out.samples.len() - edge;
        let err = max_abs_diff(&out.samples[edge..end], &want[edge..end]);
        assert!(err < 2e-3, "{from}->{to}: {err}");
    }
}

#[test]
fn extractor_rejects_degenerate_parameters() {
    for (fs, rate, hop, n_fft, chunk) in [
        (0, 16000, 160, 400, 30),
        (80, 0, 160, 400, 30),
        (80, 16000, 0, 400, 30),
        (80, 16000, 160, 1, 30),
        (80, 16000, 160, 400, 0),
    ] {
        assert_err(
            WhisperFeatureExtractor::new(fs, rate, hop, n_fft, chunk),
            config,
            &format!("{fs} {rate} {hop} {n_fft} {chunk}"),
        );
    }
}

#[test]
fn whisper_defaults_are_the_released_configuration() {
    let ex = WhisperFeatureExtractor::whisper_defaults().unwrap();
    assert_eq!(
        (ex.feature_size, ex.sampling_rate, ex.hop_length, ex.n_fft, ex.n_samples),
        (80, 16000, 160, 400, 480000)
    );
    let from_empty = WhisperFeatureExtractor::from_json(&json!({})).unwrap();
    assert_eq!(format!("{from_empty:?}"), format!("{ex:?}"));
}

#[test]
fn extractor_json_reads_the_hf_preprocessor_config() {
    let ex = omni_extractor();
    assert_eq!(
        (ex.feature_size, ex.sampling_rate, ex.hop_length, ex.n_fft, ex.n_samples),
        (128, 16000, 160, 400, 4800000)
    );
    let nulls = json!({"feature_size": null, "hop_length": null, "dither": 0.0, "feature_extractor_type": "WhisperFeatureExtractor"});
    assert_eq!(WhisperFeatureExtractor::from_json(&nulls).unwrap().feature_size, 80);
}

#[test]
fn extractor_json_rejects_other_extractors_and_dither() {
    for v in [json!({"feature_extractor_type": "SeamlessM4TFeatureExtractor"}), json!({"dither": 0.5})] {
        assert_err(WhisperFeatureExtractor::from_json(&v), unsupported, &v.to_string());
    }
}

#[test]
fn extractor_json_rejects_malformed_values() {
    for v in [
        json!({"hop_length": "160"}),
        json!({"n_fft": -400}),
        json!({"feature_size": 1.5}),
        json!({"feature_size": 0}),
        json!({"chunk_length": 30, "n_samples": 480001}),
    ] {
        assert_err(WhisperFeatureExtractor::from_json(&v), config, &v.to_string());
    }
}

#[test]
fn frame_count_is_the_hop_ceiling_of_the_truncated_length() {
    let ex = WhisperFeatureExtractor::new(128, 16000, 160, 400, 300).unwrap();
    for (samples, frames) in
        [(0, 0), (1, 1), (160, 1), (161, 2), (16000, 100), (16001, 101), (4800000, 30000), (9600000, 30000)]
    {
        assert_eq!(ex.num_frames(samples), frames, "{samples}");
    }
}

#[test]
fn silence_sits_on_the_log_floor() {
    let ex = WhisperFeatureExtractor::new(128, 16000, 160, 400, 300).unwrap();
    let mel = ex.log_mel(&[0.0; 800]).unwrap();
    assert_eq!(mel.frames, 5);
    assert_eq!(mel.data.len(), 128 * 5);
    assert!(mel.data.iter().all(|&x| x == -10.0) && mel.max == -10.0);
    let features = ex.extract(&Audio::new(vec![0.0; 800], 16000).unwrap()).unwrap();
    assert_eq!(features.shape, [128, 5]);
    assert!(features.data.iter().all(|&x| x == -1.5));
}

#[test]
fn empty_samples_are_invalid() {
    assert_err(omni_extractor().log_mel(&[]), invalid, "empty");
}

#[test]
fn normalization_clamps_to_eight_decades_below_the_peak() {
    let mel = LogMel { data: vec![0.0, -4.0, -8.0, -9.0, -20.0], frames: 5, max: 0.0 };
    assert_eq!(WhisperFeatureExtractor::normalize(&mel), [1.0, 0.0, -1.0, -1.0, -1.0]);
}

#[test]
fn louder_input_raises_the_spectrum_peak() {
    let ex = omni_extractor();
    let quiet = ex.log_mel(&tone(1000.0, 16000, 1600).iter().map(|x| x * 0.01).collect::<Vec<_>>()).unwrap();
    let loud = ex.log_mel(&tone(1000.0, 16000, 1600)).unwrap();
    assert_eq!((quiet.frames, loud.frames), (10, 10));
    assert!((loud.max - quiet.max - 4.0).abs() < 1e-6, "{} vs {}", loud.max, quiet.max);
}

#[test]
fn extract_rejects_audio_at_another_rate() {
    assert_err(omni_extractor().extract(&Audio::new(vec![0.0; 100], 8000).unwrap()), invalid, "8 kHz");
}

#[test]
fn input_beyond_the_chunk_is_truncated() {
    let ex = WhisperFeatureExtractor::new(80, 16000, 160, 400, 1).unwrap();
    let samples = tone(300.0, 16000, 24000);
    let long = ex.extract(&Audio::new(samples.clone(), 16000).unwrap()).unwrap();
    let cut = ex.extract(&Audio::new(samples[..16000].to_vec(), 16000).unwrap()).unwrap();
    assert_eq!(long.shape, [80, 100]);
    assert_eq!(long, cut);
}

#[test]
fn media_processor_emits_one_grid_row_per_frame() {
    let ex = omni_extractor();
    assert_eq!(ex.modalities(), [Modality::Audio]);
    let audio = Audio::new(tone(440.0, 16000, 7200), 16000).unwrap();
    let out = ex.process(&Media::Audio(audio.clone())).unwrap();
    assert_eq!(out.input.meta.modality, Modality::Audio);
    assert_eq!(out.input.meta.grid, [45, 1, 1]);
    assert_eq!(out.input.data, ex.extract(&audio).unwrap());
    assert!(out.times.is_empty() && !out.soundtrack);
}

#[test]
fn media_processor_resamples_other_rates_first() {
    let ex = omni_extractor();
    let audio = Audio::new(tone(440.0, 48000, 4800), 48000).unwrap();
    let out = ex.process(&Media::Audio(audio.clone())).unwrap();
    let want = ex.extract(&resample(&audio, 16000).unwrap()).unwrap();
    assert_eq!(out.input.meta.grid, [10, 1, 1]);
    assert_eq!(out.input.data, want);
}

#[test]
fn media_processor_rejects_visual_media() {
    let ex = omni_extractor();
    let img = RgbImage::new(2, 2, vec![0; 12]).unwrap();
    let video = Video::new(vec![img.clone()], 1.0).unwrap();
    for media in [Media::Image(img), Media::Video(video)] {
        assert_err(ex.process(&media), invalid, &format!("{:?}", media.modality()));
    }
}

#[test]
fn log_mel_features_match_hf_on_the_fixture_audio() {
    let bytes = std::fs::read(omni_root().join("audio.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let base = omni_extractor();
    let mut worst = 0f32;
    for case in audio_cases() {
        let name = case["name"].as_str().unwrap();
        let audio = load_wav(omni_root().join("media").join(case["wav"].as_str().unwrap())).unwrap();
        let mut fe = base.clone();
        if let Some(n) = case["kwargs"].get("max_length") {
            fe.n_samples = n.as_u64().unwrap() as usize;
        }
        let got = fe.extract(&audio).unwrap();
        let t = st.tensor(name).unwrap();
        assert_eq!(got.shape, t.shape(), "{name}: shape");
        assert_eq!(got.shape, [128, case["frames"].as_u64().unwrap() as usize], "{name}: frames");
        let want: Vec<f32> = t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let err = max_abs_diff(&got.data, &want);
        assert!(err <= LOG_MEL_TOL, "{name}: log-mel max error {err:e} > {LOG_MEL_TOL:e}");
        worst = worst.max(err);
    }
    eprintln!("log-mel max |err| over all cases: {worst:.2e}");
}
