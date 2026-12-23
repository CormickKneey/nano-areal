//! Qwen2.5-Omni thinker `config.json`.
//!
//! Accepts the full Omni checkpoint (`model_type = "qwen2_5_omni"`, the
//! thinker under `thinker_config`; talker and token2wav are ignored) and a
//! thinker-only checkpoint (`model_type = "qwen2_5_omni_thinker"`, what
//! `Qwen2_5OmniThinkerForConditionalGeneration.save_pretrained` writes).
//! Both the original release fields (`rope_theta` + `rope_scaling`,
//! `*_token_index`) and transformers >= 5 (`rope_parameters`, `*_token_id`)
//! are read.

use serde::Deserialize;
use serde_json::Value;

use archon_core::{Error, Result};

use crate::qwen3_vl::config::OneOrMany;

/// `rope_parameters` / `rope_scaling`. Released configs carry both
/// `rope_type` and the legacy `type`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct RopeParams {
    pub rope_type: Option<String>,
    #[serde(rename = "type")]
    pub legacy_type: Option<String>,
    pub rope_theta: Option<f64>,
    pub mrope_section: Option<Vec<usize>>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: Option<usize>,
    #[serde(default = "silu")]
    pub hidden_act: String,
    #[serde(default = "eps_1e6")]
    pub rms_norm_eps: f64,
    pub rope_parameters: Option<RopeParams>,
    pub rope_scaling: Option<RopeParams>,
    pub rope_theta: Option<f64>,
    pub tie_word_embeddings: Option<bool>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<OneOrMany>,
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub use_sliding_window: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    #[serde(default = "two")]
    pub temporal_patch_size: usize,
    #[serde(default = "two")]
    pub spatial_merge_size: usize,
    #[serde(default = "three")]
    pub in_channels: usize,
    pub out_hidden_size: usize,
    /// Attention window side in pixels (`window_size / merge / patch`
    /// merged tokens per window side).
    pub window_size: usize,
    /// Blocks attending over the whole frame; the others use windows.
    #[serde(default)]
    pub fullatt_block_indexes: Vec<usize>,
    #[serde(default = "silu")]
    pub hidden_act: String,
    pub rope_parameters: Option<RopeParams>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AudioConfig {
    #[serde(default = "mel_bins")]
    pub num_mel_bins: usize,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    /// Half the attention chunk, in mel frames (chunks of `2 * n_window`).
    pub n_window: usize,
    #[serde(default = "max_source_positions")]
    pub max_source_positions: usize,
    pub output_dim: usize,
    #[serde(default = "gelu")]
    pub activation_function: String,
}

#[derive(Clone, Debug, Deserialize)]
struct RawThinker {
    text_config: TextConfig,
    vision_config: VisionConfig,
    audio_config: AudioConfig,
    image_token_index: Option<u32>,
    image_token_id: Option<u32>,
    video_token_index: Option<u32>,
    video_token_id: Option<u32>,
    audio_token_index: Option<u32>,
    audio_token_id: Option<u32>,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
    audio_start_token_id: u32,
    audio_end_token_id: u32,
    #[serde(default = "pos_per_second")]
    position_id_per_seconds: f64,
    #[serde(default = "seconds_per_chunk")]
    seconds_per_chunk: f64,
    tie_word_embeddings: Option<bool>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<OneOrMany>,
    pad_token_id: Option<u32>,
}

fn silu() -> String {
    "silu".into()
}
fn gelu() -> String {
    "gelu".into()
}
fn eps_1e6() -> f64 {
    1e-6
}
fn two() -> usize {
    2
}
fn three() -> usize {
    3
}
fn mel_bins() -> usize {
    128
}
fn max_source_positions() -> usize {
    1500
}
fn pos_per_second() -> f64 {
    25.0
}
fn seconds_per_chunk() -> f64 {
    2.0
}

/// Validated, resolved thinker configuration.
#[derive(Clone, Debug)]
pub struct Config {
    pub text: TextConfig,
    pub vision: VisionConfig,
    pub audio: AudioConfig,
    /// Weights live under `thinker.` (full Omni checkpoint) rather than at
    /// the root (thinker-only checkpoint).
    pub nested: bool,
    pub head_dim: usize,
    pub rope_theta: f64,
    /// `[t, h, w]` frequency counts (sum = head_dim / 2), contiguous.
    pub mrope_section: [usize; 3],
    pub vision_head_dim: usize,
    pub vision_rope_theta: f64,
    pub tie_word_embeddings: bool,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub audio_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub audio_start_token_id: u32,
    pub audio_end_token_id: u32,
    /// TMRoPE temporal positions per second of media.
    pub position_id_per_seconds: f64,
    /// Length of the interleaved video/audio chunks of `use_audio_in_video`.
    pub seconds_per_chunk: f64,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Vec<u32>,
    pub pad_token_id: Option<u32>,
}

impl Config {
    pub fn parse(json: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(json)?;
        let nested = root.get("thinker_config").is_some_and(Value::is_object);
        let raw: RawThinker = serde_json::from_value(if nested { root["thinker_config"].clone() } else { root })?;
        let t = &raw.text_config;
        let v = &raw.vision_config;
        let a = &raw.audio_config;
        let head_dim = t.head_dim.unwrap_or(t.hidden_size / t.num_attention_heads);
        let rope = t.rope_parameters.clone().or_else(|| t.rope_scaling.clone()).unwrap_or_default();
        if let Some(ty) = rope.rope_type.as_deref().or(rope.legacy_type.as_deref()).filter(|ty| *ty != "default") {
            return Err(Error::unsupported(format!("qwen2_5_omni text rope_type {ty}")));
        }
        let rope_theta =
            rope.rope_theta.or(t.rope_theta).ok_or_else(|| Error::config("qwen2_5_omni: missing text rope_theta"))?;
        let sec = rope.mrope_section.unwrap_or_else(|| vec![16, 24, 24]);
        let mrope_section: [usize; 3] =
            sec.clone().try_into().map_err(|_| Error::config(format!("mrope_section {sec:?} must have 3 entries")))?;
        if mrope_section.iter().sum::<usize>() != head_dim / 2 {
            return Err(Error::config(format!(
                "mrope_section {mrope_section:?} does not sum to head_dim/2 = {}",
                head_dim / 2
            )));
        }
        let vision_head_dim = v.hidden_size / v.num_heads;
        let vision_rope_theta = v.rope_parameters.as_ref().and_then(|r| r.rope_theta).unwrap_or(10_000.0);
        let unit = v.spatial_merge_size * v.patch_size;
        let id = |index: Option<u32>, id: Option<u32>, name: &str| {
            index.or(id).ok_or_else(|| Error::config(format!("qwen2_5_omni: missing {name}_token_index")))
        };
        let checks = [
            (t.num_attention_heads.is_multiple_of(t.num_key_value_heads), "num_attention_heads % num_key_value_heads"),
            (head_dim.is_multiple_of(2), "text head_dim must be even"),
            (
                vision_head_dim.is_multiple_of(4) && v.hidden_size.is_multiple_of(v.num_heads),
                "vision head_dim must be a multiple of 4",
            ),
            (v.out_hidden_size == t.hidden_size, "vision out_hidden_size must equal text hidden_size"),
            (a.output_dim == t.hidden_size, "audio output_dim must equal text hidden_size"),
            (
                v.window_size >= unit && v.window_size.is_multiple_of(unit),
                "vision window_size must be a multiple of spatial_merge_size * patch_size",
            ),
            (v.fullatt_block_indexes.iter().all(|&i| i < v.depth), "fullatt block index >= depth"),
            (
                a.d_model.is_multiple_of(a.encoder_attention_heads) && a.d_model.is_multiple_of(2) && a.d_model > 2,
                "audio d_model must be even and divisible by the heads",
            ),
            (a.n_window > 0 && a.n_window <= a.max_source_positions, "audio n_window out of range"),
            (raw.position_id_per_seconds * raw.seconds_per_chunk >= 1.0, "seconds_per_chunk too small"),
            (!t.use_sliding_window, "sliding-window text attention is not supported"),
        ];
        if let Some((_, msg)) = checks.iter().find(|(ok, _)| !ok) {
            return Err(Error::config(format!("qwen2_5_omni: {msg}")));
        }
        let eos = |e: &Option<OneOrMany>| match e {
            Some(OneOrMany::One(x)) => vec![*x],
            Some(OneOrMany::Many(v)) => v.clone(),
            None => vec![],
        };
        let eos_token_id =
            Some(eos(&t.eos_token_id)).filter(|e| !e.is_empty()).unwrap_or_else(|| eos(&raw.eos_token_id));
        Ok(Self {
            nested,
            head_dim,
            rope_theta,
            mrope_section,
            vision_head_dim,
            vision_rope_theta,
            tie_word_embeddings: raw.tie_word_embeddings.or(t.tie_word_embeddings).unwrap_or(false),
            image_token_id: id(raw.image_token_index, raw.image_token_id, "image")?,
            video_token_id: id(raw.video_token_index, raw.video_token_id, "video")?,
            audio_token_id: id(raw.audio_token_index, raw.audio_token_id, "audio")?,
            vision_start_token_id: raw.vision_start_token_id,
            vision_end_token_id: raw.vision_end_token_id,
            audio_start_token_id: raw.audio_start_token_id,
            audio_end_token_id: raw.audio_end_token_id,
            position_id_per_seconds: raw.position_id_per_seconds,
            seconds_per_chunk: raw.seconds_per_chunk,
            bos_token_id: t.bos_token_id.or(raw.bos_token_id),
            eos_token_id,
            pad_token_id: t.pad_token_id.or(raw.pad_token_id),
            text: raw.text_config,
            vision: raw.vision_config,
            audio: raw.audio_config,
        })
    }

    /// Placeholder tokens of a `[t, h, w]` vision grid.
    pub fn vision_tokens(&self, grid: [usize; 3]) -> usize {
        let m = self.vision.spatial_merge_size;
        grid[0] * (grid[1] / m) * (grid[2] / m)
    }

    /// Seconds per temporal grid step of a video: HF `Qwen2_5OmniProcessor`
    /// uses `temporal_patch_size / fps` with the processor's sampling fps
    /// (2.0, not saved in the checkpoint), whatever the source frame rate.
    pub fn video_seconds_per_grid(&self) -> f64 {
        self.vision.temporal_patch_size as f64 / 2.0
    }

    /// Temporal positions per interleave chunk (`int(pps * seconds_per_chunk)`).
    pub fn tokens_per_chunk(&self) -> i64 {
        (self.position_id_per_seconds * self.seconds_per_chunk) as i64
    }
}

/// Audio placeholder tokens for `frames` mel frames: HF
/// `_get_feat_extract_output_lengths` (conv stride 2, then pool 2).
pub fn audio_tokens(frames: usize) -> usize {
    if frames == 0 {
        return 0;
    }
    let after_conv = (frames - 1) / 2 + 1;
    if after_conv < 2 { 0 } else { (after_conv - 2) / 2 + 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The released Qwen2.5-Omni-3B config: nested thinker, pre-v5 fields.
    #[test]
    fn parses_released_nested_config() {
        let json = r#"{
            "model_type": "qwen2_5_omni", "enable_talker": true,
            "thinker_config": {
                "model_type": "qwen2_5_omni_thinker",
                "audio_token_index": 151646, "image_token_index": 151655, "video_token_index": 151656,
                "vision_start_token_id": 151652, "vision_end_token_id": 151653,
                "audio_start_token_id": 151647, "audio_end_token_id": 151648,
                "eos_token_id": 151645, "position_id_per_seconds": 25, "seconds_per_chunk": 2,
                "text_config": {
                    "vocab_size": 151936, "hidden_size": 2048, "intermediate_size": 11008,
                    "num_hidden_layers": 36, "num_attention_heads": 16, "num_key_value_heads": 2,
                    "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "tie_word_embeddings": false,
                    "rope_scaling": {"mrope_section": [16, 24, 24], "rope_type": "default", "type": "default"}
                },
                "vision_config": {
                    "depth": 32, "hidden_size": 1280, "intermediate_size": 3420, "num_heads": 16,
                    "patch_size": 14, "out_hidden_size": 2048, "window_size": 112,
                    "fullatt_block_indexes": [7, 15, 23, 31], "hidden_act": "silu", "in_chans": 3
                },
                "audio_config": {
                    "d_model": 1280, "encoder_layers": 32, "encoder_attention_heads": 20,
                    "encoder_ffn_dim": 5120, "n_window": 100, "output_dim": 2048, "num_mel_bins": 128
                }
            },
            "talker_config": {}, "token2wav_config": {}
        }"#;
        let c = Config::parse(json).unwrap();
        assert!(c.nested);
        assert_eq!((c.rope_theta, c.mrope_section, c.head_dim), (1e6, [16, 24, 24], 128));
        assert_eq!((c.vision_head_dim, c.vision_rope_theta), (80, 10_000.0));
        assert_eq!((c.image_token_id, c.audio_token_id, c.eos_token_id.as_slice()), (151655, 151646, &[151645][..]));
        assert_eq!((c.tokens_per_chunk(), c.video_seconds_per_grid()), (50, 1.0));
    }

    #[test]
    fn audio_token_count_matches_hf_formula() {
        for (frames, want) in [(1, 0), (2, 0), (3, 1), (6, 1), (7, 2), (75, 19), (100, 25), (3000, 750)] {
            assert_eq!(audio_tokens(frames), want, "{frames}");
        }
    }
}
