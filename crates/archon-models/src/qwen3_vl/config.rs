//! Qwen3-VL `config.json`, accepting both the original release fields
//! (`rope_theta` + `rope_scaling`) and transformers >= 5 (`rope_parameters`).

use serde::Deserialize;

use archon_core::{Error, Result};

#[derive(Clone, Debug, Default, Deserialize)]
pub struct RopeParams {
    #[serde(alias = "type")]
    pub rope_type: Option<String>,
    pub rope_theta: Option<f64>,
    pub mrope_section: Option<Vec<usize>>,
    pub mrope_interleaved: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany {
    One(u32),
    Many(Vec<u32>),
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
    pub num_position_embeddings: usize,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
    #[serde(default = "gelu_tanh")]
    pub hidden_act: String,
    pub rope_parameters: Option<RopeParams>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RawConfig {
    pub text_config: TextConfig,
    pub vision_config: VisionConfig,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub tie_word_embeddings: Option<bool>,
}

fn silu() -> String {
    "silu".into()
}
fn gelu_tanh() -> String {
    "gelu_pytorch_tanh".into()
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

/// Validated, resolved configuration.
#[derive(Clone, Debug)]
pub struct Config {
    pub text: TextConfig,
    pub vision: VisionConfig,
    pub head_dim: usize,
    pub rope_theta: f64,
    /// `[t, h, w]` frequency counts (sum = head_dim / 2), interleaved.
    pub mrope_section: [usize; 3],
    pub vision_head_dim: usize,
    pub vision_rope_theta: f64,
    pub tie_word_embeddings: bool,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
}

impl Config {
    pub fn parse(json: &str) -> Result<Self> {
        let raw: RawConfig = serde_json::from_str(json)?;
        let t = &raw.text_config;
        let v = &raw.vision_config;
        let head_dim = t.head_dim.unwrap_or(t.hidden_size / t.num_attention_heads);
        let rope = t.rope_parameters.clone().or_else(|| t.rope_scaling.clone()).unwrap_or_default();
        if let Some(ty) = rope.rope_type.as_deref().filter(|ty| *ty != "default") {
            return Err(Error::unsupported(format!("qwen3_vl text rope_type {ty}")));
        }
        let rope_theta =
            rope.rope_theta.or(t.rope_theta).ok_or_else(|| Error::config("qwen3_vl: missing text rope_theta"))?;
        let sec = rope.mrope_section.unwrap_or_else(|| vec![24, 20, 20]);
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
        let side = (v.num_position_embeddings as f64).sqrt() as usize;
        let checks = [
            (t.num_attention_heads.is_multiple_of(t.num_key_value_heads), "num_attention_heads % num_key_value_heads"),
            (head_dim.is_multiple_of(2), "text head_dim must be even"),
            (
                vision_head_dim.is_multiple_of(4) && v.hidden_size.is_multiple_of(v.num_heads),
                "vision head_dim must be a multiple of 4",
            ),
            (side * side == v.num_position_embeddings, "num_position_embeddings must be a square"),
            (v.out_hidden_size == t.hidden_size, "vision out_hidden_size must equal text hidden_size"),
            (v.deepstack_visual_indexes.iter().all(|&i| i < v.depth), "deepstack index >= depth"),
            (v.deepstack_visual_indexes.len() <= t.num_hidden_layers, "more deepstack taps than decoder layers"),
        ];
        if let Some((_, msg)) = checks.iter().find(|(ok, _)| !ok) {
            return Err(Error::config(format!("qwen3_vl: {msg}")));
        }
        Ok(Self {
            head_dim,
            rope_theta,
            mrope_section,
            vision_head_dim,
            vision_rope_theta,
            tie_word_embeddings: raw.tie_word_embeddings.or(t.tie_word_embeddings).unwrap_or(false),
            image_token_id: raw.image_token_id,
            video_token_id: raw.video_token_id,
            vision_start_token_id: raw.vision_start_token_id,
            vision_end_token_id: raw.vision_end_token_id,
            text: raw.text_config,
            vision: raw.vision_config,
        })
    }

    pub fn eos(&self) -> Vec<u32> {
        match &self.text.eos_token_id {
            Some(OneOrMany::One(x)) => vec![*x],
            Some(OneOrMany::Many(v)) => v.clone(),
            None => vec![],
        }
    }

    /// Placeholder tokens produced by one vision frame of `h x w` patches.
    pub fn tokens_per_frame(&self, h: usize, w: usize) -> usize {
        let m = self.vision.spatial_merge_size;
        (h / m) * (w / m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The released Qwen3-VL-4B-Instruct config uses the pre-v5 rope fields.
    #[test]
    fn parses_original_release_rope_fields() {
        let json = r#"{
            "image_token_id": 151655, "video_token_id": 151656,
            "vision_start_token_id": 151652, "vision_end_token_id": 151653,
            "tie_word_embeddings": true,
            "text_config": {
                "vocab_size": 151936, "hidden_size": 2560, "intermediate_size": 9728,
                "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
                "head_dim": 128, "rope_theta": 5000000,
                "rope_scaling": {"mrope_interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default"},
                "eos_token_id": 151645
            },
            "vision_config": {
                "depth": 24, "hidden_size": 1024, "intermediate_size": 4096, "num_heads": 16,
                "patch_size": 16, "out_hidden_size": 2560, "num_position_embeddings": 2304,
                "deepstack_visual_indexes": [5, 11, 17]
            }
        }"#;
        let c = Config::parse(json).unwrap();
        assert_eq!((c.rope_theta, c.mrope_section, c.head_dim), (5e6, [24, 20, 20], 128));
        assert_eq!((c.vision_head_dim, c.vision_rope_theta), (64, 10_000.0));
        assert!(c.tie_word_embeddings);
        assert_eq!(c.eos(), [151645]);
    }
}
