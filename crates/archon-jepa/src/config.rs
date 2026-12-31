use serde::{Deserialize, Serialize};

pub const JEPA_ACTION_OPS: usize = 16;
pub const JEPA_ACTION_CONT_DIM: usize = 8;
pub const JEPA_HUD_DIM: usize = 64;
pub const DEFAULT_CAUSAL_PROB_FLOOR: f32 = 0.35;
pub const DEFAULT_NORMALIZED_ENTROPY_THRESHOLD: f32 = 0.90;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum JepaActionOp {
    PickHero = 0,
    Buy = 1,
    BuyTimewarped = 2,
    Play = 3,
    Sell = 4,
    Reorder = 5,
    Upgrade = 6,
    Refresh = 7,
    Freeze = 8,
    HeroPower = 9,
    Discover = 10,
    EndTurn = 11,
    Click = 12,
    Drag = 13,
    Key = 14,
    Wait = 15,
}

impl JepaActionOp {
    pub fn from_name(s: &str) -> Self {
        match s.trim().to_ascii_uppercase().as_str() {
            "PICK_HERO" => Self::PickHero,
            "BUY" => Self::Buy,
            "BUY_TIMEWARPED" => Self::BuyTimewarped,
            "PLAY" => Self::Play,
            "SELL" => Self::Sell,
            "REORDER" | "SWAP" => Self::Reorder,
            "UPGRADE" => Self::Upgrade,
            "REFRESH" | "ROLL" => Self::Refresh,
            "FREEZE" | "UNFREEZE" => Self::Freeze,
            "HERO_POWER" => Self::HeroPower,
            "DISCOVER" => Self::Discover,
            "END_TURN" => Self::EndTurn,
            "CLICK" => Self::Click,
            "DRAG" => Self::Drag,
            "KEY" => Self::Key,
            _ => Self::Wait,
        }
    }

    pub fn id(self) -> i32 {
        self as i32
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JepaConfig {
    pub vision_dim: usize,
    pub hud_dim: usize,
    pub latent_dim: usize,
    pub hidden_dim: usize,
    pub head_hidden_dim: usize,
    pub num_encoder_blocks: usize,
    pub num_predictor_blocks: usize,
    pub num_action_ops: usize,
    pub action_cont_dim: usize,
    pub action_embed_dim: usize,
    pub goal_dim: usize,
    pub ema_tau: f64,
    pub norm_eps: f32,
}

impl Default for JepaConfig {
    fn default() -> Self {
        Self::system1_default()
    }
}

impl JepaConfig {
    pub fn system1_default() -> Self {
        Self {
            vision_dim: 3584,
            hud_dim: JEPA_HUD_DIM,
            latent_dim: 512,
            hidden_dim: 1536,
            head_hidden_dim: 512,
            num_encoder_blocks: 2,
            num_predictor_blocks: 2,
            num_action_ops: JEPA_ACTION_OPS,
            action_cont_dim: JEPA_ACTION_CONT_DIM,
            action_embed_dim: 128,
            goal_dim: 128,
            ema_tau: 0.996,
            norm_eps: 1e-5,
        }
    }

    pub fn compact(vision_dim: usize) -> Self {
        Self {
            vision_dim,
            hud_dim: JEPA_HUD_DIM,
            latent_dim: 256,
            hidden_dim: 1024,
            head_hidden_dim: 384,
            num_encoder_blocks: 2,
            num_predictor_blocks: 2,
            num_action_ops: JEPA_ACTION_OPS,
            action_cont_dim: JEPA_ACTION_CONT_DIM,
            action_embed_dim: 128,
            goal_dim: 128,
            ema_tau: 0.996,
            norm_eps: 1e-5,
        }
    }

    pub fn tiny() -> Self {
        Self {
            vision_dim: 32,
            hud_dim: 16,
            latent_dim: 24,
            hidden_dim: 48,
            head_hidden_dim: 32,
            num_encoder_blocks: 1,
            num_predictor_blocks: 1,
            num_action_ops: JEPA_ACTION_OPS,
            action_cont_dim: JEPA_ACTION_CONT_DIM,
            action_embed_dim: 16,
            goal_dim: 16,
            ema_tau: 0.95,
            norm_eps: 1e-5,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LossWeights {
    pub lambda_jepa: f64,
    pub lambda_var: f64,
    pub lambda_cov: f64,
    pub lambda_causal: f64,
    pub lambda_value: f64,
    pub lambda_policy: f64,
    pub var_gamma: f64,
}

impl Default for LossWeights {
    fn default() -> Self {
        Self {
            lambda_jepa: 1.0,
            lambda_var: 1.0,
            lambda_cov: 0.1,
            lambda_causal: 1.0,
            lambda_value: 1.0,
            lambda_policy: 0.25,
            var_gamma: 1.0,
        }
    }
}

fn default_value_placement() -> f32 {
    1.0
}

fn default_value_combat() -> f32 {
    0.6
}

fn default_value_hp_delta() -> f32 {
    0.3
}

fn default_causal_prob() -> f32 {
    0.8
}

fn default_fast_policy() -> f32 {
    0.35
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoreWeights {
    #[serde(default = "default_value_placement")]
    pub value_placement: f32,
    #[serde(default = "default_value_combat")]
    pub value_combat: f32,
    #[serde(default = "default_value_hp_delta")]
    pub value_hp_delta: f32,
    #[serde(default = "default_causal_prob")]
    pub causal_prob: f32,
    #[serde(default = "default_fast_policy")]
    pub fast_policy: f32,
}

impl Default for ScoreWeights {
    fn default() -> Self {
        Self {
            value_placement: default_value_placement(),
            value_combat: default_value_combat(),
            value_hp_delta: default_value_hp_delta(),
            causal_prob: default_causal_prob(),
            fast_policy: default_fast_policy(),
        }
    }
}

impl ScoreWeights {
    pub fn with_overrides(
        mut self,
        causal_weight: Option<f32>,
        value_weight: Option<f32>,
        policy_weight: Option<f32>,
    ) -> Self {
        if let Some(cw) = causal_weight {
            self.causal_prob = cw;
        }
        if let Some(vw) = value_weight {
            let base_sum = self.value_placement + self.value_combat + self.value_hp_delta;
            if base_sum > 1e-6 {
                let scale = vw / base_sum;
                self.value_placement *= scale;
                self.value_combat *= scale;
                self.value_hp_delta *= scale;
            } else {
                self.value_placement = vw * 0.6;
                self.value_combat = vw * 0.25;
                self.value_hp_delta = vw * 0.15;
            }
        }
        if let Some(pw) = policy_weight {
            self.fast_policy = pw;
        }
        self
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionInput {
    pub op: String,
    #[serde(default)]
    pub slot_index: i32,
    #[serde(default)]
    pub target_slot_index: i32,
    #[serde(default)]
    pub x1: f32,
    #[serde(default)]
    pub y1: f32,
    #[serde(default)]
    pub x2: f32,
    #[serde(default)]
    pub y2: f32,
    #[serde(default)]
    pub is_drag: bool,
    #[serde(default)]
    pub label: String,
}

impl ActionInput {
    pub fn op_id(&self) -> i32 {
        JepaActionOp::from_name(&self.op).id()
    }

    pub fn cont_features(&self) -> [f32; JEPA_ACTION_CONT_DIM] {
        let s1 = if self.slot_index >= 0 { (self.slot_index as f32 + 1.0) / 10.0 } else { 0.0 };
        let s2 = if self.target_slot_index >= 0 { (self.target_slot_index as f32 + 1.0) / 10.0 } else { 0.0 };
        let dx = self.x2 - self.x1;
        let dy = self.y2 - self.y1;
        let dist = (dx * dx + dy * dy).sqrt();
        [
            s1,
            s2,
            self.x1.clamp(0.0, 1.0),
            self.y1.clamp(0.0, 1.0),
            self.x2.clamp(0.0, 1.0),
            self.y2.clamp(0.0, 1.0),
            dist.clamp(0.0, 1.5),
            if self.is_drag { 1.0 } else { 0.0 },
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValueEstimate {
    pub expected_placement_norm: f32,
    pub combat_win_logit: f32,
    pub combat_win_prob: f32,
    pub expected_hp_delta: f32,
}

impl ValueEstimate {
    pub fn expected_placement(&self) -> f32 {
        8.0 - 7.0 * self.expected_placement_norm.clamp(0.0, 1.0)
    }

    pub fn scalar_value(&self) -> f32 {
        let place = 2.0 * self.expected_placement_norm.clamp(0.0, 1.0) - 1.0;
        let combat = 2.0 * self.combat_win_prob.clamp(0.0, 1.0) - 1.0;
        let hp = self.expected_hp_delta.clamp(-1.0, 1.0);
        (0.60 * place + 0.25 * combat + 0.15 * hp).clamp(-1.0, 1.0)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateScore {
    pub candidate_index: usize,
    pub label: String,
    pub op: String,
    pub total_score: f32,
    pub state_changed_logit: f32,
    pub state_changed_prob: f32,
    pub causal_prob: f32,
    pub predicted_placement: f32,
    pub combat_win_prob: f32,
    pub expected_hp_delta: f32,
    pub fast_policy_logit: f32,
    pub fast_policy_prob: f32,
    pub fast_policy_entropy: f32,
    pub next_value: ValueEstimate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JepaTransition {
    #[serde(default)]
    pub match_id: String,
    pub vision_t: Vec<f32>,
    pub hud_t: Vec<f32>,
    pub action: ActionInput,
    pub vision_next: Vec<f32>,
    pub hud_next: Vec<f32>,
    pub state_changed: bool,
    #[serde(default)]
    pub placement_norm: Option<f32>,
    #[serde(default)]
    pub combat_win: Option<f32>,
    #[serde(default)]
    pub hp_delta: Option<f32>,
    #[serde(default)]
    pub negative_action: Option<ActionInput>,
    #[serde(default)]
    pub goal_embed: Option<Vec<f32>>,
    #[serde(default)]
    pub sample_weight: Option<f32>,
    #[serde(default)]
    pub advantage: Option<f32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct JepaStepMetrics {
    pub step: u64,
    pub total_loss: f64,
    pub jepa_mse: f64,
    pub var_loss: f64,
    pub cov_loss: f64,
    pub causal_bce: f64,
    pub value_loss: f64,
    pub policy_loss: f64,
    pub latent_std_mean: f64,
    pub latent_std_min: f64,
    pub grad_norm: f64,
    pub step_ms: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalMetrics {
    pub count: usize,
    pub jepa_mse: f64,
    pub latent_std_mean: f64,
    pub latent_std_min: f64,
    pub causal_bce: f64,
    pub causal_accuracy: f64,
    pub causal_auroc: f64,
    pub combat_auroc: f64,
    pub placement_mse: f64,
    pub hp_delta_mse: f64,
    pub mean_score_ms_16: f64,
}
