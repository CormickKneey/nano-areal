use std::collections::BTreeMap;
use std::path::Path;

use archon_core::{Backend, DType, Error, HostData, Result, Tensor};
use archon_train::{GTensor, Grad, ParamId};

use crate::config::{ActionInput, CandidateScore, JEPA_ACTION_CONT_DIM, JepaConfig, ScoreWeights, ValueEstimate};

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn rand_uniform(seed: &mut u64) -> f64 {
    *seed = splitmix64(*seed);
    let u = (*seed >> 11) as f64 / ((1u64 << 53) as f64);
    u.clamp(1e-12, 1.0 - 1e-12)
}

fn init_matrix<B: Backend>(rows: usize, cols: usize, scale: f64, seed: &mut u64) -> Result<Tensor<B>> {
    let n = rows * cols;
    let mut data = Vec::with_capacity(n);
    while data.len() < n {
        let u1 = rand_uniform(seed);
        let u2 = rand_uniform(seed);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        data.push((r * theta.cos() * scale) as f32);
        if data.len() < n {
            data.push((r * theta.sin() * scale) as f32);
        }
    }
    Tensor::from_f32(&data, &[rows, cols])
}

fn init_zeros<B: Backend>(shape: &[usize]) -> Result<Tensor<B>> {
    Tensor::zeros(shape, DType::F32)
}

fn init_ones<B: Backend>(shape: &[usize]) -> Result<Tensor<B>> {
    Tensor::full(shape, 1.0, DType::F32)
}

fn write_f32_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
    let mut views = Vec::with_capacity(tensors.len());
    for (name, shape, data) in tensors {
        let view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytemuck::cast_slice(data))
                .map_err(|e| Error::weights(format!("safetensors view {name}: {e}")))?;
        views.push((name.as_str(), view));
    }
    safetensors::serialize_to_file(views, None, path)
        .map_err(|e| Error::weights(format!("write {}: {e}", path.display())))
}

pub fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[derive(Clone)]
pub struct DenseLayer<B: Backend> {
    pub weight: Tensor<B>,
    pub bias: Tensor<B>,
}

impl<B: Backend> DenseLayer<B> {
    pub fn init(in_dim: usize, out_dim: usize, scale: f64, seed: &mut u64) -> Result<Self> {
        Ok(Self { weight: init_matrix(out_dim, in_dim, scale, seed)?, bias: init_zeros(&[out_dim])? })
    }

    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        x.linear(&self.weight, Some(&self.bias))
    }

    pub fn lift_param(&self, ids: &mut Vec<ParamId>) -> DenseLayer<Grad<B>> {
        let w = GTensor::param(self.weight.inner().clone());
        let b = GTensor::param(self.bias.inner().clone());
        ids.push(w.param_id().expect("param"));
        ids.push(b.param_id().expect("param"));
        DenseLayer { weight: Tensor::from_inner(w), bias: Tensor::from_inner(b) }
    }

    pub fn collect_params<'a>(&'a self, prefix: &str, out: &mut Vec<(String, &'a Tensor<B>)>) {
        out.push((format!("{prefix}.weight"), &self.weight));
        out.push((format!("{prefix}.bias"), &self.bias));
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Tensor<B>>) {
        out.push(&mut self.weight);
        out.push(&mut self.bias);
    }

    pub fn load_from(prefix: &str, map: &BTreeMap<String, Tensor<B>>) -> Result<Self> {
        let w = map
            .get(&format!("{prefix}.weight"))
            .ok_or_else(|| Error::weights(format!("missing {prefix}.weight")))?
            .clone();
        let b =
            map.get(&format!("{prefix}.bias")).ok_or_else(|| Error::weights(format!("missing {prefix}.bias")))?.clone();
        Ok(Self { weight: w, bias: b })
    }
}

#[derive(Clone)]
pub struct NormLayer<B: Backend> {
    pub weight: Tensor<B>,
    pub bias: Tensor<B>,
    pub eps: f32,
}

impl<B: Backend> NormLayer<B> {
    pub fn init(dim: usize, eps: f32) -> Result<Self> {
        Ok(Self { weight: init_ones(&[dim])?, bias: init_zeros(&[dim])?, eps })
    }

    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        x.layer_norm(Some(&self.weight), Some(&self.bias), self.eps)
    }

    pub fn lift_param(&self, ids: &mut Vec<ParamId>) -> NormLayer<Grad<B>> {
        let w = GTensor::param(self.weight.inner().clone());
        let b = GTensor::param(self.bias.inner().clone());
        ids.push(w.param_id().expect("param"));
        ids.push(b.param_id().expect("param"));
        NormLayer { weight: Tensor::from_inner(w), bias: Tensor::from_inner(b), eps: self.eps }
    }

    pub fn collect_params<'a>(&'a self, prefix: &str, out: &mut Vec<(String, &'a Tensor<B>)>) {
        out.push((format!("{prefix}.weight"), &self.weight));
        out.push((format!("{prefix}.bias"), &self.bias));
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Tensor<B>>) {
        out.push(&mut self.weight);
        out.push(&mut self.bias);
    }

    pub fn load_from(prefix: &str, eps: f32, map: &BTreeMap<String, Tensor<B>>) -> Result<Self> {
        let w = map
            .get(&format!("{prefix}.weight"))
            .ok_or_else(|| Error::weights(format!("missing {prefix}.weight")))?
            .clone();
        let b =
            map.get(&format!("{prefix}.bias")).ok_or_else(|| Error::weights(format!("missing {prefix}.bias")))?.clone();
        Ok(Self { weight: w, bias: b, eps })
    }
}

#[derive(Clone)]
pub struct ResBlock<B: Backend> {
    pub norm: NormLayer<B>,
    pub fc1: DenseLayer<B>,
    pub fc2: DenseLayer<B>,
}

impl<B: Backend> ResBlock<B> {
    pub fn init(dim: usize, eps: f32, seed: &mut u64) -> Result<Self> {
        let s1 = (2.0 / dim as f64).sqrt();
        let s2 = (1.0 / dim as f64).sqrt() * 0.5;
        Ok(Self {
            norm: NormLayer::init(dim, eps)?,
            fc1: DenseLayer::init(dim, dim, s1, seed)?,
            fc2: DenseLayer::init(dim, dim, s2, seed)?,
        })
    }

    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        let h = self.norm.forward(x)?;
        let h = self.fc1.forward(&h)?.gelu_tanh()?;
        let h = self.fc2.forward(&h)?;
        x.add(&h)
    }

    pub fn lift_param(&self, ids: &mut Vec<ParamId>) -> ResBlock<Grad<B>> {
        ResBlock { norm: self.norm.lift_param(ids), fc1: self.fc1.lift_param(ids), fc2: self.fc2.lift_param(ids) }
    }

    pub fn collect_params<'a>(&'a self, prefix: &str, out: &mut Vec<(String, &'a Tensor<B>)>) {
        self.norm.collect_params(&format!("{prefix}.norm"), out);
        self.fc1.collect_params(&format!("{prefix}.fc1"), out);
        self.fc2.collect_params(&format!("{prefix}.fc2"), out);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Tensor<B>>) {
        self.norm.collect_params_mut(out);
        self.fc1.collect_params_mut(out);
        self.fc2.collect_params_mut(out);
    }

    pub fn load_from(prefix: &str, eps: f32, map: &BTreeMap<String, Tensor<B>>) -> Result<Self> {
        Ok(Self {
            norm: NormLayer::load_from(&format!("{prefix}.norm"), eps, map)?,
            fc1: DenseLayer::load_from(&format!("{prefix}.fc1"), map)?,
            fc2: DenseLayer::load_from(&format!("{prefix}.fc2"), map)?,
        })
    }
}

#[derive(Clone)]
pub struct JepaEncoder<B: Backend> {
    pub vision_proj: DenseLayer<B>,
    pub hud_proj: DenseLayer<B>,
    pub blocks: Vec<ResBlock<B>>,
    pub out_norm: NormLayer<B>,
    pub out_proj: DenseLayer<B>,
}

impl<B: Backend> JepaEncoder<B> {
    pub fn init(cfg: &JepaConfig, seed: &mut u64) -> Result<Self> {
        let sv = (1.0 / cfg.vision_dim.max(1) as f64).sqrt();
        let sh = (1.0 / cfg.hud_dim.max(1) as f64).sqrt();
        let so = (1.0 / cfg.hidden_dim.max(1) as f64).sqrt();
        let mut blocks = Vec::with_capacity(cfg.num_encoder_blocks);
        for _ in 0..cfg.num_encoder_blocks {
            blocks.push(ResBlock::init(cfg.hidden_dim, cfg.norm_eps, seed)?);
        }
        Ok(Self {
            vision_proj: DenseLayer::init(cfg.vision_dim, cfg.hidden_dim, sv, seed)?,
            hud_proj: DenseLayer::init(cfg.hud_dim, cfg.hidden_dim, sh, seed)?,
            blocks,
            out_norm: NormLayer::init(cfg.hidden_dim, cfg.norm_eps)?,
            out_proj: DenseLayer::init(cfg.hidden_dim, cfg.latent_dim, so, seed)?,
        })
    }

    pub fn forward(&self, vision: &Tensor<B>, hud: &Tensor<B>) -> Result<Tensor<B>> {
        let mut h = self.vision_proj.forward(vision)?.add(&self.hud_proj.forward(hud)?)?;
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        let h = self.out_norm.forward(&h)?;
        self.out_proj.forward(&h)
    }

    pub fn lift_param(&self, ids: &mut Vec<ParamId>) -> JepaEncoder<Grad<B>> {
        JepaEncoder {
            vision_proj: self.vision_proj.lift_param(ids),
            hud_proj: self.hud_proj.lift_param(ids),
            blocks: self.blocks.iter().map(|b| b.lift_param(ids)).collect(),
            out_norm: self.out_norm.lift_param(ids),
            out_proj: self.out_proj.lift_param(ids),
        }
    }

    pub fn collect_params<'a>(&'a self, prefix: &str, out: &mut Vec<(String, &'a Tensor<B>)>) {
        self.vision_proj.collect_params(&format!("{prefix}.vision_proj"), out);
        self.hud_proj.collect_params(&format!("{prefix}.hud_proj"), out);
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.collect_params(&format!("{prefix}.blocks.{i}"), out);
        }
        self.out_norm.collect_params(&format!("{prefix}.out_norm"), out);
        self.out_proj.collect_params(&format!("{prefix}.out_proj"), out);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Tensor<B>>) {
        self.vision_proj.collect_params_mut(out);
        self.hud_proj.collect_params_mut(out);
        for blk in &mut self.blocks {
            blk.collect_params_mut(out);
        }
        self.out_norm.collect_params_mut(out);
        self.out_proj.collect_params_mut(out);
    }

    pub fn load_from(prefix: &str, cfg: &JepaConfig, map: &BTreeMap<String, Tensor<B>>) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.num_encoder_blocks);
        for i in 0..cfg.num_encoder_blocks {
            blocks.push(ResBlock::load_from(&format!("{prefix}.blocks.{i}"), cfg.norm_eps, map)?);
        }
        Ok(Self {
            vision_proj: DenseLayer::load_from(&format!("{prefix}.vision_proj"), map)?,
            hud_proj: DenseLayer::load_from(&format!("{prefix}.hud_proj"), map)?,
            blocks,
            out_norm: NormLayer::load_from(&format!("{prefix}.out_norm"), cfg.norm_eps, map)?,
            out_proj: DenseLayer::load_from(&format!("{prefix}.out_proj"), map)?,
        })
    }
}

#[derive(Clone)]
pub struct ActionEncoder<B: Backend> {
    pub op_table: Tensor<B>,
    pub cont_proj: DenseLayer<B>,
    pub norm: NormLayer<B>,
}

impl<B: Backend> ActionEncoder<B> {
    pub fn init(cfg: &JepaConfig, seed: &mut u64) -> Result<Self> {
        let s_op = (1.0 / cfg.action_embed_dim.max(1) as f64).sqrt();
        let s_c = (1.0 / cfg.action_cont_dim.max(1) as f64).sqrt();
        Ok(Self {
            op_table: init_matrix(cfg.num_action_ops, cfg.action_embed_dim, s_op, seed)?,
            cont_proj: DenseLayer::init(cfg.action_cont_dim, cfg.action_embed_dim, s_c, seed)?,
            norm: NormLayer::init(cfg.action_embed_dim, cfg.norm_eps)?,
        })
    }

    pub fn forward(&self, op_ids: &Tensor<B>, cont: &Tensor<B>) -> Result<Tensor<B>> {
        let op_e = self.op_table.gather(op_ids)?;
        let c_e = self.cont_proj.forward(cont)?;
        self.norm.forward(&op_e.add(&c_e)?)
    }

    pub fn lift_param(&self, ids: &mut Vec<ParamId>) -> ActionEncoder<Grad<B>> {
        let tbl = GTensor::param(self.op_table.inner().clone());
        ids.push(tbl.param_id().expect("param"));
        ActionEncoder {
            op_table: Tensor::from_inner(tbl),
            cont_proj: self.cont_proj.lift_param(ids),
            norm: self.norm.lift_param(ids),
        }
    }

    pub fn collect_params<'a>(&'a self, prefix: &str, out: &mut Vec<(String, &'a Tensor<B>)>) {
        out.push((format!("{prefix}.op_table"), &self.op_table));
        self.cont_proj.collect_params(&format!("{prefix}.cont_proj"), out);
        self.norm.collect_params(&format!("{prefix}.norm"), out);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Tensor<B>>) {
        out.push(&mut self.op_table);
        self.cont_proj.collect_params_mut(out);
        self.norm.collect_params_mut(out);
    }

    pub fn load_from(prefix: &str, cfg: &JepaConfig, map: &BTreeMap<String, Tensor<B>>) -> Result<Self> {
        let op_table = map
            .get(&format!("{prefix}.op_table"))
            .ok_or_else(|| Error::weights(format!("missing {prefix}.op_table")))?
            .clone();
        Ok(Self {
            op_table,
            cont_proj: DenseLayer::load_from(&format!("{prefix}.cont_proj"), map)?,
            norm: NormLayer::load_from(&format!("{prefix}.norm"), cfg.norm_eps, map)?,
        })
    }
}

#[derive(Clone)]
pub struct JepaPredictor<B: Backend> {
    pub in_proj: DenseLayer<B>,
    pub blocks: Vec<ResBlock<B>>,
    pub out_norm: NormLayer<B>,
    pub out_proj: DenseLayer<B>,
}

impl<B: Backend> JepaPredictor<B> {
    pub fn init(cfg: &JepaConfig, seed: &mut u64) -> Result<Self> {
        let in_dim = cfg.latent_dim + cfg.action_embed_dim;
        let si = (1.0 / in_dim.max(1) as f64).sqrt();
        let so = (1.0 / cfg.hidden_dim.max(1) as f64).sqrt();
        let mut blocks = Vec::with_capacity(cfg.num_predictor_blocks);
        for _ in 0..cfg.num_predictor_blocks {
            blocks.push(ResBlock::init(cfg.hidden_dim, cfg.norm_eps, seed)?);
        }
        Ok(Self {
            in_proj: DenseLayer::init(in_dim, cfg.hidden_dim, si, seed)?,
            blocks,
            out_norm: NormLayer::init(cfg.hidden_dim, cfg.norm_eps)?,
            out_proj: DenseLayer::init(cfg.hidden_dim, cfg.latent_dim, so, seed)?,
        })
    }

    pub fn forward(&self, z: &Tensor<B>, action_embed: &Tensor<B>) -> Result<Tensor<B>> {
        let x = Tensor::concat(&[z, action_embed], -1)?;
        let mut h = self.in_proj.forward(&x)?;
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        let h = self.out_norm.forward(&h)?;
        let delta = self.out_proj.forward(&h)?;
        z.add(&delta)
    }

    pub fn lift_param(&self, ids: &mut Vec<ParamId>) -> JepaPredictor<Grad<B>> {
        JepaPredictor {
            in_proj: self.in_proj.lift_param(ids),
            blocks: self.blocks.iter().map(|b| b.lift_param(ids)).collect(),
            out_norm: self.out_norm.lift_param(ids),
            out_proj: self.out_proj.lift_param(ids),
        }
    }

    pub fn collect_params<'a>(&'a self, prefix: &str, out: &mut Vec<(String, &'a Tensor<B>)>) {
        self.in_proj.collect_params(&format!("{prefix}.in_proj"), out);
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.collect_params(&format!("{prefix}.blocks.{i}"), out);
        }
        self.out_norm.collect_params(&format!("{prefix}.out_norm"), out);
        self.out_proj.collect_params(&format!("{prefix}.out_proj"), out);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Tensor<B>>) {
        self.in_proj.collect_params_mut(out);
        for blk in &mut self.blocks {
            blk.collect_params_mut(out);
        }
        self.out_norm.collect_params_mut(out);
        self.out_proj.collect_params_mut(out);
    }

    pub fn load_from(prefix: &str, cfg: &JepaConfig, map: &BTreeMap<String, Tensor<B>>) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.num_predictor_blocks);
        for i in 0..cfg.num_predictor_blocks {
            blocks.push(ResBlock::load_from(&format!("{prefix}.blocks.{i}"), cfg.norm_eps, map)?);
        }
        Ok(Self {
            in_proj: DenseLayer::load_from(&format!("{prefix}.in_proj"), map)?,
            blocks,
            out_norm: NormLayer::load_from(&format!("{prefix}.out_norm"), cfg.norm_eps, map)?,
            out_proj: DenseLayer::load_from(&format!("{prefix}.out_proj"), map)?,
        })
    }
}

#[derive(Clone)]
pub struct MlpHead<B: Backend> {
    pub norm: NormLayer<B>,
    pub fc1: DenseLayer<B>,
    pub fc2: DenseLayer<B>,
}

impl<B: Backend> MlpHead<B> {
    pub fn init(in_dim: usize, hidden_dim: usize, out_dim: usize, eps: f32, seed: &mut u64) -> Result<Self> {
        let s1 = (2.0 / in_dim.max(1) as f64).sqrt();
        let s2 = (1.0 / hidden_dim.max(1) as f64).sqrt();
        Ok(Self {
            norm: NormLayer::init(in_dim, eps)?,
            fc1: DenseLayer::init(in_dim, hidden_dim, s1, seed)?,
            fc2: DenseLayer::init(hidden_dim, out_dim, s2, seed)?,
        })
    }

    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        let h = self.norm.forward(x)?;
        let h = self.fc1.forward(&h)?.gelu_tanh()?;
        self.fc2.forward(&h)
    }

    pub fn lift_param(&self, ids: &mut Vec<ParamId>) -> MlpHead<Grad<B>> {
        MlpHead { norm: self.norm.lift_param(ids), fc1: self.fc1.lift_param(ids), fc2: self.fc2.lift_param(ids) }
    }

    pub fn collect_params<'a>(&'a self, prefix: &str, out: &mut Vec<(String, &'a Tensor<B>)>) {
        self.norm.collect_params(&format!("{prefix}.norm"), out);
        self.fc1.collect_params(&format!("{prefix}.fc1"), out);
        self.fc2.collect_params(&format!("{prefix}.fc2"), out);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Tensor<B>>) {
        self.norm.collect_params_mut(out);
        self.fc1.collect_params_mut(out);
        self.fc2.collect_params_mut(out);
    }

    pub fn load_from(prefix: &str, eps: f32, map: &BTreeMap<String, Tensor<B>>) -> Result<Self> {
        Ok(Self {
            norm: NormLayer::load_from(&format!("{prefix}.norm"), eps, map)?,
            fc1: DenseLayer::load_from(&format!("{prefix}.fc1"), map)?,
            fc2: DenseLayer::load_from(&format!("{prefix}.fc2"), map)?,
        })
    }
}

#[derive(Clone)]
pub struct JepaOnline<B: Backend> {
    pub encoder: JepaEncoder<B>,
    pub action_encoder: ActionEncoder<B>,
    pub predictor: JepaPredictor<B>,
    pub causal_head: MlpHead<B>,
    pub value_head: MlpHead<B>,
    pub policy_head: MlpHead<B>,
}

impl<B: Backend> JepaOnline<B> {
    pub fn init(cfg: &JepaConfig, seed: u64) -> Result<Self> {
        let mut rng = splitmix64(seed ^ 0xA5A5_5A5A_1234_5678);
        Ok(Self {
            encoder: JepaEncoder::init(cfg, &mut rng)?,
            action_encoder: ActionEncoder::init(cfg, &mut rng)?,
            predictor: JepaPredictor::init(cfg, &mut rng)?,
            causal_head: MlpHead::init(
                2 * cfg.latent_dim + cfg.action_embed_dim,
                cfg.head_hidden_dim,
                1,
                cfg.norm_eps,
                &mut rng,
            )?,
            value_head: MlpHead::init(cfg.latent_dim, cfg.head_hidden_dim, 3, cfg.norm_eps, &mut rng)?,
            policy_head: MlpHead::init(
                cfg.latent_dim + cfg.action_embed_dim + cfg.goal_dim,
                cfg.head_hidden_dim,
                1,
                cfg.norm_eps,
                &mut rng,
            )?,
        })
    }

    pub fn predict_causal(&self, z: &Tensor<B>, action_embed: &Tensor<B>, z_next: &Tensor<B>) -> Result<Tensor<B>> {
        let dz = z_next.sub(z)?;
        let x = Tensor::concat(&[z, action_embed, &dz], -1)?;
        self.causal_head.forward(&x)
    }

    pub fn predict_value(&self, z: &Tensor<B>) -> Result<Tensor<B>> {
        self.value_head.forward(z)
    }

    pub fn predict_policy(&self, z: &Tensor<B>, action_embed: &Tensor<B>, goal_embed: &Tensor<B>) -> Result<Tensor<B>> {
        let x = Tensor::concat(&[z, action_embed, goal_embed], -1)?;
        self.policy_head.forward(&x)
    }

    pub fn lift_param(&self) -> (JepaOnline<Grad<B>>, Vec<ParamId>) {
        let mut ids = Vec::new();
        let lifted = JepaOnline {
            encoder: self.encoder.lift_param(&mut ids),
            action_encoder: self.action_encoder.lift_param(&mut ids),
            predictor: self.predictor.lift_param(&mut ids),
            causal_head: self.causal_head.lift_param(&mut ids),
            value_head: self.value_head.lift_param(&mut ids),
            policy_head: self.policy_head.lift_param(&mut ids),
        };
        (lifted, ids)
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<(String, &'a Tensor<B>)>) {
        self.encoder.collect_params("online.encoder", out);
        self.action_encoder.collect_params("online.action_encoder", out);
        self.predictor.collect_params("online.predictor", out);
        self.causal_head.collect_params("online.causal_head", out);
        self.value_head.collect_params("online.value_head", out);
        self.policy_head.collect_params("online.policy_head", out);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Tensor<B>>) {
        self.encoder.collect_params_mut(out);
        self.action_encoder.collect_params_mut(out);
        self.predictor.collect_params_mut(out);
        self.causal_head.collect_params_mut(out);
        self.value_head.collect_params_mut(out);
        self.policy_head.collect_params_mut(out);
    }

    pub fn load_from(cfg: &JepaConfig, map: &BTreeMap<String, Tensor<B>>) -> Result<Self> {
        Ok(Self {
            encoder: JepaEncoder::load_from("online.encoder", cfg, map)?,
            action_encoder: ActionEncoder::load_from("online.action_encoder", cfg, map)?,
            predictor: JepaPredictor::load_from("online.predictor", cfg, map)?,
            causal_head: MlpHead::load_from("online.causal_head", cfg.norm_eps, map)?,
            value_head: MlpHead::load_from("online.value_head", cfg.norm_eps, map)?,
            policy_head: MlpHead::load_from("online.policy_head", cfg.norm_eps, map)?,
        })
    }
}

#[derive(Clone)]
pub struct JepaWorldModel<B: Backend> {
    pub cfg: JepaConfig,
    pub online: JepaOnline<B>,
    pub ema_encoder: JepaEncoder<B>,
}

impl<B: Backend> JepaWorldModel<B> {
    pub fn new(cfg: JepaConfig, seed: u64) -> Result<Self> {
        let online = JepaOnline::init(&cfg, seed)?;
        let ema_encoder = online.encoder.clone();
        let model = Self { cfg, online, ema_encoder };
        model.eval_all()?;
        Ok(model)
    }

    pub fn eval_all(&self) -> Result<()> {
        let mut named = Vec::new();
        self.online.collect_params(&mut named);
        self.ema_encoder.collect_params("ema.encoder", &mut named);
        let raw: Vec<&B::Tensor> = named.iter().map(|(_, t)| t.inner()).collect();
        B::eval(&raw)
    }

    pub fn trainable_param_count(&self) -> usize {
        let mut named = Vec::new();
        self.online.collect_params(&mut named);
        named.iter().map(|(_, t)| t.numel()).sum()
    }

    pub fn total_param_count(&self) -> usize {
        let mut named = Vec::new();
        self.online.collect_params(&mut named);
        self.ema_encoder.collect_params("ema.encoder", &mut named);
        named.iter().map(|(_, t)| t.numel()).sum()
    }

    pub fn encode(&self, vision: &Tensor<B>, hud: &Tensor<B>) -> Result<Tensor<B>> {
        self.online.encoder.forward(vision, hud)
    }

    pub fn encode_target(&self, vision: &Tensor<B>, hud: &Tensor<B>) -> Result<Tensor<B>> {
        self.ema_encoder.forward(vision, hud)
    }

    pub fn encode_action(&self, op_ids: &Tensor<B>, cont: &Tensor<B>) -> Result<Tensor<B>> {
        self.online.action_encoder.forward(op_ids, cont)
    }

    pub fn predict_next(&self, z: &Tensor<B>, action_embed: &Tensor<B>) -> Result<Tensor<B>> {
        self.online.predictor.forward(z, action_embed)
    }

    pub fn predict_causal(&self, z: &Tensor<B>, action_embed: &Tensor<B>, z_next: &Tensor<B>) -> Result<Tensor<B>> {
        self.online.predict_causal(z, action_embed, z_next)
    }

    pub fn predict_value(&self, z: &Tensor<B>) -> Result<Tensor<B>> {
        self.online.predict_value(z)
    }

    pub fn predict_policy(&self, z: &Tensor<B>, action_embed: &Tensor<B>, goal_embed: &Tensor<B>) -> Result<Tensor<B>> {
        self.online.predict_policy(z, action_embed, goal_embed)
    }

    pub fn ema_update(&mut self, tau: f64) -> Result<()> {
        let t = tau.clamp(0.0, 1.0);
        let one_minus = 1.0 - t;
        let mut src = Vec::new();
        self.online.encoder.collect_params("src", &mut src);
        let mut dst = Vec::new();
        self.ema_encoder.collect_params_mut(&mut dst);
        if src.len() != dst.len() {
            return Err(Error::invalid("EMA encoder parameter count mismatch"));
        }
        let mut live = Vec::with_capacity(dst.len());
        for ((_, s), d) in src.into_iter().zip(dst.into_iter()) {
            *d = d.mul_scalar(t)?.add(&s.mul_scalar(one_minus)?)?;
            live.push(d.clone());
        }
        B::eval(&live.iter().map(Tensor::inner).collect::<Vec<_>>())
    }

    pub fn score_candidates(
        &self,
        z_t: &Tensor<B>,
        candidates: &[ActionInput],
        goal_embed: Option<&[f32]>,
        weights: &ScoreWeights,
    ) -> Result<Vec<CandidateScore>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let zs = z_t.shape();
        if zs.len() != 2 || zs[0] != 1 || zs[1] != self.cfg.latent_dim {
            return Err(Error::shape(format!("score_candidates expects z_t [1, {}], got {zs:?}", self.cfg.latent_dim)));
        }
        let k = candidates.len();
        let op_ids_vec: Vec<i32> = candidates.iter().map(ActionInput::op_id).collect();
        let mut cont_vec = Vec::with_capacity(k * JEPA_ACTION_CONT_DIM);
        for c in candidates {
            cont_vec.extend_from_slice(&c.cont_features());
        }
        let op_ids = Tensor::<B>::from_i32(&op_ids_vec, &[k])?;
        let cont = Tensor::<B>::from_f32(&cont_vec, &[k, JEPA_ACTION_CONT_DIM])?;
        let z_batch = z_t.broadcast_to(&[k, self.cfg.latent_dim])?;

        let g_vec: Vec<f32> = match goal_embed {
            Some(g) if g.len() == self.cfg.goal_dim => g.to_vec(),
            Some(g) => {
                return Err(Error::shape(format!("goal_embed len {} != cfg.goal_dim {}", g.len(), self.cfg.goal_dim)));
            }
            None => vec![0.0f32; self.cfg.goal_dim],
        };
        let g_t = Tensor::<B>::from_f32(&g_vec, &[1, self.cfg.goal_dim])?.broadcast_to(&[k, self.cfg.goal_dim])?;

        let a_emb = self.encode_action(&op_ids, &cont)?;
        let z_next = self.predict_next(&z_batch, &a_emb)?;
        let causal_logits = self.predict_causal(&z_batch, &a_emb, &z_next)?;
        let next_vals = self.predict_value(&z_next)?;
        let policy_logits = self.predict_policy(&z_batch, &a_emb, &g_t)?;
        B::eval(&[causal_logits.inner(), next_vals.inner(), policy_logits.inner()])?;

        let c_host = causal_logits.to_vec_f32()?;
        let v_host = next_vals.to_vec_f32()?;
        let p_host = policy_logits.to_vec_f32()?;

        let max_p = p_host.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = p_host.iter().map(|&x| (x - max_p).exp()).collect();
        let sum_exp = exps.iter().sum::<f32>().max(1e-12);
        let probs: Vec<f32> = exps.iter().map(|&e| e / sum_exp).collect();
        let policy_entropy = if k <= 1 {
            0.0
        } else {
            probs.iter().map(|&p| if p > 1e-12 { -p * p.ln() } else { 0.0 }).sum::<f32>().max(0.0)
        };

        let mut scored = Vec::with_capacity(k);
        for (i, cand) in candidates.iter().enumerate() {
            let c_logit = c_host[i];
            let c_prob = sigmoid_f32(c_logit);
            let p_logit = p_host[i];
            let p_prob = probs[i];
            let place_norm = v_host[3 * i];
            let combat_logit = v_host[3 * i + 1];
            let combat_prob = sigmoid_f32(combat_logit);
            let hp_delta = v_host[3 * i + 2];
            let next_value = ValueEstimate {
                expected_placement_norm: place_norm,
                combat_win_logit: combat_logit,
                combat_win_prob: combat_prob,
                expected_hp_delta: hp_delta,
            };
            let predicted_placement = next_value.expected_placement();

            let total = weights.value_placement * place_norm
                + weights.value_combat * combat_prob
                + weights.value_hp_delta * hp_delta
                + weights.causal_prob * c_prob
                + weights.fast_policy * p_logit;

            scored.push(CandidateScore {
                candidate_index: i,
                label: if cand.label.is_empty() { cand.op.clone() } else { cand.label.clone() },
                op: cand.op.clone(),
                total_score: total,
                state_changed_logit: c_logit,
                state_changed_prob: c_prob,
                causal_prob: c_prob,
                predicted_placement,
                combat_win_prob: combat_prob,
                expected_hp_delta: hp_delta,
                fast_policy_logit: p_logit,
                fast_policy_prob: p_prob,
                fast_policy_entropy: policy_entropy,
                next_value,
            });
        }
        scored.sort_by(|a, b| b.total_score.total_cmp(&a.total_score));
        Ok(scored)
    }

    pub fn save_checkpoint(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let cfg_json = serde_json::to_string_pretty(&self.cfg)
            .map_err(|e| Error::invalid(format!("serialize jepa_config.json: {e}")))?;
        std::fs::write(dir.join("jepa_config.json"), cfg_json)?;

        let mut named = Vec::new();
        self.online.collect_params(&mut named);
        self.ema_encoder.collect_params("ema.encoder", &mut named);
        let mut tensors = Vec::with_capacity(named.len());
        for (name, t) in named {
            tensors.push((name, t.shape(), t.to_vec_f32()?));
        }
        write_f32_safetensors(&dir.join("jepa_weights.safetensors"), &tensors)
    }

    pub fn load_checkpoint(dir: &Path) -> Result<Self> {
        let cfg_bytes = std::fs::read(dir.join("jepa_config.json"))?;
        let cfg: JepaConfig =
            serde_json::from_slice(&cfg_bytes).map_err(|e| Error::weights(format!("jepa_config.json: {e}")))?;
        let st_path = dir.join("jepa_weights.safetensors");
        let bytes = std::fs::read(&st_path)?;
        let st = safetensors::SafeTensors::deserialize(&bytes)
            .map_err(|e| Error::weights(format!("{}: {e}", st_path.display())))?;
        let mut map = BTreeMap::new();
        for name in st.names() {
            let v = st.tensor(name).map_err(|e| Error::weights(format!("{name}: {e}")))?;
            let dt = DType::from_safetensors(&format!("{:?}", v.dtype()))?;
            let t = Tensor::<B>::from_host(HostData::Raw { dtype: dt, bytes: v.data() }, v.shape())?;
            let t = if dt == DType::F32 { t } else { t.cast(DType::F32)? };
            map.insert(name.to_string(), t);
        }
        let online = JepaOnline::load_from(&cfg, &map)?;
        let ema_encoder = JepaEncoder::load_from("ema.encoder", &cfg, &map)?;
        let model = Self { cfg, online, ema_encoder };
        model.eval_all()?;
        Ok(model)
    }
}
