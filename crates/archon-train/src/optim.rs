use std::path::Path;

use archon_core::{Backend, DType, Error, HostData, Result, Tensor};
use serde::{Deserialize, Serialize};

use crate::lora::write_safetensors;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdamWConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub max_grad_norm: Option<f64>,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self { lr: 1e-5, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01, max_grad_norm: Some(1.0) }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OptimStats {
    pub grad_norm: f64,
    pub clip_scale: f64,
    pub step: u64,
}

#[derive(Clone)]
pub struct AdamW<B: Backend> {
    cfg: AdamWConfig,
    step: u64,
    state: Vec<Option<(Tensor<B>, Tensor<B>)>>,
}

impl<B: Backend> AdamW<B> {
    pub fn new(cfg: AdamWConfig, num_params: usize) -> Self {
        Self { cfg, step: 0, state: (0..num_params).map(|_| None).collect() }
    }

    pub fn config(&self) -> &AdamWConfig {
        &self.cfg
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.cfg.lr = lr;
    }

    pub fn steps(&self) -> u64 {
        self.step
    }

    pub fn set_steps(&mut self, step: u64) {
        self.step = step;
    }

    pub fn has_state(&self) -> bool {
        self.state.iter().any(Option::is_some)
    }

    pub fn save_state(&self, path: &Path) -> Result<()> {
        let mut tensors = Vec::new();
        for (i, st) in self.state.iter().enumerate() {
            if let Some((m, v)) = st {
                tensors.push((format!("m.{i:06}"), m.shape(), m.to_vec_f32()?));
                tensors.push((format!("v.{i:06}"), v.shape(), v.to_vec_f32()?));
            }
        }
        write_safetensors(path, &tensors)
    }

    pub fn load_state(&mut self, path: &Path, step: u64) -> Result<()> {
        let bytes = std::fs::read(path)?;
        let st = safetensors::SafeTensors::deserialize(&bytes)
            .map_err(|e| Error::weights(format!("{}: {e}", path.display())))?;
        let load = |key: &str| -> Result<Option<Tensor<B>>> {
            let Ok(v) = st.tensor(key) else { return Ok(None) };
            let dt = DType::from_safetensors(&format!("{:?}", v.dtype()))?;
            let t = Tensor::<B>::from_host(HostData::Raw { dtype: dt, bytes: v.data() }, v.shape())?;
            Ok(Some(if dt == DType::F32 { t } else { t.cast(DType::F32)? }))
        };
        let mut loaded = Vec::with_capacity(self.state.len());
        let mut used = 0usize;
        for i in 0..self.state.len() {
            let mk = format!("m.{i:06}");
            let vk = format!("v.{i:06}");
            match (load(&mk)?, load(&vk)?) {
                (Some(m), Some(v)) => {
                    used += 2;
                    loaded.push(Some((m, v)));
                }
                (None, None) => loaded.push(None),
                _ => {
                    return Err(Error::weights(format!("{}: mismatched moment tensors for param {i}", path.display())));
                }
            }
        }
        if used != st.len() {
            return Err(Error::weights(format!(
                "{}: has {} tensors, {used} match {} parameters",
                path.display(),
                st.len(),
                self.state.len()
            )));
        }
        self.state = loaded;
        self.step = step;
        Ok(())
    }

    pub fn grad_norm(grads: &[Option<Tensor<B>>]) -> Result<f64> {
        let sums = grads
            .iter()
            .flatten()
            .map(|g| {
                let f = if g.dtype() == DType::F32 { g.clone() } else { g.cast(DType::F32)? };
                f.square()?.reshape(&[g.numel()])?.sum(0, true)
            })
            .collect::<Result<Vec<_>>>()?;
        if sums.is_empty() {
            return Ok(0.0);
        }
        let all = Tensor::concat(&sums.iter().collect::<Vec<_>>(), 0)?;
        Ok(all.to_vec_f32()?.iter().map(|&x| f64::from(x)).sum::<f64>().sqrt())
    }

    pub fn step(&mut self, params: &mut [Tensor<B>], grads: &[Option<Tensor<B>>]) -> Result<OptimStats> {
        if params.len() != self.state.len() || grads.len() != params.len() {
            return Err(Error::invalid(format!(
                "AdamW for {} params got {} params and {} grads",
                self.state.len(),
                params.len(),
                grads.len()
            )));
        }
        let c = &self.cfg;
        let grad_norm = Self::grad_norm(grads)?;
        if !grad_norm.is_finite() {
            return Err(Error::invalid(format!("non-finite gradient norm {grad_norm}")));
        }
        let clip_scale = match c.max_grad_norm {
            Some(max) => (max / (grad_norm + 1e-6)).min(1.0),
            None => 1.0,
        };
        self.step += 1;
        let t = self.step as i32;
        let (bc1, bc2) = (1.0 - c.beta1.powi(t), 1.0 - c.beta2.powi(t));
        let mut live = Vec::new();
        for ((p, g), st) in params.iter_mut().zip(grads).zip(self.state.iter_mut()) {
            let Some(g) = g else { continue };
            if p.dtype() != DType::F32 || g.shape() != p.shape() {
                return Err(Error::invalid(format!("AdamW param {:?} {} grad {:?}", p.shape(), p.dtype(), g.shape())));
            }
            let mut g = if g.dtype() == DType::F32 { g.clone() } else { g.cast(DType::F32)? };
            if clip_scale < 1.0 {
                g = g.mul_scalar(clip_scale)?;
            }
            let (m, v) = match st.take() {
                Some((m, v)) => (m, v),
                None => (Tensor::zeros(&p.shape(), DType::F32)?, Tensor::zeros(&p.shape(), DType::F32)?),
            };
            let m = m.mul_scalar(c.beta1)?.add(&g.mul_scalar(1.0 - c.beta1)?)?;
            let v = v.mul_scalar(c.beta2)?.add(&g.square()?.mul_scalar(1.0 - c.beta2)?)?;
            let decayed = if c.weight_decay != 0.0 { p.mul_scalar(1.0 - c.lr * c.weight_decay)? } else { p.clone() };
            let denom = v.sqrt()?.mul_scalar(1.0 / bc2.sqrt())?.add_scalar(c.eps)?;
            *p = decayed.sub(&m.div(&denom)?.mul_scalar(c.lr / bc1)?)?;
            live.extend([p.clone(), m.clone(), v.clone()]);
            *st = Some((m, v));
        }
        B::eval(&live.iter().map(Tensor::inner).collect::<Vec<_>>())?;
        Ok(OptimStats { grad_norm, clip_scale, step: self.step })
    }
}
