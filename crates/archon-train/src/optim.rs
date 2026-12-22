//! AdamW with PyTorch semantics (decoupled weight decay, bias correction)
//! and global-norm gradient clipping (`clip_grad_norm_`). State is f32 on
//! the device.

use archon_core::{Backend, DType, Error, Result, Tensor};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdamWConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    /// Clip the global gradient norm to this value (`None`: no clipping).
    pub max_grad_norm: Option<f64>,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self { lr: 1e-5, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01, max_grad_norm: Some(1.0) }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OptimStats {
    /// Global L2 norm of the gradients before clipping.
    pub grad_norm: f64,
    /// Factor the gradients were multiplied by (1 = not clipped).
    pub clip_scale: f64,
    pub step: u64,
}

pub struct AdamW<B: Backend> {
    cfg: AdamWConfig,
    step: u64,
    /// `(m, v)` per parameter (allocated on its first gradient).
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

    /// Global L2 norm of `grads` (one device readback).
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

    /// One update of `params` (f32) with `grads` (same order; `None` skips
    /// the parameter entirely, as PyTorch does for `grad is None`).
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

#[cfg(test)]
mod tests {
    use super::*;
    use archon_reference::Reference;

    /// Hand-computed PyTorch AdamW trajectory for one scalar.
    #[test]
    fn matches_pytorch_adamw() {
        let cfg = AdamWConfig { lr: 0.1, max_grad_norm: None, ..Default::default() };
        let mut opt = AdamW::<Reference>::new(cfg.clone(), 1);
        let mut p = vec![Tensor::<Reference>::from_f32(&[1.0], &[1]).unwrap()];
        let (mut x, mut m, mut v) = (1.0f64, 0.0f64, 0.0f64);
        for (t, g) in [0.5f64, -0.25, 1.0].into_iter().enumerate() {
            opt.step(&mut p, &[Some(Tensor::from_f32(&[g as f32], &[1]).unwrap())]).unwrap();
            let t = t as i32 + 1;
            x *= 1.0 - cfg.lr * cfg.weight_decay;
            m = 0.9 * m + 0.1 * g;
            v = 0.999 * v + 0.001 * g * g;
            let denom = v.sqrt() / (1.0 - 0.999f64.powi(t)).sqrt() + cfg.eps;
            x -= cfg.lr / (1.0 - 0.9f64.powi(t)) * m / denom;
            let got = f64::from(p[0].to_vec_f32().unwrap()[0]);
            assert!((got - x).abs() < 1e-6, "step {t}: {got} vs {x}");
        }
    }

    #[test]
    fn clips_the_global_norm_and_skips_missing_grads() {
        let cfg = AdamWConfig { lr: 0.1, weight_decay: 0.0, max_grad_norm: Some(1.0), ..Default::default() };
        let mut opt = AdamW::<Reference>::new(cfg, 2);
        let mut p = vec![Tensor::from_f32(&[0.0, 0.0], &[2]).unwrap(), Tensor::from_f32(&[7.0], &[1]).unwrap()];
        let g = Tensor::from_f32(&[3.0, 4.0], &[2]).unwrap();
        let s = opt.step(&mut p, &[Some(g), None]).unwrap();
        assert!((s.grad_norm - 5.0).abs() < 1e-6);
        assert!((s.clip_scale - 1.0 / (5.0 + 1e-6)).abs() < 1e-9);
        // First Adam step moves each coordinate by ~lr in the gradient's sign.
        let x = p[0].to_vec_f32().unwrap();
        assert!(x.iter().all(|&v| (v + 0.1).abs() < 1e-4), "{x:?}");
        assert_eq!(p[1].to_vec_f32().unwrap(), vec![7.0]);
        let nan = Tensor::from_f32(&[f32::NAN, 0.0], &[2]).unwrap();
        assert!(opt.step(&mut p, &[Some(nan), None]).is_err());
    }
}
