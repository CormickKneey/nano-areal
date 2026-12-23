//! Qwen2.5-Omni vision tower (HF `Qwen2_5OmniVisionEncoder`, the
//! Qwen2.5-VL ViT): bias-free conv3d patch embed, axial 2D rotary, blocks of
//! RMSNorm + q/k/v attention + SwiGLU MLP (all biased) that attend within
//! `window_size` windows except the `fullatt_block_indexes` blocks (whole
//! frame), and a 2x2 patch merger (RMSNorm + GELU MLP).
//!
//! HF permutes the patches into window order before the blocks
//! (`get_vision_window_index`) and back after the merger; the permutation is
//! applied here to the host pixels and rotary angles, so window and frame
//! attention are both plain segment masks.

use archon_core::tensor::sdpa;
use archon_core::{AttnMask, Backend, DType, Error, MediaEmbedding, MediaInput, Result, Tensor};
use archon_nn::{Activation, FusedLinear, Linear, RmsNorm, Weights, rope_tables};

use super::config::Config;
use super::positions::{vision_rope_angles, window_index};

struct Block<B: Backend> {
    norm1: RmsNorm<B>,
    norm2: RmsNorm<B>,
    qkv: FusedLinear<B>,
    proj: Linear<B>,
    gate_up: FusedLinear<B>,
    down: Linear<B>,
    full: bool,
}

pub struct VisionTower<B: Backend> {
    patch: Linear<B>,
    blocks: Vec<Block<B>>,
    ln_q: RmsNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
    act: Activation,
    heads: usize,
    head_dim: usize,
    patch_dim: usize,
    merge: usize,
    /// Merged tokens per window side (`window_size / merge / patch`).
    window: usize,
    rope_theta: f64,
    dtype: DType,
}

impl<B: Backend> VisionTower<B> {
    pub fn load(vb: &Weights<'_, B>, c: &Config) -> Result<Self> {
        let v = &c.vision;
        let hs = v.hidden_size;
        let patch_dim = v.in_channels * v.temporal_patch_size * v.patch_size * v.patch_size;
        let conv =
            vb.get("patch_embed.proj.weight", &[hs, v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size])?;
        let blocks = (0..v.depth)
            .map(|i| {
                let b = vb.pp("blocks").pp(i);
                let (a, m) = (b.pp("attn"), b.pp("mlp"));
                Ok(Block {
                    norm1: RmsNorm::load(&b.pp("norm1"), hs, 1e-6)?,
                    norm2: RmsNorm::load(&b.pp("norm2"), hs, 1e-6)?,
                    qkv: FusedLinear::new(vec![
                        Linear::load(&a.pp("q"), hs, hs, true)?,
                        Linear::load(&a.pp("k"), hs, hs, true)?,
                        Linear::load(&a.pp("v"), hs, hs, true)?,
                    ])?,
                    proj: Linear::load(&a.pp("proj"), hs, hs, true)?,
                    gate_up: FusedLinear::new(vec![
                        Linear::load(&m.pp("gate_proj"), hs, v.intermediate_size, true)?,
                        Linear::load(&m.pp("up_proj"), hs, v.intermediate_size, true)?,
                    ])?,
                    down: Linear::load(&m.pp("down_proj"), v.intermediate_size, hs, true)?,
                    full: v.fullatt_block_indexes.contains(&i),
                })
            })
            .collect::<Result<_>>()?;
        let width = hs * v.spatial_merge_size * v.spatial_merge_size;
        let merger = vb.pp("merger");
        Ok(Self {
            patch: Linear::new(conv.reshape(&[hs, patch_dim])?, None),
            blocks,
            ln_q: RmsNorm::load(&merger.pp("ln_q"), hs, 1e-6)?,
            fc1: Linear::load(&merger.pp("mlp.0"), width, width, true)?,
            fc2: Linear::load(&merger.pp("mlp.2"), width, v.out_hidden_size, true)?,
            act: Activation::from_hf(&v.hidden_act)?,
            heads: v.num_heads,
            head_dim: c.vision_head_dim,
            patch_dim,
            merge: v.spatial_merge_size,
            window: v.window_size / v.spatial_merge_size / v.patch_size,
            rope_theta: c.vision_rope_theta,
            dtype: vb.dtype(),
        })
    }

    /// Encode a batch of images/videos in one packed pass.
    pub fn forward(&self, inputs: &[&MediaInput]) -> Result<Vec<MediaEmbedding<B>>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let m2 = self.merge * self.merge;
        let half = self.head_dim / 2;
        // Patch rows / rope rows / merged rows in window order.
        let (mut pixels, mut angles, mut order) = (Vec::new(), Vec::new(), Vec::new());
        let (mut cu_frame, mut cu_window) = (vec![0usize], vec![0usize]);
        for inp in inputs {
            let [t, h, w] = inp.meta.grid;
            if inp.data.shape != [t * h * w, self.patch_dim] {
                return Err(Error::shape(format!(
                    "media grid {:?} needs patches ({}, {}), got {:?}",
                    inp.meta.grid,
                    t * h * w,
                    self.patch_dim,
                    inp.data.shape
                )));
            }
            if !h.is_multiple_of(self.merge) || !w.is_multiple_of(self.merge) {
                return Err(Error::invalid(format!("grid {:?} not divisible by merge {}", inp.meta.grid, self.merge)));
            }
            let rope = vision_rope_angles(inp.meta.grid, self.merge, self.head_dim, self.rope_theta);
            let (index, sizes) = window_index(inp.meta.grid, self.merge, self.window);
            let base = order.len();
            for &mi in &index {
                for r in mi * m2..(mi + 1) * m2 {
                    pixels.extend_from_slice(&inp.data.data[r * self.patch_dim..(r + 1) * self.patch_dim]);
                    angles.extend_from_slice(&rope[r * half..(r + 1) * half]);
                }
                order.push(base + mi);
            }
            for s in sizes {
                cu_window.push(cu_window.last().unwrap() + s * m2);
            }
            for _ in 0..t {
                cu_frame.push(cu_frame.last().unwrap() + h * w);
            }
        }
        let np = *cu_frame.last().unwrap();
        let x = Tensor::<B>::from_f32(&pixels, &[np, self.patch_dim])?.cast(self.dtype)?;
        let mut x = self.patch.forward(&x)?;
        let (cos, sin) = rope_tables::<B>(&angles, np, half, DType::F32)?;
        let (cos, sin) = (cos.reshape(&[np, 1, self.head_dim])?, sin.reshape(&[np, 1, self.head_dim])?);

        for blk in &self.blocks {
            let cu = if blk.full { &cu_frame } else { &cu_window };
            x = x.add(&self.attention(blk, &x, &cos, &sin, cu)?)?;
            let gu = blk.gate_up.forward(&blk.norm2.forward(&x)?)?;
            x = x.add(&blk.down.forward(&self.act.glu(&gu[0], &gu[1])?)?)?;
        }
        let rows = np / m2;
        let merged = self.ln_q.forward(&x)?.reshape(&[rows, self.hidden() * m2])?;
        let merged = self.fc2.forward(&self.fc1.forward(&merged)?.gelu_erf()?)?;

        // Back to raster (merge-block) order: `merged[argsort(order)]`.
        let mut inverse = vec![0i32; rows];
        for (i, &o) in order.iter().enumerate() {
            inverse[o] = i as i32;
        }
        let merged = merged.gather(&Tensor::from_i32(&inverse, &[rows])?)?;
        let mut out = Vec::with_capacity(inputs.len());
        let mut row = 0;
        for inp in inputs {
            let n = inp.meta.grid.iter().product::<usize>() / m2;
            out.push(MediaEmbedding { embeds: merged.slice(0, row, row + n)?, extra: vec![] });
            row += n;
        }
        Ok(out)
    }

    fn hidden(&self) -> usize {
        self.heads * self.head_dim
    }

    fn attention(
        &self,
        blk: &Block<B>,
        x: &Tensor<B>,
        cos: &Tensor<B>,
        sin: &Tensor<B>,
        cu: &[usize],
    ) -> Result<Tensor<B>> {
        let (np, hh, d) = (x.dim(0)?, self.heads, self.head_dim);
        let qkv = blk.qkv.forward(&blk.norm1.forward(x)?)?;
        let part = |i: usize, rope: bool| -> Result<Tensor<B>> {
            let mut t = qkv[i].reshape(&[np, hh, d])?;
            if rope {
                // f32 tables: HF applies the vision rotary in f32.
                t = t.rope(cos, sin)?;
            }
            t.permute(&[1, 0, 2])?.reshape(&[1, hh, np, d])
        };
        let (q, k, v) = (part(0, true)?, part(1, true)?, part(2, false)?);
        let o = sdpa(&q, &k, &v, (d as f32).powf(-0.5), AttnMask::Segments(cu))?;
        let o = o.reshape(&[hh, np, d])?.permute(&[1, 0, 2])?.reshape(&[np, hh * d])?;
        blk.proj.forward(&o)
    }
}
