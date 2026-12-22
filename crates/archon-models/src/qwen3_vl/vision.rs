//! Qwen3-VL vision tower: patch embed + interpolated learned positions +
//! axial-RoPE ViT blocks (per-frame attention) + 2x2 patch merger and
//! DeepStack mergers.

use archon_core::tensor::sdpa;
use archon_core::{AttnMask, Backend, DType, Error, MediaEmbedding, MediaInput, Result, Tensor};
use archon_nn::{Activation, LayerNorm, Linear, Weights, rope_tables};

use super::config::Config;
use super::positions::{pos_embed_taps, vision_rope_angles};

struct Block<B: Backend> {
    norm1: LayerNorm<B>,
    norm2: LayerNorm<B>,
    qkv: Linear<B>,
    proj: Linear<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
}

struct Merger<B: Backend> {
    norm: LayerNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
    postshuffle: bool,
    width: usize,
}

impl<B: Backend> Merger<B> {
    fn load(vb: &Weights<'_, B>, c: &Config, postshuffle: bool) -> Result<Self> {
        let v = &c.vision;
        let width = v.hidden_size * v.spatial_merge_size * v.spatial_merge_size;
        Ok(Self {
            norm: LayerNorm::load(&vb.pp("norm"), if postshuffle { width } else { v.hidden_size }, 1e-6)?,
            fc1: Linear::load(&vb.pp("linear_fc1"), width, width, true)?,
            fc2: Linear::load(&vb.pp("linear_fc2"), width, v.out_hidden_size, true)?,
            postshuffle,
            width,
        })
    }

    /// `(Np, hidden)` in block order -> `(Np / m^2, out_hidden)`.
    fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        let rows = x.numel() / self.width;
        let x = if self.postshuffle {
            self.norm.forward(&x.reshape(&[rows, self.width])?)?
        } else {
            self.norm.forward(x)?.reshape(&[rows, self.width])?
        };
        self.fc2.forward(&self.fc1.forward(&x)?.gelu_erf()?)
    }
}

pub struct VisionTower<B: Backend> {
    patch: Linear<B>,
    pos_table: Tensor<B>,
    blocks: Vec<Block<B>>,
    merger: Merger<B>,
    deepstack: Vec<(usize, Merger<B>)>,
    act: Activation,
    heads: usize,
    head_dim: usize,
    patch_dim: usize,
    side: usize,
    merge: usize,
    rope_theta: f64,
    dtype: DType,
}

impl<B: Backend> VisionTower<B> {
    pub fn load(vb: &Weights<'_, B>, c: &Config) -> Result<Self> {
        let v = &c.vision;
        let hs = v.hidden_size;
        let patch_dim = v.in_channels * v.temporal_patch_size * v.patch_size * v.patch_size;
        let pe = vb.pp("patch_embed.proj");
        let conv = pe.get("weight", &[hs, v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size])?;
        let patch = Linear::new(conv.reshape(&[hs, patch_dim])?, Some(pe.get("bias", &[hs])?));
        let blocks = (0..v.depth)
            .map(|i| {
                let b = vb.pp("blocks").pp(i);
                Ok(Block {
                    norm1: LayerNorm::load(&b.pp("norm1"), hs, 1e-6)?,
                    norm2: LayerNorm::load(&b.pp("norm2"), hs, 1e-6)?,
                    qkv: Linear::load(&b.pp("attn.qkv"), hs, 3 * hs, true)?,
                    proj: Linear::load(&b.pp("attn.proj"), hs, hs, true)?,
                    fc1: Linear::load(&b.pp("mlp.linear_fc1"), hs, v.intermediate_size, true)?,
                    fc2: Linear::load(&b.pp("mlp.linear_fc2"), v.intermediate_size, hs, true)?,
                })
            })
            .collect::<Result<_>>()?;
        let deepstack = v
            .deepstack_visual_indexes
            .iter()
            .enumerate()
            .map(|(k, &layer)| Ok((layer, Merger::load(&vb.pp("deepstack_merger_list").pp(k), c, true)?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            patch,
            // HF resamples the table in f32 and casts the sum to the compute dtype.
            pos_table: vb.get("pos_embed.weight", &[v.num_position_embeddings, hs])?.cast(DType::F32)?,
            blocks,
            merger: Merger::load(&vb.pp("merger"), c, false)?,
            deepstack,
            act: Activation::from_hf(&v.hidden_act)?,
            heads: v.num_heads,
            head_dim: c.vision_head_dim,
            patch_dim,
            side: (v.num_position_embeddings as f64).sqrt() as usize,
            merge: v.spatial_merge_size,
            rope_theta: c.vision_rope_theta,
            dtype: vb.dtype(),
        })
    }

    /// Encode a batch of images/videos in one packed pass.
    pub fn forward(&self, inputs: &[&MediaInput]) -> Result<Vec<MediaEmbedding<B>>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let mut pixels = Vec::new();
        let (mut taps, mut weights, mut angles) = (Vec::new(), Vec::new(), Vec::new());
        let mut cu = vec![0usize];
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
            if h % self.merge != 0 || w % self.merge != 0 {
                return Err(Error::invalid(format!("grid {:?} not divisible by merge {}", inp.meta.grid, self.merge)));
            }
            pixels.extend_from_slice(&inp.data.data);
            let (i, wt) = pos_embed_taps(inp.meta.grid, self.side, self.merge);
            taps.extend(i);
            weights.extend(wt);
            angles.extend(vision_rope_angles(inp.meta.grid, self.merge, self.head_dim, self.rope_theta));
            for _ in 0..t {
                cu.push(cu.last().unwrap() + h * w);
            }
        }
        let np = *cu.last().unwrap();
        let x = Tensor::<B>::from_f32(&pixels, &[np, self.patch_dim])?.cast(self.dtype)?;
        let mut x = self.patch.forward(&x)?;

        let taps = Tensor::<B>::from_u32(&taps, &[np, 4])?;
        let weights = Tensor::<B>::from_f32(&weights, &[np, 4, 1])?;
        let pos = self.pos_table.gather(&taps)?.mul(&weights)?.sum(1, false)?;
        x = x.add(&pos.cast(self.dtype)?)?;

        let (cos, sin) = rope_tables::<B>(&angles, np, self.head_dim / 2, DType::F32)?;
        let (cos, sin) = (cos.reshape(&[np, 1, self.head_dim])?, sin.reshape(&[np, 1, self.head_dim])?);

        let mut taps_out = Vec::with_capacity(self.deepstack.len());
        for (i, blk) in self.blocks.iter().enumerate() {
            x = x.add(&self.attention(blk, &x, &cos, &sin, &cu)?)?;
            let h = blk.norm2.forward(&x)?;
            x = x.add(&blk.fc2.forward(&self.act.apply(&blk.fc1.forward(&h)?)?)?)?;
            for (layer, merger) in &self.deepstack {
                if *layer == i {
                    taps_out.push(merger.forward(&x)?);
                }
            }
        }
        let merged = self.merger.forward(&x)?;

        let m2 = self.merge * self.merge;
        let mut out = Vec::with_capacity(inputs.len());
        let mut row = 0;
        for inp in inputs {
            let n = inp.meta.grid.iter().product::<usize>() / m2;
            out.push(MediaEmbedding {
                embeds: merged.slice(0, row, row + n)?,
                extra: taps_out.iter().map(|t| t.slice(0, row, row + n)).collect::<Result<_>>()?,
            });
            row += n;
        }
        Ok(out)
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
        let qkv = blk.qkv.forward(&blk.norm1.forward(x)?)?.reshape(&[np, 3, hh, d])?;
        let part = |i: usize, rope: bool| -> Result<Tensor<B>> {
            let mut t = qkv.slice(1, i, i + 1)?.reshape(&[np, hh, d])?;
            if rope {
                // HF applies the vision rotary in f32.
                t = t.cast(DType::F32)?.rope(cos, sin)?.cast(self.dtype)?;
            }
            t.permute(&[1, 0, 2])?.reshape(&[1, hh, np, d])
        };
        let (q, k, v) = (part(0, true)?, part(1, true)?, part(2, false)?);
        let o = sdpa(&q, &k, &v, (d as f32).powf(-0.5), AttnMask::Segments(cu))?;
        let o = o.reshape(&[hh, np, d])?.permute(&[1, 0, 2])?.reshape(&[np, hh * d])?;
        blk.proj.forward(&o)
    }
}
