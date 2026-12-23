//! Qwen2.5-Omni audio tower (HF `Qwen2_5OmniAudioEncoder`, a Whisper
//! encoder run on fixed chunks): each clip's mel frames are cut into chunks
//! of `2 * n_window` frames (the last one shorter); per chunk, conv1 (k3) +
//! GELU, conv2 (k3, stride 2) + GELU, and sinusoidal positions restarting at
//! 0; the encoder layers attend within a chunk only; then per clip a stride-2
//! average pool, `ln_post` and the projection to the LM width.
//!
//! HF pads the chunks to one batch and masks; here the convolutions run on
//! the concatenated valid frames (host im2col for conv1, a gather over a
//! zero row for conv2), which is the same zero padding at chunk edges.

use archon_core::tensor::sdpa;
use archon_core::{AttnMask, Backend, DType, Error, MediaEmbedding, MediaInput, Result, Tensor};
use archon_nn::{Activation, LayerNorm, Linear, Weights};

use super::config::{Config, audio_tokens};

struct Layer<B: Backend> {
    attn_norm: LayerNorm<B>,
    q: Linear<B>,
    k: Linear<B>,
    v: Linear<B>,
    out: Linear<B>,
    ffn_norm: LayerNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
}

pub struct AudioTower<B: Backend> {
    /// conv1 as a linear over `(mel, 3)`-ordered im2col rows.
    conv1: Linear<B>,
    /// conv2 as a linear over `(3, d_model)`-ordered gathered rows.
    conv2: Linear<B>,
    layers: Vec<Layer<B>>,
    ln_post: LayerNorm<B>,
    proj: Linear<B>,
    act: Activation,
    /// Sinusoidal table `(max_source_positions, d_model)`, f32 host.
    positions: Vec<f32>,
    mel: usize,
    d: usize,
    heads: usize,
    chunk: usize,
    max_positions: usize,
    dtype: DType,
}

/// HF `SinusoidsPositionEmbedding(length, channels)`, computed in f32 like
/// the torch buffer: `[sin(p * inv), cos(p * inv)]`,
/// `inv_i = exp(-ln(10000) / (channels/2 - 1) * i)`.
fn sinusoids(length: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let inc = (10000f64.ln() / (half - 1) as f64) as f32;
    let inv: Vec<f32> = (0..half).map(|i| (-inc * i as f32).exp()).collect();
    let mut out = Vec::with_capacity(length * channels);
    for p in 0..length {
        let a: Vec<f32> = inv.iter().map(|f| p as f32 * f).collect();
        out.extend(a.iter().map(|x| x.sin()));
        out.extend(a.iter().map(|x| x.cos()));
    }
    out
}

/// Conv output length of a `len`-frame chunk (k3, stride 2, pad 1).
fn conv2_len(len: usize) -> usize {
    (len - 1) / 2 + 1
}

impl<B: Backend> AudioTower<B> {
    pub fn load(vb: &Weights<'_, B>, c: &Config) -> Result<Self> {
        let a = &c.audio;
        let (d, mel, f) = (a.d_model, a.num_mel_bins, a.encoder_ffn_dim);
        let c1 = vb.pp("conv1");
        let conv1 = Linear::new(c1.get("weight", &[d, mel, 3])?.reshape(&[d, mel * 3])?, Some(c1.get("bias", &[d])?));
        let c2 = vb.pp("conv2");
        let w2 = c2.get("weight", &[d, d, 3])?.permute(&[0, 2, 1])?.reshape(&[d, 3 * d])?;
        let conv2 = Linear::new(w2, Some(c2.get("bias", &[d])?));
        let layers = (0..a.encoder_layers)
            .map(|i| {
                let l = vb.pp("layers").pp(i);
                let s = l.pp("self_attn");
                Ok(Layer {
                    attn_norm: LayerNorm::load(&l.pp("self_attn_layer_norm"), d, 1e-5)?,
                    q: Linear::load(&s.pp("q_proj"), d, d, true)?,
                    k: Linear::load(&s.pp("k_proj"), d, d, false)?,
                    v: Linear::load(&s.pp("v_proj"), d, d, true)?,
                    out: Linear::load(&s.pp("out_proj"), d, d, true)?,
                    ffn_norm: LayerNorm::load(&l.pp("final_layer_norm"), d, 1e-5)?,
                    fc1: Linear::load(&l.pp("fc1"), d, f, true)?,
                    fc2: Linear::load(&l.pp("fc2"), f, d, true)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            conv1,
            conv2,
            layers,
            ln_post: LayerNorm::load(&vb.pp("ln_post"), d, 1e-5)?,
            proj: Linear::load(&vb.pp("proj"), d, a.output_dim, true)?,
            act: Activation::from_hf(&a.activation_function)?,
            positions: sinusoids(a.max_source_positions, d),
            mel,
            d,
            heads: a.encoder_attention_heads,
            chunk: 2 * a.n_window,
            max_positions: a.max_source_positions,
            dtype: vb.dtype(),
        })
    }

    /// Encode a batch of clips (`data (mel, frames)`, grid `[frames, 1, 1]`)
    /// in one packed pass.
    pub fn forward(&self, inputs: &[&MediaInput]) -> Result<Vec<MediaEmbedding<B>>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let (mel, d) = (self.mel, self.d);
        // conv1 im2col rows, conv2 gather indices (0 = zero row), positions.
        let (mut cols, mut taps, mut pos) = (Vec::new(), Vec::new(), Vec::new());
        // Encoder segments (per chunk) and per-clip conv2 row counts.
        let (mut cu, mut clip_rows) = (vec![0usize], Vec::with_capacity(inputs.len()));
        let mut conv1_rows = 0usize;
        for inp in inputs {
            let frames = inp.meta.grid[0];
            if inp.meta.grid[1..] != [1, 1] || inp.data.shape != [mel, frames] || audio_tokens(frames) == 0 {
                return Err(Error::shape(format!(
                    "audio grid {:?} with features {:?} (expected ({mel}, frames >= 3))",
                    inp.meta.grid, inp.data.shape
                )));
            }
            let feat = &inp.data.data;
            let mut rows = 0;
            for start in (0..frames).step_by(self.chunk) {
                let len = self.chunk.min(frames - start);
                for t in 0..len {
                    for c in 0..mel {
                        for k in 0..3 {
                            let src = (t + k).checked_sub(1).filter(|&s| s < len);
                            cols.push(src.map_or(0.0, |s| feat[c * frames + start + s]));
                        }
                    }
                }
                let lo = conv2_len(len);
                if lo > self.max_positions {
                    return Err(Error::invalid(format!("audio chunk of {lo} positions > {}", self.max_positions)));
                }
                for j in 0..lo {
                    for k in 0..3 {
                        let src = (2 * j + k).checked_sub(1).filter(|&s| s < len);
                        taps.push(src.map_or(0, |s| (conv1_rows + s + 1) as i32));
                    }
                }
                pos.extend_from_slice(&self.positions[..lo * d]);
                conv1_rows += len;
                rows += lo;
                cu.push(cu.last().unwrap() + lo);
            }
            clip_rows.push(rows);
        }
        let n = *cu.last().unwrap();
        #[cfg(feature = "flaws")]
        if crate::flaws::flaw() == crate::flaws::ModelFlaw::OmniAudioFullAttention {
            cu = std::iter::once(0)
                .chain(clip_rows.iter().scan(0, |s, r| {
                    *s += r;
                    Some(*s)
                }))
                .collect();
        }
        let x = Tensor::<B>::from_f32(&cols, &[conv1_rows, mel * 3])?.cast(self.dtype)?;
        let y = self.conv1.forward(&x)?.gelu_erf()?;
        let y = Tensor::concat(&[&Tensor::zeros(&[1, d], self.dtype)?, &y], 0)?;
        let y = y.gather(&Tensor::from_i32(&taps, &[n * 3])?)?.reshape(&[n, 3 * d])?;
        let pos = Tensor::<B>::from_f32(&pos, &[n, d])?.cast(self.dtype)?;
        let mut x = self.conv2.forward(&y)?.gelu_erf()?.add(&pos)?;

        for layer in &self.layers {
            x = x.add(&self.attention(layer, &layer.attn_norm.forward(&x)?, &cu)?)?;
            let h = layer.ffn_norm.forward(&x)?;
            x = x.add(&layer.fc2.forward(&self.act.apply(&layer.fc1.forward(&h)?)?)?)?;
        }

        // AvgPool1d(2, 2) per clip: mean of rows (2k, 2k + 1).
        let (mut even, mut odd, mut counts) = (Vec::new(), Vec::new(), Vec::new());
        let mut off = 0;
        for rows in clip_rows {
            let k = (rows - 2) / 2 + 1;
            even.extend((0..k).map(|i| (off + 2 * i) as i32));
            odd.extend((0..k).map(|i| (off + 2 * i + 1) as i32));
            counts.push(k);
            off += rows;
        }
        let total = even.len();
        let pooled = x
            .gather(&Tensor::from_i32(&even, &[total])?)?
            .add(&x.gather(&Tensor::from_i32(&odd, &[total])?)?)?
            .mul_scalar(0.5)?;
        let out = self.proj.forward(&self.ln_post.forward(&pooled)?)?;
        let mut at = 0;
        counts
            .into_iter()
            .map(|k| {
                at += k;
                Ok(MediaEmbedding { embeds: out.slice(0, at - k, at)?, extra: vec![] })
            })
            .collect()
    }

    fn attention(&self, layer: &Layer<B>, h: &Tensor<B>, cu: &[usize]) -> Result<Tensor<B>> {
        let (n, hh) = (h.dim(0)?, self.heads);
        let d = self.d / hh;
        let split = |t: Tensor<B>| t.reshape(&[n, hh, d])?.permute(&[1, 0, 2])?.reshape(&[1, hh, n, d]);
        let (q, k, v) = (split(layer.q.forward(h)?)?, split(layer.k.forward(h)?)?, split(layer.v.forward(h)?)?);
        let o = sdpa(&q, &k, &v, (d as f32).powf(-0.5), AttnMask::Segments(cu))?;
        layer.out.forward(&o.reshape(&[hh, n, d])?.permute(&[1, 0, 2])?.reshape(&[n, self.d])?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinusoids_layout() {
        let t = sinusoids(3, 8);
        // Position 0: sin = 0, cos = 1.
        assert_eq!(&t[..8], &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        // The first frequency is 1 rad per position.
        assert!((t[16] - 2f32.sin()).abs() < 1e-7 && (t[20] - 2f32.cos()).abs() < 1e-7);
    }
}
