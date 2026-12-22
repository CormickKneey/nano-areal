//! Qwen3-VL language tower: GQA decoder with q/k RMSNorm, interleaved M-RoPE
//! and DeepStack injection, run as one packed step over many sequences.

use archon_core::tensor::sdpa;
use archon_core::{AttnMask, Backend, DType, Error, KvCache, LogitsRows, Result, SeqChunk, Tensor};
use archon_nn::{Activation, Embedding, Linear, RmsNorm, Weights, rope_tables};

use super::config::Config;
use super::positions::{inv_freq, mrope_angles};

struct Layer<B: Backend> {
    input_norm: RmsNorm<B>,
    post_norm: RmsNorm<B>,
    q: Linear<B>,
    k: Linear<B>,
    v: Linear<B>,
    o: Linear<B>,
    q_norm: RmsNorm<B>,
    k_norm: RmsNorm<B>,
    gate: Linear<B>,
    up: Linear<B>,
    down: Linear<B>,
}

pub struct TextTower<B: Backend> {
    embed: Embedding<B>,
    layers: Vec<Layer<B>>,
    norm: RmsNorm<B>,
    lm_head: Linear<B>,
    act: Activation,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    hidden: usize,
    inv_freq: Vec<f32>,
    mrope_section: [usize; 3],
    dtype: DType,
}

/// Rows of one chunk inside the packed batch.
struct Rows {
    start: usize,
    len: usize,
}

impl<B: Backend> TextTower<B> {
    /// `vb` points at the language model (`model.language_model`), `root` at the checkpoint root.
    pub fn load(vb: &Weights<'_, B>, root: &Weights<'_, B>, c: &Config) -> Result<Self> {
        let t = &c.text;
        let (hs, d) = (t.hidden_size, c.head_dim);
        let eps = t.rms_norm_eps as f32;
        let layers = (0..t.num_hidden_layers)
            .map(|i| {
                let l = vb.pp("layers").pp(i);
                let a = l.pp("self_attn");
                let m = l.pp("mlp");
                Ok(Layer {
                    input_norm: RmsNorm::load(&l.pp("input_layernorm"), hs, eps)?,
                    post_norm: RmsNorm::load(&l.pp("post_attention_layernorm"), hs, eps)?,
                    q: Linear::load(&a.pp("q_proj"), hs, t.num_attention_heads * d, false)?,
                    k: Linear::load(&a.pp("k_proj"), hs, t.num_key_value_heads * d, false)?,
                    v: Linear::load(&a.pp("v_proj"), hs, t.num_key_value_heads * d, false)?,
                    o: Linear::load(&a.pp("o_proj"), t.num_attention_heads * d, hs, false)?,
                    q_norm: RmsNorm::load(&a.pp("q_norm"), d, eps)?,
                    k_norm: RmsNorm::load(&a.pp("k_norm"), d, eps)?,
                    gate: Linear::load(&m.pp("gate_proj"), hs, t.intermediate_size, false)?,
                    up: Linear::load(&m.pp("up_proj"), hs, t.intermediate_size, false)?,
                    down: Linear::load(&m.pp("down_proj"), t.intermediate_size, hs, false)?,
                })
            })
            .collect::<Result<_>>()?;
        let embed = Embedding::load(&vb.pp("embed_tokens"), t.vocab_size, hs)?;
        let lm_head = if c.tie_word_embeddings && !root.contains("lm_head.weight") {
            embed.as_linear()
        } else {
            Linear::load(&root.pp("lm_head"), hs, t.vocab_size, false)?
        };
        Ok(Self {
            embed,
            layers,
            norm: RmsNorm::load(&vb.pp("norm"), hs, eps)?,
            lm_head,
            act: Activation::from_hf(&t.hidden_act)?,
            heads: t.num_attention_heads,
            kv_heads: t.num_key_value_heads,
            head_dim: d,
            hidden: hs,
            inv_freq: inv_freq(d, c.rope_theta),
            mrope_section: c.mrope_section,
            dtype: vb.dtype(),
        })
    }

    /// Token embeddings with placeholder rows replaced by media rows, plus the
    /// per-layer DeepStack addends (`None` when the chunk has no media).
    fn embed_chunk(&self, chunk: &SeqChunk<'_, B>, n_extra: usize) -> Result<(Tensor<B>, Vec<Tensor<B>>)> {
        let n = chunk.tokens.len();
        let mut pieces = Vec::new();
        let mut extra: Vec<Vec<Tensor<B>>> = vec![Vec::new(); n_extra];
        let mut at = 0;
        let text_run =
            |from: usize, to: usize, pieces: &mut Vec<Tensor<B>>, extra: &mut Vec<Vec<Tensor<B>>>| -> Result<()> {
                if from < to {
                    pieces.push(self.embed.forward(&chunk.tokens[from..to])?);
                    for e in extra.iter_mut() {
                        e.push(Tensor::zeros(&[to - from, self.hidden], self.dtype)?);
                    }
                }
                Ok(())
            };
        for span in &chunk.layout.spans {
            if span.start < at || span.start + span.len > n {
                return Err(Error::invalid(format!("media span {span:?} out of order or out of range ({n} tokens)")));
            }
            text_run(at, span.start, &mut pieces, &mut extra)?;
            let media = chunk.media.get(span.media).ok_or_else(|| {
                Error::invalid(format!("span refers to media {} of {}", span.media, chunk.media.len()))
            })?;
            let rows = span.offset..span.offset + span.len;
            if rows.end > media.n_tokens() {
                return Err(Error::invalid(format!("span rows {rows:?} exceed media {} rows", media.n_tokens())));
            }
            if media.extra.len() != n_extra {
                return Err(Error::invalid(format!(
                    "media has {} deepstack features, expected {n_extra}",
                    media.extra.len()
                )));
            }
            pieces.push(media.embeds.slice(0, rows.start, rows.end)?.cast(self.dtype)?);
            for (e, feat) in extra.iter_mut().zip(&media.extra) {
                e.push(feat.slice(0, rows.start, rows.end)?.cast(self.dtype)?);
            }
            at = span.start + span.len;
        }
        text_run(at, n, &mut pieces, &mut extra)?;
        let refs: Vec<&Tensor<B>> = pieces.iter().collect();
        let x = Tensor::concat(&refs, 0)?;
        let extra =
            extra.into_iter().map(|e| Tensor::concat(&e.iter().collect::<Vec<_>>(), 0)).collect::<Result<_>>()?;
        Ok((x, extra))
    }

    pub fn forward(
        &self,
        chunks: &[SeqChunk<'_, B>],
        caches: &mut [&mut dyn KvCache<B>],
        n_deepstack: usize,
    ) -> Result<Vec<Option<Tensor<B>>>> {
        if chunks.len() != caches.len() {
            return Err(Error::invalid(format!("{} chunks but {} caches", chunks.len(), caches.len())));
        }
        let mut rows = Vec::with_capacity(chunks.len());
        let (mut xs, mut ds, mut positions) = (Vec::new(), Vec::new(), Vec::new());
        let any_media = chunks.iter().any(|c| !c.layout.spans.is_empty());
        let mut start = 0;
        for c in chunks {
            let n = c.tokens.len();
            if n == 0 || c.layout.len() != n {
                return Err(Error::invalid(format!("chunk has {n} tokens but layout {}", c.layout.len())));
            }
            let has_media = !c.layout.spans.is_empty();
            let (x, extra) = self.embed_chunk(c, if has_media { n_deepstack } else { 0 })?;
            xs.push(x);
            if any_media {
                ds.push(if has_media {
                    extra
                } else {
                    vec![Tensor::zeros(&[n, self.hidden], self.dtype)?; n_deepstack]
                });
            }
            positions.extend_from_slice(&c.layout.positions);
            rows.push(Rows { start, len: n });
            start += n;
        }
        let total = start;
        let mut x = Tensor::concat(&xs.iter().collect::<Vec<_>>(), 0)?;
        let deepstack: Vec<Tensor<B>> = if any_media {
            (0..n_deepstack)
                .map(|k| Tensor::concat(&ds.iter().map(|d| &d[k]).collect::<Vec<_>>(), 0))
                .collect::<Result<_>>()?
        } else {
            Vec::new()
        };

        let half = self.head_dim / 2;
        let angles = mrope_angles(&positions, &self.inv_freq, self.mrope_section);
        let (cos, sin) = rope_tables::<B>(&angles, total, half, self.dtype)?;
        let (cos, sin) = (cos.reshape(&[total, 1, self.head_dim])?, sin.reshape(&[total, 1, self.head_dim])?);

        for (li, layer) in self.layers.iter().enumerate() {
            let h = layer.input_norm.forward(&x)?;
            let attn = self.attention(li, layer, &h, &cos, &sin, &rows, caches)?;
            x = x.add(&layer.o.forward(&attn)?)?;
            let h = layer.post_norm.forward(&x)?;
            let mlp = layer.down.forward(&self.act.apply(&layer.gate.forward(&h)?)?.mul(&layer.up.forward(&h)?)?)?;
            x = x.add(&mlp)?;
            if let Some(d) = deepstack.get(li) {
                x = x.add(d)?;
            }
        }
        for (cache, r) in caches.iter_mut().zip(&rows) {
            cache.advance(r.len)?;
        }

        let mut picks = Vec::new();
        let mut counts = Vec::with_capacity(chunks.len());
        for (c, r) in chunks.iter().zip(&rows) {
            let (a, b) = match c.logits {
                LogitsRows::All => (r.start, r.start + r.len),
                LogitsRows::Last => (r.start + r.len - 1, r.start + r.len),
                LogitsRows::None => (0, 0),
            };
            if a < b {
                picks.push(x.slice(0, a, b)?);
            }
            counts.push(b - a);
        }
        if picks.is_empty() {
            return Ok(vec![None; chunks.len()]);
        }
        let sel = Tensor::concat(&picks.iter().collect::<Vec<_>>(), 0)?;
        let logits = self.lm_head.forward(&self.norm.forward(&sel)?)?.cast(DType::F32)?;
        let mut at = 0;
        counts
            .into_iter()
            .map(|n| {
                let out = (n > 0).then(|| logits.slice(0, at, at + n)).transpose();
                at += n;
                out
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        li: usize,
        layer: &Layer<B>,
        h: &Tensor<B>,
        cos: &Tensor<B>,
        sin: &Tensor<B>,
        rows: &[Rows],
        caches: &mut [&mut dyn KvCache<B>],
    ) -> Result<Tensor<B>> {
        let (n, d) = (h.dim(0)?, self.head_dim);
        let q = layer.q_norm.forward(&layer.q.forward(h)?.reshape(&[n, self.heads, d])?)?.rope(cos, sin)?;
        let k = layer.k_norm.forward(&layer.k.forward(h)?.reshape(&[n, self.kv_heads, d])?)?.rope(cos, sin)?;
        let v = layer.v.forward(h)?.reshape(&[n, self.kv_heads, d])?;
        let heads_first = |t: &Tensor<B>, r: &Rows, heads: usize| -> Result<Tensor<B>> {
            t.slice(0, r.start, r.start + r.len)?.permute(&[1, 0, 2])?.reshape(&[1, heads, r.len, d])
        };
        let scale = (d as f32).powf(-0.5);
        let mut outs = Vec::with_capacity(rows.len());
        for (r, cache) in rows.iter().zip(caches.iter_mut()) {
            let qc = heads_first(&q, r, self.heads)?;
            let (kc, vc) =
                cache.append(li, &heads_first(&k, r, self.kv_heads)?, &heads_first(&v, r, self.kv_heads)?)?;
            let o = sdpa(&qc, &kc, &vc, scale, AttnMask::Causal)?;
            outs.push(o.reshape(&[self.heads, r.len, d])?.permute(&[1, 0, 2])?.reshape(&[r.len, self.heads * d])?);
        }
        Tensor::concat(&outs.iter().collect::<Vec<_>>(), 0)
    }
}
