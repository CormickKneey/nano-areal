//! Qwen3-VL language tower: GQA decoder with q/k RMSNorm, interleaved M-RoPE
//! and DeepStack injection, run as one packed step over many sequences.

use archon_core::{
    Adapter, AdapterSite, AttentionStore, Backend, DType, Embedded, Error, LogitsRows, Result, SeqChunk, Tensor,
    check_adapter,
};
use archon_nn::{Activation, Embedding, FusedLinear, Linear, RmsNorm, Weights, rope_tables};

use super::config::Config;
use super::positions::{inv_freq, mrope_angles};

struct Layer<B: Backend> {
    input_norm: RmsNorm<B>,
    post_norm: RmsNorm<B>,
    /// q, k, v projections.
    qkv: FusedLinear<B>,
    o: Linear<B>,
    q_norm: RmsNorm<B>,
    k_norm: RmsNorm<B>,
    /// gate, up projections.
    gate_up: FusedLinear<B>,
    down: Linear<B>,
}

/// Layers per [`Tensor::async_eval`] chunk of the forward graph.
const ASYNC_EVAL_LAYERS: usize = 6;

/// Adaptable linears of a layer, in site order.
pub const SITE_MODULES: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];
pub const SITES_PER_LAYER: usize = SITE_MODULES.len();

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
    sites: Vec<AdapterSite>,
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
                    qkv: FusedLinear::new(vec![
                        Linear::load(&a.pp("q_proj"), hs, t.num_attention_heads * d, false)?,
                        Linear::load(&a.pp("k_proj"), hs, t.num_key_value_heads * d, false)?,
                        Linear::load(&a.pp("v_proj"), hs, t.num_key_value_heads * d, false)?,
                    ])?,
                    o: Linear::load(&a.pp("o_proj"), t.num_attention_heads * d, hs, false)?,
                    q_norm: RmsNorm::load(&a.pp("q_norm"), d, eps)?,
                    k_norm: RmsNorm::load(&a.pp("k_norm"), d, eps)?,
                    gate_up: FusedLinear::new(vec![
                        Linear::load(&m.pp("gate_proj"), hs, t.intermediate_size, false)?,
                        Linear::load(&m.pp("up_proj"), hs, t.intermediate_size, false)?,
                    ])?,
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
        let (q, kv, f) = (t.num_attention_heads * d, t.num_key_value_heads * d, t.intermediate_size);
        let dims = [(hs, q), (hs, kv), (hs, kv), (q, hs), (hs, f), (hs, f), (f, hs)];
        let sites = (0..t.num_hidden_layers)
            .flat_map(|i| {
                SITE_MODULES.iter().zip(dims).map(move |(m, (d_in, d_out))| AdapterSite {
                    name: format!("model.language_model.layers.{i}.{m}"),
                    d_in,
                    d_out,
                })
            })
            .collect();
        Ok(Self {
            sites,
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

    /// Adaptable linears, [`SITES_PER_LAYER`] per layer in
    /// [`SITE_MODULES`] order.
    pub fn sites(&self) -> &[AdapterSite] {
        &self.sites
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Embeddings of a packed batch: carry `[x]`, consts
    /// `[cos, sin, deepstack_0, ..]` (DeepStack addends only when a chunk has
    /// media; zero rows for chunks without).
    pub fn embed(&self, chunks: &[SeqChunk<'_, B>], n_deepstack: usize) -> Result<Embedded<B>> {
        let (mut xs, mut ds, mut positions) = (Vec::new(), Vec::new(), Vec::new());
        let any_media = chunks.iter().any(|c| !c.layout.spans.is_empty());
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
        }
        let total = positions.len();
        let x = Tensor::concat(&xs.iter().collect::<Vec<_>>(), 0)?;
        let half = self.head_dim / 2;
        let angles = mrope_angles(&positions, &self.inv_freq, self.mrope_section);
        let (cos, sin) = rope_tables::<B>(&angles, total, half, self.dtype)?;
        let mut consts = vec![cos.reshape(&[total, 1, self.head_dim])?, sin.reshape(&[total, 1, self.head_dim])?];
        if any_media {
            for k in 0..n_deepstack {
                consts.push(Tensor::concat(&ds.iter().map(|d| &d[k]).collect::<Vec<_>>(), 0)?);
            }
        }
        Ok(Embedded { carry: vec![x], consts })
    }

    /// Decoder layer `li`. Residual adds are fused into the following norm:
    /// the carry is `[x]` before layer 0 and `[x, delta]` after, `delta`
    /// being the pending update of `x`.
    pub fn layer(
        &self,
        li: usize,
        carry: &[Tensor<B>],
        consts: &[Tensor<B>],
        attn: &mut dyn AttentionStore<B>,
        adapter: Option<&dyn Adapter<B>>,
    ) -> Result<Vec<Tensor<B>>> {
        let layer =
            self.layers.get(li).ok_or_else(|| Error::invalid(format!("layer {li} of {}", self.layers.len())))?;
        let [cos, sin, deepstack @ ..] = consts else {
            return Err(Error::invalid(format!("{} layer constants, expected rope tables", consts.len())));
        };
        let site = li * SITES_PER_LAYER;
        let (x, h) = match carry {
            [x] => (x.clone(), layer.input_norm.forward(x)?),
            [x, r] => layer.input_norm.forward_add(x, r)?,
            _ => return Err(Error::invalid(format!("carry of {} tensors", carry.len()))),
        };
        let a = self.attention(li, layer, &h, cos, sin, attn, adapter, site)?;
        let (x, h) = layer.post_norm.forward_add(&x, &layer.o.forward_with(&a, adapter, site + 3)?)?;
        let gu = layer.gate_up.forward_with(&h, adapter, site + 4)?;
        let mlp = layer.down.forward_with(&self.act.glu(&gu[0], &gu[1])?, adapter, site + 6)?;
        Ok(match deepstack.get(li) {
            Some(d) => vec![x.add(&mlp)?, d.clone()],
            None => vec![x, mlp],
        })
    }

    /// Residual stream after the last layer.
    fn resolve(carry: &[Tensor<B>]) -> Result<Tensor<B>> {
        match carry {
            [x] => Ok(x.clone()),
            [x, r] => x.add(r),
            _ => Err(Error::invalid(format!("carry of {} tensors", carry.len()))),
        }
    }

    /// Final norm + LM head of residual rows: `(n, vocab)` f32.
    fn head_rows(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        self.lm_head.forward(&self.norm.forward(x)?)?.cast(DType::F32)
    }

    /// Logits of packed `rows` of the last layer's carry.
    pub fn head(&self, carry: &[Tensor<B>], rows: &[usize]) -> Result<Tensor<B>> {
        let ids: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
        let ids = Tensor::from_i32(&ids, &[ids.len()])?;
        let picked: Vec<Tensor<B>> = carry.iter().map(|t| t.gather(&ids)).collect::<Result<_>>()?;
        self.head_rows(&Self::resolve(&picked)?)
    }

    pub fn forward(
        &self,
        chunks: &[SeqChunk<'_, B>],
        attn: &mut dyn AttentionStore<B>,
        n_deepstack: usize,
        adapter: Option<&dyn Adapter<B>>,
    ) -> Result<Vec<Option<Tensor<B>>>> {
        let lens: Vec<usize> = chunks.iter().map(|c| c.tokens.len()).collect();
        if lens != attn.query_lens() {
            return Err(Error::invalid(format!("chunk lengths {lens:?} but kv step {:?}", attn.query_lens())));
        }
        check_adapter(adapter, self.sites.len())?;
        let Embedded { mut carry, consts } = self.embed(chunks, n_deepstack)?;
        for li in 0..self.layers.len() {
            carry = self.layer(li, &carry, &consts, attn, adapter)?;
            // Let the device start on the layers built so far (the pending
            // update depends on everything else of the layer).
            if li % ASYNC_EVAL_LAYERS == ASYNC_EVAL_LAYERS - 1
                && let Some(d) = carry.last()
            {
                d.async_eval()?;
            }
        }
        let x = Self::resolve(&carry)?;

        let mut picks = Vec::new();
        let mut counts = Vec::with_capacity(chunks.len());
        let mut start = 0;
        for c in chunks {
            let len = c.tokens.len();
            let (a, b) = match c.logits {
                LogitsRows::All => (start, start + len),
                LogitsRows::Last => (start + len - 1, start + len),
                LogitsRows::None => (0, 0),
            };
            if a < b {
                picks.push(x.slice(0, a, b)?);
            }
            counts.push(b - a);
            start += len;
        }
        if picks.is_empty() {
            return Ok(vec![None; chunks.len()]);
        }
        let logits = self.head_rows(&Tensor::concat(&picks.iter().collect::<Vec<_>>(), 0)?)?;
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
        attn: &mut dyn AttentionStore<B>,
        adapter: Option<&dyn Adapter<B>>,
        site: usize,
    ) -> Result<Tensor<B>> {
        let (n, d) = (h.dim(0)?, self.head_dim);
        let qkv = layer.qkv.forward_with(h, adapter, site)?;
        let q = layer.q_norm.forward_rope(&qkv[0].reshape(&[n, self.heads, d])?, cos, sin)?;
        let k = layer.k_norm.forward_rope(&qkv[1].reshape(&[n, self.kv_heads, d])?, cos, sin)?;
        let v = qkv[2].reshape(&[n, self.kv_heads, d])?;
        attn.attend(li, &q, &k, &v, (d as f32).powf(-0.5))?.reshape(&[n, self.heads * d])
    }
}
