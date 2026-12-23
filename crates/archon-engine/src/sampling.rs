//! Per-request sampling on host logits.
//!
//! Order (as vLLM): `logit_bias` and `min_tokens` masking -> temperature ->
//! `min_p` -> `top_k` -> `top_p` -> one draw. Greedy (temperature below
//! [`GREEDY_EPS`]) is argmax, the lowest id winning ties. A model's `never`
//! ids (media placeholders: a generated one would be read as media when the
//! sequence is laid out again, by the next turn or the trainer) are masked
//! like a `-inf` bias.
//!
//! Randomness is counter-based: draw `k` of a request is Philox4x32-10 at
//! counter `k` under the request's seed, so its tokens depend only on its own
//! logits, seed and output index — never on which requests share the batch,
//! its slot in it, or preemption.

use std::borrow::Cow;

use archon_core::{Error, Result};

/// Temperatures below this sample greedily.
pub const GREEDY_EPS: f32 = 1e-5;
/// Seed tweak for the redraw after a rejected `never` id.
const REDRAW_KEY: u64 = 0x6E65_7665_7221_2121;
/// Most alternatives a request may ask per token (OpenAI's cap).
pub const MAX_TOP_LOGPROBS: usize = 20;

/// Which distribution reported logprobs come from.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LogprobMode {
    /// `log_softmax(logits / temperature)` of the model's logits (temperature
    /// 1 when greedy): the policy a trainer recomputes. `logit_bias`,
    /// `min_tokens` masks and `top_k/top_p/min_p` filtering are excluded.
    #[default]
    Scaled,
    /// `log_softmax(logits)`.
    Raw,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    /// Nucleus mass in `(0, 1]` (1: off).
    pub top_p: f32,
    /// Keep the `top_k` most likely tokens (0: off).
    pub top_k: usize,
    /// Drop tokens below `min_p` times the top probability (0: off).
    pub min_p: f32,
    /// Random stream; `None` takes one from the engine's seed.
    pub seed: Option<u64>,
    pub max_tokens: usize,
    /// Eos and stop tokens are masked until this many tokens are generated.
    pub min_tokens: usize,
    /// Tokens that end the request (included in the output).
    pub stop_token_ids: Vec<u32>,
    /// Do not stop at the model's eos tokens.
    pub ignore_eos: bool,
    /// Added to the logits before sampling.
    pub logit_bias: Vec<(u32, f32)>,
    /// Alternatives reported per token (the sampled token's logprob is always
    /// reported).
    pub logprobs: usize,
    pub logprob_mode: LogprobMode,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: None,
            max_tokens: 16,
            min_tokens: 0,
            stop_token_ids: Vec::new(),
            ignore_eos: false,
            logit_bias: Vec::new(),
            logprobs: 0,
            logprob_mode: LogprobMode::Scaled,
        }
    }
}

impl SamplingParams {
    pub fn greedy(max_tokens: usize) -> Self {
        Self { temperature: 0.0, max_tokens, ..Self::default() }
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature < GREEDY_EPS
    }

    pub fn validate(&self, vocab: usize) -> Result<()> {
        let bad = |what: String| Err(Error::invalid(format!("sampling: {what}")));
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return bad(format!("temperature {}", self.temperature));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return bad(format!("top_p {} not in (0, 1]", self.top_p));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return bad(format!("min_p {} not in [0, 1]", self.min_p));
        }
        if self.max_tokens == 0 || self.min_tokens > self.max_tokens {
            return bad(format!("max_tokens {} / min_tokens {}", self.max_tokens, self.min_tokens));
        }
        if self.logprobs > MAX_TOP_LOGPROBS {
            return bad(format!("logprobs {} > {MAX_TOP_LOGPROBS}", self.logprobs));
        }
        let ids = self.stop_token_ids.iter().chain(self.logit_bias.iter().map(|b| &b.0));
        if let Some(t) = ids.into_iter().find(|&&t| t as usize >= vocab) {
            return bad(format!("token {t} outside vocab {vocab}"));
        }
        if let Some(b) = self.logit_bias.iter().find(|b| !b.1.is_finite()) {
            return bad(format!("logit_bias {b:?}"));
        }
        Ok(())
    }
}

/// One sampled token.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampled {
    pub token: u32,
    pub logprob: f32,
    /// The `logprobs` most likely tokens under the same distribution,
    /// most likely first (ties: lower id first).
    pub top: Vec<(u32, f32)>,
}

/// Sample one token from a request's logits row.
///
/// `generated` is how many tokens the request already produced (gates
/// `min_tokens`); `(seed, draw)` selects the uniform (the engine passes the
/// request's seed and `generated`). `never` ids are never sampled.
pub fn sample(
    logits: &[f32],
    p: &SamplingParams,
    (eos, never): (&[u32], &[u32]),
    generated: usize,
    (seed, draw): (u64, u64),
) -> Result<Sampled> {
    let raw_max = finite_max(logits)?;
    let masking = generated < p.min_tokens;
    let eos = if p.ignore_eos { &[][..] } else { eos };
    let filtered = p.top_k > 0 || p.top_p < 1.0 || p.min_p > 0.0;
    // Filters see `never` masked; plain draws mask it by rejection (below).
    let adjusted = !p.logit_bias.is_empty()
        || masking && !(p.stop_token_ids.is_empty() && eos.is_empty())
        || filtered && !never.is_empty();
    let mask = |a: &mut [f32], ids: &[u32]| {
        for &t in ids {
            if let Some(v) = a.get_mut(t as usize) {
                *v = f32::NEG_INFINITY;
            }
        }
    };
    let adj: Cow<'_, [f32]> = if adjusted {
        let mut a = logits.to_vec();
        for &(t, b) in &p.logit_bias {
            a[t as usize] += b;
        }
        if masking {
            mask(&mut a, &p.stop_token_ids);
            mask(&mut a, eos);
        }
        mask(&mut a, never);
        Cow::Owned(a)
    } else {
        Cow::Borrowed(logits)
    };
    let t = if p.is_greedy() || p.logprob_mode == LogprobMode::Raw { 1.0 } else { p.temperature };
    let sums = ExpSums::new(logits, raw_max, t);
    let plain = |a: &[f32], m: f32, u: f64| {
        (m > f32::NEG_INFINITY).then(|| ExpSums::new(a, m, p.temperature)).and_then(|s| s.draw(a, u))
    };
    let token = if p.is_greedy() {
        argmax(&adj)
    } else if filtered {
        draw_token(&adj, p, uniform(seed, draw))
    } else if !adjusted && t == p.temperature {
        sums.draw(logits, uniform(seed, draw))
    } else {
        plain(&adj, if adjusted { max_of(&adj) } else { raw_max }, uniform(seed, draw))
    };
    // An unmasked draw that hit a `never` id is redrawn from the masked row
    // with an independent uniform: P(x) + P(never) * P(x) / (1 - P(never)) is
    // exactly the masked distribution, without a copy per token.
    let token = match token {
        Some(tok) if !adjusted && never.contains(&(tok as u32)) => {
            let mut a = logits.to_vec();
            mask(&mut a, never);
            if p.is_greedy() { argmax(&a) } else { plain(&a, max_of(&a), uniform(seed ^ REDRAW_KEY, draw)) }
        }
        tok => tok,
    };
    let token = token.ok_or_else(|| Error::invalid("every token is masked"))?;
    let lse = sums.lse();
    let lp = |i: usize| (f64::from(logits[i] / t) - lse) as f32;
    let top = top_n(logits, p.logprobs).into_iter().map(|i| (i as u32, lp(i))).collect();
    Ok(Sampled { token: token as u32, logprob: lp(token), top })
}

/// `log_softmax(logits / t)[token]` as [`sample`] reports it.
pub fn log_softmax_at(logits: &[f32], t: f32, token: usize) -> f32 {
    let lse = ExpSums::new(logits, max_of(logits), t).lse();
    (f64::from(logits[token] / t) - lse) as f32
}

/// Elements per partial sum of [`ExpSums`].
const CHUNK: usize = 256;

/// `exp(x / t - m)` (`m = max(x) / t`, so every term is in `[0, 1]`) summed
/// per [`CHUNK`] in f64: the log-sum-exp, and the CDF an inverse-CDF draw
/// walks without materializing per-token weights.
struct ExpSums {
    t: f32,
    m: f32,
    chunks: Vec<f64>,
    total: f64,
}

impl ExpSums {
    fn new(v: &[f32], max: f32, t: f32) -> Self {
        let m = max / t;
        let chunks: Vec<f64> = v.chunks(CHUNK).map(|c| exp_sum(c, t, m)).collect();
        let total = chunks.iter().sum();
        Self { t, m, chunks, total }
    }

    fn lse(&self) -> f64 {
        f64::from(self.m) + self.total.ln()
    }

    /// The first token whose cumulative weight exceeds `u` of the total.
    fn draw(&self, v: &[f32], u: f64) -> Option<usize> {
        // NaN totals fail this too.
        if self.total.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        let target = u * self.total;
        let mut cum = 0.0;
        let mut last = None;
        for (k, &c) in self.chunks.iter().enumerate() {
            if c == 0.0 {
                continue;
            }
            let base = k * CHUNK;
            let chunk = &v[base..(base + CHUNK).min(v.len())];
            if cum + c > target {
                let mut inner = cum;
                for (j, &x) in chunk.iter().enumerate() {
                    let w = f64::from(exp_neg(x / self.t - self.m));
                    if w > 0.0 {
                        inner += w;
                        last = Some(base + j);
                        if inner > target {
                            return last;
                        }
                    }
                }
                // Rounding between the chunk's lane sum and the in-order sum.
                return last;
            }
            cum += c;
            last = chunk.iter().rposition(|&x| exp_neg(x / self.t - self.m) > 0.0).map(|j| base + j);
        }
        last
    }
}

/// `sum(exp(x / t - m))` over `v`, in eight f64 lanes (vectorizes).
fn exp_sum(v: &[f32], t: f32, m: f32) -> f64 {
    let mut acc = [0f64; 8];
    let mut it = v.chunks_exact(8);
    for c in &mut it {
        for j in 0..8 {
            acc[j] += f64::from(exp_neg(c[j] / t - m));
        }
    }
    let rest: f64 = it.remainder().iter().map(|&x| f64::from(exp_neg(x / t - m))).sum();
    acc.iter().sum::<f64>() + rest
}

/// `e^x` for `x <= 0` within 2 ulp (Cephes `expf`), flushing `x < -87`
/// (below `f32::MIN_POSITIVE`, `-inf` and NaN) to 0. Branch-free so the
/// callers' loops vectorize.
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    const C1: f32 = 0.693_359_4;
    const C2: f32 = -2.121_944_4e-4;
    let xc = x.max(-87.0);
    let n = (xc * std::f32::consts::LOG2_E).round();
    let r = n.mul_add(-C2, n.mul_add(-C1, xc));
    let mut p = 1.987_569_1e-4f32;
    p = p.mul_add(r, 1.398_199_9e-3);
    p = p.mul_add(r, 8.333_452e-3);
    p = p.mul_add(r, 4.166_579_6e-2);
    p = p.mul_add(r, 0.166_666_65);
    p = p.mul_add(r, 0.5);
    let y = (p * r).mul_add(r, r) + 1.0;
    let scale = f32::from_bits(((n as i32 + 127) << 23) as u32);
    if x >= -87.0 { y * scale } else { 0.0 }
}

/// Largest value; `Err` on NaN.
fn finite_max(v: &[f32]) -> Result<f32> {
    let mut nan = [false; 8];
    let mut it = v.chunks_exact(8);
    for c in &mut it {
        for j in 0..8 {
            nan[j] |= c[j].is_nan();
        }
    }
    if nan.iter().any(|&b| b) || it.remainder().iter().any(|x| x.is_nan()) {
        return Err(Error::invalid("NaN logits"));
    }
    Ok(max_of(v))
}

fn max_of(v: &[f32]) -> f32 {
    let mut acc = [f32::NEG_INFINITY; 8];
    let mut it = v.chunks_exact(8);
    for c in &mut it {
        for j in 0..8 {
            acc[j] = if c[j] > acc[j] { c[j] } else { acc[j] };
        }
    }
    it.remainder().iter().chain(&acc).fold(f32::NEG_INFINITY, |m, &x| if x > m { x } else { m })
}

/// Highest finite value, lowest index on ties.
fn argmax(v: &[f32]) -> Option<usize> {
    let m = max_of(v);
    if m == f32::NEG_INFINITY {
        return None;
    }
    v.iter().position(|&x| x == m)
}

/// Indices of the `n` largest values (desc, ties by lower index).
fn top_n(v: &[f32], n: usize) -> Vec<usize> {
    let n = n.min(v.len());
    if n == 0 {
        return Vec::new();
    }
    let order = |a: &usize, b: &usize| v[*b].total_cmp(&v[*a]).then(a.cmp(b));
    let mut idx: Vec<usize> = (0..v.len()).collect();
    if n < idx.len() {
        idx.select_nth_unstable_by(n - 1, order);
        idx.truncate(n);
    }
    idx.sort_by(order);
    idx
}

/// Temperature, `min_p`, `top_k`, `top_p`, then the inverse CDF at `u` over
/// the kept tokens in id order.
fn draw_token(adj: &[f32], p: &SamplingParams, u: f64) -> Option<usize> {
    let t = p.temperature;
    let m = max_of(adj) / t;
    if m == f32::NEG_INFINITY {
        return None;
    }
    // Weights relative to the top token: w = p / p_max.
    let w: Vec<f64> = adj.iter().map(|&x| f64::from(exp_neg(x / t - m))).collect();
    let min_w = f64::from(p.min_p);
    let mut kept: Vec<usize> = (0..w.len()).filter(|&i| w[i] > 0.0 && w[i] >= min_w).collect();
    let order = |a: &usize, b: &usize| w[*b].total_cmp(&w[*a]).then(a.cmp(b));
    if p.top_k > 0 && p.top_k < kept.len() {
        kept.select_nth_unstable_by(p.top_k - 1, order);
        kept.truncate(p.top_k);
        kept.sort_unstable();
    }
    if p.top_p < 1.0 {
        kept = nucleus(&kept, &w, f64::from(p.top_p), order);
    }
    let total: f64 = kept.iter().map(|&i| w[i]).sum();
    let target = u * total;
    let mut cum = 0.0;
    for &i in &kept {
        cum += w[i];
        if cum > target {
            return Some(i);
        }
    }
    kept.last().copied()
}

/// The smallest most-likely-first prefix of `kept` (ascending ids) holding
/// `top_p` of its mass, returned in id order. Selects a growing head instead
/// of sorting the whole vocabulary.
fn nucleus(kept: &[usize], w: &[f64], top_p: f64, order: impl Fn(&usize, &usize) -> std::cmp::Ordering) -> Vec<usize> {
    let need = top_p * kept.iter().map(|&i| w[i]).sum::<f64>();
    let n = kept.len();
    let mut k = n.min(64);
    loop {
        let mut head = kept.to_vec();
        if k < n {
            head.select_nth_unstable_by(k - 1, &order);
            head.truncate(k);
        }
        head.sort_by(&order);
        let mut cum = 0.0;
        if let Some(j) = head.iter().position(|&i| {
            cum += w[i];
            cum >= need
        }) {
            head.truncate(j + 1);
            head.sort_unstable();
            return head;
        }
        if k == n {
            head.sort_unstable();
            return head;
        }
        k = (k * 4).min(n);
    }
}

/// Philox4x32-10 (Salmon et al., SC'11): 4 x u32 counter, 2 x u32 key.
pub fn philox4x32_10(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    const M0: u64 = 0xD251_1F53;
    const M1: u64 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;
    let (mut c, mut k) = (ctr, key);
    for round in 0..10 {
        if round > 0 {
            k = [k[0].wrapping_add(W0), k[1].wrapping_add(W1)];
        }
        let (p0, p1) = (M0 * u64::from(c[0]), M1 * u64::from(c[2]));
        c = [(p1 >> 32) as u32 ^ c[1] ^ k[0], p1 as u32, (p0 >> 32) as u32 ^ c[3] ^ k[1], p0 as u32];
    }
    c
}

/// Uniform in `[0, 1)` (53 bits): draw `draw` of stream `seed`.
pub fn uniform(seed: u64, draw: u64) -> f64 {
    let x = philox4x32_10([draw as u32, (draw >> 32) as u32, 0, 0], [seed as u32, (seed >> 32) as u32]);
    let bits = ((u64::from(x[0]) << 32) | u64::from(x[1])) >> 11;
    bits as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_matches_random123_known_answers() {
        assert_eq!(philox4x32_10([0; 4], [0; 2]), [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]);
        assert_eq!(philox4x32_10([u32::MAX; 4], [u32::MAX; 2]), [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]);
        assert_eq!(
            philox4x32_10([0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], [0xa4093822, 0x299f31d0]),
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
        );
    }

    fn logits_of(probs: &[f64]) -> Vec<f32> {
        probs.iter().map(|p| p.ln() as f32).collect()
    }

    fn freq(logits: &[f32], p: &SamplingParams, n: u64) -> Vec<f64> {
        let mut f = vec![0.0; logits.len()];
        for d in 0..n {
            f[sample(logits, p, (&[], &[]), 0, (7, d)).unwrap().token as usize] += 1.0 / n as f64;
        }
        f
    }

    #[test]
    fn greedy_takes_the_lowest_id_among_ties_and_masks_until_min_tokens() {
        let l = [1.0, 3.0, 3.0, -1.0];
        let p = SamplingParams::greedy(4);
        assert_eq!(sample(&l, &p, (&[], &[]), 0, (0, 0)).unwrap().token, 1);
        let p = SamplingParams { min_tokens: 2, stop_token_ids: vec![2], ..SamplingParams::greedy(4) };
        assert_eq!(sample(&l, &p, (&[1], &[]), 1, (0, 0)).unwrap().token, 0);
        assert_eq!(sample(&l, &p, (&[1], &[]), 2, (0, 0)).unwrap().token, 1);
        let p = SamplingParams { ignore_eos: true, ..p };
        assert_eq!(sample(&l, &p, (&[1], &[]), 1, (0, 0)).unwrap().token, 1);
        let p = SamplingParams { logit_bias: vec![(3, 10.0)], ..SamplingParams::greedy(4) };
        assert_eq!(sample(&l, &p, (&[], &[]), 0, (0, 0)).unwrap().token, 3);
    }

    #[test]
    fn draws_follow_the_filtered_distribution() {
        let probs = [0.1, 0.4, 0.05, 0.3, 0.15];
        let l = logits_of(&probs);
        let n = 20_000;
        let close = |got: &[f64], want: &[f64]| got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.015);
        let plain = SamplingParams::default();
        assert!(close(&freq(&l, &plain, n), &probs));
        // top_p 0.75: the nucleus {1, 3, 4} (0.85 >= 0.75 > 0.7), renormalized.
        let top_p = SamplingParams { top_p: 0.75, ..plain.clone() };
        assert!(close(&freq(&l, &top_p, n), &[0.0, 0.4 / 0.85, 0.0, 0.3 / 0.85, 0.15 / 0.85]));
        // top_k 2: {1, 3}.
        let top_k = SamplingParams { top_k: 2, ..plain.clone() };
        assert!(close(&freq(&l, &top_k, n), &[0.0, 0.4 / 0.7, 0.0, 0.3 / 0.7, 0.0]));
        // min_p 0.3: p >= 0.12 -> {1, 3, 4}.
        let min_p = SamplingParams { min_p: 0.3, ..plain.clone() };
        assert!(close(&freq(&l, &min_p, n), &[0.0, 0.4 / 0.85, 0.0, 0.3 / 0.85, 0.15 / 0.85]));
        // Temperature 0.5 squares the probabilities.
        let cold = SamplingParams { temperature: 0.5, ..plain };
        let sq: f64 = probs.iter().map(|p| p * p).sum();
        assert!(close(&freq(&l, &cold, n), &probs.map(|p| p * p / sq)));
    }

    #[test]
    fn never_ids_are_masked_on_every_path() {
        let l = logits_of(&[0.1, 0.6, 0.2, 0.1]);
        let never: &[u32] = &[1];
        let masked = [0.25, 0.0, 0.5, 0.25];
        let paths = [
            SamplingParams { temperature: 1.0, ..Default::default() },
            SamplingParams { temperature: 1.0, top_k: 3, ..Default::default() },
            SamplingParams { temperature: 1.0, logit_bias: vec![(0, 0.0)], ..Default::default() },
        ];
        for p in paths {
            let n = 40_000u64;
            let mut f = [0.0f64; 4];
            for d in 0..n {
                f[sample(&l, &p, (&[], never), 0, (9, d)).unwrap().token as usize] += 1.0 / n as f64;
            }
            for (got, want) in f.iter().zip(masked) {
                assert!((got - want).abs() < 0.01, "{p:?}: {f:?} vs {masked:?}");
            }
            // Logprobs stay those of the model's distribution.
            let s = sample(&l, &p, (&[], never), 0, (9, 0)).unwrap();
            assert!((s.logprob - log_softmax_at(&l, 1.0, s.token as usize)).abs() < 1e-6);
        }
        assert_eq!(sample(&l, &SamplingParams::greedy(1), (&[], never), 0, (0, 0)).unwrap().token, 2);
    }

    #[test]
    fn nucleus_grows_past_its_first_head() {
        // 300 equal tokens: top_p 0.9 needs 270 of them, beyond the 64 first selected.
        let l = vec![0.0f32; 300];
        let p = SamplingParams { top_p: 0.9, ..SamplingParams::default() };
        let seen = (0..4000).map(|d| sample(&l, &p, (&[], &[]), 0, (1, d)).unwrap().token).max().unwrap();
        assert!((260..270).contains(&seen), "{seen}");
    }

    #[test]
    fn a_draw_depends_only_on_seed_and_index() {
        let l = logits_of(&[0.2, 0.2, 0.2, 0.2, 0.2]);
        let p = SamplingParams::default();
        let a: Vec<u32> = (0..32).map(|d| sample(&l, &p, (&[], &[]), 0, (42, d)).unwrap().token).collect();
        let b: Vec<u32> = (0..32).map(|d| sample(&l, &p, (&[], &[]), 0, (42, d)).unwrap().token).collect();
        let c: Vec<u32> = (0..32).map(|d| sample(&l, &p, (&[], &[]), 0, (43, d)).unwrap().token).collect();
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn logprobs_are_the_scaled_model_distribution() {
        let l = [2.0f32, 0.5, -1.0];
        let p = SamplingParams { temperature: 0.7, logprobs: 2, logit_bias: vec![(2, 50.0)], ..Default::default() };
        let s = sample(&l, &p, (&[], &[]), 0, (3, 0)).unwrap();
        assert_eq!(s.token, 2, "bias steers the draw");
        let z: Vec<f64> = l.iter().map(|&x| f64::from(x / 0.7)).collect();
        let lse = z.iter().map(|v| v.exp()).sum::<f64>().ln();
        assert!((f64::from(s.logprob) - (z[2] - lse)).abs() < 1e-6, "bias is not in the logprob");
        assert_eq!(s.top.iter().map(|t| t.0).collect::<Vec<_>>(), [0, 1]);
        let raw = SamplingParams { logprob_mode: LogprobMode::Raw, ..p };
        let r = sample(&l, &raw, (&[], &[]), 0, (3, 0)).unwrap();
        assert!((r.logprob - log_softmax_at(&l, 1.0, 2)).abs() < 1e-7);
    }

    #[test]
    fn exp_neg_is_within_two_ulp_and_flushes_the_far_tail() {
        for i in 0..=870_000 {
            let x = -(i as f32) * 1e-4;
            let want = f64::from(x).exp();
            let got = f64::from(exp_neg(x));
            assert!((got - want).abs() <= 2.5 * want * f64::from(f32::EPSILON), "{x}: {got} vs {want}");
        }
        assert_eq!(exp_neg(-88.0), 0.0);
        assert_eq!(exp_neg(f32::NEG_INFINITY), 0.0);
        assert_eq!(exp_neg(f32::NAN), 0.0);
    }

    #[test]
    fn chunked_draws_match_a_plain_inverse_cdf() {
        // Several chunks, a masked run, and draws near both ends.
        let l: Vec<f32> =
            (0..1000).map(|i| if (300..700).contains(&i) { f32::NEG_INFINITY } else { (i % 7) as f32 * 0.3 }).collect();
        let s = ExpSums::new(&l, max_of(&l), 0.9);
        let w: Vec<f64> = l.iter().map(|&x| (f64::from(x / 0.9) - f64::from(s.m)).exp()).collect();
        let total: f64 = w.iter().sum();
        for u in [0.0, 1e-9, 0.25, 0.37, 0.61, 0.75, 0.999_999] {
            let got = s.draw(&l, u).unwrap();
            let mut cum = 0.0;
            let want = w.iter().position(|&x| {
                cum += x;
                cum > u * total
            });
            assert_eq!(Some(got), want, "u {u}");
            assert!(!(300..700).contains(&got));
        }
    }

    #[test]
    fn invalid_params_are_rejected() {
        let ok = SamplingParams::default();
        assert!(ok.validate(10).is_ok());
        for bad in [
            SamplingParams { top_p: 0.0, ..ok.clone() },
            SamplingParams { temperature: f32::NAN, ..ok.clone() },
            SamplingParams { stop_token_ids: vec![10], ..ok.clone() },
            SamplingParams { min_tokens: 20, ..ok.clone() },
            SamplingParams { logprobs: 21, ..ok.clone() },
        ] {
            assert!(bad.validate(10).is_err(), "{bad:?}");
        }
    }
}
