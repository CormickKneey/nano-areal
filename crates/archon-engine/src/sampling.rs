use std::borrow::Cow;

use archon_core::{Error, Result};

pub const GREEDY_EPS: f32 = 1e-5;
const REDRAW_KEY: u64 = 0x6E65_7665_7221_2121;
pub const MAX_TOP_LOGPROBS: usize = 20;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LogprobMode {
    #[default]
    Scaled,
    Raw,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub seed: Option<u64>,
    pub max_tokens: usize,
    pub min_tokens: usize,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub logit_bias: Vec<(u32, f32)>,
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

#[derive(Clone, Debug, PartialEq)]
pub struct Sampled {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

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

pub fn log_softmax_at(logits: &[f32], t: f32, token: usize) -> f32 {
    let lse = ExpSums::new(logits, max_of(logits), t).lse();
    (f64::from(logits[token] / t) - lse) as f32
}

const CHUNK: usize = 256;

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

    fn draw(&self, v: &[f32], u: f64) -> Option<usize> {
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
                return last;
            }
            cum += c;
            last = chunk.iter().rposition(|&x| exp_neg(x / self.t - self.m) > 0.0).map(|j| base + j);
        }
        last
    }
}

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

fn argmax(v: &[f32]) -> Option<usize> {
    let m = max_of(v);
    if m == f32::NEG_INFINITY {
        return None;
    }
    v.iter().position(|&x| x == m)
}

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

fn draw_token(adj: &[f32], p: &SamplingParams, u: f64) -> Option<usize> {
    let t = p.temperature;
    let m = max_of(adj) / t;
    if m == f32::NEG_INFINITY {
        return None;
    }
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

pub fn uniform(seed: u64, draw: u64) -> f64 {
    let x = philox4x32_10([draw as u32, (draw >> 32) as u32, 0, 0], [seed as u32, (seed >> 32) as u32]);
    let bits = ((u64::from(x[0]) << 32) | u64::from(x[1])) >> 11;
    bits as f64 / (1u64 << 53) as f64
}
