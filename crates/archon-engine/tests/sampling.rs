use archon_core::Error;
use archon_engine::sampling::{GREEDY_EPS, MAX_TOP_LOGPROBS, log_softmax_at, sample, uniform};
use archon_engine::{LogprobMode, Sampled, SamplingParams};

type MaskedCase<'a> = (&'a [f32], SamplingParams, &'a [u32], &'a [u32]);

fn logits_of(probs: &[f64]) -> Vec<f32> {
    probs.iter().map(|p| p.ln() as f32).collect()
}

fn draw(logits: &[f32], p: &SamplingParams, never: &[u32], seed: u64, d: u64) -> Sampled {
    sample(logits, p, (&[], never), 0, (seed, d)).unwrap()
}

fn frequencies(logits: &[f32], p: &SamplingParams, never: &[u32], seed: u64, n: u64) -> Vec<f64> {
    let mut f = vec![0.0; logits.len()];
    for d in 0..n {
        f[draw(logits, p, never, seed, d).token as usize] += 1.0 / n as f64;
    }
    f
}

fn invalid_message(e: Error) -> String {
    match e {
        Error::Invalid(m) => m,
        other => panic!("expected an invalid-input error, got {other:?}"),
    }
}

fn reference_log_softmax(logits: &[f32], t: f32) -> Vec<f64> {
    let z: Vec<f64> = logits.iter().map(|&x| f64::from(x / t)).collect();
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = m + z.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
    z.iter().map(|v| v - lse).collect()
}

#[test]
fn validate_accepts_every_boundary_value() {
    let ok = SamplingParams::default();
    let cases = [
        ok.clone(),
        SamplingParams::greedy(1),
        SamplingParams { temperature: 0.0, ..ok.clone() },
        SamplingParams { top_p: 1.0, ..ok.clone() },
        SamplingParams { top_p: 1e-9, ..ok.clone() },
        SamplingParams { min_p: 0.0, ..ok.clone() },
        SamplingParams { min_p: 1.0, ..ok.clone() },
        SamplingParams { max_tokens: 1, ..ok.clone() },
        SamplingParams { min_tokens: 16, max_tokens: 16, ..ok.clone() },
        SamplingParams { logprobs: MAX_TOP_LOGPROBS, ..ok.clone() },
        SamplingParams { stop_token_ids: vec![0, 9], ..ok.clone() },
        SamplingParams { logit_bias: vec![(9, -1e30), (0, 1e30)], ..ok.clone() },
    ];
    for p in cases {
        assert!(p.validate(10).is_ok(), "{p:?}");
    }
}

#[test]
fn validate_rejects_each_invalid_field_with_its_message() {
    let ok = SamplingParams::default();
    let cases = [
        (SamplingParams { temperature: f32::NAN, ..ok.clone() }, "sampling: temperature NaN"),
        (SamplingParams { temperature: f32::INFINITY, ..ok.clone() }, "sampling: temperature inf"),
        (SamplingParams { temperature: -0.5, ..ok.clone() }, "sampling: temperature -0.5"),
        (SamplingParams { top_p: 0.0, ..ok.clone() }, "sampling: top_p 0 not in (0, 1]"),
        (SamplingParams { top_p: 1.5, ..ok.clone() }, "sampling: top_p 1.5 not in (0, 1]"),
        (SamplingParams { top_p: f32::NAN, ..ok.clone() }, "sampling: top_p NaN not in (0, 1]"),
        (SamplingParams { min_p: -0.1, ..ok.clone() }, "sampling: min_p -0.1 not in [0, 1]"),
        (SamplingParams { min_p: 1.5, ..ok.clone() }, "sampling: min_p 1.5 not in [0, 1]"),
        (SamplingParams { min_p: f32::NAN, ..ok.clone() }, "sampling: min_p NaN not in [0, 1]"),
        (SamplingParams { max_tokens: 0, ..ok.clone() }, "sampling: max_tokens 0 / min_tokens 0"),
        (SamplingParams { min_tokens: 17, ..ok.clone() }, "sampling: max_tokens 16 / min_tokens 17"),
        (SamplingParams { logprobs: 21, ..ok.clone() }, "sampling: logprobs 21 > 20"),
        (SamplingParams { stop_token_ids: vec![3, 10], ..ok.clone() }, "sampling: token 10 outside vocab 10"),
        (SamplingParams { logit_bias: vec![(12, 1.0)], ..ok.clone() }, "sampling: token 12 outside vocab 10"),
        (SamplingParams { logit_bias: vec![(3, f32::INFINITY)], ..ok.clone() }, "sampling: logit_bias (3, inf)"),
        (SamplingParams { logit_bias: vec![(3, f32::NAN)], ..ok.clone() }, "sampling: logit_bias (3, NaN)"),
    ];
    for (p, want) in cases {
        assert_eq!(invalid_message(p.validate(10).unwrap_err()), want, "{p:?}");
    }
}

#[test]
fn greedy_is_any_temperature_below_greedy_eps() {
    let at = |temperature| SamplingParams { temperature, ..SamplingParams::default() };
    assert!(SamplingParams::greedy(4).is_greedy());
    assert!(at(GREEDY_EPS / 2.0).is_greedy());
    assert!(!at(GREEDY_EPS).is_greedy());
    assert!(!at(1.0).is_greedy());
    assert_eq!(SamplingParams::greedy(7).max_tokens, 7);
}

#[test]
fn greedy_picks_the_lowest_id_among_maximal_logits() {
    let l = [1.0, 3.0, 3.0, -1.0];
    for (seed, d) in [(0, 0), (5, 17)] {
        assert_eq!(sample(&l, &SamplingParams::greedy(4), (&[], &[]), 0, (seed, d)).unwrap().token, 1);
    }
    let near_zero = SamplingParams { temperature: GREEDY_EPS / 2.0, ..SamplingParams::default() };
    let s = sample(&l, &near_zero, (&[], &[]), 0, (0, 0)).unwrap();
    assert_eq!(s.token, 1);
    assert!((s.logprob - log_softmax_at(&l, 1.0, 1)).abs() < 1e-7);
}

#[test]
fn stop_and_eos_ids_are_masked_until_min_tokens() {
    let l = [1.0, 3.0, 3.0, -1.0];
    let p = SamplingParams { min_tokens: 2, stop_token_ids: vec![2], ..SamplingParams::greedy(4) };
    let pick = |p: &SamplingParams, generated| sample(&l, p, (&[1], &[]), generated, (0, 0)).unwrap().token;
    assert_eq!(pick(&p, 0), 0);
    assert_eq!(pick(&p, 1), 0);
    assert_eq!(pick(&p, 2), 1);
    let ignore_eos = SamplingParams { ignore_eos: true, ..p };
    assert_eq!(pick(&ignore_eos, 1), 1);
}

#[test]
fn logit_bias_shifts_the_pick() {
    let l = [1.0, 3.0, 3.0, -1.0];
    let p = SamplingParams { logit_bias: vec![(3, 10.0)], ..SamplingParams::greedy(4) };
    assert_eq!(sample(&l, &p, (&[], &[]), 0, (0, 0)).unwrap().token, 3);
    let p = SamplingParams { logit_bias: vec![(1, -0.5)], ..SamplingParams::greedy(4) };
    assert_eq!(sample(&l, &p, (&[], &[]), 0, (0, 0)).unwrap().token, 2);
}

#[test]
fn draws_follow_the_filtered_distribution() {
    let probs = [0.1, 0.4, 0.05, 0.3, 0.15];
    let l = logits_of(&probs);
    let close = |got: &[f64], want: &[f64]| got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.015);
    let plain = SamplingParams::default();
    let sq: f64 = probs.iter().map(|p| p * p).sum();
    let cases = [
        (plain.clone(), probs.to_vec()),
        (SamplingParams { top_p: 0.75, ..plain.clone() }, vec![0.0, 0.4 / 0.85, 0.0, 0.3 / 0.85, 0.15 / 0.85]),
        (SamplingParams { top_k: 2, ..plain.clone() }, vec![0.0, 0.4 / 0.7, 0.0, 0.3 / 0.7, 0.0]),
        (SamplingParams { top_k: 9, ..plain.clone() }, probs.to_vec()),
        (SamplingParams { min_p: 0.3, ..plain.clone() }, vec![0.0, 0.4 / 0.85, 0.0, 0.3 / 0.85, 0.15 / 0.85]),
        (SamplingParams { temperature: 0.5, ..plain }, probs.iter().map(|p| p * p / sq).collect()),
    ];
    for (p, want) in cases {
        let got = frequencies(&l, &p, &[], 7, 20_000);
        assert!(close(&got, &want), "{p:?}: {got:?} vs {want:?}");
    }
}

#[test]
fn never_ids_are_never_drawn_on_any_path() {
    let l = logits_of(&[0.1, 0.6, 0.2, 0.1]);
    let never: &[u32] = &[1];
    let masked = [0.25, 0.0, 0.5, 0.25];
    let plain = SamplingParams::default();
    let paths = [
        plain.clone(),
        SamplingParams { top_k: 3, ..plain.clone() },
        SamplingParams { top_p: 0.999, ..plain.clone() },
        SamplingParams { min_p: 0.01, ..plain.clone() },
        SamplingParams { logit_bias: vec![(0, 0.0)], ..plain },
    ];
    for p in paths {
        let f = frequencies(&l, &p, never, 9, 40_000);
        for (got, want) in f.iter().zip(masked) {
            assert!((got - want).abs() < 0.01, "{p:?}: {f:?} vs {masked:?}");
        }
        let s = draw(&l, &p, never, 9, 0);
        assert!((s.logprob - log_softmax_at(&l, 1.0, s.token as usize)).abs() < 1e-6);
    }
    assert_eq!(sample(&l, &SamplingParams::greedy(1), (&[], never), 0, (0, 0)).unwrap().token, 2);
}

#[test]
fn nucleus_keeps_the_smallest_head_reaching_top_p_beyond_its_first_head() {
    let l = vec![0.0f32; 300];
    let p = SamplingParams { top_p: 0.9, ..SamplingParams::default() };
    let seen: Vec<u32> = (0..4000).map(|d| draw(&l, &p, &[], 1, d).token).collect();
    let max = *seen.iter().max().unwrap();
    assert!((260..270).contains(&max), "{max}");
}

#[test]
fn a_draw_is_a_function_of_seed_and_draw_index_only() {
    let l = logits_of(&[0.2, 0.2, 0.2, 0.2, 0.2]);
    let p = SamplingParams::default();
    let run = |seed, generated| -> Vec<u32> {
        (0..32).map(|d| sample(&l, &p, (&[], &[]), generated, (seed, d)).unwrap().token).collect()
    };
    assert_eq!(run(42, 0), run(42, 0));
    assert_eq!(run(42, 0), run(42, 9));
    assert_ne!(run(42, 0), run(43, 0));
    for (seed, d) in [(0, 0), (42, 7), (u64::MAX, u64::MAX)] {
        let u = uniform(seed, d);
        assert!((0.0..1.0).contains(&u), "{u}");
        assert_eq!(u, uniform(seed, d));
    }
}

#[test]
fn unfiltered_draws_are_the_inverse_cdf_of_the_uniform() {
    let t = 0.9f32;
    let l: Vec<f32> =
        (0..1000).map(|i| if (300..700).contains(&i) { f32::NEG_INFINITY } else { (i % 7) as f32 * 0.3 }).collect();
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) / t;
    let w: Vec<f64> = l.iter().map(|&x| (f64::from(x / t) - f64::from(m)).exp()).collect();
    let total: f64 = w.iter().sum();
    let slack = 4.0 * f64::from(f32::EPSILON) * total;
    let p = SamplingParams { temperature: t, ..SamplingParams::default() };
    for d in 0..2000 {
        let token = draw(&l, &p, &[], 11, d).token as usize;
        assert!(!(300..700).contains(&token), "draw {d} picked masked token {token}");
        let below: f64 = w[..token].iter().sum();
        let target = uniform(11, d) * total;
        assert!(below - slack <= target && target < below + w[token] + slack, "draw {d}: token {token}");
    }
}

#[test]
fn logprobs_are_the_temperature_scaled_model_logprobs_without_bias() {
    let l = [2.0f32, 0.5, -1.0];
    let p = SamplingParams { temperature: 0.7, logprobs: 2, logit_bias: vec![(2, 50.0)], ..Default::default() };
    let s = sample(&l, &p, (&[], &[]), 0, (3, 0)).unwrap();
    let want = reference_log_softmax(&l, 0.7);
    assert_eq!(s.token, 2);
    assert!((f64::from(s.logprob) - want[2]).abs() < 1e-6);
    assert_eq!(s.top.iter().map(|t| t.0).collect::<Vec<_>>(), [0, 1]);
    for &(id, lp) in &s.top {
        assert!((f64::from(lp) - want[id as usize]).abs() < 1e-6);
    }
}

#[test]
fn raw_logprob_mode_scores_the_unscaled_model() {
    let l = [2.0f32, 0.5, -1.0];
    let p = SamplingParams {
        temperature: 0.7,
        logprobs: 1,
        logit_bias: vec![(2, 50.0)],
        logprob_mode: LogprobMode::Raw,
        ..Default::default()
    };
    let r = sample(&l, &p, (&[], &[]), 0, (3, 0)).unwrap();
    assert_eq!(r.token, 2);
    assert!((r.logprob - log_softmax_at(&l, 1.0, 2)).abs() < 1e-7);
    assert!((r.top[0].1 - log_softmax_at(&l, 1.0, 0)).abs() < 1e-7);
}

#[test]
fn top_logprobs_are_the_highest_logits_with_ties_by_lower_id() {
    let l = [0.5f32, 2.0, 2.0, -1.0, 1.0];
    let ids = |n| {
        let p = SamplingParams { logprobs: n, ..SamplingParams::greedy(1) };
        sample(&l, &p, (&[], &[]), 0, (0, 0)).unwrap().top.iter().map(|t| t.0).collect::<Vec<_>>()
    };
    assert_eq!(ids(0), Vec::<u32>::new());
    assert_eq!(ids(1), [1]);
    assert_eq!(ids(3), [1, 2, 4]);
    assert_eq!(ids(MAX_TOP_LOGPROBS), [1, 2, 4, 0, 3]);
}

#[test]
fn log_softmax_at_matches_an_f64_reference() {
    let l = [2.0f32, 0.5, -1.0, 7.5, -30.0, 0.0];
    for t in [1.0f32, 0.7, 2.5] {
        let want = reference_log_softmax(&l, t);
        for (i, w) in want.iter().enumerate() {
            assert!((f64::from(log_softmax_at(&l, t, i)) - w).abs() <= 1e-6 * w.abs().max(1.0), "t {t} token {i}");
        }
    }
    let masked = [0.0f32, f32::NEG_INFINITY];
    assert_eq!(log_softmax_at(&masked, 1.0, 1), f32::NEG_INFINITY);
    assert!(log_softmax_at(&masked, 1.0, 0).abs() < 1e-7);
}

#[test]
fn nan_logits_are_rejected() {
    let mut long = vec![0.0f32; 9];
    long[8] = f32::NAN;
    for l in [vec![0.0, f32::NAN, 1.0], vec![f32::NAN; 8], long] {
        for p in [SamplingParams::greedy(1), SamplingParams::default()] {
            let e = sample(&l, &p, (&[], &[]), 0, (0, 0)).unwrap_err();
            assert_eq!(invalid_message(e), "NaN logits");
        }
    }
}

#[test]
fn a_fully_masked_vocabulary_is_rejected() {
    let ninf = [f32::NEG_INFINITY; 3];
    let l = [1.0f32, 2.0];
    let min_tokens = SamplingParams { min_tokens: 1, stop_token_ids: vec![0], ..SamplingParams::greedy(2) };
    let cases: [MaskedCase; 5] = [
        (&ninf, SamplingParams::greedy(1), &[], &[]),
        (&ninf, SamplingParams::default(), &[], &[]),
        (&l, SamplingParams::greedy(1), &[], &[0, 1]),
        (&l, SamplingParams::default(), &[], &[0, 1]),
        (&l, min_tokens, &[1], &[]),
    ];
    for (logits, p, eos, never) in cases {
        let e = sample(logits, &p, (eos, never), 0, (0, 0)).unwrap_err();
        assert_eq!(invalid_message(e), "every token is masked", "{p:?}");
    }
}
