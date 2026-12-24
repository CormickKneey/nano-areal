use archon_core::Error;
use archon_train::loss::{
    AdvantageStats, Incomplete, LossBatch, Norm, batch_advantages, group_advantages, is_offpolicy, policy_loss,
    sequence_terms,
};
use archon_train::{LossConfig, LossKind, LossStats};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * (1.0 + b.abs())
}

fn assert_rows(got: &[Vec<f64>], want: &[Vec<f64>]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.len(), w.len());
        for (a, b) in g.iter().zip(w) {
            assert!(close(*a, *b), "{got:?} != {want:?}");
        }
    }
}

fn cfg(kind: LossKind, kl: f64) -> LossConfig {
    LossConfig { kind, kl_coef: kl, ..Default::default() }
}

fn normalized(rewards: &[f64], scale: bool) -> Vec<f64> {
    group_advantages(rewards, None, scale, Incomplete::Batch, None).unwrap().0
}

#[derive(Clone)]
struct Case {
    lp: Vec<Vec<f64>>,
    old: Option<Vec<Vec<f64>>>,
    reference: Vec<Vec<f64>>,
    masks: Vec<Vec<f64>>,
    rewards: Vec<f64>,
}

impl Case {
    fn batch(&self) -> LossBatch<'_> {
        LossBatch {
            logprobs: &self.lp,
            old: self.old.as_deref(),
            reference: &self.reference,
            masks: &self.masks,
            rewards: &self.rewards,
            group_ids: None,
            advantages: None,
        }
    }

    fn run(&self, c: &LossConfig) -> (f64, Vec<Vec<f64>>, LossStats) {
        policy_loss(c, &self.batch()).unwrap()
    }

    fn numeric(&self, c: &LossConfig) -> Vec<Vec<f64>> {
        let h = 1e-6;
        let mut out = Vec::new();
        for i in 0..self.lp.len() {
            let mut row = Vec::new();
            for j in 0..self.lp[i].len() {
                let at = |d: f64| {
                    let mut x = self.clone();
                    x.old = Some(self.old.clone().unwrap_or_else(|| self.lp.clone()));
                    x.lp[i][j] += d;
                    if c.kind == LossKind::Cispo {
                        x.old.as_mut().expect("set above")[i][j] += d;
                    }
                    x.run(c).0
                };
                row.push((at(h) - at(-h)) / (2.0 * h));
            }
            out.push(row);
        }
        out
    }
}

fn exact_surrogate() -> Case {
    Case {
        lp: vec![vec![1.5f64.ln(), 0.9f64.ln()], vec![0.5f64.ln(), 1.1f64.ln()]],
        old: Some(vec![vec![0.0; 2]; 2]),
        reference: vec![vec![0.0; 2]; 2],
        masks: vec![vec![1.0; 2]; 2],
        rewards: vec![2.0, -1.0],
    }
}

#[test]
fn surrogates_match_v02_values() {
    let c = exact_surrogate();
    let adv = [2.0, -1.0];
    let run = |kind| policy_loss(&cfg(kind, 0.0), &LossBatch { advantages: Some(&adv), ..c.batch() }).unwrap();
    let (l, g, s) = run(LossKind::Grpo);
    assert!(close(l, (-2.0 * 1.2 - 2.0 * 0.9 + 0.8 + 1.1) / 4.0));
    assert_rows(&g, &[vec![0.0, -0.45], vec![0.0, 0.275]]);
    assert_eq!(s.advantages.scope, "precomputed_complete_group");
    let (l, g, _) = run(LossKind::Cispo);
    let want = (-2.0 * 1.2 * 1.5f64.ln() - 2.0 * 0.9 * 0.9f64.ln() + 0.8 * 0.5f64.ln() + 1.1 * 1.1f64.ln()) / 4.0;
    assert!(close(l, want));
    assert_rows(&g, &[vec![-0.6, -0.45], vec![0.2, 0.275]]);
    let (l, g, _) = run(LossKind::Gspo);
    let s = 1.35f64.sqrt();
    assert!(close(l, (-2.0 * s + 0.8) / 2.0), "{l}");
    assert_rows(&g, &[vec![-s / 2.0; 2], vec![0.0; 2]]);
}

#[test]
fn zero_advantage_keeps_the_kl_gradient() {
    let c = Case {
        lp: vec![vec![-1.0; 3]; 2],
        old: None,
        reference: vec![vec![0.0; 3]; 2],
        masks: vec![vec![1.0; 3]; 2],
        rewards: vec![1.0, 1.0],
    };
    for kind in LossKind::ALL {
        let (l, g, s) = c.run(&cfg(kind, 0.25));
        assert!(close(l, 0.25 * (std::f64::consts::E - 2.0)), "{kind:?} {l}");
        assert!(g.iter().flatten().all(|&x| x != 0.0));
        assert!(close(s.kl, std::f64::consts::E - 2.0));
    }
    let masked = Case { masks: vec![vec![0.0; 3]; 2], ..c };
    for kind in LossKind::ALL {
        let (l, g, _) = masked.run(&cfg(kind, 0.25));
        assert_eq!(l, 0.0);
        assert!(g.iter().flatten().all(|&x| x == 0.0));
    }
}

#[test]
fn drgrpo_is_a_sequence_mean_without_std_scaling() {
    let c = Case {
        lp: vec![vec![0.0; 3]; 2],
        old: None,
        reference: vec![vec![0.0; 3]; 2],
        masks: vec![vec![1.0, 1.0, 1.0], vec![1.0, 0.0, 0.0]],
        rewards: vec![4.0, 0.0],
    };
    let (l, g, _) = c.run(&cfg(LossKind::DrGrpo, 0.0));
    assert!(close(l, 0.0));
    assert_rows(&g, &[vec![-1.0 / 3.0; 3], vec![1.0, 0.0, 0.0]]);
}

#[test]
fn gspo_uses_masked_sequence_lengths() {
    let c = Case {
        lp: vec![vec![1.1f64.ln(), 1.1f64.ln(), 5.0], vec![0.9f64.ln(), 5.0, 5.0]],
        old: Some(vec![vec![0.0; 3]; 2]),
        reference: vec![vec![0.0; 3]; 2],
        masks: vec![vec![1.0, 1.0, 0.0], vec![1.0, 0.0, 0.0]],
        rewards: vec![1.0, 0.0],
    };
    let (l, g, s) = c.run(&cfg(LossKind::Gspo, 0.0));
    assert!(close(l, (-2.0 * 1.1 + 0.9) / 3.0), "{l}");
    assert!(close(s.ratio_mean, (2.0 * 1.1 + 0.9) / 3.0));
    assert_rows(&g, &[vec![-1.1 / 3.0, -1.1 / 3.0, 0.0], vec![0.9 / 3.0, 0.0, 0.0]]);
}

#[test]
fn analytic_gradients_match_finite_differences() {
    let c = Case {
        lp: vec![vec![-0.3, -1.2, -0.05, -2.0], vec![-0.7, -0.4, -1.5, -0.9], vec![-1.1, -0.2, -0.6, -0.8]],
        old: Some(vec![vec![-0.35, -1.0, -0.3, -2.2], vec![-0.71, -0.2, -1.5, -1.3], vec![-1.0, -0.21, -0.5, -0.8]]),
        reference: vec![vec![-0.5, -1.0, -0.1, -1.0], vec![-0.6, -0.6, -1.2, -0.7], vec![-0.9, -0.3, -0.4, -1.0]],
        masks: vec![vec![1.0, 0.5, 1.0, 0.0], vec![1.0, 1.0, 0.0, 0.0], vec![1.0, 0.25, 1.0, 1.0]],
        rewards: vec![1.0, -0.5, 0.25],
    };
    for kind in LossKind::ALL {
        let c2 = cfg(kind, 0.1);
        let (_, g, _) = c.run(&c2);
        let num = c.numeric(&c2);
        for (a, b) in g.iter().flatten().zip(num.iter().flatten()) {
            assert!((a - b).abs() < 1e-5, "{kind:?}: {g:?} vs {num:?}");
        }
    }
}

#[test]
fn on_policy_batches_have_unit_ratios_and_report_reward_moments() {
    let c = Case {
        lp: vec![vec![-0.5, -1.5], vec![-0.25, -2.0], vec![-1.0, -0.1]],
        old: None,
        reference: vec![vec![-0.5, -1.5], vec![-0.25, -2.0], vec![-1.0, -0.1]],
        masks: vec![vec![1.0; 2]; 3],
        rewards: vec![1.0, 2.0, 6.0],
    };
    for kind in LossKind::ALL {
        let (_, _, s) = c.run(&cfg(kind, 0.3));
        assert!(close(s.ratio_mean, 1.0), "{kind:?} {s:?}");
        assert!(close(s.kl, 0.0) && close(s.reward_mean, 3.0), "{kind:?} {s:?}");
        assert!(close(s.reward_std, (14.0f64 / 3.0).sqrt()), "{kind:?} {s:?}");
        assert_eq!((s.loss_name.as_str(), s.advantages.scope.as_str()), (kind.name(), "batch"));
    }
}

#[test]
fn explicit_group_ids_normalize_per_task() {
    let ids: Vec<String> = ["a", "b", "a", "b", "singleton"].map(String::from).to_vec();
    let (a, s) = group_advantages(&[1.0, 100.0, 3.0, 104.0, 999.0], None, true, Incomplete::Batch, Some(&ids)).unwrap();
    let want = [-1.0, -1.0, 1.0, 1.0, 0.0];
    assert!(a.iter().zip(want).all(|(x, y)| (x - y).abs() < 1e-6), "{a:?}");
    assert_eq!((s.incomplete_groups, s.scope.as_str()), (1, "group_ids"));
    let r = group_advantages(&[1.0], None, true, Incomplete::Batch, Some(&ids));
    assert!(matches!(r, Err(Error::Invalid(_))), "{r:?}");
}

#[test]
fn flat_groups_are_skipped() {
    let (a, s) = group_advantages(&[1.0; 4], Some(2), true, Incomplete::Batch, None).unwrap();
    assert_eq!(a, vec![0.0; 4]);
    assert_eq!((s.skipped_groups, s.scope.as_str()), (2, "group"));
    let (_, s) = group_advantages(&[1.0; 4], Some(2), false, Incomplete::Batch, None).unwrap();
    assert_eq!(s.skipped_groups, 0);
}

#[test]
fn incomplete_group_contract() {
    for n in 0..=5usize {
        let rewards: Vec<f64> = (0..n).map(|i| (i * i) as f64).collect();
        for mode in [Incomplete::Batch, Incomplete::Zeros] {
            for scale in [true, false] {
                let (a, s) = group_advantages(&rewards, Some(3), scale, mode, None).unwrap();
                assert_eq!(a.len(), n);
                if n == 0 {
                    assert_eq!(s.incomplete_groups, 0);
                    continue;
                }
                let incomplete = n % 3 != 0;
                assert_eq!(s.incomplete_groups, usize::from(incomplete), "n={n}");
                let full = n / 3 * 3;
                if incomplete && mode == Incomplete::Batch {
                    assert_eq!(s.scope, "batch");
                    assert_eq!(a, normalized(&rewards, scale));
                } else {
                    assert_eq!(s.scope, "group");
                    assert!(a[full..].iter().all(|&x| x == 0.0), "tail not zero: n={n} {a:?}");
                    if full > 0 {
                        assert_eq!(a[..3], normalized(&rewards[..3], scale)[..]);
                    }
                }
            }
        }
    }
}

#[test]
fn single_group_matches_batch_normalization() {
    let (a, s) = group_advantages(&[0.0, 1.0, 2.0, 3.0], None, true, Incomplete::Batch, None).unwrap();
    let sd = 1.25f64.sqrt();
    let want = [-1.5 / (sd + 1e-8), -0.5 / (sd + 1e-8), 0.5 / (sd + 1e-8), 1.5 / (sd + 1e-8)];
    assert!(a.iter().zip(want).all(|(x, y)| (x - y).abs() < 1e-12));
    assert_eq!(s.scope, "batch");
    assert_eq!(group_advantages(&[], Some(2), true, Incomplete::Batch, None).unwrap().0, Vec::<f64>::new());
    assert_eq!(group_advantages(&[5.0], None, true, Incomplete::Batch, None).unwrap().0, vec![0.0]);
    for g in [Some(0), Some(1)] {
        let (a, s) = group_advantages(&[0.0, 1.0, 2.0, 3.0], g, false, Incomplete::Zeros, None).unwrap();
        assert_eq!((a, s.scope.as_str()), (vec![-1.5, -0.5, 0.5, 1.5], "batch"), "{g:?}");
    }
}

#[test]
fn batch_advantages_take_precomputed_values_or_scale_by_the_loss_kind() {
    let rewards = [0.0, 2.0];
    for kind in LossKind::ALL {
        let (a, s) = batch_advantages(&cfg(kind, 0.0), &rewards, None, None).unwrap();
        let want =
            if kind.scales_advantages() { vec![-1.0 / (1.0 + 1e-8), 1.0 / (1.0 + 1e-8)] } else { vec![-1.0, 1.0] };
        assert_eq!((a, s.scope.as_str()), (want, "batch"), "{kind:?}");
    }
    let (a, s) = batch_advantages(&LossConfig::default(), &rewards, None, Some(&[0.5, -7.0])).unwrap();
    let precomputed =
        AdvantageStats { incomplete_groups: 0, skipped_groups: 0, scope: "precomputed_complete_group".into() };
    assert_eq!((a, s), (vec![0.5, -7.0], precomputed));
    let r = batch_advantages(&LossConfig::default(), &rewards, None, Some(&[1.0]));
    assert!(matches!(r, Err(Error::Invalid(_))), "{r:?}");
}

#[test]
fn errors_fail_closed() {
    let c = exact_surrogate();
    let invalid = |b: &LossBatch<'_>| matches!(policy_loss(&LossConfig::default(), b), Err(Error::Invalid(_)));
    let empty = LossBatch {
        logprobs: &[],
        old: None,
        reference: &[],
        masks: &[],
        rewards: &[],
        group_ids: None,
        advantages: None,
    };
    assert!(invalid(&empty));
    assert!(invalid(&LossBatch { advantages: Some(&[1.0]), ..c.batch() }));
    let short = vec![vec![0.0; 1], vec![0.0; 2]];
    assert!(invalid(&LossBatch { reference: &short, ..c.batch() }));
    let one = vec![vec![0.0; 2]];
    assert!(invalid(&LossBatch { masks: &one, ..c.batch() }));
    assert!(invalid(&LossBatch { old: Some(&one), ..c.batch() }));
    assert!(invalid(&LossBatch { logprobs: &one, ..c.batch() }));
}

#[test]
fn loss_kinds_parse_from_and_serialize_to_their_names() {
    for kind in LossKind::ALL {
        assert_eq!(kind.name().parse::<LossKind>().unwrap(), kind);
        assert_eq!(serde_json::to_string(&kind).unwrap(), format!("\"{}\"", kind.name()));
        assert_eq!(serde_json::from_str::<LossKind>(&format!("\"{}\"", kind.name())).unwrap(), kind);
        assert_eq!(kind.scales_advantages(), kind != LossKind::DrGrpo);
    }
    for bad in ["ppo", "", "GRPO", "dr_grpo"] {
        let r = bad.parse::<LossKind>();
        assert!(matches!(&r, Err(Error::Invalid(m)) if m.contains("grpo, cispo, gspo, drgrpo")), "{bad}: {r:?}");
    }
    let c = LossConfig { kind: LossKind::DrGrpo, on_incomplete: Incomplete::Zeros, ..Default::default() };
    let json = serde_json::to_value(&c).unwrap();
    assert_eq!((json["kind"].as_str(), json["on_incomplete"].as_str()), (Some("drgrpo"), Some("zeros")));
    assert_eq!(serde_json::from_value::<LossConfig>(json).unwrap(), c);
}

#[test]
fn offpolicy_window() {
    assert!(!is_offpolicy(0, 0));
    assert!(is_offpolicy(1, 0));
    assert!(is_offpolicy(-1, 3));
    assert!(!is_offpolicy(3, 3));
    assert!(is_offpolicy(4, 3));
}

#[test]
fn norm_counts_masked_tokens_with_a_floor_of_one() {
    let cases: [(&[&[f64]], f64, usize); 4] = [
        (&[], 1.0, 0),
        (&[&[0.0, 0.0]], 1.0, 1),
        (&[&[1.0, 0.5], &[0.25]], 1.75, 2),
        (&[&[1.0, 1.0, 1.0], &[1.0, 0.0], &[]], 4.0, 3),
    ];
    for (masks, tokens, seqs) in cases {
        assert_eq!(Norm::of(masks.iter().copied()), Norm { tokens, seqs }, "{masks:?}");
    }
}

#[test]
fn sequence_terms_sum_to_the_batch_loss() {
    let c = exact_surrogate();
    for kind in LossKind::ALL {
        let c2 = cfg(kind, 0.05);
        let (l, g, _) = c.run(&c2);
        let (adv, _) = batch_advantages(&c2, &c.rewards, None, None).unwrap();
        let norm = Norm::of(c.masks.iter().map(Vec::as_slice));
        let mut sum = 0.0;
        for i in 0..2 {
            let old = &c.old.as_ref().unwrap()[i];
            let t = sequence_terms(&c2, &c.lp[i], old, &c.reference[i], &c.masks[i], adv[i], norm).unwrap();
            sum += t.loss;
            assert_eq!(t.grad, g[i]);
        }
        assert!(close(sum, l));
    }
}

#[test]
fn sft_nll_and_analytic_gradient_match_finite_differences() {
    let c = Case {
        lp: vec![vec![-0.3, -1.2, -0.05, -2.0], vec![-0.7, -0.4, -1.5, -0.9]],
        old: None,
        reference: vec![vec![-0.5, -1.0, -0.1, -1.0], vec![-0.6, -0.6, -1.2, -0.7]],
        masks: vec![vec![1.0, 1.0, 0.0, 0.0], vec![1.0, 1.0, 1.0, 0.0]],
        rewards: vec![0.0, 0.0],
    };
    let c0 = cfg(LossKind::Sft, 0.0);
    let (l, g, s) = c.run(&c0);
    assert!(close(l, 0.82), "{l}");
    assert_eq!(s.loss_name, "sft");
    assert!(close(s.ratio_mean, 1.0));
    assert_rows(&g, &[vec![-0.2, -0.2, 0.0, 0.0], vec![-0.2, -0.2, -0.2, 0.0]]);
    let num = c.numeric(&c0);
    for (a, b) in g.iter().flatten().zip(num.iter().flatten()) {
        assert!((a - b).abs() < 1e-5, "{g:?} vs {num:?}");
    }
    let c_kl = cfg(LossKind::Sft, 0.1);
    let (_, g_kl, _) = c.run(&c_kl);
    let num_kl = c.numeric(&c_kl);
    for (a, b) in g_kl.iter().flatten().zip(num_kl.iter().flatten()) {
        assert!((a - b).abs() < 1e-5, "{g_kl:?} vs {num_kl:?}");
    }
    assert_eq!("sft".parse::<LossKind>().unwrap(), LossKind::Sft);
}

#[test]
fn sequence_terms_require_aligned_token_rows() {
    let norm = Norm { tokens: 1.0, seqs: 1 };
    let (two, three) = ([0.0; 2], [0.0; 3]);
    let rows: [[&[f64]; 4]; 3] = [[&two, &three, &two, &two], [&two, &two, &three, &two], [&two, &two, &two, &three]];
    for [lp, old, reference, mask] in rows {
        let r = sequence_terms(&LossConfig::default(), lp, old, reference, mask, 1.0, norm);
        assert!(matches!(r, Err(Error::Invalid(_))), "{r:?}");
    }
    let t = sequence_terms(&LossConfig::default(), &[], &[], &[], &[], 1.0, norm).unwrap();
    assert_eq!((t.loss, t.grad.len(), t.kl_sum, t.ratio_sum), (0.0, 0, 0.0, 0.0));
}
