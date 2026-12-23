//! The AV-QA tasks: answer keys re-derived from the signals alone, prompt
//! layout on the tiny Omni processor (audio placeholders, a video's
//! soundtrack interleaved in TMRoPE chunks), and online RL through the
//! example's tasks and evaluator on the tiny Omni fixture (reference
//! backend, exact on-policy).

use std::collections::BTreeMap;
use std::sync::Arc;

use archon_conformance::fixture_dir;
use archon_conformance::grad::test_lora_config;
use archon_conformance::model::load_fixture;
use archon_core::{Media, Modality, Model};
use archon_engine::{EngineConfig, EngineHandle, SamplingParams};
use archon_models::{Processor, ProcessorOptions};
use archon_reference::Reference;
use archon_rl::{Eval, Reward, RunConfig, Scored, SingleTurn, SingleTurnEval, Tasks, Truncation};
use archon_train::{AdamWConfig, Grad, Lora, LossConfig, LossKind, TrainConfig, Trainer};
use omni_rl::{
    AvQa, AvQaTasks, ChoiceWithPicks, Kind, PALETTE, PerKindEval, PromptStyle, SAMPLE_RATE, SynthConfig, merge,
};

const VISION_BOS: u32 = 498;
const VIDEO: u32 = 501;
const AUDIO: u32 = 502;
const AUDIO_BOS: u32 = 503;

/// RMS over 10 ms windows.
fn envelope(samples: &[f32]) -> Vec<f32> {
    samples
        .chunks(SAMPLE_RATE as usize / 100)
        .map(|w| (w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32).sqrt())
        .collect()
}

fn count_bursts(samples: &[f32]) -> usize {
    let env = envelope(samples);
    env.windows(2).filter(|w| w[0] < 0.1 && w[1] >= 0.1).count() + usize::from(env.first().is_some_and(|&e| e >= 0.1))
}

/// Zero-crossing frequency of `samples[t0..t0+dur]` (seconds).
fn frequency(samples: &[f32], t0: f64, dur: f64) -> f64 {
    let r = SAMPLE_RATE as f64;
    let w = &samples[(t0 * r) as usize..((t0 + dur) * r) as usize];
    let crossings = w.windows(2).filter(|p| p[0] < 0.0 && p[1] >= 0.0).count();
    crossings as f64 / dur
}

fn option(qa: &AvQa) -> &str {
    &qa.options[(qa.answer as u8 - b'A') as usize]
}

/// The answer key, recomputed from the audio and frames (not the generator).
fn check_answer(qa: &AvQa, cfg: &SynthConfig) {
    let audio = qa.audio().expect("every task has audio");
    match qa.kind {
        Kind::Count => assert_eq!(option(qa), count_bursts(&audio.samples).to_string(), "{}", qa.id),
        Kind::Pitch => {
            let f: Vec<f64> = (0..3).map(|i| frequency(&audio.samples, 0.35 + 0.7 * i as f64, 0.3)).collect();
            let (lo, hi) = f.iter().fold((f64::MAX, 0f64), |(l, h), &x| (l.min(x), h.max(x)));
            let want = if hi / lo < 1.1 {
                "all three are the same"
            } else {
                ["the first tone", "the second tone", "the third tone"][f.iter().position(|&x| x == hi).unwrap()]
            };
            assert_eq!(option(qa), want, "{} {f:?}", qa.id);
        }
        Kind::Sync => {
            let Media::Video(v) = &qa.media else { panic!("sync is a video") };
            let env = envelope(&audio.samples);
            let peak = (0..env.len()).max_by(|&a, &b| env[a].total_cmp(&env[b])).unwrap();
            let t = (peak as f64 + 0.5) / 100.0;
            let frame = &v.frames[(t * cfg.fps) as usize];
            let rgb = [frame.data[0], frame.data[1], frame.data[2]];
            let name = PALETTE.iter().find(|(_, c)| *c == rgb).map(|(n, _)| *n).expect("palette color");
            assert_eq!(option(qa), name, "{} beep at {t:.2}s", qa.id);
            let shown: Vec<&str> =
                v.frames.iter().map(|f| PALETTE.iter().find(|(_, c)| c[..] == f.data[..3]).unwrap().0).collect();
            let unseen = qa.options.iter().filter(|o| !shown.contains(&o.as_str())).count();
            assert_eq!(unseen, 1, "{}: one distractor color is never shown", qa.id);
        }
    }
}

#[test]
fn tasks_are_deterministic_balanced_and_correctly_keyed() {
    let cfg = SynthConfig::default();
    for kind in Kind::ALL {
        let mut letters = [0usize; 4];
        for seed in 0..240 {
            let qa = AvQa::generate(kind, seed, &cfg).unwrap();
            assert_eq!(qa, AvQa::generate(kind, seed, &cfg).unwrap(), "deterministic");
            assert_eq!(qa.options.len(), 4);
            let mut uniq = qa.options.clone();
            uniq.sort();
            uniq.dedup();
            assert_eq!(uniq.len(), 4, "{}: distinct options", qa.id);
            check_answer(&qa, &cfg);
            letters[(qa.answer as u8 - b'A') as usize] += 1;
        }
        assert!(letters.iter().all(|&n| (35..=90).contains(&n)), "{kind}: answer letters {letters:?}");
    }
    let a = AvQa::generate(Kind::Count, 7, &cfg).unwrap();
    assert_ne!(a.media, AvQa::generate(Kind::Count, 8, &cfg).unwrap().media);
    assert_ne!(a.media, AvQa::generate(Kind::Pitch, 7, &cfg).unwrap().media, "kinds draw different streams");
}

#[test]
fn sync_segments_align_with_tmrope_chunks() {
    let cfg = SynthConfig::default();
    let qa = AvQa::generate(Kind::Sync, 3, &cfg).unwrap();
    let Media::Video(v) = &qa.media else { panic!() };
    assert_eq!(v.frames.len(), 12, "three 2 s segments at 2 fps");
    assert_eq!((v.frames[0].width, v.frames[0].height), (448, 224));
    assert_eq!(v.frames[0].width * v.frames[0].height, 128 * 28 * 28, "the Omni video minimum: no resize");
    assert!((qa.seconds() - 6.0).abs() < 1e-9);
}

fn tiny_processor() -> Arc<Processor> {
    Arc::new(archon_models::load_processor(fixture_dir("tiny-qwen2.5-omni"), &ProcessorOptions::default()).unwrap())
}

/// Short clips: the tiny fixture's vision tower sees the real Omni video
/// pixel range (patch 8 makes that hundreds of tokens per frame pair).
fn tiny_synth() -> SynthConfig {
    SynthConfig { segment_seconds: 1.0, ..SynthConfig::default() }
}

fn tasks(processor: &Arc<Processor>, kinds: Vec<Kind>, base_seed: u64, len: usize) -> AvQaTasks {
    AvQaTasks {
        processor: processor.clone(),
        kinds,
        base_seed,
        len,
        synth: tiny_synth(),
        style: PromptStyle::default(),
        rotate_groups: true,
    }
}

/// Lengths of the maximal runs of `VIDEO`/`AUDIO` ids, in order.
fn media_runs(ids: &[u32]) -> Vec<(u32, usize)> {
    let mut runs: Vec<(u32, usize)> = Vec::new();
    for &id in ids.iter().filter(|&&i| i == VIDEO || i == AUDIO) {
        match runs.last_mut() {
            Some((last, n)) if *last == id => *n += 1,
            _ => runs.push((id, 1)),
        }
    }
    runs
}

#[test]
fn prompts_carry_audio_and_interleaved_video() {
    let processor = tiny_processor();
    let t = tasks(&processor, vec![Kind::Count, Kind::Pitch, Kind::Sync], 0, 3);
    let text = |ids: &[u32]| processor.chat().tokenizer().decode(ids, false).unwrap();

    let count = t.get(0).unwrap();
    assert_eq!(count.id, "count-0");
    assert_eq!(count.media.len(), 1);
    assert_eq!(count.media[0].input.meta.modality, Modality::Audio);
    let runs = media_runs(&count.prompt);
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].0, AUDIO);
    let qa = t.qa(0).unwrap();
    assert!(text(&count.prompt).contains(&qa.text(&PromptStyle::default().instruction)));
    assert_eq!(count.answer, qa.answer.to_string());

    let sync = t.get(2).unwrap();
    assert_eq!(sync.id, "sync-2");
    let modalities: Vec<_> = sync.media.iter().map(|m| m.input.meta.modality).collect();
    assert_eq!(modalities, [Modality::Video, Modality::Audio], "the soundtrack follows its video");
    let bos = sync.prompt.iter().position(|&i| i == VISION_BOS).unwrap();
    assert_eq!(sync.prompt[bos + 1], AUDIO_BOS, "use_audio_in_video layout");
    // 3 s at 2 s per TMRoPE chunk: video, audio, video, audio.
    let runs = media_runs(&sync.prompt);
    assert_eq!(runs.iter().map(|r| r.0).collect::<Vec<_>>(), [VIDEO, AUDIO, VIDEO, AUDIO], "{runs:?}");
    let audio_tokens: usize = runs.iter().filter(|r| r.0 == AUDIO).map(|r| r.1).sum();
    assert_eq!(audio_tokens, 75, "25 audio tokens per second");
    assert!(t.get(3).is_err(), "out of range");
}

#[test]
fn rotated_groups_put_the_answer_under_every_letter() {
    let processor = tiny_processor();
    let t = tasks(&processor, Kind::ALL.to_vec(), 0, 3);
    for i in 0..3 {
        let qa = t.qa(i).unwrap();
        let group = t.group(i, 6).unwrap();
        let letters: Vec<&str> = group.iter().map(|x| x.answer.as_str()).collect();
        let mut first4 = letters[..4].to_vec();
        first4.sort();
        assert_eq!(first4, ["A", "B", "C", "D"], "{}: {letters:?}", qa.id);
        assert_eq!(&letters[4..], &letters[..2], "rotation j mod 4");
        assert_eq!(group[0].prompt, t.get(i).unwrap().prompt, "rotation 0 is the task itself");
        for (k, x) in group.iter().take(4).enumerate() {
            let r = qa.rotated(k);
            assert_eq!((x.id.as_str(), x.answer.clone()), (qa.id.as_str(), r.answer.to_string()));
            assert_eq!(option(&r), option(&qa), "the same correct option, moved");
            assert_eq!(x.media.len(), group[0].media.len());
            assert!(x.media.iter().zip(&group[0].media).all(|(a, b)| Arc::ptr_eq(&a.input, &b.input)), "shared media");
        }
        assert_ne!(group[0].prompt, group[1].prompt);
    }
    let fixed = AvQaTasks { rotate_groups: false, ..tasks(&processor, Kind::ALL.to_vec(), 0, 3) };
    let same = fixed.group(1, 3).unwrap();
    assert!(same.iter().all(|x| x.prompt == same[0].prompt && x.answer == same[0].answer));
    assert!(t.group(3, 4).is_err(), "out of range");
}

#[test]
fn picks_report_the_chosen_letter() {
    let s = ChoiceWithPicks.score("B", "it beeps <answer>(c)</answer>");
    assert_eq!((s.reward, s.info["correct"], s.info["formatted"]), (0.0, 0.0, 1.0));
    let picks: Vec<f64> = ['A', 'B', 'C', 'D'].iter().map(|l| s.info[&format!("pick_{l}")]).collect();
    assert_eq!(picks, [0.0, 0.0, 1.0, 0.0]);
    let none = ChoiceWithPicks.score("B", "no tag B");
    assert!(['A', 'B', 'C', 'D'].iter().all(|l| none.info[&format!("pick_{l}")] == 0.0));
    assert_eq!(ChoiceWithPicks.score("B", "<answer>B</answer>").reward, 1.0);
}

#[test]
fn merge_weights_families_by_size() {
    let part = |n: usize, correct: f64, version: u64| Eval {
        version,
        n,
        reward: correct,
        info: BTreeMap::from([("correct".to_string(), correct)]),
        ..Eval::default()
    };
    let e = merge(vec![(Kind::Count, part(2, 1.0, 3)), (Kind::Sync, part(6, 0.0, 3))], 1.0);
    assert_eq!((e.n, e.version), (8, 3));
    assert_eq!(e.reward, 0.25);
    assert_eq!(e.info["correct"], 0.25);
    assert_eq!((e.info["count/correct"], e.info["sync/correct"]), (1.0, 0.0));
}

/// Completion-length parity: random-weight completions never format an
/// answer, and the runner needs reward variance to train.
struct Parity;

impl Reward for Parity {
    fn score(&self, _answer: &str, completion: &str) -> Scored {
        let r = (completion.len() % 2) as f64;
        Scored { reward: r, info: BTreeMap::from([("correct".to_string(), r)]) }
    }
}

#[test]
fn trains_online_on_tiny_omni_exactly_on_policy() {
    type B = Reference;
    let processor = tiny_processor();
    let dir = fixture_dir("tiny-qwen2.5-omni");
    let out = std::env::temp_dir().join(format!("omni-rl-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let cfg =
        EngineConfig { block_size: 4, num_blocks: Some(4096), max_batched_tokens: 1024, ..EngineConfig::default() };
    let engine = EngineHandle::spawn::<Grad<B>, _>(cfg, move || {
        load_fixture::<Grad<B>>(&dir).map(|(_, m)| Arc::from(m) as Arc<dyn Model<Grad<B>>>)
    })
    .unwrap();
    let p = processor.clone();
    let decode = Arc::new(move |ids: &[u32]| p.chat().tokenizer().decode(ids, true).unwrap_or_default());
    let env = Arc::new(SingleTurn {
        tasks: Arc::new(tasks(&processor, Kind::ALL.to_vec(), 0, 64)),
        reward: Arc::new(Parity),
        decode: decode.clone(),
        group_size: 4,
        sampling: SamplingParams { temperature: 1.0, max_tokens: 6, ..SamplingParams::default() },
    });
    let evals = Kind::ALL
        .into_iter()
        .map(|k| {
            let e = SingleTurnEval {
                tasks: Arc::new(tasks(&processor, vec![k], omni_rl::TEST_SEED, 1)),
                reward: Arc::new(Parity),
                decode: decode.clone(),
                sampling: SamplingParams::greedy(4),
                limit: None,
                concurrency: 1,
                examples: 1,
            };
            (k, e)
        })
        .collect();
    let train = TrainConfig {
        loss: LossConfig { kind: LossKind::Grpo, kl_coef: 0.0, ..LossConfig::default() },
        optim: AdamWConfig { lr: 2e-2, ..AdamWConfig::default() },
        temperature: 1.0,
        ..TrainConfig::default()
    };
    let init = move |m: &Arc<dyn Model<Grad<B>>>| {
        Trainer::new(m.clone(), Lora::<B>::init_with(test_lora_config(), &m.adapter_sites(), 5, 0.05)?, train)
    };
    let run = RunConfig {
        steps: 2,
        groups_per_step: 3,
        max_offpolicyness: 0,
        max_inflight: 3,
        truncation: Truncation::Keep,
        eval_every: 2,
        seed: 11,
        out: Some(out.clone()),
        record_trajectories: true,
        ..RunConfig::default()
    };
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let summary =
        rt.block_on(archon_rl::run::<B, _>(engine, init, env, Some(Arc::new(PerKindEval { evals })), run)).unwrap();
    assert_eq!((summary.steps.len(), summary.version), (2, 2));
    for s in &summary.steps {
        assert_eq!(s.train.behavior_max, Some(0.0), "step {}: sampled logprobs are the trained ones", s.step);
    }
    let (first, last) = (summary.evals.first().unwrap(), summary.evals.last().unwrap());
    assert_eq!((first.version, last.version), (0, 2), "evaluated before training and on the swapped adapter");
    assert_eq!(last.n, 3);
    for k in Kind::ALL {
        assert!(last.info.contains_key(&format!("{k}/correct")), "{k}");
    }
    for f in ["metrics.jsonl", "evals.jsonl", "trajectories.jsonl"] {
        assert!(out.join(f).is_file(), "{f}");
    }
    let _ = std::fs::remove_dir_all(&out);
}
