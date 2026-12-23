//! The train suite: the trainer against the serving engine on a fixture.
//!
//! * on-policy: the engine serving the trainer's snapshot samples
//!   completions; the trainer's logprobs of them equal the engine's (bit for
//!   bit on an exact backend), and a step on them reports no drift.
//! * partial rollout: an adapter swap mid-request recomputes the request
//!   under the new policy; every token carries the version that sampled it
//!   and its logprob is that version's.
//! * base requests: `Weights::Base` requests batched with policy requests
//!   get the base model's logprobs (version 0) while the policy requests
//!   get the adapter's, and neither reuses the other's prefix cache.
//! * learning: GRPO raises the logprob of the rewarded completion.
//! * save: the PEFT adapter and version round-trip.
//! * swap validation: an adapter for another site list is refused.

use std::path::Path;
use std::sync::Arc;

use archon_core::{Adapter, Backend, Model, Result};
use archon_engine::{Engine, EngineConfig, Event, Request, RequestId, SamplingParams, TokenOutput, Weights};
use archon_train::loss::{LossConfig, LossKind};
use archon_train::{AdamWConfig, Grad, Lora, Sample, TrainConfig, Trainer};

use crate::grad::{fixture_samples, test_lora_config};
use crate::model::load_fixture;
use crate::{Report, Tol};

const EXACT: Tol = Tol::new(0.0, 0.0);
const TEMPERATURE: f32 = 0.8;
const STEP_LIMIT: usize = 10_000;

#[derive(Clone, Debug)]
pub struct Settings {
    /// Logprob equality is exact (the backend is batch invariant).
    pub exact: bool,
    /// Tokens sampled per request.
    pub max_new: usize,
}

impl Settings {
    pub fn new(exact: bool) -> Self {
        Self { exact, max_new: 6 }
    }
}

struct Suite<B: Backend> {
    model: Arc<dyn Model<Grad<B>>>,
    prompts: Vec<(String, Sample)>,
    lora: Lora<B>,
    cfg: TrainConfig,
    tol: Tol,
    report: Report,
}

/// Run the train suite on the fixture in `dir`.
pub fn check_fixture<B: Backend>(dir: impl AsRef<Path>, settings: &Settings) -> Result<Report> {
    let dir = dir.as_ref();
    let (manifest, model) = load_fixture::<Grad<B>>(dir)?;
    manifest.verify(dir)?;
    let model: Arc<dyn Model<Grad<B>>> = Arc::from(model);
    let prompts = fixture_samples(dir, &manifest)?;
    let lora = Lora::<B>::init_with(test_lora_config(), &model.adapter_sites(), 5, 0.05)?;
    let cfg = TrainConfig {
        loss: LossConfig { kind: LossKind::Grpo, kl_coef: 0.0, ..LossConfig::default() },
        optim: AdamWConfig { lr: 1e-3, ..AdamWConfig::default() },
        temperature: TEMPERATURE,
        ..TrainConfig::default()
    };
    let tol = if settings.exact { EXACT } else { Tol::new(2e-3, 0.0) };
    let report = Report::new(format!("train {} on {}", manifest.family, B::NAME));
    let mut suite = Suite { model, prompts, lora, cfg, tol, report };
    suite.on_policy(settings)?;
    suite.partial_rollout(settings)?;
    suite.base_requests(settings)?;
    suite.learning(settings)?;
    suite.save()?;
    suite.swap_validation()?;
    Ok(suite.report)
}

fn engine<B: Backend>(model: &Arc<dyn Model<Grad<B>>>) -> Result<Engine<Grad<B>>> {
    let cfg = EngineConfig { block_size: 4, num_blocks: Some(256), max_batched_tokens: 32, ..EngineConfig::default() };
    Engine::new(model.clone(), cfg)
}

fn sampling(seed: u64, max_tokens: usize) -> SamplingParams {
    SamplingParams {
        temperature: TEMPERATURE,
        seed: Some(seed),
        max_tokens,
        ignore_eos: true,
        ..SamplingParams::default()
    }
}

fn adapter<B: Backend>(t: &Trainer<B>) -> Result<Arc<dyn Adapter<Grad<B>>>> {
    Ok(t.snapshot()? as Arc<dyn Adapter<Grad<B>>>)
}

/// Step `engine` until idle (or `until` holds), collecting tokens by request.
fn drive<B: Backend>(
    engine: &mut Engine<B>,
    out: &mut [Vec<TokenOutput>],
    until: impl Fn(&[Vec<TokenOutput>]) -> bool,
) -> Result<()> {
    for _ in 0..STEP_LIMIT {
        if !engine.has_work() || until(out) {
            return Ok(());
        }
        for o in engine.step()? {
            match o.event {
                Event::Token(t) => out[o.id.0 as usize].push(t),
                Event::Error(e) => return Err(e),
                Event::Finished { .. } => {}
            }
        }
    }
    Err(archon_core::Error::invalid("engine did not finish"))
}

/// `prompt` continued by `tokens`, every completion token scored.
fn sample_of(prompt: &Sample, tokens: &[TokenOutput], reward: f64) -> Sample {
    let mut s = prompt.clone();
    s.tokens.truncate(s.prompt_len);
    s.tokens.extend(tokens.iter().map(|t| t.id));
    s.mask = vec![1.0; tokens.len()];
    s.behavior = Some(tokens.iter().map(|t| t.logprob).collect());
    s.reward = reward;
    s
}

impl<B: Backend> Suite<B> {
    fn trainer(&self, lora: Lora<B>) -> Result<Trainer<B>> {
        Trainer::new(self.model.clone(), lora, self.cfg.clone())
    }

    fn request(&self, i: usize, seed: u64, max_tokens: usize) -> Request {
        let p = &self.prompts[i].1;
        Request::new(p.tokens[..p.prompt_len].to_vec(), p.media.clone(), sampling(seed, max_tokens))
    }

    fn compare(&mut self, name: String, got: &[f32], want: &[f32]) {
        self.report.compare(name, got, want, self.tol);
    }

    /// Every prompt sampled concurrently under the trainer's snapshot.
    fn on_policy(&mut self, settings: &Settings) -> Result<()> {
        let mut trainer = self.trainer(self.lora.clone())?;
        let mut engine = engine(&self.model)?;
        engine.set_adapter(Some(adapter(&trainer)?), trainer.version())?;
        let n = self.prompts.len();
        for i in 0..n {
            engine.add_request(RequestId(i as u64), self.request(i, 100 + i as u64, settings.max_new))?;
        }
        let mut out = vec![Vec::new(); n];
        drive(&mut engine, &mut out, |_| false)?;
        let samples: Vec<Sample> = (0..n).map(|i| sample_of(&self.prompts[i].1, &out[i], i as f64)).collect();
        let lps = trainer.logprobs(&samples)?;
        for i in 0..n {
            let name = format!("on-policy {}: trainer logprobs == engine logprobs", self.prompts[i].0);
            let want: Vec<f32> = out[i].iter().map(|t| t.logprob).collect();
            self.compare(name, &lps[i], &want);
            let versions = out[i].iter().all(|t| t.policy_version == trainer.version());
            self.check(format!("on-policy {}: version stamps", self.prompts[i].0), versions, "wrong policy version");
        }
        let report = trainer.step(&samples)?;
        let mae = report.behavior_mae.unwrap_or(f64::INFINITY) as f32;
        let ok = mae <= self.tol.atol;
        let why = format!("behavior MAE {mae:.3e}");
        self.check_value("on-policy step: behavior drift".into(), ok, mae, &why);
        let ratio = (report.loss.ratio_mean - 1.0).abs() as f32;
        self.check_value(
            "on-policy step: importance ratio".into(),
            ratio <= self.tol.atol.max(1e-6),
            ratio,
            "ratio != 1",
        );
        Ok(())
    }

    /// A request runs across an adapter swap after a training step.
    fn partial_rollout(&mut self, settings: &Settings) -> Result<()> {
        let max = settings.max_new + 4;
        let mut trainer = self.trainer(self.lora.clone())?;
        let v0 = self.trainer(self.lora.clone())?;
        let batch = self.learning_batch(&trainer, 2)?;
        let mut engine = engine(&self.model)?;
        engine.set_adapter(Some(adapter(&trainer)?), trainer.version())?;
        let (a, b) = (1, 0);
        engine.add_request(RequestId(0), self.request(a, 7, max))?;
        engine.add_request(RequestId(1), self.request(b, 8, max))?;
        let mut out = vec![Vec::new(); 2];
        drive(&mut engine, &mut out, |o| o[0].len() >= 3)?;
        let cut = out[0].len();
        // Train on other completions, then serve the new policy.
        trainer.step(&batch)?;
        engine.set_adapter(Some(adapter(&trainer)?), trainer.version())?;
        let swaps = engine.stats().adapter_swaps;
        drive(&mut engine, &mut out, |_| false)?;
        self.check("partial rollout: swap counted".into(), swaps == 2, "adapter_swaps != 2");
        for (r, idx) in [(0usize, a), (1, b)] {
            let tokens = &out[r];
            let name = self.prompts[idx].0.clone();
            let s = sample_of(&self.prompts[idx].1, tokens, 0.0);
            let old = v0.logprobs(std::slice::from_ref(&s))?.remove(0);
            let new = trainer.logprobs(std::slice::from_ref(&s))?.remove(0);
            let split = tokens.iter().position(|t| t.policy_version == trainer.version()).unwrap_or(tokens.len());
            let stamps = tokens[..split].iter().all(|t| t.policy_version == v0.version())
                && tokens[split..].iter().all(|t| t.policy_version == trainer.version());
            let spans = split > 0 && split < tokens.len() && (r != 0 || split == cut);
            self.check(format!("partial rollout {name}: versions"), stamps && spans, "bad stamps or empty span");
            let lp: Vec<f32> = tokens.iter().map(|t| t.logprob).collect();
            self.compare(format!("partial rollout {name}: old-policy tokens"), &old[..split], &lp[..split]);
            self.compare(format!("partial rollout {name}: new-policy tokens"), &new[split..], &lp[split..]);
        }
        Ok(())
    }

    /// Round 1 batches a policy request with a base one; round 2 sends each
    /// prompt again under the other weights, after round 1 cached its blocks.
    fn base_requests(&mut self, settings: &Settings) -> Result<()> {
        const VERSION: u64 = 7;
        let policy = self.trainer(self.lora.clone())?;
        let base = self.trainer(Lora::<B>::init(test_lora_config(), &self.model.adapter_sites(), 0)?)?;
        let mut engine = engine(&self.model)?;
        engine.set_adapter(Some(adapter(&policy)?), VERSION)?;
        let last = self.prompts.len() - 1;
        let rounds = [[(0, Weights::Policy), (last, Weights::Base)], [(0, Weights::Base), (last, Weights::Policy)]];
        let mut out = vec![Vec::new(); 4];
        for (r, round) in rounds.iter().enumerate() {
            for (j, &(i, weights)) in round.iter().enumerate() {
                let mut req = self.request(i, 300 + j as u64, settings.max_new);
                req.weights = weights;
                engine.add_request(RequestId((2 * r + j) as u64), req)?;
            }
            drive(&mut engine, &mut out, |_| false)?;
        }
        for (k, &(i, weights)) in rounds.iter().flatten().enumerate() {
            let name = format!("base requests {} {weights:?} (round {})", self.prompts[i].0, k / 2 + 1);
            let tokens = &out[k];
            let (model, version) = match weights {
                Weights::Policy => (&policy, VERSION),
                Weights::Base => (&base, 0),
            };
            let s = sample_of(&self.prompts[i].1, tokens, 0.0);
            let want = model.logprobs(std::slice::from_ref(&s))?.remove(0);
            let lp: Vec<f32> = tokens.iter().map(|t| t.logprob).collect();
            self.compare(format!("{name}: logprobs"), &lp, &want);
            let stamps = !tokens.is_empty() && tokens.iter().all(|t| t.policy_version == version);
            self.check(format!("{name}: version stamps"), stamps, "wrong policy version");
        }
        Ok(())
    }

    /// `n` completions of the text prompt sampled from `trainer`'s policy.
    fn learning_batch(&self, trainer: &Trainer<B>, n: usize) -> Result<Vec<Sample>> {
        let mut engine = engine(&self.model)?;
        engine.set_adapter(Some(adapter(trainer)?), trainer.version())?;
        for i in 0..n {
            engine.add_request(RequestId(i as u64), self.request(0, 1000 + i as u64, 4))?;
        }
        let mut out = vec![Vec::new(); n];
        drive(&mut engine, &mut out, |_| false)?;
        Ok((0..n)
            .map(|i| {
                let mut s = sample_of(&self.prompts[0].1, &out[i], if i == 0 { 1.0 } else { 0.0 });
                s.group = Some("g".into());
                s
            })
            .collect())
    }

    /// GRPO on a group with one rewarded completion raises its logprob and
    /// lowers the others'.
    fn learning(&mut self, _settings: &Settings) -> Result<()> {
        let mut trainer = self.trainer(self.lora.clone())?;
        let batch = self.learning_batch(&trainer, 4)?;
        let total = |t: &Trainer<B>| -> Result<Vec<f64>> {
            Ok(t.logprobs(&batch)?.iter().map(|lp| lp.iter().map(|&x| f64::from(x)).sum()).collect())
        };
        let before = total(&trainer)?;
        let mut finite = true;
        for _ in 0..3 {
            let r = trainer.step(&batch)?;
            finite &= r.loss.loss.is_finite() && r.optim.grad_norm.is_finite();
        }
        let after = total(&trainer)?;
        self.check("learning: finite steps".into(), finite, "non-finite loss or gradient norm");
        // Gains go in the name: a check's value is an error (0 when passing).
        let up = after[0] - before[0];
        let why = format!("logprob {before:?} -> {after:?}");
        self.check(format!("learning: rewarded completion ({up:+.3} nats)"), up > 0.0, &why);
        let others = |v: &[f64]| v[1..].iter().sum::<f64>();
        let down = others(&before) - others(&after);
        self.check(format!("learning: unrewarded completions ({:+.3} nats)", -down), down > 0.0, &why);
        Ok(())
    }

    fn save(&mut self) -> Result<()> {
        let mut trainer = self.trainer(self.lora.clone())?;
        let batch = self.learning_batch(&trainer, 2)?;
        trainer.step(&batch)?;
        let dir = std::env::temp_dir().join(format!("archon-train-suite-{}-{}", std::process::id(), B::NAME));
        std::fs::create_dir_all(&dir)?;
        let res = (|| -> Result<(Lora<B>, u64)> {
            trainer.save(&dir)?;
            Ok((Lora::<B>::load_peft(&dir, &self.model.adapter_sites())?, Trainer::<B>::saved_version(&dir)?))
        })();
        let _ = std::fs::remove_dir_all(&dir);
        let (loaded, version) = res?;
        let flat = |l: &Lora<B>| -> Result<Vec<f32>> {
            Ok(l.tensors().map(|t| t.to_vec_f32()).collect::<Result<Vec<_>>>()?.concat())
        };
        self.report.compare("save: PEFT round trip", &flat(&loaded)?, &flat(&trainer.lora()?)?, EXACT);
        self.check("save: version".into(), version == trainer.version(), "saved version differs");
        Ok(())
    }

    fn swap_validation(&mut self) -> Result<()> {
        let sites = self.model.adapter_sites();
        let wrong = Lora::<Grad<B>>::init(test_lora_config(), &sites[1..], 1)?;
        let mut engine = engine(&self.model)?;
        let refused = engine.set_adapter(Some(Arc::new(wrong)), 9).is_err();
        let unchanged = engine.policy_version() == 0;
        self.check("swap: wrong site list refused".into(), refused && unchanged, "accepted a mismatched adapter");
        Ok(())
    }

    fn check(&mut self, name: String, ok: bool, why: &str) {
        self.check_value(name, ok, 0.0, why);
    }

    fn check_value(&mut self, name: String, ok: bool, value: f32, why: &str) {
        if ok {
            self.report.pass(name, value, EXACT);
        } else {
            self.report.fail(name, value, EXACT, why);
        }
    }
}
