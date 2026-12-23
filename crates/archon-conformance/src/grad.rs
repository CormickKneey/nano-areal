//! The gradient suite: [`Grad<B>`]'s backward rules, and whole-model LoRA
//! gradients, against central finite differences of the reference forward.
//!
//! * [`check_ops`] — every f32 case of the operator suite: the vector-Jacobian
//!   product of `Grad<B>` for a random cotangent `r`, projected on random
//!   directions per input, against the Richardson-extrapolated central
//!   difference of `sum(op(x) * r)` on `archon-reference` (f64 sums).
//!   Operators without a gradient must refuse a tracked input.
//! * [`check_model`] — a fixture model with a non-trivial LoRA adapter:
//!   [`Trainer::loss_and_grads`] projected on random directions against
//!   finite differences of the trainer's own loss, per media kind; and the
//!   gradients must not depend on micro-batching or head chunking.

use std::path::Path;
use std::sync::Arc;

use archon_core::{Backend, DType, Error, HostData, HostTensor, MediaInput, Model, Result, SafetensorsStore, Tensor};
use archon_engine::MediaItem;
use archon_reference::Reference;
use archon_train::loss::{LossConfig, LossKind};
use archon_train::{GTensor, Grad, Lora, LoraConfig, Sample, Tape, TrainConfig, Trainer};

use crate::backend::{Case, Input, Op, apply, cases, run};
use crate::model::{Manifest, load_fixture, read_f32, read_i32};
use crate::{Report, Rng, Tol};

/// Directions per input.
const DIRECTIONS: usize = 2;
/// Finite-difference step (Richardson pairs `h`, `h/2`).
const STEP: f64 = 1e-2;

/// The operator gradient suite for `Grad<B>`.
pub fn check_ops<B: Backend>() -> Report {
    check_ops_seeded::<B>(0x6EAD_C0DE)
}

pub fn check_ops_seeded<B: Backend>(seed: u64) -> Report {
    let mut report = Report::new(format!("grad({}) vs finite differences", B::NAME));
    let mut rng = Rng::new(seed);
    for case in cases(seed).into_iter().chain(extra_cases(&mut Rng::new(seed ^ 0xE47A))) {
        if !all_f32(&case) {
            continue;
        }
        match differentiable(&case.op, case.inputs.len()) {
            Some(d) if d.is_empty() => continue,
            Some(d) => check_case::<B>(&mut report, &mut rng, &case, &d),
            None => check_refusal::<B>(&mut report, &case),
        }
    }
    report
}

/// Square and small cases that the random operator list may miss.
fn extra_cases(r: &mut Rng) -> Vec<Case> {
    let f = |r: &mut Rng, s: &[usize]| Input::random(r, s, DType::F32, -1.0, 1.0);
    let tol = Tol::new(0.0, 0.0);
    vec![
        Case {
            name: "matmul square (4,4)@(4,3)".into(),
            op: Op::Matmul,
            inputs: vec![f(r, &[4, 4]), f(r, &[4, 3])],
            tol,
        },
        Case {
            name: "sdpa causal gqa".into(),
            op: Op::Sdpa { scale: 0.5, mask: crate::backend::Mask::Causal },
            inputs: vec![f(r, &[1, 4, 5, 4]), f(r, &[1, 2, 5, 4]), f(r, &[1, 2, 5, 4])],
            tol,
        },
        // More query rows than one backward block, keys beyond the queries:
        // the causal block trimming and its zero padding.
        Case {
            name: "sdpa causal blocks (300 rows, 310 keys)".into(),
            op: Op::Sdpa { scale: 0.5, mask: crate::backend::Mask::Causal },
            inputs: vec![f(r, &[1, 2, 300, 4]), f(r, &[1, 1, 310, 4]), f(r, &[1, 1, 310, 4])],
            tol,
        },
        // Head dim 64 and more than 8 query rows: fused backends' kernels.
        Case {
            name: "sdpa causal gqa d64".into(),
            op: Op::Sdpa { scale: 0.125, mask: crate::backend::Mask::Causal },
            inputs: vec![f(r, &[1, 4, 16, 64]), f(r, &[1, 2, 20, 64]), f(r, &[1, 2, 20, 64])],
            tol,
        },
    ]
}

fn all_f32(case: &Case) -> bool {
    let out_float = match &case.op {
        Op::Cast(dt) => *dt == DType::F32,
        Op::Full { .. } => false,
        _ => true,
    };
    out_float
        && case.inputs.iter().any(|i| i.dtype == DType::F32)
        && case.inputs.iter().all(|i| !i.dtype.is_float() || i.dtype == DType::F32)
}

/// Inputs with a gradient (`None`: `Grad` must refuse tracked inputs).
fn differentiable(op: &Op, n: usize) -> Option<Vec<usize>> {
    use archon_core::{BinaryOp, ReduceOp, UnaryOp};
    Some(match op {
        // Backward kernels are checked against the reference, not differentiated.
        Op::Full { .. } | Op::SdpaBackward { .. } => vec![],
        Op::Cast(_)
        | Op::Reshape(_)
        | Op::Permute(_)
        | Op::Slice { .. }
        | Op::BroadcastTo(_)
        | Op::Softmax(_)
        | Op::Gather
        | Op::Rope
        | Op::QuantizedMatmul(_)
        | Op::QuantizedMatmulRev(_) => vec![0],
        Op::Unary(UnaryOp::GeluErf) | Op::Glu(UnaryOp::GeluErf) => return None,
        Op::Binary(BinaryOp::Maximum | BinaryOp::Minimum) | Op::Reduce(ReduceOp::Max, ..) => return None,
        Op::Unary(_) | Op::Reduce(..) => vec![0],
        Op::Binary(_) | Op::Matmul | Op::RmsNorm(_) | Op::RmsNormRope(_) | Op::Glu(_) => vec![0, 1],
        Op::Concat(_) | Op::Linear | Op::AddRmsNorm(_) | Op::LayerNorm { .. } | Op::Sdpa { .. } => (0..n).collect(),
        Op::Dequantize(_) | Op::QuantizedGather(_) | Op::ScatterRows | Op::PagedAttention { .. } => return None,
    })
}

fn upload_tracked<B: Backend>(case: &Case, tape: &Tape<B>, track: &[usize]) -> Result<Vec<GTensor<B>>> {
    case.inputs
        .iter()
        .enumerate()
        .map(|(i, inp)| {
            let v = inp.upload::<B>()?;
            if track.contains(&i) { tape.input(v) } else { Ok(GTensor::constant(v)) }
        })
        .collect()
}

fn check_refusal<B: Backend>(report: &mut Report, case: &Case) {
    let tol = Tol::new(0.0, 0.0);
    let name = format!("{} (refuses)", case.name);
    let float: Vec<usize> = (0..case.inputs.len()).filter(|&i| case.inputs[i].dtype.is_float()).collect();
    let res = Tape::<B>::start().and_then(|tape| {
        let ins = upload_tracked(case, &tape, &float)?;
        apply::<Grad<B>>(&case.op, &ins).map(|_| ())
    });
    match res {
        Err(Error::Unsupported(_)) => report.pass(name, 0.0, tol),
        Err(e) => report.fail(name, f32::INFINITY, tol, format!("expected an unsupported error, got {e}")),
        Ok(()) => report.fail(name, f32::INFINITY, tol, "recorded an operator that has no gradient rule"),
    }
}

fn host_f32<B: Backend>(t: &B::Tensor) -> Result<Vec<f32>> {
    if B::dtype(t) == DType::F32 { B::to_host_f32(t) } else { B::to_host_f32(&B::cast(t, DType::F32)?) }
}

/// `sum(op(inputs) * r)` on the reference, in f64.
fn objective(case: &Case, r: &[f32]) -> Result<(f64, f64)> {
    let (_, _, out) = run::<Reference>(case)?;
    let dot = out.iter().zip(r).map(|(&o, &r)| f64::from(o) * f64::from(r)).sum();
    let mag = out.iter().zip(r).map(|(&o, &r)| (f64::from(o) * f64::from(r)).abs()).sum();
    Ok((dot, mag))
}

/// The output cotangent and each input's gradient (`None`: untracked).
type Analytic = (Vec<f32>, Vec<Option<Vec<f32>>>);

fn check_case<B: Backend>(report: &mut Report, rng: &mut Rng, case: &Case, track: &[usize]) {
    let name = |k: usize| format!("{} d/d input {k}", case.name);
    let mut analytic = || -> Result<Analytic> {
        let tape = Tape::<B>::start()?;
        let ins = upload_tracked(case, &tape, track)?;
        let out = apply::<Grad<B>>(&case.op, &ins)?;
        let shape = B::shape(out.value());
        let n: usize = shape.iter().product();
        let r = rng.vec(n, -1.0, 1.0);
        let seed = B::cast(&B::from_host(HostData::F32(&r), &shape)?, B::dtype(out.value()))?;
        let grads = tape.backward(&[(&out, seed)])?;
        let gs =
            (0..case.inputs.len()).map(|k| grads.get(&ins[k]).map(host_f32::<B>).transpose()).collect::<Result<_>>()?;
        Ok((r, gs))
    };
    let (r, grads) = match analytic() {
        Ok(x) => x,
        Err(e) => {
            report.fail(name(track[0]), f32::INFINITY, Tol::new(0.0, 0.0), format!("backward failed: {e}"));
            return;
        }
    };
    let base: Vec<Input> = match case.inputs.iter().map(Input::contiguous).collect::<Result<_>>() {
        Ok(b) => b,
        Err(e) => {
            report.fail(name(track[0]), f32::INFINITY, Tol::new(0.0, 0.0), format!("input: {e}"));
            return;
        }
    };
    for &k in track {
        let numel = base[k].values.len();
        let g = grads[k].clone().unwrap_or_else(|| vec![0.0; numel]);
        let mut worst = (0.0f64, true, String::new());
        for _ in 0..DIRECTIONS {
            let d = rng.vec(numel, -1.0, 1.0);
            let a: f64 = g.iter().zip(&d).map(|(&g, &d)| f64::from(g) * f64::from(d)).sum();
            let scale: f64 = g.iter().zip(&d).map(|(&g, &d)| (f64::from(g) * f64::from(d)).abs()).sum();
            let at = |h: f64| -> Result<(f64, f64)> {
                let mut c = Case { inputs: base.clone(), ..case.clone() };
                c.inputs[k].values.iter_mut().zip(&d).for_each(|(v, &d)| *v += h * f64::from(d));
                objective(&c, &r)
            };
            let diff = |h: f64| -> Result<(f64, f64)> {
                let ((p, mp), (m, mm)) = (at(h)?, at(-h)?);
                Ok(((p - m) / (2.0 * h), mp.max(mm)))
            };
            let num =
                diff(STEP).and_then(|(d1, m1)| diff(STEP / 2.0).map(|(d2, m2)| ((4.0 * d2 - d1) / 3.0, m1.max(m2))));
            match num {
                Ok((n, mag)) => {
                    // f32 rounding of the outputs bounds the difference quotient's precision.
                    let noise = 4.0 * f64::from(f32::EPSILON) * mag / STEP;
                    let err = (a - n).abs();
                    let ok = err <= 2e-3 * scale + noise + 1e-6;
                    if !ok || err > worst.0 {
                        worst =
                            (err, worst.1 && ok, format!("analytic {a:.6e} vs numeric {n:.6e} (scale {scale:.3e})"));
                    }
                }
                Err(e) => worst = (f64::INFINITY, false, format!("forward failed: {e}")),
            }
        }
        let tol = Tol::new(0.0, 2e-3);
        if worst.1 {
            report.pass(name(k), worst.0 as f32, tol);
        } else {
            report.fail(name(k), worst.0 as f32, tol, worst.2);
        }
    }
}

// ---- whole-model gradients --------------------------------------------------------------

/// The fixture's cases (named) as training samples: the prompt, its media,
/// and the recorded continuation as the completion (its first token
/// unscored), one advantage group.
pub fn fixture_samples(dir: &Path, manifest: &Manifest) -> Result<Vec<(String, Sample)>> {
    manifest
        .cases
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            let store = SafetensorsStore::open(dir.join(&spec.file))?;
            let tokens: Vec<u32> = read_i32(&store, "input_ids")?.into_iter().map(|t| t as u32).collect();
            let media = spec
                .media
                .iter()
                .enumerate()
                .map(|(m, meta)| {
                    let (shape, data) = read_f32(&store, &format!("media.{m}.pixels"))?;
                    Ok(MediaItem::new(MediaInput { meta: *meta, data: HostTensor::new(shape, data)? }))
                })
                .collect::<Result<_>>()?;
            let c = tokens.len() - spec.prompt_len;
            let mask = (0..c).map(|j| if j == 0 { 0.0 } else { 1.0 }).collect();
            let sample = Sample {
                tokens,
                media,
                prompt_len: spec.prompt_len,
                mask,
                behavior: None,
                reward: i as f64 * 0.5 - 1.0,
                group: Some("g".into()),
                advantage: None,
            };
            Ok((spec.name.clone(), sample))
        })
        .collect()
}

/// Every adapter site of the model, rank 4.
pub fn test_lora_config() -> LoraConfig {
    LoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            .map(String::from)
            .to_vec(),
    }
}

fn perturbed<B: Backend>(lora: &Lora<B>, dirs: &[Vec<f32>], h: f64) -> Result<Lora<B>> {
    let mut it = dirs.iter();
    lora.map(|t| {
        let d = it.next().ok_or_else(|| Error::invalid("direction count"))?;
        t.add(&Tensor::from_f32(d, &t.shape())?.mul_scalar(h)?)
    })
}

/// LoRA gradients of a fixture model on `B` (f32) against finite
/// differences, per sample and for the whole batch; micro-batch and head
/// chunk invariance.
pub fn check_model<B: Backend>(dir: impl AsRef<Path>) -> Result<Report> {
    let dir = dir.as_ref();
    let (manifest, model) = load_fixture::<Grad<B>>(dir)?;
    let model: Arc<dyn Model<Grad<B>>> = Arc::from(model);
    let lora = Lora::<B>::init_with(test_lora_config(), &model.adapter_sites(), 11, 0.05)?;
    let (names, mut samples): (Vec<String>, Vec<Sample>) = fixture_samples(dir, &manifest)?.into_iter().unzip();
    let cfg = TrainConfig {
        loss: LossConfig { kind: LossKind::Grpo, kl_coef: 0.05, ..LossConfig::default() },
        temperature: 0.8,
        ..TrainConfig::default()
    };
    let mut report = Report::new(format!("grad({}) model {} LoRA vs finite differences", B::NAME, manifest.family));
    let trainer = Trainer::new(model.clone(), lora.clone(), cfg.clone())?;
    // Fixed behavior logprobs make the loss a function of the adapter alone.
    let lp = trainer.logprobs(&samples)?;
    for (s, lp) in samples.iter_mut().zip(lp) {
        s.behavior = Some(lp);
    }

    let mut rng = Rng::new(0x10FA);
    // Alone, a sample's advantage is given (a group of one has none).
    let mut groups: Vec<(String, Vec<Sample>)> = names
        .iter()
        .zip(&samples)
        .map(|(n, s)| (n.clone(), vec![Sample { group: None, advantage: Some(0.7), ..s.clone() }]))
        .collect();
    groups.push(("batch".into(), samples.clone()));
    for (name, batch) in &groups {
        let g = trainer.loss_and_grads(batch)?;
        let grads: Vec<Vec<f32>> = g.grads.iter().map(Tensor::to_vec_f32).collect::<Result<_>>()?;
        let values: Vec<Vec<f32>> = lora.tensors().map(Tensor::to_vec_f32).collect::<Result<_>>()?;
        let mut worst = (0.0f64, true, String::new());
        for _ in 0..DIRECTIONS {
            let dirs: Vec<Vec<f32>> = values
                .iter()
                .map(|v| {
                    let rms = (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt().max(1e-3);
                    rng.vec(v.len(), -rms, rms)
                })
                .collect();
            let a: f64 = grads
                .iter()
                .zip(&dirs)
                .flat_map(|(g, d)| g.iter().zip(d))
                .map(|(&g, &d)| f64::from(g) * f64::from(d))
                .sum();
            let scale: f64 = grads
                .iter()
                .zip(&dirs)
                .flat_map(|(g, d)| g.iter().zip(d))
                .map(|(&g, &d)| (f64::from(g) * f64::from(d)).abs())
                .sum();
            let loss_at = |h: f64| -> Result<f64> {
                let t = Trainer::new(model.clone(), perturbed(&lora, &dirs, h)?, cfg.clone())?;
                Ok(t.loss_and_grads(batch)?.loss.loss)
            };
            let diff = |h: f64| -> Result<f64> { Ok((loss_at(h)? - loss_at(-h)?) / (2.0 * h)) };
            let h = 0.05;
            let n = (4.0 * diff(h / 2.0)? - diff(h)?) / 3.0;
            let err = (a - n).abs();
            let ok = err <= 1e-2 * scale + 1e-5;
            if !ok || err > worst.0 {
                worst = (err, worst.1 && ok, format!("analytic {a:.6e} vs numeric {n:.6e} (scale {scale:.3e})"));
            }
        }
        let tol = Tol::new(1e-5, 1e-2);
        if worst.1 {
            report.pass(format!("lora grad {name}"), worst.0 as f32, tol);
        } else {
            report.fail(format!("lora grad {name}"), worst.0 as f32, tol, worst.2);
        }
    }

    // The packing of a step must not change its gradients.
    let base = trainer.loss_and_grads(&samples)?;
    let want: Vec<f32> = base.grads.iter().map(Tensor::to_vec_f32).collect::<Result<Vec<_>>>()?.concat();
    // Reassociation noise relative to the largest entry (backends pick kernels
    // by shape); a packing bug is off by O(|g|).
    let gmax = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    for (name, mb, rows) in [("one sequence per micro-batch", 1, 512), ("head chunks of 3 rows", 4096, 3)] {
        let cfg = TrainConfig { micro_batch_tokens: mb, head_rows: rows, ..cfg.clone() };
        let t = Trainer::new(model.clone(), lora.clone(), cfg)?;
        let g = t.loss_and_grads(&samples)?;
        let got: Vec<f32> = g.grads.iter().map(Tensor::to_vec_f32).collect::<Result<Vec<_>>>()?.concat();
        let tol = Tol::new(1e-6 + 1e-4 * gmax, 1e-4);
        report.compare(format!("{name}: gradients"), &got, &want, tol);
        let dl = (g.loss.loss - base.loss.loss).abs() as f32;
        if dl <= 1e-6 * (1.0 + base.loss.loss.abs() as f32) {
            report.pass(format!("{name}: loss"), dl, tol);
        } else {
            report.fail(format!("{name}: loss"), dl, tol, format!("{} vs {}", g.loss.loss, base.loss.loss));
        }
    }
    Ok(report)
}
