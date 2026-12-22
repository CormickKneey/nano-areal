//! The training backend and the trainer on the reference: `Grad<Reference>`
//! passes the operator suite (its forward is the wrapped backend's), its
//! backward rules and the model's LoRA gradients match finite differences,
//! and the trainer's logprobs are the engine's bit for bit.

use archon_conformance::{backend, fixture_dir, grad, train};
use archon_reference::Reference;
use archon_train::Grad;

#[test]
fn grad_reference_backend_suite() {
    let report = backend::check_all::<Grad<Reference>>();
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn grad_reference_backward_rules() {
    let report = grad::check_ops::<Reference>();
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn grad_reference_lora_gradients() {
    let report = grad::check_model::<Reference>(fixture_dir("tiny-qwen3-vl")).expect("grad run");
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn reference_train_suite_is_exact() {
    let report = train::check_fixture::<Reference>(fixture_dir("tiny-qwen3-vl"), &train::Settings::new(true))
        .expect("train run");
    println!("{}", report.details());
    report.assert_ok();
}

/// A job typed for another backend than the engine's is dropped, not run.
#[test]
fn engine_job_for_another_backend_fails() {
    use archon_core::DType;
    use archon_engine::{Engine, EngineConfig, EngineHandle};
    let load = || {
        let opts = archon_models::LoadOptions { dtype: DType::F32 };
        archon_models::load::<Reference>(fixture_dir("tiny-qwen3-vl"), &opts).map(std::sync::Arc::from)
    };
    let handle = EngineHandle::spawn(EngineConfig::default(), load).unwrap();
    let wrong = handle.job(|e: &mut Engine<Grad<Reference>>| e.policy_version());
    assert!(wrong.blocking_wait().is_err());
    let right = handle.job(|e: &mut Engine<Reference>| e.policy_version());
    assert_eq!(right.blocking_wait().unwrap(), 0);
}
