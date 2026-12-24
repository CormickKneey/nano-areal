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

#[test]
fn grad_reference_lora_gradients_qwen2_5_omni() {
    let report = grad::check_model::<Reference>(fixture_dir("tiny-qwen2.5-omni")).expect("grad run");
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn reference_train_suite_is_exact_qwen2_5_omni() {
    let report = train::check_fixture::<Reference>(fixture_dir("tiny-qwen2.5-omni"), &train::Settings::new(true))
        .expect("train run");
    println!("{}", report.details());
    report.assert_ok();
}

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
