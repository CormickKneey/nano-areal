use archon_conformance::{fixture_dir, rl};
use archon_reference::Reference;

#[test]
fn reference_rl_suite_is_exact() {
    let report =
        rl::check_fixture::<Reference>(fixture_dir("tiny-qwen3-vl"), &rl::Settings::new(true)).expect("rl run");
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn reference_rl_suite_is_exact_qwen2_5_omni() {
    let report =
        rl::check_fixture::<Reference>(fixture_dir("tiny-qwen2.5-omni"), &rl::Settings::new(true)).expect("rl run");
    println!("{}", report.details());
    report.assert_ok();
}
