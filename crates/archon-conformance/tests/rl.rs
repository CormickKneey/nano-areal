//! The RL runtime on the reference: a sync run trains exactly the tokens it
//! sampled (bit for bit), two seeded runs are byte-identical, async runs stay
//! within the staleness bound, and the toy reward rises.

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
