//! The reference backend against itself (trivial for primitives, real for the
//! default fused compositions) and against the HF golden fixtures.

use archon_conformance::{backend, fixture_dir, model};
use archon_reference::Reference;

#[test]
fn reference_backend_suite() {
    let report = backend::check_all::<Reference>();
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn reference_matches_hf_tiny_qwen3_vl() {
    let report = model::check_fixture::<Reference>(fixture_dir("tiny-qwen3-vl")).expect("fixture run");
    println!("{}", report.details());
    report.assert_ok();
}
