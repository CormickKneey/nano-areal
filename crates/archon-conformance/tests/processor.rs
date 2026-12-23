//! archon's request processor against the HF processor oracle.

use archon_conformance::fixture_dir;
use archon_conformance::processor;

#[test]
fn qwen3_vl_processor_matches_hf() {
    let report = processor::check_fixture(fixture_dir("processor/qwen3-vl")).unwrap();
    eprint!("{}", report.details());
    report.assert_ok();
}

#[test]
fn qwen2_5_omni_processor_matches_hf() {
    let report = processor::check_fixture(fixture_dir("processor/qwen2.5-omni")).unwrap();
    eprint!("{}", report.details());
    report.assert_ok();
}
