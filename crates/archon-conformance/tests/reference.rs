//! The reference backend against itself (trivial for primitives, real for the
//! default fused compositions) and against the HF golden fixtures.

use archon_conformance::{backend, engine, fixture_dir, kv, model};
use archon_core::{DType, HostData, MemoryWeights, SafetensorsStore, WeightSource};
use archon_models::LoadOptions;
use archon_reference::Reference;

#[test]
fn reference_backend_suite() {
    let report = backend::check_all::<Reference>();
    println!("{}", report.details());
    report.assert_ok();
}

/// On the reference, paged attention is the dense computation bit for bit.
#[test]
fn reference_kv_suite_is_exact() {
    let report = kv::check_all::<Reference>();
    println!("{}", report.details());
    report.assert_ok();
    let inexact: Vec<_> = report.checks.iter().filter(|c| c.max_abs != 0.0).map(|c| &c.name).collect();
    assert!(inexact.is_empty(), "paged != dense exactly: {inexact:?}");
}

/// On the reference, serving through the engine is bit-identical to a solo
/// dense decode, whatever the batch, chunking, caching or preemption.
#[test]
fn reference_engine_suite_is_exact() {
    let report = engine::check_fixture::<Reference>(fixture_dir("tiny-qwen3-vl"), &engine::Settings::new(true))
        .expect("engine run");
    println!("{}", report.details());
    report.assert_ok();
}

/// The same with audio, video soundtracks (TMRoPE interleave) and the
/// audio encoder's own budget.
#[test]
fn reference_engine_suite_is_exact_qwen2_5_omni() {
    let report = engine::check_fixture::<Reference>(fixture_dir("tiny-qwen2.5-omni"), &engine::Settings::new(true))
        .expect("engine run");
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn reference_matches_hf_tiny_qwen3_vl() {
    let report = model::check_fixture::<Reference>(fixture_dir("tiny-qwen3-vl")).expect("fixture run");
    println!("{}", report.details());
    report.assert_ok();
}

/// The tiny checkpoint rewritten the way mlx-vlm converts Qwen3-VL (renamed
/// prefixes, channels-last patch conv) must load to the same model.
#[test]
fn reference_matches_hf_tiny_qwen3_vl_in_mlx_dialect() {
    let dir = fixture_dir("tiny-qwen3-vl");
    let store = SafetensorsStore::open(&dir).unwrap();
    let mut converted = MemoryWeights::new();
    for name in store.names() {
        let view = store.view(name).unwrap();
        let stored = [("model.language_model.", "language_model.model."), ("model.visual.", "vision_tower.")]
            .iter()
            .find_map(|(from, to)| name.strip_prefix(from).map(|rest| format!("{to}{rest}")))
            .unwrap_or_else(|| name.to_string());
        if name == "model.visual.patch_embed.proj.weight" {
            // (o, C, T, P, Q) -> (o, T, P, Q, C)
            let &[o, c, t, p, q] = view.shape else { panic!("patch conv shape {:?}", view.shape) };
            let src = view.host().to_f32().unwrap();
            let inner = t * p * q;
            let mut dst = vec![0f32; src.len()];
            for oi in 0..o {
                for ci in 0..c {
                    for k in 0..inner {
                        dst[(oi * inner + k) * c + ci] = src[(oi * c + ci) * inner + k];
                    }
                }
            }
            converted.insert(stored, HostData::F32(&dst), &[o, t, p, q, c]).unwrap();
        } else {
            converted.insert(stored, view.host(), view.shape).unwrap();
        }
    }
    assert!(!converted.contains("model.language_model.embed_tokens.weight"));
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let model =
        archon_models::load_source::<Reference>(&config, &converted, &LoadOptions { dtype: DType::F32 }).unwrap();
    let report = model::check_model(&dir, model.as_ref(), model::FixtureTol::F32).expect("fixture run");
    println!("{}", report.details());
    report.assert_ok();
}

#[test]
fn reference_matches_hf_tiny_qwen2_5_omni() {
    let report = model::check_fixture::<Reference>(fixture_dir("tiny-qwen2.5-omni")).expect("fixture run");
    println!("{}", report.details());
    report.assert_ok();
}
