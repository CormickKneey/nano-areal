use archon_core::{DType, Error, HostData, MemoryWeights, PrefixNaming};
use archon_nn::Weights;
use archon_reference::Reference;

fn source() -> MemoryWeights {
    let mut src = MemoryWeights::new();
    src.insert("model.norm.weight", HostData::F32(&[1.0 + 1.0 / 512.0, 2.0]), &[2]).unwrap();
    src.insert("model.ids", HostData::I32(&[3, -4]), &[2]).unwrap();
    src.insert("stored.proj.weight", HostData::F32(&[1., 2., 3., 4., 5., 6.]), &[2, 3]).unwrap();
    src
}

#[test]
fn paths_join_nested_prefixes_with_dots() {
    let src = source();
    let vb = Weights::<Reference>::new(&src, DType::F32);
    assert_eq!(vb.path("x"), "x");
    let nested = vb.pp("model").pp("layers").pp(3);
    assert_eq!(nested.path("mlp.weight"), "model.layers.3.mlp.weight");
    assert_eq!(vb.pp("model").path("norm"), "model.norm");
    assert_eq!(nested.dtype(), DType::F32);
}

#[test]
fn contains_and_get_resolve_names_through_the_naming() {
    let src = source();
    let naming = PrefixNaming::new().rename("canon.", "stored.");
    let vb = Weights::<Reference>::new(&src, DType::F32).with_naming(&naming);
    assert!(vb.contains("canon.proj.weight") && vb.pp("canon.proj").contains("weight"));
    assert!(!vb.contains("stored.proj.bias"));
    let w = vb.pp("canon.proj").get("weight", &[2, 3]).unwrap();
    assert_eq!(w.to_vec_f32().unwrap(), [1., 2., 3., 4., 5., 6.]);
    assert!(Weights::<Reference>::new(&src, DType::F32).contains("stored.proj.weight"));
}

#[test]
fn float_tensors_are_cast_to_the_builder_dtype_and_integers_are_kept() {
    let src = source();
    let vb = Weights::<Reference>::new(&src, DType::BF16).pp("model");
    let norm = vb.get("norm.weight", &[2]).unwrap();
    assert_eq!((norm.dtype(), norm.to_vec_f32().unwrap()), (DType::BF16, vec![1.0, 2.0]));
    let ids = vb.get_any("ids").unwrap();
    assert_eq!((ids.dtype(), ids.to_vec_i32().unwrap()), (DType::I32, vec![3, -4]));
}

#[test]
fn naming_layouts_permute_the_stored_tensor_before_the_shape_check() {
    let src = source();
    let naming = PrefixNaming::new().rename("canon.", "stored.").permuted("canon.proj.weight", &[1, 0]);
    let vb = Weights::<Reference>::new(&src, DType::F32).with_naming(&naming);
    let w = vb.get("canon.proj.weight", &[3, 2]).unwrap();
    assert_eq!(w.to_vec_f32().unwrap(), [1., 4., 2., 5., 3., 6.]);
    assert!(matches!(vb.get("canon.proj.weight", &[2, 3]), Err(Error::Weights(_))));
}

#[test]
fn load_failures_are_weights_errors_naming_canonical_and_stored_paths() {
    let src = source();
    let naming = PrefixNaming::new().rename("canon.", "stored.").permuted("canon.proj.weight", &[0, 1, 2]);
    let vb = Weights::<Reference>::new(&src, DType::F32).with_naming(&naming);
    let cases = [
        (vb.get("model.norm.weight", &[3]), "model.norm.weight: expected shape [3], found [2]"),
        (vb.get_any("model.missing"), "model.missing: "),
        (vb.get_any("canon.missing"), "canon.missing (stored as stored.missing): "),
        (vb.get_any("canon.proj.weight"), "canon.proj.weight (stored as stored.proj.weight): "),
    ];
    for (r, prefix) in cases {
        match r {
            Err(Error::Weights(m)) => assert!(m.starts_with(prefix), "{m}"),
            other => panic!("{prefix}: {other:?}"),
        }
    }
}
