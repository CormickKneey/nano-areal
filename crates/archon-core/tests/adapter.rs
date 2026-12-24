use archon_core::{Adapter, AdapterSite, DType, Error, RowMasked, Tensor, check_adapter};
use archon_reference::Reference;

type T = Tensor<Reference>;

fn site(name: &str) -> AdapterSite {
    AdapterSite { name: name.into(), d_in: 4, d_out: 8 }
}

#[test]
fn adapter_site_module_is_the_last_path_component() {
    for (name, module) in [
        ("model.layers.3.self_attn.q_proj", "q_proj"),
        ("lm_head", "lm_head"),
        ("visual.blocks.0.mlp.fc1", "fc1"),
        ("", ""),
        ("a.", ""),
    ] {
        assert_eq!(site(name).module(), module, "{name}");
    }
}

#[test]
fn adapter_site_layer_is_the_index_after_layers() {
    for (name, layer) in [
        ("model.layers.3.self_attn.q_proj", Some(3)),
        ("model.language_model.layers.27.mlp.down_proj", Some(27)),
        ("layers.0", Some(0)),
        ("visual.blocks.0.mlp.fc1", None),
        ("model.layers", None),
        ("model.layers.x.mlp", None),
        ("model.layers.-1.mlp", None),
        ("lm_head", None),
    ] {
        assert_eq!(site(name).layer(), layer, "{name}");
    }
}

struct Scale {
    sites: usize,
    factor: f64,
}

impl Adapter<Reference> for Scale {
    fn num_sites(&self) -> usize {
        self.sites
    }
    fn delta(&self, site: usize, x: &T) -> archon_core::Result<Option<T>> {
        if site == 0 { Ok(None) } else { x.mul_scalar(self.factor).map(Some) }
    }
}

#[test]
fn check_adapter_requires_one_site_per_model_site() {
    let a = Scale { sites: 3, factor: 1.0 };
    assert!(check_adapter::<Reference>(None, 5).is_ok());
    assert!(check_adapter::<Reference>(Some(&a as &dyn Adapter<Reference>), 3).is_ok());
    for sites in [0, 2, 4] {
        assert!(
            matches!(check_adapter::<Reference>(Some(&a as &dyn Adapter<Reference>), sites), Err(Error::Invalid(_))),
            "{sites}"
        );
    }
}

#[test]
fn row_masked_zeroes_the_delta_of_unadapted_rows() {
    let inner = Scale { sites: 2, factor: 2.0 };
    let masked = RowMasked::<Reference>::new(&inner, &[true, false, true]);
    assert_eq!(masked.num_sites(), 2);
    let x = T::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap();
    let d = masked.delta(1, &x).unwrap().unwrap();
    assert_eq!((d.shape(), d.to_vec_f32().unwrap()), (vec![3, 2], vec![2.0, 4.0, 0.0, 0.0, 10.0, 12.0]));
    let again = masked.delta(1, &x.mul_scalar(-1.0).unwrap()).unwrap().unwrap();
    assert_eq!(again.to_vec_f32().unwrap(), [-2.0, -4.0, 0.0, 0.0, -10.0, -12.0]);
    assert!(masked.delta(0, &x).unwrap().is_none());
}

#[test]
fn row_masked_follows_the_delta_rank_and_dtype() {
    let inner = Scale { sites: 2, factor: 1.0 };
    let masked = RowMasked::<Reference>::new(&inner, &[false, true]);
    let x3 = T::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 1, 2]).unwrap();
    assert_eq!(masked.delta(1, &x3).unwrap().unwrap().to_vec_f32().unwrap(), [0.0, 0.0, 3.0, 4.0]);
    let bf = x3.reshape(&[2, 2]).unwrap().cast(DType::BF16).unwrap();
    let d = masked.delta(1, &bf).unwrap().unwrap();
    assert_eq!((d.dtype(), d.to_vec_f32().unwrap()), (DType::BF16, vec![0.0, 0.0, 3.0, 4.0]));
}

#[test]
fn row_masked_rejects_deltas_with_another_row_count_as_a_shape_error() {
    let inner = Scale { sites: 2, factor: 1.0 };
    let masked = RowMasked::<Reference>::new(&inner, &[true, false]);
    for x in [T::zeros(&[3, 2], DType::F32).unwrap(), T::scalar(1.0, DType::F32).unwrap()] {
        assert!(matches!(masked.delta(1, &x), Err(Error::Shape(_))), "{x:?}");
    }
    let none = RowMasked::<Reference>::new(&inner, &[]);
    assert!(matches!(none.delta(1, &T::zeros(&[1, 2], DType::F32).unwrap()), Err(Error::Shape(_))));
    assert!(none.delta(0, &T::zeros(&[1, 2], DType::F32).unwrap()).unwrap().is_none());
}
