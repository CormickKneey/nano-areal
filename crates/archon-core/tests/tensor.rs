use archon_core::{DType, Error, QuantSpec, Tensor, UnaryOp};
use archon_reference::Reference;

type T = Tensor<Reference>;

fn t(values: &[f32], shape: &[usize]) -> T {
    T::from_f32(values, shape).unwrap()
}

fn iota(shape: &[usize]) -> T {
    let n: usize = shape.iter().product();
    t(&(0..n).map(|v| v as f32).collect::<Vec<_>>(), shape)
}

fn is_shape<V: std::fmt::Debug>(r: archon_core::Result<V>) -> bool {
    matches!(r, Err(Error::Shape(_)))
}

#[test]
fn construction_requires_one_value_per_element() {
    assert!(is_shape(T::from_f32(&[1.0, 2.0], &[3])));
    assert_eq!(T::from_i32(&[1], &[]).unwrap().to_vec_i32().unwrap(), [1]);
    assert!(is_shape(T::from_u32(&[], &[1])));
    let e = T::from_f32(&[], &[0, 3]).unwrap();
    assert_eq!((e.shape(), e.numel(), e.rank()), (vec![0, 3], 0, 2));
    let s = T::scalar(1.5, DType::BF16).unwrap();
    assert_eq!((s.shape(), s.dtype(), s.to_vec_f32().unwrap()), (vec![], DType::BF16, vec![1.5]));
    let z = T::zeros(&[2, 2], DType::I32).unwrap();
    assert_eq!((z.dtype(), z.to_vec_i32().unwrap()), (DType::I32, vec![0; 4]));
}

#[test]
fn dim_resolves_negative_axes_and_rejects_out_of_range_axes() {
    let x = iota(&[2, 3, 4]);
    assert_eq!((x.dim(0).unwrap(), x.dim(-1).unwrap(), x.dim(-3).unwrap()), (2, 4, 2));
    assert!(is_shape(x.dim(3)));
    assert!(is_shape(x.dim(-4)));
}

#[test]
fn cast_to_the_same_dtype_keeps_the_values() {
    let x = t(&[1.0, 1.0 + 1.0 / 512.0], &[2]);
    assert_eq!(x.cast(DType::F32).unwrap().to_vec_f32().unwrap(), x.to_vec_f32().unwrap());
    assert_eq!(x.cast(DType::BF16).unwrap().to_vec_f32().unwrap(), [1.0, 1.0]);
}

#[test]
fn reshape_requires_the_same_element_count() {
    let x = iota(&[2, 3]);
    assert_eq!(x.reshape(&[3, 2]).unwrap().to_vec_f32().unwrap(), x.to_vec_f32().unwrap());
    assert_eq!(x.reshape(&[6]).unwrap().shape(), [6]);
    assert!(is_shape(x.reshape(&[4])));
    assert!(is_shape(x.reshape(&[])));
}

#[test]
fn permute_requires_a_permutation_of_the_axes() {
    let x = iota(&[2, 3, 4]);
    let p = x.permute(&[2, 0, 1]).unwrap();
    assert_eq!(p.shape(), [4, 2, 3]);
    assert_eq!(&p.to_vec_f32().unwrap()[..6], [0., 4., 8., 12., 16., 20.]);
    for axes in [&[0, 1][..], &[0, 1, 1], &[0, 1, 3], &[0, 1, 2, 3]] {
        assert!(is_shape(x.permute(axes)), "{axes:?}");
    }
}

#[test]
fn transpose_swaps_two_possibly_negative_axes() {
    let x = iota(&[2, 3]);
    let y = x.transpose(-1, -2).unwrap();
    assert_eq!((y.shape(), y.to_vec_f32().unwrap()), (vec![3, 2], vec![0., 3., 1., 4., 2., 5.]));
    assert!(is_shape(x.transpose(0, 2)));
}

#[test]
fn slice_takes_a_range_along_a_possibly_negative_axis() {
    let x = iota(&[2, 3]);
    assert_eq!(x.slice(-1, 1, 3).unwrap().to_vec_f32().unwrap(), [1., 2., 4., 5.]);
    assert_eq!(x.slice(0, 1, 1).unwrap().shape(), [0, 3]);
    assert_eq!(x.slice(0, 0, 2).unwrap().to_vec_f32().unwrap(), x.to_vec_f32().unwrap());
    for (axis, start, end) in [(0, 2, 1), (1, 0, 4), (2, 0, 1), (-3, 0, 1)] {
        assert!(is_shape(x.slice(axis, start, end)), "{axis} {start}..{end}");
    }
}

#[test]
fn concat_joins_along_an_axis_and_needs_at_least_one_tensor() {
    let x = iota(&[2, 3]);
    let parts = [x.slice(1, 0, 1).unwrap(), x.slice(1, 1, 3).unwrap()];
    assert_eq!(T::concat(&[&parts[0], &parts[1]], -1).unwrap().to_vec_f32().unwrap(), x.to_vec_f32().unwrap());
    assert_eq!(T::concat(&[&x], 0).unwrap().to_vec_f32().unwrap(), x.to_vec_f32().unwrap());
    assert!(is_shape(T::concat(&[], 0)));
    assert!(is_shape(T::concat(&[&x], 2)));
}

#[test]
fn binary_ops_require_one_dtype() {
    let (a, b) = (t(&[1.0], &[1]), T::from_i32(&[1], &[1]).unwrap());
    assert!(matches!(a.add(&b), Err(Error::DType(_))));
    assert!(matches!(a.mul(&a.cast(DType::BF16).unwrap()), Err(Error::DType(_))));
    let x = iota(&[2, 2]);
    assert_eq!(x.add_scalar(0.5).unwrap().to_vec_f32().unwrap(), [0.5, 1.5, 2.5, 3.5]);
    assert_eq!(x.mul_scalar(-2.0).unwrap().to_vec_f32().unwrap(), [0.0, -2.0, -4.0, -6.0]);
    assert_eq!(x.unary(UnaryOp::Neg).unwrap().to_vec_f32().unwrap(), x.neg().unwrap().to_vec_f32().unwrap());
}

#[test]
fn reductions_resolve_negative_axes() {
    let x = iota(&[2, 3]);
    assert_eq!(x.sum(-1, false).unwrap().to_vec_f32().unwrap(), [3.0, 12.0]);
    assert_eq!(x.max(0, true).unwrap().shape(), [1, 3]);
    assert_eq!(x.mean(-2, false).unwrap().to_vec_f32().unwrap(), [1.5, 2.5, 3.5]);
    assert!(is_shape(x.sum(2, false)));
    assert!(is_shape(x.softmax(-3)));
}

#[test]
fn matmul_requires_rank_2_and_matching_inner_dims() {
    let (a, b) = (iota(&[2, 3]), iota(&[3, 4]));
    assert_eq!(a.matmul(&b).unwrap().shape(), [2, 4]);
    assert!(is_shape(a.matmul(&iota(&[2, 4]))));
    assert!(is_shape(iota(&[3]).matmul(&b)));
    assert!(is_shape(a.matmul(&iota(&[3]))));
}

#[test]
fn gather_requires_a_rank_2_table_and_integer_ids() {
    let table = iota(&[3, 2]);
    let ids = T::from_i32(&[2, 0, 2], &[3]).unwrap();
    assert_eq!(table.gather(&ids).unwrap().to_vec_f32().unwrap(), [4., 5., 0., 1., 4., 5.]);
    assert!(is_shape(iota(&[6]).gather(&ids)));
    assert!(is_shape(table.gather(&t(&[0.0], &[1]))));
}

#[test]
fn linear_requires_a_rank_2_weight_with_matching_input_dim() {
    let x = iota(&[2, 3]);
    let w = t(&[1., 0., 0., 0., 1., 1.], &[2, 3]);
    let b = t(&[10., 20.], &[2]);
    assert_eq!(x.linear(&w, Some(&b)).unwrap().to_vec_f32().unwrap(), [10., 23., 13., 29.]);
    assert_eq!(x.linear(&w, None).unwrap().to_vec_f32().unwrap(), [0., 3., 3., 9.]);
    assert!(is_shape(x.linear(&iota(&[3]), None)));
    assert!(is_shape(x.linear(&iota(&[2, 2]), None)));
}

fn quantized() -> (T, T, T, QuantSpec) {
    let spec = QuantSpec::affine(4, 32).unwrap();
    let w = T::from_u32(&[0x7654_3210, 0xFEDC_BA98, 0, 0, 0x1111_1111, 0, 0, 0], &[2, 4]).unwrap();
    (w, t(&[1.0, 2.0], &[2, 1]), t(&[0.5, -1.0], &[2, 1]), spec)
}

#[test]
fn dequantize_unpacks_to_the_scales_dtype_and_shape() {
    let (w, s, b, spec) = quantized();
    let d = w.dequantize(&s, &b, spec).unwrap();
    assert_eq!((d.shape(), d.dtype()), (vec![2, 32], DType::F32));
    let v = d.to_vec_f32().unwrap();
    assert_eq!(&v[..3], [0.5, 1.5, 2.5]);
    assert_eq!(&v[32..35], [1.0, 1.0, 1.0]);
    assert_eq!(v[40], -1.0);
}

#[test]
fn quantized_matmul_matches_the_dequantized_linear() {
    let (w, s, b, spec) = quantized();
    let x = t(&(0..96).map(|i| (i % 7) as f32 - 3.0).collect::<Vec<_>>(), &[3, 32]);
    let dense = w.dequantize(&s, &b, spec).unwrap();
    let want = x.linear(&dense, None).unwrap().to_vec_f32().unwrap();
    assert_eq!(x.quantized_matmul(&w, &s, &b, spec).unwrap().to_vec_f32().unwrap(), want);
    let g = t(&[1.0, -2.0, 0.5, 0.0, 3.0, 1.0], &[3, 2]);
    let rev = g.quantized_matmul_rev(&w, &s, &b, spec).unwrap();
    assert_eq!(rev.to_vec_f32().unwrap(), g.matmul(&dense).unwrap().to_vec_f32().unwrap());
    let ids = T::from_i32(&[1, 1, 0], &[3]).unwrap();
    assert_eq!(
        w.quantized_gather(&s, &b, &ids, spec).unwrap().to_vec_f32().unwrap(),
        dense.gather(&ids).unwrap().to_vec_f32().unwrap()
    );
}

#[test]
fn quantized_ops_reject_mismatched_operands_with_a_shape_error() {
    let (w, s, b, spec) = quantized();
    let x = T::zeros(&[3, 32], DType::F32).unwrap();
    let ids = T::from_i32(&[0], &[1]).unwrap();
    let bad_spec = QuantSpec::affine(8, 32).unwrap();
    assert!(is_shape(w.dequantize(&s, &b.cast(DType::BF16).unwrap(), spec)));
    assert!(is_shape(w.dequantize(&s, &b, bad_spec)));
    assert!(is_shape(x.slice(1, 0, 31).unwrap().quantized_matmul(&w, &s, &b, spec)));
    assert!(is_shape(x.cast(DType::BF16).unwrap().quantized_matmul(&w, &s, &b, spec)));
    let w3 = w.reshape(&[1, 2, 4]).unwrap();
    let (s3, b3) = (s.reshape(&[1, 2, 1]).unwrap(), b.reshape(&[1, 2, 1]).unwrap());
    assert!(is_shape(x.quantized_matmul(&w3, &s3, &b3, spec)));
    assert!(is_shape(T::zeros(&[3, 3], DType::F32).unwrap().quantized_matmul_rev(&w, &s, &b, spec)));
    assert!(is_shape(T::zeros(&[3, 2], DType::BF16).unwrap().quantized_matmul_rev(&w, &s, &b, spec)));
    assert!(is_shape(w.quantized_gather(&s, &b, &t(&[0.0], &[1]), spec)));
    assert!(is_shape(w3.quantized_gather(&s3, &b3, &ids, spec)));
}

#[test]
fn rope_rotates_half_of_the_last_axis() {
    let x = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4]);
    let (zeros, ones) = (T::zeros(&[4], DType::F32).unwrap(), T::full(&[4], 1.0, DType::F32).unwrap());
    assert_eq!(x.rope(&ones, &zeros).unwrap().to_vec_f32().unwrap(), x.to_vec_f32().unwrap());
    assert_eq!(x.rope(&zeros, &ones).unwrap().to_vec_f32().unwrap(), [-3., -4., 1., 2., -7., -8., 5., 6.]);
    let cos = t(&[0.5, 0.5, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0], &[2, 4]);
    let got = x.rope(&cos, &ones).unwrap().to_vec_f32().unwrap();
    assert_eq!(got, [-2.5, -3.0, 2.5, 4.0, 3.0, 4.0, 19.0, 22.0]);
}

#[test]
fn rope_with_tables_of_another_float_dtype_computes_in_the_table_dtype() {
    let x = t(&[1.0, 1.0 + 1.0 / 128.0], &[2]).cast(DType::BF16).unwrap();
    let cos = t(&[1.0 + 1.0 / 256.0; 2], &[2]);
    let sin = T::zeros(&[2], DType::F32).unwrap();
    let y = x.rope(&cos, &sin).unwrap();
    assert_eq!(y.dtype(), DType::BF16);
    let want = x.cast(DType::F32).unwrap().mul(&cos).unwrap().cast(DType::BF16).unwrap();
    assert_eq!(y.to_vec_f32().unwrap(), want.to_vec_f32().unwrap());
}

#[test]
fn rope_rejects_odd_or_rank_0_inputs_and_mixed_table_dtypes() {
    let x = iota(&[2, 4]);
    let one = T::full(&[4], 1.0, DType::F32).unwrap();
    assert!(is_shape(
        iota(&[2, 3]).rope(&T::full(&[3], 1.0, DType::F32).unwrap(), &T::zeros(&[3], DType::F32).unwrap())
    ));
    assert!(is_shape(T::scalar(1.0, DType::F32).unwrap().rope(&one, &one)));
    let bf = one.cast(DType::BF16).unwrap();
    assert!(matches!(x.rope(&bf, &one), Err(Error::DType(_))));
    let ints = T::from_i32(&[1; 4], &[4]).unwrap();
    assert!(matches!(x.rope(&ints, &ints), Err(Error::DType(_))));
}
