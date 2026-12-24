use archon_core::backend::{AttnMask, Backend, BinaryOp, ReduceOp, UnaryOp};
use archon_core::{DType, Error, HostData, QuantSpec};
use archon_reference::{CpuTensor, Reference, round_to};
use half::bf16;

type R = Reference;

fn f32s(values: &[f32], shape: &[usize]) -> CpuTensor {
    R::from_host(HostData::F32(values), shape).unwrap()
}

fn i32s(values: &[i32], shape: &[usize]) -> CpuTensor {
    R::from_host(HostData::I32(values), shape).unwrap()
}

fn iota(shape: &[usize]) -> CpuTensor {
    let n: usize = shape.iter().product();
    f32s(&(0..n).map(|v| v as f32).collect::<Vec<_>>(), shape)
}

fn host(t: &CpuTensor) -> Vec<f32> {
    R::to_host_f32(t).unwrap()
}

fn is_backend_error<V: std::fmt::Debug>(r: archon_core::Result<V>) -> bool {
    matches!(r, Err(Error::Backend { backend: "reference", .. }))
}

#[test]
fn round_to_rounds_floats_to_nearest_and_truncates_integers() {
    let third = 1.0 / 3.0;
    let cases = [
        (DType::F32, third, third as f32 as f64),
        (DType::BF16, 1.0 + 1.0 / 512.0, 1.0),
        (DType::BF16, 1.0 + 3.0 / 512.0, 1.0 + 1.0 / 128.0),
        (DType::F16, 65520.0, f64::INFINITY),
        (DType::F16, 1.0 + 1.0 / 4096.0, 1.0),
        (DType::I32, -1.7, -1.0),
        (DType::I32, 2.9, 2.0),
        (DType::U32, 4.5, 4.0),
        (DType::I64, -3.99, -3.0),
        (DType::U8, 255.9, 255.0),
        (DType::Bool, -0.5, 1.0),
        (DType::Bool, 0.0, 0.0),
    ];
    for (dtype, x, want) in cases {
        assert_eq!(round_to(dtype, x), want, "{dtype} {x}");
    }
    assert!(round_to(DType::F32, f64::NAN).is_nan());
}

#[test]
fn from_host_stores_every_host_dtype_exactly() {
    let bf: Vec<u8> = [0.5f32, -2.0].iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
    let i64s: Vec<u8> = [-(1i64 << 40), 3].iter().flat_map(|v| v.to_le_bytes()).collect();
    let cases: [(HostData, DType, Vec<f64>); 6] = [
        (HostData::F32(&[0.1, -0.0]), DType::F32, vec![0.1f32 as f64, -0.0]),
        (HostData::I32(&[i32::MIN, 7]), DType::I32, vec![i32::MIN as f64, 7.0]),
        (HostData::U32(&[u32::MAX]), DType::U32, vec![u32::MAX as f64]),
        (HostData::Raw { dtype: DType::BF16, bytes: &bf }, DType::BF16, vec![0.5, -2.0]),
        (HostData::Raw { dtype: DType::I64, bytes: &i64s }, DType::I64, vec![-((1u64 << 40) as f64), 3.0]),
        (HostData::Raw { dtype: DType::Bool, bytes: &[1, 0] }, DType::Bool, vec![1.0, 0.0]),
    ];
    for (data, dtype, want) in cases {
        let t = R::from_host(data, &[want.len()]).unwrap();
        assert_eq!((t.shape(), t.dtype(), t.data()), (&[want.len()][..], dtype, &want[..]), "{dtype}");
        assert_eq!((R::shape(&t), R::dtype(&t)), (vec![want.len()], dtype));
    }
}

#[test]
fn from_host_rejects_a_count_mismatch() {
    assert!(is_backend_error(R::from_host(HostData::F32(&[1.0, 2.0]), &[3])));
    assert!(is_backend_error(R::from_host(HostData::I32(&[]), &[])));
    let empty = R::from_host(HostData::F32(&[]), &[2, 0]).unwrap();
    assert_eq!((empty.shape(), empty.data().len()), (&[2, 0][..], 0));
}

#[test]
fn to_host_i32_reads_integer_tensors_only() {
    assert_eq!(R::to_host_i32(&i32s(&[-4, 9], &[2])).unwrap(), [-4, 9]);
    let u = R::from_host(HostData::U32(&[u32::MAX]), &[1]).unwrap();
    assert_eq!(R::to_host_i32(&u).unwrap(), [-1]);
    assert!(is_backend_error(R::to_host_i32(&f32s(&[1.0], &[1]))));
    assert_eq!(host(&i32s(&[-4, 9], &[2])), [-4.0, 9.0]);
}

#[test]
fn full_and_cast_round_once_to_the_target_dtype() {
    let f = R::full(&[2], 1.0 + 1.0 / 512.0, DType::BF16).unwrap();
    assert_eq!((f.dtype(), f.data()), (DType::BF16, &[1.0, 1.0][..]));
    let x = f32s(&[1.0 + 3.0 / 512.0, -2.7, 0.0], &[3]);
    assert_eq!(
        R::cast(&x, DType::BF16).unwrap().data(),
        [1.0 + 1.0 / 128.0, round_to(DType::BF16, -2.7f32 as f64), 0.0]
    );
    assert_eq!(R::cast(&x, DType::I32).unwrap().data(), [1.0, -2.0, 0.0]);
    assert_eq!(R::cast(&x, DType::Bool).unwrap().data(), [1.0, 1.0, 0.0]);
    assert_eq!(R::full(&[0], 3.0, DType::F32).unwrap().data(), [0.0; 0]);
}

#[test]
fn elementwise_results_round_once_to_the_operand_dtype() {
    let x = R::cast(&f32s(&[1.0, 1.0], &[2]), DType::BF16).unwrap();
    let eps = R::full(&[], 1.0 / 512.0, DType::BF16).unwrap();
    assert_eq!(host(&R::binary(BinaryOp::Add, &x, &eps).unwrap()), [1.0, 1.0]);
    let three = R::full(&[], 3.0, DType::F32).unwrap();
    let third = R::binary(BinaryOp::Div, &R::full(&[], 1.0, DType::F32).unwrap(), &three).unwrap();
    assert_eq!(third.data(), [(1.0f64 / 3.0) as f32 as f64]);
    assert_eq!(R::unary(UnaryOp::Neg, &i32s(&[3], &[1])).unwrap().data(), [-3.0]);
}

#[test]
fn reductions_and_products_accumulate_in_f64() {
    let x = f32s(&[1e8, 1.0, -1e8], &[1, 3]);
    assert_eq!(R::reduce(ReduceOp::Sum, &x, 1, false).unwrap().data(), [1.0]);
    assert_eq!(R::matmul(&x, &f32s(&[1.0, 1.0, 1.0], &[3, 1])).unwrap().data(), [1.0]);
    assert_eq!(R::linear(&x, &f32s(&[1.0, 1.0, 1.0], &[1, 3]), None).unwrap().data(), [1.0]);
    let m = f32s(&[1e8, 1.0, -1e8, 2.0], &[4]);
    assert_eq!(R::reduce(ReduceOp::Mean, &m, 0, false).unwrap().data(), [0.75]);
}

type UnaryDef = (UnaryOp, fn(f64) -> f64);

#[test]
fn unary_ops_follow_their_f64_definitions() {
    let x = f32s(&[0.0, 1.0, -2.0], &[3]);
    let xs = [0.0f64, 1.0, -2.0];
    let defs: [UnaryDef; 9] = [
        (UnaryOp::Exp, f64::exp),
        (UnaryOp::Tanh, f64::tanh),
        (UnaryOp::Sigmoid, |v| 1.0 / (1.0 + (-v).exp())),
        (UnaryOp::Silu, |v| v / (1.0 + (-v).exp())),
        (UnaryOp::GeluTanh, |v| {
            0.5 * v * (1.0 + (std::f64::consts::FRAC_2_PI.sqrt() * (v + 0.044715 * v * v * v)).tanh())
        }),
        (UnaryOp::Square, |v| v * v),
        (UnaryOp::Abs, f64::abs),
        (UnaryOp::Sin, f64::sin),
        (UnaryOp::Cos, f64::cos),
    ];
    for (op, f) in defs {
        let want: Vec<f64> = xs.iter().map(|&v| f(v) as f32 as f64).collect();
        assert_eq!(R::unary(op, &x).unwrap().data(), want, "{op:?}");
    }
    let erf = R::unary(UnaryOp::GeluErf, &x).unwrap();
    assert_eq!(erf.data()[0], 0.0);
    assert!((erf.data()[1] - 0.841_344_746_068_542_9).abs() < 1e-7);
    let pos = f32s(&[4.0, 0.25], &[2]);
    assert_eq!(R::unary(UnaryOp::Sqrt, &pos).unwrap().data(), [2.0, 0.5]);
    assert_eq!(R::unary(UnaryOp::Rsqrt, &pos).unwrap().data(), [0.5, 2.0]);
    assert_eq!(R::unary(UnaryOp::Log, &f32s(&[1.0], &[1])).unwrap().data(), [0.0]);
}

#[test]
fn integer_tensors_support_only_sign_and_square_unaries() {
    let x = i32s(&[-3, 2], &[2]);
    assert_eq!(R::unary(UnaryOp::Abs, &x).unwrap().data(), [3.0, 2.0]);
    assert_eq!(R::unary(UnaryOp::Square, &x).unwrap().data(), [9.0, 4.0]);
    for op in [UnaryOp::Exp, UnaryOp::Log, UnaryOp::Sqrt, UnaryOp::Rsqrt, UnaryOp::Tanh, UnaryOp::Silu, UnaryOp::Sin] {
        assert!(is_backend_error(R::unary(op, &x)), "{op:?}");
    }
}

#[test]
fn binary_ops_broadcast_numpy_style() {
    let a = iota(&[2, 1, 3]);
    let b = f32s(&[10.0, 20.0], &[2, 1]);
    let c = R::binary(BinaryOp::Add, &a, &b).unwrap();
    assert_eq!(c.shape(), [2, 2, 3]);
    assert_eq!(host(&c), [10., 11., 12., 20., 21., 22., 13., 14., 15., 23., 24., 25.]);
    let ints = R::binary(BinaryOp::Sub, &i32s(&[5, 1], &[2]), &i32s(&[2], &[])).unwrap();
    assert_eq!((ints.dtype(), ints.data()), (DType::I32, &[3.0, -1.0][..]));
    assert!(matches!(R::binary(BinaryOp::Mul, &iota(&[2]), &iota(&[3])), Err(Error::Shape(_))));
}

#[test]
fn maximum_and_minimum_propagate_nan() {
    let a = f32s(&[f32::NAN, 1.0, 2.0], &[3]);
    let b = f32s(&[0.0, f32::NAN, -1.0], &[3]);
    for op in [BinaryOp::Maximum, BinaryOp::Minimum] {
        let out = R::binary(op, &a, &b).unwrap();
        assert!(out.data()[0].is_nan() && out.data()[1].is_nan(), "{op:?}");
    }
    assert_eq!(R::binary(BinaryOp::Maximum, &a, &b).unwrap().data()[2], 2.0);
    assert_eq!(R::binary(BinaryOp::Minimum, &a, &b).unwrap().data()[2], -1.0);
}

#[test]
fn binary_ops_require_one_dtype_and_float_division() {
    let (f, i) = (f32s(&[1.0], &[1]), i32s(&[1], &[1]));
    assert!(is_backend_error(R::binary(BinaryOp::Add, &f, &i)));
    assert!(is_backend_error(R::binary(BinaryOp::Div, &i, &i)));
    assert!(is_backend_error(R::binary(BinaryOp::Add, &f, &R::cast(&f, DType::F16).unwrap())));
}

#[test]
fn reduce_collapses_or_keeps_the_axis() {
    let x = iota(&[2, 3]);
    let cases = [
        (ReduceOp::Sum, 0, false, vec![3], vec![3., 5., 7.]),
        (ReduceOp::Sum, 1, true, vec![2, 1], vec![3., 12.]),
        (ReduceOp::Mean, 1, false, vec![2], vec![1., 4.]),
        (ReduceOp::Max, 0, true, vec![1, 3], vec![3., 4., 5.]),
    ];
    for (op, axis, keepdim, shape, want) in cases {
        let r = R::reduce(op, &x, axis, keepdim).unwrap();
        assert_eq!((r.shape(), host(&r)), (&shape[..], want), "{op:?} {axis} {keepdim}");
    }
    let empty = iota(&[2, 0]);
    assert_eq!(R::reduce(ReduceOp::Sum, &empty, 1, false).unwrap().data(), [0.0, 0.0]);
    assert_eq!(R::reduce(ReduceOp::Sum, &empty, 0, false).unwrap().shape(), [0]);
    let nan = f32s(&[1.0, f32::NAN, 3.0], &[3]);
    assert!(R::reduce(ReduceOp::Max, &nan, 0, false).unwrap().data()[0].is_nan());
    assert_eq!(R::reduce(ReduceOp::Max, &i32s(&[-5, -2], &[2]), 0, false).unwrap().data(), [-2.0]);
}

#[test]
fn reduce_rejects_bad_axes_integer_means_and_empty_maxima() {
    let x = iota(&[2, 3]);
    assert!(is_backend_error(R::reduce(ReduceOp::Sum, &x, 2, false)));
    assert!(is_backend_error(R::reduce(ReduceOp::Mean, &i32s(&[1, 2], &[2]), 0, false)));
    assert!(is_backend_error(R::reduce(ReduceOp::Max, &iota(&[2, 0]), 1, false)));
}

#[test]
fn matmul_broadcasts_batch_dims() {
    let a = f32s(&[1., 2., 3., 4., 5., 6.], &[1, 2, 3]);
    let b = f32s(&[1., 0., 0., 1., 1., 1., 2., 0., 0., 2., 2., 2.], &[2, 3, 2]);
    let c = R::matmul(&a, &b).unwrap();
    assert_eq!(c.shape(), [2, 2, 2]);
    assert_eq!(host(&c), [4., 5., 10., 11., 8., 10., 20., 22.]);
    let d = R::matmul(&iota(&[2, 3]), &b).unwrap();
    assert_eq!(d.shape(), [2, 2, 2]);
    let empty = R::matmul(&iota(&[2, 0]), &iota(&[0, 3])).unwrap();
    assert_eq!((empty.shape(), empty.data()), (&[2, 3][..], &[0.0; 6][..]));
}

#[test]
fn matmul_rejects_bad_ranks_inner_dims_dtypes_and_integers() {
    let a = iota(&[2, 3]);
    assert!(is_backend_error(R::matmul(&iota(&[3]), &a)));
    assert!(is_backend_error(R::matmul(&a, &iota(&[2, 3]))));
    assert!(is_backend_error(R::matmul(&a, &R::cast(&iota(&[3, 2]), DType::BF16).unwrap())));
    assert!(is_backend_error(R::matmul(&i32s(&[1; 4], &[2, 2]), &i32s(&[1; 4], &[2, 2]))));
    assert!(matches!(R::matmul(&iota(&[2, 2, 3]), &iota(&[3, 3, 2])), Err(Error::Shape(_))));
}

#[test]
fn permute_slice_concat_roundtrip() {
    let x = iota(&[2, 3, 4]);
    let p = R::permute(&x, &[2, 0, 1]).unwrap();
    assert_eq!(p.shape(), [4, 2, 3]);
    assert_eq!(&host(&p)[..6], [0., 4., 8., 12., 16., 20.]);
    let parts = [R::slice(&x, 1, 0, 1).unwrap(), R::slice(&x, 1, 1, 3).unwrap()];
    assert_eq!(host(&parts[0]), [0., 1., 2., 3., 12., 13., 14., 15.]);
    let back = R::concat(&[&parts[0], &parts[1]], 1).unwrap();
    assert_eq!(back.data(), x.data());
    let three = R::concat(&[&x, &x, &x], 0).unwrap();
    assert_eq!((three.shape(), &three.data()[48..]), (&[6, 3, 4][..], x.data()));
    assert_eq!(R::slice(&x, 2, 4, 4).unwrap().shape(), [2, 3, 0]);
    let r = R::reshape(&x, &[4, 6]).unwrap();
    assert_eq!((r.shape(), r.data()), (&[4, 6][..], x.data()));
}

#[test]
fn layout_ops_reject_invalid_arguments() {
    let x = iota(&[2, 3]);
    let bf = R::cast(&x, DType::BF16).unwrap();
    let cases: [(&str, archon_core::Result<CpuTensor>); 10] = [
        ("reshape count", R::reshape(&x, &[4])),
        ("permute rank", R::permute(&x, &[0])),
        ("slice axis", R::slice(&x, 2, 0, 1)),
        ("slice reversed", R::slice(&x, 1, 2, 1)),
        ("slice past end", R::slice(&x, 0, 0, 3)),
        ("concat none", R::concat(&[], 0)),
        ("concat axis", R::concat(&[&x], 2)),
        ("concat shape", R::concat(&[&x, &iota(&[3, 3])], 1)),
        ("concat dtype", R::concat(&[&x, &bf], 0)),
        ("concat rank", R::concat(&[&x, &iota(&[6])], 0)),
    ];
    for (why, r) in cases {
        assert!(is_backend_error(r), "{why}");
    }
}

#[test]
fn broadcast_to_repeats_size_one_and_missing_leading_dims() {
    let x = f32s(&[1.0, 2.0], &[2, 1]);
    let b = R::broadcast_to(&x, &[2, 2, 3]).unwrap();
    assert_eq!(host(&b), [1., 1., 1., 2., 2., 2., 1., 1., 1., 2., 2., 2.]);
    assert_eq!(R::broadcast_to(&x, &[2, 1]).unwrap().data(), x.data());
    assert_eq!(host(&R::broadcast_to(&x, &[2, 2, 1]).unwrap()), [1., 2., 1., 2.]);
    assert!(is_backend_error(R::broadcast_to(&x, &[1])));
    assert!(is_backend_error(R::broadcast_to(&x, &[1, 1])));
    assert!(matches!(R::broadcast_to(&x, &[3, 1]), Err(Error::Shape(_))));
}

#[test]
fn gather_selects_table_rows_by_integer_id() {
    let table = iota(&[3, 2]);
    let ids = i32s(&[2, 0, 2, 1], &[2, 2]);
    let g = R::gather(&table, &ids).unwrap();
    assert_eq!((g.shape(), host(&g)), (&[2, 2, 2][..], vec![4., 5., 0., 1., 4., 5., 2., 3.]));
    let none = R::gather(&table, &i32s(&[], &[0])).unwrap();
    assert_eq!(none.shape(), [0, 2]);
    let u = R::from_host(HostData::U32(&[1]), &[1]).unwrap();
    assert_eq!(host(&R::gather(&table, &u).unwrap()), [2., 3.]);
}

#[test]
fn gather_rejects_bad_tables_float_ids_and_out_of_range_ids() {
    let table = iota(&[3, 2]);
    assert!(is_backend_error(R::gather(&iota(&[6]), &i32s(&[0], &[1]))));
    assert!(is_backend_error(R::gather(&table, &f32s(&[0.0], &[1]))));
    assert!(is_backend_error(R::gather(&table, &i32s(&[3], &[1]))));
    assert!(is_backend_error(R::gather(&table, &i32s(&[-1], &[1]))));
}

#[test]
fn softmax_normalizes_along_the_axis_stably() {
    let x = f32s(&[1000.0, 0.0, 1000.0, f32::NEG_INFINITY], &[2, 2]);
    assert_eq!(R::softmax(&x, 0).unwrap().data(), [0.5, 1.0, 0.5, 0.0]);
    assert_eq!(R::softmax(&x, 1).unwrap().data(), [1.0, 0.0, 1.0, 0.0]);
    let u = R::softmax(&f32s(&[7.0; 4], &[4]), 0).unwrap();
    assert_eq!(u.data(), [0.25; 4]);
    assert!(is_backend_error(R::softmax(&i32s(&[1, 2], &[2]), 0)));
}

#[test]
fn linear_is_x_times_w_transposed_plus_bias() {
    let x = iota(&[2, 1, 3]);
    let w = f32s(&[1., 0., 0., 0., 1., 1.], &[2, 3]);
    let y = R::linear(&x, &w, Some(&f32s(&[10., 20.], &[2]))).unwrap();
    assert_eq!((y.shape(), host(&y)), (&[2, 1, 2][..], vec![10., 23., 13., 29.]));
    assert_eq!(host(&R::linear(&x, &w, None).unwrap()), [0., 3., 3., 9.]);
}

#[test]
fn linear_rejects_mismatched_weights_biases_dtypes_and_integers() {
    let (x, w) = (iota(&[2, 3]), iota(&[2, 3]));
    let wi = i32s(&[1; 6], &[2, 3]);
    let cases: [(&str, archon_core::Result<CpuTensor>); 7] = [
        ("rank 1 weight", R::linear(&x, &iota(&[3]), None)),
        ("in features", R::linear(&x, &iota(&[2, 2]), None)),
        ("weight dtype", R::linear(&x, &R::cast(&w, DType::BF16).unwrap(), None)),
        ("bias shape", R::linear(&x, &w, Some(&iota(&[3])))),
        ("bias dtype", R::linear(&x, &w, Some(&R::cast(&iota(&[2]), DType::F16).unwrap()))),
        ("integers", R::linear(&i32s(&[1; 6], &[2, 3]), &wi, None)),
        ("rank 0 input", R::linear(&f32s(&[1.0], &[]), &iota(&[1, 1]), None)),
    ];
    for (why, r) in cases {
        assert!(is_backend_error(r), "{why}");
    }
}

#[test]
fn rms_norm_scales_rows_to_unit_rms_then_by_the_weight() {
    let x = f32s(&[2., 2., 2., 2., 3., 4., 0., 0.], &[2, 4]);
    let w = f32s(&[1., 2., -0.5, 0.], &[4]);
    assert_eq!(host(&R::rms_norm(&x, &w, 0.0).unwrap()), [1., 2., -0.5, 0., 1.2, 3.2, 0., 0.]);
    let with_eps = R::rms_norm(&f32s(&[1., 1.], &[2]), &f32s(&[1., 1.], &[2]), 3.0).unwrap();
    assert_eq!(with_eps.data(), [0.5, 0.5]);
    assert_eq!(R::rms_norm(&f32s(&[0., 0.], &[2]), &f32s(&[1., 1.], &[2]), 1e-6).unwrap().data(), [0., 0.]);
}

#[test]
fn rms_norm_rounds_the_normalized_row_before_the_weight() {
    let x = R::cast(&f32s(&[1.0, 1.0 + 1.0 / 64.0], &[2]), DType::BF16).unwrap();
    let w = R::cast(&f32s(&[1.0 + 1.0 / 128.0, 3.0], &[2]), DType::BF16).unwrap();
    let y = R::rms_norm(&x, &w, 0.0).unwrap();
    let inv = 1.0 / ((1.0 + (1.0f64 + 1.0 / 64.0).powi(2)) / 2.0).sqrt();
    let want: Vec<f64> = [(1.0, 1.0 + 1.0 / 128.0), (1.0 + 1.0 / 64.0, 3.0)]
        .iter()
        .map(|&(v, wv)| round_to(DType::BF16, round_to(DType::BF16, round_to(DType::F32, v * inv)) * wv))
        .collect();
    assert_eq!((y.dtype(), y.data()), (DType::BF16, &want[..]));
}

#[test]
fn layer_norm_centers_and_scales_rows_with_optional_affine() {
    let x = f32s(&[1., 3., 0., 4.], &[2, 2]);
    assert_eq!(R::layer_norm(&x, None, None, 0.0).unwrap().data(), [-1., 1., -1., 1.]);
    let (w, b) = (f32s(&[2., 3.], &[2]), f32s(&[0.5, -1.], &[2]));
    assert_eq!(R::layer_norm(&x, Some(&w), Some(&b), 0.0).unwrap().data(), [-1.5, 2., -1.5, 2.]);
    assert_eq!(R::layer_norm(&x, Some(&w), None, 0.0).unwrap().data(), [-2., 3., -2., 3.]);
    assert_eq!(R::layer_norm(&x, None, Some(&b), 0.0).unwrap().data(), [-0.5, 0., -0.5, 0.]);
    assert_eq!(R::layer_norm(&f32s(&[5., 5.], &[2]), None, None, 1.0).unwrap().data(), [0., 0.]);
}

#[test]
fn norms_reject_mismatched_parameters_and_integer_inputs() {
    let x = iota(&[2, 3]);
    let (w2, w3) = (iota(&[2]), iota(&[3]));
    assert!(is_backend_error(R::rms_norm(&x, &w2, 1e-6)));
    assert!(is_backend_error(R::rms_norm(&x, &iota(&[1, 3]), 1e-6)));
    assert!(is_backend_error(R::rms_norm(&i32s(&[1; 3], &[3]), &w3, 1e-6)));
    assert!(is_backend_error(R::layer_norm(&x, Some(&w2), None, 1e-6)));
    assert!(is_backend_error(R::layer_norm(&x, None, Some(&w2), 1e-6)));
    assert!(is_backend_error(R::layer_norm(&i32s(&[1; 3], &[3]), None, None, 1e-6)));
}

fn heads(values: &[f32], h: usize, l: usize, d: usize) -> CpuTensor {
    f32s(values, &[1, h, l, d])
}

#[test]
fn sdpa_of_uniform_scores_averages_the_visible_values() {
    let q = heads(&[0.0; 2], 1, 2, 1);
    let kv = heads(&[3.0, 6.0, 9.0], 1, 3, 1);
    let cases = [(AttnMask::None, vec![6.0, 6.0]), (AttnMask::Causal, vec![4.5, 6.0])];
    for (mask, want) in cases {
        assert_eq!(host(&R::sdpa(&q, &kv, &kv, 1.0, mask).unwrap()), want, "{mask:?}");
    }
    let q3 = heads(&[0.0; 3], 1, 3, 1);
    let segs = R::sdpa(&q3, &kv, &kv, 1.0, AttnMask::Segments(&[0, 1, 3])).unwrap();
    assert_eq!(host(&segs), [3.0, 7.5, 7.5]);
}

#[test]
fn sdpa_softmax_weights_follow_the_scaled_scores() {
    let q = heads(&[1.0, 0.0], 1, 1, 2);
    let k = heads(&[2.0f32.ln(), 0.0, 0.0, 0.0], 1, 2, 2);
    let v = heads(&[3.0, 0.0, 0.0, 3.0], 1, 2, 2);
    let o = R::sdpa(&q, &k, &v, 2.0, AttnMask::None).unwrap();
    let rest = (-2.0 * 2.0f32.ln() as f64).exp();
    let sum = 1.0 + rest;
    let want = [(1.0 / sum * 3.0) as f32, (rest / sum * 3.0) as f32];
    assert_eq!(host(&o), want);
}

#[test]
fn sdpa_shares_each_kv_head_across_its_query_group() {
    let q = heads(&[0.0; 4], 4, 1, 1);
    let kv = heads(&[1.0, 3.0, 10.0, 30.0], 2, 2, 1);
    assert_eq!(host(&R::sdpa(&q, &kv, &kv, 1.0, AttnMask::None).unwrap()), [2.0, 2.0, 20.0, 20.0]);
}

#[test]
fn causal_sdpa_decode_row_matches_full() {
    let vals: Vec<f32> = (0..4 * 5 * 4).map(|i| ((i * 37 % 11) as f32 - 5.0) / 5.0).collect();
    let kv = f32s(&vals[..2 * 5 * 4], &[1, 2, 5, 4]);
    let q = f32s(&vals, &[1, 4, 5, 4]);
    let full = R::sdpa(&q, &kv, &kv, 0.5, AttnMask::Causal).unwrap();
    let last = R::sdpa(&R::slice(&q, 2, 4, 5).unwrap(), &kv, &kv, 0.5, AttnMask::Causal).unwrap();
    assert_eq!(R::slice(&full, 2, 4, 5).unwrap().data(), last.data());
}

#[test]
fn sdpa_rejects_malformed_operands_and_uncovered_masks() {
    let q = heads(&[0.0; 4], 2, 2, 1);
    let kv = heads(&[0.0; 2], 1, 2, 1);
    let backend_cases: [(&str, archon_core::Result<CpuTensor>); 6] = [
        ("rank 3 q", R::sdpa(&iota(&[2, 2, 1]), &kv, &kv, 1.0, AttnMask::None)),
        ("v shape", R::sdpa(&q, &kv, &heads(&[0.0; 3], 1, 3, 1), 1.0, AttnMask::None)),
        ("head dim", R::sdpa(&q, &heads(&[0.0; 4], 1, 2, 2), &heads(&[0.0; 4], 1, 2, 2), 1.0, AttnMask::None)),
        ("batch", R::sdpa(&q, &f32s(&[0.0; 4], &[2, 1, 2, 1]), &f32s(&[0.0; 4], &[2, 1, 2, 1]), 1.0, AttnMask::None)),
        (
            "groups",
            R::sdpa(
                &heads(&[0.0; 6], 3, 2, 1),
                &heads(&[0.0; 4], 2, 2, 1),
                &heads(&[0.0; 4], 2, 2, 1),
                1.0,
                AttnMask::None,
            ),
        ),
        (
            "integers",
            R::sdpa(
                &R::cast(&q, DType::I32).unwrap(),
                &R::cast(&kv, DType::I32).unwrap(),
                &R::cast(&kv, DType::I32).unwrap(),
                1.0,
                AttnMask::None,
            ),
        ),
    ];
    for (why, r) in backend_cases {
        assert!(is_backend_error(r), "{why}");
    }
    let long_q = heads(&[0.0; 3], 1, 3, 1);
    assert!(matches!(R::sdpa(&long_q, &kv, &kv, 1.0, AttnMask::Causal), Err(Error::Shape(_))));
    assert!(matches!(R::sdpa(&q, &kv, &kv, 1.0, AttnMask::Segments(&[0, 1])), Err(Error::Shape(_))));
}

#[test]
fn quantized_matmul_requires_inputs_in_the_scales_dtype() {
    let spec = QuantSpec::affine(8, 32).unwrap();
    let w = R::from_host(HostData::U32(&[0x0101_0101; 8]), &[1, 8]).unwrap();
    let (s, b) = (f32s(&[0.5], &[1, 1]), f32s(&[0.0], &[1, 1]));
    let x = f32s(&[1.0; 32], &[1, 32]);
    assert_eq!(R::quantized_matmul(&x, &w, &s, &b, spec).unwrap().data(), [16.0]);
    let bx = R::cast(&x, DType::BF16).unwrap();
    assert!(is_backend_error(R::quantized_matmul(&bx, &w, &s, &b, spec)));
    let bs = R::cast(&s, DType::BF16).unwrap();
    let bb = R::cast(&b, DType::BF16).unwrap();
    let d = R::dequantize(&w, &bs, &bb, spec).unwrap();
    assert_eq!((d.dtype(), d.data()), (DType::BF16, &[0.5; 32][..]));
    let ids = i32s(&[0, 0], &[2]);
    assert_eq!(R::quantized_gather(&w, &s, &b, &ids, spec).unwrap().shape(), [2, 32]);
}
