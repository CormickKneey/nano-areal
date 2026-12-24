use archon_core::{AttnMask, Backend, BinaryOp, DType, Error, HostData, ReduceOp, UnaryOp};
use archon_mlx::{Array, Mlx};

fn tensor(values: &[f32], shape: &[usize]) -> Array {
    Mlx::from_host(HostData::F32(values), shape).unwrap()
}

fn host(a: &Array) -> Vec<f32> {
    Mlx::to_host_f32(a).unwrap()
}

fn backend_message(r: Result<Array, Error>) -> String {
    match r {
        Err(e @ Error::Backend { backend: "mlx", .. }) => e.to_string(),
        other => panic!("expected an mlx backend error, got {other:?}"),
    }
}

#[test]
fn host_values_round_trip_through_every_storable_dtype() {
    let t = tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    assert_eq!((Mlx::shape(&t), Mlx::dtype(&t), t.size()), (vec![2, 3], DType::F32, 6));
    assert_eq!(format!("{t:?}"), "MlxArray([2, 3], f32)");
    assert_eq!(host(&t), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let ids = Mlx::from_host(HostData::I32(&[-3, 0, 7]), &[3]).unwrap();
    assert_eq!((Mlx::dtype(&ids), Mlx::to_host_i32(&ids).unwrap()), (DType::I32, vec![-3, 0, 7]));
    let codes = Mlx::from_host(HostData::U32(&[0, 1, u32::MAX >> 1]), &[3]).unwrap();
    assert_eq!((Mlx::dtype(&codes), Mlx::to_host_i32(&codes).unwrap()), (DType::U32, vec![0, 1, i32::MAX]));
    for dt in [DType::BF16, DType::F16] {
        let half = Mlx::cast(&tensor(&[0.5, -2.0, 1024.0], &[3]), dt).unwrap();
        assert_eq!((Mlx::dtype(&half), host(&half)), (dt, vec![0.5, -2.0, 1024.0]));
    }
    let empty = tensor(&[], &[0, 4]);
    assert_eq!((Mlx::shape(&empty), host(&empty)), (vec![0, 4], vec![]));
    let scalar = tensor(&[2.5], &[]);
    assert_eq!((Mlx::shape(&scalar), host(&scalar)), (vec![], vec![2.5]));
}

#[test]
fn views_read_back_in_their_logical_order() {
    let t = tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    assert_eq!(host(&Mlx::permute(&t, &[1, 0]).unwrap()), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    assert_eq!(host(&Mlx::slice(&t, 1, 1, 3).unwrap()), [2.0, 3.0, 5.0, 6.0]);
    assert_eq!(
        host(&Mlx::broadcast_to(&Mlx::slice(&t, 0, 1, 2).unwrap(), &[2, 3]).unwrap()),
        [4.0, 5.0, 6.0, 4.0, 5.0, 6.0]
    );
}

#[test]
fn raw_host_bytes_are_read_at_any_alignment() {
    let vals = [1.5f32, -2.0, 0.25];
    let mut bf16 = vec![0u8];
    for v in vals {
        bf16.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    let t = Mlx::from_host(HostData::Raw { dtype: DType::BF16, bytes: &bf16[1..] }, &[3]).unwrap();
    assert_eq!((Mlx::dtype(&t), host(&t)), (DType::BF16, vals.to_vec()));
    let mut f32_bytes = vec![0u8; 3];
    for v in vals {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let t = Mlx::from_host(HostData::Raw { dtype: DType::F32, bytes: &f32_bytes[3..] }, &[3]).unwrap();
    assert_eq!((Mlx::dtype(&t), host(&t)), (DType::F32, vals.to_vec()));
    let mask = Mlx::from_host(HostData::Raw { dtype: DType::Bool, bytes: &[1, 0, 1] }, &[3]).unwrap();
    assert_eq!((Mlx::dtype(&mask), Mlx::to_host_i32(&mask).unwrap()), (DType::Bool, vec![1, 0, 1]));
}

#[test]
fn host_data_that_does_not_fill_the_shape_is_a_shape_error() {
    let cases = [
        Mlx::from_host(HostData::F32(&[1.0; 5]), &[2, 3]),
        Mlx::from_host(HostData::I32(&[1; 7]), &[2, 3]),
        Mlx::from_host(HostData::Raw { dtype: DType::BF16, bytes: &[0; 5] }, &[3]),
        Mlx::from_host(HostData::Raw { dtype: DType::F32, bytes: &[0; 8] }, &[3]),
    ];
    for r in cases {
        assert!(matches!(r, Err(Error::Shape(_))), "{r:?}");
    }
}

#[test]
fn full_fills_every_dtype_with_the_converted_value() {
    let cases = [
        (DType::F32, 2.5, vec![2.5f32; 4]),
        (DType::BF16, -1.25, vec![-1.25; 4]),
        (DType::I32, 3.9, vec![3.0; 4]),
        (DType::U32, 7.0, vec![7.0; 4]),
        (DType::Bool, 2.0, vec![1.0; 4]),
    ];
    for (dt, value, want) in cases {
        let t = Mlx::full(&[2, 2], value, dt).unwrap();
        assert_eq!((Mlx::dtype(&t), Mlx::shape(&t), host(&t)), (dt, vec![2, 2], want), "{dt}");
    }
}

#[test]
fn integer_reads_reject_float_tensors() {
    let e = Mlx::to_host_i32(&tensor(&[1.0], &[1])).unwrap_err();
    assert!(matches!(e, Error::Backend { backend: "mlx", .. }), "{e}");
}

#[test]
fn layout_ops_reject_impossible_shapes_as_shape_errors() {
    let t = tensor(&[0.0; 6], &[2, 3]);
    let other = tensor(&[0.0; 4], &[2, 2]);
    let cases = [
        ("reshape", Mlx::reshape(&t, &[4])),
        ("permute repeat", Mlx::permute(&t, &[0, 0])),
        ("permute rank", Mlx::permute(&t, &[1, 0, 2])),
        ("slice end", Mlx::slice(&t, 1, 0, 4)),
        ("slice reversed", Mlx::slice(&t, 1, 2, 1)),
        ("slice axis", Mlx::slice(&t, 2, 0, 1)),
        ("concat nothing", Mlx::concat(&[], 0)),
        ("concat axis", Mlx::concat(&[&t, &t], 2)),
        ("concat shapes", Mlx::concat(&[&t, &other], 0)),
        ("concat dtypes", Mlx::concat(&[&t, &Mlx::cast(&t, DType::BF16).unwrap()], 0)),
        ("broadcast", Mlx::broadcast_to(&t, &[2, 2])),
        ("broadcast rank", Mlx::broadcast_to(&t, &[3])),
    ];
    for (what, r) in cases {
        assert!(matches!(r, Err(Error::Shape(_))), "{what}: {r:?}");
    }
}

#[test]
fn compute_op_failures_are_mlx_backend_errors_naming_the_op() {
    let t = tensor(&[0.0; 6], &[2, 3]);
    let bad = tensor(&[0.0; 6], &[3, 2]);
    let ids = Mlx::from_host(HostData::I32(&[0, 1]), &[2]).unwrap();
    let e = backend_message(Mlx::binary(BinaryOp::Add, &t, &bad));
    assert!(e.starts_with("mlx backend: Add:") && e.contains("broadcast"), "{e}");
    let cases = [
        ("matmul", Mlx::matmul(&t, &t)),
        ("dtype mismatch", Mlx::binary(BinaryOp::Mul, &t, &Mlx::cast(&t, DType::BF16).unwrap())),
        ("float", Mlx::binary(BinaryOp::Div, &ids, &ids)),
        ("float", Mlx::unary(UnaryOp::Exp, &ids)),
        ("reduce axis", Mlx::reduce(ReduceOp::Sum, &t, 2, false)),
        ("empty axis", Mlx::reduce(ReduceOp::Max, &tensor(&[], &[2, 0]), 1, false)),
        ("float", Mlx::reduce(ReduceOp::Mean, &ids, 0, false)),
        ("gather table", Mlx::gather(&ids, &ids)),
        ("gather ids", Mlx::gather(&t, &tensor(&[0.0], &[1]))),
        ("softmax axis", Mlx::softmax(&t, 2)),
        ("linear", Mlx::linear(&t, &t, Some(&tensor(&[0.0; 3], &[3])))),
    ];
    for (needle, r) in cases {
        let e = backend_message(r);
        assert!(e.contains(needle), "{needle}: {e}");
    }
}

#[test]
fn integer_unary_ops_are_limited_to_sign_magnitude_and_square() {
    let ids = Mlx::from_host(HostData::I32(&[-2, 3]), &[2]).unwrap();
    let ok = [(UnaryOp::Neg, vec![2, -3]), (UnaryOp::Abs, vec![2, 3]), (UnaryOp::Square, vec![4, 9])];
    for (op, want) in ok {
        let out = Mlx::unary(op, &ids).unwrap();
        assert_eq!((Mlx::dtype(&out), Mlx::to_host_i32(&out).unwrap()), (DType::I32, want), "{op:?}");
    }
}

#[test]
fn sdpa_rejects_mismatched_operands_and_masks() {
    let q = tensor(&[0.0; 64], &[1, 4, 4, 4]);
    let kv = tensor(&[0.0; 24], &[1, 2, 3, 4]);
    let shape = |r: Result<Array, Error>| matches!(r, Err(Error::Shape(_)));
    assert!(shape(Mlx::sdpa(&q, &kv, &kv, 0.5, AttnMask::Causal)));
    assert!(shape(Mlx::sdpa(&q, &q, &q, 0.5, AttnMask::Segments(&[0, 2]))));
    assert!(shape(Mlx::sdpa(&q, &q, &q, 0.5, AttnMask::Segments(&[0, 3, 2, 4]))));
    assert!(shape(Mlx::sdpa(&q, &Mlx::slice(&kv, 1, 0, 1).unwrap(), &kv, 0.5, AttnMask::None)));
    assert!(shape(Mlx::sdpa(&Mlx::slice(&q, 1, 0, 3).unwrap(), &kv, &kv, 0.5, AttnMask::None)));
    assert!(shape(Mlx::sdpa(&Mlx::reshape(&q, &[4, 4, 4]).unwrap(), &kv, &kv, 0.5, AttnMask::None)));
    let half = Mlx::cast(&kv, DType::BF16).unwrap();
    assert!(Mlx::sdpa(&q, &half, &half, 0.5, AttnMask::None).is_err());
}

#[test]
fn single_or_empty_segments_attend_like_no_mask() {
    let vals: Vec<f32> = (0..96).map(|i| ((i * 7 % 11) as f32 - 5.0) / 5.0).collect();
    let x = tensor(&vals, &[1, 2, 6, 8]);
    let full = host(&Mlx::sdpa(&x, &x, &x, 0.35, AttnMask::None).unwrap());
    for cu in [&[0, 6][..], &[0, 0, 6, 6]] {
        assert_eq!(host(&Mlx::sdpa(&x, &x, &x, 0.35, AttnMask::Segments(cu)).unwrap()), full, "{cu:?}");
    }
}

#[test]
fn eval_and_async_eval_accept_empty_and_pending_work() {
    Mlx::eval(&[]).unwrap();
    Mlx::async_eval(&[]).unwrap();
    let t = Mlx::binary(BinaryOp::Add, &tensor(&[1.0, 2.0], &[2]), &tensor(&[3.0, 4.0], &[2])).unwrap();
    Mlx::async_eval(&[&t]).unwrap();
    archon_mlx::synchronize().unwrap();
    Mlx::eval(&[&t, &t]).unwrap();
    assert_eq!(host(&t), [4.0, 6.0]);
}

#[test]
fn arrays_move_between_threads_with_their_own_streams() {
    let a = tensor(&[1.0, 2.0, 3.0], &[3]);
    let b = std::thread::spawn(move || {
        let doubled = Mlx::binary(BinaryOp::Add, &a, &a).unwrap();
        (host(&doubled), doubled)
    })
    .join()
    .unwrap();
    assert_eq!(b.0, [2.0, 4.0, 6.0]);
    assert_eq!(host(&Mlx::binary(BinaryOp::Mul, &b.1, &b.1).unwrap()), [4.0, 16.0, 36.0]);
}
