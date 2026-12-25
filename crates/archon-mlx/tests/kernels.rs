use archon_conformance::backend::tol_sdpa_backward;
use archon_conformance::{Composed, Tol};
use archon_core::attention::sdpa_backward_composed;
use archon_core::backend::rope_composed;
use archon_core::{AttnMask, Backend, BinaryOp, DType, Error, HostData, UnaryOp};
use archon_mlx::{Array, Mlx};
use archon_reference::Reference;

const FLOATS: [DType; 3] = [DType::F32, DType::BF16, DType::F16];
const ACTIVATIONS: [UnaryOp; 3] = [UnaryOp::Silu, UnaryOp::GeluTanh, UnaryOp::GeluErf];
const EPS: f32 = 1e-6;
const ROPE_MAX_ERR: f32 = 1e-6 * 16.0;

fn values(n: usize, seed: u32, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            lo + (s as f32 / u32::MAX as f32) * (hi - lo)
        })
        .collect()
}

fn rand(shape: &[usize], dt: DType, seed: u32) -> Array {
    let v = values(shape.iter().product(), seed, -4.0, 4.0);
    Mlx::cast(&Mlx::from_host(HostData::F32(&v), shape).unwrap(), dt).unwrap()
}

fn host(a: &Array) -> Vec<f32> {
    Mlx::to_host_f32(a).unwrap()
}

fn to_reference(a: &Array) -> <Reference as Backend>::Tensor {
    let t = Reference::from_host(HostData::F32(&host(a)), &a.shape()).unwrap();
    Reference::cast(&t, a.dtype()).unwrap()
}

fn one_rounding(dt: DType) -> f32 {
    match dt {
        DType::F32 => 1e-6,
        DType::BF16 => 8e-3,
        _ => 1e-3,
    }
}

fn assert_relative(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol * (1.0 + w.abs()), "{what}: [{i}] {g} vs {w}");
    }
}

fn max_abs_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
}

fn rows(a: &Array, start: usize, end: usize) -> Vec<f32> {
    host(&Mlx::slice(a, 0, start, end).unwrap())
}

fn strided_heads(rows: usize, h: usize, d: usize, dt: DType, seed: u32) -> Array {
    let qkv = rand(&[rows, 2 * h * d], dt, seed);
    Mlx::reshape(&Mlx::slice(&qkv, 1, 0, h * d).unwrap(), &[rows, h, d]).unwrap()
}

#[test]
fn activations_match_the_f64_reference_within_one_output_rounding() {
    for dt in FLOATS {
        for shape in [vec![7usize, 3], vec![3, 1024], vec![1, 9728]] {
            let x = rand(&shape, dt, 1);
            for op in ACTIVATIONS {
                let got = Mlx::unary(op, &x).unwrap();
                assert_eq!((got.shape(), got.dtype()), (shape.clone(), dt));
                let want = Reference::to_host_f32(&Reference::unary(op, &to_reference(&x)).unwrap()).unwrap();
                assert_relative(&host(&got), &want, one_rounding(dt), &format!("{op:?} {shape:?} {dt}"));
            }
        }
    }
}

#[test]
fn activations_read_strided_views_like_their_contiguous_copies() {
    for dt in FLOATS {
        let view = Mlx::permute(&rand(&[6, 33], dt, 2), &[1, 0]).unwrap();
        let copy = Mlx::cast(&Mlx::from_host(HostData::F32(&host(&view)), &[33, 6]).unwrap(), dt).unwrap();
        for op in ACTIVATIONS {
            assert_eq!(host(&Mlx::unary(op, &view).unwrap()), host(&Mlx::unary(op, &copy).unwrap()), "{op:?} {dt}");
        }
    }
}

#[test]
fn activations_require_a_float_input() {
    let ids = Mlx::from_host(HostData::I32(&[1, 2, 3]), &[3]).unwrap();
    for op in ACTIVATIONS {
        let e = Mlx::unary(op, &ids).unwrap_err();
        assert!(matches!(e, Error::Backend { backend: "mlx", .. }), "{op:?}: {e}");
        assert!(e.to_string().contains("float"), "{op:?}: {e}");
    }
}

#[test]
fn glu_kernel_matches_the_reference_activation_times_up() {
    for dt in FLOATS {
        for shape in [vec![7usize, 3], vec![3, 1024], vec![1, 9728]] {
            let (g, u) = (rand(&shape, dt, 1), rand(&shape, dt, 2));
            for op in ACTIVATIONS {
                let got = Mlx::glu(op, &g, &u).unwrap();
                let act = Reference::unary(op, &to_reference(&g)).unwrap();
                let want = Reference::binary(BinaryOp::Mul, &act, &to_reference(&u)).unwrap();
                let want = Reference::to_host_f32(&want).unwrap();
                assert_relative(&host(&got), &want, one_rounding(dt), &format!("glu {op:?} {shape:?} {dt}"));
            }
        }
    }
}

#[test]
fn glu_reads_the_halves_of_a_fused_projection_through_their_strides() {
    for dt in FLOATS {
        let fused = rand(&[5, 2 * 96], dt, 3);
        let (g, u) = (Mlx::slice(&fused, 1, 0, 96).unwrap(), Mlx::slice(&fused, 1, 96, 192).unwrap());
        let copy = |a: &Array| Mlx::cast(&Mlx::from_host(HostData::F32(&host(a)), &[5, 96]).unwrap(), dt).unwrap();
        for op in ACTIVATIONS {
            let got = host(&Mlx::glu(op, &g, &u).unwrap());
            assert_eq!(got, host(&Mlx::glu(op, &copy(&g), &copy(&u)).unwrap()), "glu {op:?} {dt}");
        }
    }
}

#[test]
fn glu_outside_the_kernel_is_activation_times_up() {
    for dt in FLOATS {
        let g = rand(&[3, 8], dt, 4);
        let cases = [(UnaryOp::Silu, rand(&[1, 8], dt, 5)), (UnaryOp::Tanh, rand(&[3, 8], dt, 6))];
        for (op, u) in cases {
            let got = Mlx::glu(op, &g, &u).unwrap();
            let want = Mlx::binary(BinaryOp::Mul, &Mlx::unary(op, &g).unwrap(), &u).unwrap();
            assert_eq!(got.shape(), vec![3, 8]);
            assert_eq!(host(&got), host(&want), "glu {op:?} up {:?} {dt}", u.shape());
        }
    }
    let e = Mlx::glu(UnaryOp::Silu, &rand(&[2, 4], DType::F32, 7), &rand(&[2, 4], DType::BF16, 8)).unwrap_err();
    assert!(matches!(e, Error::Backend { .. }) && e.to_string().contains("dtype mismatch"), "{e}");
}

#[test]
fn rope_kernel_matches_the_composition_for_strided_and_broadcast_tables() {
    for dt in FLOATS {
        let x = Mlx::permute(&rand(&[4, 5, 64], dt, 3), &[1, 0, 2]).unwrap();
        for cs in [vec![4, 64], vec![1, 4, 64], vec![5, 1, 64]] {
            let (c, s) = (rand(&cs, dt, 4), rand(&cs, dt, 5));
            let got = Mlx::rope(&x, &c, &s).unwrap();
            assert_eq!((got.shape(), got.dtype()), (vec![5, 4, 64], dt));
            let want = Composed::<Mlx>::rope(&x, &c, &s).unwrap();
            let err = max_abs_err(&host(&got), &host(&want));
            assert!(err <= ROPE_MAX_ERR, "rope tables {cs:?} {dt}: max|err| {err:e}");
        }
    }
}

#[test]
fn rope_kernel_computes_in_f32_tables_and_rounds_once_to_the_input_dtype() {
    for dt in FLOATS {
        let x = rand(&[6, 3, 32], dt, 6);
        let (c, s) = (rand(&[6, 1, 32], DType::F32, 7), rand(&[6, 1, 32], DType::F32, 8));
        let got = Mlx::rope(&x, &c, &s).unwrap();
        assert_eq!(got.dtype(), dt);
        let want = Composed::<Mlx>::rope(&x, &c, &s).unwrap();
        let err = max_abs_err(&host(&got), &host(&want));
        assert!(err <= ROPE_MAX_ERR, "rope f32 tables {dt}: max|err| {err:e}");
    }
}

#[test]
fn rope_outside_the_kernel_is_the_rotate_half_composition() {
    let x = rand(&[4, 2, 16], DType::F32, 9);
    let half = |shape: &[usize], seed| rand(shape, DType::BF16, seed);
    let (c, s) = (half(&[4, 1, 16], 10), half(&[4, 1, 16], 11));
    let got = Mlx::rope(&x, &c, &s).unwrap();
    assert_eq!((got.shape(), got.dtype()), (vec![4, 2, 16], DType::F32));
    assert_eq!(host(&got), host(&rope_composed::<Mlx>(&x, &c, &s).unwrap()));
    let x = rand(&[2, 16], DType::F32, 12);
    let (c, s) = (rand(&[3, 2, 16], DType::F32, 13), rand(&[3, 2, 16], DType::F32, 14));
    let got = Mlx::rope(&x, &c, &s).unwrap();
    assert_eq!(host(&got), host(&rope_composed::<Mlx>(&x, &c, &s).unwrap()));
}

#[test]
fn rope_rejects_odd_or_missing_head_dims_and_mixed_integer_tables() {
    let x = rand(&[2, 7], DType::F32, 15);
    let t = rand(&[2, 7], DType::F32, 16);
    assert!(matches!(Mlx::rope(&x, &t, &t), Err(Error::Shape(_))));
    let scalar = Mlx::full(&[], 1.0, DType::F32).unwrap();
    assert!(matches!(Mlx::rope(&scalar, &scalar, &scalar), Err(Error::Shape(_))));
    let x = rand(&[2, 8], DType::F32, 17);
    let ids = Mlx::full(&[2, 8], 1.0, DType::I32).unwrap();
    assert!(matches!(Mlx::rope(&x, &ids, &ids), Err(Error::DType(_))));
}

#[test]
fn add_rms_norm_kernel_sums_exactly_and_normalizes_within_two_roundings() {
    for dt in FLOATS {
        for shape in [vec![3usize, 2560], vec![2, 5, 37]] {
            let (x, r) = (rand(&shape, dt, 6), rand(&shape, dt, 7));
            let w = rand(&shape[shape.len() - 1..], dt, 8);
            let (s, n) = Mlx::add_rms_norm(&x, &r, &w, EPS).unwrap();
            let (ws, wn) = Composed::<Mlx>::add_rms_norm(&x, &r, &w, EPS).unwrap();
            assert_eq!((s.shape(), n.shape(), n.dtype()), (shape.clone(), shape.clone(), dt));
            assert_eq!(host(&s), host(&ws), "add_rms_norm sum {shape:?} {dt}");
            assert_relative(&host(&n), &host(&wn), 2.0 * one_rounding(dt), &format!("add_rms_norm {shape:?} {dt}"));
        }
    }
}

#[test]
fn add_rms_norm_rows_do_not_depend_on_the_rest_of_the_batch() {
    for dt in FLOATS {
        let (x, r, w) = (rand(&[6, 300], dt, 18), rand(&[6, 300], dt, 19), rand(&[300], dt, 20));
        let (_, batched) = Mlx::add_rms_norm(&x, &r, &w, EPS).unwrap();
        for i in 0..6 {
            let row = |a: &Array| Mlx::slice(a, 0, i, i + 1).unwrap();
            let (_, alone) = Mlx::add_rms_norm(&row(&x), &row(&r), &w, EPS).unwrap();
            assert_eq!(host(&alone), rows(&batched, i, i + 1), "row {i} {dt}");
        }
    }
}

#[test]
fn add_rms_norm_outside_the_kernel_is_add_then_rms_norm() {
    for dt in FLOATS {
        let (x, r, w) = (rand(&[3, 16], dt, 21), rand(&[1, 16], dt, 22), rand(&[16], dt, 23));
        let (s, n) = Mlx::add_rms_norm(&x, &r, &w, EPS).unwrap();
        let sum = Mlx::binary(BinaryOp::Add, &x, &r).unwrap();
        assert_eq!(host(&s), host(&sum), "broadcast residual sum {dt}");
        assert_eq!(host(&n), host(&Mlx::rms_norm(&sum, &w, EPS).unwrap()), "broadcast residual norm {dt}");
    }
    let (x, r) = (rand(&[3, 16], DType::F32, 24), rand(&[3, 16], DType::F32, 25));
    assert!(matches!(Mlx::add_rms_norm(&x, &r, &rand(&[8], DType::F32, 26), EPS), Err(Error::Shape(_))));
    let r16 = rand(&[3, 16], DType::BF16, 27);
    assert!(Mlx::add_rms_norm(&x, &r16, &rand(&[16], DType::F32, 28), EPS).is_err());
}

#[test]
fn rms_norm_rope_kernel_matches_the_composition_within_two_roundings() {
    for dt in FLOATS {
        for (h, d, tables) in [(32usize, 128usize, dt), (3, 64, DType::F32), (2, 10, dt), (1, 512, dt)] {
            let x = strided_heads(5, h, d, dt, 9);
            let w = rand(&[d], dt, 10);
            let (c, s) = (rand(&[5, 1, d], tables, 11), rand(&[5, 1, d], tables, 12));
            let got = Mlx::rms_norm_rope(&x, &w, EPS, &c, &s).unwrap();
            assert_eq!((got.shape(), got.dtype()), (vec![5, h, d], dt));
            let want = Composed::<Mlx>::rms_norm_rope(&x, &w, EPS, &c, &s).unwrap();
            let what = format!("rms_norm_rope ({h},{d}) {tables} tables {dt}");
            assert_relative(&host(&got), &host(&want), 2.0 * one_rounding(dt), &what);
        }
    }
}

#[test]
fn rms_norm_rope_heads_do_not_depend_on_the_rest_of_the_batch() {
    for dt in FLOATS {
        let x = strided_heads(4, 3, 64, dt, 29);
        let w = rand(&[64], dt, 30);
        let (c, s) = (rand(&[4, 1, 64], dt, 31), rand(&[4, 1, 64], dt, 32));
        let batched = Mlx::rms_norm_rope(&x, &w, EPS, &c, &s).unwrap();
        for i in 0..4 {
            let row = |a: &Array| Mlx::slice(a, 0, i, i + 1).unwrap();
            let alone = Mlx::rms_norm_rope(&row(&x), &w, EPS, &row(&c), &row(&s)).unwrap();
            assert_eq!(host(&alone), rows(&batched, i, i + 1), "row {i} {dt}");
        }
    }
}

#[test]
fn rms_norm_rope_outside_the_kernel_is_rope_of_rms_norm() {
    for dt in FLOATS {
        for (d, cs) in [(576usize, vec![3, 1, 576]), (16, vec![1, 3, 2, 16])] {
            let x = rand(&[3, 2, d], dt, 33);
            let w = rand(&[d], dt, 34);
            let (c, s) = (rand(&cs, dt, 35), rand(&cs, dt, 36));
            let got = Mlx::rms_norm_rope(&x, &w, EPS, &c, &s).unwrap();
            let want = Mlx::rope(&Mlx::rms_norm(&x, &w, EPS).unwrap(), &c, &s).unwrap();
            assert_eq!(got.shape(), want.shape());
            assert_eq!(host(&got), host(&want), "rms_norm_rope D{d} tables {cs:?} {dt}");
        }
    }
    let x = rand(&[3, 2, 16], DType::F32, 37);
    let t = rand(&[3, 1, 16], DType::F32, 38);
    assert!(matches!(Mlx::rms_norm_rope(&x, &rand(&[8], DType::F32, 39), EPS, &t, &t), Err(Error::Shape(_))));
}

#[test]
fn fused_kernels_map_empty_inputs_to_empty_outputs() {
    for dt in FLOATS {
        let x = rand(&[0, 64], dt, 40);
        for op in ACTIVATIONS {
            assert_eq!(Mlx::unary(op, &x).unwrap().shape(), vec![0, 64]);
            assert_eq!(Mlx::glu(op, &x, &x).unwrap().shape(), vec![0, 64]);
        }
        assert_eq!(Mlx::rope(&x, &x, &x).unwrap().shape(), vec![0, 64]);
        let w = rand(&[64], dt, 41);
        let (s, n) = Mlx::add_rms_norm(&x, &x, &w, EPS).unwrap();
        assert_eq!((s.shape(), n.shape()), (vec![0, 64], vec![0, 64]));
        let heads = rand(&[0, 2, 64], dt, 42);
        let got = Mlx::rms_norm_rope(&heads, &w, EPS, &heads, &heads).unwrap();
        assert_eq!(got.shape(), vec![0, 2, 64]);
        assert!(host(&got).is_empty());
    }
}

type AttentionDims = (usize, usize, usize, usize, usize);

fn attention_inputs(dt: DType, (hq, hkv, l, s, d): AttentionDims, seed: u32, mask: AttnMask<'_>) -> [Array; 5] {
    let t = |shape: &[usize], k: u32| {
        let v = values(shape.iter().product(), seed + k, -2.0, 2.0);
        Mlx::cast(&Mlx::from_host(HostData::F32(&v), shape).unwrap(), dt).unwrap()
    };
    let (q, k, v, g) = (t(&[1, hq, l, d], 0), t(&[1, hkv, s, d], 1), t(&[1, hkv, s, d], 2), t(&[1, hq, l, d], 3));
    let o = Mlx::sdpa(&q, &k, &v, (d as f32).powf(-0.5), mask).unwrap_or_else(|_| g.clone());
    [q, k, v, o, g]
}

fn assert_tol(got: &[f32], want: &[f32], tol: Tol, what: &str) {
    let (err, ok) = tol.compare(got, want);
    assert!(ok, "{what}: max|err| {err:e}");
}

#[test]
fn sdpa_backward_matches_the_reference_gradient_for_full_and_causal_masks() {
    for dt in FLOATS {
        for dims in [(4usize, 2usize, 7usize, 7usize, 32usize), (2, 1, 12, 20, 64), (8, 2, 33, 33, 128)] {
            let scale = (dims.4 as f32).powf(-0.5);
            for mask in [AttnMask::None, AttnMask::Causal] {
                let [q, k, v, o, g] = attention_inputs(dt, dims, 1, mask);
                let got = Mlx::sdpa_backward(&q, &k, &v, &o, &g, scale, mask).unwrap();
                let [rq, rk, rv, ro, rg] = [&q, &k, &v, &o, &g].map(to_reference);
                let want = Reference::sdpa_backward(&rq, &rk, &rv, &ro, &rg, scale, mask).unwrap();
                for ((name, a), b) in ["dq", "dk", "dv"].iter().zip(&got).zip(&want) {
                    assert_eq!((a.shape(), a.dtype()), (Reference::shape(b), dt), "{name}");
                    let want = Reference::to_host_f32(b).unwrap();
                    assert_tol(&host(a), &want, tol_sdpa_backward(dt), &format!("{name} {dims:?} {mask:?} {dt}"));
                }
            }
        }
    }
}

#[test]
fn sdpa_backward_with_segment_masks_is_the_composed_gradient() {
    for dt in FLOATS {
        let mask = AttnMask::Segments(&[0, 4, 9]);
        let [q, k, v, o, g] = attention_inputs(dt, (2, 1, 9, 9, 16), 2, mask);
        let got = Mlx::sdpa_backward(&q, &k, &v, &o, &g, 0.25, mask).unwrap();
        let want = sdpa_backward_composed::<Mlx>(&q, &k, &v, &o, &g, 0.25, mask).unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert_eq!(host(a), host(b), "{dt}");
        }
    }
}

#[test]
fn sdpa_backward_rejects_mismatched_shapes_and_causal_masks_with_fewer_keys() {
    let [q, k, v, o, g] = attention_inputs(DType::F32, (4, 2, 6, 4, 16), 3, AttnMask::None);
    let bad = |q: &Array, k: &Array, v: &Array, o: &Array, g: &Array, mask| {
        matches!(Mlx::sdpa_backward(q, k, v, o, g, 0.25, mask), Err(Error::Shape(_)))
    };
    assert!(bad(&q, &k, &v, &o, &g, AttnMask::Causal));
    let short_g = Mlx::slice(&g, 2, 0, 5).unwrap();
    assert!(bad(&q, &k, &v, &o, &short_g, AttnMask::None));
    let three_heads = Mlx::slice(&q, 1, 0, 3).unwrap();
    let three_heads_g = Mlx::slice(&g, 1, 0, 3).unwrap();
    let three_heads_o = Mlx::slice(&o, 1, 0, 3).unwrap();
    assert!(bad(&three_heads, &k, &v, &three_heads_o, &three_heads_g, AttnMask::None));
    let flat = Mlx::reshape(&q, &[4, 6, 16]).unwrap();
    assert!(bad(&flat, &k, &v, &o, &g, AttnMask::None));
}

#[test]
fn glu_backward_kernel_matches_composed_and_strided_views() {
    for dt in FLOATS {
        for op in [UnaryOp::Silu, UnaryOp::GeluTanh] {
            let fused = rand(&[5, 2 * 96], dt, 50);
            let (gate, up) = (Mlx::slice(&fused, 1, 0, 96).unwrap(), Mlx::slice(&fused, 1, 96, 192).unwrap());
            let g = rand(&[5, 96], dt, 51);
            let got = Mlx::glu_backward(op, &gate, &up, &g).unwrap();
            let want = Composed::<Mlx>::glu_backward(op, &gate, &up, &g).unwrap();
            for (name, (a, b)) in ["dgate", "dup"].iter().zip(got.iter().zip(&want)) {
                assert_eq!((a.shape(), a.dtype()), (vec![5, 96], dt), "{name} {op:?} {dt}");
                let tol = if op == UnaryOp::GeluTanh && dt == DType::F32 {
                    8.0 * one_rounding(dt)
                } else {
                    2.0 * one_rounding(dt)
                };
                assert_relative(&host(a), &host(b), tol, &format!("glu_bwd {name} {op:?} {dt}"));
            }
        }
        let empty = rand(&[0, 64], dt, 52);
        let [dg, du] = Mlx::glu_backward(UnaryOp::Silu, &empty, &empty, &empty).unwrap();
        assert_eq!((dg.shape(), du.shape()), (vec![0, 64], vec![0, 64]));
    }
}

#[test]
fn rms_norm_backward_dx_kernel_matches_composed_and_is_row_independent() {
    for dt in FLOATS {
        for shape in [vec![4usize, 256], vec![3, 128], vec![2, 5, 37]] {
            let x = rand(&shape, dt, 60);
            let g = rand(&shape, dt, 61);
            let w = rand(&shape[shape.len() - 1..], dt, 62);
            let got = Mlx::rms_norm_backward_dx(&x, &w, EPS, &g).unwrap();
            let want = Composed::<Mlx>::rms_norm_backward_dx(&x, &w, EPS, &g).unwrap();
            assert_eq!((got.shape(), got.dtype()), (shape.clone(), dt));
            assert_relative(&host(&got), &host(&want), 2.0 * one_rounding(dt), &format!("rms_bwd {shape:?} {dt}"));
        }
        let x = rand(&[6, 128], dt, 63);
        let g = rand(&[6, 128], DType::F32, 64);
        let w = rand(&[128], dt, 65);
        let batched = Mlx::rms_norm_backward_dx(&x, &w, EPS, &g).unwrap();
        for i in 0..6 {
            let row = |a: &Array| Mlx::slice(a, 0, i, i + 1).unwrap();
            let alone = Mlx::rms_norm_backward_dx(&row(&x), &w, EPS, &row(&g)).unwrap();
            assert_eq!(host(&alone), rows(&batched, i, i + 1), "rms_bwd row {i} {dt}");
        }
    }
}
