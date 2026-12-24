use archon_core::attention::{check_attend, paged_attention_composed, scatter_rows_host, sdpa_backward_composed};
use archon_core::{AttnMask, Backend, BinaryOp, DType, Error, PagedMeta, PagedSeq, Tensor};
use archon_reference::{CpuTensor, Reference};

type T = Tensor<Reference>;
type Meta = PagedMeta<Reference>;

fn seq(q_len: usize, kv_len: usize, blocks: &[u32]) -> PagedSeq {
    PagedSeq { q_len, kv_len, blocks: blocks.to_vec() }
}

fn ints(t: &CpuTensor) -> (Vec<usize>, Vec<i32>) {
    (Reference::shape(t), Reference::to_host_i32(t).unwrap())
}

fn tensor(values: &[f32], shape: &[usize], dtype: DType) -> T {
    T::from_f32(values, shape).unwrap().cast(dtype).unwrap()
}

fn two_seq_meta() -> Meta {
    Meta::new(2, 6, vec![seq(2, 3, &[4, 1]), seq(1, 4, &[0, 2])]).unwrap()
}

#[test]
fn paged_meta_lays_out_cumulative_rows_tables_and_pool_rows() {
    let m = Meta::new(4, 8, vec![seq(1, 6, &[3, 5]), seq(3, 3, &[0])]).unwrap();
    assert_eq!((m.block_size(), m.num_blocks(), m.slots()), (4, 8, 32));
    assert_eq!(m.seqs(), [seq(1, 6, &[3, 5]), seq(3, 3, &[0])]);
    assert_eq!((m.cu_q(), m.cu_kv()), (&[0, 1, 4][..], &[0, 6, 9][..]));
    assert_eq!((m.rows(), m.max_blocks()), (4, 2));
    assert_eq!(ints(m.block_tables()), (vec![2, 2], vec![3, 5, 0, 0]));
    assert_eq!(ints(m.kv_rows()), (vec![9], vec![12, 13, 14, 15, 20, 21, 0, 1, 2]));
    assert_eq!(ints(m.write_rows()), (vec![4], vec![21, 0, 1, 2]));
}

#[test]
fn paged_meta_map_keeps_the_host_layout_and_converts_device_tensors() {
    let m = two_seq_meta();
    let doubled = m.map::<Reference>(|t| Reference::binary(BinaryOp::Add, t, t).unwrap());
    assert_eq!((doubled.seqs(), doubled.cu_q(), doubled.cu_kv()), (m.seqs(), m.cu_q(), m.cu_kv()));
    assert_eq!((doubled.slots(), doubled.max_blocks()), (m.slots(), m.max_blocks()));
    let twice = |t: &CpuTensor| ints(t).1.iter().map(|r| r * 2).collect::<Vec<_>>();
    assert_eq!(ints(doubled.kv_rows()).1, twice(m.kv_rows()));
    assert_eq!(ints(doubled.write_rows()).1, twice(m.write_rows()));
}

#[test]
fn paged_meta_accepts_the_largest_i32_addressable_pool() {
    let m = Meta::new(i32::MAX as usize, 1, vec![seq(1, 1, &[0])]).unwrap();
    assert_eq!(m.slots(), i32::MAX as usize);
}

#[test]
fn paged_meta_rejects_invalid_steps() {
    let cases: [(&str, usize, usize, Vec<PagedSeq>); 10] = [
        ("zero block size", 0, 4, vec![seq(1, 1, &[0])]),
        ("pool beyond i32 rows", 1 << 16, 1 << 16, vec![seq(1, 1, &[0])]),
        ("pool size overflows", usize::MAX, 2, vec![seq(1, 1, &[0])]),
        ("no sequences", 4, 4, vec![]),
        ("zero query rows", 4, 4, vec![seq(0, 1, &[0])]),
        ("more queries than keys", 4, 4, vec![seq(3, 2, &[0])]),
        ("keys beyond the block table", 4, 4, vec![seq(1, 5, &[0])]),
        ("no blocks", 4, 4, vec![seq(1, 1, &[])]),
        ("block id out of the pool", 4, 4, vec![seq(1, 1, &[4])]),
        ("two sequences write one pool row", 4, 4, vec![seq(1, 2, &[1]), seq(2, 2, &[1])]),
    ];
    for (why, block_size, num_blocks, seqs) in cases {
        assert!(matches!(Meta::new(block_size, num_blocks, seqs), Err(Error::Invalid(_))), "{why}");
    }
}

#[test]
fn paged_meta_check_returns_head_counts_and_head_dim() {
    let m = two_seq_meta();
    let (q, pool) = (T::zeros(&[3, 4, 8], DType::BF16).unwrap(), T::zeros(&[12, 2, 8], DType::BF16).unwrap());
    assert_eq!(m.check(q.inner(), pool.inner(), pool.inner()).unwrap(), (4, 2, 8));
}

#[test]
fn paged_meta_check_rejects_mismatched_operands_with_a_shape_error() {
    let m = two_seq_meta();
    let z = |shape: &[usize], dt| T::zeros(shape, dt).unwrap();
    let f = DType::F32;
    let cases = [
        ("q not rank 3", z(&[3, 2], f), z(&[12, 1, 1], f), z(&[12, 1, 1], f)),
        ("q rows differ from the step", z(&[4, 2, 1], f), z(&[12, 1, 1], f), z(&[12, 1, 1], f)),
        ("pool rows differ from the slots", z(&[3, 2, 1], f), z(&[10, 1, 1], f), z(&[10, 1, 1], f)),
        ("head dims differ", z(&[3, 2, 2], f), z(&[12, 1, 1], f), z(&[12, 1, 1], f)),
        ("no kv heads", z(&[3, 2, 1], f), z(&[12, 0, 1], f), z(&[12, 0, 1], f)),
        ("kv heads do not divide q heads", z(&[3, 3, 1], f), z(&[12, 2, 1], f), z(&[12, 2, 1], f)),
        ("v pool shape differs", z(&[3, 2, 1], f), z(&[12, 1, 1], f), z(&[12, 1, 2], f)),
        ("pool dtype differs", z(&[3, 2, 1], f), z(&[12, 1, 1], DType::BF16), z(&[12, 1, 1], f)),
        ("integer dtype", z(&[3, 2, 1], DType::I32), z(&[12, 1, 1], DType::I32), z(&[12, 1, 1], DType::I32)),
    ];
    for (why, q, k, v) in cases {
        assert!(matches!(m.check(q.inner(), k.inner(), v.inner()), Err(Error::Shape(_))), "{why}");
        assert!(matches!(archon_core::tensor::paged_attention(&q, &k, &v, &m, 1.0), Err(Error::Shape(_))), "{why}");
    }
}

#[test]
fn paged_attention_attends_each_sequences_bottom_right_causal_window() {
    let m = two_seq_meta();
    let q = T::zeros(&[3, 2, 1], DType::F32).unwrap();
    let k_pool = T::zeros(&[12, 1, 1], DType::F32).unwrap();
    let v_pool = T::from_f32(&(0..12).map(|r| r as f32).collect::<Vec<_>>(), &[12, 1, 1]).unwrap();
    let want = [8.5, 8.5, 19.0 / 3.0, 19.0 / 3.0, 2.5, 2.5];
    let composed = paged_attention_composed::<Reference>(q.inner(), k_pool.inner(), v_pool.inner(), &m, 1.0).unwrap();
    let fused = archon_core::tensor::paged_attention(&q, &k_pool, &v_pool, &m, 1.0).unwrap();
    for got in [Reference::to_host_f32(&composed).unwrap(), fused.to_vec_f32().unwrap()] {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-6 * w, "{got:?}");
        }
    }
    assert_eq!(Reference::shape(&composed), [3, 2, 1]);
}

#[test]
fn check_attend_returns_rows_heads_and_head_dim() {
    let (q, kv) = (T::zeros(&[5, 4, 8], DType::F32).unwrap(), T::zeros(&[5, 2, 8], DType::F32).unwrap());
    assert_eq!(check_attend(&q, &kv, &kv, &[2, 3]).unwrap(), (5, 4, 2, 8));
}

#[test]
fn check_attend_rejects_mismatched_step_operands_with_a_shape_error() {
    let z = |shape: &[usize]| T::zeros(shape, DType::F32).unwrap();
    let cases = [
        ("q not rank 3", z(&[5, 4]), z(&[5, 2, 8]), z(&[5, 2, 8]), vec![5]),
        ("k rows differ", z(&[5, 4, 8]), z(&[4, 2, 8]), z(&[4, 2, 8]), vec![5]),
        ("rows differ from the step", z(&[5, 4, 8]), z(&[5, 2, 8]), z(&[5, 2, 8]), vec![2, 2]),
        ("head dims differ", z(&[5, 4, 8]), z(&[5, 2, 4]), z(&[5, 2, 4]), vec![5]),
        ("v differs from k", z(&[5, 4, 8]), z(&[5, 2, 8]), z(&[5, 1, 8]), vec![5]),
        ("no kv heads", z(&[5, 4, 8]), z(&[5, 0, 8]), z(&[5, 0, 8]), vec![5]),
        ("kv heads do not divide q heads", z(&[5, 4, 8]), z(&[5, 3, 8]), z(&[5, 3, 8]), vec![5]),
    ];
    for (why, q, k, v, lens) in cases {
        assert!(matches!(check_attend(&q, &k, &v, &lens), Err(Error::Shape(_))), "{why}");
    }
}

#[test]
fn scatter_rows_replaces_exactly_the_indexed_rows() {
    let dst = tensor(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[4, 2], DType::BF16);
    let idx = T::from_i32(&[3, 0], &[2]).unwrap();
    let src = tensor(&[-1.0, -2.0, -3.0, -4.0], &[2, 2], DType::BF16);
    let want = [-3.0, -4.0, 2.0, 3.0, 4.0, 5.0, -1.0, -2.0];
    let host = scatter_rows_host::<Reference>(dst.inner(), idx.inner(), src.inner()).unwrap();
    assert_eq!((Reference::dtype(&host), Reference::to_host_f32(&host).unwrap()), (DType::BF16, want.to_vec()));
    let via_tensor = dst.scatter_rows(&idx, &src).unwrap();
    assert_eq!((via_tensor.shape(), via_tensor.to_vec_f32().unwrap()), (vec![4, 2], want.to_vec()));
    let none = dst.scatter_rows(&T::from_i32(&[], &[0]).unwrap(), &tensor(&[], &[0, 2], DType::BF16)).unwrap();
    assert_eq!(none.to_vec_f32().unwrap(), dst.to_vec_f32().unwrap());
}

#[test]
fn scatter_rows_rejects_malformed_operands_with_a_shape_error() {
    let f = DType::F32;
    let dst = tensor(&[0.0; 8], &[4, 2], f);
    let i32s = |v: &[i32]| T::from_i32(v, &[v.len()]).unwrap();
    let cases = [
        (
            "integer destination",
            T::zeros(&[4, 2], DType::I32).unwrap(),
            i32s(&[0]),
            T::zeros(&[1, 2], DType::I32).unwrap(),
        ),
        ("rank-0 destination", T::scalar(0.0, f).unwrap(), i32s(&[0]), tensor(&[0.0], &[1], f)),
        ("source dtype differs", dst.clone(), i32s(&[0]), tensor(&[0.0; 2], &[1, 2], DType::BF16)),
        ("float indices", dst.clone(), tensor(&[0.0], &[1], f), tensor(&[0.0; 2], &[1, 2], f)),
        ("indices not rank 1", dst.clone(), T::from_i32(&[0], &[1, 1]).unwrap(), tensor(&[0.0; 2], &[1, 2], f)),
        ("source rows differ from indices", dst.clone(), i32s(&[0, 1]), tensor(&[0.0; 2], &[1, 2], f)),
        ("source row shape differs", dst.clone(), i32s(&[0]), tensor(&[0.0; 3], &[1, 3], f)),
    ];
    for (why, d, i, s) in cases {
        assert!(matches!(d.scatter_rows(&i, &s), Err(Error::Shape(_))), "{why}");
        assert!(
            matches!(scatter_rows_host::<Reference>(d.inner(), i.inner(), s.inner()), Err(Error::Shape(_))),
            "{why}"
        );
    }
}

#[test]
fn scatter_rows_rejects_repeated_or_out_of_range_rows_as_invalid() {
    let dst = tensor(&[0.0; 8], &[4, 2], DType::F32);
    let src = tensor(&[0.0; 4], &[2, 2], DType::F32);
    for rows in [[1, 1], [0, 4], [-1, 0]] {
        let idx = T::from_i32(&rows, &[2]).unwrap();
        assert!(matches!(dst.scatter_rows(&idx, &src), Err(Error::Invalid(_))), "{rows:?}");
        assert!(matches!(
            scatter_rows_host::<Reference>(dst.inner(), idx.inner(), src.inner()),
            Err(Error::Invalid(_))
        ));
    }
}

#[test]
fn sdpa_backward_of_a_single_key_routes_the_whole_gradient_to_v() {
    let q = tensor(&[0.5, -1.0], &[1, 1, 1, 2], DType::F32);
    let k = tensor(&[2.0, 0.25], &[1, 1, 1, 2], DType::F32);
    let v = tensor(&[3.0, -4.0], &[1, 1, 1, 2], DType::F32);
    let g = tensor(&[0.75, 1.5], &[1, 1, 1, 2], DType::F32);
    for mask in [AttnMask::None, AttnMask::Causal, AttnMask::Segments(&[0, 1])] {
        let [dq, dk, dv] =
            sdpa_backward_composed::<Reference>(q.inner(), k.inner(), v.inner(), v.inner(), g.inner(), 0.5, mask)
                .unwrap();
        assert_eq!(Reference::to_host_f32(&dq).unwrap(), [0.0, 0.0], "{mask:?}");
        assert_eq!(Reference::to_host_f32(&dk).unwrap(), [0.0, 0.0], "{mask:?}");
        assert_eq!(Reference::to_host_f32(&dv).unwrap(), [0.75, 1.5], "{mask:?}");
    }
}

#[test]
fn sdpa_backward_returns_gradients_shaped_and_typed_like_q_k_v() {
    let q = T::zeros(&[1, 4, 3, 2], DType::BF16).unwrap();
    let kv = T::zeros(&[1, 2, 5, 2], DType::BF16).unwrap();
    let [dq, dk, dv] = sdpa_backward_composed::<Reference>(
        q.inner(),
        kv.inner(),
        kv.inner(),
        q.inner(),
        q.inner(),
        1.0,
        AttnMask::Causal,
    )
    .unwrap();
    for (t, like) in [(&dq, &q), (&dk, &kv), (&dv, &kv)] {
        assert_eq!((Reference::shape(t), Reference::dtype(t)), (like.shape(), DType::BF16));
    }
}

#[test]
fn sdpa_backward_rejects_inconsistent_operands_with_a_shape_error() {
    let z = |shape: &[usize]| T::zeros(shape, DType::F32).unwrap();
    let cases = [
        ("q not rank 4", z(&[4, 3, 2]), z(&[1, 2, 3, 2]), z(&[1, 2, 3, 2]), z(&[4, 3, 2]), AttnMask::None),
        (
            "causal with fewer keys than queries",
            z(&[1, 2, 3, 2]),
            z(&[1, 2, 2, 2]),
            z(&[1, 2, 2, 2]),
            z(&[1, 2, 3, 2]),
            AttnMask::Causal,
        ),
        (
            "cotangent shape differs from q",
            z(&[1, 2, 3, 2]),
            z(&[1, 2, 3, 2]),
            z(&[1, 2, 3, 2]),
            z(&[1, 2, 3, 1]),
            AttnMask::None,
        ),
        (
            "kv heads do not divide q heads",
            z(&[1, 3, 3, 2]),
            z(&[1, 2, 3, 2]),
            z(&[1, 2, 3, 2]),
            z(&[1, 3, 3, 2]),
            AttnMask::None,
        ),
        ("batch differs", z(&[2, 2, 3, 2]), z(&[1, 2, 3, 2]), z(&[1, 2, 3, 2]), z(&[2, 2, 3, 2]), AttnMask::None),
    ];
    for (why, q, kv, v, og, mask) in cases {
        let r =
            sdpa_backward_composed::<Reference>(q.inner(), kv.inner(), v.inner(), og.inner(), og.inner(), 1.0, mask);
        assert!(matches!(r, Err(Error::Shape(_))), "{why}");
    }
}

#[test]
fn attn_mask_allows_follows_the_mask_kind() {
    let grid = |m: AttnMask<'_>, l: usize, s: usize| {
        (0..l).map(|i| (0..s).map(|j| m.allows(l, s, i, j) as u8).collect::<Vec<_>>()).collect::<Vec<_>>()
    };
    assert_eq!(grid(AttnMask::None, 2, 3), [[1, 1, 1], [1, 1, 1]]);
    assert_eq!(grid(AttnMask::Causal, 2, 4), [[1, 1, 1, 0], [1, 1, 1, 1]]);
    assert_eq!(grid(AttnMask::Causal, 3, 3), [[1, 0, 0], [1, 1, 0], [1, 1, 1]]);
    assert_eq!(grid(AttnMask::Segments(&[0, 2, 3]), 3, 3), [[1, 1, 0], [1, 1, 0], [0, 0, 1]]);
}

#[test]
fn attn_mask_additive_is_zero_where_allowed_and_negative_infinity_elsewhere() {
    let ninf = f32::NEG_INFINITY;
    assert_eq!(AttnMask::None.additive(1, 2).unwrap(), [0.0, 0.0]);
    assert_eq!(AttnMask::Causal.additive(2, 3).unwrap(), [0.0, 0.0, ninf, 0.0, 0.0, 0.0]);
    assert_eq!(AttnMask::Segments(&[0, 1, 2]).additive(2, 2).unwrap(), [0.0, ninf, ninf, 0.0]);
    assert_eq!(AttnMask::Causal.additive(0, 0).unwrap(), Vec::<f32>::new());
}

#[test]
fn attn_mask_additive_rejects_uncovered_shapes_with_a_shape_error() {
    for (why, mask, l, s) in [
        ("segments with L != S", AttnMask::Segments(&[0, 2]), 2, 3),
        ("segments not starting at 0", AttnMask::Segments(&[1, 2]), 2, 2),
        ("segments not ending at L", AttnMask::Segments(&[0, 1]), 2, 2),
        ("causal with S < L", AttnMask::Causal, 3, 2),
    ] {
        assert!(matches!(mask.additive(l, s), Err(Error::Shape(_))), "{why}");
    }
}
