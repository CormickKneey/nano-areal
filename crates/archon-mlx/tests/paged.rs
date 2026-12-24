use archon_core::attention::paged_attention_composed;
use archon_core::{Backend, DType, Error, HostData, PagedMeta, PagedSeq};
use archon_mlx::{Array, Mlx};

const FLOATS: [(DType, f32); 3] = [(DType::F32, 2e-5), (DType::BF16, 2e-2), (DType::F16, 4e-3)];

fn rand(shape: &[usize], dt: DType, seed: u32) -> Array {
    let n: usize = shape.iter().product();
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let v: Vec<f32> = (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect();
    Mlx::cast(&Mlx::from_host(HostData::F32(&v), shape).unwrap(), dt).unwrap()
}

fn host(a: &Array) -> Vec<f32> {
    Mlx::to_host_f32(a).unwrap()
}

fn max_abs_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
}

fn layout(lens: &[(usize, usize)], bs: usize, num_blocks: usize) -> Vec<PagedSeq> {
    let mut free: Vec<u32> = (0..num_blocks as u32).rev().collect();
    lens.iter()
        .map(|&(q_len, kv_len)| PagedSeq {
            q_len,
            kv_len,
            blocks: (0..kv_len.div_ceil(bs)).map(|_| free.pop().unwrap()).collect(),
        })
        .collect()
}

struct Step {
    meta: PagedMeta<Mlx>,
    q: Array,
    k_pool: Array,
    v_pool: Array,
    scale: f32,
}

impl Step {
    fn new(seqs: Vec<PagedSeq>, (hkv, rep, d, bs): (usize, usize, usize, usize), num_blocks: usize, dt: DType) -> Self {
        let meta = PagedMeta::<Mlx>::new(bs, num_blocks, seqs).unwrap();
        let q = rand(&[meta.rows(), hkv * rep, d], dt, 1);
        let (k_pool, v_pool) = (rand(&[meta.slots(), hkv, d], dt, 2), rand(&[meta.slots(), hkv, d], dt, 3));
        Self { meta, q, k_pool, v_pool, scale: (d as f32).powf(-0.5) }
    }

    fn kernel(&self) -> Array {
        Mlx::paged_attention(&self.q, &self.k_pool, &self.v_pool, &self.meta, self.scale).unwrap()
    }

    fn composed(&self) -> Array {
        paged_attention_composed::<Mlx>(&self.q, &self.k_pool, &self.v_pool, &self.meta, self.scale).unwrap()
    }
}

const COVERED: [(usize, usize, usize, usize); 4] = [(2, 1, 32, 16), (1, 4, 64, 5), (8, 4, 128, 16), (2, 8, 128, 16)];
const DECODE_STEP: [(usize, usize); 5] = [(1, 1), (1, 300), (3, 47), (8, 8), (2, 333)];

#[test]
fn decode_kernel_matches_the_gather_then_sdpa_composition_on_covered_layouts() {
    for (dt, tol) in FLOATS {
        for cfg in COVERED {
            let step = Step::new(layout(&DECODE_STEP, cfg.3, 160), cfg, 160, dt);
            let got = step.kernel();
            assert_eq!((got.shape(), got.dtype()), (step.q.shape(), dt));
            let err = max_abs_err(&host(&got), &host(&step.composed()));
            assert!(err <= tol, "{dt} {cfg:?}: max|err| {err:e}");
        }
    }
}

#[test]
fn prefill_sequences_between_decoded_ones_keep_their_rows_in_order() {
    let lens = [(1, 40), (12, 30), (2, 20), (9, 9), (1, 1)];
    for (dt, tol) in FLOATS {
        for cfg in [(2, 4, 64, 16), (1, 1, 32, 5)] {
            let step = Step::new(layout(&lens, cfg.3, 32), cfg, 32, dt);
            let err = max_abs_err(&host(&step.kernel()), &host(&step.composed()));
            assert!(err <= tol, "{dt} {cfg:?}: max|err| {err:e}");
        }
    }
}

#[test]
fn layouts_outside_the_kernel_are_the_composition() {
    let uncovered = [(1, 16, 64, 4), (1, 1, 48, 4), (1, 1, 16, 4), (1, 1, 288, 4), (1, 8, 256, 4)];
    for (dt, _) in FLOATS {
        for cfg in uncovered {
            let step = Step::new(layout(&[(1, 9), (3, 6)], cfg.3, 8), cfg, 8, dt);
            assert_eq!(host(&step.kernel()), host(&step.composed()), "{dt} {cfg:?}");
        }
    }
}

#[test]
fn every_sequence_decodes_alike_alone_and_in_any_batch() {
    let lens = [(1, 300), (3, 47), (12, 30), (8, 8), (2, 333)];
    for (dt, _) in FLOATS {
        for cfg in [(2, 4, 64, 16), (1, 8, 128, 5)] {
            let seqs = layout(&lens, cfg.3, 200);
            let batch = Step::new(seqs.clone(), cfg, 200, dt);
            let batched = batch.kernel();
            for (s, seq) in seqs.iter().enumerate() {
                let meta = PagedMeta::<Mlx>::new(cfg.3, 200, vec![seq.clone()]).unwrap();
                let (start, end) = (batch.meta.cu_q()[s], batch.meta.cu_q()[s + 1]);
                let q = Mlx::slice(&batch.q, 0, start, end).unwrap();
                let alone = Mlx::paged_attention(&q, &batch.k_pool, &batch.v_pool, &meta, batch.scale).unwrap();
                let rows = Mlx::slice(&batched, 0, start, end).unwrap();
                assert_eq!(host(&alone), host(&rows), "{dt} {cfg:?} seq {s}");
            }
            let reversed: Vec<PagedSeq> = seqs.iter().rev().cloned().collect();
            let meta = PagedMeta::<Mlx>::new(cfg.3, 200, reversed).unwrap();
            let parts: Vec<Array> = (0..seqs.len())
                .rev()
                .map(|s| Mlx::slice(&batch.q, 0, batch.meta.cu_q()[s], batch.meta.cu_q()[s + 1]).unwrap())
                .collect();
            let q = Mlx::concat(&parts.iter().collect::<Vec<_>>(), 0).unwrap();
            let out = Mlx::paged_attention(&q, &batch.k_pool, &batch.v_pool, &meta, batch.scale).unwrap();
            for (r, s) in (0..seqs.len()).rev().enumerate() {
                let (start, end) = (meta.cu_q()[r], meta.cu_q()[r + 1]);
                let want = Mlx::slice(&batched, 0, batch.meta.cu_q()[s], batch.meta.cu_q()[s + 1]).unwrap();
                assert_eq!(host(&Mlx::slice(&out, 0, start, end).unwrap()), host(&want), "{dt} {cfg:?} seq {s}");
            }
        }
    }
}

#[test]
fn paged_attention_rejects_operands_that_do_not_match_the_step() {
    let step = Step::new(layout(&[(2, 5), (1, 3)], 4, 4), (2, 2, 32, 4), 4, DType::F32);
    let call = |q: &Array, k: &Array, v: &Array| Mlx::paged_attention(q, k, v, &step.meta, step.scale);
    let short_q = Mlx::slice(&step.q, 0, 0, 2).unwrap();
    let short_pool = Mlx::slice(&step.k_pool, 0, 0, 8).unwrap();
    let three_q_heads = Mlx::slice(&step.q, 1, 0, 3).unwrap();
    let half = |t: &Array| Mlx::cast(t, DType::BF16).unwrap();
    let ints = |t: &Array| Mlx::cast(t, DType::I32).unwrap();
    let flat_q = Mlx::reshape(&step.q, &[3, 128]).unwrap();
    let cases: [(&str, Result<Array, Error>); 6] = [
        ("rows", call(&short_q, &step.k_pool, &step.v_pool)),
        ("slots", call(&step.q, &short_pool, &short_pool)),
        ("heads", call(&three_q_heads, &step.k_pool, &step.v_pool)),
        ("dtype", call(&step.q, &half(&step.k_pool), &half(&step.v_pool))),
        ("integers", call(&ints(&step.q), &ints(&step.k_pool), &ints(&step.v_pool))),
        ("rank", call(&flat_q, &step.k_pool, &step.v_pool)),
    ];
    for (what, r) in cases {
        assert!(matches!(r, Err(Error::Shape(_))), "{what}: {r:?}");
    }
}

#[test]
fn scatter_rows_overwrites_the_indexed_rows_and_keeps_the_rest() {
    for (dt, _) in FLOATS {
        let dst = rand(&[6, 2, 4], dt, 4);
        let src = rand(&[2, 2, 4], dt, 5);
        let idx = Mlx::from_host(HostData::I32(&[4, 0]), &[2]).unwrap();
        let out = Mlx::scatter_rows(&dst, &idx, &src).unwrap();
        assert_eq!((out.shape(), out.dtype()), (vec![6, 2, 4], dt));
        let (out, dst, src) = (host(&out), host(&dst), host(&src));
        let row = |v: &[f32], r: usize| v[r * 8..(r + 1) * 8].to_vec();
        for r in 0..6 {
            let want = match r {
                4 => row(&src, 0),
                0 => row(&src, 1),
                _ => row(&dst, r),
            };
            assert_eq!(row(&out, r), want, "{dt} row {r}");
        }
    }
}

#[test]
fn scatter_rows_with_no_indices_returns_the_destination() {
    let dst = rand(&[3, 4], DType::F32, 6);
    let idx = Mlx::from_host(HostData::I32(&[]), &[0]).unwrap();
    let src = Mlx::from_host(HostData::F32(&[]), &[0, 4]).unwrap();
    assert_eq!(host(&Mlx::scatter_rows(&dst, &idx, &src).unwrap()), host(&dst));
}

#[test]
fn scatter_rows_rejects_mismatched_operands() {
    let dst = rand(&[4, 3], DType::F32, 7);
    let src = rand(&[2, 3], DType::F32, 8);
    let idx = Mlx::from_host(HostData::I32(&[0, 1]), &[2]).unwrap();
    let float_idx = Mlx::cast(&idx, DType::F32).unwrap();
    let cases = [
        ("float indices", Mlx::scatter_rows(&dst, &float_idx, &src)),
        ("row width", Mlx::scatter_rows(&dst, &idx, &rand(&[2, 2], DType::F32, 9))),
        ("row count", Mlx::scatter_rows(&dst, &idx, &rand(&[3, 3], DType::F32, 10))),
        ("dtype", Mlx::scatter_rows(&dst, &idx, &Mlx::cast(&src, DType::BF16).unwrap())),
        (
            "integer pool",
            Mlx::scatter_rows(&Mlx::cast(&dst, DType::I32).unwrap(), &idx, &Mlx::cast(&src, DType::I32).unwrap()),
        ),
        ("rank 0 pool", Mlx::scatter_rows(&Mlx::full(&[], 0.0, DType::F32).unwrap(), &idx, &src)),
    ];
    for (what, r) in cases {
        assert!(matches!(r, Err(Error::Shape(_))), "{what}: {r:?}");
    }
}
