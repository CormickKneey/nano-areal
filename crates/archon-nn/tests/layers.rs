use archon_core::{Adapter, DType, Error, HostData, MemoryWeights, PrefixNaming, QuantSpec, Tensor, UnaryOp};
use archon_nn::{Activation, Embedding, FusedLinear, LayerNorm, Linear, LinearWeight, RmsNorm, Weights, rope_tables};
use archon_reference::Reference;

type T = Tensor<Reference>;

const ROWS: usize = 6;
const COLS: usize = 64;
const GROUP: usize = 32;

fn checkpoint() -> MemoryWeights {
    let groups = COLS / GROUP;
    let code = |r: usize, c: usize| ((r * 7 + c * 3) % 16) as u32;
    let scale = |r: usize, g: usize| 0.01 * (1 + (r + g) % 5) as f32;
    let bias = |r: usize, g: usize| -0.05 * (g + 1) as f32 + 0.01 * r as f32;
    let mut words = vec![0u32; ROWS * COLS / 8];
    let mut dense = vec![0f32; ROWS * COLS];
    for r in 0..ROWS {
        for c in 0..COLS {
            words[r * COLS / 8 + c / 8] |= code(r, c) << (4 * (c % 8));
            dense[r * COLS + c] = scale(r, c / GROUP) * code(r, c) as f32 + bias(r, c / GROUP);
        }
    }
    let per_group = |f: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
        (0..ROWS * groups).map(|i| f(i / groups, i % groups)).collect()
    };
    let mut src = MemoryWeights::new();
    src.insert("stored.q.weight", HostData::U32(&words), &[ROWS, COLS / 8]).unwrap();
    src.insert("stored.q.scales", HostData::F32(&per_group(&scale)), &[ROWS, groups]).unwrap();
    src.insert("stored.q.biases", HostData::F32(&per_group(&bias)), &[ROWS, groups]).unwrap();
    src.insert("canon.d.weight", HostData::F32(&dense), &[ROWS, COLS]).unwrap();
    let bias: Vec<f32> = (0..ROWS).map(|r| r as f32 - 2.5).collect();
    src.insert("stored.q.bias", HostData::F32(&bias), &[ROWS]).unwrap();
    src.insert("canon.d.bias", HostData::F32(&bias), &[ROWS]).unwrap();
    src
}

fn input(rows: usize, cols: usize) -> T {
    let x: Vec<f32> = (0..rows * cols).map(|i| ((i * 37 % 23) as f32 - 11.0) / 7.0).collect();
    T::from_f32(&x, &[rows, cols]).unwrap()
}

fn t(values: &[f32], shape: &[usize]) -> T {
    T::from_f32(values, shape).unwrap()
}

fn assert_close(got: &T, want: &T) {
    assert_eq!(got.shape(), want.shape());
    let (g, w) = (got.to_vec_f32().unwrap(), want.to_vec_f32().unwrap());
    let err = g.iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(err < 1e-5, "max |err| {err}");
}

fn host(x: &T) -> Vec<f32> {
    x.to_vec_f32().unwrap()
}

#[test]
fn quantized_layers_match_dequantized_dense_through_a_dialect() {
    let src = checkpoint();
    let naming = PrefixNaming::new().rename("canon.q.", "stored.q.");
    let vb = Weights::<Reference>::new(&src, DType::F32).with_naming(&naming).pp("canon");
    for bias in [false, true] {
        let q = Linear::load(&vb.pp("q"), COLS, ROWS, bias).unwrap();
        let d = Linear::load(&vb.pp("d"), COLS, ROWS, bias).unwrap();
        assert!(q.weight().is_quantized() && !d.weight().is_quantized());
        assert_eq!((q.in_dim(), q.out_dim(), d.in_dim(), d.out_dim()), (COLS, ROWS, COLS, ROWS));
        let x = input(3, COLS);
        assert_close(&q.forward(&x).unwrap(), &d.forward(&x).unwrap());
    }
    let (eq, ed) =
        (Embedding::load(&vb.pp("q"), ROWS, COLS).unwrap(), Embedding::load(&vb.pp("d"), ROWS, COLS).unwrap());
    assert!(eq.table().is_quantized() && !ed.table().is_quantized());
    assert_eq!((eq.table().rows(), ed.table().rows()), (ROWS, ROWS));
    assert_close(&eq.forward(&[0, 5, 2, 2]).unwrap(), &ed.forward(&[0, 5, 2, 2]).unwrap());
    let x = input(3, COLS);
    assert_close(&eq.as_linear().forward(&x).unwrap(), &ed.as_linear().forward(&x).unwrap());
    let LinearWeight::Quantized(m) = eq.table() else { unreachable!() };
    assert_eq!((m.spec(), m.rows()), (QuantSpec::affine(4, GROUP).unwrap(), ROWS));
    let LinearWeight::Dense(table) = ed.table() else { unreachable!() };
    assert_close(&m.dequantize().unwrap(), table);
}

#[test]
fn quantized_weight_without_biases_is_unsupported() {
    let mut src = checkpoint();
    let words = vec![0u32; ROWS * COLS / 8];
    src.insert("canon.s.weight", HostData::U32(&words), &[ROWS, COLS / 8]).unwrap();
    src.insert("canon.s.scales", HostData::F32(&[1.0; ROWS * 2]), &[ROWS, 2]).unwrap();
    let vb = Weights::<Reference>::new(&src, DType::F32);
    let err = Linear::load(&vb.pp("canon.s"), COLS, ROWS, false).unwrap_err();
    assert!(matches!(&err, Error::Unsupported(m) if m.contains("without biases")), "{err}");
}

#[test]
fn malformed_quantized_weights_are_weights_errors() {
    let words = [0u32; ROWS * COLS / 8];
    let mut src = MemoryWeights::new();
    let groups = [1.0f32; ROWS * 3];
    let put = |src: &mut MemoryWeights, name: &str, ws: &[usize], ss: &[usize], bs: &[usize]| {
        let n = |s: &[usize]| s.iter().product::<usize>();
        src.insert(format!("{name}.weight"), HostData::U32(&words[..n(ws)]), ws).unwrap();
        src.insert(format!("{name}.scales"), HostData::F32(&groups[..n(ss)]), ss).unwrap();
        src.insert(format!("{name}.biases"), HostData::F32(&groups[..n(bs)]), bs).unwrap();
    };
    put(&mut src, "rows", &[ROWS - 1, COLS / 8], &[ROWS - 1, 2], &[ROWS - 1, 2]);
    put(&mut src, "rank", &[ROWS * COLS / 8], &[ROWS, 2], &[ROWS, 2]);
    put(&mut src, "cols", &[ROWS, COLS / 8], &[ROWS, 3], &[ROWS, 3]);
    put(&mut src, "biases", &[ROWS, COLS / 8], &[ROWS, 2], &[ROWS, 1]);
    let vb = Weights::<Reference>::new(&src, DType::F32);
    for name in ["rows", "rank", "cols", "biases"] {
        let r = Linear::load(&vb.pp(name), COLS, ROWS, false);
        assert!(matches!(r, Err(Error::Weights(_))), "{name}: {r:?}");
    }
}

#[test]
fn dense_layers_require_their_declared_shapes() {
    let mut src = checkpoint();
    src.insert("nobias.weight", HostData::F32(&[0.0; 6]), &[2, 3]).unwrap();
    src.insert("badbias.weight", HostData::F32(&[0.0; 6]), &[2, 3]).unwrap();
    src.insert("badbias.bias", HostData::F32(&[0.0; 3]), &[3]).unwrap();
    src.insert("ln.weight", HostData::F32(&[1.0; 4]), &[4]).unwrap();
    let vb = Weights::<Reference>::new(&src, DType::F32);
    let d = vb.pp("canon.d");
    let cases = [
        ("transposed weight", Linear::load(&d, ROWS, COLS, false).err()),
        ("missing weight", Linear::load(&vb.pp("nothing"), COLS, ROWS, false).err()),
        ("missing bias", Linear::load(&vb.pp("nobias"), 3, 2, true).err()),
        ("bias shape", Linear::load(&vb.pp("badbias"), 3, 2, true).err()),
        ("embedding vocab", Embedding::load(&d, ROWS + 1, COLS).err()),
        ("rms norm rank", RmsNorm::load(&d, ROWS, 1e-6).err()),
        ("layer norm bias", LayerNorm::load(&vb.pp("ln"), 4, 1e-6).err()),
    ];
    for (why, err) in cases {
        assert!(matches!(err, Some(Error::Weights(_))), "{why}: {err:?}");
    }
    assert!(Linear::load(&vb.pp("nobias"), 3, 2, false).is_ok());
}

#[test]
fn linear_forward_is_x_times_w_transposed_plus_bias() {
    let w = t(&[1., 0., 0., 0., 1., 1.], &[2, 3]);
    let x = t(&[0., 1., 2., 3., 4., 5.], &[2, 3]);
    let with_bias = Linear::new(w.clone(), Some(t(&[10., 20.], &[2])));
    assert_eq!(host(&with_bias.forward(&x).unwrap()), [10., 23., 13., 29.]);
    let plain = Linear::new(w, None);
    assert_eq!((plain.in_dim(), plain.out_dim()), (3, 2));
    assert_eq!(host(&plain.forward(&x).unwrap()), [0., 3., 3., 9.]);
    assert!(matches!(plain.forward(&t(&[1., 2.], &[1, 2])), Err(Error::Shape(_))));
}

struct Shift {
    sites: Vec<Option<f32>>,
}

impl Adapter<Reference> for Shift {
    fn num_sites(&self) -> usize {
        self.sites.len()
    }
    fn delta(&self, site: usize, x: &T) -> archon_core::Result<Option<T>> {
        let Some(v) = self.sites[site] else { return Ok(None) };
        let rows = x.shape()[0];
        Ok(Some(T::full(&[rows, 2], v as f64, DType::F32)?))
    }
}

#[test]
fn adapter_deltas_are_added_at_their_site() {
    let lin = Linear::new(t(&[1., 0., 0., 1.], &[2, 2]), None);
    let x = t(&[1., 2.], &[1, 2]);
    let shift = Shift { sites: vec![None, Some(0.5), Some(-1.0)] };
    let a: &dyn Adapter<Reference> = &shift;
    assert_eq!(host(&lin.forward_with(&x, None, 1).unwrap()), [1., 2.]);
    assert_eq!(host(&lin.forward_with(&x, Some(a), 0).unwrap()), [1., 2.]);
    assert_eq!(host(&lin.forward_with(&x, Some(a), 1).unwrap()), [1.5, 2.5]);
    let fused = FusedLinear::new(vec![lin.clone(), lin]).unwrap();
    let ys = fused.forward_with(&x, Some(a), 1).unwrap();
    assert_eq!(ys.iter().map(host).collect::<Vec<_>>(), [[1.5, 2.5], [0., 1.]]);
    let plain = fused.forward_with(&x, None, 1).unwrap();
    assert_eq!(plain.iter().map(host).collect::<Vec<_>>(), [[1., 2.], [1., 2.]]);
}

#[test]
fn fused_linear_matches_its_parts_whether_stacked_or_not() {
    let src = checkpoint();
    let naming = PrefixNaming::new().rename("canon.q.", "stored.q.");
    let vb = Weights::<Reference>::new(&src, DType::F32).with_naming(&naming).pp("canon");
    let q = |bias| Linear::load(&vb.pp("q"), COLS, ROWS, bias).unwrap();
    let d = |bias| Linear::load(&vb.pp("d"), COLS, ROWS, bias).unwrap();
    let small = Linear::new(input(2, COLS), Some(t(&[1., -1.], &[2])));
    let groups: [(&str, Vec<Linear<Reference>>); 6] = [
        ("dense", vec![d(false), d(false)]),
        ("dense with bias", vec![d(true), small.clone()]),
        ("quantized", vec![q(true), q(true), q(true)]),
        ("mixed bias", vec![d(true), d(false)]),
        ("mixed quantization", vec![q(false), d(false)]),
        ("single", vec![small]),
    ];
    let x = input(3, COLS);
    for (why, parts) in groups {
        let want: Vec<Vec<f32>> = parts.iter().map(|p| host(&p.forward(&x).unwrap())).collect();
        let sizes: Vec<usize> = parts.iter().map(Linear::out_dim).collect();
        let fused = FusedLinear::new(parts).unwrap();
        assert_eq!(fused.sizes(), sizes, "{why}");
        let got: Vec<Vec<f32>> = fused.forward(&x).unwrap().iter().map(host).collect();
        assert_eq!(got, want, "{why}");
    }
    let empty = FusedLinear::<Reference>::new(vec![]).unwrap();
    assert!(empty.sizes().is_empty() && empty.forward(&x).unwrap().is_empty());
}

fn norms_source() -> MemoryWeights {
    let mut src = MemoryWeights::new();
    src.insert("norm.weight", HostData::F32(&[1.0, 2.0, -0.5, 0.0]), &[4]).unwrap();
    src.insert("norm.bias", HostData::F32(&[0.5, 0.0, 1.0, -1.0]), &[4]).unwrap();
    src
}

#[test]
fn rms_norm_layer_forwards_to_the_fused_backend_ops() {
    let src = norms_source();
    let vb = Weights::<Reference>::new(&src, DType::F32);
    let norm = RmsNorm::load(&vb.pp("norm"), 4, 0.0).unwrap();
    let x = t(&[2., 2., 2., 2., 3., 4., 0., 0.], &[2, 4]);
    assert_eq!(host(&norm.forward(&x).unwrap()), [1., 2., -0.5, 0., 1.2, 3.2, 0., 0.]);
    let r = t(&[1., 1., 1., 1., 0., 0., 0., 0.], &[2, 4]);
    let (sum, normed) = norm.forward_add(&t(&[1., 1., 1., 1., 3., 4., 0., 0.], &[2, 4]), &r).unwrap();
    assert_eq!((host(&sum), host(&normed)), (host(&x), host(&norm.forward(&x).unwrap())));
    let (cos, sin) =
        rope_tables::<Reference>(&[0.0, std::f32::consts::FRAC_PI_2, 0.25, -1.0], 2, 2, DType::F32).unwrap();
    let roped = norm.forward_rope(&x, &cos, &sin).unwrap();
    assert_eq!(host(&roped), host(&norm.forward(&x).unwrap().rope(&cos, &sin).unwrap()));
}

#[test]
fn layer_norm_layer_applies_weight_and_bias() {
    let src = norms_source();
    let vb = Weights::<Reference>::new(&src, DType::F32);
    let norm = LayerNorm::load(&vb.pp("norm"), 4, 0.0).unwrap();
    let x = t(&[0., 0., 4., 4.], &[1, 4]);
    assert_eq!(host(&norm.forward(&x).unwrap()), [-0.5, -2.0, 0.5, -1.0]);
}

#[test]
fn embedding_gathers_rows_and_rejects_unknown_ids() {
    let mut src = MemoryWeights::new();
    src.insert("embed.weight", HostData::F32(&[0., 1., 2., 3., 4., 5.]), &[3, 2]).unwrap();
    let vb = Weights::<Reference>::new(&src, DType::F32);
    let e = Embedding::load(&vb.pp("embed"), 3, 2).unwrap();
    let rows = e.forward(&[2, 0, 2]).unwrap();
    assert_eq!((rows.shape(), host(&rows)), (vec![3, 2], vec![4., 5., 0., 1., 4., 5.]));
    assert_eq!(e.forward(&[]).unwrap().shape(), [0, 2]);
    assert!(e.forward(&[3]).is_err());
    assert_eq!(host(&e.as_linear().forward(&t(&[1., 1.], &[1, 2])).unwrap()), [1., 5., 9.]);
}

#[test]
fn activations_parse_hugging_face_names() {
    for (name, act, op) in [
        ("silu", Activation::Silu, UnaryOp::Silu),
        ("swish", Activation::Silu, UnaryOp::Silu),
        ("gelu_pytorch_tanh", Activation::GeluTanh, UnaryOp::GeluTanh),
        ("gelu_new", Activation::GeluTanh, UnaryOp::GeluTanh),
        ("gelu_fast", Activation::GeluTanh, UnaryOp::GeluTanh),
        ("gelu", Activation::GeluErf, UnaryOp::GeluErf),
    ] {
        let a = Activation::from_hf(name).unwrap();
        assert_eq!((a, a.op()), (act, op), "{name}");
    }
    for name in ["relu", "GELU", "", "quick_gelu"] {
        assert!(matches!(Activation::from_hf(name), Err(Error::Config(_))), "{name}");
    }
}

#[test]
fn activations_apply_their_op_and_gate_the_up_projection() {
    let gate = t(&[-1.0, 0.0, 2.0], &[3]);
    let up = t(&[2.0, 3.0, 0.5], &[3]);
    for act in [Activation::Silu, Activation::GeluTanh, Activation::GeluErf] {
        let applied = act.apply(&gate).unwrap();
        assert_eq!(host(&applied), host(&gate.unary(act.op()).unwrap()), "{act:?}");
        assert_eq!(host(&act.glu(&gate, &up).unwrap()), host(&applied.mul(&up).unwrap()), "{act:?}");
    }
}

#[test]
fn rope_tables_repeat_each_rows_angles_across_both_halves() {
    let angles = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let (cos, sin) = rope_tables::<Reference>(&angles, 2, 3, DType::F32).unwrap();
    assert_eq!((cos.shape(), sin.shape()), (vec![2, 6], vec![2, 6]));
    let row = |f: fn(f32) -> f32, r: &[f32]| r.iter().chain(r).map(|&a| f(a)).collect::<Vec<_>>();
    let want_cos = [row(f32::cos, &angles[..3]), row(f32::cos, &angles[3..])].concat();
    let want_sin = [row(f32::sin, &angles[..3]), row(f32::sin, &angles[3..])].concat();
    assert_eq!((host(&cos), host(&sin)), (want_cos, want_sin));
    let (c16, _) = rope_tables::<Reference>(&angles, 2, 3, DType::BF16).unwrap();
    assert_eq!(c16.dtype(), DType::BF16);
    let (none, _) = rope_tables::<Reference>(&[], 0, 2, DType::F32).unwrap();
    assert_eq!(none.shape(), [0, 4]);
}

#[test]
fn rope_tables_reject_angle_counts_that_do_not_fill_the_table() {
    for (n, rows, half) in [(5, 2, 3), (7, 2, 3), (0, 0, 0), (2, 2, 0)] {
        let angles = vec![0.0; n];
        let r = rope_tables::<Reference>(&angles, rows, half, DType::F32);
        assert!(matches!(r, Err(Error::Shape(_))), "{n} {rows}x{half}");
    }
}
