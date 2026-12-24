use archon_core::quant::dequantize_host;
use archon_core::{DType, Error, QuantMode, QuantSpec};

fn spec(bits: u32, group: usize) -> QuantSpec {
    QuantSpec::affine(bits, group).unwrap()
}

#[test]
fn affine_accepts_exactly_bits_2_4_8_and_groups_32_64_128() {
    for bits in 0..=9u32 {
        for group in [0usize, 1, 16, 32, 48, 64, 96, 128, 256] {
            let got = QuantSpec::affine(bits, group);
            if [2, 4, 8].contains(&bits) && [32, 64, 128].contains(&group) {
                assert_eq!(got.unwrap(), QuantSpec { bits, group_size: group, mode: QuantMode::Affine });
            } else {
                assert!(matches!(got, Err(Error::Unsupported(_))), "bits {bits} group {group}: {got:?}");
            }
        }
    }
}

#[test]
fn mode_parse_accepts_only_affine() {
    assert_eq!(QuantMode::parse("affine").unwrap(), QuantMode::Affine);
    for bad in ["", "Affine", "AFFINE", "mxfp4", "nf4", "affine "] {
        assert!(matches!(QuantMode::parse(bad), Err(Error::Unsupported(_))), "{bad:?}");
    }
}

#[test]
fn codes_tile_a_word_with_per_word_and_max_code() {
    for (bits, per_word, max_code) in [(2, 16, 3), (4, 8, 15), (8, 4, 255)] {
        let s = spec(bits, 64);
        assert_eq!((s.per_word(), s.max_code()), (per_word, max_code), "bits {bits}");
    }
}

#[test]
fn packed_cols_counts_words_for_whole_groups() {
    for (bits, group, cols, words) in
        [(4, 64, 2560, 320), (4, 64, 0, 0), (4, 64, 64, 8), (2, 32, 32, 2), (8, 128, 256, 64)]
    {
        assert_eq!(spec(bits, group).packed_cols(cols).unwrap(), words, "{bits}/{group} {cols}");
    }
}

#[test]
fn packed_cols_rejects_partial_groups_with_a_shape_error() {
    for (bits, group, cols) in [(4, 64, 96), (4, 64, 1), (8, 128, 64), (2, 32, 33)] {
        assert!(matches!(spec(bits, group).packed_cols(cols), Err(Error::Shape(_))), "{bits}/{group} {cols}");
    }
}

#[test]
fn infer_recovers_the_spec_from_stored_shapes() {
    for ((cols, packed, groups), (bits, group)) in [
        ((2560, 320, 40), (4, 64)),
        ((256, 64, 2), (8, 128)),
        ((2560, 320, 20), (4, 128)),
        ((2560, 640, 40), (8, 64)),
        ((64, 4, 2), (2, 32)),
    ] {
        assert_eq!(QuantSpec::infer(cols, packed, groups).unwrap(), spec(bits, group), "{cols} {packed} {groups}");
    }
}

#[test]
fn infer_rejects_shapes_no_affine_spec_stores_with_a_weights_error() {
    for (why, (cols, packed, groups)) in [
        ("3-bit packing is not word-aligned", (2560, 240, 40)),
        ("groups must divide the columns", (2560, 320, 30)),
        ("group size 16", (2560, 320, 160)),
        ("16-bit codes", (2560, 1280, 40)),
        ("1-bit codes", (2560, 80, 40)),
        ("zero columns", (0, 0, 0)),
        ("zero groups", (64, 8, 0)),
        ("words not a whole number of columns", (100, 7, 1)),
    ] {
        assert!(matches!(QuantSpec::infer(cols, packed, groups), Err(Error::Weights(_))), "{why}");
    }
}

#[test]
fn check_returns_the_logical_column_count() {
    let s = spec(4, 64);
    assert_eq!(s.check((&[6, 320], DType::U32), (&[6, 40], DType::BF16), (&[6, 40], DType::BF16)).unwrap(), 2560);
    assert_eq!(s.check((&[2, 3, 8], DType::U32), (&[2, 3, 1], DType::F32), (&[2, 3, 1], DType::F32)).unwrap(), 64);
    assert_eq!(s.check((&[8], DType::U32), (&[1], DType::F16), (&[1], DType::F16)).unwrap(), 64);
}

#[test]
fn check_rejects_malformed_operands_with_a_shape_error() {
    type Operand = (&'static [usize], DType);
    let cases: [(&str, Operand, Operand, Operand); 8] = [
        ("w must be u32", (&[6, 8], DType::I32), (&[6, 1], DType::F32), (&[6, 1], DType::F32)),
        (
            "scales and biases must share one float dtype",
            (&[6, 8], DType::U32),
            (&[6, 1], DType::I32),
            (&[6, 1], DType::I32),
        ),
        (
            "scales and biases must share one float dtype",
            (&[6, 8], DType::U32),
            (&[6, 1], DType::F32),
            (&[6, 1], DType::BF16),
        ),
        ("rank 0", (&[], DType::U32), (&[], DType::F32), (&[], DType::F32)),
        ("leading dims differ", (&[6, 8], DType::U32), (&[5, 1], DType::F32), (&[5, 1], DType::F32)),
        ("leading dims differ", (&[6, 8], DType::U32), (&[6, 1], DType::F32), (&[6, 2], DType::F32)),
        ("scale groups do not cover the columns", (&[6, 8], DType::U32), (&[6, 2], DType::F32), (&[6, 2], DType::F32)),
        ("scale groups do not cover the columns", (&[6, 16], DType::U32), (&[6, 1], DType::F32), (&[6, 1], DType::F32)),
    ];
    for (why, w, scales, biases) in cases {
        match spec(4, 64).check(w, scales, biases) {
            Err(Error::Shape(msg)) => assert!(msg.contains(why), "{why}: {msg}"),
            other => panic!("{why}: {other:?}"),
        }
    }
}

#[test]
fn dequantize_host_reads_codes_low_bits_first() {
    let words = [0x7654_3210u32, 0xFEDC_BA98, 0, 0];
    let v = dequantize_host(spec(4, 32), &words, &[1.0], &[0.5], 32).unwrap();
    let want: Vec<f64> = (0..16).map(|q| q as f64 + 0.5).chain(std::iter::repeat_n(0.5, 16)).collect();
    assert_eq!(v, want);
}

#[test]
fn dequantize_host_applies_each_groups_scale_and_bias_exactly() {
    let s = spec(8, 32);
    let mut words = vec![0u32; 2 * 16];
    words[0] = 0x0403_0201;
    words[8] = 0x0000_00FF;
    words[16] = 0x0000_0007;
    let (scales, biases) = ([0.1f32, -0.25, 3.0, 0.5], [1.0f32, 0.125, -2.0, 0.0]);
    let v = dequantize_host(s, &words, &scales, &biases, 64).unwrap();
    assert_eq!(v.len(), 128);
    let at = |g: usize, q: f64| f64::from(scales[g]) * q + f64::from(biases[g]);
    assert_eq!(&v[..5], &[at(0, 1.0), at(0, 2.0), at(0, 3.0), at(0, 4.0), at(0, 0.0)]);
    assert_eq!(v[32], at(1, 255.0));
    assert_eq!(v[33], at(1, 0.0));
    assert_eq!(v[64], at(2, 7.0));
    assert_eq!(v[127], at(3, 0.0));
}

#[test]
fn dequantize_host_of_no_rows_is_empty() {
    assert_eq!(dequantize_host(spec(4, 32), &[], &[], &[], 32).unwrap(), Vec::<f64>::new());
    assert_eq!(dequantize_host(spec(2, 64), &[], &[], &[], 0).unwrap(), Vec::<f64>::new());
}

type HostCase<'a> = (&'a str, &'a [u32], &'a [f32], &'a [f32], usize);

#[test]
fn dequantize_host_rejects_mismatched_operand_lengths_with_a_shape_error() {
    let s = spec(4, 32);
    let cases: [HostCase; 5] = [
        ("partial group", &[0; 4], &[1.0], &[0.0], 40),
        ("partial row of words", &[0; 5], &[1.0], &[0.0], 32),
        ("too few scales", &[0; 8], &[1.0], &[0.0], 32),
        ("too many scales", &[0; 4], &[1.0, 1.0], &[0.0, 0.0], 32),
        ("biases differ from scales", &[0; 4], &[1.0], &[0.0, 0.0], 32),
    ];
    for (why, words, scales, biases, k) in cases {
        assert!(matches!(dequantize_host(s, words, scales, biases, k), Err(Error::Shape(_))), "{why}");
    }
}
