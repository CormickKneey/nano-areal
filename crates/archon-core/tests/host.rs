use archon_core::host::{f64_to_raw, raw_to_f32, raw_to_i64};
use archon_core::shape::{axis, broadcast_shapes, numel, strides};
use archon_core::{DType, Error, HostData, HostTensor, ensure};
use half::{bf16, f16};

const ALL: [DType; 8] =
    [DType::Bool, DType::U8, DType::U32, DType::I32, DType::I64, DType::F16, DType::BF16, DType::F32];

#[test]
fn dtype_sizes_and_float_classes() {
    let sizes = [1, 1, 4, 4, 8, 2, 2, 4];
    let floats = [false, false, false, false, false, true, true, true];
    for ((d, size), float) in ALL.into_iter().zip(sizes).zip(floats) {
        assert_eq!((d.size(), d.is_float()), (size, float), "{d}");
    }
}

#[test]
fn dtype_names_round_trip_through_display_and_safetensors_tags() {
    let names = ["bool", "u8", "u32", "i32", "i64", "f16", "bf16", "f32"];
    let tags = ["BOOL", "U8", "U32", "I32", "I64", "F16", "BF16", "F32"];
    for ((d, name), tag) in ALL.into_iter().zip(names).zip(tags) {
        assert_eq!((d.as_str(), d.to_string()), (name, name.to_string()));
        assert_eq!(DType::from_safetensors(tag).unwrap(), d);
    }
    for tag in ["F64", "I8", "f32", ""] {
        assert!(matches!(DType::from_safetensors(tag), Err(Error::DType(_))), "{tag}");
    }
}

#[test]
fn dtype_parse_accepts_short_and_long_names_case_insensitively() {
    for (text, d) in [
        ("f32", DType::F32),
        ("Float32", DType::F32),
        ("BF16", DType::BF16),
        ("bfloat16", DType::BF16),
        ("f16", DType::F16),
        ("FLOAT16", DType::F16),
        ("i32", DType::I32),
        ("int32", DType::I32),
        ("u32", DType::U32),
        ("uint32", DType::U32),
    ] {
        assert_eq!(text.parse::<DType>().unwrap(), d, "{text}");
    }
    for text in ["bool", "u8", "i64", "f64", ""] {
        assert!(matches!(text.parse::<DType>(), Err(Error::DType(_))), "{text}");
    }
}

#[test]
fn dtype_serde_uses_the_variant_names() {
    assert_eq!(serde_json::to_string(&DType::BF16).unwrap(), "\"BF16\"");
    assert_eq!(serde_json::from_str::<DType>("\"I64\"").unwrap(), DType::I64);
}

#[test]
fn host_data_reports_dtype_and_element_count() {
    let bytes = [0u8; 6];
    let cases = [
        (HostData::F32(&[1.0, 2.0]), DType::F32, 2),
        (HostData::I32(&[]), DType::I32, 0),
        (HostData::U32(&[7]), DType::U32, 1),
        (HostData::Raw { dtype: DType::BF16, bytes: &bytes }, DType::BF16, 3),
        (HostData::Raw { dtype: DType::I64, bytes: &[] }, DType::I64, 0),
    ];
    for (data, dtype, len) in cases {
        assert_eq!((data.dtype(), data.len(), data.is_empty()), (dtype, len, len == 0), "{data:?}");
    }
}

#[test]
fn host_data_converts_every_dtype_to_f32() {
    let half_bytes: Vec<u8> = [1.5f32, -2.0].iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
    let bf_bytes: Vec<u8> = [0.25f32, 3.0].iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
    let i64_bytes: Vec<u8> = [-3i64, 1 << 40].iter().flat_map(|v| v.to_le_bytes()).collect();
    let cases: [(HostData, Vec<f32>); 9] = [
        (HostData::F32(&[1.5, -0.0]), vec![1.5, -0.0]),
        (HostData::I32(&[-2, 7]), vec![-2.0, 7.0]),
        (HostData::U32(&[u32::MAX]), vec![u32::MAX as f32]),
        (HostData::Raw { dtype: DType::F16, bytes: &half_bytes }, vec![1.5, -2.0]),
        (HostData::Raw { dtype: DType::BF16, bytes: &bf_bytes }, vec![0.25, 3.0]),
        (HostData::Raw { dtype: DType::I64, bytes: &i64_bytes }, vec![-3.0, (1u64 << 40) as f32]),
        (HostData::Raw { dtype: DType::U8, bytes: &[0, 255] }, vec![0.0, 255.0]),
        (HostData::Raw { dtype: DType::Bool, bytes: &[1, 0] }, vec![1.0, 0.0]),
        (HostData::Raw { dtype: DType::F32, bytes: &[] }, vec![]),
    ];
    for (data, want) in cases {
        assert_eq!(data.to_f32().unwrap(), want, "{data:?}");
    }
    let odd = HostData::Raw { dtype: DType::F32, bytes: &[0; 6] };
    assert!(matches!(odd.to_f32(), Err(Error::DType(_))));
}

#[test]
fn raw_to_f32_requires_whole_elements() {
    assert_eq!(raw_to_f32(DType::I32, &(-5i32).to_le_bytes()).unwrap(), [-5.0]);
    assert_eq!(raw_to_f32(DType::U32, &7u32.to_le_bytes()).unwrap(), [7.0]);
    for (dtype, n) in [(DType::F32, 3), (DType::BF16, 1), (DType::I64, 4)] {
        assert!(matches!(raw_to_f32(dtype, &vec![0; n]), Err(Error::DType(_))), "{dtype} {n}");
    }
}

#[test]
fn f64_to_raw_rounds_once_into_float_dtypes_only() {
    let v = [1.0 + 1.0 / 512.0, -0.1, 65520.0];
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let bytes = f64_to_raw(dtype, &v).unwrap();
        assert_eq!(bytes.len(), v.len() * dtype.size());
        let back = raw_to_f32(dtype, &bytes).unwrap();
        let want: Vec<f32> = match dtype {
            DType::F32 => v.iter().map(|&x| x as f32).collect(),
            DType::F16 => v.iter().map(|&x| f16::from_f64(x).to_f32()).collect(),
            _ => v.iter().map(|&x| bf16::from_f64(x).to_f32()).collect(),
        };
        assert_eq!(back, want, "{dtype}");
    }
    assert_eq!(raw_to_f32(DType::BF16, &f64_to_raw(DType::BF16, &v[..1]).unwrap()).unwrap(), [1.0]);
    assert_eq!(f64_to_raw(DType::F32, &[]).unwrap(), Vec::<u8>::new());
    for dtype in [DType::Bool, DType::U8, DType::U32, DType::I32, DType::I64] {
        assert!(matches!(f64_to_raw(dtype, &v), Err(Error::DType(_))), "{dtype}");
    }
}

#[test]
fn raw_to_i64_reads_integer_dtypes_only() {
    let i32s: Vec<u8> = [-1i32, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
    let u32s: Vec<u8> = [u32::MAX, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let i64s: Vec<u8> = [i64::MIN, 5].iter().flat_map(|v| v.to_le_bytes()).collect();
    let cases: [(DType, &[u8], Vec<i64>); 5] = [
        (DType::I32, &i32s, vec![-1, 9]),
        (DType::U32, &u32s, vec![u32::MAX as i64, 0]),
        (DType::I64, &i64s, vec![i64::MIN, 5]),
        (DType::U8, &[200, 1], vec![200, 1]),
        (DType::Bool, &[], vec![]),
    ];
    for (dtype, bytes, want) in cases {
        assert_eq!(raw_to_i64(dtype, bytes).unwrap(), want, "{dtype}");
    }
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        assert!(matches!(raw_to_i64(dtype, &[0; 4]), Err(Error::DType(_))), "{dtype}");
    }
}

#[test]
fn host_tensor_requires_one_value_per_element() {
    let t = HostTensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!((t.shape, t.data), (vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]));
    assert_eq!(HostTensor::new(vec![], vec![5.0]).unwrap().data, [5.0]);
    assert_eq!(HostTensor::new(vec![0, 7], vec![]).unwrap().shape, [0, 7]);
    assert!(matches!(HostTensor::new(vec![3], vec![1.0]), Err(Error::Shape(_))));
    assert!(matches!(HostTensor::new(vec![], vec![]), Err(Error::Shape(_))));
}

#[test]
fn numel_and_strides_describe_a_row_major_layout() {
    for (shape, n, s) in [
        (&[][..], 1, vec![]),
        (&[5][..], 5, vec![1]),
        (&[2, 3, 4][..], 24, vec![12, 4, 1]),
        (&[3, 0, 2][..], 0, vec![0, 2, 1]),
    ] {
        assert_eq!((numel(shape), strides(shape)), (n, s), "{shape:?}");
    }
}

#[test]
fn broadcast_shapes_aligns_trailing_dims_and_stretches_ones() {
    for (a, b, want) in [
        (&[][..], &[][..], vec![]),
        (&[3][..], &[][..], vec![3]),
        (&[2, 1, 4][..], &[3, 1][..], vec![2, 3, 4]),
        (&[1][..], &[0][..], vec![0]),
        (&[5, 1][..], &[1, 6][..], vec![5, 6]),
    ] {
        assert_eq!(broadcast_shapes(a, b).unwrap(), want, "{a:?} {b:?}");
        assert_eq!(broadcast_shapes(b, a).unwrap(), want, "{b:?} {a:?}");
    }
    for (a, b) in [(&[2][..], &[3][..]), (&[2, 3][..], &[4, 3][..]), (&[0][..], &[2][..])] {
        assert!(matches!(broadcast_shapes(a, b), Err(Error::Shape(_))), "{a:?} {b:?}");
    }
}

#[test]
fn axis_resolves_negative_indices_within_the_rank() {
    for (rank, ax, want) in [(3, 0, 0), (3, 2, 2), (3, -1, 2), (3, -3, 0), (1, -1, 0)] {
        assert_eq!(axis(rank, ax).unwrap(), want, "{rank} {ax}");
    }
    for (rank, ax) in [(3, 3), (3, -4), (0, 0), (0, -1)] {
        assert!(matches!(axis(rank, ax), Err(Error::Shape(_))), "{rank} {ax}");
    }
}

#[test]
fn errors_display_with_their_category_prefix() {
    let io = std::io::Error::new(std::io::ErrorKind::NotFound, "gone");
    let json = serde_json::from_str::<u8>("x").unwrap_err();
    let json_text = json.to_string();
    for (e, text) in [
        (Error::shape("a"), "shape: a".to_string()),
        (Error::DType("b".into()), "dtype: b".to_string()),
        (Error::Backend { backend: "cpu", msg: "c".into() }, "cpu backend: c".to_string()),
        (Error::weights("d"), "weights: d".to_string()),
        (Error::config("e"), "config: e".to_string()),
        (Error::unsupported("f"), "unsupported: f".to_string()),
        (Error::invalid("g"), "invalid input: g".to_string()),
        (Error::capacity("h"), "out of capacity: h".to_string()),
        (Error::from(io), "gone".to_string()),
        (Error::from(json), json_text),
    ] {
        assert_eq!(e.to_string(), text);
    }
}

#[test]
fn ensure_returns_the_named_error_when_the_condition_fails() {
    fn check(n: usize) -> archon_core::Result<usize> {
        ensure!(n < 3, Invalid, "n = {n}");
        ensure!(n != 1, Shape, "one");
        Ok(n)
    }
    assert_eq!(check(0).unwrap(), 0);
    assert!(matches!(check(1), Err(Error::Shape(m)) if m == "one"));
    assert!(matches!(check(5), Err(Error::Invalid(m)) if m == "n = 5"));
}
