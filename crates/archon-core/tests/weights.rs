use std::path::{Path, PathBuf};

use archon_core::{
    Canonical, DType, Error, HostData, MemoryWeights, PrefixNaming, SafetensorsStore, WeightNaming, WeightSource,
};

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-core-weights").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn safetensors_bytes(header: &str, data: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    bytes
}

fn write_f32(path: &Path, tensors: &[(&str, &[f32])], metadata: &str) {
    let mut entries = Vec::new();
    let mut data = Vec::new();
    for (name, values) in tensors {
        let start = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        entries.push(format!(
            r#""{name}":{{"dtype":"F32","shape":[{}],"data_offsets":[{start},{}]}}"#,
            values.len(),
            data.len()
        ));
    }
    if !metadata.is_empty() {
        entries.push(format!(r#""__metadata__":{metadata}"#));
    }
    std::fs::write(path, safetensors_bytes(&format!("{{{}}}", entries.join(",")), &data)).unwrap();
}

fn f32s(store: &impl WeightSource, name: &str) -> Vec<f32> {
    store.view(name).unwrap().host().to_f32().unwrap()
}

#[test]
fn prefix_naming_first_rule_wins_and_unmatched_pass_through() {
    let n = PrefixNaming::new()
        .rename("model.visual.", "vision_tower.")
        .rename("model.", "other.")
        .permuted("model.visual.patch.weight", &[0, 2, 1]);
    assert_eq!(n.stored("model.visual.blocks.0.weight"), "vision_tower.blocks.0.weight");
    assert_eq!(n.stored("model.norm.weight"), "other.norm.weight");
    assert_eq!(n.stored("lm_head.weight"), "lm_head.weight");
    assert_eq!(n.stored("model.visual."), "vision_tower.");
    assert_eq!(n.layout("model.visual.patch.weight"), Some(&[0, 2, 1][..]));
    assert_eq!(n.layout("vision_tower.patch.weight"), None);
    assert_eq!(n.layout("model.norm.weight"), None);
}

#[test]
fn canonical_naming_is_the_identity() {
    for name in ["model.norm.weight", "", "lm_head.scales"] {
        assert_eq!(Canonical.stored(name), name);
        assert_eq!(Canonical.layout(name), None);
    }
    assert_eq!(PrefixNaming::new().stored("model.norm.weight"), "model.norm.weight");
}

#[test]
fn memory_weights_store_views_by_name() {
    let mut w = MemoryWeights::new();
    w.insert("b", HostData::F32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), &[2, 3]).unwrap();
    w.insert("a", HostData::U32(&[7, 8]), &[2]).unwrap();
    w.insert("c", HostData::I32(&[-1]), &[]).unwrap();
    let bf16 = [0x80u8, 0x3F, 0x00, 0xC0];
    w.insert("d", HostData::Raw { dtype: DType::BF16, bytes: &bf16 }, &[2]).unwrap();
    assert_eq!(w.names(), ["a", "b", "c", "d"]);
    assert!(w.contains("a") && !w.contains("e"));
    let b = w.view("b").unwrap();
    assert_eq!((b.dtype, b.shape), (DType::F32, &[2, 3][..]));
    assert_eq!(f32s(&w, "b"), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(w.view("a").unwrap().data, [7, 0, 0, 0, 8, 0, 0, 0]);
    assert_eq!((w.view("c").unwrap().dtype, w.view("c").unwrap().shape), (DType::I32, &[][..]));
    assert_eq!(f32s(&w, "d"), [1.0, -2.0]);
    assert_eq!(w.view("d").unwrap().data, bf16);
}

#[test]
fn memory_weights_insert_replaces_an_existing_tensor() {
    let mut w = MemoryWeights::new();
    w.insert("x", HostData::F32(&[1.0]), &[1]).unwrap();
    w.insert("x", HostData::I32(&[2, 3]), &[1, 2]).unwrap();
    assert_eq!(w.names(), ["x"]);
    assert_eq!((w.view("x").unwrap().dtype, w.view("x").unwrap().shape), (DType::I32, &[1, 2][..]));
}

#[test]
fn memory_weights_insert_rejects_a_count_mismatch_as_invalid() {
    let mut w = MemoryWeights::new();
    assert!(matches!(w.insert("x", HostData::F32(&[1.0, 2.0]), &[3]), Err(Error::Invalid(_))));
    assert!(matches!(w.insert("x", HostData::F32(&[]), &[]), Err(Error::Invalid(_))));
    assert!(w.names().is_empty());
}

#[test]
fn missing_tensors_are_a_weights_error() {
    let w = MemoryWeights::new();
    assert!(matches!(w.view("nope"), Err(Error::Weights(m)) if m.contains("nope")));
    let dir = scratch("missing");
    write_f32(&dir.join("model.safetensors"), &[("w", &[1.0])], "");
    let s = SafetensorsStore::open(&dir).unwrap();
    assert!(matches!(s.view("nope"), Err(Error::Weights(m)) if m.contains("nope")));
    assert!(!s.contains("nope"));
}

#[test]
fn open_a_single_file_reads_tensors_and_string_metadata() {
    let dir = scratch("single");
    let path = dir.join("weights.safetensors");
    write_f32(&path, &[("b", &[1.5, -2.0]), ("a", &[3.0])], r#"{"format":"mlx","n":3}"#);
    let s = SafetensorsStore::open(&path).unwrap();
    assert_eq!(s.names(), ["a", "b"]);
    assert_eq!(f32s(&s, "b"), [1.5, -2.0]);
    assert_eq!(f32s(&s, "a"), [3.0]);
    assert_eq!((s.view("b").unwrap().dtype, s.view("b").unwrap().shape), (DType::F32, &[2][..]));
    assert_eq!(s.metadata().len(), 1);
    assert_eq!(s.metadata()["format"], "mlx");
}

#[test]
fn open_a_directory_prefers_the_complete_shard_index() {
    let dir = scratch("index");
    write_f32(&dir.join("model-00001-of-00002.safetensors"), &[("w", &[1.0])], r#"{"shard":"1"}"#);
    write_f32(&dir.join("model-00002-of-00002.safetensors"), &[("v", &[2.0, 3.0])], r#"{"total":"2"}"#);
    write_f32(&dir.join("model.safetensors"), &[("ignored", &[0.0])], "");
    let index = r#"{"weight_map":{"w":"model-00001-of-00002.safetensors","v":"model-00002-of-00002.safetensors"}}"#;
    std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    let s = SafetensorsStore::open(&dir).unwrap();
    assert_eq!(s.names(), ["v", "w"]);
    assert_eq!(f32s(&s, "v"), [2.0, 3.0]);
    assert_eq!(s.metadata().keys().collect::<Vec<_>>(), ["shard", "total"]);
}

#[test]
fn stale_shard_index_falls_back_to_consolidated_file() {
    let dir = scratch("stale-index");
    write_f32(&dir.join("model.safetensors"), &[("w", &[0.0, 0.0, 0.0])], "");
    let index = r#"{"weight_map":{"w":"model-00001-of-00002.safetensors","v":"model-00002-of-00002.safetensors"}}"#;
    std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    let s = SafetensorsStore::open(&dir).unwrap();
    assert_eq!(s.names(), ["w"]);
    assert_eq!(s.view("w").unwrap().shape, [3]);
}

#[test]
fn open_a_directory_without_index_or_model_file_merges_every_safetensors_file() {
    let dir = scratch("glob");
    write_f32(&dir.join("b.safetensors"), &[("y", &[2.0])], "");
    write_f32(&dir.join("a.safetensors"), &[("x", &[1.0])], "");
    std::fs::write(dir.join("notes.txt"), "not weights").unwrap();
    let s = SafetensorsStore::open(&dir).unwrap();
    assert_eq!(s.names(), ["x", "y"]);
    assert_eq!((f32s(&s, "x"), f32s(&s, "y")), (vec![1.0], vec![2.0]));
}

#[test]
fn open_a_directory_without_safetensors_is_a_weights_error() {
    let dir = scratch("empty");
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    assert!(matches!(SafetensorsStore::open(&dir), Err(Error::Weights(m)) if m.contains("no .safetensors")));
}

#[test]
fn open_a_missing_path_is_an_io_error() {
    let dir = scratch("absent").join("nothing-here");
    assert!(matches!(SafetensorsStore::open(&dir), Err(Error::Io(_))));
}

#[test]
fn index_without_weight_map_is_a_weights_error() {
    let dir = scratch("no-weight-map");
    write_f32(&dir.join("model.safetensors"), &[("w", &[1.0])], "");
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{}}"#).unwrap();
    assert!(matches!(SafetensorsStore::open(&dir), Err(Error::Weights(m)) if m.contains("weight_map")));
}

type MalformedCase = (&'static str, Vec<u8>, fn(&Error) -> bool);

#[test]
fn malformed_files_are_rejected_with_the_specified_error() {
    let dir = scratch("malformed");
    let f32_header = |offsets: &str| format!(r#"{{"w":{{"dtype":"F32","shape":[2],"data_offsets":{offsets}}}}}"#);
    let mut too_long = 64u64.to_le_bytes().to_vec();
    too_long.extend_from_slice(b"{}");
    let cases: [MalformedCase; 10] = [
        ("file too small", vec![1, 2, 3], |e| matches!(e, Error::Weights(m) if m.contains("file too small"))),
        ("bad header length", too_long, |e| matches!(e, Error::Weights(m) if m.contains("bad header length"))),
        ("header is not json", safetensors_bytes("{oops", &[]), |e| matches!(e, Error::Json(_))),
        (
            "offsets past the data",
            safetensors_bytes(&f32_header("[0,8]"), &[0; 4]),
            |e| matches!(e, Error::Weights(m) if m.contains("offsets")),
        ),
        (
            "offsets disagree with the shape",
            safetensors_bytes(&f32_header("[0,4]"), &[0; 8]),
            |e| matches!(e, Error::Weights(m) if m.contains("offsets")),
        ),
        (
            "offsets reversed",
            safetensors_bytes(&f32_header("[8,0]"), &[0; 8]),
            |e| matches!(e, Error::Weights(m) if m.contains("offsets")),
        ),
        (
            "offsets missing",
            safetensors_bytes(&f32_header("[0]"), &[0; 8]),
            |e| matches!(e, Error::Weights(m) if m.contains("offsets")),
        ),
        (
            "dtype missing",
            safetensors_bytes(r#"{"w":{"shape":[2],"data_offsets":[0,8]}}"#, &[0; 8]),
            |e| matches!(e, Error::Weights(m) if m.contains("dtype")),
        ),
        (
            "shape not integers",
            safetensors_bytes(r#"{"w":{"dtype":"F32","shape":[-2],"data_offsets":[0,8]}}"#, &[0; 8]),
            |e| matches!(e, Error::Weights(m) if m.contains("shape")),
        ),
        (
            "unsupported dtype",
            safetensors_bytes(r#"{"w":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}"#, &[0; 8]),
            |e| matches!(e, Error::DType(_)),
        ),
    ];
    for (i, (why, bytes, expected)) in cases.into_iter().enumerate() {
        let path = dir.join(format!("case{i}.safetensors"));
        std::fs::write(&path, bytes).unwrap();
        match SafetensorsStore::open(&path) {
            Err(e) => assert!(expected(&e), "{why}: {e}"),
            Ok(_) => panic!("{why}: opened"),
        }
    }
}

#[test]
fn a_tensor_stored_in_two_files_is_a_weights_error() {
    let dir = scratch("duplicate");
    let (a, b) = (dir.join("a.safetensors"), dir.join("b.safetensors"));
    write_f32(&a, &[("w", &[1.0])], "");
    write_f32(&b, &[("w", &[2.0])], "");
    assert!(
        matches!(SafetensorsStore::open_files(&[a, b]), Err(Error::Weights(m)) if m.contains("duplicate tensor w"))
    );
    assert!(matches!(SafetensorsStore::open(&dir), Err(Error::Weights(_))));
}

#[test]
fn zero_sized_tensors_open_with_empty_data() {
    let dir = scratch("zero-sized");
    let path = dir.join("model.safetensors");
    std::fs::write(&path, safetensors_bytes(r#"{"e":{"dtype":"BF16","shape":[0,4],"data_offsets":[0,0]}}"#, &[]))
        .unwrap();
    let s = SafetensorsStore::open(&path).unwrap();
    let e = s.view("e").unwrap();
    assert_eq!((e.dtype, e.shape, e.data.len()), (DType::BF16, &[0, 4][..], 0));
}
