use archon_core::Error;
use archon_models::qwen3_vl::Config;
use serde_json::{Value, json};

fn release() -> Value {
    json!({
        "image_token_id": 151655, "video_token_id": 151656,
        "vision_start_token_id": 151652, "vision_end_token_id": 151653,
        "tie_word_embeddings": true,
        "text_config": {
            "vocab_size": 151936, "hidden_size": 2560, "intermediate_size": 9728,
            "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "rope_theta": 5000000,
            "rope_scaling": {"mrope_interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default"},
            "eos_token_id": 151645
        },
        "vision_config": {
            "depth": 24, "hidden_size": 1024, "intermediate_size": 4096, "num_heads": 16,
            "patch_size": 16, "out_hidden_size": 2560, "num_position_embeddings": 2304,
            "deepstack_visual_indexes": [5, 11, 17]
        }
    })
}

fn edit(mut v: Value, path: &[&str], value: Option<Value>) -> Value {
    let (last, parents) = path.split_last().unwrap();
    let mut node = &mut v;
    for p in parents {
        node = &mut node[*p];
    }
    match value {
        Some(x) => node[*last] = x,
        None => {
            node.as_object_mut().unwrap().remove(*last);
        }
    }
    v
}

fn parse(v: &Value) -> archon_core::Result<Config> {
    Config::parse(&v.to_string())
}

#[test]
fn original_release_config_parses_rope_fields() {
    let c = parse(&release()).unwrap();
    assert_eq!((c.rope_theta, c.mrope_section, c.head_dim), (5e6, [24, 20, 20], 128));
    assert_eq!((c.vision_head_dim, c.vision_rope_theta), (64, 10_000.0));
    assert!(c.tie_word_embeddings);
    assert_eq!(c.eos(), [151645]);
    assert_eq!(
        (c.image_token_id, c.video_token_id, c.vision_start_token_id, c.vision_end_token_id),
        (151655, 151656, 151652, 151653)
    );
    assert_eq!(c.vision.deepstack_visual_indexes, [5, 11, 17]);
}

#[test]
fn tiny_fixture_config_parses() {
    let json =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/tiny-qwen3-vl/config.json"))
            .unwrap();
    let c = Config::parse(&json).unwrap();
    assert_eq!((c.rope_theta, c.mrope_section, c.head_dim), (5e6, [6, 5, 5], 32));
    assert_eq!((c.vision_head_dim, c.vision_rope_theta), (16, 10_000.0));
    assert_eq!(
        (c.image_token_id, c.video_token_id, c.vision_start_token_id, c.vision_end_token_id),
        (500, 501, 498, 499)
    );
    assert!(c.tie_word_embeddings);
    assert_eq!(c.eos(), Vec::<u32>::new());
}

#[test]
fn omitted_fields_take_hf_defaults() {
    let mut v = release();
    for path in [
        &["text_config", "head_dim"][..],
        &["text_config", "rope_scaling"],
        &["tie_word_embeddings"],
        &["vision_config", "deepstack_visual_indexes"],
    ] {
        v = edit(v, path, None);
    }
    v = edit(v, &["text_config", "num_attention_heads"], Some(json!(20)));
    v = edit(v, &["text_config", "num_key_value_heads"], Some(json!(4)));
    let c = parse(&v).unwrap();
    assert_eq!((c.head_dim, c.mrope_section, c.rope_theta), (128, [24, 20, 20], 5e6));
    assert_eq!((c.text.hidden_act.as_str(), c.text.rms_norm_eps), ("silu", 1e-6));
    let vis = &c.vision;
    assert_eq!((vis.temporal_patch_size, vis.spatial_merge_size, vis.in_channels), (2, 2, 3));
    assert_eq!(vis.hidden_act, "gelu_pytorch_tanh");
    assert!(vis.deepstack_visual_indexes.is_empty());
    assert_eq!(c.vision_rope_theta, 10_000.0);
    assert!(!c.tie_word_embeddings);
}

#[test]
fn rope_parameters_take_precedence_over_rope_scaling() {
    let v = edit(
        release(),
        &["text_config", "rope_parameters"],
        Some(json!({"rope_type": "default", "rope_theta": 1e6, "mrope_section": [32, 16, 16]})),
    );
    let c = parse(&v).unwrap();
    assert_eq!((c.rope_theta, c.mrope_section), (1e6, [32, 16, 16]));
    let v = edit(release(), &["text_config", "rope_parameters"], Some(json!({"mrope_section": [16, 24, 24]})));
    let c = parse(&v).unwrap();
    assert_eq!((c.rope_theta, c.mrope_section), (5e6, [16, 24, 24]));
}

#[test]
fn vision_rope_theta_comes_from_vision_rope_parameters() {
    let v = edit(release(), &["vision_config", "rope_parameters"], Some(json!({"rope_theta": 1e5})));
    assert_eq!(parse(&v).unwrap().vision_rope_theta, 1e5);
}

#[test]
fn top_level_tie_word_embeddings_overrides_the_text_config() {
    for (top, text, tie) in [
        (Some(true), None, true),
        (Some(false), Some(true), false),
        (None, Some(true), true),
        (None, Some(false), false),
        (None, None, false),
    ] {
        let v = edit(release(), &["tie_word_embeddings"], top.map(Value::from));
        let v = edit(v, &["text_config", "tie_word_embeddings"], text.map(Value::from));
        assert_eq!(parse(&v).unwrap().tie_word_embeddings, tie, "{top:?} {text:?}");
    }
}

#[test]
fn eos_is_one_many_or_none() {
    for (eos, want) in [
        (Some(json!(7)), vec![7]),
        (Some(json!([151645, 151643])), vec![151645, 151643]),
        (Some(json!([])), vec![]),
        (Some(Value::Null), vec![]),
        (None, vec![]),
    ] {
        let v = edit(release(), &["text_config", "eos_token_id"], eos.clone());
        assert_eq!(parse(&v).unwrap().eos(), want, "{eos:?}");
    }
}

#[test]
fn tokens_per_frame_counts_merged_patches() {
    let c = parse(&release()).unwrap();
    for ((h, w), n) in [((2, 2), 1), ((4, 6), 6), ((32, 18), 144), ((0, 8), 0)] {
        assert_eq!(c.tokens_per_frame(h, w), n, "{h}x{w}");
    }
}

#[test]
fn non_default_rope_types_are_unsupported() {
    for (key, rope) in [
        ("rope_scaling", json!({"rope_type": "yarn", "mrope_section": [24, 20, 20]})),
        ("rope_scaling", json!({"type": "dynamic", "mrope_section": [24, 20, 20]})),
        ("rope_parameters", json!({"rope_type": "linear", "rope_theta": 1e6})),
    ] {
        let v = edit(release(), &["text_config", key], Some(rope.clone()));
        assert!(matches!(parse(&v), Err(Error::Unsupported(_))), "{rope}");
    }
    let v = edit(release(), &["text_config", "rope_scaling"], Some(json!({"type": "default"})));
    assert!(parse(&v).is_ok());
}

#[test]
fn inconsistent_geometry_is_a_config_error() {
    let cases: Vec<(&str, Value)> = vec![
        ("missing rope_theta", edit(release(), &["text_config", "rope_theta"], None)),
        (
            "short mrope_section",
            edit(release(), &["text_config", "rope_scaling", "mrope_section"], Some(json!([32, 32]))),
        ),
        (
            "long mrope_section",
            edit(release(), &["text_config", "rope_scaling", "mrope_section"], Some(json!([16, 16, 16, 16]))),
        ),
        (
            "mrope_section sum",
            edit(release(), &["text_config", "rope_scaling", "mrope_section"], Some(json!([24, 20, 19]))),
        ),
        ("heads % kv heads", edit(release(), &["text_config", "num_key_value_heads"], Some(json!(7)))),
        (
            "odd head_dim",
            edit(
                edit(release(), &["text_config", "head_dim"], Some(json!(127))),
                &["text_config", "rope_scaling", "mrope_section"],
                Some(json!([23, 20, 20])),
            ),
        ),
        ("vision head_dim % 4", edit(release(), &["vision_config", "num_heads"], Some(json!(512)))),
        ("vision hidden % heads", edit(release(), &["vision_config", "hidden_size"], Some(json!(1028)))),
        (
            "non-square position table",
            edit(release(), &["vision_config", "num_position_embeddings"], Some(json!(2300))),
        ),
        ("out_hidden_size", edit(release(), &["vision_config", "out_hidden_size"], Some(json!(2048)))),
        ("deepstack index", edit(release(), &["vision_config", "deepstack_visual_indexes"], Some(json!([5, 11, 24])))),
        ("deepstack taps", edit(release(), &["text_config", "num_hidden_layers"], Some(json!(2)))),
    ];
    for (name, v) in cases {
        let err = parse(&v).unwrap_err();
        assert!(matches!(err, Error::Config(_)), "{name}: {err:?}");
    }
}

#[test]
fn malformed_json_is_a_json_error() {
    let cases: Vec<(&str, String)> = vec![
        ("syntax", "{".into()),
        ("empty object", "{}".into()),
        ("missing token id", edit(release(), &["image_token_id"], None).to_string()),
        ("missing text field", edit(release(), &["text_config", "vocab_size"], None).to_string()),
        ("missing vision field", edit(release(), &["vision_config", "depth"], None).to_string()),
        ("wrong type", edit(release(), &["text_config", "hidden_size"], Some(json!("2560"))).to_string()),
        ("negative id", edit(release(), &["video_token_id"], Some(json!(-1))).to_string()),
        ("eos string", edit(release(), &["text_config", "eos_token_id"], Some(json!("x"))).to_string()),
    ];
    for (name, json) in cases {
        let err = Config::parse(&json).unwrap_err();
        assert!(matches!(err, Error::Json(_)), "{name}: {err:?}");
    }
}
