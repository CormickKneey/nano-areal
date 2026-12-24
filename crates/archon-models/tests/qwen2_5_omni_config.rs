use archon_core::Error;
use archon_models::qwen2_5_omni::{Config, audio_tokens};
use serde_json::{Value, json};

fn release() -> Value {
    json!({
        "model_type": "qwen2_5_omni", "enable_talker": true,
        "thinker_config": {
            "model_type": "qwen2_5_omni_thinker",
            "audio_token_index": 151646, "image_token_index": 151655, "video_token_index": 151656,
            "vision_start_token_id": 151652, "vision_end_token_id": 151653,
            "audio_start_token_id": 151647, "audio_end_token_id": 151648,
            "eos_token_id": 151645, "position_id_per_seconds": 25, "seconds_per_chunk": 2,
            "text_config": {
                "vocab_size": 151936, "hidden_size": 2048, "intermediate_size": 11008,
                "num_hidden_layers": 36, "num_attention_heads": 16, "num_key_value_heads": 2,
                "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "tie_word_embeddings": false,
                "rope_scaling": {"mrope_section": [16, 24, 24], "rope_type": "default", "type": "default"}
            },
            "vision_config": {
                "depth": 32, "hidden_size": 1280, "intermediate_size": 3420, "num_heads": 16,
                "patch_size": 14, "out_hidden_size": 2048, "window_size": 112,
                "fullatt_block_indexes": [7, 15, 23, 31], "hidden_act": "silu", "in_chans": 3
            },
            "audio_config": {
                "d_model": 1280, "encoder_layers": 32, "encoder_attention_heads": 20,
                "encoder_ffn_dim": 5120, "n_window": 100, "output_dim": 2048, "num_mel_bins": 128
            }
        },
        "talker_config": {}, "token2wav_config": {}
    })
}

fn thinker() -> Value {
    release()["thinker_config"].clone()
}

fn tiny() -> Value {
    let json =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/tiny-qwen2.5-omni/config.json"))
            .unwrap();
    serde_json::from_str(&json).unwrap()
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
fn released_nested_config_parses() {
    let c = parse(&release()).unwrap();
    assert!(c.nested);
    assert_eq!((c.rope_theta, c.mrope_section, c.head_dim), (1e6, [16, 24, 24], 128));
    assert_eq!((c.vision_head_dim, c.vision_rope_theta), (80, 10_000.0));
    assert_eq!((c.image_token_id, c.audio_token_id, c.eos_token_id.as_slice()), (151655, 151646, &[151645][..]));
    assert_eq!((c.video_token_id, c.vision_start_token_id, c.vision_end_token_id), (151656, 151652, 151653));
    assert_eq!((c.audio_start_token_id, c.audio_end_token_id), (151647, 151648));
    assert_eq!((c.tokens_per_chunk(), c.video_seconds_per_grid()), (50, 1.0));
    assert!(!c.tie_word_embeddings);
}

#[test]
fn flat_thinker_config_parses_like_the_nested_one() {
    let flat = parse(&thinker()).unwrap();
    let nested = parse(&release()).unwrap();
    assert!(!flat.nested);
    assert_eq!(
        (flat.head_dim, flat.mrope_section, flat.image_token_id, flat.eos_token_id.clone()),
        (nested.head_dim, nested.mrope_section, nested.image_token_id, nested.eos_token_id.clone())
    );
    let not_nested = edit(thinker(), &["thinker_config"], Some(json!("ignored")));
    assert!(!parse(&not_nested).unwrap().nested);
}

#[test]
fn tiny_fixture_config_parses() {
    let c = parse(&tiny()).unwrap();
    assert!(!c.nested);
    assert_eq!((c.rope_theta, c.mrope_section, c.head_dim), (1e6, [2, 5, 5], 24));
    assert_eq!((c.vision_head_dim, c.vision_rope_theta), (16, 10_000.0));
    assert_eq!(
        (c.image_token_id, c.video_token_id, c.audio_token_id, c.audio_start_token_id, c.audio_end_token_id),
        (500, 501, 502, 503, 504)
    );
    assert_eq!((c.vision_start_token_id, c.vision_end_token_id), (498, 499));
    assert!(c.eos_token_id.is_empty());
    assert_eq!((c.bos_token_id, c.pad_token_id), (None, None));
    assert_eq!((c.position_id_per_seconds, c.seconds_per_chunk, c.tokens_per_chunk()), (25.0, 2.0, 50));
    assert_eq!(c.vision.fullatt_block_indexes, [2]);
}

#[test]
fn token_ids_accept_index_or_id_spellings() {
    let mut v = thinker();
    for m in ["image", "video", "audio"] {
        let id = v[format!("{m}_token_index")].take();
        v = edit(v, &[&format!("{m}_token_index")], None);
        v = edit(v, &[&format!("{m}_token_id")], Some(id));
    }
    let c = parse(&v).unwrap();
    assert_eq!((c.image_token_id, c.video_token_id, c.audio_token_id), (151655, 151656, 151646));
    let both = edit(thinker(), &["image_token_id"], Some(json!(1)));
    assert_eq!(parse(&both).unwrap().image_token_id, 151655);
}

#[test]
fn missing_placeholder_token_ids_are_config_errors() {
    for m in ["image", "video", "audio"] {
        let v = edit(thinker(), &[&format!("{m}_token_index")], None);
        let err = parse(&v).unwrap_err();
        assert!(matches!(&err, Error::Config(msg) if msg.contains(m)), "{m}: {err:?}");
    }
}

#[test]
fn omitted_fields_take_hf_defaults() {
    let mut v = thinker();
    for path in [
        &["position_id_per_seconds"][..],
        &["seconds_per_chunk"],
        &["text_config", "rope_scaling"],
        &["text_config", "tie_word_embeddings"],
        &["text_config", "rms_norm_eps"],
        &["vision_config", "fullatt_block_indexes"],
        &["vision_config", "hidden_act"],
        &["audio_config", "num_mel_bins"],
    ] {
        v = edit(v, path, None);
    }
    let c = parse(&v).unwrap();
    assert_eq!((c.mrope_section, c.rope_theta), ([16, 24, 24], 1e6));
    assert_eq!((c.position_id_per_seconds, c.seconds_per_chunk), (25.0, 2.0));
    assert_eq!((c.text.hidden_act.as_str(), c.text.rms_norm_eps, c.text.use_sliding_window), ("silu", 1e-6, false));
    let vis = &c.vision;
    assert_eq!((vis.temporal_patch_size, vis.spatial_merge_size, vis.in_channels), (2, 2, 3));
    assert_eq!(vis.hidden_act, "silu");
    assert!(vis.fullatt_block_indexes.is_empty());
    assert_eq!((c.audio.num_mel_bins, c.audio.max_source_positions), (128, 1500));
    assert_eq!(c.audio.activation_function, "gelu");
    assert!(!c.tie_word_embeddings);
}

#[test]
fn text_special_tokens_take_precedence_over_the_thinker() {
    let base = edit(edit(thinker(), &["bos_token_id"], Some(json!(1))), &["pad_token_id"], Some(json!(2)));
    let c = parse(&base).unwrap();
    assert_eq!((c.bos_token_id, c.pad_token_id, c.eos_token_id.as_slice()), (Some(1), Some(2), &[151645][..]));
    let text = edit(base.clone(), &["text_config", "bos_token_id"], Some(json!(10)));
    let text = edit(text, &["text_config", "pad_token_id"], Some(json!(20)));
    let text = edit(text, &["text_config", "eos_token_id"], Some(json!([30, 31])));
    let c = parse(&text).unwrap();
    assert_eq!((c.bos_token_id, c.pad_token_id, c.eos_token_id.as_slice()), (Some(10), Some(20), &[30, 31][..]));
    let empty_text_eos = edit(base, &["text_config", "eos_token_id"], Some(json!([])));
    assert_eq!(parse(&empty_text_eos).unwrap().eos_token_id, [151645]);
    let none = edit(thinker(), &["eos_token_id"], None);
    assert!(parse(&none).unwrap().eos_token_id.is_empty());
}

#[test]
fn tie_word_embeddings_prefers_the_thinker_flag() {
    for (top, text, tie) in [(Some(true), Some(false), true), (None, Some(true), true), (None, None, false)] {
        let v = edit(thinker(), &["tie_word_embeddings"], top.map(Value::from));
        let v = edit(v, &["text_config", "tie_word_embeddings"], text.map(Value::from));
        assert_eq!(parse(&v).unwrap().tie_word_embeddings, tie, "{top:?} {text:?}");
    }
}

#[test]
fn rope_parameters_take_precedence_over_rope_scaling() {
    let v = edit(
        thinker(),
        &["text_config", "rope_parameters"],
        Some(json!({"rope_theta": 5e5, "mrope_section": [32, 16, 16]})),
    );
    assert_eq!(parse(&v).map(|c| (c.rope_theta, c.mrope_section)).unwrap(), (5e5, [32, 16, 16]));
    let v = edit(thinker(), &["vision_config", "rope_parameters"], Some(json!({"rope_theta": 1e5})));
    assert_eq!(parse(&v).unwrap().vision_rope_theta, 1e5);
}

#[test]
fn non_default_rope_types_are_unsupported() {
    for rope in [
        json!({"rope_type": "yarn", "mrope_section": [16, 24, 24]}),
        json!({"type": "dynamic", "mrope_section": [16, 24, 24]}),
        json!({"rope_type": "linear", "type": "default", "mrope_section": [16, 24, 24]}),
    ] {
        let v = edit(thinker(), &["text_config", "rope_scaling"], Some(rope.clone()));
        assert!(matches!(parse(&v), Err(Error::Unsupported(_))), "{rope}");
    }
    let rope_type_wins = json!({"rope_type": "default", "type": "linear", "mrope_section": [16, 24, 24]});
    assert!(parse(&edit(thinker(), &["text_config", "rope_scaling"], Some(rope_type_wins))).is_ok());
}

#[test]
fn inconsistent_geometry_is_a_config_error() {
    let section = |s: Value| edit(thinker(), &["text_config", "rope_scaling", "mrope_section"], Some(s));
    let set = |path: &[&str], x: Value| edit(thinker(), path, Some(x));
    let cases: Vec<(&str, Value)> = vec![
        ("missing rope_theta", edit(thinker(), &["text_config", "rope_theta"], None)),
        ("short mrope_section", section(json!([32, 32]))),
        ("mrope_section sum", section(json!([16, 24, 23]))),
        ("heads % kv heads", set(&["text_config", "num_key_value_heads"], json!(3))),
        (
            "odd head_dim",
            edit(
                set(&["text_config", "head_dim"], json!(127)),
                &["text_config", "rope_scaling", "mrope_section"],
                Some(json!([15, 24, 24])),
            ),
        ),
        ("vision head_dim % 4", set(&["vision_config", "num_heads"], json!(640))),
        ("vision hidden % heads", set(&["vision_config", "hidden_size"], json!(1281))),
        ("vision out_hidden_size", set(&["vision_config", "out_hidden_size"], json!(1024))),
        ("audio output_dim", set(&["audio_config", "output_dim"], json!(1024))),
        ("window below one merge unit", set(&["vision_config", "window_size"], json!(14))),
        ("window not a multiple of the merge unit", set(&["vision_config", "window_size"], json!(100))),
        ("fullatt index", set(&["vision_config", "fullatt_block_indexes"], json!([7, 32]))),
        ("audio heads", set(&["audio_config", "encoder_attention_heads"], json!(3))),
        (
            "odd audio d_model",
            edit(
                set(&["audio_config", "d_model"], json!(5)),
                &["audio_config", "encoder_attention_heads"],
                Some(json!(5)),
            ),
        ),
        (
            "tiny audio d_model",
            edit(
                set(&["audio_config", "d_model"], json!(2)),
                &["audio_config", "encoder_attention_heads"],
                Some(json!(1)),
            ),
        ),
        ("zero n_window", set(&["audio_config", "n_window"], json!(0))),
        ("n_window past max_source_positions", set(&["audio_config", "n_window"], json!(1501))),
        ("chunk under one position", set(&["seconds_per_chunk"], json!(0.03))),
        ("sliding window", set(&["text_config", "use_sliding_window"], json!(true))),
    ];
    for (name, v) in cases {
        let err = parse(&v).unwrap_err();
        assert!(matches!(err, Error::Config(_)), "{name}: {err:?}");
    }
    let one_position = edit(set(&["seconds_per_chunk"], json!(0.25)), &["position_id_per_seconds"], Some(json!(4)));
    assert_eq!(parse(&one_position).unwrap().tokens_per_chunk(), 1);
    assert!(parse(&set(&["audio_config", "n_window"], json!(1500))).is_ok());
}

#[test]
fn malformed_json_is_a_json_error() {
    let cases: Vec<(&str, String)> = vec![
        ("syntax", "{".into()),
        ("empty object", "{}".into()),
        ("nested without audio", edit(release(), &["thinker_config", "audio_config"], None).to_string()),
        ("missing vision start", edit(thinker(), &["vision_start_token_id"], None).to_string()),
        ("missing audio end", edit(thinker(), &["audio_end_token_id"], None).to_string()),
        ("missing window", edit(thinker(), &["vision_config", "window_size"], None).to_string()),
        ("wrong type", edit(thinker(), &["audio_config", "d_model"], Some(json!("1280"))).to_string()),
    ];
    for (name, json) in cases {
        let err = Config::parse(&json).unwrap_err();
        assert!(matches!(err, Error::Json(_)), "{name}: {err:?}");
    }
}

#[test]
fn vision_tokens_count_merged_patches_over_time() {
    let c = parse(&tiny()).unwrap();
    for (grid, n) in [([1, 2, 2], 1), ([1, 4, 6], 6), ([3, 2, 2], 3), ([2, 8, 4], 16)] {
        assert_eq!(c.vision_tokens(grid), n, "{grid:?}");
    }
}

#[test]
fn chunk_geometry_follows_the_temporal_patch_and_position_rate() {
    let c = parse(&edit(
        edit(thinker(), &["vision_config", "temporal_patch_size"], Some(json!(4))),
        &["position_id_per_seconds"],
        Some(json!(12.5)),
    ))
    .unwrap();
    assert_eq!((c.video_seconds_per_grid(), c.tokens_per_chunk()), (2.0, 25));
    let c = parse(&edit(thinker(), &["seconds_per_chunk"], Some(json!(0.5)))).unwrap();
    assert_eq!(c.tokens_per_chunk(), 12);
}

#[test]
fn audio_token_count_matches_hf_formula() {
    for (frames, want) in
        [(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 1), (6, 1), (7, 2), (75, 19), (100, 25), (3000, 750)]
    {
        assert_eq!(audio_tokens(frames), want, "{frames}");
    }
}
