use std::path::{Path, PathBuf};

use archon_core::Error;
use archon_tokenizer::{ChatTemplate, RenderOptions, environment};
use serde_json::{Map, Value, json};

fn kwargs(v: Value) -> Map<String, Value> {
    v.as_object().unwrap().clone()
}

fn render_with(source: &str, vars: Value) -> archon_core::Result<String> {
    let opts = RenderOptions { kwargs: kwargs(vars), ..Default::default() };
    ChatTemplate::from_source(source)?.render(&json!([]), &opts)
}

fn render(source: &str) -> String {
    render_with(source, json!({})).unwrap()
}

fn scratch(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-tokenizer-chat").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (file, body) in files {
        std::fs::write(dir.join(file), body).unwrap();
    }
    dir
}

fn tiny_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl")
}

const ECHO: &str =
    "{% for m in messages %}<{{ m.role }}>{{ m.reasoning_content }}|{{ m.content }}</{{ m.role }}>\n{% endfor %}";

#[test]
fn values_print_with_python_str_semantics() {
    let vars =
        json!({"n": null, "t": true, "f": false, "x": 1.0, "i": 7, "l": ["a", 2], "m": {"k": null}, "s": "it's"});
    assert_eq!(
        render_with("{{ n }}|{{ t }}|{{ f }}|{{ x }}|{{ i }}|{{ l }}|{{ m }}|{{ s }}", vars).unwrap(),
        "None|True|False|1.0|7|['a', 2]|{'k': None}|it's"
    );
    assert_eq!(render("{{ none }}|{{ true }}|{{ 1.0 }}|{{ ['a', 2] }}"), "None|True|1.0|['a', 2]");
}

#[test]
fn python_string_methods_are_available() {
    assert_eq!(render("{{ 'abc'.startswith('a') }} {{ 'a,c'.split(',') }} {{ ' bc '.strip() }}"), "True ['a', 'c'] bc");
    assert_eq!(render("{{ 'Ab'.upper() }}{{ 'Ab'.lower() }}{{ 'x.y'.endswith('.y') }}"), "ABabTrue");
}

#[test]
fn loop_controls_and_namespaces_work() {
    assert_eq!(render("{% for i in [1, 2, 3] %}{% if i == 2 %}{% continue %}{% endif %}{{ i }}{% endfor %}"), "13");
    assert_eq!(render("{% for i in [1, 2, 3] %}{% if i == 2 %}{% break %}{% endif %}{{ i }}{% endfor %}"), "1");
    assert_eq!(
        render("{% set ns = namespace(x=1) %}{% for i in [1, 2] %}{% set ns.x = ns.x + 1 %}{% endfor %}{{ ns.x }}"),
        "3"
    );
}

#[test]
fn block_tags_trim_and_lstrip_whitespace() {
    assert_eq!(render("  {% if true %}\n  a\n  {% endif %}\n"), "  a\n");
    assert_eq!(render("{% for i in [1, 2] %}\n{{ i }}\n{% endfor %}\n"), "1\n2\n");
}

#[test]
fn raise_exception_fails_the_render_with_its_message() {
    let err = render_with("{{ raise_exception('bad role') }}", json!({})).unwrap_err();
    assert!(matches!(&err, Error::Invalid(m) if m.contains("bad role")), "{err:?}");
}

#[test]
fn strftime_now_formats_the_current_time() {
    assert_eq!(render("{{ strftime_now('%Y') | length }}"), "4");
    assert_eq!(render("{{ strftime_now('') }}"), "");
    let day = render("{{ strftime_now('%d') }}");
    assert!(day.len() == 2 && (1..=31).contains(&day.parse::<u32>().unwrap()), "{day}");
}

#[test]
fn tojson_defaults_to_python_json_dumps() {
    let vars = json!({"x": {"b": [1, 2.0, null, true], "a": "é<>&'"}});
    assert_eq!(render_with("{{ x | tojson }}", vars).unwrap(), r#"{"b": [1, 2.0, null, true], "a": "é<>&'"}"#);
    assert_eq!(render_with("{{ x | tojson }}", json!({"x": "s"})).unwrap(), "\"s\"");
}

#[test]
fn tojson_indent_accepts_int_str_or_none() {
    let vars = || json!({"x": {"a": [1]}});
    assert_eq!(render_with("{{ x | tojson(indent=2) }}", vars()).unwrap(), "{\n  \"a\": [\n    1\n  ]\n}");
    assert_eq!(render_with("{{ x | tojson(indent='\t') }}", vars()).unwrap(), "{\n\t\"a\": [\n\t\t1\n\t]\n}");
    assert_eq!(render_with("{{ x | tojson(indent=none) }}", vars()).unwrap(), r#"{"a": [1]}"#);
    assert_eq!(render_with("{{ x | tojson(indent=-1) }}", vars()).unwrap(), "{\n\"a\": [\n1\n]\n}");
}

#[test]
fn tojson_separators_sort_keys_and_ensure_ascii() {
    let vars = || json!({"x": {"b": 1, "a": "é"}});
    assert_eq!(render_with("{{ x | tojson(separators=[',', ':']) }}", vars()).unwrap(), r#"{"b":1,"a":"é"}"#);
    assert_eq!(render_with("{{ x | tojson(sort_keys=true) }}", vars()).unwrap(), r#"{"a": "é", "b": 1}"#);
    assert_eq!(render_with("{{ x | tojson(ensure_ascii=true) }}", vars()).unwrap(), r#"{"b": 1, "a": "\u00e9"}"#);
    assert_eq!(
        render_with("{{ x | tojson(indent=2, sort_keys=true) }}", vars()).unwrap(),
        "{\n  \"a\": \"é\",\n  \"b\": 1\n}"
    );
}

#[test]
fn tojson_rejects_unknown_or_malformed_options() {
    for source in [
        "{{ x | tojson(bogus=1) }}",
        "{{ x | tojson(indent=[1]) }}",
        "{{ x | tojson(separators=[',']) }}",
        "{{ x | tojson(separators=[',', ':', ';']) }}",
        "{{ x | tojson(sort_keys='yes') }}",
    ] {
        let err = render_with(source, json!({"x": [1]})).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{source}: {err:?}");
    }
}

#[test]
fn messages_must_be_an_array_of_dicts() {
    let t = ChatTemplate::from_source(ECHO).unwrap();
    let opts = RenderOptions::default();
    for messages in [json!({"role": "user"}), json!("hi"), json!(null), json!([{"role": "user"}, "hi"]), json!([[]])] {
        assert!(matches!(t.render(&messages, &opts), Err(Error::Invalid(_))), "{messages}");
    }
    assert_eq!(t.render(&json!([]), &opts).unwrap(), "");
}

#[test]
fn context_carries_messages_tools_documents_and_generation_flag() {
    let t =
        ChatTemplate::from_source("{{ messages | length }}|{{ tools }}|{{ documents }}|{{ add_generation_prompt }}")
            .unwrap();
    let messages = json!([{"role": "user", "content": "hi"}]);
    assert_eq!(t.render(&messages, &RenderOptions::default()).unwrap(), "1|None|None|False");
    let opts = RenderOptions {
        tools: Some(json!([{"name": "f"}])),
        documents: Some(json!(["d"])),
        add_generation_prompt: true,
        ..Default::default()
    };
    assert_eq!(t.render(&messages, &opts).unwrap(), "1|[{'name': 'f'}]|['d']|True");
}

#[test]
fn kwargs_extend_and_override_the_context() {
    let mut t = ChatTemplate::from_source("{{ eos_token }}|{{ add_generation_prompt }}|{{ enable_thinking }}").unwrap();
    t.set_special_tokens(kwargs(json!({"eos_token": "<e>"})));
    let opts = RenderOptions { add_generation_prompt: true, ..Default::default() };
    assert_eq!(t.render(&json!([]), &opts).unwrap(), "<e>|True|");
    let opts = RenderOptions {
        add_generation_prompt: true,
        kwargs: kwargs(json!({"eos_token": "<k>", "add_generation_prompt": false, "enable_thinking": false})),
        ..Default::default()
    };
    assert_eq!(t.render(&json!([]), &opts).unwrap(), "<k>|False|False");
}

#[test]
fn tool_use_template_is_selected_only_when_tools_are_given() {
    let named = |names: &[&str]| {
        ChatTemplate::from_named(names.iter().map(|n| (n.to_string(), format!("{n}:{{{{ tools }}}}"))).collect())
            .unwrap()
    };
    let with_tools = RenderOptions { tools: Some(json!([1, 2])), ..Default::default() };
    let both = named(&["default", "tool_use"]);
    assert_eq!(both.render(&json!([]), &with_tools).unwrap(), "tool_use:[1, 2]");
    assert_eq!(both.render(&json!([]), &RenderOptions::default()).unwrap(), "default:None");
    assert_eq!(named(&["default"]).render(&json!([]), &with_tools).unwrap(), "default:[1, 2]");
}

#[test]
fn templates_without_a_default_are_config_errors() {
    for templates in [vec![], vec![("tool_use".to_string(), "x".to_string())]] {
        assert!(matches!(ChatTemplate::from_named(templates), Err(Error::Config(_))));
    }
}

#[test]
fn template_syntax_and_runtime_errors_are_invalid() {
    for source in ["{% if %}", "{{ 1 +", "{% for x in %}{% endfor %}"] {
        assert!(matches!(ChatTemplate::from_source(source), Err(Error::Invalid(_))), "{source}");
    }
    for source in ["{{ undefined_fn() }}", "{{ 1 / 0 }}", "{{ [1][5].x.y }}"] {
        assert!(matches!(render_with(source, json!({})), Err(Error::Invalid(_))), "{source}");
    }
}

#[test]
fn reasoning_fields_alias_to_thinking_and_reasoning_content() {
    let t = ChatTemplate::from_source(
        "{% for m in messages %}[{{ m.thinking }}|{{ m.reasoning_content }}|{{ m.reasoning }}]{% endfor %}",
    )
    .unwrap();
    let messages = json!([
        {"role": "assistant", "reasoning_content": "a"},
        {"role": "assistant", "thinking": "b"},
        {"role": "assistant", "reasoning": "c"},
        {"role": "assistant", "reasoning_content": null, "thinking": null, "reasoning": "d"},
        {"role": "assistant", "reasoning_content": "e", "thinking": "f"},
        {"role": "user", "content": "x"},
    ]);
    assert_eq!(t.render(&messages, &RenderOptions::default()).unwrap(), "[a|a|][b|b|][c|c|c][None|d|d][f|e|][||]");
}

#[test]
fn continue_final_message_ends_the_prompt_inside_the_final_message() {
    let t = ChatTemplate::from_source(ECHO).unwrap();
    let messages = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "thinking": "hmm", "content": "Sure"},
    ]);
    let opts = RenderOptions { continue_final_message: true, ..Default::default() };
    assert_eq!(t.render(&messages, &opts).unwrap(), "<user>|hi</user>\n<assistant>hmm|Sure");
    assert_eq!(
        t.render(&messages, &RenderOptions::default()).unwrap(),
        "<user>|hi</user>\n<assistant>hmm|Sure</assistant>\n"
    );
}

#[test]
fn continue_final_message_tags_the_last_text_block() {
    let t = ChatTemplate::from_source(
        "{% for m in messages %}{% for b in m.content %}{% if b.text is defined %}({{ b.text }}){% else %}<img>{% endif %}{% endfor %}{% endfor %}END",
    )
    .unwrap();
    let messages = json!([{"role": "assistant", "content": [
        {"type": "text", "text": "one"},
        {"type": "text", "text": "two"},
        {"type": "image"},
    ]}]);
    let opts = RenderOptions { continue_final_message: true, ..Default::default() };
    assert_eq!(t.render(&messages, &opts).unwrap(), "(one)(two");
}

#[test]
fn continue_final_message_survives_a_template_that_trims_content() {
    let t = ChatTemplate::from_source(
        "{% for m in messages %}<{{ m.role }}>{{ m.content | trim }}</{{ m.role }}>{% endfor %}",
    )
    .unwrap();
    let messages = json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Sure "}]);
    let opts = RenderOptions { continue_final_message: true, ..Default::default() };
    assert_eq!(t.render(&messages, &opts).unwrap(), "<user>hi</user><assistant>Sure");
}

#[test]
fn continue_final_message_needs_rendered_final_text() {
    let t = ChatTemplate::from_source(ECHO).unwrap();
    let cont = RenderOptions { continue_final_message: true, ..Default::default() };
    for messages in [
        json!([]),
        json!([{"role": "assistant"}]),
        json!([{"role": "assistant", "content": null}]),
        json!([{"role": "assistant", "content": 3}]),
        json!([{"role": "assistant", "content": [{"type": "image"}]}]),
        json!([{"role": "assistant", "content": [{"type": "text", "text": 1}]}]),
    ] {
        assert!(matches!(t.render(&messages, &cont), Err(Error::Invalid(_))), "{messages}");
    }
    let dropping = ChatTemplate::from_source("{{ messages[0].content }}").unwrap();
    let two = json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Sure"}]);
    assert!(matches!(dropping.render(&two, &cont), Err(Error::Invalid(_))));
}

#[test]
fn continue_final_message_excludes_add_generation_prompt() {
    let t = ChatTemplate::from_source(ECHO).unwrap();
    let opts = RenderOptions { continue_final_message: true, add_generation_prompt: true, ..Default::default() };
    let messages = json!([{"role": "assistant", "content": "Sure"}]);
    assert!(matches!(t.render(&messages, &opts), Err(Error::Invalid(_))));
}

#[test]
fn from_dir_prefers_jinja_then_chat_template_json_then_tokenizer_config() {
    let jinja = ("chat_template.jinja", "J");
    let json_file = ("chat_template.json", r#"{"chat_template": "N"}"#);
    let config = ("tokenizer_config.json", r#"{"chat_template": "C"}"#);
    for (name, files, want) in [
        ("all", vec![jinja, json_file, config], "J"),
        ("json-config", vec![json_file, config], "N"),
        ("config", vec![config], "C"),
    ] {
        let t = ChatTemplate::from_dir(scratch(name, &files)).unwrap();
        assert_eq!(t.render(&json!([]), &RenderOptions::default()).unwrap(), want, "{name}");
    }
}

#[test]
fn from_dir_reads_named_template_lists() {
    let list = r#"{"chat_template": [{"name": "default", "template": "D"}, {"name": "tool_use", "template": "T"}]}"#;
    for file in ["chat_template.json", "tokenizer_config.json"] {
        let t = ChatTemplate::from_dir(scratch(&format!("named-{file}"), &[(file, list)])).unwrap();
        let tools = RenderOptions { tools: Some(json!([])), ..Default::default() };
        assert_eq!(t.render(&json!([]), &tools).unwrap(), "T");
        assert_eq!(t.render(&json!([]), &RenderOptions::default()).unwrap(), "D");
    }
}

#[test]
fn from_dir_without_a_usable_template_is_a_config_error() {
    for (name, files) in [
        ("empty", vec![]),
        ("config-without-template", vec![("tokenizer_config.json", r#"{"eos_token": "<e>"}"#)]),
        ("number", vec![("chat_template.json", r#"{"chat_template": 3}"#)]),
        ("missing-key", vec![("chat_template.json", r#"{"template": "x"}"#)]),
        ("bad-entry", vec![("chat_template.json", r#"{"chat_template": [{"name": "default"}]}"#)]),
        ("no-default", vec![("chat_template.json", r#"{"chat_template": [{"name": "a", "template": "x"}]}"#)]),
    ] {
        let result = ChatTemplate::from_dir(scratch(name, &files));
        assert!(matches!(result, Err(Error::Config(_))), "{name}: {result:?}");
    }
}

#[test]
fn from_dir_rejects_malformed_json_and_templates() {
    let bad_json = ChatTemplate::from_dir(scratch("bad-json", &[("chat_template.json", "{")]));
    assert!(matches!(bad_json, Err(Error::Json(_))), "{bad_json:?}");
    let bad_config =
        ChatTemplate::from_dir(scratch("bad-config", &[("chat_template.jinja", "x"), ("tokenizer_config.json", "[")]));
    assert!(matches!(bad_config, Err(Error::Json(_))), "{bad_config:?}");
    let bad_source = ChatTemplate::from_dir(scratch("bad-source", &[("chat_template.jinja", "{% if %}")]));
    assert!(matches!(bad_source, Err(Error::Invalid(_))), "{bad_source:?}");
}

#[test]
fn from_dir_exposes_tokenizer_config_special_tokens() {
    let config = r#"{
        "bos_token": "<s>",
        "eos_token": {"content": "</s>", "lstrip": false},
        "unk_token": null,
        "pad_token": {"lstrip": false},
        "mask_token": 5,
        "additional_special_tokens": ["<a>", "<b>"]
    }"#;
    let dir = scratch(
        "special",
        &[
            ("chat_template.jinja", "{{ bos_token }}{{ eos_token }}{{ additional_special_tokens }}"),
            ("tokenizer_config.json", config),
        ],
    );
    let t = ChatTemplate::from_dir(dir).unwrap();
    assert_eq!(
        Value::Object(t.special_tokens().clone()),
        json!({"bos_token": "<s>", "eos_token": "</s>", "additional_special_tokens": ["<a>", "<b>"]})
    );
    assert_eq!(t.render(&json!([]), &RenderOptions::default()).unwrap(), "<s></s>['<a>', '<b>']");
    let bare = ChatTemplate::from_dir(scratch("no-config", &[("chat_template.jinja", "x")])).unwrap();
    assert!(bare.special_tokens().is_empty());
}

#[test]
fn set_special_tokens_replaces_the_map() {
    let mut t = ChatTemplate::from_dir(tiny_dir()).unwrap();
    assert_eq!(
        Value::Object(t.special_tokens().clone()),
        json!({"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"})
    );
    t.set_special_tokens(kwargs(json!({"bos_token": "<b>"})));
    assert_eq!(Value::Object(t.special_tokens().clone()), json!({"bos_token": "<b>"}));
}

#[test]
fn caller_environments_keep_python_semantics_and_add_globals() {
    let mut env = environment();
    env.add_function("shout", |s: String| s.to_uppercase());
    let t = ChatTemplate::from_named_in(env, vec![("default".into(), "{{ shout('hi') }} {{ none }}".into())]).unwrap();
    assert_eq!(t.render(&json!([]), &RenderOptions::default()).unwrap(), "HI None");
    let mut env = environment();
    env.add_global("brand", "archon");
    let t = ChatTemplate::from_dir_in(env, scratch("env-dir", &[("chat_template.jinja", "{{ brand }}")])).unwrap();
    assert_eq!(t.render(&json!([]), &RenderOptions::default()).unwrap(), "archon");
}

#[test]
fn fixture_template_renders_a_chatml_prompt() {
    let t = ChatTemplate::from_dir(tiny_dir()).unwrap();
    let messages = json!([{"role": "user", "content": "hi"}]);
    let generation = RenderOptions { add_generation_prompt: true, ..Default::default() };
    assert_eq!(t.render(&messages, &generation).unwrap(), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    assert_eq!(t.render(&messages, &RenderOptions::default()).unwrap(), "<|im_start|>user\nhi<|im_end|>\n");
}
