use archon_tokenizer::pyjson::{DumpOptions, dumps, float_repr, json_float, py_repr, py_str, str_repr};
use serde_json::json;

fn compact() -> DumpOptions {
    DumpOptions::default()
}

#[test]
fn float_repr_matches_cpython() {
    for (x, want) in [
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (100.0, "100.0"),
        (0.1, "0.1"),
        (1.5, "1.5"),
        (0.0001, "0.0001"),
        (0.00001, "1e-05"),
        (1.5e-7, "1.5e-07"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (1.2345e20, "1.2345e+20"),
        (123456.789, "123456.789"),
        (2.5999999999999996, "2.5999999999999996"),
        (-3.25e-300, "-3.25e-300"),
        (1e100, "1e+100"),
        (5e-324, "5e-324"),
        (f64::MAX, "1.7976931348623157e+308"),
        (0.30000000000000004, "0.30000000000000004"),
    ] {
        assert_eq!(float_repr(x), want, "{x:e}");
    }
}

#[test]
fn float_repr_of_non_finite_values() {
    assert_eq!(float_repr(f64::NAN), "nan");
    assert_eq!(float_repr(f64::INFINITY), "inf");
    assert_eq!(float_repr(f64::NEG_INFINITY), "-inf");
}

#[test]
fn json_float_uses_javascript_names_for_non_finite_values() {
    assert_eq!(json_float(f64::NAN), "NaN");
    assert_eq!(json_float(f64::INFINITY), "Infinity");
    assert_eq!(json_float(f64::NEG_INFINITY), "-Infinity");
    assert_eq!(json_float(2.5), "2.5");
    assert_eq!(json_float(1e16), "1e+16");
}

#[test]
fn dumps_uses_python_default_separators_and_insertion_order() {
    let v = json!({"b": [1, 2.0, null, true], "a": "é\"\\\n\u{1}😀", "e": {}, "f": []});
    assert_eq!(dumps(&v, &compact()), r#"{"b": [1, 2.0, null, true], "a": "é\"\\\n\u0001😀", "e": {}, "f": []}"#);
    assert_eq!(dumps(&json!("\u{7f}"), &compact()), "\"\u{7f}\"");
}

#[test]
fn dumps_scalars() {
    for (v, want) in [
        (json!(null), "null"),
        (json!(false), "false"),
        (json!(0), "0"),
        (json!(-7), "-7"),
        (json!(u64::MAX), "18446744073709551615"),
        (json!(i64::MIN), "-9223372036854775808"),
        (json!(3.0), "3.0"),
        (json!(1e-7), "1e-07"),
        (json!(""), "\"\""),
        (json!([]), "[]"),
        (json!({}), "{}"),
    ] {
        assert_eq!(dumps(&v, &compact()), want, "{v}");
    }
}

#[test]
fn dumps_escapes_control_characters_like_cpython() {
    assert_eq!(dumps(&json!("\"\\\n\r\t\u{8}\u{c}\u{0}\u{1f} "), &compact()), r#""\"\\\n\r\t\b\f\u0000\u001f ""#);
}

#[test]
fn ensure_ascii_escapes_non_ascii_as_utf16_units() {
    let v = json!({"b": [1, 2.0, null, true], "a": "é\"\\\n\u{1}😀", "e": {}, "f": []});
    let ascii = DumpOptions { ensure_ascii: true, sort_keys: true, ..compact() };
    assert_eq!(
        dumps(&v, &ascii),
        r#"{"a": "\u00e9\"\\\n\u0001\ud83d\ude00", "b": [1, 2.0, null, true], "e": {}, "f": []}"#
    );
    assert_eq!(dumps(&json!("\u{7f}"), &ascii), r#""\u007f""#);
    assert_eq!(dumps(&json!({"ключ": "~"}), &ascii), r#"{"\u043a\u043b\u044e\u0447": "~"}"#);
}

#[test]
fn sort_keys_orders_nested_objects() {
    let opts = DumpOptions { sort_keys: true, ..compact() };
    assert_eq!(
        dumps(&json!({"b": {"z": 1, "y": 2}, "a": [{"d": 0, "c": 0}]}), &opts),
        r#"{"a": [{"c": 0, "d": 0}], "b": {"y": 2, "z": 1}}"#
    );
}

#[test]
fn indent_puts_items_on_their_own_lines() {
    let ind = DumpOptions { indent: Some("  ".into()), ..compact() };
    assert_eq!(
        dumps(&json!({"a": [1, {"b": null}], "c": []}), &ind),
        "{\n  \"a\": [\n    1,\n    {\n      \"b\": null\n    }\n  ],\n  \"c\": []\n}"
    );
    let empty_indent = DumpOptions { indent: Some(String::new()), ..compact() };
    assert_eq!(dumps(&json!([1, 2]), &empty_indent), "[\n1,\n2\n]");
    assert_eq!(dumps(&json!(5), &ind), "5");
}

#[test]
fn explicit_separators_override_the_defaults() {
    let tight = DumpOptions { separators: Some((",".into(), ":".into())), ..compact() };
    assert_eq!(dumps(&json!({"a": [1, 2], "b": {"c": null}}), &tight), r#"{"a":[1,2],"b":{"c":null}}"#);
    let both = DumpOptions { separators: Some((";".into(), " = ".into())), indent: Some("\t".into()), ..compact() };
    assert_eq!(dumps(&json!({"a": 1, "b": 2}), &both), "{\n\t\"a\" = 1;\n\t\"b\" = 2\n}");
}

#[test]
fn str_repr_picks_quotes_like_python() {
    for (s, want) in [
        ("plain", "'plain'"),
        ("it's", "\"it's\""),
        ("a\"b", "'a\"b'"),
        ("a\"b'", r#"'a"b\''"#),
        ("", "''"),
        ("tab\there\nnew\rret\\", r"'tab\there\nnew\rret\\'"),
        ("\u{1}\u{7f}\u{9f}é", "'\\x01\\x7f\\x9fé'"),
    ] {
        assert_eq!(str_repr(s), want, "{s:?}");
    }
}

#[test]
fn py_str_prints_strings_bare_and_everything_else_as_repr() {
    assert_eq!(py_str(&json!(null)), "None");
    assert_eq!(py_str(&json!("it's")), "it's");
    assert_eq!(
        py_str(&json!(["it's", "a\"b'", 1.0, false, {"k": null}])),
        r#"["it's", 'a"b\'', 1.0, False, {'k': None}]"#
    );
}

#[test]
fn py_repr_of_every_json_kind() {
    for (v, want) in [
        (json!(null), "None"),
        (json!(true), "True"),
        (json!(false), "False"),
        (json!(3), "3"),
        (json!(-2.5), "-2.5"),
        (json!(1e16), "1e+16"),
        (json!("x"), "'x'"),
        (json!([]), "[]"),
        (json!({}), "{}"),
        (json!({"a": [1, {"b": "c"}], "d": true}), "{'a': [1, {'b': 'c'}], 'd': True}"),
    ] {
        assert_eq!(py_repr(&v), want, "{v}");
    }
}
