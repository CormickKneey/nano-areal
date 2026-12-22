//! Python-compatible serialization for chat templates.
//!
//! HF renders chat templates with Jinja2 under CPython, so templates observe
//! `json.dumps` (the overridden `tojson` filter) and `str()` of values
//! (`{{ x }}`). These reproduce both byte for byte for JSON-like data.

use std::fmt::Write;

use serde_json::Value;

/// `json.dumps` options exposed by HF's `tojson` filter.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DumpOptions {
    pub ensure_ascii: bool,
    /// Per-level indent string (`indent=2` is `"  "`); `None` is single-line.
    pub indent: Option<String>,
    /// `(item_separator, key_separator)`; default `(", ", ": ")`, or
    /// `(",", ": ")` when indenting.
    pub separators: Option<(String, String)>,
    pub sort_keys: bool,
}

/// `json.dumps(v, ensure_ascii=.., indent=.., separators=.., sort_keys=..)`.
pub fn dumps(v: &Value, o: &DumpOptions) -> String {
    let (item, key) = match &o.separators {
        Some((i, k)) => (i.as_str(), k.as_str()),
        None if o.indent.is_some() => (",", ": "),
        None => (", ", ": "),
    };
    let mut out = String::new();
    dump(&mut out, v, o, item, key, 0);
    out
}

fn dump(out: &mut String, v: &Value, o: &DumpOptions, item: &str, key: &str, level: usize) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => match n.as_f64().filter(|_| n.is_f64()) {
            Some(f) => out.push_str(&json_float(f)),
            None => out.push_str(&n.to_string()),
        },
        Value::String(s) => quote_json(out, s, o.ensure_ascii),
        Value::Array(a) if a.is_empty() => out.push_str("[]"),
        Value::Object(m) if m.is_empty() => out.push_str("{}"),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                sep(out, o, item, level + 1, i == 0);
                dump(out, x, o, item, key, level + 1);
            }
            close(out, o, level);
            out.push(']');
        }
        Value::Object(m) => {
            let mut entries: Vec<_> = m.iter().collect();
            if o.sort_keys {
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            out.push('{');
            for (i, (k, x)) in entries.into_iter().enumerate() {
                sep(out, o, item, level + 1, i == 0);
                quote_json(out, k, o.ensure_ascii);
                out.push_str(key);
                dump(out, x, o, item, key, level + 1);
            }
            close(out, o, level);
            out.push('}');
        }
    }
}

fn sep(out: &mut String, o: &DumpOptions, item: &str, level: usize, first: bool) {
    if !first {
        out.push_str(item);
    }
    if let Some(ind) = &o.indent {
        out.push('\n');
        out.push_str(&ind.repeat(level));
    }
}

fn close(out: &mut String, o: &DumpOptions, level: usize) {
    if let Some(ind) = &o.indent {
        out.push('\n');
        out.push_str(&ind.repeat(level));
    }
}

fn quote_json(out: &mut String, s: &str, ensure_ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && !(' '..='~').contains(&c) => {
                let mut units = [0u16; 2];
                for u in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{u:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// JSON float as CPython writes it (`float.__repr__`, `NaN`, `Infinity`).
pub fn json_float(x: f64) -> String {
    if x.is_nan() {
        "NaN".into()
    } else if x.is_infinite() {
        if x > 0.0 { "Infinity".into() } else { "-Infinity".into() }
    } else {
        float_repr(x)
    }
}

/// CPython `repr(float)`: shortest round-trip digits; scientific notation
/// when the decimal exponent is `< -4` or `>= 16`, otherwise positional with
/// at least one fractional digit.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let sci = format!("{:e}", x.abs());
    let (mant, exp) = sci.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("{:e} exponent");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if !(-4..16).contains(&exp) {
        let (head, tail) = digits.split_at(1);
        let frac = if tail.is_empty() { String::new() } else { format!(".{tail}") };
        let esign = if exp < 0 { '-' } else { '+' };
        return format!("{sign}{head}{frac}e{esign}{:02}", exp.abs());
    }
    let point = exp + 1;
    let body = if point <= 0 {
        format!("0.{}{digits}", "0".repeat((-point) as usize))
    } else if point as usize >= digits.len() {
        format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
    } else {
        let (int, frac) = digits.split_at(point as usize);
        format!("{int}.{frac}")
    };
    format!("{sign}{body}")
}

/// CPython `repr(str)` (quote choice and escapes for ASCII controls).
pub fn str_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || (0x7f..0xa0).contains(&(c as u32)) => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// CPython `str(v)` for JSON-like data: `None`, `True`, `1.0`, `['a', 1]`,
/// `{'k': None}` (strings are bare at the top level, `repr`'d inside containers).
pub fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

/// CPython `repr(v)` for JSON-like data.
pub fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => match n.as_f64().filter(|_| n.is_f64()) {
            Some(f) => float_repr(f),
            None => n.to_string(),
        },
        Value::String(s) => str_repr(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => {
            format!(
                "{{{}}}",
                m.iter().map(|(k, x)| format!("{}: {}", str_repr(k), py_repr(x))).collect::<Vec<_>>().join(", ")
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
        ] {
            assert_eq!(float_repr(x), want, "{x:e}");
        }
    }

    #[test]
    fn dumps_matches_cpython() {
        let v = json!({"b": [1, 2.0, null, true], "a": "é\"\\\n\u{1}😀", "e": {}, "f": []});
        let d = DumpOptions::default();
        assert_eq!(dumps(&v, &d), r#"{"b": [1, 2.0, null, true], "a": "é\"\\\n\u0001😀", "e": {}, "f": []}"#);
        assert_eq!(dumps(&json!("\u{7f}"), &d), "\"\u{7f}\"");
        let ascii = DumpOptions { ensure_ascii: true, sort_keys: true, ..d.clone() };
        assert_eq!(
            dumps(&v, &ascii),
            r#"{"a": "\u00e9\"\\\n\u0001\ud83d\ude00", "b": [1, 2.0, null, true], "e": {}, "f": []}"#
        );
        assert_eq!(dumps(&json!("\u{7f}"), &ascii), r#""\u007f""#);
        let ind = DumpOptions { indent: Some("  ".into()), ..d };
        assert_eq!(
            dumps(&json!({"a": [1, {"b": null}], "c": []}), &ind),
            "{\n  \"a\": [\n    1,\n    {\n      \"b\": null\n    }\n  ],\n  \"c\": []\n}"
        );
    }

    #[test]
    fn py_str_matches_cpython() {
        assert_eq!(py_str(&json!(null)), "None");
        assert_eq!(py_str(&json!("it's")), "it's");
        assert_eq!(
            py_str(&json!(["it's", "a\"b'", 1.0, false, {"k": null}])),
            r#"["it's", 'a"b\'', 1.0, False, {'k': None}]"#
        );
    }
}
