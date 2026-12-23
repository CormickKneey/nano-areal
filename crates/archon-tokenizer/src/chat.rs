//! HF-compatible chat templates on minijinja.
//!
//! Mirrors `transformers.utils.chat_template_utils.render_jinja_template`:
//! `trim_blocks` + `lstrip_blocks`, loop controls, the overridden `tojson`
//! (Python `json.dumps`, no HTML escaping), `raise_exception`,
//! `strftime_now`, Python string/dict methods (`minijinja-contrib` pycompat),
//! Python `str()` output formatting (`None`, `True`, `['a']`), the special
//! tokens map in the context, reasoning-field aliasing and
//! `continue_final_message`.

use std::path::Path;

use archon_core::{Error, Result};
use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, ErrorKind, State, Value as JValue};
use serde_json::{Map, Value};

use crate::pyjson::{self, DumpOptions};

/// One rendering request (HF `apply_chat_template` arguments).
#[derive(Clone, Debug, Default)]
pub struct RenderOptions {
    /// JSON tool schemas (`tools=`), `None` when the request has no tools.
    pub tools: Option<Value>,
    pub documents: Option<Value>,
    pub add_generation_prompt: bool,
    /// Render the final message open-ended so generation continues it
    /// (prefill); mutually exclusive with `add_generation_prompt`.
    pub continue_final_message: bool,
    /// Extra template variables (e.g. `add_vision_id`, `enable_thinking`);
    /// they override the special tokens of the same name.
    pub kwargs: Map<String, Value>,
}

/// A compiled chat template plus the tokenizer's special-tokens map.
#[derive(Debug)]
pub struct ChatTemplate {
    env: Environment<'static>,
    /// Template names in the environment (`default`, `tool_use`, ...).
    names: Vec<String>,
    special: Map<String, Value>,
}

const TAG: &str = "CONTINUE_FINAL_MESSAGE_TAG ";

impl ChatTemplate {
    /// A single (default) template from source.
    pub fn from_source(source: impl Into<String>) -> Result<Self> {
        Self::from_named(vec![("default".into(), source.into())])
    }

    /// Named templates (HF's list form `[{name, template}]`).
    pub fn from_named(templates: Vec<(String, String)>) -> Result<Self> {
        Self::from_named_in(environment(), templates)
    }

    /// As [`Self::from_named`] in a caller-provided environment: start from
    /// [`environment`] to add globals/filters a family's template needs.
    pub fn from_named_in(mut env: Environment<'static>, templates: Vec<(String, String)>) -> Result<Self> {
        let mut names = vec![];
        for (name, src) in templates {
            env.add_template_owned(name.clone(), src).map_err(|e| template_error("compile", &e))?;
            names.push(name);
        }
        if !names.iter().any(|n| n == "default") {
            return Err(Error::config(format!("chat templates {names:?} have no default")));
        }
        Ok(Self { env, names, special: Map::new() })
    }

    /// Load from an HF checkpoint/processor directory: `chat_template.jinja`,
    /// else `chat_template.json`, else `tokenizer_config.json` `chat_template`.
    /// Special tokens come from `tokenizer_config.json` when present.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_dir_in(environment(), dir)
    }

    /// As [`Self::from_dir`] in a caller-provided environment (see [`Self::from_named_in`]).
    pub fn from_dir_in(env: Environment<'static>, dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let tok_config = read_json_opt(&dir.join("tokenizer_config.json"))?;
        let jinja = dir.join("chat_template.jinja");
        let templates = if jinja.exists() {
            vec![("default".into(), read(&jinja)?)]
        } else if let Some(v) = read_json_opt(&dir.join("chat_template.json"))? {
            parse_templates(&v["chat_template"])?
        } else if let Some(v) = tok_config.as_ref().filter(|c| c.get("chat_template").is_some()) {
            parse_templates(&v["chat_template"])?
        } else {
            return Err(Error::config(format!("{}: no chat template", dir.display())));
        };
        let mut t = Self::from_named_in(env, templates)?;
        if let Some(c) = &tok_config {
            t.special = special_tokens_map(c);
        }
        Ok(t)
    }

    /// HF `special_tokens_map` (`bos_token`, `eos_token`, ...) exposed to the template.
    pub fn special_tokens(&self) -> &Map<String, Value> {
        &self.special
    }

    pub fn set_special_tokens(&mut self, special: Map<String, Value>) {
        self.special = special;
    }

    /// Render `messages` (a JSON array of HF-style message dicts).
    pub fn render(&self, messages: &Value, opts: &RenderOptions) -> Result<String> {
        let Some(list) = messages.as_array() else { return Err(Error::invalid("chat messages must be an array")) };
        let mut chat: Vec<Value> = list.iter().map(alias_reasoning).collect::<Result<_>>()?;
        if opts.continue_final_message && opts.add_generation_prompt {
            return Err(Error::invalid("continue_final_message and add_generation_prompt are exclusive"));
        }
        let final_text = if opts.continue_final_message { Some(tag_final_message(&mut chat)?) } else { None };

        let name = match (&opts.tools, self.names.iter().any(|n| n == "tool_use")) {
            (Some(_), true) => "tool_use",
            _ => "default",
        };
        let mut ctx = self.special.clone();
        ctx.insert("messages".into(), Value::Array(chat));
        ctx.insert("tools".into(), opts.tools.clone().unwrap_or(Value::Null));
        ctx.insert("documents".into(), opts.documents.clone().unwrap_or(Value::Null));
        ctx.insert("add_generation_prompt".into(), Value::Bool(opts.add_generation_prompt));
        for (k, v) in &opts.kwargs {
            ctx.insert(k.clone(), v.clone());
        }
        let tmpl = self.env.get_template(name).map_err(|e| template_error("load", &e))?;
        let mut out = tmpl.render(JValue::from(Serde(&ctx))).map_err(|e| template_error("render", &e))?;

        if let Some(final_text) = final_text {
            let tag = TAG.trim();
            let (Some(loc), true) = (out.rfind(tag), out.contains(final_text.trim())) else {
                return Err(Error::invalid("continue_final_message: final message not found in the rendered chat"));
            };
            if out[loc..].starts_with(TAG) {
                out.truncate(loc);
            } else {
                out.truncate(out[..loc].trim_end().len());
            }
        }
        Ok(out)
    }
}

/// The HF/Jinja2-compatible environment shared by every template.
pub fn environment() -> Environment<'static> {
    let mut env = Environment::new();
    env.set_syntax(
        minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .expect("static syntax"),
    );
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.set_formatter(py_formatter);
    env.add_filter("tojson", tojson);
    env.add_function("raise_exception", raise_exception);
    env.add_function("strftime_now", strftime_now);
    env
}

/// `{{ value }}` renders like Python `str(value)`; strings pass through.
fn py_formatter(out: &mut minijinja::Output, state: &mut State, value: &JValue) -> Result<(), minijinja::Error> {
    use minijinja::value::ValueKind;
    match value.kind() {
        ValueKind::None | ValueKind::Bool | ValueKind::Number | ValueKind::Seq | ValueKind::Map => {
            let json = to_json(value)?;
            out.write_str(&pyjson::py_str(&json)).map_err(|_| minijinja::Error::new(ErrorKind::WriteFailure, "write"))
        }
        _ => minijinja::escape_formatter(out, state, value),
    }
}

fn to_json(v: &JValue) -> Result<Value, minijinja::Error> {
    serde_json::to_value(v)
        .map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, format!("not JSON data: {e}")))
}

/// HF's `tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`.
fn tojson(value: JValue, kwargs: Kwargs) -> Result<JValue, minijinja::Error> {
    let indent = match kwargs.get::<Option<JValue>>("indent")? {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => match (v.as_i64(), v.as_str()) {
            (Some(n), _) => Some(" ".repeat(n.max(0) as usize)),
            (_, Some(s)) => Some(s.to_string()),
            _ => return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "tojson indent must be int or str")),
        },
    };
    let separators = match kwargs.get::<Option<Vec<String>>>("separators")? {
        None => None,
        Some(s) if s.len() == 2 => Some((s[0].clone(), s[1].clone())),
        Some(_) => return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "tojson separators must be a pair")),
    };
    let opts = DumpOptions {
        ensure_ascii: kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false),
        indent,
        separators,
        sort_keys: kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false),
    };
    kwargs.assert_all_used()?;
    Ok(JValue::from_safe_string(pyjson::dumps(&to_json(&value)?, &opts)))
}

fn raise_exception(msg: String) -> Result<JValue, minijinja::Error> {
    Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
}

/// `datetime.now().strftime(fmt)` in local time.
fn strftime_now(fmt: String) -> Result<String, minijinja::Error> {
    let err = |m: &str| minijinja::Error::new(ErrorKind::InvalidOperation, format!("strftime_now: {m}"));
    let cfmt = std::ffi::CString::new(fmt).map_err(|_| err("NUL in format"))?;
    // SAFETY: `localtime_r` fills `tm` from a valid `time_t`; `strftime` writes at most
    // `buf.len()` bytes and returns the count written (0 on overflow).
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&now, &mut tm).is_null() {
            return Err(err("localtime_r failed"));
        }
        let mut buf = vec![0u8; 512];
        let n = libc::strftime(buf.as_mut_ptr().cast(), buf.len(), cfmt.as_ptr(), &tm);
        buf.truncate(n);
        String::from_utf8(buf).map_err(|_| err("non-UTF-8 output"))
    }
}

/// HF `_alias_reasoning_fields`: `{"thinking": r, **message, "reasoning_content": r}`.
fn alias_reasoning(message: &Value) -> Result<Value> {
    let Some(m) = message.as_object() else {
        return Err(Error::invalid(format!("chat message is not a dict: {message}")));
    };
    let reasoning =
        ["reasoning_content", "thinking", "reasoning"].iter().find_map(|k| m.get(*k).filter(|v| !v.is_null()));
    let Some(r) = reasoning.cloned() else { return Ok(message.clone()) };
    let mut out = Map::new();
    out.insert("thinking".into(), r.clone());
    for (k, v) in m {
        out.insert(k.clone(), v.clone());
    }
    out.insert("reasoning_content".into(), r);
    Ok(Value::Object(out))
}

/// Append the continuation tag to the final message's text; returns that text.
fn tag_final_message(chat: &mut [Value]) -> Result<String> {
    let err = || Error::invalid("continue_final_message: the final message has no text content");
    let content = chat.last_mut().and_then(|m| m.get_mut("content")).ok_or_else(err)?;
    let text = match content {
        Value::String(s) => s,
        Value::Array(blocks) => {
            let block =
                blocks.iter_mut().rev().find(|b| b.get("text").is_some_and(Value::is_string)).ok_or_else(err)?;
            match block.get_mut("text") {
                Some(Value::String(s)) => s,
                _ => return Err(err()),
            }
        }
        _ => return Err(err()),
    };
    let original = text.clone();
    text.push_str(TAG);
    Ok(original)
}

fn special_tokens_map(config: &Value) -> Map<String, Value> {
    let mut out = Map::new();
    for key in ["bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"] {
        let tok = match config.get(key) {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Object(o)) => match o.get("content") {
                Some(Value::String(s)) => s.clone(),
                _ => continue,
            },
            _ => continue,
        };
        out.insert(key.into(), Value::String(tok));
    }
    if let Some(extra) = config.get("additional_special_tokens").filter(|v| v.is_array()) {
        out.insert("additional_special_tokens".into(), extra.clone());
    }
    out
}

fn parse_templates(v: &Value) -> Result<Vec<(String, String)>> {
    match v {
        Value::String(s) => Ok(vec![("default".into(), s.clone())]),
        Value::Array(list) => list
            .iter()
            .map(|t| match (t.get("name").and_then(Value::as_str), t.get("template").and_then(Value::as_str)) {
                (Some(n), Some(s)) => Ok((n.to_string(), s.to_string())),
                _ => Err(Error::config(format!("named chat template entry {t}"))),
            })
            .collect(),
        other => Err(Error::config(format!("chat_template must be a string or list, got {other}"))),
    }
}

fn template_error(what: &str, e: &minijinja::Error) -> Error {
    let mut msg = format!("chat template {what}: {e}");
    let mut src = std::error::Error::source(e);
    while let Some(s) = src {
        msg.push_str(&format!(": {s}"));
        src = s.source();
    }
    Error::invalid(msg)
}

fn read(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).map_err(|e| Error::config(format!("{}: {e}", path.display())))
}

fn read_json_opt(path: &Path) -> Result<Option<Value>> {
    if !path.exists() {
        return Ok(None);
    }
    Ok(Some(serde_json::from_str(&read(path)?)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn render(src: &str, ctx: Value) -> String {
        let t = ChatTemplate::from_source(src).unwrap();
        let opts = RenderOptions { kwargs: ctx.as_object().unwrap().clone(), ..Default::default() };
        t.render(&json!([]), &opts).unwrap()
    }

    #[test]
    fn python_semantics() {
        assert_eq!(
            render("{{ x }}|{{ y }}|{{ z }}|{{ l }}", json!({"x": null, "y": true, "z": 1.0, "l": ["a", 2]})),
            "None|True|1.0|['a', 2]"
        );
        assert_eq!(
            render("{{ d | tojson }}", json!({"d": {"b": "<é>", "a": [1.5, null]}})),
            r#"{"b": "<é>", "a": [1.5, null]}"#
        );
        assert_eq!(
            render("{{ d | tojson(indent=2, sort_keys=true) }}", json!({"d": {"b": 1, "a": 2}})),
            "{\n  \"a\": 2,\n  \"b\": 1\n}"
        );
        assert_eq!(
            render("{{ s.startswith('ab') }} {{ s.split('b') }} {{ s.strip('a') }}", json!({"s": "abc"})),
            "True ['a', 'c'] bc"
        );
        assert_eq!(
            render("{% for x in [1,2,3] %}{% if x == 2 %}{% continue %}{% endif %}{{ x }}{% endfor %}", json!({})),
            "13"
        );
        assert_eq!(
            render(
                "{% set ns = namespace(n=0) %}{% for x in [1,2] %}{% set ns.n = ns.n + x %}{% endfor %}{{ ns.n }}",
                json!({})
            ),
            "3"
        );
        assert_eq!(render("  {% if true %}\n  a\n  {% endif %}\n", json!({})), "  a\n");
        assert!(
            ChatTemplate::from_source("{{ raise_exception('bad') }}")
                .unwrap()
                .render(&json!([]), &RenderOptions::default())
                .is_err()
        );
        assert_eq!(render("{{ strftime_now('%Y') | length }}", json!({})), "4");
    }

    #[test]
    fn reasoning_alias_and_continue() {
        let t = ChatTemplate::from_source(
            "{% for m in messages %}<{{ m.role }}>{{ m.reasoning_content }}|{{ m.content }}</{{ m.role }}>\n{% endfor %}",
        )
        .unwrap();
        let msgs =
            json!([{"role": "user", "content": "hi"}, {"role": "assistant", "thinking": "hmm", "content": "Sure"}]);
        let opts = RenderOptions { continue_final_message: true, ..Default::default() };
        assert_eq!(t.render(&msgs, &opts).unwrap(), "<user>|hi</user>\n<assistant>hmm|Sure");
    }
}
