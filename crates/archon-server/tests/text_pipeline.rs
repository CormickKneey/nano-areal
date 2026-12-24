mod common;

use std::sync::Arc;

use archon_engine::EngineConfig;
use archon_models::ProcessorOptions;
use common::*;
use serde_json::{Value, json};

const TOOL: &str = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}\n</tool_call>";

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}])
}

fn anthropic_tools() -> Value {
    json!([{"name": "f", "input_schema": {"type": "object"}}])
}

fn chat(extra: Value) -> Value {
    text_chat(merged(json!({"return_token_ids": true}), extra))
}

fn message(extra: Value) -> Value {
    merged(json!({"max_tokens": 12, "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}), extra)
}

fn im_end() -> u32 {
    let processor = archon_models::load_processor(tiny(), &ProcessorOptions::default()).unwrap();
    let ids = processor.chat().tokenizer().encode("<|im_end|>").unwrap();
    assert_eq!(ids.len(), 1);
    ids[0]
}

fn long() -> Launch {
    let engine = EngineConfig { num_blocks: Some(512), extra_eos: vec![im_end()], ..engine_config() };
    Launch { engine, ..Launch::default() }
}

async fn start_long() -> Server {
    long().start().await
}

fn eos(s: &Server) -> u32 {
    assert_eq!(s.state.engine.info().eos, [im_end()]);
    im_end()
}

async fn scripted_chat(s: &Server, body: &Value, steps: &[Step]) -> (u16, Value) {
    let (_, t) = s.post("/tokenize", &json!({"messages": body["messages"], "tools": body.get("tools")})).await;
    s.script_after(t["count"].as_u64().unwrap() as usize, steps);
    if body["stream"] == json!(true) {
        let f = fold_openai_stream(&s.stream("/v1/chat/completions", body).await, 1);
        let message = json!({"content": f.content[0], "tool_calls": f.tool_calls[0]});
        let choice = json!({"message": message, "finish_reason": f.finish[0], "stop_reason": f.stop_reason[0], "token_ids": f.tokens[0]});
        return (200, json!({"choices": [choice]}));
    }
    s.post("/v1/chat/completions", body).await
}

async fn scripted_message(s: &Server, body: &Value, steps: &[Step]) -> (u16, Value) {
    let (_, c) = s.post("/v1/messages/count_tokens", body).await;
    s.script_after(c["input_tokens"].as_u64().unwrap() as usize, steps);
    s.post("/v1/messages", body).await
}

async fn scripted_message_events(s: &Server, body: &Value, steps: &[Step]) -> Events {
    let (_, c) = s.post("/v1/messages/count_tokens", body).await;
    s.script_after(c["input_tokens"].as_u64().unwrap() as usize, steps);
    s.stream("/v1/messages", &merged(body.clone(), json!({"stream": true}))).await
}

fn script(s: &Server, text: &str, tail: &[u32]) -> Vec<Step> {
    emit(&[s.encode(text), tail.to_vec()].concat())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn eos_ends_a_choice_without_showing_it() {
    let s = start_long().await;
    let eos = eos(&s);
    let steps = script(&s, "ab", &[eos]);
    for stream in [false, true] {
        let (status, r) = scripted_chat(&s, &chat(json!({"stream": stream})), &steps).await;
        assert_eq!(status, 200, "{r}");
        let c = &r["choices"][0];
        assert_eq!(ids(&c["token_ids"]), [s.encode("ab"), vec![eos]].concat());
        assert_eq!(c["message"]["content"], "ab");
        assert_eq!((&c["finish_reason"], &c["stop_reason"]), (&json!("stop"), &Value::Null));
    }
    let (_, r) = scripted_chat(&s, &chat(json!({})), &steps).await;
    assert_eq!(r["usage"]["completion_tokens"], 3);
    let (_, m) = scripted_message(&s, &message(json!({})), &steps).await;
    assert_eq!(m["content"], json!([{"type": "text", "text": "ab"}]));
    assert_eq!((&m["stop_reason"], &m["stop_sequence"]), (&json!("end_turn"), &Value::Null));
    assert_eq!(m["usage"]["output_tokens"], 3);
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ignore_eos_and_min_tokens_keep_generating() {
    let s = start_long().await;
    let eos = eos(&s);
    let a = s.encode("a")[0];
    let (_, r) = scripted_chat(&s, &chat(json!({"ignore_eos": true, "max_tokens": 3})), &emit(&[a, eos, a])).await;
    let c = &r["choices"][0];
    assert_eq!(ids(&c["token_ids"]), [a, eos, a]);
    assert_eq!((&c["message"]["content"], &c["finish_reason"]), (&json!("aa"), &json!("length")));
    let (_, r) = scripted_chat(&s, &chat(json!({"min_tokens": 2, "max_tokens": 6})), &emit(&[eos, eos, eos, a])).await;
    let got = ids(&r["choices"][0]["token_ids"]);
    assert_eq!(got.len(), 3, "{got:?}");
    assert!(got[..2].iter().all(|&t| t != eos) && got[2] == eos, "{got:?}");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stop_token_ids_end_with_the_token_as_stop_reason() {
    let s = start_long().await;
    let abc = s.encode("abc");
    for stream in [false, true] {
        for (include, content) in [(false, "a"), (true, "ab")] {
            let body =
                chat(json!({"stop_token_ids": [abc[1]], "include_stop_str_in_output": include, "stream": stream}));
            let (_, r) = scripted_chat(&s, &body, &emit(&abc)).await;
            let c = &r["choices"][0];
            assert_eq!(ids(&c["token_ids"]), abc[..2]);
            assert_eq!(c["message"]["content"], content, "{body}");
            assert_eq!((&c["finish_reason"], &c["stop_reason"]), (&json!("stop"), &json!(abc[1])));
        }
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stop_strings_truncate_at_the_earliest_match() {
    let s = start_long().await;
    let steps = script(&s, "hello world!", &[]);
    let cases = [
        (json!({"stop": "wor"}), "hello ", "wor", 9),
        (json!({"stop": ["xyz", "lo w", "wor"]}), "hel", "lo w", 7),
        (json!({"stop": "wor", "include_stop_str_in_output": true}), "hello wor", "wor", 9),
        (json!({"stop": "h"}), "", "h", 1),
    ];
    for (extra, content, reason, tokens) in cases {
        for stream in [false, true] {
            let body = chat(merged(json!({"max_tokens": 12, "stream": stream}), extra.clone()));
            let (_, r) = scripted_chat(&s, &body, &steps).await;
            let c = &r["choices"][0];
            assert_eq!(c["message"]["content"], content, "{body}");
            assert_eq!((&c["finish_reason"], &c["stop_reason"]), (&json!("stop"), &json!(reason)), "{body}");
            assert_eq!(ids(&c["token_ids"]).len(), tokens, "{body}");
            if !stream {
                assert_eq!(r["usage"]["completion_tokens"], tokens);
            }
        }
    }
    let (_, m) = scripted_message(&s, &message(json!({"stop_sequences": ["wor"]})), &steps).await;
    assert_eq!(m["content"], json!([{"type": "text", "text": "hello "}]));
    assert_eq!((&m["stop_reason"], &m["stop_sequence"]), (&json!("stop_sequence"), &json!("wor")));
    let events = scripted_message_events(&s, &message(json!({"stop_sequences": ["wor"]})), &steps).await;
    let delta: Value = serde_json::from_str(&events[events.len() - 2].1).unwrap();
    assert_eq!(delta["delta"], json!({"stop_reason": "stop_sequence", "stop_sequence": "wor"}));
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn partial_stop_matches_are_released_at_the_end() {
    let s = start_long().await;
    let eos = eos(&s);
    for stream in [false, true] {
        let body = chat(json!({"stop": "world", "stream": stream}));
        let (_, r) = scripted_chat(&s, &body, &script(&s, "hello wor", &[eos])).await;
        let c = &r["choices"][0];
        assert_eq!(c["message"]["content"], "hello wor");
        assert_eq!((&c["finish_reason"], &c["stop_reason"]), (&json!("stop"), &Value::Null));
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn special_tokens_are_skipped_unless_requested() {
    let s = start_long().await;
    let im_start = s.encode("<|im_start|>");
    assert_eq!(im_start.len(), 1);
    let steps = emit(&[s.encode("a"), im_start, s.encode("b")].concat());
    for (skip, content) in [(None, "ab"), (Some(true), "ab"), (Some(false), "a<|im_start|>b")] {
        let body = chat(json!({"max_tokens": 3, "ignore_eos": true, "skip_special_tokens": skip}));
        let (_, r) = scripted_chat(&s, &body, &steps).await;
        assert_eq!(r["choices"][0]["message"]["content"], content, "{skip:?}");
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn offered_tools_turn_tool_call_markup_into_calls() {
    let s = start_long().await;
    let eos = eos(&s);
    let steps = script(&s, &format!("pre{TOOL}"), &[eos]);
    for stream in [false, true] {
        let (_, r) =
            scripted_chat(&s, &chat(json!({"tools": tools(), "max_tokens": 200, "stream": stream})), &steps).await;
        let c = &r["choices"][0];
        assert_eq!(c["message"]["content"], "pre", "stream {stream}");
        let calls = c["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(calls[0]["type"], "function");
        assert_eq!(calls[0]["function"], json!({"name": "f", "arguments": "{\"x\":1}"}));
        if stream {
            assert_eq!(calls[0]["index"], 0);
        }
        assert_eq!((&c["finish_reason"], &c["stop_reason"]), (&json!("tool_calls"), &Value::Null));
    }
    let (_, r) =
        scripted_chat(&s, &chat(json!({"tools": tools(), "max_tokens": 200, "tool_choice": "auto"})), &steps).await;
    assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
    let two = script(&s, &format!("{TOOL}\n{}", TOOL.replace("\"f\"", "\"g\"")), &[eos]);
    let (_, r) = scripted_chat(&s, &chat(json!({"tools": tools(), "max_tokens": 200})), &two).await;
    let m = &r["choices"][0]["message"];
    assert!(m["content"].is_null(), "{m}");
    let names: Vec<&str> =
        m["tool_calls"].as_array().unwrap().iter().map(|c| c["function"]["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["f", "g"]);
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tool_markup_stays_text_without_tools_or_with_tool_choice_none() {
    let s = start_long().await;
    let eos = eos(&s);
    let text = format!("pre{TOOL}");
    let steps = script(&s, &text, &[eos]);
    let malformed = script(&s, "pre<tool_call>\n{not json}\n</tool_call>", &[eos]);
    let cases = [
        (chat(json!({"max_tokens": 200})), &steps, text.clone()),
        (chat(json!({"max_tokens": 200, "tools": tools(), "tool_choice": "none"})), &steps, text.clone()),
        (
            chat(json!({"max_tokens": 200, "tools": tools()})),
            &malformed,
            "pre<tool_call>\n{not json}\n</tool_call>".into(),
        ),
    ];
    for (body, steps, content) in cases {
        let (_, r) = scripted_chat(&s, &body, steps).await;
        let c = &r["choices"][0];
        assert_eq!(c["message"]["content"], json!(content), "{body}");
        assert!(c["message"].get("tool_calls").is_none(), "{c}");
        assert_eq!(c["finish_reason"], "stop");
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn anthropic_tool_calls_become_tool_use_blocks() {
    let s = start_long().await;
    let eos = eos(&s);
    let body = message(json!({"tools": anthropic_tools(), "max_tokens": 200}));
    let (_, m) = scripted_message(&s, &body, &script(&s, &format!("pre{TOOL}"), &[eos])).await;
    let content = m["content"].as_array().unwrap();
    assert_eq!(content[0], json!({"type": "text", "text": "pre"}));
    assert_eq!((&content[1]["type"], &content[1]["name"]), (&json!("tool_use"), &json!("f")));
    assert!(content[1]["id"].as_str().unwrap().starts_with("toolu_"));
    assert_eq!(content[1]["input"], json!({"x": 1}));
    assert_eq!((&m["stop_reason"], &m["stop_sequence"]), (&json!("tool_use"), &Value::Null));

    let listed = TOOL.replace("{\"x\": 1}", "[1, 2]");
    let (_, m) = scripted_message(&s, &body, &script(&s, &format!("\n{listed}"), &[eos])).await;
    assert_eq!(m["content"].as_array().unwrap().len(), 1, "{m}");
    assert_eq!(m["content"][0]["input"], json!({"arguments": [1, 2]}));

    let stringly = TOOL.replace("{\"x\": 1}", "\"{\\\"x\\\": 1}\"");
    let (_, m) = scripted_message(&s, &body, &script(&s, &stringly, &[eos])).await;
    assert_eq!(m["content"][0]["input"], json!({"x": 1}));

    let none = message(json!({"tools": anthropic_tools(), "tool_choice": {"type": "none"}, "max_tokens": 200}));
    let (_, m) = scripted_message(&s, &none, &script(&s, TOOL, &[eos])).await;
    assert_eq!(m["content"], json!([{"type": "text", "text": TOOL}]));
    assert_eq!(m["stop_reason"], "end_turn");
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn anthropic_streams_tool_use_as_input_json_blocks() {
    let s = start_long().await;
    let eos = eos(&s);
    let body = message(json!({"tools": anthropic_tools(), "max_tokens": 200}));
    let events = scripted_message_events(&s, &body, &script(&s, &format!("pre{TOOL}"), &[eos])).await;
    let parsed: Vec<(String, Value)> =
        events.iter().map(|(n, d)| (n.clone().unwrap(), serde_json::from_str(d).unwrap())).collect();
    let names: Vec<&str> = parsed.iter().map(|(n, _)| n.as_str()).collect();
    let text: String = parsed
        .iter()
        .filter(|(n, v)| n == "content_block_delta" && v["delta"]["type"] == "text_delta")
        .map(|(_, v)| v["delta"]["text"].as_str().unwrap())
        .collect();
    assert_eq!(text, "pre");
    let tail = &names[names.len() - 6..];
    assert_eq!(
        tail,
        [
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    let start = &parsed[parsed.len() - 5].1;
    assert_eq!(start["index"], 1);
    assert_eq!((&start["content_block"]["type"], &start["content_block"]["input"]), (&json!("tool_use"), &json!({})));
    let delta = &parsed[parsed.len() - 4].1;
    assert_eq!(delta["delta"], json!({"type": "input_json_delta", "partial_json": "{\"x\":1}"}));
    assert_eq!(parsed[parsed.len() - 2].1["delta"]["stop_reason"], "tool_use");

    let events = scripted_message_events(&s, &body, &script(&s, &format!("\n{TOOL}"), &[eos])).await;
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_deref().unwrap()).collect();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    let start: Value = serde_json::from_str(&events[1].1).unwrap();
    assert_eq!((&start["index"], &start["content_block"]["type"]), (&json!(0), &json!("tool_use")));

    let events = scripted_message_events(&s, &message(json!({})), &script(&s, " ", &[eos])).await;
    let text: String = events
        .iter()
        .filter(|(n, _)| n.as_deref() == Some("content_block_delta"))
        .map(|(_, d)| serde_json::from_str::<Value>(d).unwrap()["delta"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(text, " ");
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_errors_fail_closed_and_are_not_recorded() {
    let sink = Arc::new(Recorder::default());
    let s = Launch { sink: Some(sink.clone()), ..long() }.start().await;
    let a = s.encode("a")[0];
    let poisoned = [Step::Emit(a), Step::Poison];
    let (status, r) = scripted_chat(&s, &chat(json!({})), &poisoned).await;
    assert_openai_error(status, &r, 400, "NaN logits");

    let (_, t) = s.post("/tokenize", &json!({"messages": text_messages()})).await;
    s.script_after(t["count"].as_u64().unwrap() as usize, &poisoned);
    let events = s.stream("/v1/chat/completions", &chat(json!({"stream": true}))).await;
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let error: Value = serde_json::from_str(&events[events.len() - 2].1).unwrap();
    assert!(error["error"]["message"].as_str().unwrap().contains("NaN logits"), "{error}");
    for (_, data) in &events[..events.len() - 2] {
        let c: Value = serde_json::from_str(data).unwrap();
        assert!(c["choices"][0]["finish_reason"].is_null(), "{c}");
    }

    let (status, m) = scripted_message(&s, &message(json!({})), &poisoned).await;
    assert_anthropic_error(status, &m, 400, "invalid_request_error", "NaN logits");
    let events = scripted_message_events(&s, &message(json!({})), &poisoned).await;
    let (name, data) = events.last().unwrap();
    assert_eq!(name.as_deref(), Some("error"));
    let error: Value = serde_json::from_str(data).unwrap();
    assert_eq!(error["type"], "error");
    assert!(error["error"]["message"].as_str().unwrap().contains("NaN logits"), "{error}");
    assert!(!events.iter().any(|(n, _)| n.as_deref() == Some("message_stop")));

    s.wait_idle().await;
    assert!(sink.take().is_empty());
}
