mod common;

use common::*;
use serde_json::{Value, json};

fn image_message() -> Value {
    json!({
        "model": "tiny",
        "max_tokens": 10,
        "system": [{"type": "text", "text": "be brief"}],
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(&png(40, 36, 1))}},
            {"type": "text", "text": "what is this?"},
        ]}],
        "temperature": 0,
    })
}

fn text_message(extra: Value) -> Value {
    merged(json!({"model": "tiny", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}), extra)
}

async fn count(s: &Server, body: &Value) -> u64 {
    let (status, r) = s.post("/v1/messages/count_tokens", body).await;
    assert_eq!(status, 200, "{r}");
    r["input_tokens"].as_u64().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn messages_serve_what_chat_completions_serves() {
    let s = start().await;
    let body = image_message();
    let (status, r) = s.post("/v1/messages", &body).await;
    assert_eq!(status, 200, "{r}");
    assert!(r["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!((&r["type"], &r["role"], &r["model"]), (&json!("message"), &json!("assistant"), &json!("tiny")));
    assert_eq!((&r["stop_reason"], &r["stop_sequence"]), (&json!("max_tokens"), &Value::Null));
    assert_eq!(r["usage"]["output_tokens"], json!(10));
    let content = r["content"].as_array().unwrap();
    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["type"], "text");

    let (_, o) = s.post("/v1/chat/completions", &image_chat(json!({"max_tokens": 10, "ignore_eos": false}))).await;
    assert_eq!(json!(count(&s, &body).await), o["usage"]["prompt_tokens"]);
    assert_eq!(r["usage"]["input_tokens"], o["usage"]["prompt_tokens"]);
    assert_eq!(content[0]["text"], o["choices"][0]["message"]["content"]);
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streams_follow_the_message_event_grammar() {
    let s = start().await;
    let body = image_message();
    let (_, r) = s.post("/v1/messages", &body).await;
    let text = r["content"][0]["text"].as_str().unwrap();
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let events = s.stream("/v1/messages", &streamed).await;
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_deref().unwrap()).collect();
    assert_eq!(names[..2], ["message_start", "content_block_start"]);
    assert_eq!(names[names.len() - 3..], ["content_block_stop", "message_delta", "message_stop"]);
    assert!(names[2..names.len() - 3].iter().all(|&n| n == "content_block_delta"), "{names:?}");
    let mut streamed_text = String::new();
    for (name, data) in &events {
        let v: Value = serde_json::from_str(data).unwrap();
        assert_eq!(v["type"], name.as_deref().unwrap());
        match name.as_deref().unwrap() {
            "message_start" => {
                let m = &v["message"];
                assert!(m["id"].as_str().unwrap().starts_with("msg_"));
                assert_eq!((&m["content"], &m["stop_reason"]), (&json!([]), &Value::Null));
                assert_eq!(m["usage"], json!({"input_tokens": r["usage"]["input_tokens"], "output_tokens": 0}));
            }
            "content_block_start" => {
                assert_eq!(v["index"], 0);
                assert_eq!(v["content_block"], json!({"type": "text", "text": ""}));
            }
            "content_block_delta" => {
                assert_eq!((&v["index"], &v["delta"]["type"]), (&json!(0), &json!("text_delta")));
                streamed_text.push_str(v["delta"]["text"].as_str().unwrap());
            }
            "content_block_stop" => assert_eq!(v["index"], 0),
            "message_delta" => {
                assert_eq!(v["delta"], json!({"stop_reason": "max_tokens", "stop_sequence": null}));
                assert_eq!(v["usage"]["output_tokens"], json!(10));
            }
            _ => {}
        }
    }
    assert_eq!(streamed_text, text);
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_tokens_is_required_except_for_counting() {
    let s = start().await;
    let body = json!({"messages": [{"role": "user", "content": "hi"}]});
    let (status, r) = s.post("/v1/messages", &body).await;
    assert_anthropic_error(status, &r, 400, "invalid_request_error", "`max_tokens` is required");
    assert_eq!(count(&s, &body).await, s.prompt_len(&text_messages()) as u64);
    let (status, r) = s.post("/v1/messages", &text_message(json!({"max_tokens": 0}))).await;
    assert_anthropic_error(status, &r, 400, "invalid_request_error", "max_tokens must be at least 1");
    let (status, r) = s.post("/v1/messages", &text_message(json!({"max_tokens": 100000}))).await;
    assert_anthropic_error(status, &r, 400, "invalid_request_error", "exceeds the model length");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn system_prompts_are_text_or_text_blocks() {
    let s = start().await;
    let text = count(&s, &text_message(json!({"system": "a\n\nb"}))).await;
    let blocks =
        count(&s, &text_message(json!({"system": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]})))
            .await;
    let none = count(&s, &text_message(json!({}))).await;
    assert_eq!(text, blocks);
    assert!(text > none);
    let cases = [
        (json!({"system": [{"type": "image"}]}), "system block type Some(\"image\")"),
        (json!({"system": [{"type": "text"}]}), "system text block without `text`"),
    ];
    for (extra, needle) in cases {
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            let (status, r) = s.post(path, &text_message(extra.clone())).await;
            assert_anthropic_error(status, &r, 400, "invalid_request_error", needle);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tools_render_as_function_schemas() {
    let s = start().await;
    let tools = json!([{"name": "f", "description": "d", "input_schema": {"type": "object"}}]);
    let custom = json!([{"type": "custom", "name": "f", "description": "d", "input_schema": {"type": "object"}}]);
    let with_tools = count(&s, &text_message(json!({"tools": tools}))).await;
    assert_eq!(count(&s, &text_message(json!({"tools": custom}))).await, with_tools);
    assert_eq!(count(&s, &text_message(json!({"tools": []}))).await, count(&s, &text_message(json!({}))).await);
    let schemas =
        json!([{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]);
    let (_, t) = s.post("/tokenize", &json!({"messages": text_messages(), "tools": schemas})).await;
    assert_eq!(json!(with_tools), t["count"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unsupported_requests_fail_closed_as_anthropic_errors() {
    let s = start().await;
    let cases = [
        (json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}), "unsupported: server tool"),
        (json!({"tools": [{"input_schema": {}}]}), "tools[0] without `name`"),
        (json!({"tools": [{"name": "f"}]}), "tools[0] without `input_schema`"),
        (json!({"tool_choice": {"type": "any"}}), "unsupported: tool_choice Some(\"any\")"),
        (json!({"tool_choice": {"type": "tool", "name": "f"}}), "unsupported: tool_choice"),
        (json!({"tool_choice": "auto"}), "unsupported: tool_choice None"),
        (json!({"mcp_servers": [{"url": "x"}]}), "unsupported: mcp_servers"),
        (json!({"messages": []}), "`messages` must not be empty"),
        (json!({"messages": [{"role": "user", "content": [{"type": "document", "source": {}}]}]}), "document blocks"),
        (json!({"top_p": 0}), "sampling: top_p 0"),
        (json!({"temperature": -1}), "sampling: temperature -1"),
    ];
    for (extra, needle) in cases {
        let (status, r) = s.post("/v1/messages", &text_message(extra.clone())).await;
        assert_anthropic_error(status, &r, 400, "invalid_request_error", needle);
    }
    for neutral in [
        json!({"tool_choice": {"type": "auto"}}),
        json!({"tool_choice": {"type": "none"}}),
        json!({"mcp_servers": []}),
        json!({"top_k": -1}),
    ] {
        let (status, r) = s.post("/v1/messages", &text_message(neutral.clone())).await;
        assert_eq!(status, 200, "{neutral}: {r}");
    }
    let r = s
        .http
        .post(format!("{}/v1/messages", s.url))
        .body("{")
        .header("content-type", "application/json")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);
    let body: Value = r.json().await.unwrap();
    assert_anthropic_error(400, &body, 400, "invalid_request_error", "request body: ");
    let (status, r) = s.post("/v1/messages/count_tokens", &json!({"max_tokens": 1})).await;
    assert_anthropic_error(status, &r, 400, "invalid_request_error", "request body: ");
    s.wait_idle().await;
}
