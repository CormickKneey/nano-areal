mod common;

use archon_core::Media;
use archon_engine::{MediaItem, Request, SamplingParams};
use archon_server::openai::MAX_N;
use archon_tokenizer::RenderOptions;
use common::*;
use serde_json::{Value, json};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chat_serves_exactly_what_the_engine_generates() {
    let s = start().await;
    let (status, r) = s
        .post(
            "/v1/chat/completions",
            &image_chat(json!({"return_token_ids": true, "logprobs": true, "top_logprobs": 3})),
        )
        .await;
    assert_eq!(status, 200, "{r}");

    let image = archon_media::decode_image(&png(40, 36, 1)).unwrap();
    let messages = json!([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "what is this?"}]},
    ]);
    let render = RenderOptions { add_generation_prompt: true, ..Default::default() };
    let prompt = s.state.processor.prepare(&messages, &render, &[Media::Image(image)]).unwrap();
    assert_eq!(ids(&r["prompt_token_ids"]), prompt.ids);

    let media = prompt.media.into_iter().map(|m| MediaItem::new(m.input)).collect();
    let sampling = SamplingParams { ignore_eos: true, logprobs: 3, ..SamplingParams::greedy(12) };
    let direct = s.state.engine.submit(Request::new(prompt.ids.clone(), media, sampling)).collect().await.unwrap();
    let choice = &r["choices"][0];
    assert_eq!(choice["index"], 0);
    assert_eq!(ids(&choice["token_ids"]), direct.token_ids());
    let lp = choice["logprobs"]["content"].as_array().unwrap();
    assert_eq!(lp.len(), 12);
    let tok = s.state.processor.chat().tokenizer();
    for (e, t) in lp.iter().zip(&direct.tokens) {
        assert_eq!(e["logprob"].as_f64().unwrap() as f32, t.logprob);
        let bytes = tok.token_bytes(t.id).unwrap_or_default();
        assert_eq!(e["token"], json!(String::from_utf8_lossy(&bytes)));
        assert_eq!(e["bytes"], json!(bytes));
        let top = e["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 3);
        for (x, &(_, want)) in top.iter().zip(&t.top) {
            assert_eq!(x["logprob"].as_f64().unwrap() as f32, want);
        }
    }
    assert_eq!(choice["message"], json!({"role": "assistant", "content": s.decode(&direct.token_ids(), true)}));
    assert_eq!((&choice["finish_reason"], &choice["stop_reason"]), (&json!("length"), &Value::Null));
    assert_eq!(r["usage"]["prompt_tokens"], json!(prompt.ids.len()));
    assert_eq!(r["usage"]["completion_tokens"], json!(12));
    assert_eq!(r["usage"]["total_tokens"], json!(prompt.ids.len() + 12));
    assert_eq!(r["model"], "tiny");
    assert_eq!(r["object"], "chat.completion");
    assert!(r["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert!(r["created"].as_u64().unwrap() > 0);
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn optional_reports_are_omitted_unless_requested() {
    let s = start().await;
    let (_, r) = s.post("/v1/chat/completions", &image_chat(json!({"max_tokens": 2}))).await;
    assert!(r.get("prompt_token_ids").is_none());
    let c = &r["choices"][0];
    assert!(c.get("token_ids").is_none() && c["logprobs"].is_null(), "{c}");
    let events = s.stream("/v1/chat/completions", &image_chat(json!({"max_tokens": 2, "stream": true}))).await;
    let f = fold_openai_stream(&events, 1);
    assert!(f.usage.is_none() && f.tokens[0].is_empty());
    for (_, data) in &events[..events.len() - 1] {
        let c: Value = serde_json::from_str(data).unwrap();
        assert!(c.get("prompt_token_ids").is_none() && c["choices"][0]["logprobs"].is_null(), "{c}");
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn logprob_tokens_can_be_reported_as_ids() {
    let s = start().await;
    let body = image_chat(
        json!({"max_tokens": 3, "logprobs": true, "top_logprobs": 2, "return_tokens_as_token_ids": true, "return_token_ids": true}),
    );
    let (_, r) = s.post("/v1/chat/completions", &body).await;
    let c = &r["choices"][0];
    for (e, id) in c["logprobs"]["content"].as_array().unwrap().iter().zip(ids(&c["token_ids"])) {
        assert_eq!(e["token"], json!(format!("token_id:{id}")));
        for t in e["top_logprobs"].as_array().unwrap() {
            assert!(t["token"].as_str().unwrap().starts_with("token_id:"), "{t}");
        }
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streaming_matches_non_streaming() {
    let s = start().await;
    let body = image_chat(json!({"return_token_ids": true, "logprobs": true, "n": 2, "temperature": 0.9, "seed": 11}));
    let (_, full) = s.post("/v1/chat/completions", &body).await;
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    streamed["stream_options"] = json!({"include_usage": true});
    let events = s.stream("/v1/chat/completions", &streamed).await;
    let f = fold_openai_stream(&events, 2);
    for i in 0..2 {
        let c = &full["choices"][i];
        assert_eq!(f.content[i], c["message"]["content"].as_str().unwrap());
        assert_eq!(f.tokens[i], ids(&c["token_ids"]));
        assert_eq!(f.finish[i], c["finish_reason"]);
    }
    let mut streamed_logprobs = vec![Vec::new(); 2];
    for (_, data) in &events[..events.len() - 1] {
        let c: Value = serde_json::from_str(data).unwrap();
        for ch in c["choices"].as_array().unwrap() {
            if let Some(content) = ch["logprobs"]["content"].as_array() {
                streamed_logprobs[ch["index"].as_u64().unwrap() as usize].extend(content.iter().cloned());
            }
        }
    }
    for (i, lps) in streamed_logprobs.iter().enumerate() {
        assert_eq!(&Value::Array(lps.clone()), &full["choices"][i]["logprobs"]["content"]);
    }
    let usage = f.usage.unwrap();
    for k in ["prompt_tokens", "completion_tokens", "total_tokens"] {
        assert_eq!(usage[k], full["usage"][k]);
    }
    assert!(usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0);
    assert_eq!(full["usage"]["completion_tokens"], json!(24));
    let starts: Vec<Value> = events[..2].iter().map(|(_, d)| serde_json::from_str(d).unwrap()).collect();
    for (i, first) in starts.iter().enumerate() {
        assert_eq!(first["choices"][0]["index"], json!(i));
        assert_eq!(first["choices"][0]["delta"], json!({"role": "assistant", "content": ""}));
    }
    assert_eq!(ids(&starts[0]["prompt_token_ids"]), ids(&full["prompt_token_ids"]));
    assert!(starts[1].get("prompt_token_ids").is_none());
    let usage_chunk: Value = serde_json::from_str(&events[events.len() - 2].1).unwrap();
    assert_eq!(usage_chunk["choices"], json!([]));
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn seeded_choices_are_reproducible_and_offset_by_index() {
    let s = start().await;
    let body = image_chat(json!({"return_token_ids": true, "n": 3, "temperature": 1.0, "seed": 7}));
    let (_, a) = s.post("/v1/chat/completions", &body).await;
    let (_, b) = s.post("/v1/chat/completions", &body).await;
    let choices = |r: &Value| -> Vec<Vec<u32>> { (0..3).map(|i| ids(&r["choices"][i]["token_ids"])).collect() };
    assert_eq!(choices(&a), choices(&b));
    assert_ne!(choices(&a)[0], choices(&a)[1], "choices share a seed");
    let (_, single) = s
        .post("/v1/chat/completions", &image_chat(json!({"return_token_ids": true, "temperature": 1.0, "seed": 9})))
        .await;
    assert_eq!(ids(&single["choices"][0]["token_ids"]), choices(&a)[2]);
    let one = |seed: Value| image_chat(json!({"return_token_ids": true, "temperature": 1.0, "seed": seed}));
    let (_, negative) = s.post("/v1/chat/completions", &one(json!(-1))).await;
    let (_, max) = s.post("/v1/chat/completions", &one(json!(u64::MAX))).await;
    assert_eq!(ids(&negative["choices"][0]["token_ids"]), ids(&max["choices"][0]["token_ids"]));
    for bad in [json!(1.5), json!("7")] {
        let (status, r) = s.post("/v1/chat/completions", &one(bad.clone())).await;
        assert_openai_error(status, &r, 400, &format!("seed {bad} must be an integer"));
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn n_choices_sum_their_completion_tokens() {
    let s = start().await;
    let (_, r) = s.post("/v1/chat/completions", &image_chat(json!({"n": 3, "max_tokens": 4}))).await;
    assert_eq!(r["choices"].as_array().unwrap().len(), 3);
    assert_eq!(r["usage"]["completion_tokens"], json!(12));
    assert_eq!(r["usage"]["total_tokens"], json!(r["usage"]["prompt_tokens"].as_u64().unwrap() + 12));
    let (status, r) = s.post("/v1/chat/completions", &text_chat(json!({"n": MAX_N, "max_tokens": 1}))).await;
    assert_eq!(status, 200, "{r}");
    assert_eq!(r["choices"].as_array().unwrap().len(), MAX_N);
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn logit_bias_steers_sampling() {
    let s = start().await;
    let (_, r) = s
        .post(
            "/v1/chat/completions",
            &image_chat(json!({"return_token_ids": true, "max_tokens": 5, "logit_bias": {" 97 ": 100}})),
        )
        .await;
    assert_eq!(ids(&r["choices"][0]["token_ids"]), vec![97; 5]);
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_tokens_must_fit_the_model_length() {
    let s = start().await;
    let max_len = s.state.engine.info().max_model_len;
    let prompt = s.prompt_len(&text_messages());
    let room = max_len - prompt;
    let cases = [
        (json!({"max_tokens": 0}), "max_tokens must be at least 1".to_string()),
        (
            json!({"max_tokens": room + 1}),
            format!("prompt of {prompt} tokens + max_tokens {} exceeds the model length {max_len}", room + 1),
        ),
        (json!({"max_completion_tokens": 0, "max_tokens": 4}), "max_tokens must be at least 1".to_string()),
    ];
    for (extra, message) in cases {
        let (status, r) = s.post("/v1/chat/completions", &text_chat(extra)).await;
        assert_openai_error(status, &r, 400, &message);
    }
    let server = &s;
    let usage = |extra: Value| {
        let body = text_chat(merged(json!({"ignore_eos": true, "logit_bias": {"97": 100}}), extra));
        async move {
            let (status, r) = server.post("/v1/chat/completions", &body).await;
            assert_eq!(status, 200, "{r}");
            r["usage"]["completion_tokens"].as_u64().unwrap() as usize
        }
    };
    assert_eq!(usage(json!({"max_tokens": room})).await, room);
    assert_eq!(usage(json!({"max_tokens": null})).await, room);
    assert_eq!(usage(json!({"max_completion_tokens": 2, "max_tokens": 9})).await, 2);
    let long = "x".repeat(max_len);
    let (status, r) =
        s.post("/v1/chat/completions", &text_chat(json!({"messages": [{"role": "user", "content": long}]}))).await;
    assert_openai_error(status, &r, 400, "leaves no room in the model length");
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sampling_fields_are_validated() {
    let s = start().await;
    let vocab = s.state.engine.info().vocab_size;
    let cases = [
        (json!({"n": 0}), format!("n must be in 1..={MAX_N}")),
        (json!({"n": MAX_N + 1}), format!("n must be in 1..={MAX_N}")),
        (json!({"top_logprobs": 2}), "top_logprobs requires logprobs: true".into()),
        (json!({"logprobs": true, "top_logprobs": 21}), "sampling: logprobs 21 > 20".into()),
        (json!({"temperature": -0.5}), "sampling: temperature -0.5".into()),
        (json!({"top_p": 0}), "sampling: top_p 0 not in (0, 1]".into()),
        (json!({"top_p": 1.5}), "sampling: top_p 1.5 not in (0, 1]".into()),
        (json!({"min_p": 2}), "sampling: min_p 2 not in [0, 1]".into()),
        (json!({"min_tokens": 13}), "sampling: max_tokens 12 / min_tokens 13".into()),
        (json!({"logit_bias": {"x": 1}}), "logit_bias key \"x\" is not a token id".into()),
        (json!({"logit_bias": {"7": "high"}}), "logit_bias[7] must be a number".into()),
        (json!({"logit_bias": {vocab.to_string(): 1}}), format!("sampling: token {vocab} outside vocab {vocab}")),
        (json!({"stop_token_ids": [vocab]}), format!("sampling: token {vocab} outside vocab {vocab}")),
    ];
    for (extra, message) in cases {
        let (status, r) = s.post("/v1/chat/completions", &text_chat(extra.clone())).await;
        assert_openai_error(status, &r, 400, &message);
    }
    let (status, r) = s.post("/v1/chat/completions", &text_chat(json!({"top_k": -3, "max_tokens": 1}))).await;
    assert_eq!(status, 200, "{r}");
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unsupported_features_fail_closed() {
    let s = start().await;
    let cases = [
        (json!({"functions": [{}]}), "legacy `functions`"),
        (json!({"function_call": "auto"}), "legacy `function_call`"),
        (json!({"guided_json": {"type": "object"}}), "guided decoding"),
        (json!({"guided_regex": "a+"}), "guided decoding"),
        (json!({"guided_choice": ["a"]}), "guided decoding"),
        (json!({"guided_grammar": "g"}), "guided decoding"),
        (json!({"structured_outputs": {}}), "structured outputs"),
        (json!({"prompt_logprobs": 1}), "prompt_logprobs"),
        (json!({"audio": {"voice": "x"}}), "audio output"),
        (json!({"prediction": {}}), "predicted outputs"),
        (json!({"chat_template": "{{x}}"}), "per-request chat templates"),
        (json!({"best_of": 2}), "best_of > 1"),
        (json!({"use_beam_search": true}), "beam search"),
        (json!({"modalities": ["text", "audio"]}), "output modalities other than text"),
        (json!({"presence_penalty": 0.5}), "presence/frequency penalties"),
        (json!({"frequency_penalty": -0.1}), "presence/frequency penalties"),
        (json!({"repetition_penalty": 1.1}), "repetition_penalty"),
        (json!({"response_format": {"type": "json_object"}}), "response_format other than text"),
        (json!({"echo": true}), "echo"),
        (json!({"tool_choice": "required", "tools": [{"type": "function", "function": {"name": "f"}}]}), "tool_choice"),
        (json!({"tool_choice": {"type": "function", "function": {"name": "f"}}}), "tool_choice"),
    ];
    for (extra, what) in cases {
        let (status, r) = s.post("/v1/chat/completions", &text_chat(extra.clone())).await;
        assert_openai_error(status, &r, 400, &format!("unsupported: {what}"));
    }
    let neutral = json!({
        "functions": null, "best_of": 1, "use_beam_search": false, "modalities": ["text"],
        "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1.0,
        "response_format": {"type": "text"}, "echo": false, "tool_choice": null, "max_tokens": 1,
    });
    let (status, r) = s.post("/v1/chat/completions", &text_chat(neutral)).await;
    assert_eq!(status, 200, "{r}");
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn invalid_requests_are_openai_errors() {
    let s = start().await;
    let (status, r) = s.post("/v1/chat/completions", &json!({"model": "tiny"})).await;
    assert_openai_error(status, &r, 400, "request body: ");
    let r = s
        .http
        .post(format!("{}/v1/chat/completions", s.url))
        .body("{")
        .header("content-type", "application/json")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);
    let body: Value = r.json().await.unwrap();
    assert!(body["error"]["message"].as_str().unwrap().starts_with("request body: "));
    let bad = [
        (json!({"messages": []}), "`messages` must not be empty"),
        (json!({"messages": [{"role": "robot", "content": "x"}]}), "messages[0].role"),
        (json!({"tools": [{"type": "function"}]}), "tools[0] must be"),
        (json!({"tools": [{"name": "f"}]}), "tools[0] must be"),
        (json!({"add_generation_prompt": true, "continue_final_message": true}), "are exclusive"),
        (
            json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "/etc/hosts"}}]}]}),
            "--allowed-local-media-path",
        ),
        (
            json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://127.0.0.1:9/x.png"}}]}]}),
            "--allow-remote-media",
        ),
        (
            json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,!!"}}]}]}),
            "base64 media",
        ),
        (
            json!({"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}]}]}),
            "audio:",
        ),
        (
            json!({"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64(&wav(0.5, 440.0)), "format": "wav"}}]}]}),
            "",
        ),
    ];
    for (extra, needle) in bad {
        let (status, r) = s.post("/v1/chat/completions", &text_chat(extra.clone())).await;
        assert_openai_error(status, &r, 400, needle);
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_modes_select_the_rendering() {
    let s = start().await;
    let messages = json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hel"}]);
    let render = |add_generation_prompt: bool, continue_final_message: bool| {
        let r = RenderOptions { add_generation_prompt, continue_final_message, ..Default::default() };
        s.state.processor.prepare(&messages, &r, &[]).unwrap().ids
    };
    let cases = [
        (json!({}), render(true, false)),
        (json!({"add_generation_prompt": false}), render(false, false)),
        (json!({"continue_final_message": true}), render(false, true)),
        (json!({"add_generation_prompt": false, "continue_final_message": true}), render(false, true)),
    ];
    assert_ne!(cases[0].1, cases[1].1);
    assert_ne!(cases[1].1, cases[2].1);
    for (extra, want) in cases {
        let body =
            text_chat(merged(json!({"messages": messages, "max_tokens": 1, "return_token_ids": true}), extra.clone()));
        let (status, r) = s.post("/v1/chat/completions", &body).await;
        assert_eq!(status, 200, "{r}");
        assert_eq!(ids(&r["prompt_token_ids"]), want, "{extra}");
        let (_, t) = s.post("/tokenize", &merged(json!({"messages": messages}), extra.clone())).await;
        assert_eq!(ids(&t["tokens"]), want, "{extra}");
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tokenize_takes_exactly_one_of_prompt_and_messages() {
    let s = start().await;
    let max_len = s.state.engine.info().max_model_len;
    let (status, t) = s.post("/tokenize", &json!({"prompt": "hello", "return_token_strs": true})).await;
    assert_eq!(status, 200, "{t}");
    let want = s.encode("hello");
    assert_eq!(ids(&t["tokens"]), want);
    assert_eq!((t["count"].as_u64(), t["max_model_len"].as_u64()), (Some(want.len() as u64), Some(max_len as u64)));
    let tok = s.state.processor.chat().tokenizer();
    let strs: Vec<String> = want.iter().map(|&id| tok.id_to_token(id).unwrap()).collect();
    assert_eq!(t["token_strs"], json!(strs));

    let (_, t) = s.post("/tokenize", &json!({"messages": image_messages()})).await;
    let image = archon_media::decode_image(&png(40, 36, 1)).unwrap();
    let messages = json!([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "what is this?"}]},
    ]);
    let render = RenderOptions { add_generation_prompt: true, ..Default::default() };
    let prompt = s.state.processor.prepare(&messages, &render, &[Media::Image(image)]).unwrap();
    assert_eq!(ids(&t["tokens"]), prompt.ids);
    assert!(t["token_strs"].is_null());

    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let (_, with_tools) = s.post("/tokenize", &json!({"messages": text_messages(), "tools": tools})).await;
    let (_, without) = s.post("/tokenize", &json!({"messages": text_messages()})).await;
    assert!(with_tools["count"].as_u64() > without["count"].as_u64());

    for body in [json!({}), json!({"prompt": "a", "messages": text_messages()})] {
        let (status, r) = s.post("/tokenize", &body).await;
        assert_openai_error(status, &r, 400, "give exactly one of `prompt` and `messages`");
    }
    let (status, r) = s.post("/tokenize", &json!({"messages": []})).await;
    assert_openai_error(status, &r, 400, "`messages` must not be empty");
    let (status, r) = s.post("/tokenize", &json!({"messages": text_messages(), "tools": [{}]})).await;
    assert_openai_error(status, &r, 400, "tools[0] must be");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn detokenize_inverts_tokenize_within_the_vocab() {
    let s = start().await;
    let vocab = s.state.engine.info().vocab_size as u32;
    let tokens = s.encode("hello world");
    let (status, d) = s.post("/detokenize", &json!({"tokens": tokens})).await;
    assert_eq!(status, 200, "{d}");
    assert_eq!(d["prompt"], "hello world");
    let (_, d) = s.post("/detokenize", &json!({"tokens": [257, 104, 258]})).await;
    assert_eq!(d["prompt"], json!(s.decode(&[257, 104, 258], false)));
    let (_, d) = s.post("/detokenize", &json!({"tokens": []})).await;
    assert_eq!(d["prompt"], "");
    let (status, r) = s.post("/detokenize", &json!({"tokens": [1, vocab]})).await;
    assert_openai_error(status, &r, 400, &format!("token {vocab} outside vocab {vocab}"));
    let (status, r) = s.post("/detokenize", &json!({})).await;
    assert_openai_error(status, &r, 400, "request body: ");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn models_lists_the_served_model() {
    let s = start().await;
    let r: Value = s.http.get(format!("{}/v1/models", s.url)).send().await.unwrap().json().await.unwrap();
    assert_eq!(r["object"], "list");
    let data = r["data"].as_array().unwrap();
    assert_eq!(data.len(), 1);
    assert_eq!(data[0]["id"], "tiny");
    assert_eq!(data[0]["root"], "tiny");
    assert_eq!(data[0]["object"], "model");
    assert_eq!(data[0]["owned_by"], "archon");
    assert_eq!(data[0]["max_model_len"], json!(s.state.engine.info().max_model_len));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disconnects_free_the_engine() {
    let s = start().await;
    let body = image_chat(json!({"max_tokens": 200, "stream": true, "n": 2}));
    let mut r = s.http.post(format!("{}/v1/chat/completions", s.url)).json(&body).send().await.unwrap();
    assert!(r.chunk().await.unwrap().is_some());
    drop(r);
    s.wait_idle().await;
    assert!(s.state.engine.stats().generated_tokens < 400);
}
