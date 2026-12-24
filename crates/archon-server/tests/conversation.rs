use archon_server::{MediaRef, Source, anthropic, openai};
use axum::http::StatusCode;
use serde_json::{Value, json};

fn openai_err(messages: &[Value]) -> String {
    let e = openai::conversation(messages).unwrap_err();
    assert_eq!(e.status, StatusCode::BAD_REQUEST);
    e.message
}

fn anthropic_err(system: Option<&str>, messages: &[Value]) -> String {
    let e = anthropic::conversation(system.map(str::to_string), messages).unwrap_err();
    assert_eq!(e.status, StatusCode::BAD_REQUEST);
    e.message
}

#[test]
fn openai_messages_normalize_to_template_form() {
    let msgs = vec![
        json!({"role": "developer", "content": [{"type": "text", "text": "sys"}]}),
        json!({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            {"type": "image_url", "image_url": "/i.png"},
            {"type": "video", "video": ["/a.png", {"url": "/b.png"}]},
            {"type": "video", "video": ["/c.png"], "fps": 1, "audio": {"url": "/c.wav"}},
            {"type": "video", "video": ["/e.png"], "fps": null, "audio": "/e.wav"},
            {"type": "input_audio", "input_audio": {"data": "UklG", "format": "wav"}},
            {"type": "audio_url", "audio_url": {"url": "/d.wav"}},
            {"type": "text", "text": "hi", "cache_control": {}},
        ]}),
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}),
        json!({"role": "tool", "tool_call_id": "c", "content": "ok"}),
        json!({"role": "assistant", "tool_calls": null, "name": "bot"}),
        json!({"role": "system", "content": "plain"}),
    ];
    let (out, media) = openai::conversation(&msgs).unwrap();
    assert_eq!(
        out,
        vec![
            json!({"role": "system", "content": [{"type": "text", "text": "sys"}]}),
            json!({"role": "user", "content": [
                {"type": "image"}, {"type": "image"}, {"type": "video"}, {"type": "video"}, {"type": "video"},
                {"type": "audio"}, {"type": "audio"}, {"type": "text", "text": "hi"},
            ]}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c", "content": "ok"}),
            json!({"role": "assistant", "content": "", "name": "bot"}),
            json!({"role": "system", "content": "plain"}),
        ]
    );
    let url = |s: &str| Source::Url(s.into());
    assert_eq!(
        media,
        vec![
            MediaRef::Image(url("data:image/png;base64,AA==")),
            MediaRef::Image(url("/i.png")),
            MediaRef::Frames {
                frames: vec![url("/a.png"), url("/b.png")],
                fps: openai::DEFAULT_FRAME_FPS,
                audio: None
            },
            MediaRef::Frames { frames: vec![url("/c.png")], fps: 1.0, audio: Some(url("/c.wav")) },
            MediaRef::Frames {
                frames: vec![url("/e.png")],
                fps: openai::DEFAULT_FRAME_FPS,
                audio: Some(url("/e.wav"))
            },
            MediaRef::Audio(Source::Base64("UklG".into())),
            MediaRef::Audio(url("/d.wav")),
        ]
    );
}

#[test]
fn openai_invalid_messages_fail_closed_at_their_place() {
    let part = |p: Value| json!({"role": "user", "content": [{"type": "text", "text": "x"}, p]});
    let cases = [
        (json!("hello"), "messages[0] must be an object"),
        (json!({"role": "robot", "content": "x"}), "messages[0].role Some(\"robot\")"),
        (json!({"content": "x"}), "messages[0].role None"),
        (json!({"role": "user", "content": 3}), "messages[0].content must be a string or a list"),
        (json!({"role": "user", "content": "x", "tool_calls": [{}]}), "messages[0].tool_calls must be assistant calls"),
        (json!({"role": "assistant", "content": "x", "tool_calls": [{"function": {}}]}), "tool_calls must be"),
        (json!({"role": "assistant", "content": "x", "tool_calls": {}}), "tool_calls must be"),
        (part(json!({"type": "text"})), "messages[0].content[1]: text part without `text`"),
        (part(json!({"type": "image_url", "image_url": {}})), "messages[0].content[1]: image_url part without a url"),
        (part(json!({"type": "video", "video": [3]})), "video frames must be urls"),
        (part(json!({"type": "video", "video": ["/a.png"], "fps": "2"})), "video fps must be a number"),
        (part(json!({"type": "video", "video": ["/a.png"], "audio": 3})), "video audio must be a url"),
        (part(json!({"type": "video", "video": "/v.mp4"})), "unsupported: video files"),
        (part(json!({"type": "video_url", "video_url": {"url": "/v.mp4"}})), "unsupported: video files"),
        (part(json!({"type": "input_audio", "input_audio": {}})), "input_audio part without `data`"),
        (part(json!({"type": "input_audio", "input_audio": {"data": "AA==", "format": "mp3"}})), "only \"wav\""),
        (part(json!({"type": "input_audio", "input_audio": {"data": "AA=="}})), "audio format None"),
        (part(json!({"type": "audio_url", "audio_url": 3})), "audio_url part without a url"),
        (
            part(json!({"type": "refusal", "refusal": "x"})),
            "messages[0].content[1]: content part type Some(\"refusal\")",
        ),
        (part(json!({"text": "x"})), "content part type None"),
    ];
    for (m, needle) in cases {
        let message = openai_err(std::slice::from_ref(&m));
        assert!(message.contains(needle), "{m}: {message}");
    }
    assert_eq!(openai_err(&[]), "`messages` must not be empty");
    let later = [json!({"role": "user", "content": "ok"}), json!({"role": "user", "content": 3})];
    assert!(openai_err(&later).starts_with("messages[1]."));
}

#[test]
fn anthropic_blocks_map_to_template_messages() {
    let msgs = vec![
        json!({"role": "user", "content": [
            {"type": "text", "text": "look", "cache_control": {"type": "ephemeral"}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
        ]}),
        json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hm", "signature": "s"},
            {"type": "redacted_thinking", "data": "x"},
            {"type": "text", "text": "call"},
            {"type": "text", "text": "ing"},
            {"type": "tool_use", "id": "t1", "name": "click", "input": {"x": 1}},
            {"type": "tool_use", "name": "noop"},
        ]}),
        json!({"role": "user", "content": [
            {"type": "text", "text": "before"},
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "done"}, {"type": "image", "source": {"type": "url", "url": "/s.png"}}]},
            {"type": "tool_result", "tool_use_id": "t2", "content": "plain"},
            {"type": "tool_result", "tool_use_id": "t3"},
            {"type": "text", "text": "next?"},
        ]}),
        json!({"role": "assistant", "content": "plain reply"}),
    ];
    let (out, media) = anthropic::conversation(Some("a\n\nb".into()), &msgs).unwrap();
    assert_eq!(
        out,
        vec![
            json!({"role": "system", "content": "a\n\nb"}),
            json!({"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image"}]}),
            json!({"role": "assistant", "content": "calling", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "click", "arguments": {"x": 1}}},
                {"id": null, "type": "function", "function": {"name": "noop", "arguments": {}}},
            ]}),
            json!({"role": "user", "content": [{"type": "text", "text": "before"}]}),
            json!({"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "done"}, {"type": "image"}]}),
            json!({"role": "tool", "tool_call_id": "t2", "content": "plain"}),
            json!({"role": "tool", "tool_call_id": "t3", "content": ""}),
            json!({"role": "user", "content": [{"type": "text", "text": "next?"}]}),
            json!({"role": "assistant", "content": "plain reply"}),
        ]
    );
    assert_eq!(
        media,
        vec![MediaRef::Image(Source::Base64("AA==".into())), MediaRef::Image(Source::Url("/s.png".into()))]
    );
    let (out, _) = anthropic::conversation(None, &[json!({"role": "user", "content": "hi"})]).unwrap();
    assert_eq!(out, vec![json!({"role": "user", "content": "hi"})]);
}

#[test]
fn anthropic_invalid_messages_fail_closed_at_their_place() {
    let user = |b: Value| json!({"role": "user", "content": [b]});
    let assistant = |b: Value| json!({"role": "assistant", "content": [b]});
    let cases = [
        (json!({"role": "system", "content": "x"}), "messages[0]: role Some(\"system\")"),
        (
            json!({"role": "tool", "content": [{"type": "text", "text": "x"}]}),
            "role Some(\"tool\") (user or assistant)",
        ),
        (json!({"role": "user", "content": 3}), "messages[0]: content must be a string or a list of blocks"),
        (json!({"role": "user"}), "content must be a string or a list of blocks"),
        (user(json!({"type": "text"})), "messages[0]: text block without `text`"),
        (user(json!({"type": "image"})), "image block without `source`"),
        (user(json!({"type": "image", "source": {"type": "base64"}})), "base64 image without `data`"),
        (user(json!({"type": "image", "source": {"type": "url"}})), "url image without `url`"),
        (user(json!({"type": "image", "source": {"type": "file", "file_id": "f"}})), "unsupported: image source type"),
        (user(json!({"type": "document", "source": {}})), "unsupported: document blocks"),
        (user(json!({"type": "search_result"})), "unsupported: search_result blocks"),
        (user(json!({"type": "container_upload"})), "unsupported: container_upload blocks"),
        (user(json!({"type": "audio"})), "block type Some(\"audio\")"),
        (user(json!({"type": "tool_result"})), "tool_result without `tool_use_id`"),
        (user(json!({"type": "tool_result", "tool_use_id": "t", "content": 3})), "tool_result content must be"),
        (user(json!({"type": "tool_result", "tool_use_id": "t", "content": [{"type": "document"}]})), "document"),
        (assistant(json!({"type": "tool_use", "input": {}})), "tool_use without `name`"),
        (assistant(json!({"type": "image", "source": {}})), "unsupported: images in assistant messages"),
        (assistant(json!({"type": "tool_result", "tool_use_id": "t"})), "assistant block type Some(\"tool_result\")"),
    ];
    for (m, needle) in cases {
        let message = anthropic_err(None, std::slice::from_ref(&m));
        assert!(message.contains(needle), "{m}: {message}");
    }
    assert_eq!(anthropic_err(Some("s"), &[]), "`messages` must not be empty");
    let later = [json!({"role": "user", "content": "ok"}), json!({"role": "user", "content": 3})];
    assert!(anthropic_err(None, &later).starts_with("messages[1]: "));
}
