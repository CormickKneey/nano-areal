mod common;

use archon_core::{Media, Video};
use archon_engine::{EngineConfig, MediaItem, Request, SamplingParams};
use archon_server::ServerConfig;
use archon_tokenizer::RenderOptions;
use common::*;
use serde_json::{Value, json};

async fn start_omni() -> Server {
    Launch {
        dir: fixture_dir("tiny-qwen2.5-omni"),
        engine: EngineConfig { num_blocks: Some(256), max_batched_tokens: 256, ..engine_config() },
        config: ServerConfig { model_name: "tiny-omni".into(), ..ServerConfig::default() },
        ..Launch::default()
    }
    .start()
    .await
}

fn wav_url(bytes: &[u8]) -> String {
    format!("data:audio/wav;base64,{}", b64(bytes))
}

fn user(parts: Value) -> Value {
    json!([{"role": "user", "content": parts}])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audio_and_video_soundtracks_reach_the_engine_as_prepared() {
    let s = start_omni().await;
    let clip = wav(0.7, 440.0);
    let track = wav(1.0, 880.0);
    let frames = [png(56, 28, 1), png(56, 28, 2)];
    let body = json!({
        "model": "tiny-omni",
        "messages": user(json!([
            {"type": "input_audio", "input_audio": {"data": b64(&clip), "format": "wav"}},
            {"type": "video", "video": frames.iter().map(|f| data_url(f)).collect::<Vec<_>>(), "fps": 2.0, "audio": wav_url(&track)},
            {"type": "text", "text": "what do you hear?"},
        ])),
        "temperature": 0,
        "max_tokens": 6,
        "ignore_eos": true,
        "return_token_ids": true,
        "logprobs": true,
    });
    let (status, r) = s.post("/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{r}");

    let video = Video::new(frames.iter().map(|f| archon_media::decode_image(f).unwrap()).collect(), 2.0).unwrap();
    let media = [
        Media::Audio(archon_media::decode_wav(&clip).unwrap()),
        Media::Video(video.with_audio(archon_media::decode_wav(&track).unwrap())),
    ];
    let messages = user(json!([{"type": "audio"}, {"type": "video"}, {"type": "text", "text": "what do you hear?"}]));
    let render = RenderOptions { add_generation_prompt: true, ..Default::default() };
    let prompt = s.state.processor.prepare(&messages, &render, &media).unwrap();
    assert_eq!(prompt.media.len(), 3);
    assert_eq!(ids(&r["prompt_token_ids"]), prompt.ids);

    let media = prompt.media.into_iter().map(|m| MediaItem::new(m.input)).collect();
    let sampling = SamplingParams { ignore_eos: true, ..SamplingParams::greedy(6) };
    let direct = s.state.engine.submit(Request::new(prompt.ids.clone(), media, sampling)).collect().await.unwrap();
    let choice = &r["choices"][0];
    assert_eq!(ids(&choice["token_ids"]), direct.token_ids());
    let lp = choice["logprobs"]["content"].as_array().unwrap();
    assert_eq!(lp.len(), direct.tokens.len());
    for (e, t) in lp.iter().zip(&direct.tokens) {
        assert_eq!(e["logprob"].as_f64().unwrap() as f32, t.logprob);
    }
    assert_eq!(r["usage"]["prompt_tokens"], json!(prompt.ids.len()));
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audio_sources_and_frame_rates_are_interchangeable_encodings() {
    let s = start_omni().await;
    let clip = wav(0.7, 440.0);
    let frames: Vec<String> = [png(56, 28, 1), png(56, 28, 2)].iter().map(|f| data_url(f)).collect();
    let count = |parts: Value| {
        let body = json!({"messages": user(parts)});
        let s = &s;
        async move {
            let (status, r) = s.post("/tokenize", &body).await;
            assert_eq!(status, 200, "{r}");
            ids(&r["tokens"])
        }
    };
    let inline = count(json!([{"type": "input_audio", "input_audio": {"data": b64(&clip), "format": "wav"}}])).await;
    let url = count(json!([{"type": "audio_url", "audio_url": {"url": wav_url(&clip)}}])).await;
    let bare = count(json!([{"type": "audio_url", "audio_url": wav_url(&clip)}])).await;
    assert_eq!(inline, url);
    assert_eq!(inline, bare);

    let default_fps = count(json!([{"type": "video", "video": frames}])).await;
    let explicit =
        count(json!([{"type": "video", "video": frames, "fps": archon_server::openai::DEFAULT_FRAME_FPS}])).await;
    let null_fps = count(json!([{"type": "video", "video": frames, "fps": null, "audio": null}])).await;
    assert_eq!(default_fps, explicit);
    assert_eq!(default_fps, null_fps);
    let with_track = count(json!([{"type": "video", "video": frames, "audio": wav_url(&wav(1.0, 880.0))}])).await;
    assert!(with_track.len() > default_fps.len());

    let cases = [
        (
            json!([{"type": "input_audio", "input_audio": {"data": b64(&clip), "format": "mp3"}}]),
            "unsupported: audio format Some(\"mp3\") (only \"wav\")",
        ),
        (json!([{"type": "input_audio", "input_audio": {"format": "wav"}}]), "input_audio part without `data`"),
        (json!([{"type": "audio_url"}]), "audio_url part without a url"),
        (json!([{"type": "video", "video": frames, "fps": "2"}]), "video fps must be a number"),
        (json!([{"type": "video", "video": frames, "audio": 3}]), "video audio must be a url"),
        (json!([{"type": "video", "video": [1]}]), "video frames must be urls"),
        (json!([{"type": "video", "video": "clip.mp4"}]), "unsupported: video files"),
        (json!([{"type": "video_url", "video_url": {"url": "clip.mp4"}}]), "unsupported: video files"),
    ];
    for (parts, needle) in cases {
        let body = json!({"messages": user(parts.clone()), "max_tokens": 1});
        let (status, r) = s.post("/v1/chat/completions", &body).await;
        assert_openai_error(status, &r, 400, needle);
        assert!(r["error"]["message"].as_str().unwrap().starts_with("messages[0].content[0]: "), "{r}");
    }
}
