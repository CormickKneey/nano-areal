use std::path::{Path, PathBuf};

use archon_core::{Audio, Media};
use archon_server::{MediaLoader, MediaPolicy, MediaRef, Source};
use axum::http::StatusCode;
use axum::routing::get;
use base64::Engine as _;

fn png(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(png::ColorType::Rgb);
    let mut wr = enc.write_header().unwrap();
    wr.write_image_data(&vec![200; (w * h * 3) as usize]).unwrap();
    wr.finish().unwrap();
    out
}

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn data_url(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", b64(bytes))
}

fn wav() -> Vec<u8> {
    let clip = Audio::new((0..8000).map(|i| (i as f32 * 0.05).sin() * 0.5).collect(), 16_000).unwrap();
    archon_media::audio::encode_wav_pcm16(&clip)
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("archon-server-media-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("root")).unwrap();
    dir
}

fn closed() -> MediaLoader {
    MediaLoader::new(MediaPolicy::default()).unwrap()
}

fn rooted(root: &Path) -> MediaLoader {
    MediaLoader::new(MediaPolicy::default().with_local_root(root).unwrap()).unwrap()
}

fn image(url: impl Into<String>) -> MediaRef {
    MediaRef::Image(Source::Url(url.into()))
}

async fn load_err(loader: &MediaLoader, r: MediaRef) -> (StatusCode, String) {
    let e = loader.load(vec![r]).await.unwrap_err();
    (e.status, e.message)
}

fn image_hw(m: &Media) -> (usize, usize) {
    match m {
        Media::Image(i) => i.hw(),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn an_empty_request_loads_nothing() {
    assert!(closed().load(vec![]).await.unwrap().is_empty());
}

#[tokio::test]
async fn inline_sources_decode_under_any_policy() {
    let img = png(6, 4);
    let encoded = b64(&img);
    let wrapped: String =
        encoded.as_bytes().chunks(10).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("\n");
    let sources = [
        Source::Url(data_url(&img)),
        Source::Url(format!("data:image/png;BASE64,{encoded}")),
        Source::Base64(encoded.clone()),
        Source::Base64(encoded.trim_end_matches('=').to_string()),
        Source::Base64(wrapped),
    ];
    for s in sources {
        let got = closed().load(vec![MediaRef::Image(s.clone())]).await.unwrap();
        assert_eq!(image_hw(&got[0]), (4, 6), "{s:?}");
    }
}

#[tokio::test]
async fn malformed_sources_are_invalid_requests() {
    let cases = [
        (image("data:image/png;base64"), "without a ',' separator"),
        (image("data:image/png,abcd"), "must be base64-encoded"),
        (MediaRef::Image(Source::Base64("!!".into())), "base64 media:"),
        (image(format!("data:text/plain;base64,{}", b64(b"not an image"))), "image:"),
        (image("ftp://host/a.png"), "expected data:, file://, an absolute path or http(s)://"),
        (image("a.png"), "expected data:, file://, an absolute path or http(s)://"),
        (image(""), "expected data:, file://, an absolute path or http(s)://"),
    ];
    for (r, needle) in cases {
        let (status, message) = load_err(&closed(), r.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{r:?}");
        assert!(message.contains(needle), "{r:?}: {message}");
    }
}

#[tokio::test]
async fn local_paths_need_an_allowed_root() {
    let dir = scratch("closed");
    let path = dir.join("root/a.png");
    std::fs::write(&path, png(6, 4)).unwrap();
    for url in [path.display().to_string(), format!("file://{}", path.display())] {
        let (status, message) = load_err(&closed(), image(url)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(message.starts_with("unsupported: ") && message.contains("--allowed-local-media-path"), "{message}");
    }
    let audio = MediaRef::Audio(Source::Url(path.display().to_string()));
    assert!(load_err(&closed(), audio).await.1.contains("--allowed-local-media-path"));
}

#[tokio::test]
async fn local_paths_resolve_only_to_files_inside_the_root() {
    let dir = scratch("rooted");
    let root = dir.join("root");
    std::fs::write(root.join("a b.png"), png(6, 4)).unwrap();
    std::fs::write(dir.join("outside.png"), png(6, 4)).unwrap();
    std::fs::create_dir_all(root.join("sub")).unwrap();
    let loader = rooted(&root);
    let inside = [
        root.join("a b.png").display().to_string(),
        format!("file://{}", root.join("a%20b.png").display()),
        root.join("sub/../a b.png").display().to_string(),
    ];
    for url in inside {
        let got = loader.load(vec![image(url.clone())]).await.unwrap();
        assert_eq!(image_hw(&got[0]), (4, 6), "{url}");
    }
    let outside = [root.join("../outside.png"), dir.join("outside.png"), root.join("sub"), root.join("missing.png")];
    for p in outside {
        let (status, message) = load_err(&loader, image(p.display().to_string())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{p:?}");
        assert!(message.contains("is not under the allowed media directory"), "{p:?}: {message}");
    }
    let (_, message) = load_err(&loader, image(format!("file://{}/a%zzb.png", root.display()))).await;
    assert!(message.contains("bad escape in file URL"), "{message}");
    let (_, message) = load_err(&loader, image(format!("file://{}/%ff.png", root.display()))).await;
    assert!(message.contains("is not UTF-8"), "{message}");
}

#[test]
fn local_roots_are_canonical_directories() {
    let dir = scratch("canonical");
    let policy = MediaPolicy::default().with_local_root(dir.join("root/../root")).unwrap();
    assert_eq!(policy.local_root.as_deref(), Some(std::fs::canonicalize(dir.join("root")).unwrap().as_path()));
    assert!(MediaPolicy::default().with_local_root(dir.join("missing")).is_err());
    let loader = MediaLoader::new(policy.clone()).unwrap();
    assert_eq!(loader.policy().local_root, policy.local_root);
}

#[test]
fn the_default_policy_is_closed() {
    let p = MediaPolicy::default();
    assert!(!p.allow_remote && p.local_root.is_none());
    assert_eq!((p.max_bytes, p.max_frames, p.timeout.as_secs()), (32 << 20, 768, 30));
}

#[tokio::test]
async fn items_over_max_bytes_are_payload_too_large() {
    let dir = scratch("limits");
    let root = dir.join("root");
    let img = png(6, 4);
    std::fs::write(root.join("a.png"), &img).unwrap();
    let limited = |max_bytes: usize| {
        MediaLoader::new(MediaPolicy { max_bytes, ..MediaPolicy::default().with_local_root(&root).unwrap() }).unwrap()
    };
    let local = || image(root.join("a.png").display().to_string());
    limited(img.len()).load(vec![local()]).await.unwrap();
    limited(img.len()).load(vec![image(data_url(&img))]).await.unwrap();
    let (status, message) = load_err(&limited(img.len() - 1), local()).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(message, format!("media item larger than {} bytes", img.len() - 1));
    for r in [image(data_url(&img)), MediaRef::Image(Source::Base64(b64(&img)))] {
        assert_eq!(load_err(&limited(16), r).await.0, StatusCode::PAYLOAD_TOO_LARGE);
    }
}

#[tokio::test]
async fn videos_need_one_to_max_frames_of_one_size_at_a_positive_fps() {
    let loader = MediaLoader::new(MediaPolicy { max_frames: 3, ..MediaPolicy::default() }).unwrap();
    let frames = |n: usize| vec![Source::Url(data_url(&png(6, 4))); n];
    let got = loader.load(vec![MediaRef::Frames { frames: frames(3), fps: 2.5, audio: None }]).await.unwrap();
    match &got[0] {
        Media::Video(v) => {
            assert_eq!((v.frames.len(), v.fps, v.audio.is_none()), (3, 2.5, true));
            assert!(v.frames.iter().all(|f| f.hw() == (4, 6)));
        }
        other => panic!("{other:?}"),
    }
    for n in [0, 4] {
        let (status, message) = load_err(&loader, MediaRef::Frames { frames: frames(n), fps: 2.0, audio: None }).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(message, format!("a video needs 1..=3 frames, got {n}"));
    }
    let mixed = vec![Source::Url(data_url(&png(6, 4))), Source::Url(data_url(&png(4, 4)))];
    let (status, message) = load_err(&loader, MediaRef::Frames { frames: mixed, fps: 2.0, audio: None }).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(message.contains("frame sizes differ"), "{message}");
    for fps in [0.0, -1.0, f64::NAN] {
        let (status, message) = load_err(&loader, MediaRef::Frames { frames: frames(1), fps, audio: None }).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(message.contains("video fps"), "{fps}: {message}");
    }
}

#[tokio::test]
async fn audio_decodes_from_every_source_and_as_a_soundtrack() {
    let dir = scratch("audio");
    let root = dir.join("root");
    let clip = wav();
    std::fs::write(root.join("a.wav"), &clip).unwrap();
    let encoded = b64(&clip);
    let got = rooted(&root)
        .load(vec![
            MediaRef::Audio(Source::Base64(encoded.clone())),
            MediaRef::Audio(Source::Url(root.join("a.wav").display().to_string())),
            MediaRef::Audio(Source::Url(format!("data:audio/wav;base64,{encoded}"))),
            MediaRef::Frames {
                frames: vec![Source::Url(data_url(&png(6, 4))); 2],
                fps: 2.0,
                audio: Some(Source::Url(format!("data:audio/wav;base64,{encoded}"))),
            },
        ])
        .await
        .unwrap();
    assert_eq!(got.len(), 4);
    for m in &got {
        let a = match m {
            Media::Audio(a) => a,
            Media::Video(v) => v.audio.as_ref().unwrap(),
            other => panic!("{other:?}"),
        };
        assert_eq!((a.samples.len(), a.sample_rate), (8000, 16_000));
    }
    let not_wav = MediaRef::Audio(Source::Url(data_url(&png(6, 4))));
    let (status, message) = load_err(&closed(), not_wav).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(message.starts_with("audio:"), "{message}");
    let bad_track = MediaRef::Frames {
        frames: vec![Source::Url(data_url(&png(6, 4)))],
        fps: 2.0,
        audio: Some(Source::Base64(b64(b"RIFF"))),
    };
    assert!(load_err(&closed(), bad_track).await.1.starts_with("audio:"));
}

#[tokio::test]
async fn results_follow_request_order() {
    let refs =
        vec![image(data_url(&png(6, 4))), MediaRef::Audio(Source::Base64(b64(&wav()))), image(data_url(&png(8, 2)))];
    let got = closed().load(refs).await.unwrap();
    assert_eq!(image_hw(&got[0]), (4, 6));
    assert!(matches!(&got[1], Media::Audio(_)));
    assert_eq!(image_hw(&got[2]), (2, 8));
}

#[tokio::test]
async fn one_bad_item_fails_the_whole_request() {
    let refs = vec![image(data_url(&png(6, 4))), MediaRef::Image(Source::Base64("!!".into()))];
    assert_eq!(closed().load(refs).await.unwrap_err().status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn remote_urls_need_allow_remote() {
    for url in ["http://127.0.0.1:9/x.png", "https://example.invalid/x.png"] {
        let (status, message) = load_err(&closed(), image(url)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(message.starts_with("unsupported: ") && message.contains("--allow-remote-media"), "{message}");
    }
}

#[tokio::test]
async fn remote_urls_fetch_successful_responses_within_max_bytes() {
    let img = png(6, 4);
    let big = vec![0u8; 4096];
    let (served, served_big) = (img.clone(), big.clone());
    let app = axum::Router::new()
        .route("/a.png", get(move || async move { served }))
        .route("/big", get(move || async move { served_big }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let remote =
        MediaLoader::new(MediaPolicy { allow_remote: true, max_bytes: 1024, ..MediaPolicy::default() }).unwrap();
    let got = remote.load(vec![image(format!("{base}/a.png"))]).await.unwrap();
    assert_eq!(image_hw(&got[0]), (4, 6));

    let (status, message) = load_err(&remote, image(format!("{base}/missing"))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(message.contains("HTTP 404"), "{message}");

    assert_eq!(load_err(&remote, image(format!("{base}/big"))).await.0, StatusCode::PAYLOAD_TOO_LARGE);

    let (status, message) = load_err(&remote, image("http://127.0.0.1:9/x.png")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(message.starts_with("fetching http://127.0.0.1:9/x.png"), "{message}");
}
