mod common;

use std::sync::Arc;

use archon_server::ServerConfig;
use axum::routing::get;
use common::*;
use serde_json::{Value, json};

const KEY: &str = "sekret";

fn keyed() -> ServerConfig {
    ServerConfig { model_name: "tiny".into(), api_key: Some(KEY.into()), ..ServerConfig::default() }
}

async fn status_of(r: reqwest::RequestBuilder) -> u16 {
    r.send().await.unwrap().status().as_u16()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn api_keys_must_match_exactly() {
    let s = start_with(keyed(), None).await;
    let body = text_chat(json!({"max_tokens": 1}));
    let url = format!("{}/v1/chat/completions", s.url);
    let post = || s.http.post(&url).json(&body);
    let cases: [(Vec<(&str, &str)>, u16); 12] = [
        (vec![], 401),
        (vec![("authorization", "Bearer sekret")], 200),
        (vec![("x-api-key", "sekret")], 200),
        (vec![("authorization", "Bearer  sekret ")], 200),
        (vec![("authorization", "Bearer wrong")], 401),
        (vec![("authorization", "Bearer sekre")], 401),
        (vec![("authorization", "Bearer sekrets")], 401),
        (vec![("authorization", "Bearer ")], 401),
        (vec![("authorization", "bearer sekret")], 401),
        (vec![("authorization", "sekret")], 401),
        (vec![("x-api-key", "SEKRET")], 401),
        (vec![("authorization", "Bearer wrong"), ("x-api-key", "sekret")], 200),
    ];
    for (headers, want) in cases {
        let mut r = post();
        for (k, v) in &headers {
            r = r.header(*k, *v);
        }
        assert_eq!(status_of(r).await, want, "{headers:?}");
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unauthorized_requests_get_the_path_dialect() {
    let s = start_with(keyed(), None).await;
    for path in ["/v1/chat/completions", "/tokenize", "/detokenize"] {
        let r = s.http.post(format!("{}{path}", s.url)).json(&json!({})).send().await.unwrap();
        let status = r.status().as_u16();
        let body: Value = r.json().await.unwrap();
        assert_openai_error(status, &body, 401, "invalid or missing API key");
        assert_eq!(body["error"]["type"], "authentication_error");
    }
    let r = s.http.get(format!("{}/v1/models", s.url)).send().await.unwrap();
    assert_eq!(r.status(), 401);
    assert_eq!(r.json::<Value>().await.unwrap()["error"]["type"], "authentication_error");
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let r = s.http.post(format!("{}{path}", s.url)).json(&json!({})).send().await.unwrap();
        let status = r.status().as_u16();
        let body: Value = r.json().await.unwrap();
        assert_anthropic_error(status, &body, 401, "authentication_error", "invalid or missing API key");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn without_a_key_the_api_is_open() {
    let s = start().await;
    let (status, r) = s.post("/v1/chat/completions", &text_chat(json!({"max_tokens": 1}))).await;
    assert_eq!(status, 200, "{r}");
    let (status, r) = s.post_with("/tokenize", &[("authorization", "Bearer anything")], &json!({"prompt": "a"})).await;
    assert_eq!(status, 200, "{r}");
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn health_version_and_metrics_are_unguarded() {
    let s = start_with(keyed(), None).await;
    let r = s.http.get(format!("{}/health", s.url)).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.text().await.unwrap(), "");
    let r = s.http.get(format!("{}/version", s.url)).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.json::<Value>().await.unwrap(), json!({"version": env!("CARGO_PKG_VERSION")}));

    let body = text_chat(json!({"max_tokens": 4, "ignore_eos": true}));
    let r = s.http.post(format!("{}/v1/chat/completions", s.url)).bearer_auth(KEY).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    s.wait_idle().await;
    let r = s.http.get(format!("{}/metrics", s.url)).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["content-type"], "text/plain; version=0.0.4");
    let text = r.text().await.unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 40, "{text}");
    for pair in lines.chunks(2) {
        let (kind_line, value_line) = (pair[0], pair[1]);
        let mut kind = kind_line.strip_prefix("# TYPE ").unwrap().split(' ');
        let (name, kind) = (kind.next().unwrap(), kind.next().unwrap());
        assert!(name.starts_with("archon_"), "{name}");
        assert!(kind == "gauge" || kind == "counter", "{kind_line}");
        assert!(kind == "gauge" || name.ends_with("_total"), "{name}");
        let value = value_line.strip_prefix(name).unwrap().trim();
        value.parse::<u64>().unwrap();
    }
    let info = s.state.engine.info();
    let stats = s.state.engine.stats();
    for want in [
        "archon_generation_tokens_total 4".to_string(),
        format!("archon_max_model_len {}", info.max_model_len),
        format!("archon_kv_blocks_total {}", stats.kv_blocks_total),
        "archon_requests_running 0".to_string(),
        "archon_requests_waiting 0".to_string(),
        format!("archon_prompt_tokens_total {}", stats.prompt_tokens),
    ] {
        assert!(lines.contains(&want.as_str()), "{want} not in {text}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn extra_routes_share_the_api_guard() {
    let extra = || axum::Router::new().route("/v1/extra", get(|| async { "extra" }));
    let s = Launch { config: keyed(), extra: extra(), ..Launch::default() }.start().await;
    let url = format!("{}/v1/extra", s.url);
    let r = s.http.get(&url).send().await.unwrap();
    assert_eq!(r.status(), 401);
    assert_eq!(r.json::<Value>().await.unwrap()["error"]["type"], "authentication_error");
    let r = s.http.get(&url).header("x-api-key", KEY).send().await.unwrap();
    assert_eq!((r.status().as_u16(), r.text().await.unwrap()), (200, "extra".to_string()));
    assert_eq!(status_of(s.http.get(format!("{}/health", s.url))).await, 200);

    let open = Launch { extra: extra(), ..Launch::default() }.start().await;
    assert_eq!(status_of(open.http.get(format!("{}/v1/extra", open.url))).await, 200);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bodies_over_the_limit_are_too_large() {
    let config = ServerConfig { model_name: "tiny".into(), max_body_bytes: 4096, ..ServerConfig::default() };
    let s = start_with(config, None).await;
    let fits = text_chat(json!({"max_tokens": 1, "pad": "x".repeat(3000)}));
    let (status, r) = s.post("/v1/chat/completions", &fits).await;
    assert_eq!(status, 200, "{r}");
    let big = text_chat(json!({"max_tokens": 1, "pad": "x".repeat(5000)}));
    for path in ["/v1/chat/completions", "/v1/messages", "/tokenize"] {
        assert_eq!(status_of(s.http.post(format!("{}{path}", s.url)).json(&big)).await, 413, "{path}");
    }
    s.wait_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn router_and_serve_expose_the_same_api() {
    let base = start().await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let served = tokio::spawn(archon_server::serve(listener, Arc::clone(&base.state), async {
        let _ = stopped.await;
    }));
    let routed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let routed_url = format!("http://{}", routed.local_addr().unwrap());
    let app = archon_server::router(Arc::clone(&base.state));
    tokio::spawn(async move { axum::serve(routed, app).await });
    let http = reqwest::Client::new();
    for url in [&url, &routed_url] {
        assert_eq!(status_of(http.get(format!("{url}/health"))).await, 200);
        let models: Value = http.get(format!("{url}/v1/models")).send().await.unwrap().json().await.unwrap();
        assert_eq!(models["data"][0]["id"], "tiny");
        assert_eq!(status_of(http.get(format!("{url}/v1/unknown"))).await, 404);
        assert_eq!(status_of(http.get(format!("{url}/v1/chat/completions"))).await, 405);
    }
    stop.send(()).unwrap();
    served.await.unwrap().unwrap();
}
