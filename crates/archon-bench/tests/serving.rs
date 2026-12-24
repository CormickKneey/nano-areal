use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use archon_bench::client::{Sample, stream_chat};
use archon_bench::corpus::Corpus;
use archon_bench::serve::percentile;
use archon_bench::{Level, ServeConfig, ServeReport, markdown, run_serve};
use base64::Engine as _;
use serde_json::{Map, Value, json};

#[derive(Clone)]
enum Reply {
    Sse(Vec<String>),
    Trickle(Vec<String>),
    Raw(String),
    Status(u16, String),
}

struct Received {
    path: String,
    body: Vec<u8>,
}

struct Mock {
    url: String,
    received: Arc<Mutex<Vec<Received>>>,
}

impl Mock {
    fn start(reply: impl Fn(usize) -> Reply + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let received = Arc::new(Mutex::new(Vec::new()));
        let (log, reply) = (received.clone(), Arc::new(reply));
        std::thread::spawn(move || {
            for sock in listener.incoming() {
                let (log, reply) = (log.clone(), reply.clone());
                std::thread::spawn(move || serve_one(sock.unwrap(), &log, reply.as_ref()));
            }
        });
        Self { url, received }
    }

    fn bodies(&self) -> Vec<Value> {
        self.received.lock().unwrap().iter().map(|r| serde_json::from_slice(&r.body).unwrap()).collect()
    }

    fn paths(&self) -> Vec<String> {
        self.received.lock().unwrap().iter().map(|r| r.path.clone()).collect()
    }
}

fn serve_one(sock: TcpStream, log: &Mutex<Vec<Received>>, reply: &(dyn Fn(usize) -> Reply + Send + Sync)) {
    let mut reader = BufReader::new(sock.try_clone().unwrap());
    let mut request_line = String::new();
    reader.read_line(&mut request_line).unwrap();
    let path = request_line.split_whitespace().nth(1).unwrap_or_default().to_string();
    let mut len = 0;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            len = v.trim().parse().unwrap();
        }
    }
    let mut body = vec![0; len];
    reader.read_exact(&mut body).unwrap();
    let index = {
        let mut log = log.lock().unwrap();
        log.push(Received { path, body });
        log.len() - 1
    };
    let mut sock = sock;
    let sse = |events: &[String]| events.iter().map(|e| format!("data: {e}\r\n\r\n")).collect::<String>();
    let _ = match reply(index) {
        Reply::Sse(events) => write!(sock, "{}{}", head(200, "text/event-stream"), sse(&events)),
        Reply::Trickle(events) => {
            let _ = write!(sock, "{}", head(200, "text/event-stream"));
            for piece in sse(&events).as_bytes().chunks(7) {
                let _ = sock.write_all(piece).and_then(|_| sock.flush());
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(())
        }
        Reply::Raw(body) => write!(sock, "{}{body}", head(200, "text/event-stream")),
        Reply::Status(code, text) => write!(sock, "{}{text}", head(code, "text/plain")),
    };
}

fn head(code: u16, content_type: &str) -> String {
    format!("HTTP/1.1 {code} X\r\ncontent-type: {content_type}\r\nconnection: close\r\n\r\n")
}

fn delta(text: &str) -> String {
    json!({"choices": [{"delta": {"content": text}}]}).to_string()
}

fn usage(prompt: u64, completion: u64) -> String {
    json!({"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}).to_string()
}

fn events(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

fn chat(reply: Reply) -> (Mock, anyhow::Result<Sample>) {
    let mock = Mock::start(move |_| reply.clone());
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let out = rt.block_on(stream_chat(&client(), &format!("{}/", mock.url), br#"{"probe":1}"#.to_vec()));
    (mock, out)
}

fn chat_err(reply: Reply) -> String {
    format!("{:#}", chat(reply).1.unwrap_err())
}

#[test]
fn stream_chat_posts_the_body_to_chat_completions() {
    let (mock, s) = chat(Reply::Sse(vec![delta("x"), "[DONE]".into()]));
    s.unwrap();
    assert_eq!(mock.paths(), ["/v1/chat/completions"]);
    assert_eq!(mock.bodies(), [json!({"probe": 1})]);
}

#[test]
fn stream_chat_reassembles_split_sse_frames() {
    let (_, s) = chat(Reply::Trickle(vec![
        json!({"choices": [{"delta": {"role": "assistant"}}]}).to_string(),
        delta("Hel"),
        delta("lo"),
        delta("!"),
        usage(901, 4),
        "[DONE]".into(),
    ]));
    let s = s.unwrap();
    assert_eq!((s.head.as_str(), s.chunks), ("Hello!", 3));
    assert_eq!((s.prompt_tokens, s.completion_tokens), (Some(901), Some(4)));
    assert!(s.ttft > 0.0 && s.last > s.ttft && s.e2e >= s.last, "{s:?}");
    assert_eq!(s.output_tokens(), 4);
    assert_eq!(s.decode_tps(), Some(3.0 / (s.last - s.ttft)));
}

#[test]
fn stream_chat_counts_reasoning_deltas_as_content() {
    let (_, s) = chat(Reply::Sse(vec![
        json!({"choices": [{"delta": {"reasoning_content": "think "}}]}).to_string(),
        json!({"choices": [{"delta": {"reasoning": "more "}}]}).to_string(),
        json!({"choices": [{"delta": {"content": ""}}]}).to_string(),
        delta("answer"),
        "[DONE]".into(),
    ]));
    let s = s.unwrap();
    assert_eq!((s.head.as_str(), s.chunks), ("think more answer", 3));
    assert_eq!((s.prompt_tokens, s.completion_tokens, s.output_tokens()), (None, None, 3));
}

#[test]
fn stream_chat_ignores_non_data_lines_and_stops_at_done() {
    let body = format!(
        ": keep-alive\r\n\r\nevent: message\r\ndata: {}\r\n\r\ndata:[DONE]\r\n\r\ndata: not json after done\r\n\r\n",
        delta("a")
    );
    let (_, s) = chat(Reply::Raw(body));
    let s = s.unwrap();
    assert_eq!((s.head.as_str(), s.chunks), ("a", 1));
}

#[test]
fn stream_chat_ends_at_connection_close_without_done() {
    let (_, s) = chat(Reply::Sse(vec![delta("a"), delta("b")]));
    assert_eq!(s.unwrap().chunks, 2);
}

#[test]
fn stream_chat_keeps_the_first_80_characters_as_head() {
    let pieces: Vec<String> = (0..30).map(|i| delta(&format!("{i:02}é,"))).collect();
    let (_, s) = chat(Reply::Sse(pieces));
    let s = s.unwrap();
    let all: String = (0..30).map(|i| format!("{i:02}é,")).collect();
    assert_eq!(s.head, all.chars().take(80).collect::<String>());
    assert_eq!(s.chunks, 30);
}

#[test]
fn stream_chat_rejects_failed_streams() {
    let truncated = format!("HTTP 400 Bad Request: {}", "x".repeat(300));
    let cases = [
        (Reply::Sse(events(&[r#"{"error":{"message":"boom"}}"#])), "server error: {\"message\":\"boom\"}"),
        (Reply::Sse(events(&["{not json"])), "bad SSE json: {not json"),
        (Reply::Sse(vec![usage(5, 0), "[DONE]".into()]), "no content tokens streamed"),
        (Reply::Sse(vec![]), "no content tokens streamed"),
        (Reply::Status(503, "overloaded".into()), "HTTP 503 Service Unavailable: overloaded"),
        (Reply::Status(400, "x".repeat(400)), truncated.as_str()),
    ];
    for (reply, want) in cases {
        let e = chat_err(reply);
        assert!(e.contains(want), "{e} lacks {want}");
    }
    assert!(!chat_err(Reply::Status(400, "x".repeat(400))).contains(&"x".repeat(301)));
}

#[test]
fn sample_counts_usage_tokens_over_streamed_chunks() {
    let s =
        |chunks, completion_tokens, ttft, last| Sample { chunks, completion_tokens, ttft, last, ..Sample::default() };
    assert_eq!(s(3, Some(7), 1.0, 2.0).output_tokens(), 7);
    assert_eq!(s(3, None, 1.0, 2.0).output_tokens(), 3);
    assert_eq!(s(3, Some(7), 1.0, 3.0).decode_tps(), Some(3.0));
    assert_eq!(s(5, None, 1.0, 3.0).decode_tps(), Some(2.0));
    assert_eq!(s(1, None, 1.0, 3.0).decode_tps(), None);
    assert_eq!(s(4, None, 2.0, 2.0).decode_tps(), None);
    assert_eq!(s(0, None, 0.0, 0.0).decode_tps(), None);
}

#[test]
fn percentile_is_nearest_rank() {
    let xs = [5.0, 1.0, 3.0, 2.0, 4.0];
    let cases = [(0.0, 1.0), (20.0, 1.0), (21.0, 2.0), (50.0, 3.0), (95.0, 5.0), (100.0, 5.0)];
    for (p, want) in cases {
        assert_eq!(percentile(&xs, p), want, "p{p}");
    }
    assert_eq!(percentile(&[7.0], 95.0), 7.0);
    assert_eq!(percentile(&[2.0, f64::INFINITY, 1.0], 100.0), f64::INFINITY);
}

fn config(url: &str) -> ServeConfig {
    ServeConfig {
        url: url.into(),
        model: "m".into(),
        label: "mock".into(),
        concurrency: vec![1, 3],
        requests: None,
        warmup: 1,
        width: 48,
        height: 32,
        prompt: "describe".into(),
        max_tokens: 9,
        extra: Map::new(),
        pid: None,
        seed: 5,
        timeout: Duration::from_secs(30),
    }
}

fn streaming(reply_text: &'static str) -> impl Fn(usize) -> Reply + Send + Sync {
    move |_| Reply::Sse(vec![delta(reply_text), delta(" more"), usage(77, 2), "[DONE]".into()])
}

fn trickling(reply_text: &'static str) -> impl Fn(usize) -> Reply + Send + Sync {
    move |_| Reply::Trickle(vec![delta(reply_text), delta(" more"), usage(77, 2), "[DONE]".into()])
}

#[test]
fn requests_per_level_default_to_twice_the_concurrency_at_least_four() {
    let mut cfg = config("http://unused");
    for (c, want) in [(1, 4), (2, 4), (3, 6), (8, 16)] {
        assert_eq!(cfg.requests_at(c), want, "c={c}");
    }
    cfg.requests = Some(1);
    assert_eq!(cfg.requests_at(8), 1);
}

#[test]
fn serve_rejects_empty_or_zero_concurrency() {
    let mock = Mock::start(streaming("hi"));
    for levels in [vec![], vec![2, 0]] {
        let cfg = ServeConfig { concurrency: levels, ..config(&mock.url) };
        let e = format!("{:#}", run_serve(&cfg).unwrap_err());
        assert!(e.contains("concurrency levels must be >= 1"), "{e}");
    }
    assert!(mock.paths().is_empty());
}

#[test]
fn serve_sends_one_corpus_image_per_request() {
    let mock = Mock::start(streaming("hi"));
    let mut cfg = config(&mock.url);
    cfg.extra = Map::from_iter([("top_k".to_string(), json!(1)), ("temperature".to_string(), json!(0.5))]);
    let report = run_serve(&cfg).unwrap();
    let total = 1 + 4 + 6;
    let corpus = Corpus::generate(total, 48, 32, 5);
    assert_eq!(report.corpus_sha256, corpus.sha256);
    let bodies = mock.bodies();
    assert_eq!(bodies.len(), total);
    let mut urls: Vec<String> =
        bodies.iter().map(|b| b["messages"][0]["content"][0]["image_url"]["url"].as_str().unwrap().into()).collect();
    let mut want: Vec<String> = corpus
        .pngs
        .iter()
        .map(|p| format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(p)))
        .collect();
    assert_eq!(urls[0], want[0]);
    urls.sort();
    want.sort();
    assert_eq!(urls, want);
    for b in &bodies {
        assert_eq!(b["model"], "m");
        assert_eq!((b["stream"].clone(), b["stream_options"].clone()), (json!(true), json!({"include_usage": true})));
        assert_eq!(
            (b["max_tokens"].clone(), b["temperature"].clone(), b["top_k"].clone()),
            (json!(9), json!(0.5), json!(1))
        );
        assert_eq!(b["messages"][0]["role"], "user");
        assert_eq!(b["messages"][0]["content"][1], json!({"type": "text", "text": "describe"}));
    }
}

#[test]
fn serve_reports_one_level_per_concurrency() {
    let mock = Mock::start(streaming("hi"));
    let cfg = config(&mock.url);
    let report = run_serve(&cfg).unwrap();
    assert_eq!((report.label.as_str(), report.model.as_str(), report.url.as_str()), ("mock", "m", mock.url.as_str()));
    assert_eq!((report.image.as_str(), report.prompt.as_str(), report.max_tokens), ("48x32 png", "describe", 9));
    assert_eq!((report.device.as_deref(), report.sample_head.as_str()), (None, "hi more"));
    assert_eq!((report.idle_footprint_bytes, report.peak_footprint_bytes), (None, None));
    assert_eq!(report.levels.iter().map(|l| (l.concurrency, l.requests)).collect::<Vec<_>>(), [(1, 4), (3, 6)]);
    for l in &report.levels {
        assert_eq!((l.errors, l.first_error.as_deref(), l.peak_footprint_bytes), (0, None, None));
        assert_eq!((l.prompt_tokens_mean, l.output_tokens_mean), (Some(77.0), 2.0));
        assert!(l.wall_s > 0.0 && l.ttft_p50_s > 0.0 && l.ttft_p50_s <= l.ttft_p95_s && l.ttft_mean_s > 0.0);
        assert!(l.e2e_p50_s >= l.ttft_p50_s);
        assert_eq!(l.output_tps, 2.0 * l.requests as f64 / l.wall_s);
    }
    let parsed: ServeReport = serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
    assert_eq!(parsed.levels.len(), 2);
}

#[test]
fn serve_samples_memory_of_the_server_pid() {
    let mock = Mock::start(trickling("hi"));
    let cfg = ServeConfig { pid: Some(std::process::id() as i32), concurrency: vec![2], ..config(&mock.url) };
    let report = run_serve(&cfg).unwrap();
    assert!(report.idle_footprint_bytes.unwrap() > 0);
    let level_peak = report.levels[0].peak_footprint_bytes;
    assert!(level_peak.is_some_and(|p| p > 0));
    assert_eq!(report.peak_footprint_bytes, level_peak);
}

#[test]
fn serve_counts_failed_requests_per_level() {
    let mock = Mock::start(|i| if i == 2 { Reply::Status(500, "bad".into()) } else { streaming("ok")(i) });
    let cfg = ServeConfig { concurrency: vec![1], ..config(&mock.url) };
    let level = &run_serve(&cfg).unwrap().levels[0];
    assert_eq!((level.requests, level.errors), (4, 1));
    assert!(level.first_error.as_deref().is_some_and(|e| e.contains("HTTP 500") && e.contains("bad")), "{level:?}");
    assert_eq!(level.output_tokens_mean, 2.0);
}

#[test]
fn serve_fails_when_a_whole_level_fails() {
    let mock = Mock::start(|i| if i == 0 { streaming("ok")(i) } else { Reply::Status(500, "down".into()) });
    let cfg = ServeConfig { concurrency: vec![2], requests: Some(3), ..config(&mock.url) };
    let e = format!("{:#}", run_serve(&cfg).unwrap_err());
    assert!(e.contains("all 3 requests failed at concurrency 2") && e.contains("down"), "{e}");
}

#[test]
fn serve_fails_when_warmup_fails() {
    let mock = Mock::start(|_| Reply::Status(503, "warming".into()));
    let e = format!("{:#}", run_serve(&config(&mock.url)).unwrap_err());
    assert!(e.contains("warmup request") && e.contains("HTTP 503"), "{e}");
    assert_eq!(mock.paths().len(), 1);
}

#[test]
fn serve_without_warmup_takes_the_head_from_the_first_level() {
    let mock = Mock::start(streaming("first"));
    let cfg = ServeConfig { warmup: 0, concurrency: vec![1], requests: Some(1), ..config(&mock.url) };
    let report = run_serve(&cfg).unwrap();
    assert_eq!(report.sample_head, "first more");
    assert_eq!(mock.paths().len(), 1);
}

fn level(concurrency: usize, decode: Option<f64>, prompt: Option<f64>, peak: Option<u64>) -> Level {
    Level {
        concurrency,
        requests: 4,
        errors: 1,
        wall_s: 2.0,
        ttft_p50_s: 0.12345,
        ttft_p95_s: 0.5,
        ttft_mean_s: 0.2,
        e2e_p50_s: 1.0,
        decode_tps_p50: decode,
        output_tps: 12.34,
        prompt_tokens_mean: prompt,
        output_tokens_mean: 9.6,
        peak_footprint_bytes: peak,
        first_error: None,
    }
}

#[test]
fn markdown_renders_one_row_per_level() {
    let report = ServeReport {
        label: "archon".into(),
        model: "m".into(),
        url: "u".into(),
        device: None,
        image: "1x1 png".into(),
        corpus_sha256: String::new(),
        prompt: String::new(),
        max_tokens: 1,
        extra: Map::new(),
        idle_footprint_bytes: None,
        peak_footprint_bytes: None,
        sample_head: String::new(),
        levels: vec![level(1, Some(41.26), Some(900.4), Some(3 << 29)), level(4, None, None, None)],
    };
    let table = markdown(&[report]);
    let lines: Vec<&str> = table.lines().collect();
    assert_eq!(lines.len(), 4);
    assert!(lines[0].starts_with("| engine | c | n | TTFT p50 (s) |"));
    assert!(lines[1].starts_with("|---|---:|"));
    assert_eq!(lines[2], "| archon | 1 | 4 | 0.123 | 0.500 | 41.3 | 12.3 | 900 | 10 | 1.50 | 1 |");
    assert_eq!(lines[3], "| archon | 4 | 4 | 0.123 | 0.500 | – | 12.3 | – | 10 | – | 1 |");
    assert_eq!(markdown(&[]).lines().count(), 2);
}
