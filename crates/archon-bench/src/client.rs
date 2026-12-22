//! One streaming `/v1/chat/completions` request, timed.

use std::time::Instant;

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use serde_json::Value;

/// Timings of one request, seconds relative to send.
#[derive(Clone, Debug, Default)]
pub struct Sample {
    /// First non-empty content (or reasoning) delta.
    pub ttft: f64,
    /// Last content delta.
    pub last: f64,
    /// Response stream closed.
    pub e2e: f64,
    /// Content-bearing SSE chunks (a fallback token count).
    pub chunks: u64,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    /// First characters of the generated text, for sanity checks.
    pub head: String,
}

impl Sample {
    pub fn output_tokens(&self) -> u64 {
        self.completion_tokens.unwrap_or(self.chunks)
    }

    /// Per-request decode rate after the first token.
    pub fn decode_tps(&self) -> Option<f64> {
        let n = self.output_tokens();
        (n > 1 && self.last > self.ttft).then(|| (n - 1) as f64 / (self.last - self.ttft))
    }
}

pub async fn stream_chat(client: &reqwest::Client, url: &str, body: Vec<u8>) -> Result<Sample> {
    let t0 = Instant::now();
    let resp = client
        .post(format!("{}/v1/chat/completions", url.trim_end_matches('/')))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .context("send")?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        bail!("HTTP {status}: {}", text.chars().take(300).collect::<String>());
    }
    let mut s = Sample::default();
    let mut first = None;
    let mut buf: Vec<u8> = Vec::new();
    let mut stream = resp.bytes_stream();
    'read: while let Some(bytes) = stream.next().await {
        buf.extend_from_slice(&bytes.context("read stream")?);
        while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim().strip_prefix("data:") else { continue };
            let data = data.trim();
            if data == "[DONE]" {
                break 'read;
            }
            let v: Value = serde_json::from_str(data).with_context(|| format!("bad SSE json: {data}"))?;
            if let Some(e) = v.get("error") {
                bail!("server error: {e}");
            }
            let now = t0.elapsed().as_secs_f64();
            if let Some(delta) = v.pointer("/choices/0/delta") {
                let text: String = ["content", "reasoning_content", "reasoning"]
                    .iter()
                    .filter_map(|k| delta.get(k).and_then(Value::as_str))
                    .collect();
                if !text.is_empty() {
                    first.get_or_insert(now);
                    s.last = now;
                    s.chunks += 1;
                    if s.head.chars().count() < 80 {
                        s.head.push_str(&text);
                    }
                }
            }
            if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
                s.prompt_tokens = u.get("prompt_tokens").and_then(Value::as_u64).or(s.prompt_tokens);
                s.completion_tokens = u.get("completion_tokens").and_then(Value::as_u64).or(s.completion_tokens);
            }
        }
    }
    s.e2e = t0.elapsed().as_secs_f64();
    s.ttft = first.context("no content tokens streamed")?;
    s.head = s.head.chars().take(80).collect();
    Ok(s)
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::time::Duration;

    use super::*;

    /// Serves one SSE response whose events are split across writes.
    fn mock(events: &'static [&'static str]) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut req = [0u8; 65536];
            let _ = sock.read(&mut req).unwrap();
            sock.write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n").unwrap();
            let body: String = events.iter().map(|e| format!("data: {e}\r\n\r\n")).collect();
            for piece in body.as_bytes().chunks(7) {
                sock.write_all(piece).unwrap();
                sock.flush().unwrap();
                std::thread::sleep(Duration::from_millis(2));
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn parses_split_sse_with_usage() {
        let url = mock(&[
            r#"{"choices":[{"delta":{"role":"assistant"}}]}"#,
            r#"{"choices":[{"delta":{"content":"Hel"}}]}"#,
            r#"{"choices":[{"delta":{"content":"lo"}}]}"#,
            r#"{"choices":[{"delta":{"content":"!"}}]}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":901,"completion_tokens":4}}"#,
            "[DONE]",
        ]);
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let s = stream_chat(&client, &url, b"{}".to_vec()).await.unwrap();
        assert_eq!(s.head, "Hello!");
        assert_eq!(s.chunks, 3);
        assert_eq!((s.prompt_tokens, s.completion_tokens), (Some(901), Some(4)));
        assert!(s.ttft > 0.0 && s.last > s.ttft && s.e2e >= s.last);
        assert!(s.decode_tps().unwrap() > 0.0);
    }

    #[tokio::test]
    async fn surfaces_stream_errors() {
        let url = mock(&[r#"{"error":{"message":"boom"}}"#]);
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let e = stream_chat(&client, &url, b"{}".to_vec()).await.unwrap_err();
        assert!(format!("{e:#}").contains("boom"), "{e:#}");
    }
}
