use std::time::Instant;

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use serde_json::Value;

#[derive(Clone, Debug, Default)]
pub struct Sample {
    pub ttft: f64,
    pub last: f64,
    pub e2e: f64,
    pub chunks: u64,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub head: String,
}

impl Sample {
    pub fn output_tokens(&self) -> u64 {
        self.completion_tokens.unwrap_or(self.chunks)
    }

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
