use std::path::{Path, PathBuf};
use std::time::Duration;

use archon_core::{Audio, Media, RgbImage, Video};
use base64::Engine as _;
use futures_util::future::try_join_all;

use crate::error::{ApiError, ApiResult};

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Url(String),
    Base64(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum MediaRef {
    Image(Source),
    Frames { frames: Vec<Source>, fps: f64, audio: Option<Source> },
    Audio(Source),
}

#[derive(Clone, Debug)]
pub struct MediaPolicy {
    pub allow_remote: bool,
    pub local_root: Option<PathBuf>,
    pub max_bytes: usize,
    pub max_frames: usize,
    pub timeout: Duration,
}

impl Default for MediaPolicy {
    fn default() -> Self {
        Self {
            allow_remote: false,
            local_root: None,
            max_bytes: 32 << 20,
            max_frames: 768,
            timeout: Duration::from_secs(30),
        }
    }
}

impl MediaPolicy {
    pub fn with_local_root(mut self, root: impl AsRef<Path>) -> std::io::Result<Self> {
        self.local_root = Some(std::fs::canonicalize(root)?);
        Ok(self)
    }
}

pub struct MediaLoader {
    policy: MediaPolicy,
    http: reqwest::Client,
}

impl MediaLoader {
    pub fn new(policy: MediaPolicy) -> archon_core::Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(policy.timeout)
            .build()
            .map_err(|e| archon_core::Error::config(format!("http client: {e}")))?;
        Ok(Self { policy, http })
    }

    pub fn policy(&self) -> &MediaPolicy {
        &self.policy
    }

    pub async fn load(&self, refs: Vec<MediaRef>) -> ApiResult<Vec<Media>> {
        try_join_all(refs.into_iter().map(|r| self.load_one(r))).await
    }

    async fn load_one(&self, r: MediaRef) -> ApiResult<Media> {
        match r {
            MediaRef::Image(src) => Ok(Media::Image(self.image(src).await?)),
            MediaRef::Frames { frames, fps, audio } => {
                if frames.is_empty() || frames.len() > self.policy.max_frames {
                    return Err(ApiError::invalid(format!(
                        "a video needs 1..={} frames, got {}",
                        self.policy.max_frames,
                        frames.len()
                    )));
                }
                let (frames, audio) =
                    tokio::try_join!(try_join_all(frames.into_iter().map(|s| self.image(s))), async {
                        match audio {
                            Some(src) => self.audio(src).await.map(Some),
                            None => Ok(None),
                        }
                    })?;
                let video = Video::new(frames, fps)?;
                Ok(Media::Video(match audio {
                    Some(a) => video.with_audio(a),
                    None => video,
                }))
            }
            MediaRef::Audio(src) => Ok(Media::Audio(self.audio(src).await?)),
        }
    }

    async fn audio(&self, src: Source) -> ApiResult<Audio> {
        let bytes = self.bytes(src).await?;
        tokio::task::spawn_blocking(move || archon_media::decode_wav(&bytes))
            .await
            .map_err(|e| ApiError::internal(format!("audio decode task: {e}")))?
            .map_err(|e| ApiError::invalid(format!("audio: {e}")))
    }

    async fn image(&self, src: Source) -> ApiResult<RgbImage> {
        let bytes = self.bytes(src).await?;
        tokio::task::spawn_blocking(move || archon_media::decode_image(&bytes))
            .await
            .map_err(|e| ApiError::internal(format!("image decode task: {e}")))?
            .map_err(|e| ApiError::invalid(format!("image: {e}")))
    }

    async fn bytes(&self, src: Source) -> ApiResult<Vec<u8>> {
        let url = match src {
            Source::Base64(data) => return self.base64(&data),
            Source::Url(url) => url,
        };
        if let Some(rest) = url.strip_prefix("data:") {
            let (header, data) =
                rest.split_once(',').ok_or_else(|| ApiError::invalid("data URL without a ',' separator"))?;
            if !header.to_ascii_lowercase().ends_with(";base64") {
                return Err(ApiError::invalid("data URLs must be base64-encoded (data:<type>;base64,...)"));
            }
            return self.base64(data);
        }
        if url.starts_with("http://") || url.starts_with("https://") {
            return self.remote(&url).await;
        }
        if let Some(path) = url.strip_prefix("file://") {
            return self.local(&percent_decode(path)?).await;
        }
        if url.starts_with('/') {
            return self.local(&url).await;
        }
        let shown: String = url.chars().take(40).collect();
        Err(ApiError::invalid(format!("media URL {shown:?}: expected data:, file://, an absolute path or http(s)://")))
    }

    fn base64(&self, data: &str) -> ApiResult<Vec<u8>> {
        if data.len() / 4 * 3 > self.policy.max_bytes + 3 {
            return Err(self.too_large());
        }
        let engine = base64::engine::general_purpose::STANDARD_PAD_INDIFFERENT;
        let decoded = if data.bytes().any(|b| b.is_ascii_whitespace()) {
            let compact: Vec<u8> = data.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
            engine.decode(compact)
        } else {
            engine.decode(data)
        };
        decoded.map_err(|e| ApiError::invalid(format!("base64 media: {e}")))
    }

    async fn local(&self, path: &str) -> ApiResult<Vec<u8>> {
        let Some(root) = &self.policy.local_root else {
            return Err(ApiError::unsupported("local media paths (start the server with --allowed-local-media-path)"));
        };
        let denied = || ApiError::invalid(format!("media path {path} is not under the allowed media directory"));
        let real = tokio::fs::canonicalize(path).await.map_err(|_| denied())?;
        if !real.starts_with(root) {
            return Err(denied());
        }
        let meta = tokio::fs::metadata(&real).await.map_err(|_| denied())?;
        if !meta.is_file() {
            return Err(denied());
        }
        if meta.len() > self.policy.max_bytes as u64 {
            return Err(self.too_large());
        }
        tokio::fs::read(&real).await.map_err(|e| ApiError::invalid(format!("media path {path}: {e}")))
    }

    async fn remote(&self, url: &str) -> ApiResult<Vec<u8>> {
        if !self.policy.allow_remote {
            return Err(ApiError::unsupported("remote media URLs (start the server with --allow-remote-media)"));
        }
        let fail = |e: reqwest::Error| ApiError::invalid(format!("fetching {url}: {e}"));
        let mut resp = self.http.get(url).send().await.map_err(fail)?;
        if !resp.status().is_success() {
            return Err(ApiError::invalid(format!("fetching {url}: HTTP {}", resp.status())));
        }
        if resp.content_length().is_some_and(|n| n > self.policy.max_bytes as u64) {
            return Err(self.too_large());
        }
        let mut out = Vec::new();
        while let Some(chunk) = resp.chunk().await.map_err(fail)? {
            out.extend_from_slice(&chunk);
            if out.len() > self.policy.max_bytes {
                return Err(self.too_large());
            }
        }
        Ok(out)
    }

    fn too_large(&self) -> ApiError {
        ApiError::new(
            axum::http::StatusCode::PAYLOAD_TOO_LARGE,
            format!("media item larger than {} bytes", self.policy.max_bytes),
        )
    }
}

fn percent_decode(s: &str) -> ApiResult<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = s.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok());
            out.push(hex.ok_or_else(|| ApiError::invalid(format!("bad escape in file URL {s:?}")))?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| ApiError::invalid(format!("file URL {s:?} is not UTF-8")))
}
