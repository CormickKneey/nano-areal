//! Media referenced by requests and the policy for loading it.
//!
//! * `data:` URLs (base64) are always accepted;
//! * local paths (`file://...` or absolute) only under the directory given
//!   by `--allowed-local-media-path` (checked after resolving symlinks);
//! * `http(s)://` only with `--allow-remote-media` (off by default: a
//!   server that fetches arbitrary URLs is an SSRF vector).
//!
//! Every item is size-capped and decoded off the async runtime.

use std::path::{Path, PathBuf};
use std::time::Duration;

use archon_core::{Audio, Media, RgbImage, Video};
use base64::Engine as _;
use futures_util::future::try_join_all;

use crate::error::{ApiError, ApiResult};

/// Where the bytes of one image, frame or clip come from.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    /// `data:`, `file://`, absolute path, or `http(s)://`.
    Url(String),
    /// Raw base64 (Anthropic `{"type": "base64", "data": ...}`).
    Base64(String),
}

/// One media item of a request, in prompt order.
#[derive(Clone, Debug, PartialEq)]
pub enum MediaRef {
    Image(Source),
    /// A video given as its frames (sampled at `fps`), optionally with its
    /// soundtrack (a WAV clip starting with the first frame).
    Frames {
        frames: Vec<Source>,
        fps: f64,
        audio: Option<Source>,
    },
    /// A WAV clip.
    Audio(Source),
}

#[derive(Clone, Debug)]
pub struct MediaPolicy {
    pub allow_remote: bool,
    /// Canonical directory local paths must resolve into (`None`: no local paths).
    pub local_root: Option<PathBuf>,
    /// Largest encoded item (one image or frame).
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
    /// Allow local paths under `root` (canonicalized here).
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

    /// Load and decode all items concurrently, keeping their order.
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

/// `%XX` escapes of a `file://` URL path.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn png(w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgb);
        let mut wr = enc.write_header().unwrap();
        wr.write_image_data(&vec![200; (w * h * 3) as usize]).unwrap();
        wr.finish().unwrap();
        out
    }

    fn data_url(bytes: &[u8]) -> String {
        format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes))
    }

    #[tokio::test]
    async fn sources_follow_the_policy() {
        let dir = std::env::temp_dir().join(format!("archon-media-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = png(6, 4);
        std::fs::write(dir.join("a b.png"), &img).unwrap();
        let outside = std::env::temp_dir().join(format!("archon-outside-{}.png", std::process::id()));
        std::fs::write(&outside, &img).unwrap();

        let closed = MediaLoader::new(MediaPolicy::default()).unwrap();
        let got = closed.load(vec![MediaRef::Image(Source::Url(data_url(&img)))]).await.unwrap();
        assert!(matches!(&got[0], Media::Image(i) if i.hw() == (4, 6)));
        let local = MediaRef::Image(Source::Url(dir.join("a b.png").display().to_string()));
        assert!(closed.load(vec![local.clone()]).await.unwrap_err().message.contains("--allowed-local-media-path"));
        let remote = MediaRef::Image(Source::Url("http://127.0.0.1:9/x.png".into()));
        assert!(closed.load(vec![remote]).await.unwrap_err().message.contains("--allow-remote-media"));

        let open = MediaLoader::new(MediaPolicy::default().with_local_root(&dir).unwrap()).unwrap();
        open.load(vec![local]).await.unwrap();
        let url = format!("file://{}", dir.join("a%20b.png").display());
        open.load(vec![MediaRef::Image(Source::Url(url))]).await.unwrap();
        // Escapes through `..` and paths outside the root are refused.
        for p in [dir.join("../").join(outside.file_name().unwrap()), outside.clone()] {
            let r = MediaRef::Image(Source::Url(p.display().to_string()));
            assert!(open.load(vec![r]).await.unwrap_err().message.contains("not under"), "{p:?}");
        }

        let frames = MediaRef::Frames { frames: vec![Source::Url(data_url(&img)); 3], fps: 2.0, audio: None };
        let got = open.load(vec![frames]).await.unwrap();
        assert!(matches!(&got[0], Media::Video(v) if v.frames.len() == 3 && v.fps == 2.0 && v.audio.is_none()));
        let mixed = MediaRef::Frames {
            frames: vec![Source::Url(data_url(&img)), Source::Url(data_url(&png(4, 4)))],
            fps: 2.0,
            audio: None,
        };
        assert!(open.load(vec![mixed]).await.is_err());

        // Audio: WAV only, the same source policy.
        let clip = Audio::new((0..8000).map(|i| (i as f32 * 0.05).sin() * 0.5).collect(), 16_000).unwrap();
        let wav = archon_media::audio::encode_wav_pcm16(&clip);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&wav);
        std::fs::write(dir.join("a.wav"), &wav).unwrap();
        let got = open
            .load(vec![
                MediaRef::Audio(Source::Base64(b64.clone())),
                MediaRef::Audio(Source::Url(dir.join("a.wav").display().to_string())),
                MediaRef::Frames {
                    frames: vec![Source::Url(data_url(&img)); 2],
                    fps: 2.0,
                    audio: Some(Source::Url(format!("data:audio/wav;base64,{b64}"))),
                },
            ])
            .await
            .unwrap();
        for m in &got {
            let a = match m {
                Media::Audio(a) => a,
                Media::Video(v) => v.audio.as_ref().unwrap(),
                _ => panic!("{m:?}"),
            };
            assert_eq!((a.samples.len(), a.sample_rate), (8000, 16_000));
        }
        let wav_local = MediaRef::Audio(Source::Url(dir.join("a.wav").display().to_string()));
        assert!(closed.load(vec![wav_local]).await.unwrap_err().message.contains("--allowed-local-media-path"));
        let not_wav = MediaRef::Audio(Source::Url(data_url(&img)));
        assert!(open.load(vec![not_wav]).await.unwrap_err().message.starts_with("audio:"));

        let small = MediaLoader::new(MediaPolicy { max_bytes: 16, ..MediaPolicy::default() }).unwrap();
        let err = small.load(vec![MediaRef::Image(Source::Url(data_url(&img)))]).await.unwrap_err();
        assert_eq!(err.status, axum::http::StatusCode::PAYLOAD_TOO_LARGE);
        assert!(closed.load(vec![MediaRef::Image(Source::Base64("!!".into()))]).await.is_err());
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_file(&outside).unwrap();
    }
}
