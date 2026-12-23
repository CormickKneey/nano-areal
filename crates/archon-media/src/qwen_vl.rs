//! The Qwen2-VL processor family, bit-exact with HF transformers.
//!
//! * Images: `Qwen2VLImageProcessor` (torchvision) / `Qwen2VLImageProcessorPil`,
//!   shared by Qwen2-VL, Qwen2.5-VL, Qwen3-VL and the Qwen Omni models (only
//!   config values differ: patch size, mean/std, pixel budget).
//! * Videos: [`VideoKind`] selects the frame sampling / resize algorithm:
//!   `Qwen3Vl` (`Qwen3VLVideoProcessor`) and `Qwen2Vl`
//!   (`Qwen2VLVideoProcessor`, used by Qwen2/2.5-VL and Qwen2.5-Omni). HF has
//!   no PIL video backend, so videos always use the torchvision arithmetic.
//!
//! Pipeline per item: decode (caller) -> [sample frames] -> `smart_resize`
//! -> bicubic resize -> rescale+normalize LUT -> patchify into rows ordered
//! `(t, h/m, w/m, m, m)` with features `(C, Tp, P, P)`, temporally padded by
//! repeating the last frame (an image is its own `Tp` frames).

use std::path::Path;

use archon_core::model::{MediaInput, MediaMeta, Modality};
use archon_core::{Error, HostTensor, Media, MediaProcessor, ProcessedMedia, Result, RgbImage, Video};
use serde_json::Value;

use crate::{ImageBackend, Normalizer, Resampler, invalid, resize_bicubic};

pub const OPENAI_CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const OPENAI_CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];
pub const IMAGENET_STANDARD_MEAN: [f64; 3] = [0.5; 3];
pub const IMAGENET_STANDARD_STD: [f64; 3] = [0.5; 3];

/// Patch geometry shared by the processor and the vision encoder.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Patching {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
}

impl Patching {
    /// Side alignment of resized frames (`patch * merge`).
    pub fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Features per patch row: `3 * Tp * P * P`.
    pub fn row_len(&self) -> usize {
        3 * self.temporal_patch_size * self.patch_size * self.patch_size
    }
}

/// Resize budget + pixel normalization (HF `size`, `image_mean`, ...).
#[derive(Clone, Debug, PartialEq)]
pub struct PixelConfig {
    pub patching: Patching,
    /// HF `size.shortest_edge`: minimum total pixels.
    pub min_pixels: usize,
    /// HF `size.longest_edge`: maximum total pixels.
    pub max_pixels: usize,
    pub mean: [f64; 3],
    pub std: [f64; 3],
    pub rescale_factor: f64,
}

impl PixelConfig {
    /// `Qwen2VLImageProcessor` class defaults.
    pub fn qwen2_vl_image() -> Self {
        Self {
            patching: Patching { patch_size: 14, temporal_patch_size: 2, merge_size: 2 },
            min_pixels: 56 * 56,
            max_pixels: 28 * 28 * 1280,
            mean: OPENAI_CLIP_MEAN,
            std: OPENAI_CLIP_STD,
            rescale_factor: 1.0 / 255.0,
        }
    }

    /// `Qwen2VLVideoProcessor` class defaults.
    pub fn qwen2_vl_video() -> Self {
        Self {
            patching: Patching { patch_size: 14, temporal_patch_size: 2, merge_size: 2 },
            min_pixels: 128 * 28 * 28,
            max_pixels: 768 * 28 * 28,
            mean: OPENAI_CLIP_MEAN,
            std: OPENAI_CLIP_STD,
            rescale_factor: 1.0 / 255.0,
        }
    }

    /// `Qwen3VLVideoProcessor` class defaults.
    pub fn qwen3_vl_video() -> Self {
        Self {
            patching: Patching { patch_size: 16, temporal_patch_size: 2, merge_size: 2 },
            min_pixels: 128 * 32 * 32,
            max_pixels: 32 * 32 * 768,
            mean: IMAGENET_STANDARD_MEAN,
            std: IMAGENET_STANDARD_STD,
            rescale_factor: 1.0 / 255.0,
        }
    }

    /// Overlay HF config keys on `self`. `legacy_pixels` honors the top-level
    /// `min_pixels` / `max_pixels` aliases (the image processor's `__init__`
    /// does; the Qwen3-VL video processor ignores them).
    fn overlay(mut self, v: &Value, legacy_pixels: bool) -> Result<Self> {
        for flag in ["do_resize", "do_rescale", "do_normalize"] {
            if v.get(flag).and_then(Value::as_bool) == Some(false) {
                return Err(Error::unsupported(format!("processor config {flag}=false")));
            }
        }
        if let Some(r) = v.get("resample").filter(|r| !r.is_null() && r.as_u64() != Some(3)) {
            return Err(Error::unsupported(format!("processor resample {r} (only bicubic = 3)")));
        }
        if let Some(size) = v.get("size").filter(|s| !s.is_null()) {
            let (Some(min), Some(max)) = (usize_key(size, "shortest_edge")?, usize_key(size, "longest_edge")?) else {
                return Err(Error::config(format!("processor size needs shortest_edge and longest_edge: {size}")));
            };
            (self.min_pixels, self.max_pixels) = (min, max);
        }
        if legacy_pixels {
            if let Some(min) = usize_key(v, "min_pixels")? {
                self.min_pixels = min;
            }
            if let Some(max) = usize_key(v, "max_pixels")? {
                self.max_pixels = max;
            }
        }
        let p = &mut self.patching;
        p.patch_size = usize_key(v, "patch_size")?.unwrap_or(p.patch_size);
        p.temporal_patch_size = usize_key(v, "temporal_patch_size")?.unwrap_or(p.temporal_patch_size);
        p.merge_size = usize_key(v, "merge_size")?.unwrap_or(p.merge_size);
        if let Some(m) = channels_key(v, "image_mean")? {
            self.mean = m;
        }
        if let Some(s) = channels_key(v, "image_std")? {
            self.std = s;
        }
        if let Some(r) = v.get("rescale_factor").and_then(Value::as_f64) {
            self.rescale_factor = r;
        }
        self.validate()?;
        Ok(self)
    }

    fn validate(&self) -> Result<()> {
        let p = &self.patching;
        if p.patch_size == 0 || p.temporal_patch_size == 0 || p.merge_size == 0 {
            return Err(Error::config(format!("degenerate patching {p:?}")));
        }
        if self.min_pixels == 0 || self.min_pixels > self.max_pixels {
            return Err(Error::config(format!("pixel budget {}..{}", self.min_pixels, self.max_pixels)));
        }
        // NaN rescale fails too.
        if self.std.contains(&0.0) || self.rescale_factor.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(Error::config(format!("normalization std {:?} rescale {}", self.std, self.rescale_factor)));
        }
        Ok(())
    }
}

/// Video sampling / resize algorithm, one per HF video processor class.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum VideoKind {
    /// `Qwen3VLVideoProcessor`: fps-driven uniform sampling, frame-aware
    /// `smart_resize`, per-step timestamps.
    Qwen3Vl,
    /// `Qwen2VLVideoProcessor`: frames used as given unless
    /// `do_sample_frames` (then `torch.arange` stepping), per-frame image
    /// `smart_resize`, no timestamps.
    Qwen2Vl,
}

impl VideoKind {
    pub fn hf_class(self) -> &'static str {
        match self {
            VideoKind::Qwen3Vl => "Qwen3VLVideoProcessor",
            VideoKind::Qwen2Vl => "Qwen2VLVideoProcessor",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct VideoConfig {
    pub kind: VideoKind,
    pub pixels: PixelConfig,
    /// Target sampling rate (frames per second of video).
    pub fps: f64,
    pub min_frames: usize,
    pub max_frames: usize,
    /// Sample frames at `fps`; otherwise every given frame is used.
    pub sample_frames: bool,
    /// Qwen-VL-utils per-frame pixel cap (HF `cap_pixels_per_frame`, default off).
    pub cap_pixels_per_frame: bool,
    pub max_video_tokens: usize,
}

impl VideoConfig {
    pub fn defaults(kind: VideoKind) -> Self {
        match kind {
            VideoKind::Qwen3Vl => Self {
                kind,
                pixels: PixelConfig::qwen3_vl_video(),
                fps: 2.0,
                min_frames: 4,
                max_frames: 768,
                sample_frames: true,
                cap_pixels_per_frame: false,
                max_video_tokens: 768,
            },
            VideoKind::Qwen2Vl => Self {
                kind,
                pixels: PixelConfig::qwen2_vl_video(),
                fps: 2.0,
                min_frames: 4,
                max_frames: 768,
                sample_frames: false,
                cap_pixels_per_frame: false,
                max_video_tokens: 128000,
            },
        }
    }

    /// Parse HF `video_preprocessor_config.json` for `kind`.
    pub fn from_json(kind: VideoKind, v: &Value) -> Result<Self> {
        if let Some(class) = v.get("video_processor_type").and_then(Value::as_str).filter(|c| *c != kind.hf_class()) {
            return Err(Error::unsupported(format!("video processor {class} (expected {})", kind.hf_class())));
        }
        if v.get("num_frames").is_some_and(|n| !n.is_null()) {
            return Err(Error::unsupported("video processor num_frames (fps sampling only)"));
        }
        let mut c = Self::defaults(kind);
        c.pixels = c.pixels.overlay(v, kind == VideoKind::Qwen2Vl)?;
        if let Some(fps) = v.get("fps").and_then(Value::as_f64) {
            c.fps = fps;
        }
        c.min_frames = usize_key(v, "min_frames")?.unwrap_or(c.min_frames);
        c.max_frames = usize_key(v, "max_frames")?.unwrap_or(c.max_frames);
        if let Some(s) = v.get("do_sample_frames").and_then(Value::as_bool) {
            c.sample_frames = s;
        }
        if let Some(cap) = v.get("cap_pixels_per_frame").and_then(Value::as_bool) {
            c.cap_pixels_per_frame = cap;
        }
        c.max_video_tokens = usize_key(v, "max_video_tokens")?.unwrap_or(c.max_video_tokens);
        if !(c.fps.is_finite() && c.fps > 0.0) || c.min_frames == 0 || c.min_frames > c.max_frames {
            return Err(Error::config(format!(
                "video sampling fps {} frames {}..{}",
                c.fps, c.min_frames, c.max_frames
            )));
        }
        Ok(c)
    }

    /// Source frame indices to keep (HF `sample_frames`).
    ///
    /// * `Qwen3Vl`: `n = trunc(total / src_fps * fps)` clamped to
    ///   `[min_frames, max_frames]` and `total`, then
    ///   `np.linspace(0, total - 1, n).round()` (half to even).
    /// * `Qwen2Vl`: `n = total / src_fps * fps` clamped likewise (`max_frames`
    ///   first floored to a multiple of `Tp`), floored to a multiple of `Tp`,
    ///   then `torch.arange(0, total, total / n).int()` (f32 values).
    pub fn frame_indices(&self, total: usize, src_fps: f64) -> Vec<usize> {
        if !self.sample_frames {
            return (0..total).collect();
        }
        match self.kind {
            VideoKind::Qwen3Vl => {
                let n = (total as f64 / src_fps * self.fps) as usize;
                let n = n.max(self.min_frames).min(self.max_frames).min(total);
                linspace_round(total - 1, n)
            }
            VideoKind::Qwen2Vl => {
                let tp = self.pixels.patching.temporal_patch_size;
                let max_frames = (self.max_frames.min(total) / tp * tp) as f64;
                let n = (total as f64 / src_fps * self.fps).max(self.min_frames as f64).min(max_frames);
                let n = (n.min(total as f64) / tp as f64).floor() as usize * tp;
                if n == 0 {
                    return vec![];
                }
                let step = total as f64 / n as f64;
                let len = (total as f64 / step).ceil() as usize;
                (0..len).map(|i| (i as f64 * step) as f32 as usize).collect()
            }
        }
    }

    /// Resized `(height, width)` of `num_frames` sampled frames of size `h x w`.
    pub fn target_hw(&self, num_frames: usize, h: usize, w: usize) -> Result<(usize, usize)> {
        let px = &self.pixels;
        let factor = px.patching.factor();
        let mut max_pixels = px.max_pixels;
        let floor = (px.min_pixels as f64 * 1.05) as usize;
        match self.kind {
            VideoKind::Qwen3Vl => {
                if self.cap_pixels_per_frame {
                    let frame_cap = self.max_video_tokens * factor * factor;
                    let per_frame = frame_cap.min(px.max_pixels / num_frames).max(floor);
                    max_pixels = per_frame * num_frames;
                }
                smart_resize_video(num_frames, h, w, px.patching.temporal_patch_size, factor, px.min_pixels, max_pixels)
            }
            VideoKind::Qwen2Vl => {
                if self.cap_pixels_per_frame {
                    let total = (self.max_video_tokens as f64 * (factor * factor) as f64 * 0.9) as usize;
                    let per_frame = total * px.patching.temporal_patch_size / num_frames.max(1);
                    max_pixels = max_pixels.min(per_frame).max(floor);
                }
                smart_resize_image(h, w, factor, px.min_pixels, max_pixels)
            }
        }
    }
}

/// `np.linspace(0, stop, n).round().astype(int)`.
pub fn linspace_round(stop: usize, n: usize) -> Vec<usize> {
    match n {
        0 => vec![],
        1 => vec![0],
        _ => {
            let step = stop as f64 / (n - 1) as f64;
            let mut v: Vec<usize> = (0..n).map(|i| (i as f64 * step).round_ties_even() as usize).collect();
            v[n - 1] = stop;
            v
        }
    }
}

fn aspect_ok(h: usize, w: usize) -> Result<()> {
    let ratio = h.max(w) as f64 / h.min(w) as f64;
    if h == 0 || w == 0 || ratio > 200.0 {
        return Err(invalid(format!("absolute aspect ratio must be smaller than 200, got {h}x{w}")));
    }
    Ok(())
}

/// HF `smart_resize` for images: sides become multiples of `factor` with the
/// total pixel count clamped into `[min_pixels, max_pixels]`.
pub fn smart_resize_image(
    h: usize,
    w: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    aspect_ok(h, w)?;
    fit(1, h, w, factor, min_pixels, max_pixels)
}

/// Qwen3-VL video `smart_resize`: the budget covers `ceil(T / temporal) *
/// temporal` frames; sides below `factor` are first scaled up (truncating).
pub fn smart_resize_video(
    num_frames: usize,
    h: usize,
    w: usize,
    temporal: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if num_frames < temporal {
        return Err(invalid(format!("t:{num_frames} must be larger than temporal_factor:{temporal}")));
    }
    let (mut h, mut w) = (h, w);
    if h == 0 || w == 0 {
        return Err(invalid(format!("video frame {h}x{w}")));
    }
    if h < factor || w < factor {
        let scale = (factor as f64 / h as f64).max(factor as f64 / w as f64);
        (h, w) = ((h as f64 * scale) as usize, (w as f64 * scale) as usize);
    }
    aspect_ok(h, w)?;
    fit(num_frames.div_ceil(temporal) * temporal, h, w, factor, min_pixels, max_pixels)
}

fn fit(t: usize, h: usize, w: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> Result<(usize, usize)> {
    let f = factor as f64;
    let (hf, wf) = (h as f64, w as f64);
    let mut hb = (hf / f).round_ties_even() as usize * factor;
    let mut wb = (wf / f).round_ties_even() as usize * factor;
    if t * hb * wb > max_pixels {
        let beta = ((t * h * w) as f64 / max_pixels as f64).sqrt();
        hb = factor.max((hf / beta / f).floor() as usize * factor);
        wb = factor.max((wf / beta / f).floor() as usize * factor);
    } else if t * hb * wb < min_pixels {
        let beta = (min_pixels as f64 / (t * h * w) as f64).sqrt();
        hb = (hf * beta / f).ceil() as usize * factor;
        wb = (wf * beta / f).ceil() as usize * factor;
    }
    Ok((hb, wb))
}

/// Flatten equally sized frames into patch rows; returns `(rows, grid)`.
/// Frames are padded to a multiple of `Tp` by repeating the last one.
pub fn patchify(frames: &[&RgbImage], p: Patching, norm: &Normalizer) -> Result<(HostTensor, [usize; 3])> {
    let Some(first) = frames.first() else { return Err(invalid("patchify without frames")) };
    let (h, w) = first.hw();
    let (ps, tp, m) = (p.patch_size, p.temporal_patch_size, p.merge_size);
    if frames.iter().any(|f| f.hw() != (h, w)) || h % p.factor() != 0 || w % p.factor() != 0 {
        return Err(invalid(format!("patchify {h}x{w} frames with factor {}", p.factor())));
    }
    let grid = [frames.len().div_ceil(tp), h / ps, w / ps];
    let rows = grid.iter().product::<usize>();
    let mut out = Vec::with_capacity(rows * p.row_len());
    for gt in 0..grid[0] {
        let group: Vec<&RgbImage> = (0..tp).map(|k| frames[(gt * tp + k).min(frames.len() - 1)]).collect();
        for bh in 0..grid[1] / m {
            for bw in 0..grid[2] / m {
                for mh in 0..m {
                    for mw in 0..m {
                        let (y0, x0) = ((bh * m + mh) * ps, (bw * m + mw) * ps);
                        for c in 0..3 {
                            for f in &group {
                                for y in y0..y0 + ps {
                                    let row = &f.data[(y * w + x0) * 3..(y * w + x0 + ps) * 3];
                                    out.extend(row.chunks_exact(3).map(|px| norm.apply(c, px[c])));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((HostTensor::new(vec![rows, p.row_len()], out)?, grid))
}

/// Presentation time of each temporal grid step (Qwen3-VL processor
/// `_calculate_timestamps`, called with `temporal_patch_size`): pad `indices`
/// to a multiple of `group` with the last index, convert with `src_fps`,
/// average the first and last of each group.
pub fn timestamps(indices: &[usize], src_fps: f64, group: usize) -> Vec<f64> {
    let mut idx = indices.to_vec();
    if let Some(&last) = idx.last() {
        idx.resize(idx.len().div_ceil(group) * group, last);
    }
    let ts: Vec<f64> = idx.iter().map(|&i| i as f64 / src_fps).collect();
    ts.chunks(group).map(|g| (g[0] + g[group - 1]) / 2.0).collect()
}

/// Image + video processor of the Qwen2-VL family.
#[derive(Clone, Debug)]
pub struct QwenVlProcessor {
    pub image: PixelConfig,
    pub video: Option<VideoConfig>,
    pub backend: ImageBackend,
    image_norm: Normalizer,
    video_norm: Option<Normalizer>,
    modalities: Vec<Modality>,
}

impl QwenVlProcessor {
    pub fn new(image: PixelConfig, video: Option<VideoConfig>, backend: ImageBackend) -> Result<Self> {
        image.validate()?;
        let image_norm = backend.normalizer(image.mean, image.std, image.rescale_factor);
        let video_norm = video.as_ref().map(|v| {
            let px = &v.pixels;
            ImageBackend::Torchvision.normalizer(px.mean, px.std, px.rescale_factor)
        });
        let mut modalities = vec![Modality::Image];
        if video.is_some() {
            modalities.push(Modality::Video);
        }
        Ok(Self { image, video, backend, image_norm, video_norm, modalities })
    }

    /// Load from an HF checkpoint/processor directory: `preprocessor_config.json`
    /// (image) and, when `video` is set, `video_preprocessor_config.json`
    /// (falling back to `preprocessor_config.json`, as HF does).
    pub fn from_dir(dir: impl AsRef<Path>, video: Option<VideoKind>, backend: ImageBackend) -> Result<Self> {
        let dir = dir.as_ref();
        let image_json = read_json(&dir.join("preprocessor_config.json"))?;
        let image = PixelConfig::qwen2_vl_image().overlay(&image_json, true)?;
        let video = match video {
            None => None,
            Some(kind) => {
                let path = dir.join("video_preprocessor_config.json");
                // HF falls back to `preprocessor_config.json` (e.g. its
                // `min_pixels`/`max_pixels`) when there is no video config.
                let json = if path.exists() { read_json(&path)? } else { image_json.clone() };
                Some(VideoConfig::from_json(kind, &json)?)
            }
        };
        Self::new(image, video, backend)
    }

    /// Resize target `(height, width)` for an image of size `h x w`.
    pub fn image_hw(&self, h: usize, w: usize) -> Result<(usize, usize)> {
        smart_resize_image(h, w, self.image.patching.factor(), self.image.min_pixels, self.image.max_pixels)
    }

    pub fn resize_image(&self, img: &RgbImage) -> Result<RgbImage> {
        let (h, w) = self.image_hw(img.height, img.width)?;
        resize_bicubic(img, h, w, self.backend.resampler())
    }

    pub fn process_image(&self, img: &RgbImage) -> Result<ProcessedMedia> {
        let resized = self.resize_image(img)?;
        let (data, grid) = patchify(&[&resized], self.image.patching, &self.image_norm)?;
        Ok(ProcessedMedia::new(MediaInput { meta: MediaMeta { modality: Modality::Image, grid }, data }, vec![]))
    }

    fn video_config(&self) -> Result<(&VideoConfig, &Normalizer)> {
        match (&self.video, &self.video_norm) {
            (Some(c), Some(n)) => Ok((c, n)),
            _ => Err(Error::unsupported("this processor has no video support")),
        }
    }

    /// Sampled source indices and their resized frames.
    pub fn resize_video(&self, video: &Video) -> Result<(Vec<usize>, Vec<RgbImage>)> {
        let (cfg, _) = self.video_config()?;
        let indices = cfg.frame_indices(video.frames.len(), video.fps);
        let (h, w) = video.frames[0].hw();
        let (rh, rw) = cfg.target_hw(indices.len(), h, w)?;
        let frames = indices
            .iter()
            .map(|&i| resize_bicubic(&video.frames[i], rh, rw, Resampler::Torchvision))
            .collect::<Result<_>>()?;
        Ok((indices, frames))
    }

    /// Process the frames of `video` (its soundtrack, if any, is the
    /// caller's: see [`MediaProcessor::process`]).
    pub fn process_video(&self, video: &Video) -> Result<ProcessedMedia> {
        let (cfg, norm) = self.video_config()?;
        let (indices, frames) = self.resize_video(video)?;
        let refs: Vec<&RgbImage> = frames.iter().collect();
        let (data, grid) = patchify(&refs, cfg.pixels.patching, norm)?;
        let times = match cfg.kind {
            VideoKind::Qwen3Vl => timestamps(&indices, video.fps, cfg.pixels.patching.temporal_patch_size),
            VideoKind::Qwen2Vl => vec![],
        };
        debug_assert!(times.is_empty() || times.len() == grid[0]);
        Ok(ProcessedMedia::new(MediaInput { meta: MediaMeta { modality: Modality::Video, grid }, data }, times))
    }
}

impl MediaProcessor for QwenVlProcessor {
    fn modalities(&self) -> &[Modality] {
        &self.modalities
    }

    fn process(&self, media: &Media) -> Result<ProcessedMedia> {
        match media {
            Media::Image(img) => self.process_image(img),
            Media::Video(v) if v.audio.is_some() => Err(Error::unsupported("video soundtracks in this model family")),
            Media::Video(v) => self.process_video(v),
            Media::Audio(_) => Err(Error::unsupported("audio input in this model family")),
        }
    }
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::config(format!("{}: {e}", path.display())))?;
    Ok(serde_json::from_str(&text)?)
}

fn usize_key(v: &Value, key: &str) -> Result<Option<usize>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x
            .as_u64()
            .map(|n| Some(n as usize))
            .ok_or_else(|| Error::config(format!("{key}: expected integer, got {x}"))),
    }
}

fn channels_key(v: &Value, key: &str) -> Result<Option<[f64; 3]>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => Ok(n.as_f64().map(|x| [x; 3])),
        Some(Value::Array(a)) if a.len() == 3 => {
            let mut out = [0.0; 3];
            for (o, x) in out.iter_mut().zip(a) {
                *o = x.as_f64().ok_or_else(|| Error::config(format!("{key}: {x}")))?;
            }
            Ok(Some(out))
        }
        Some(x) => Err(Error::config(format!("{key}: expected 3 channels, got {x}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linspace_matches_numpy() {
        // np.linspace(0, 29, 6).round() -> [0, 6, 12, 17, 23, 29]; 11.6 -> 12, 17.4 -> 17.
        assert_eq!(linspace_round(29, 6), [0, 6, 12, 17, 23, 29]);
        // np.linspace(0, 3, 3) = [0, 1.5, 3] -> round half even -> [0, 2, 3].
        assert_eq!(linspace_round(3, 3), [0, 2, 3]);
        assert_eq!(linspace_round(5, 1), [0]);
    }

    #[test]
    fn timestamps_pad_and_average() {
        assert_eq!(timestamps(&[0, 1, 2, 3, 4], 1.0, 2), [0.5, 2.5, 4.0]);
        assert_eq!(timestamps(&[0, 6, 12, 17, 23, 29], 10.0, 2), [0.3, 1.45, 2.5999999999999996]);
    }

    #[test]
    fn smart_resize_edges() {
        assert!(smart_resize_image(10, 2010, 32, 1, 1 << 30).is_err());
        assert_eq!(smart_resize_image(10, 20, 32, 65536, 16777216).unwrap(), (192, 384));
        assert!(smart_resize_video(1, 64, 64, 2, 32, 4096, 1 << 30).is_err());
    }
}
