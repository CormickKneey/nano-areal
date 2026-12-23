//! Frame gating and placement OCR helpers (port of `duplex.py`'s
//! `FrameDiffGate`, `RollingFrameBuffer` and `extract_placement_from_text`).
//!
//! Frames are `image::RgbImage` instead of JPEG bytes; downsampling uses a
//! triangle filter instead of PIL's resize. Dropped: UI grounding, stream
//! controller, Bilibili ingest and telemetry.

use std::collections::VecDeque;

use image::RgbImage;
use image::imageops::{FilterType, resize};
use serde::{Deserialize, Serialize};

/// Why a frame was (not) accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateReason {
    Initial,
    SceneCut,
    Motion,
    MaxIdle,
    Static,
}

/// Output of [`FrameDiffGate::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameDiffResult {
    /// Mean absolute difference in `[0, 1]` against the last accepted frame.
    pub diff: f64,
    pub accepted: bool,
    pub scene_cut: bool,
    pub reason: GateReason,
    pub timestamp: f64,
}

/// Downsampled RGB (or grayscale) mean-abs-diff gate deciding whether a new
/// frame differs enough from the last accepted one.
#[derive(Clone, Debug)]
pub struct FrameDiffGate {
    pub threshold: f64,
    pub scene_cut_threshold: f64,
    pub max_idle_interval_s: f64,
    pub downsample: (u32, u32),
    pub grayscale: bool,
    last: Option<(Vec<f32>, f64)>,
}

impl Default for FrameDiffGate {
    fn default() -> Self {
        Self::new(0.025, 0.12, 4.0)
    }
}

impl FrameDiffGate {
    /// Gate with a 64×36 RGB downsample; `scene_cut_threshold` is raised to `threshold` if lower.
    pub fn new(threshold: f64, scene_cut_threshold: f64, max_idle_interval_s: f64) -> Self {
        let threshold = threshold.max(0.0);
        Self {
            threshold,
            scene_cut_threshold: scene_cut_threshold.max(threshold),
            max_idle_interval_s: max_idle_interval_s.max(0.0),
            downsample: (64, 36),
            grayscale: false,
            last: None,
        }
    }

    /// Forgets the reference frame.
    pub fn reset(&mut self) {
        self.last = None;
    }

    fn features(&self, frame: &RgbImage) -> Vec<f32> {
        let small = resize(frame, self.downsample.0.max(1), self.downsample.1.max(1), FilterType::Triangle);
        if self.grayscale {
            small.pixels().map(|p| p.0.iter().map(|&c| c as f32).sum::<f32>() / (3.0 * 255.0)).collect()
        } else {
            small.as_raw().iter().map(|&c| c as f32 / 255.0).collect()
        }
    }

    /// Scores `frame` at `timestamp` (seconds); only accepted frames become the new reference.
    pub fn evaluate(&mut self, frame: &RgbImage, timestamp: f64) -> FrameDiffResult {
        let feats = self.features(frame);
        let Some((prev, prev_ts)) = &self.last else {
            self.last = Some((feats, timestamp));
            return FrameDiffResult {
                diff: 1.0,
                accepted: true,
                scene_cut: false,
                reason: GateReason::Initial,
                timestamp,
            };
        };
        let diff = prev.iter().zip(&feats).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / feats.len().max(1) as f64;
        let reason = if diff >= self.scene_cut_threshold {
            GateReason::SceneCut
        } else if diff >= self.threshold {
            GateReason::Motion
        } else if timestamp - prev_ts >= self.max_idle_interval_s {
            GateReason::MaxIdle
        } else {
            GateReason::Static
        };
        let accepted = reason != GateReason::Static;
        if accepted {
            self.last = Some((feats, timestamp));
        }
        FrameDiffResult { diff, accepted, scene_cut: reason == GateReason::SceneCut, reason, timestamp }
    }
}

/// One accepted key frame stored in a [`RollingFrameBuffer`].
#[derive(Clone, Debug, PartialEq)]
pub struct BufferedFrame<T> {
    pub frame: T,
    pub diff: f64,
    pub scene_cut: bool,
    pub timestamp: f64,
    /// 1-based push counter (keeps increasing after eviction).
    pub seq: u64,
}

/// Keeps the last `max_frames` key frames (default 2).
#[derive(Clone, Debug)]
pub struct RollingFrameBuffer<T = RgbImage> {
    max_frames: usize,
    buf: VecDeque<BufferedFrame<T>>,
    seq: u64,
}

impl<T> Default for RollingFrameBuffer<T> {
    fn default() -> Self {
        Self::new(2)
    }
}

impl<T> RollingFrameBuffer<T> {
    /// Buffer holding at most `max_frames` (at least 1) frames.
    pub fn new(max_frames: usize) -> Self {
        Self { max_frames: max_frames.max(1), buf: VecDeque::new(), seq: 0 }
    }

    /// Appends a frame, evicting the oldest if full.
    pub fn push(&mut self, frame: T, diff: f64, scene_cut: bool, timestamp: f64) -> &BufferedFrame<T> {
        self.seq += 1;
        if self.buf.len() == self.max_frames {
            self.buf.pop_front();
        }
        self.buf.push_back(BufferedFrame { frame, diff, scene_cut, timestamp, seq: self.seq });
        self.buf.back().expect("just pushed")
    }

    /// Newest frame.
    pub fn latest(&self) -> Option<&BufferedFrame<T>> {
        self.buf.back()
    }

    /// Frames oldest → newest.
    pub fn frames(&self) -> impl Iterator<Item = &BufferedFrame<T>> {
        self.buf.iter()
    }

    /// Number of buffered frames.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Whether no frame is buffered.
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Drops all frames (sequence numbers keep counting).
    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

/// Extracts a placement 1..=8 from VLM / OCR text: `第三名`, `第 3 名`,
/// `3rd`, `place #3`, `finished 3`, ...
pub fn extract_placement_from_text(text: &str) -> Option<u8> {
    const CN: [char; 8] = ['一', '二', '三', '四', '五', '六', '七', '八'];
    let digit = |c: char| c.to_digit(10).filter(|d| (1..=8).contains(d)).map(|d| d as u8);
    let chars: Vec<char> = text.chars().collect();
    let skip_ws = |mut i: usize| {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        i
    };
    for i in (0..chars.len()).filter(|&i| chars[i] == '第') {
        let j = skip_ws(i + 1);
        let Some(&c) = chars.get(j) else { continue };
        let place = CN.iter().position(|&x| x == c).map(|p| p as u8 + 1).or_else(|| digit(c));
        if let Some(place) = place
            && chars.get(skip_ws(j + 1)) == Some(&'名')
        {
            return Some(place);
        }
    }
    let is_word = |c: Option<&char>| c.is_some_and(|c| c.is_alphanumeric() || *c == '_');
    let lower: Vec<char> = text.to_lowercase().chars().collect();
    if lower.len() == chars.len() {
        for i in 0..lower.len() {
            let Some(d) = digit(lower[i]) else { continue };
            if i > 0 && is_word(lower.get(i - 1)) {
                continue;
            }
            let suffix: String = lower[i + 1..].iter().take(2).collect();
            if ["st", "nd", "rd", "th"].contains(&suffix.as_str()) && !is_word(lower.get(i + 3)) {
                return Some(d);
            }
        }
        let joined: String = lower.iter().collect();
        let mut hits: Vec<(usize, u8)> = Vec::new();
        for kw in ["place", "rank", "finished", "placed"] {
            for (byte_idx, _) in joined.match_indices(kw) {
                let mut rest = joined[byte_idx + kw.len()..].trim_start();
                rest = rest.strip_prefix('#').unwrap_or(rest).trim_start();
                let mut it = rest.chars();
                if let Some(d) = it.next().and_then(digit)
                    && !is_word(it.next().as_ref())
                {
                    hits.push((byte_idx, d));
                }
            }
        }
        return hits.into_iter().min().map(|(_, d)| d);
    }
    None
}
