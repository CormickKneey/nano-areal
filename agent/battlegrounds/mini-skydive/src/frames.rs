use std::collections::VecDeque;

use image::RgbImage;
use image::imageops::{FilterType, resize};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateReason {
    Initial,
    SceneCut,
    Motion,
    MaxIdle,
    Static,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameDiffResult {
    pub diff: f64,
    pub accepted: bool,
    pub scene_cut: bool,
    pub reason: GateReason,
    pub timestamp: f64,
}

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

#[derive(Clone, Debug, PartialEq)]
pub struct BufferedFrame<T> {
    pub frame: T,
    pub diff: f64,
    pub scene_cut: bool,
    pub timestamp: f64,
    pub seq: u64,
}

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
    pub fn new(max_frames: usize) -> Self {
        Self { max_frames: max_frames.max(1), buf: VecDeque::new(), seq: 0 }
    }

    pub fn push(&mut self, frame: T, diff: f64, scene_cut: bool, timestamp: f64) -> &BufferedFrame<T> {
        self.seq += 1;
        if self.buf.len() == self.max_frames {
            self.buf.pop_front();
        }
        self.buf.push_back(BufferedFrame { frame, diff, scene_cut, timestamp, seq: self.seq });
        self.buf.back().expect("just pushed")
    }

    pub fn latest(&self) -> Option<&BufferedFrame<T>> {
        self.buf.back()
    }

    pub fn frames(&self) -> impl Iterator<Item = &BufferedFrame<T>> {
        self.buf.iter()
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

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
