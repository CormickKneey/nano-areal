//! Deterministic synthetic image corpus.
//!
//! Every request gets its own image (so no engine can serve it from a
//! multimodal prefix cache); the same seed always yields the same PNG bytes,
//! recorded as one sha256 over the corpus.

use sha2::{Digest, Sha256};

pub struct Corpus {
    pub width: u32,
    pub height: u32,
    pub pngs: Vec<Vec<u8>>,
    pub sha256: String,
}

impl Corpus {
    pub fn generate(n: usize, width: u32, height: u32, seed: u64) -> Self {
        let pngs: Vec<Vec<u8>> = (0..n).map(|i| synth_png(width, height, seed ^ (i as u64 + 1) << 20)).collect();
        let mut h = Sha256::new();
        for p in &pngs {
            h.update(p);
        }
        Self { width, height, pngs, sha256: format!("{:x}", h.finalize()) }
    }
}

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() % n as u64) as u32
    }

    fn color(&mut self) -> [u8; 3] {
        let v = self.next();
        [v as u8, (v >> 8) as u8, (v >> 16) as u8]
    }
}

/// A screen-like RGB image: gradient background, filled boxes and discs,
/// and rows of dark "text" bars.
pub fn synth_png(width: u32, height: u32, seed: u64) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut rng = XorShift(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let (c0, c1) = (rng.color(), rng.color());
    let mut px = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let t = (x + y) as f32 / (w + h) as f32;
            for c in 0..3 {
                px[(y * w + x) * 3 + c] = (c0[c] as f32 * (1.0 - t) + c1[c] as f32 * t) as u8;
            }
        }
    }
    let mut fill = |x0: u32, y0: u32, x1: u32, y1: u32, color: [u8; 3], disc: bool| {
        let (cx, cy) = ((x0 + x1) as f32 / 2.0, (y0 + y1) as f32 / 2.0);
        let r2 = ((x1 - x0) as f32 / 2.0).powi(2);
        for y in y0..y1.min(height) {
            for x in x0..x1.min(width) {
                if !disc || (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2) <= r2 {
                    px[(y as usize * w + x as usize) * 3..][..3].copy_from_slice(&color);
                }
            }
        }
    };
    for i in 0..16 {
        let (x0, y0) = (rng.below(width), rng.below(height));
        let s = 20 + rng.below(width / 5);
        let color = rng.color();
        fill(x0, y0, x0 + s, y0 + s * (1 + i % 2) / 2 + 10, color, i % 3 == 0);
    }
    let rows = 6 + rng.below(6);
    let (tx, ty) = (rng.below(width / 2), rng.below(height / 2));
    for r in 0..rows {
        let mut x = tx;
        for _ in 0..(4 + rng.below(8)) {
            let len = 12 + rng.below(60);
            fill(x, ty + r * 18, x + len, ty + r * 18 + 9, [20, 20, 20], false);
            x += len + 8;
        }
    }
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, width, height);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().expect("png header");
    wr.write_image_data(&px).expect("png data");
    wr.finish().expect("png finish");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_distinct() {
        let a = Corpus::generate(3, 320, 200, 7);
        let b = Corpus::generate(3, 320, 200, 7);
        assert_eq!(a.sha256, b.sha256);
        assert_ne!(a.pngs[0], a.pngs[1]);
        assert_ne!(a.sha256, Corpus::generate(3, 320, 200, 8).sha256);
        assert_eq!(&a.pngs[0][1..4], b"PNG");
    }
}
