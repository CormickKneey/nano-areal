//! Antialiased bicubic resampling, bit-exact with torchvision and Pillow.
//!
//! Both libraries use the same separable scheme (Pillow's original design,
//! ported to ATen for `uint8` + `antialias=True`):
//!
//! 1. Per output index `i` along an axis (f64): `scale = in/out`,
//!    `support = 2 * max(scale, 1)`, `center = (i + 0.5) * scale`, taps
//!    `xmin = max(trunc(center - support + 0.5), 0) ..
//!    min(trunc(center + support + 0.5), in)`, weights
//!    `k((x + xmin - center + 0.5) / max(scale, 1))` normalized to sum 1, with
//!    the Keys cubic `a = -0.5`.
//! 2. Weights become fixed point; accumulate `src * w` from a rounding bias
//!    of half an LSB, arithmetic shift, clamp to `[0, 255]`.
//! 3. Horizontal pass first into a `u8` intermediate, then vertical; an axis
//!    whose size is unchanged is skipped.
//!
//! They differ only in step 2 and the cubic's evaluation order:
//! * torchvision (ATen generic CPU kernel, used on arm64): int16 weights with
//!   a per-axis precision = the largest `p < 22` such that
//!   `(int)(0.5 + max_w * 2^(p+1)) < 2^15`; cubic `((a*x - 5a)*x + 8a)*x - 4a`.
//! * Pillow: 22 fractional bits; cubic `(((x - 5)*x + 8)*x - 4)*a`.

use archon_core::{Result, RgbImage};

use crate::invalid;

/// Which library's fixed-point resampler to reproduce.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Resampler {
    /// `torchvision.transforms.v2.functional.resize(uint8, BICUBIC, antialias=True)` on CPU.
    #[default]
    Torchvision,
    /// `PIL.Image.resize(size, BICUBIC)`.
    Pillow,
}

const A: f64 = -0.5;

#[inline]
fn cubic_torch(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

#[inline]
fn cubic_pillow(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Fixed-point taps of one axis: output `i` reads `len[i]` inputs from
/// `start[i]` with weights `weights[i * ksize..]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Taps {
    pub start: Vec<usize>,
    pub len: Vec<usize>,
    pub ksize: usize,
    pub weights: Vec<i32>,
    /// Fractional bits of `weights`.
    pub precision: u32,
}

impl Taps {
    pub fn new(n_in: usize, n_out: usize, r: Resampler) -> Self {
        let scale = n_in as f64 / n_out as f64;
        let filterscale = scale.max(1.0);
        let support = 2.0 * filterscale;
        let ksize = support.ceil() as usize * 2 + 1;
        let inv = 1.0 / filterscale;
        let filter = match r {
            Resampler::Torchvision => cubic_torch,
            Resampler::Pillow => cubic_pillow,
        };
        let mut start = Vec::with_capacity(n_out);
        let mut len = Vec::with_capacity(n_out);
        let mut fw = vec![0f64; n_out * ksize];
        let mut w_max = 0f64;
        for i in 0..n_out {
            let center = (i as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0);
            let xmax = ((center + support + 0.5) as i64).min(n_in as i64);
            let n = (xmax - xmin).clamp(0, ksize as i64) as usize;
            let k = &mut fw[i * ksize..i * ksize + n];
            let mut total = 0.0;
            for (j, w) in k.iter_mut().enumerate() {
                *w = filter(((j as i64 + xmin) as f64 - center + 0.5) * inv);
                total += *w;
            }
            if total != 0.0 {
                for w in k.iter_mut() {
                    *w /= total;
                    w_max = w_max.max(*w);
                }
            }
            start.push(xmin as usize);
            len.push(n);
        }
        let precision = match r {
            Resampler::Torchvision => {
                (0..22).find(|p| (0.5 + w_max * (1i64 << (p + 1)) as f64) as i32 >= 1 << 15).unwrap_or(22)
            }
            Resampler::Pillow => 22,
        };
        let one = (1i64 << precision) as f64;
        let weights = fw
            .iter()
            .map(|&w| {
                let v = w * one;
                let q = if v < 0.0 { (v - 0.5) as i32 } else { (v + 0.5) as i32 };
                match r {
                    Resampler::Torchvision => q as i16 as i32,
                    Resampler::Pillow => q,
                }
            })
            .collect();
        Self { start, len, ksize, weights, precision }
    }
}

#[inline]
fn finish(acc: i32, precision: u32) -> u8 {
    (acc >> precision).clamp(0, 255) as u8
}

/// `(h, w_in, 3) -> (h, w_out, 3)`.
fn horizontal(src: &[u8], h: usize, w_in: usize, taps: &Taps) -> Vec<u8> {
    let w_out = taps.start.len();
    let bias = 1i32 << (taps.precision - 1);
    let mut dst = vec![0u8; h * w_out * 3];
    for y in 0..h {
        let row = &src[y * w_in * 3..(y + 1) * w_in * 3];
        let out = &mut dst[y * w_out * 3..(y + 1) * w_out * 3];
        for x in 0..w_out {
            let k = &taps.weights[x * taps.ksize..x * taps.ksize + taps.len[x]];
            let s = &row[taps.start[x] * 3..];
            let mut acc = [bias; 3];
            for (j, &w) in k.iter().enumerate() {
                acc[0] += s[j * 3] as i32 * w;
                acc[1] += s[j * 3 + 1] as i32 * w;
                acc[2] += s[j * 3 + 2] as i32 * w;
            }
            for c in 0..3 {
                out[x * 3 + c] = finish(acc[c], taps.precision);
            }
        }
    }
    dst
}

/// `(h_in, w, 3) -> (h_out, w, 3)`.
fn vertical(src: &[u8], w: usize, taps: &Taps) -> Vec<u8> {
    let h_out = taps.start.len();
    let stride = w * 3;
    let bias = 1i32 << (taps.precision - 1);
    let mut dst = vec![0u8; h_out * stride];
    let mut acc = vec![0i32; stride];
    for y in 0..h_out {
        acc.fill(bias);
        let k = &taps.weights[y * taps.ksize..y * taps.ksize + taps.len[y]];
        for (j, &wt) in k.iter().enumerate() {
            let row = &src[(taps.start[y] + j) * stride..(taps.start[y] + j + 1) * stride];
            for (a, &s) in acc.iter_mut().zip(row) {
                *a += s as i32 * wt;
            }
        }
        for (d, &a) in dst[y * stride..(y + 1) * stride].iter_mut().zip(&acc) {
            *d = finish(a, taps.precision);
        }
    }
    dst
}

/// Resize to `height x width` with the given library's antialiased bicubic.
pub fn resize_bicubic(img: &RgbImage, height: usize, width: usize, r: Resampler) -> Result<RgbImage> {
    if height == 0 || width == 0 {
        return Err(invalid(format!("resize to {height}x{width}")));
    }
    let mut data = std::borrow::Cow::Borrowed(&img.data[..]);
    if width != img.width {
        data = horizontal(&data, img.height, img.width, &Taps::new(img.width, width, r)).into();
    }
    if height != img.height {
        data = vertical(&data, width, &Taps::new(img.height, height, r)).into();
    }
    RgbImage::new(width, height, data.into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_precision_and_partition_of_unity() {
        for (n_in, n_out) in [(300, 320), (1200, 1408), (37, 16), (100, 3), (13, 40)] {
            for r in [Resampler::Torchvision, Resampler::Pillow] {
                let t = Taps::new(n_in, n_out, r);
                assert!(t.precision >= 13 && t.precision <= 22, "{r:?} {n_in}->{n_out}: {}", t.precision);
                for i in 0..n_out {
                    let s: i64 = t.weights[i * t.ksize..i * t.ksize + t.len[i]].iter().map(|&w| w as i64).sum();
                    let one = 1i64 << t.precision;
                    assert!((s - one).abs() <= t.len[i] as i64, "{r:?} {n_in}->{n_out} [{i}]: {s} vs {one}");
                }
            }
        }
    }

    #[test]
    fn constant_image_is_preserved() {
        let img = RgbImage::new(17, 9, [10u8, 200, 255].repeat(17 * 9)).unwrap();
        for r in [Resampler::Torchvision, Resampler::Pillow] {
            for (h, w) in [(4, 5), (30, 41), (9, 3)] {
                let out = resize_bicubic(&img, h, w, r).unwrap();
                assert!(out.data.chunks(3).all(|p| p == [10, 200, 255]), "{r:?} {h}x{w}");
            }
        }
    }
}
