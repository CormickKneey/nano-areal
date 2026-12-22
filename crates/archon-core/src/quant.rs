//! Affine group quantization in the MLX layout (mlx-community checkpoints).
//!
//! A quantized matrix `(.., K)` is stored as three tensors:
//! * `w (.., K * bits / 32)` U32: `32 / bits` codes per word, the first code
//!   in the least significant bits;
//! * `scales`, `biases (.., K / group_size)`, one float pair per group of
//!   `group_size` consecutive columns.
//!
//! Column `k` dequantizes to `scales[k / g] * q_k + biases[k / g]`, where
//! `q_k = (w[k / per_word] >> (bits * (k % per_word))) & (2^bits - 1)`.

use crate::{DType, Error, Result};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum QuantMode {
    /// `scale * q + bias` per group (MLX `mode="affine"`).
    Affine,
}

impl QuantMode {
    /// Parse an MLX `quantization.mode` string.
    pub fn parse(mode: &str) -> Result<Self> {
        match mode {
            "affine" => Ok(QuantMode::Affine),
            other => Err(Error::unsupported(format!("quantization mode {other:?} (supported: affine)"))),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct QuantSpec {
    pub bits: u32,
    pub group_size: usize,
    pub mode: QuantMode,
}

impl QuantSpec {
    /// Code widths whose codes tile a 32-bit word exactly.
    pub const BITS: [u32; 3] = [2, 4, 8];
    pub const GROUP_SIZES: [usize; 3] = [32, 64, 128];

    pub fn affine(bits: u32, group_size: usize) -> Result<Self> {
        if !Self::BITS.contains(&bits) || !Self::GROUP_SIZES.contains(&group_size) {
            return Err(Error::unsupported(format!(
                "affine quantization bits={bits} group_size={group_size} (supported: bits {:?}, groups {:?})",
                Self::BITS,
                Self::GROUP_SIZES
            )));
        }
        Ok(Self { bits, group_size, mode: QuantMode::Affine })
    }

    /// The spec implied by stored shapes for a matrix with `cols` logical
    /// columns: `packed` words and `groups` scale columns per row.
    pub fn infer(cols: usize, packed: usize, groups: usize) -> Result<Self> {
        let bad = || {
            Error::weights(format!("no affine quantization stores {cols} columns as {packed} words / {groups} groups"))
        };
        if cols == 0 || groups == 0 || !cols.is_multiple_of(groups) || !(packed * 32).is_multiple_of(cols) {
            return Err(bad());
        }
        let spec = Self::affine((packed * 32 / cols) as u32, cols / groups).map_err(|_| bad())?;
        if spec.packed_cols(cols)? != packed { Err(bad()) } else { Ok(spec) }
    }

    pub fn per_word(self) -> usize {
        32 / self.bits as usize
    }

    pub fn max_code(self) -> u32 {
        (1u32 << self.bits) - 1
    }

    /// Words per row for `cols` logical columns.
    pub fn packed_cols(self, cols: usize) -> Result<usize> {
        if cols.is_multiple_of(self.group_size) {
            Ok(cols / self.per_word())
        } else {
            Err(Error::shape(format!("{cols} columns is not a multiple of group_size {}", self.group_size)))
        }
    }

    /// Validate packed operands and return the logical column count `K`.
    /// requires: `w (.., Kp)` U32, `scales`/`biases (.., K / g)` of one float
    /// dtype, equal leading dims, `Kp * per_word == K`.
    pub fn check(self, w: (&[usize], DType), scales: (&[usize], DType), biases: (&[usize], DType)) -> Result<usize> {
        let bad = |why: &str| {
            Err(Error::shape(format!(
                "quantized operands w {:?}/{} scales {:?}/{} biases {:?}/{} ({self:?}): {why}",
                w.0, w.1, scales.0, scales.1, biases.0, biases.1
            )))
        };
        if w.1 != DType::U32 {
            return bad("w must be u32");
        }
        if !scales.1.is_float() || scales.1 != biases.1 {
            return bad("scales and biases must share one float dtype");
        }
        let (Some((&kp, lead)), Some((&g, slead))) = (w.0.split_last(), scales.0.split_last()) else {
            return bad("rank 0");
        };
        if lead != slead || scales.0 != biases.0 {
            return bad("leading dims differ");
        }
        let k = kp * self.per_word();
        if g * self.group_size != k {
            return bad("scale groups do not cover the columns");
        }
        Ok(k)
    }
}

/// Dequantize rows of packed `words` (`rows * K / per_word`) on the host,
/// exactly (in f64). `scales`/`biases` hold `rows * K / group_size` values.
pub fn dequantize_host(spec: QuantSpec, words: &[u32], scales: &[f32], biases: &[f32], k: usize) -> Result<Vec<f64>> {
    let (pw, g) = (spec.per_word(), spec.group_size);
    let kp = spec.packed_cols(k)?;
    let rows = if kp == 0 { 0 } else { words.len() / kp };
    if words.len() != rows * kp || scales.len() != rows * (k / g) || biases.len() != scales.len() {
        return Err(Error::shape(format!(
            "dequantize: {} words, {} scales, {} biases for K={k} ({spec:?})",
            words.len(),
            scales.len(),
            biases.len()
        )));
    }
    let mask = spec.max_code();
    let mut out = Vec::with_capacity(rows * k);
    for r in 0..rows {
        for c in 0..k {
            let q = (words[r * kp + c / pw] >> (spec.bits as usize * (c % pw))) & mask;
            let gi = r * (k / g) + c / g;
            out.push(scales[gi] as f64 * q as f64 + biases[gi] as f64);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infers_spec_from_shapes() {
        // Qwen3-VL-4B 4-bit q_proj: 2560 columns, 320 words, 40 groups.
        assert_eq!(QuantSpec::infer(2560, 320, 40).unwrap(), QuantSpec::affine(4, 64).unwrap());
        assert_eq!(QuantSpec::infer(256, 64, 2).unwrap(), QuantSpec::affine(8, 128).unwrap());
        assert!(QuantSpec::infer(2560, 240, 40).is_err(), "3-bit packing is not word-aligned");
        assert_eq!(QuantSpec::infer(2560, 320, 20).unwrap(), QuantSpec::affine(4, 128).unwrap());
        assert!(QuantSpec::infer(2560, 320, 30).is_err(), "groups must divide the columns");
        assert!(QuantSpec::infer(2560, 320, 160).is_err(), "group size 16 is not an MLX group size");
    }

    #[test]
    fn low_bits_first() {
        let spec = QuantSpec::affine(4, 32).unwrap();
        let words = [0x7654_3210u32, 0xFEDC_BA98, 0, 0];
        let v = dequantize_host(spec, &words, &[1.0], &[0.5], 32).unwrap();
        let want: Vec<f64> = (0..16).map(|q| q as f64 + 0.5).chain(std::iter::repeat_n(0.5, 16)).collect();
        assert_eq!(v, want);
    }
}
