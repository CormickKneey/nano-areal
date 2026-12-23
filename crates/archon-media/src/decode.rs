//! Image decoding into the RGB the HF processors see.
//!
//! HF converts every image with `convert_to_rgb`: alpha is composited onto
//! white (`rint((v*a + 255*(255-a)) / 255)`, the same as Pillow's
//! `alpha_composite`), grayscale is replicated, and images loaded from a path
//! or URL are EXIF-transposed first. PNG/WebP decode is lossless; baseline
//! JPEG via zune-jpeg matches Pillow's libjpeg-turbo on the fixtures, other
//! JPEG variants are not covered by the bit-exact contract.

use std::io::Cursor;
use std::path::Path;

use archon_core::{Result, RgbImage};
use image::{DynamicImage, ImageDecoder, ImageReader};

use crate::invalid;

/// Decode PNG / JPEG / WebP bytes, applying EXIF orientation.
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage> {
    let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    let mut decoder = reader.into_decoder().map_err(|e| invalid(format!("image decode: {e}")))?;
    let orientation = decoder.orientation().map_err(|e| invalid(format!("image orientation: {e}")))?;
    let mut img = DynamicImage::from_decoder(decoder).map_err(|e| invalid(format!("image decode: {e}")))?;
    img.apply_orientation(orientation);
    to_rgb(img)
}

pub fn load_image(path: impl AsRef<Path>) -> Result<RgbImage> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    decode_image(&bytes)
}

/// Composite one channel onto white: exact integer form of
/// `rint((v*a + 255*(255-a)) / 255)` (the quotient is never a tie since 255 is odd).
#[inline]
pub fn over_white(v: u8, a: u8) -> u8 {
    let (v, a) = (v as u32, a as u32);
    ((v * a + 255 * (255 - a) + 127) / 255) as u8
}

fn to_rgb(img: DynamicImage) -> Result<RgbImage> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let data = match img {
        DynamicImage::ImageRgb8(b) => b.into_raw(),
        DynamicImage::ImageLuma8(b) => b.into_raw().into_iter().flat_map(|l| [l; 3]).collect(),
        DynamicImage::ImageLumaA8(b) => {
            b.into_raw().chunks_exact(2).flat_map(|p| [over_white(p[0], p[1]); 3]).collect()
        }
        DynamicImage::ImageRgba8(b) => rgba_over_white(&b.into_raw()),
        other if other.color().has_alpha() => rgba_over_white(&other.to_rgba8().into_raw()),
        other => other.to_rgb8().into_raw(),
    };
    RgbImage::new(w, h, data)
}

fn rgba_over_white(rgba: &[u8]) -> Vec<u8> {
    rgba.chunks_exact(4)
        .flat_map(|p| [over_white(p[0], p[3]), over_white(p[1], p[3]), over_white(p[2], p[3])])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::over_white;

    #[test]
    fn composite_matches_float_formula() {
        for v in 0..=255u8 {
            for a in 0..=255u8 {
                let want = ((v as f64 * a as f64 + 255.0 * (255.0 - a as f64)) / 255.0).round_ties_even();
                assert_eq!(over_white(v, a) as f64, want, "v={v} a={a}");
            }
        }
    }
}
