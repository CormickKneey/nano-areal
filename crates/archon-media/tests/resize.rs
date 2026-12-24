use std::path::{Path, PathBuf};

use archon_core::{Error, RgbImage};
use archon_media::resize::Taps;
use archon_media::{Resampler, resize_bicubic};
use serde_json::Value;

const RESAMPLERS: [Resampler; 2] = [Resampler::Torchvision, Resampler::Pillow];

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/processor/qwen3-vl")
}

fn resize_cases() -> Vec<Value> {
    let text = std::fs::read_to_string(fixture_root().join("cases.json")).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v["resize"].as_array().unwrap().clone()
}

fn hw(v: &Value) -> (usize, usize) {
    (v[0].as_u64().unwrap() as usize, v[1].as_u64().unwrap() as usize)
}

fn byte_diff(a: &[u8], b: &[u8]) -> (usize, u8) {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold((0, 0), |(n, m), (x, y)| (n + (x != y) as usize, m.max(x.abs_diff(*y))))
}

fn gradient(w: usize, h: usize) -> RgbImage {
    let data = (0..h).flat_map(|y| (0..w).flat_map(move |x| [(x * 11) as u8, (y * 5) as u8, (x * y) as u8])).collect();
    RgbImage::new(w, h, data).unwrap()
}

#[test]
fn torchvision_and_pillow_kernels_are_bit_exact_against_the_fixture() {
    let bytes = std::fs::read(fixture_root().join("resize.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let img = |name: &str| {
        let t = st.tensor(name).unwrap();
        let s = t.shape();
        RgbImage::new(s[1], s[0], t.data().to_vec()).unwrap()
    };
    let mut failures = vec![];
    for case in resize_cases() {
        let name = case["name"].as_str().unwrap();
        let (oh, ow) = hw(&case["output"]);
        let src = img(&format!("{name}.in"));
        assert_eq!(src.hw(), hw(&case["input"]), "{name}");
        for (r, key) in [(Resampler::Torchvision, "torch"), (Resampler::Pillow, "pillow")] {
            let want = img(&format!("{name}.{key}"));
            let got = resize_bicubic(&src, oh, ow, r).unwrap();
            let (n, max) = byte_diff(&got.data, &want.data);
            if n > 0 {
                failures.push(format!("{name} {key}: {n}/{} bytes differ, max {max}", want.data.len()));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn output_has_the_requested_dimensions() {
    let src = gradient(13, 7);
    for r in RESAMPLERS {
        for (h, w) in [(1, 1), (7, 30), (20, 13), (3, 2), (40, 50)] {
            let out = resize_bicubic(&src, h, w, r).unwrap();
            assert_eq!((out.height, out.width, out.data.len()), (h, w, h * w * 3), "{r:?} {h}x{w}");
        }
    }
}

#[test]
fn unchanged_size_is_the_identity() {
    let src = gradient(9, 7);
    for r in RESAMPLERS {
        assert_eq!(resize_bicubic(&src, 7, 9, r).unwrap(), src, "{r:?}");
    }
}

#[test]
fn constant_image_stays_constant() {
    let img = RgbImage::new(17, 9, [10u8, 200, 255].repeat(17 * 9)).unwrap();
    for r in RESAMPLERS {
        for (h, w) in [(4, 5), (30, 41), (9, 3), (1, 1)] {
            let out = resize_bicubic(&img, h, w, r).unwrap();
            assert!(out.data.chunks(3).all(|p| p == [10, 200, 255]), "{r:?} {h}x{w}");
        }
    }
}

#[test]
fn single_axis_resize_leaves_the_other_axis_untouched() {
    let rows = RgbImage::new(6, 4, (0..4u8).flat_map(|y| [y * 60, 255 - y * 60, 7].repeat(6)).collect()).unwrap();
    let cols = RgbImage::new(6, 4, [0u8, 50, 100, 150, 200, 250].map(|v| [v, v, 255 - v]).concat().repeat(4)).unwrap();
    for r in RESAMPLERS {
        let wide = resize_bicubic(&rows, 4, 11, r).unwrap();
        for (y, row) in wide.data.chunks_exact(11 * 3).enumerate() {
            let y = y as u8;
            assert!(row.chunks(3).all(|p| p == [y * 60, 255 - y * 60, 7]), "{r:?} row {y}");
        }
        let tall = resize_bicubic(&cols, 9, 6, r).unwrap();
        assert!(tall.data.chunks_exact(6 * 3).all(|row| row == &tall.data[..18]), "{r:?}");
        assert_eq!(&tall.data[..18], &cols.data[..18], "{r:?}");
    }
}

#[test]
fn zero_target_dimension_is_invalid() {
    let src = gradient(4, 4);
    for r in RESAMPLERS {
        for (h, w) in [(0, 4), (4, 0), (0, 0)] {
            assert!(matches!(resize_bicubic(&src, h, w, r), Err(Error::Invalid(_))), "{r:?} {h}x{w}");
        }
    }
}

#[test]
fn taps_windows_lie_inside_the_input() {
    for (n_in, n_out) in [(300, 320), (1200, 1408), (37, 16), (100, 3), (13, 40), (2, 5), (1, 4), (7, 7)] {
        for r in RESAMPLERS {
            let t = Taps::new(n_in, n_out, r);
            assert_eq!((t.start.len(), t.len.len(), t.weights.len()), (n_out, n_out, n_out * t.ksize));
            for i in 0..n_out {
                assert!(t.len[i] >= 1 && t.len[i] <= t.ksize, "{r:?} {n_in}->{n_out} [{i}]");
                assert!(t.start[i] + t.len[i] <= n_in, "{r:?} {n_in}->{n_out} [{i}]");
            }
        }
    }
}

#[test]
fn taps_are_a_fixed_point_partition_of_unity() {
    for (n_in, n_out) in [(300, 320), (1200, 1408), (37, 16), (100, 3), (13, 40)] {
        for r in RESAMPLERS {
            let t = Taps::new(n_in, n_out, r);
            let expected_precision = if r == Resampler::Pillow { 22..=22 } else { 13..=22 };
            assert!(expected_precision.contains(&t.precision), "{r:?} {n_in}->{n_out}: {}", t.precision);
            let one = 1i64 << t.precision;
            for i in 0..n_out {
                let s: i64 = t.weights[i * t.ksize..i * t.ksize + t.len[i]].iter().map(|&w| w as i64).sum();
                assert!((s - one).abs() <= t.len[i] as i64, "{r:?} {n_in}->{n_out} [{i}]: {s} vs {one}");
            }
        }
    }
}

#[test]
fn torchvision_taps_fit_in_sixteen_bits() {
    for (n_in, n_out) in [(300, 320), (37, 16), (100, 3), (13, 40), (2, 5)] {
        let t = Taps::new(n_in, n_out, Resampler::Torchvision);
        assert!(t.weights.iter().all(|&w| i16::try_from(w).is_ok()), "{n_in}->{n_out}");
    }
}
